//! Multi-signal stagnation and progress-loop detection engine.
//!
//! Faithful port of `src/agent/stagnation.ts` (`FP-S11`).
//!
//! Detects:
//! - Equivalent repeated tool calls with unchanged workspace
//! - Periodic cycles (period 1–4) with unchanged workspace
//! - Repeated unchanged test/compiler failures (including normalized timeout loops)
//! - Excessive inspections without workspace edits (including reachable high-volume guard)
//! - Repeated unsuccessful edits

use crate::types::{ToolCall, ToolCallArguments};
use crate::util::sha256_hex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::LazyLock;
use std::time::UNIX_EPOCH;

const PASSIVE_TOOLS: &[&str] = &[
    "view_file",
    "search_code",
    "batch_read_files",
    "list_dir",
    "find_by_name",
    "grep_search",
    "file_search",
];

const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".locode",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "coverage",
    ".next",
    "target",
];

const MAX_FALLBACK_BYTES: u64 = 32 * 1024 * 1024;
const MAX_FALLBACK_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_FALLBACK_FILES: usize = 20_000;

static TIMEOUT_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)command timed out after\s+[\d.]+\s*(?:s|sec|secs|second|seconds|ms|m)\w*")
        .expect("static regex")
});
static ERROR_TS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)error\s+TS\d+").expect("static regex"));
static ERROR_KIND_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:TypeError|ReferenceError|SyntaxError|AssertionError|Error):\s+")
        .expect("static regex")
});
static ERROR_FAIL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)FAIL\s+.*|failed:\s+\d+").expect("static regex"));
static ERROR_RUST_ASSERT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)Assertion\s+`[^`]+`\s+failed").expect("static regex"));
static COLON_LINE_COL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r":\d+:\d+").expect("static regex"));
static PAREN_LINE_COL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\(\d+:\d+\)").expect("static regex"));
static WHITESPACE_RUN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+").expect("static regex"));

/// Test/verification outcome attached to a [`SignalHistoryRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TestOutcome {
    pub passed: bool,
    pub error_signature: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
}

/// Optional token usage telemetry attached to a [`SignalHistoryRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SignalTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

/// Single tool-execution progress signal tracked by [`StagnationDetector`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SignalHistoryRecord {
    pub turn: u64,
    pub tool_call_id: String,
    pub normalized_tool: String,
    #[serde(default)]
    pub normalized_args: Map<String, Value>,
    pub result_fingerprint: String,
    pub workspace_fingerprint: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_outcome: Option<TestOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<SignalTelemetry>,
}

/// Thresholds controlling stagnation detection sensitivity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StagnationThresholds {
    pub max_equivalent_tool_calls: usize,
    pub max_cycle_repetitions: usize,
    pub max_unchanged_failures: usize,
    pub max_inspections_without_edit: usize,
    pub max_repeated_unsuccessful_edits: usize,
    pub max_recovery_attempts: usize,
}

pub const DEFAULT_STAGNATION_THRESHOLDS: StagnationThresholds = StagnationThresholds {
    max_equivalent_tool_calls: 3,
    max_cycle_repetitions: 2,
    max_unchanged_failures: 3,
    max_inspections_without_edit: 8,
    max_repeated_unsuccessful_edits: 5,
    max_recovery_attempts: 2,
};

pub const CLOUD_STAGNATION_THRESHOLDS: StagnationThresholds = StagnationThresholds {
    max_equivalent_tool_calls: 4,
    max_cycle_repetitions: 3,
    max_unchanged_failures: 5,
    max_inspections_without_edit: 50,
    max_repeated_unsuccessful_edits: 8,
    max_recovery_attempts: 4,
};

impl Default for StagnationThresholds {
    fn default() -> Self {
        DEFAULT_STAGNATION_THRESHOLDS
    }
}

/// Specific reason stagnation was diagnosed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum StagnationReason {
    EquivalentToolCalls,
    PeriodicCycle,
    UnchangedTestFailure,
    InspectionWithoutAction,
    RepeatedUnsuccessfulEdits,
}

/// Diagnostic report emitted by [`StagnationDetector::diagnose`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StagnationDiagnosis {
    pub stagnated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<StagnationReason>,
    pub summary: String,
    pub evidence: Vec<String>,
    pub suggested_action: String,
}

impl StagnationDiagnosis {
    fn clear() -> Self {
        Self {
            stagnated: false,
            reason: None,
            summary: String::new(),
            evidence: Vec::new(),
            suggested_action: String::new(),
        }
    }
}

/// Minimal tool call descriptor accepted by stagnation and recovery evaluators.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallInput {
    pub name: String,
    pub arguments: Value,
}

impl ToolCallInput {
    pub fn new(name: impl Into<String>, arguments: Value) -> Self {
        Self {
            name: name.into(),
            arguments,
        }
    }
}

impl From<&ToolCall> for ToolCallInput {
    fn from(tc: &ToolCall) -> Self {
        let arguments = match &tc.function.arguments {
            ToolCallArguments::Value(v) => v.clone(),
            ToolCallArguments::String(s) => {
                serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::Object(Map::new()))
            }
        };
        Self {
            name: tc.function.name.clone(),
            arguments,
        }
    }
}

/// Tracks tool-call history, workspace fingerprints, and test failures to detect
/// stagnation loops and emit bounded recovery directives.
#[derive(Debug, Clone)]
pub struct StagnationDetector {
    history: Vec<SignalHistoryRecord>,
    thresholds: StagnationThresholds,
    recovery_attempts: usize,
    last_workspace_fingerprint: String,
}

impl Default for StagnationDetector {
    fn default() -> Self {
        Self::new(DEFAULT_STAGNATION_THRESHOLDS)
    }
}

impl StagnationDetector {
    pub fn new(thresholds: StagnationThresholds) -> Self {
        Self {
            history: Vec::new(),
            thresholds,
            recovery_attempts: 0,
            last_workspace_fingerprint: "initial".to_string(),
        }
    }

    pub fn thresholds(&self) -> StagnationThresholds {
        self.thresholds
    }

    pub fn recovery_attempts(&self) -> usize {
        self.recovery_attempts
    }

    pub fn increment_recovery_attempts(&mut self) -> usize {
        self.recovery_attempts += 1;
        self.recovery_attempts
    }

    pub fn reset_recovery_attempts(&mut self) {
        self.recovery_attempts = 0;
    }

    pub fn history(&self) -> &[SignalHistoryRecord] {
        &self.history
    }

    pub fn last_workspace_fingerprint(&self) -> &str {
        &self.last_workspace_fingerprint
    }

    /// Normalizes tool arguments into a deterministic, canonical JSON object.
    ///
    /// Strips non-essential whitespace, normalizes path separators, and sorts keys recursively.
    pub fn normalize_arguments(args: &Value) -> Map<String, Value> {
        match args {
            Value::Object(map) => normalize_map(map),
            Value::Array(items) => {
                let mut out = Map::new();
                let normalized_items = items
                    .iter()
                    .map(|item| match item {
                        Value::Object(m) => Value::Object(normalize_map(m)),
                        Value::Array(_) => Value::Object(Self::normalize_arguments(item)),
                        other => other.clone(),
                    })
                    .collect();
                out.insert("items".to_string(), Value::Array(normalized_items));
                out
            }
            _ => Map::new(),
        }
    }

    /// Serializes a JSON value with recursively sorted object keys for deterministic comparison.
    pub fn canonical_json(value: &Value) -> String {
        match value {
            Value::Object(map) => {
                let sorted: BTreeMap<&str, &Value> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                let inner = sorted
                    .into_iter()
                    .map(|(k, v)| {
                        let key_json = serde_json::to_string(k).unwrap_or_default();
                        format!("{key_json}:{}", Self::canonical_json(v))
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{{{inner}}}")
            }
            Value::Array(items) => {
                let inner = items
                    .iter()
                    .map(Self::canonical_json)
                    .collect::<Vec<_>>()
                    .join(",");
                format!("[{inner}]")
            }
            other => serde_json::to_string(other).unwrap_or_else(|_| "null".to_string()),
        }
    }

    /// Serializes a normalized argument map with recursively sorted object keys.
    pub fn canonical_args_json(args: &Map<String, Value>) -> String {
        let sorted: BTreeMap<&str, &Value> = args.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let inner = sorted
            .into_iter()
            .map(|(k, v)| {
                let key_json = serde_json::to_string(k).unwrap_or_default();
                format!("{key_json}:{}", Self::canonical_json(v))
            })
            .collect::<Vec<_>>()
            .join(",");
        format!("{{{inner}}}")
    }

    /// Generates a deterministic 16-hex-char SHA-256 fingerprint for a tool result.
    pub fn fingerprint_result(result: &str, is_error: bool) -> String {
        let sanitized = result.trim().replace("\r\n", "\n");
        let prefix = if is_error { "ERR:" } else { "OK:" };
        let combined = format!("{prefix}{sanitized}");
        sha256_hex(combined.as_bytes())[..16].to_string()
    }

    /// Fingerprints the tracked Git diff plus untracked file contents.
    ///
    /// Falls back to content-hashing files recursively when `cwd` is not a Git repository
    /// (so same-line-count / same-size edits are still detected as real progress).
    pub fn compute_workspace_fingerprint(cwd: &Path) -> String {
        if let Some(git_fp) = compute_git_workspace_fingerprint(cwd) {
            return git_fp;
        }
        compute_fallback_workspace_fingerprint(cwd)
    }

    /// Computes a normalized error signature from compiler or test failure output.
    ///
    /// Variable elapsed durations in timeout messages are normalized to `<DURATION>`
    /// so repeated timeout loops match identically.
    pub fn extract_error_signature(output: &str) -> String {
        if output.is_empty() {
            return "no-error-output".to_string();
        }
        let mut matched = Vec::new();
        for line in output.split('\n') {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if TIMEOUT_LINE_RE.is_match(t) {
                matched.push(
                    TIMEOUT_LINE_RE
                        .replace_all(t, "Command timed out after <DURATION>")
                        .into_owned(),
                );
                continue;
            }
            if ERROR_TS_RE.is_match(t)
                || ERROR_KIND_RE.is_match(t)
                || ERROR_FAIL_RE.is_match(t)
                || ERROR_RUST_ASSERT_RE.is_match(t)
            {
                let norm = COLON_LINE_COL_RE.replace_all(t, ":LINE:COL");
                let norm = PAREN_LINE_COL_RE.replace_all(&norm, "(LINE:COL)");
                matched.push(norm.into_owned());
            }
        }

        if !matched.is_empty() {
            return matched.into_iter().take(3).collect::<Vec<_>>().join(" | ");
        }

        let fallback = output
            .split('\n')
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(2)
            .collect::<Vec<_>>()
            .join(" | ");
        truncate_chars(&fallback, 200).to_string()
    }

    /// Records a progress signal for a completed tool execution step.
    pub fn record_step(&mut self, record: SignalHistoryRecord) {
        self.last_workspace_fingerprint = record.workspace_fingerprint.clone();
        self.history.push(record);
    }

    /// Diagnoses stagnation across all tracked progress signals.
    pub fn diagnose(&self) -> StagnationDiagnosis {
        if self.history.is_empty() {
            return StagnationDiagnosis::clear();
        }

        // 1. Repeated unchanged test/compiler failures (highest specificity)
        let failure_diag = self.check_unchanged_failures();
        if failure_diag.stagnated {
            return failure_diag;
        }

        // 2. Repeated equivalent tool call + result with unchanged workspace
        let eq_diag = self.check_equivalent_tool_calls();
        if eq_diag.stagnated {
            return eq_diag;
        }

        // 3. Periodic cycles (period 1-4) without workspace change
        let cycle_diag = self.check_periodic_cycles();
        if cycle_diag.stagnated {
            return cycle_diag;
        }

        // 4. Repeated inspections without workspace modification
        let inspection_diag = self.check_inspection_without_action();
        if inspection_diag.stagnated {
            return inspection_diag;
        }

        // 5. Repeated unsuccessful edits
        let edit_diag = self.check_repeated_unsuccessful_edits();
        if edit_diag.stagnated {
            return edit_diag;
        }

        StagnationDiagnosis::clear()
    }

    /// Checks whether prospective tool call(s) continue an established stagnation pattern.
    pub fn is_continuing_stagnation(&self, tool_calls: &[ToolCallInput]) -> bool {
        let diag = self.diagnose();
        if !diag.stagnated {
            return false;
        }
        let Some(latest) = self.history.last() else {
            return false;
        };

        match diag.reason {
            Some(StagnationReason::UnchangedTestFailure) => {
                let failing_command = latest
                    .test_outcome
                    .as_ref()
                    .and_then(|o| o.command.as_deref())
                    .or_else(|| {
                        latest
                            .normalized_args
                            .get("command")
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("");
                for tc in tool_calls {
                    if tc.name == "run_command" {
                        let norm = Self::normalize_arguments(&tc.arguments);
                        let cmd = norm.get("command").and_then(Value::as_str).unwrap_or("");
                        if cmd == failing_command {
                            return true;
                        }
                    }
                    if tc.name == "verify" {
                        return true;
                    }
                }
                false
            }
            Some(StagnationReason::EquivalentToolCalls) => {
                let latest_args_json = Self::canonical_args_json(&latest.normalized_args);
                for tc in tool_calls {
                    let norm = Self::normalize_arguments(&tc.arguments);
                    if tc.name == latest.normalized_tool
                        && Self::canonical_args_json(&norm) == latest_args_json
                    {
                        return true;
                    }
                }
                false
            }
            Some(StagnationReason::InspectionWithoutAction) => {
                if !tool_calls
                    .iter()
                    .all(|tc| PASSIVE_TOOLS.contains(&tc.name.as_str()))
                {
                    return false;
                }

                let mut inspected_targets = HashSet::new();
                for h in &self.history {
                    collect_inspection_targets(&h.normalized_args, &mut inspected_targets);
                }

                for tc in tool_calls {
                    let norm = Self::normalize_arguments(&tc.arguments);
                    let mut incoming_targets = HashSet::new();
                    collect_inspection_targets(&norm, &mut incoming_targets);
                    if incoming_targets
                        .iter()
                        .any(|t| inspected_targets.contains(t))
                    {
                        return true;
                    }
                }
                false
            }
            Some(StagnationReason::PeriodicCycle) => {
                let recent_sigs: HashSet<String> = self
                    .history
                    .iter()
                    .rev()
                    .take(4)
                    .map(|h| {
                        format!(
                            "{}:{}",
                            h.normalized_tool,
                            Self::canonical_args_json(&h.normalized_args)
                        )
                    })
                    .collect();
                for tc in tool_calls {
                    let norm = Self::normalize_arguments(&tc.arguments);
                    let sig = format!("{}:{}", tc.name, Self::canonical_args_json(&norm));
                    if recent_sigs.contains(&sig) {
                        return true;
                    }
                }
                false
            }
            Some(StagnationReason::RepeatedUnsuccessfulEdits) => {
                let latest_path = latest
                    .normalized_args
                    .get("path")
                    .and_then(Value::as_str)
                    .map(normalize_rel_path);
                for tc in tool_calls {
                    if matches!(tc.name.as_str(), "edit_file" | "write_file") {
                        let p = tc
                            .arguments
                            .get("path")
                            .and_then(Value::as_str)
                            .map(normalize_rel_path);
                        if p.is_some() && p == latest_path {
                            return true;
                        }
                    }
                }
                false
            }
            None => true,
        }
    }

    fn check_equivalent_tool_calls(&self) -> StagnationDiagnosis {
        let len = self.history.len();
        if len < self.thresholds.max_equivalent_tool_calls {
            return StagnationDiagnosis::clear();
        }
        let latest = &self.history[len - 1];
        let latest_arg_str = Self::canonical_args_json(&latest.normalized_args);

        let mut match_count = 0usize;
        let mut evidence = Vec::new();
        for item in self.history.iter().rev() {
            let item_arg_str = Self::canonical_args_json(&item.normalized_args);
            if item.normalized_tool == latest.normalized_tool
                && item_arg_str == latest_arg_str
                && item.result_fingerprint == latest.result_fingerprint
                && item.workspace_fingerprint == latest.workspace_fingerprint
            {
                match_count += 1;
                evidence.push(format!(
                    "Turn {}: {}({}) -> result [{}], workspace [{}]",
                    item.turn,
                    item.normalized_tool,
                    item_arg_str,
                    item.result_fingerprint,
                    item.workspace_fingerprint
                ));
            } else {
                break;
            }
        }

        if match_count >= self.thresholds.max_equivalent_tool_calls {
            return StagnationDiagnosis {
                stagnated: true,
                reason: Some(StagnationReason::EquivalentToolCalls),
                summary: format!(
                    "Repeated identical tool call `{}` {match_count} times with identical result and unchanged workspace.",
                    latest.normalized_tool
                ),
                evidence,
                suggested_action: format!(
                    "Stop repeating `{}`. Take a concrete implementation action or formulate an alternative approach.",
                    latest.normalized_tool
                ),
            };
        }

        StagnationDiagnosis::clear()
    }

    fn check_periodic_cycles(&self) -> StagnationDiagnosis {
        let len = self.history.len();
        if len < 4 {
            return StagnationDiagnosis::clear();
        }

        let signatures: Vec<String> = self
            .history
            .iter()
            .map(|h| {
                let args_json = Self::canonical_args_json(&h.normalized_args);
                let args_hash = &sha256_hex(args_json.as_bytes())[..8];
                format!(
                    "{}:{}:{}:{}",
                    h.normalized_tool, args_hash, h.result_fingerprint, h.workspace_fingerprint
                )
            })
            .collect();

        for p in 1..=4usize {
            let min_reps = if p == 1 {
                self.thresholds.max_equivalent_tool_calls
            } else {
                self.thresholds.max_cycle_repetitions
            };
            let required_len = p * min_reps;
            if min_reps == 0 || len < required_len {
                continue;
            }

            let pattern = &signatures[len - p..];
            let mut all_match = true;
            for rep in 1..min_reps {
                let base = len - (rep + 1) * p;
                for i in 0..p {
                    if signatures[base + i] != pattern[i] {
                        all_match = false;
                        break;
                    }
                }
                if !all_match {
                    break;
                }
            }

            if all_match {
                let recent_records = &self.history[len - required_len..];
                let unique_ws: HashSet<&str> = recent_records
                    .iter()
                    .map(|r| r.workspace_fingerprint.as_str())
                    .collect();
                if unique_ws.len() == 1 {
                    let cycle_pattern = pattern
                        .iter()
                        .map(|s| s.split(':').next().unwrap_or(s.as_str()))
                        .collect::<Vec<_>>()
                        .join(" → ");
                    let evidence = recent_records
                        .iter()
                        .map(|r| {
                            format!(
                                "Turn {}: {} (result: {})",
                                r.turn, r.normalized_tool, r.result_fingerprint
                            )
                        })
                        .collect();
                    return StagnationDiagnosis {
                        stagnated: true,
                        reason: Some(StagnationReason::PeriodicCycle),
                        summary: format!(
                            "Repeated cyclic tool sequence [{cycle_pattern}] (period {p}, {min_reps} repetitions) with no workspace progression."
                        ),
                        evidence,
                        suggested_action: format!(
                            "Break the cyclic loop [{cycle_pattern}]. Choose a fundamentally different tool or file."
                        ),
                    };
                }
            }
        }

        StagnationDiagnosis::clear()
    }

    fn check_unchanged_failures(&self) -> StagnationDiagnosis {
        let len = self.history.len();
        if len < self.thresholds.max_unchanged_failures {
            return StagnationDiagnosis::clear();
        }
        let latest_ws = self.history[len - 1].workspace_fingerprint.as_str();
        let mut failures_in_current_ws = Vec::new();
        for rec in self.history.iter().rev() {
            if rec.workspace_fingerprint != latest_ws {
                break;
            }
            if let Some(outcome) = &rec.test_outcome {
                if !outcome.passed {
                    failures_in_current_ws.push(rec);
                } else {
                    break;
                }
            }
        }

        if failures_in_current_ws.len() < self.thresholds.max_unchanged_failures {
            return StagnationDiagnosis::clear();
        }

        let recent = &failures_in_current_ws[..self.thresholds.max_unchanged_failures];
        let first_sig = recent[0]
            .test_outcome
            .as_ref()
            .map(|o| o.error_signature.as_str())
            .unwrap_or("");
        let all_same = !first_sig.is_empty()
            && recent.iter().all(|r| {
                r.test_outcome
                    .as_ref()
                    .is_some_and(|o| o.error_signature == first_sig)
            });

        if all_same {
            let evidence = recent
                .iter()
                .map(|r| {
                    let cmd = r
                        .test_outcome
                        .as_ref()
                        .and_then(|o| o.command.as_deref())
                        .unwrap_or("test");
                    let sig = r
                        .test_outcome
                        .as_ref()
                        .map(|o| o.error_signature.as_str())
                        .unwrap_or("");
                    format!("Turn {}: `{cmd}` failed with: {sig}", r.turn)
                })
                .collect();
            return StagnationDiagnosis {
                stagnated: true,
                reason: Some(StagnationReason::UnchangedTestFailure),
                summary: format!(
                    "Repeated test/verification failure with unchanged error signature across {} attempts in unchanged workspace: \"{first_sig}\".",
                    recent.len()
                ),
                evidence,
                suggested_action: "Your recent changes did not alter or resolve the error. Edit the source code to fix the root cause before rerunning the test.".to_string(),
            };
        }

        StagnationDiagnosis::clear()
    }

    fn check_inspection_without_action(&self) -> StagnationDiagnosis {
        let len = self.history.len();
        let threshold = self.thresholds.max_inspections_without_edit;
        if threshold == 0 || len < threshold {
            return StagnationDiagnosis::clear();
        }

        let recent = &self.history[len - threshold..];
        let all_passive = recent
            .iter()
            .all(|r| PASSIVE_TOOLS.contains(&r.normalized_tool.as_str()));
        let unique_ws: HashSet<&str> = recent
            .iter()
            .map(|r| r.workspace_fingerprint.as_str())
            .collect();

        // Keep high-volume window strictly reachable (>= threshold).
        let high_volume_window = (threshold + 4).max(12);
        let is_high_volume = len >= high_volume_window
            && self.history[len - high_volume_window..]
                .iter()
                .all(|r| PASSIVE_TOOLS.contains(&r.normalized_tool.as_str()))
            && self.history[len - high_volume_window..]
                .iter()
                .map(|r| r.workspace_fingerprint.as_str())
                .collect::<HashSet<_>>()
                .len()
                == 1;

        if (all_passive && unique_ws.len() == 1) || is_high_volume {
            let mut targets = Vec::new();
            for r in recent {
                extract_primary_targets(&r.normalized_args, &mut targets);
            }
            let mut target_counts: HashMap<&str, usize> = HashMap::new();
            for t in &targets {
                *target_counts.entry(t.as_str()).or_insert(0) += 1;
            }
            let max_reps = target_counts.values().copied().max().unwrap_or(0);
            let is_repeated_target = max_reps >= 2 || target_counts.len() < targets.len();

            if is_repeated_target || is_high_volume {
                let evidence_window = if is_high_volume {
                    &self.history[len - high_volume_window..]
                } else {
                    recent
                };
                let evidence = evidence_window
                    .iter()
                    .map(|r| {
                        let args = Self::canonical_args_json(&r.normalized_args);
                        format!(
                            "Turn {}: {}({})",
                            r.turn,
                            r.normalized_tool,
                            truncate_chars(&args, 80)
                        )
                    })
                    .collect();
                return StagnationDiagnosis {
                    stagnated: true,
                    reason: Some(StagnationReason::InspectionWithoutAction),
                    summary: format!(
                        "Executed {} consecutive inspection tool calls without making progress{}.",
                        evidence_window.len(),
                        if is_repeated_target {
                            " (including repeated inspections of the same targets)"
                        } else {
                            ""
                        }
                    ),
                    evidence,
                    suggested_action: "Stop repeating inspections. If the user asked a question or review, report your concrete findings now; if an edit is required, apply it with 'edit_file' or 'write_file'.".to_string(),
                };
            }
        }

        StagnationDiagnosis::clear()
    }

    fn check_repeated_unsuccessful_edits(&self) -> StagnationDiagnosis {
        let threshold = self.thresholds.max_repeated_unsuccessful_edits;
        if threshold == 0 {
            return StagnationDiagnosis::clear();
        }
        let recent_edits: Vec<&SignalHistoryRecord> = self
            .history
            .iter()
            .filter(|h| matches!(h.normalized_tool.as_str(), "edit_file" | "write_file"))
            .collect();
        if recent_edits.len() < threshold {
            return StagnationDiagnosis::clear();
        }
        let last_edits = &recent_edits[recent_edits.len() - threshold..];
        if last_edits.iter().all(|r| r.is_error) {
            let evidence = last_edits
                .iter()
                .map(|r| {
                    let args = Self::canonical_args_json(&r.normalized_args);
                    format!(
                        "Turn {}: {}({}) failed",
                        r.turn,
                        r.normalized_tool,
                        truncate_chars(&args, 80)
                    )
                })
                .collect();
            return StagnationDiagnosis {
                stagnated: true,
                reason: Some(StagnationReason::RepeatedUnsuccessfulEdits),
                summary: format!("{threshold} consecutive edit attempts failed with errors."),
                evidence,
                suggested_action:
                    "Check the exact file contents and line matching before guessing edits."
                        .to_string(),
            };
        }
        StagnationDiagnosis::clear()
    }

    /// Builds a compact, high-density bounded recovery prompt for the model.
    pub fn build_recovery_directive(
        &self,
        objective: &str,
        diagnosis: &StagnationDiagnosis,
    ) -> String {
        let mut attempted_actions = Vec::new();
        let mut seen = HashSet::new();

        let start = self.history.len().saturating_sub(8);
        for h in &self.history[start..] {
            let args_json = Self::canonical_args_json(&h.normalized_args);
            let key = format!("{}:{args_json}", h.normalized_tool);
            if seen.insert(key) {
                attempted_actions.push(format!(
                    "- {} with arguments: {} ({})",
                    h.normalized_tool,
                    truncate_chars(&args_json, 150),
                    if h.is_error { "FAILED" } else { "SUCCESS" }
                ));
            }
        }

        let ev_start = diagnosis.evidence.len().saturating_sub(4);
        let evidence_list = diagnosis.evidence[ev_start..]
            .iter()
            .map(|e| format!("  * {e}"))
            .collect::<Vec<_>>()
            .join("\n");
        let actions_text = if attempted_actions.is_empty() {
            "- None".to_string()
        } else {
            attempted_actions.join("\n")
        };

        format!(
            "[BOUNDED STAGNATION RECOVERY DIRECTIVE - ATTEMPT {}/{}]\n\
Reason: {}\n\
\n\
Evidence:\n\
{evidence_list}\n\
\n\
Task Objective:\n\
{objective}\n\
\n\
Recent actions already attempted:\n\
{actions_text}\n\
\n\
MANDATORY INSTRUCTIONS:\n\
1. Do NOT repeat any identical tool call or cyclic pattern listed above.\n\
2. Formulate a MATERIALLY DIFFERENT, evidence-based next step.\n\
3. If an edit or command has failed repeatedly, explain the root blocker or apply an alternate surgical fix now.\n\
4. If you have completely finished all required work, output your final conclusion now.",
            self.recovery_attempts, self.thresholds.max_recovery_attempts, diagnosis.summary
        )
    }
}

fn normalize_rel_path(raw: &str) -> String {
    let s = raw.trim().replace('\\', "/");
    s.strip_prefix("./").unwrap_or(&s).to_string()
}

fn normalize_map(map: &Map<String, Value>) -> Map<String, Value> {
    let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let mut normalized = Map::new();
    for key in keys {
        let Some(val) = map.get(key) else {
            continue;
        };
        if val.is_null() {
            continue;
        }
        let norm_val = match val {
            Value::String(raw) => {
                let mut s = raw.trim().to_string();
                if matches!(key, "path" | "file" | "cwd") {
                    s = normalize_rel_path(&s);
                } else if matches!(key, "command" | "cmd") {
                    s = WHITESPACE_RUN_RE.replace_all(&s, " ").into_owned();
                }
                Value::String(s)
            }
            Value::Object(nested) => Value::Object(normalize_map(nested)),
            Value::Array(items) => {
                let mapped = items
                    .iter()
                    .map(|item| match item {
                        Value::Object(m) => Value::Object(normalize_map(m)),
                        Value::String(raw) => {
                            let s = raw.trim();
                            if matches!(key, "paths" | "files") {
                                Value::String(normalize_rel_path(s))
                            } else {
                                Value::String(s.to_string())
                            }
                        }
                        other => other.clone(),
                    })
                    .collect();
                Value::Array(mapped)
            }
            other => other.clone(),
        };
        normalized.insert(key.to_string(), norm_val);
    }
    normalized
}

fn collect_inspection_targets(args: &Map<String, Value>, out: &mut HashSet<String>) {
    for key in ["path", "file"] {
        if let Some(s) = args.get(key).and_then(Value::as_str) {
            if !s.is_empty() {
                out.insert(normalize_rel_path(s));
            }
        }
    }
    for key in ["pattern", "query"] {
        if let Some(s) = args.get(key).and_then(Value::as_str) {
            if !s.is_empty() {
                out.insert(s.to_string());
            }
        }
    }
    for key in ["paths", "files"] {
        if let Some(arr) = args.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        out.insert(normalize_rel_path(s));
                    }
                }
            }
        }
    }
}

fn extract_primary_targets(args: &Map<String, Value>, out: &mut Vec<String>) {
    if let Some(s) = args.get("path").and_then(Value::as_str) {
        if !s.is_empty() {
            out.push(normalize_rel_path(s));
            return;
        }
    }
    if let Some(s) = args.get("file").and_then(Value::as_str) {
        if !s.is_empty() {
            out.push(normalize_rel_path(s));
            return;
        }
    }
    if let Some(s) = args.get("pattern").and_then(Value::as_str) {
        if !s.is_empty() {
            out.push(s.to_string());
            return;
        }
    }
    if let Some(s) = args.get("query").and_then(Value::as_str) {
        if !s.is_empty() {
            out.push(s.to_string());
            return;
        }
    }
    if let Some(arr) = args.get("paths").and_then(Value::as_array) {
        let vals: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(normalize_rel_path)
            .collect();
        if !vals.is_empty() {
            out.extend(vals);
            return;
        }
    }
    if let Some(arr) = args.get("files").and_then(Value::as_array) {
        let vals: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(normalize_rel_path)
            .collect();
        if !vals.is_empty() {
            out.extend(vals);
            return;
        }
    }
    out.push(StagnationDetector::canonical_args_json(args));
}

fn compute_git_workspace_fingerprint(cwd: &Path) -> Option<String> {
    let diff_out = Command::new("git")
        .args(["diff", "--binary", "HEAD", "--"])
        .current_dir(cwd)
        .output()
        .ok()?;
    if !diff_out.status.success() {
        return None;
    }
    let untracked_out = Command::new("git")
        .args(["ls-files", "--others", "--exclude-standard", "-z"])
        .current_dir(cwd)
        .output()
        .ok()?;
    if !untracked_out.status.success() {
        return None;
    }

    let mut untracked_paths: Vec<String> = String::from_utf8_lossy(&untracked_out.stdout)
        .split('\0')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    untracked_paths.sort();

    if diff_out.stdout.is_empty() && untracked_paths.is_empty() {
        return Some("clean".to_string());
    }

    let canonical_root = fs::canonicalize(cwd).ok()?;
    let mut manifest = Vec::new();
    manifest.extend_from_slice(b"tracked-diff\0");
    manifest.extend_from_slice(sha256_hex(&diff_out.stdout).as_bytes());

    for rel in untracked_paths {
        let norm_rel = rel.replace('\\', "/");
        if norm_rel == ".locode"
            || norm_rel.starts_with(".locode/")
            || norm_rel.starts_with(".git/")
        {
            continue;
        }
        let full = cwd.join(&rel);
        let Ok(canon_file) = fs::canonicalize(&full) else {
            continue;
        };
        if !canon_file.starts_with(&canonical_root) {
            continue;
        }
        if let Ok(bytes) = fs::read(&canon_file) {
            manifest.extend_from_slice(b"\0untracked\0");
            manifest.extend_from_slice(rel.as_bytes());
            manifest.extend_from_slice(b"\0");
            manifest.extend_from_slice(sha256_hex(&bytes).as_bytes());
        }
    }

    Some(sha256_hex(&manifest)[..16].to_string())
}

fn compute_fallback_workspace_fingerprint(cwd: &Path) -> String {
    let mut manifest = String::new();
    let mut bytes_hashed = 0u64;
    let mut files_visited = 0usize;
    walk_workspace(
        cwd,
        "",
        &mut manifest,
        &mut bytes_hashed,
        &mut files_visited,
    );
    format!("fallback-{}", &sha256_hex(manifest.as_bytes())[..16])
}

fn walk_workspace(
    dir: &Path,
    rel_dir: &str,
    manifest: &mut String,
    bytes_hashed: &mut u64,
    files_visited: &mut usize,
) {
    if *files_visited >= MAX_FALLBACK_FILES || *bytes_hashed >= MAX_FALLBACK_BYTES {
        return;
    }
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = read_dir.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        if *files_visited >= MAX_FALLBACK_FILES || *bytes_hashed >= MAX_FALLBACK_BYTES {
            break;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() && IGNORED_DIRS.contains(&name.as_str()) {
            continue;
        }
        let abs = entry.path();
        let rel = if rel_dir.is_empty() {
            name
        } else {
            format!("{rel_dir}/{name}")
        };
        if file_type.is_dir() {
            walk_workspace(&abs, &rel, manifest, bytes_hashed, files_visited);
        } else if file_type.is_file() {
            let Ok(meta) = fs::metadata(&abs) else {
                continue;
            };
            let size = meta.len();
            manifest.push_str(&rel);
            manifest.push('\0');
            manifest.push_str(&size.to_string());
            manifest.push('\0');
            if size <= MAX_FALLBACK_FILE_BYTES && *bytes_hashed + size <= MAX_FALLBACK_BYTES {
                if let Ok(bytes) = fs::read(&abs) {
                    manifest.push_str(&sha256_hex(&bytes));
                    *bytes_hashed += size;
                }
            } else {
                let mtime_ms = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_millis());
                manifest.push_str(&mtime_ms.to_string());
            }
            manifest.push('\n');
            *files_visited += 1;
        }
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn args_map(v: Value) -> Map<String, Value> {
        StagnationDetector::normalize_arguments(&v)
    }

    #[test]
    fn detects_equivalent_tool_calls_with_unchanged_workspace() {
        let mut detector = StagnationDetector::new(StagnationThresholds {
            max_equivalent_tool_calls: 3,
            ..Default::default()
        });
        for i in 1..=3 {
            detector.record_step(SignalHistoryRecord {
                turn: i,
                tool_call_id: format!("call-{i}"),
                normalized_tool: "view_file".to_string(),
                normalized_args: args_map(json!({ "path": "src/app.ts" })),
                result_fingerprint: "res-hash-1".to_string(),
                workspace_fingerprint: "ws-hash-clean".to_string(),
                is_error: false,
                test_outcome: None,
                telemetry: None,
            });
        }
        let diag = detector.diagnose();
        assert!(diag.stagnated);
        assert_eq!(diag.reason, Some(StagnationReason::EquivalentToolCalls));
        assert!(diag.summary.contains("view_file"));
        assert_eq!(diag.evidence.len(), 3);
    }

    #[test]
    fn detects_inspection_without_action_and_allows_distinct_files() {
        let mut det = StagnationDetector::new(StagnationThresholds {
            max_inspections_without_edit: 4,
            ..Default::default()
        });
        for (i, tool) in ["view_file", "search_code", "list_dir", "batch_read_files"]
            .into_iter()
            .enumerate()
        {
            det.record_step(SignalHistoryRecord {
                turn: (i + 1) as u64,
                tool_call_id: format!("inspect-{i}"),
                normalized_tool: tool.to_string(),
                normalized_args: args_map(json!({ "query": "test" })),
                result_fingerprint: format!("res-{i}"),
                workspace_fingerprint: "ws-unchanged".to_string(),
                is_error: false,
                test_outcome: None,
                telemetry: None,
            });
        }
        let diag = det.diagnose();
        assert!(diag.stagnated);
        assert_eq!(diag.reason, Some(StagnationReason::InspectionWithoutAction));

        // 8 distinct files must NOT trigger stagnation
        let mut distinct = StagnationDetector::new(StagnationThresholds {
            max_inspections_without_edit: 8,
            ..Default::default()
        });
        for i in 0..8 {
            distinct.record_step(SignalHistoryRecord {
                turn: (i + 1) as u64,
                tool_call_id: format!("read-{i}"),
                normalized_tool: "view_file".to_string(),
                normalized_args: args_map(json!({ "path": format!("src/file_{i}.py") })),
                result_fingerprint: format!("res-{i}"),
                workspace_fingerprint: "ws-unchanged".to_string(),
                is_error: false,
                test_outcome: None,
                telemetry: None,
            });
        }
        assert!(!distinct.diagnose().stagnated);
    }

    #[test]
    fn high_volume_12_distinct_inspections_trigger_reachable_guard() {
        let mut det = StagnationDetector::new(StagnationThresholds {
            max_inspections_without_edit: 8,
            ..Default::default()
        });
        for i in 0..12 {
            det.record_step(SignalHistoryRecord {
                turn: (i + 1) as u64,
                tool_call_id: format!("unique-read-{i}"),
                normalized_tool: "view_file".to_string(),
                normalized_args: args_map(json!({ "path": format!("src/file-{i}.ts") })),
                result_fingerprint: format!("result-{i}"),
                workspace_fingerprint: "unchanged-workspace".to_string(),
                is_error: false,
                test_outcome: None,
                telemetry: None,
            });
        }
        let diag = det.diagnose();
        assert!(diag.stagnated);
        assert_eq!(diag.reason, Some(StagnationReason::InspectionWithoutAction));
        assert_eq!(diag.evidence.len(), 12);
    }

    #[test]
    fn is_continuing_stagnation_allows_unread_file_after_inspection_warning() {
        let mut det = StagnationDetector::new(StagnationThresholds {
            max_inspections_without_edit: 4,
            ..Default::default()
        });
        let records = [
            (
                "view_file",
                json!({ "path": "src/repeated.py", "start_line": 1 }),
            ),
            (
                "search_code",
                json!({ "query": "foo", "path": "src/repeated.py" }),
            ),
            (
                "view_file",
                json!({ "path": "src/repeated.py", "start_line": 20 }),
            ),
            (
                "view_file",
                json!({ "path": "src/repeated.py", "start_line": 40 }),
            ),
        ];
        for (i, (tool, args)) in records.into_iter().enumerate() {
            det.record_step(SignalHistoryRecord {
                turn: (i + 1) as u64,
                tool_call_id: format!("read-{i}"),
                normalized_tool: tool.to_string(),
                normalized_args: args_map(args),
                result_fingerprint: format!("res-{i}"),
                workspace_fingerprint: "ws-unchanged".to_string(),
                is_error: false,
                test_outcome: None,
                telemetry: None,
            });
        }
        assert!(det.diagnose().stagnated);
        assert!(det.is_continuing_stagnation(&[ToolCallInput::new(
            "view_file",
            json!({ "path": "src/repeated.py" })
        )]));
        assert!(!det.is_continuing_stagnation(&[ToolCallInput::new(
            "view_file",
            json!({ "path": "src/remaining_source.py" })
        )]));
    }

    #[test]
    fn detects_periodic_cycle_with_unchanged_workspace() {
        let mut det = StagnationDetector::default();
        let seq = [
            ("view_file", json!({ "path": "a.ts" }), "ra"),
            ("search_code", json!({ "query": "x" }), "rs"),
            ("view_file", json!({ "path": "a.ts" }), "ra"),
            ("search_code", json!({ "query": "x" }), "rs"),
        ];
        for (i, (tool, args, res)) in seq.into_iter().enumerate() {
            det.record_step(SignalHistoryRecord {
                turn: (i + 1) as u64,
                tool_call_id: format!("c-{i}"),
                normalized_tool: tool.to_string(),
                normalized_args: args_map(args),
                result_fingerprint: res.to_string(),
                workspace_fingerprint: "clean".to_string(),
                is_error: false,
                test_outcome: None,
                telemetry: None,
            });
        }
        let diag = det.diagnose();
        assert!(diag.stagnated);
        assert_eq!(diag.reason, Some(StagnationReason::PeriodicCycle));
    }

    #[test]
    fn normalizes_variable_timeout_durations_and_resets_after_edit() {
        let sig1 = StagnationDetector::extract_error_signature(
            "Command timed out after 7.2 seconds:\ntest_a ... ok",
        );
        let sig2 = StagnationDetector::extract_error_signature(
            "Command timed out after 7.8 seconds:\ntest_a ... ok",
        );
        assert_eq!(sig1, sig2);
        assert!(sig1.contains("<DURATION>"));

        let mut det = StagnationDetector::new(StagnationThresholds {
            max_unchanged_failures: 3,
            ..Default::default()
        });
        for i in 0..3 {
            let secs = format!("{:.1}", 7.2 + (i as f64) * 0.6);
            let out = format!("Command timed out after {secs} seconds:\ntest_a ... ok");
            det.record_step(SignalHistoryRecord {
                turn: (i + 1) as u64,
                tool_call_id: format!("timeout-{i}"),
                normalized_tool: "run_command".to_string(),
                normalized_args: args_map(
                    json!({ "command": "python -m unittest -v test_app", "timeout": 7000 + i * 600 }),
                ),
                result_fingerprint: StagnationDetector::fingerprint_result(&out, true),
                workspace_fingerprint: "clean".to_string(),
                is_error: true,
                test_outcome: Some(TestOutcome {
                    passed: false,
                    error_signature: StagnationDetector::extract_error_signature(&out),
                    command: Some("python -m unittest -v test_app".to_string()),
                }),
                telemetry: None,
            });
        }
        let diag = det.diagnose();
        assert!(diag.stagnated);
        assert_eq!(diag.reason, Some(StagnationReason::UnchangedTestFailure));

        // Intervening workspace edit resets the streak
        det.record_step(SignalHistoryRecord {
            turn: 4,
            tool_call_id: "timeout-after-edit".to_string(),
            normalized_tool: "run_command".to_string(),
            normalized_args: args_map(json!({ "command": "python -m unittest -v test_app" })),
            result_fingerprint: StagnationDetector::fingerprint_result(
                "Command timed out after 9.0 seconds:",
                true,
            ),
            workspace_fingerprint: "edited-ws-hash".to_string(),
            is_error: true,
            test_outcome: Some(TestOutcome {
                passed: false,
                error_signature: StagnationDetector::extract_error_signature(
                    "Command timed out after 9.0 seconds:",
                ),
                command: Some("python -m unittest -v test_app".to_string()),
            }),
            telemetry: None,
        });
        assert!(!det.diagnose().stagnated);
    }

    #[test]
    fn workspace_fingerprint_catches_same_size_edits_outside_and_inside_git() {
        let dir = make_temp_dir("locode-ws-fp");
        let file = dir.join("source.ts");
        fs::write(&file, "const a = 1;\n").expect("write a");
        let before = StagnationDetector::compute_workspace_fingerprint(&dir);
        fs::write(&file, "const b = 1;\n").expect("write b");
        let after = StagnationDetector::compute_workspace_fingerprint(&dir);
        assert_ne!(before, after);
        let _ = fs::remove_dir_all(&dir);

        let gdir = make_temp_dir("locode-git-fp");
        let git_ok = Command::new("git")
            .args(["init"])
            .current_dir(&gdir)
            .output()
            .is_ok_and(|o| o.status.success());
        if git_ok {
            let _ = Command::new("git")
                .args(["config", "user.email", "locode-test@example.invalid"])
                .current_dir(&gdir)
                .output();
            let _ = Command::new("git")
                .args(["config", "user.name", "Locode Test"])
                .current_dir(&gdir)
                .output();
            let gf = gdir.join("source.ts");
            fs::write(&gf, "const a = 1;\n").expect("write git a");
            let _ = Command::new("git")
                .args(["add", "source.ts"])
                .current_dir(&gdir)
                .output();
            let committed = Command::new("git")
                .args(["commit", "-m", "initial"])
                .current_dir(&gdir)
                .output()
                .is_ok_and(|o| o.status.success());
            if committed {
                let g_before = StagnationDetector::compute_workspace_fingerprint(&gdir);
                assert_eq!(g_before, "clean");
                fs::write(&gf, "const b = 1;\n").expect("write git b");
                let g_after = StagnationDetector::compute_workspace_fingerprint(&gdir);
                assert_ne!(g_before, g_after);
            }
        }
        let _ = fs::remove_dir_all(&gdir);
    }

    #[test]
    fn repeated_unsuccessful_edits_detected_and_directive_formatted() {
        let mut det = StagnationDetector::new(StagnationThresholds {
            max_repeated_unsuccessful_edits: 3,
            max_recovery_attempts: 2,
            ..Default::default()
        });
        for i in 1..=3 {
            det.record_step(SignalHistoryRecord {
                turn: i,
                tool_call_id: format!("e-{i}"),
                normalized_tool: "edit_file".to_string(),
                normalized_args: args_map(json!({ "path": "src/broken.rs", "attempt": i })),
                result_fingerprint: format!("err-{i}"),
                workspace_fingerprint: "ws".to_string(),
                is_error: true,
                test_outcome: None,
                telemetry: None,
            });
        }
        let diag = det.diagnose();
        assert!(diag.stagnated);
        assert_eq!(
            diag.reason,
            Some(StagnationReason::RepeatedUnsuccessfulEdits)
        );
        det.increment_recovery_attempts();
        let directive = det.build_recovery_directive("Fix src/broken.rs", &diag);
        assert!(directive.contains("ATTEMPT 1/2"));
        assert!(directive.contains("Fix src/broken.rs"));
        assert!(directive.contains("edit_file"));
    }
}

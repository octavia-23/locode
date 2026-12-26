//! Production-grade Context Engine for autonomous coding agents.
//!
//! Faithful port of `src/agent/context.ts` (`FP-S02`), covering:
//! - Layered context budgeting with clear separation between estimated tokens and
//!   provider-measured usage.
//! - Slice-aware (`start_line`/`end_line`) file-read tracking so disjoint or
//!   non-covering parallel reads are never falsely marked `[Superseded ...]`.
//! - Clean line-boundary file truncation preserving contiguous source prefixes.
//! - Two-tier conversation compaction preserving system instructions, initial
//!   user objective, active constraints, unresolved errors, and pending ops.
//! - Context Inspector reconciled Session vs Setup token breakdown, top items,
//!   turn history, compaction dividers, redacted raw preview, and JSON export.
//! - Aggregate token-weighted cache hit ratio (`sum(cached) / sum(total)`).

use crate::journal::{iso8601_now_utc, sha256_hex};
pub use crate::journal::{VerificationCategory, VerificationStatus};
use crate::secret_redactor::redact_secrets_from_messages;
use crate::types::{ChatMessage, MessageRole, ToolCall, ToolCallArguments, ToolDefinitionSchema};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Compatibility alias matching TS `export { ContextEngine as ContextManager }`.
pub type ContextManager = ContextEngine;

const MAX_TURN_HISTORY: usize = 100;
const MAX_COMPACTION_EVENTS: usize = 50;
const MAX_TOP_ITEMS: usize = 12;
const MAX_RECENT_EDITS: usize = 20;
const REPO_MAP_TTL_SECS: u64 = 60;
const IMAGE_TOKEN_ESTIMATE: usize = 768;
const TOKEN_SAMPLE_LIMIT: usize = 65_536;

// --- Static compiled regexes ---

static TYPECHECK_CMD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(tsc|typecheck|check|lint|py_compile)\b").expect("regex"));
static TEST_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(test|pytest|cargo\s+test|go\s+test|jest|vitest|mocha)\b").expect("regex")
});
static BUILD_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(build|tsup|webpack|rollup|vite\s+build|cargo\s+build)\b").expect("regex")
});
static TOP_ERROR_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)error\s+ts\d+|syntaxerror|typeerror|referenceerror|failed|assertionerror")
        .expect("regex")
});
static CRITICAL_KEYWORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)error|fail|exception|panic|fatal|ts\d{4}|warning|\berr!|status\s+code\s+\d+|assert(ion)?")
        .expect("regex")
});
static STACK_FRAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*at\s+[\w\s.<>$]+\(.*:\d+:\d+\)").expect("regex"));
static LINE_COL_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r":\d+:\d+:").expect("regex"));
static LINE_NUM_PREFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\d+):").expect("regex"));
static FILE_RANGE_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^File:\s+([^\s\n]+)\s+\(lines\s+(\d+)-(\d+)\s+of\s+(\d+)\)").expect("regex")
});
static FILE_SIMPLE_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^File:\s+([^\s\n]+)").expect("regex"));
static EDIT_CONFIRM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(?:✓\s+)?Successfully\s+(?:updated|wrote(?:\s+\d+\s+characters\s+to)?)\s+([^\s\n]+)",
    )
    .expect("regex")
});
static CHANGES_IN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:Changes in|New file:)\s+([^\s\n]+)").expect("regex"));
static VERIF_STATUS_EXEMPT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(PASSED|FAILED|Command .* exited cleanly|\[Command .* exited cleanly|\(no output\))",
    )
    .expect("regex")
});
static VERIF_PASSED_MSG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)✓\s*Verification passed|PASSED:\s*`|verification succeeded|exited with 0 errors",
    )
    .expect("regex")
});
static CMD_EXITED_ZERO_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)Command .* exited cleanly with exit code 0").expect("regex"));
static ERROR_OUTPUT_HEAD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)error|fail|exception|panic|fatal|ts\d{4}|assertionerror|typeerror|referenceerror|syntaxerror",
    )
    .expect("regex")
});
static ERROR_OUTPUT_STRUCT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s*at\s+|\berror\s+ts\d+:|:\d+:\d+:|FAIL\s+|AssertionError").expect("regex")
});
static EXITED_NONZERO_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)exited with code [1-9]").expect("regex"));
static THINK_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<think>[\s\S]*?</think>").expect("regex"));
static GUIDELINE_SECTION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"## Guidelines \(([^)]+)\):\n").expect("regex"));
static REPO_MAP_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"## Repository Codebase Map[^\n]*\n").expect("regex"));
static MEMORY_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"## Project Memory:\n").expect("regex"));
static MCP_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"## MCP[^\n]*\n").expect("regex"));
static WHITESPACE_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").expect("regex"));

// --- Public types ---

/// Configuration matching TS `CompactionConfig`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionConfig {
    pub max_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserve_head_chars: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserve_tail_chars: Option<usize>,
}

/// Discovered repository overview matching TS `RepositoryMap`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepositoryMap {
    pub project_type: String,
    pub entry_points: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_manager: Option<String>,
    pub build_commands: Vec<String>,
    pub key_directories: Vec<String>,
    pub config_files: Vec<String>,
    pub dependencies: Vec<String>,
}

/// Content-hashed cached file entry matching TS `CachedFile`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CachedFile {
    pub path: String,
    pub content: String,
    pub hash: String,
    pub line_count: usize,
    pub timestamp: u64,
}

/// Verification record keyed by category matching TS `VerificationEntry`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerificationEntry {
    pub category: VerificationCategory,
    pub status: VerificationStatus,
    pub passed: bool,
    pub command: String,
    pub summary: String,
    pub timestamp: u64,
}

/// Latest verification snapshot on [`TaskState`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LastVerification {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<VerificationStatus>,
    pub passed: bool,
    pub command: String,
    pub summary: String,
}

/// Structured durable task state preserved across compaction checkpoints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskState {
    pub objective: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_subtask: Option<String>,
    pub completed_objectives: Vec<String>,
    pub pending_objectives: Vec<String>,
    pub active_constraints: Vec<String>,
    pub decisions: Vec<String>,
    pub unresolved_errors: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verification: Option<LastVerification>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub verification_results: BTreeMap<String, VerificationEntry>,
    pub relevant_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_edits: Vec<String>,
}

/// Provider-measured token usage (kept strictly separate from heuristic estimates).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MeasuredTokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
}

/// Per-category estimated token counts for session history & working set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextSessionTokens {
    pub files: usize,
    pub shell: usize,
    pub thinking: usize,
    pub checkpoint: usize,
    pub chat: usize,
}

impl ContextSessionTokens {
    pub const fn total(self) -> usize {
        self.files + self.shell + self.thinking + self.checkpoint + self.chat
    }
}

/// Per-category estimated token counts for setup & rules overhead.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextSetupTokens {
    pub tool_catalog: usize,
    pub repo_map: usize,
    pub rules: usize,
    pub memory: usize,
    pub system: usize,
    pub mcp: usize,
}

impl ContextSetupTokens {
    pub const fn total(self) -> usize {
        self.tool_catalog + self.repo_map + self.rules + self.memory + self.system + self.mcp
    }
}

/// Optional system-section token size overrides (excluding `tool_catalog` and `system`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemSectionHints {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_map: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rules: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp: Option<usize>,
}

/// Per-turn telemetry point matching TS `ContextTurnPoint`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextTurnPoint {
    pub turn: u64,
    pub added_tokens: usize,
    pub total_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    pub by_category: ContextSessionTokens,
}

/// Input payload for [`ContextEngine::record_turn_snapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnSnapshotInput {
    pub turn: u64,
    pub total_tokens: usize,
    pub by_category: ContextSessionTokens,
    pub cached_tokens: Option<u64>,
    pub prompt_tokens: Option<u64>,
}

/// Kind discriminant for top context contributors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ContextTopItemKind {
    File,
    Shell,
    Rule,
    Tool,
}

impl ContextTopItemKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Shell => "shell",
            Self::Rule => "rule",
            Self::Tool => "tool",
        }
    }
}

/// Single top contributor entry matching TS `ContextTopItem`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextTopItem {
    pub kind: ContextTopItemKind,
    pub label: String,
    pub tokens: usize,
}

/// Recorded compaction event matching TS `ContextCompactionEvent`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextCompactionEvent {
    pub turn: u64,
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub timestamp: String,
}

/// UI-ready divider summary corresponding to a [`ContextCompactionEvent`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextCompactionDivider {
    pub turn: u64,
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub saved_tokens: usize,
    pub saved_ratio: f64,
    pub timestamp: String,
    pub label: String,
}

/// Complete Context Inspector budget breakdown matching TS `ContextBudgetBreakdown`.
///
/// Reconciles exactly:
/// - `session_tokens.total() == history_tokens + working_set_tokens`
/// - `setup_tokens.total() == system_tokens + tools_tokens`
/// - `session_tokens.total() + setup_tokens.total() == used_tokens`
///
/// Estimated heuristic token counts are explicitly separated from `measured_usage`
/// and cumulative measured cache telemetry (`total_cached_tokens`, `total_prompt_tokens`,
/// `cache_hit_rate`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextBudgetBreakdown {
    pub max_tokens: usize,
    pub response_reserve_tokens: usize,
    pub safety_slack_tokens: usize,
    pub system_tokens: usize,
    pub tools_tokens: usize,
    pub history_tokens: usize,
    pub working_set_tokens: usize,
    pub used_tokens: usize,
    pub free_budget_tokens: usize,
    pub available_for_conversation: usize,
    pub utilization: f64,
    pub over_budget: bool,
    pub should_compact: bool,
    /// Explicitly marks bucket counts (`used_tokens`, `session_tokens`, `setup_tokens`, etc.)
    /// as heuristic estimates rather than provider tokenizer measurements.
    pub tokens_are_estimated: bool,
    /// Aggregate token-weighted cache hit ratio across measured turns:
    /// `sum(cached_tokens) / sum(total_prompt_tokens)` clamped to `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_hit_rate: Option<f64>,
    /// Most recent turn's measured cache hit ratio (for diagnostics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_cache_hit_rate: Option<f64>,
    /// Most recent turn's measured cached token count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    /// Cumulative measured cached tokens across all turns with cache telemetry.
    pub total_cached_tokens: u64,
    /// Cumulative measured prompt/total tokens across all turns with cache telemetry.
    pub total_prompt_tokens: u64,
    /// Latest provider-measured usage snapshot, when reported by the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_usage: Option<MeasuredTokenUsage>,
    pub session_tokens: ContextSessionTokens,
    pub setup_tokens: ContextSetupTokens,
    pub turn_history: Vec<ContextTurnPoint>,
    pub top_items: Vec<ContextTopItem>,
    pub compaction_events: Vec<ContextCompactionEvent>,
    pub compaction_dividers: Vec<ContextCompactionDivider>,
}

/// Cumulative heuristic context engine statistics matching TS `ContextStats`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextStats {
    pub total_tokens_estimated: usize,
    pub budget_tokens: usize,
    pub compaction_runs: usize,
    pub tokens_saved_by_compression: usize,
    pub tokens_avoided_by_deduplication: usize,
}

/// Options controlling [`ContextEngine::compact`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactOptions {
    pub keep_recent_messages: usize,
    pub synthesized_findings: Option<String>,
    pub tool_overhead: usize,
    pub active_goal: Option<String>,
    pub preserve_recent_edits: bool,
}

impl Default for CompactOptions {
    fn default() -> Self {
        Self {
            keep_recent_messages: 8,
            synthesized_findings: None,
            tool_overhead: 2500,
            active_goal: None,
            preserve_recent_edits: true,
        }
    }
}

/// Single redacted message entry in a raw Context Inspector preview.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawContextMessagePreview {
    pub role: MessageRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
}

/// Bounded, secret-redacted raw context snapshot matching TS `getRawContextPreview`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawContextPreview {
    pub system: String,
    pub tool_names: Vec<String>,
    pub messages_count: usize,
    pub breakdown: ContextBudgetBreakdown,
    pub messages: Vec<RawContextMessagePreview>,
}

/// Result returned by [`ContextEngine::force_compact`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ForceCompactResult {
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub compacted: bool,
    pub event: ContextCompactionEvent,
    pub breakdown: ContextBudgetBreakdown,
}

/// Full export envelope produced by [`ContextEngine::export_inspector_json`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextInspectorExport {
    pub exported_at: String,
    pub breakdown: ContextBudgetBreakdown,
    pub stats: ContextStats,
    pub task_state: TaskState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_preview: Option<RawContextPreview>,
}

/// Production-grade 7-layer Context Engine matching TS `src/agent/context.ts`.
pub struct ContextEngine {
    max_tokens: usize,
    cwd: PathBuf,
    file_cache: HashMap<String, CachedFile>,
    repo_map: Option<RepositoryMap>,
    repo_map_cached_at: Option<Instant>,
    task_state: TaskState,
    durable_decisions: Vec<String>,
    latest_checkpoint: String,
    turn_history: Vec<ContextTurnPoint>,
    compaction_events: Vec<ContextCompactionEvent>,
    last_cached_tokens: Option<u64>,
    last_cache_hit_rate: Option<f64>,
    total_cached_tokens: u64,
    total_prompt_tokens: u64,
    last_measured_usage: Option<MeasuredTokenUsage>,
    system_section_hints: Option<SystemSectionHints>,
    stats: ContextStats,
}

impl Default for ContextEngine {
    fn default() -> Self {
        Self::new(
            262_144,
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        )
    }
}

impl ContextEngine {
    pub fn new(max_tokens: usize, cwd: impl Into<PathBuf>) -> Self {
        Self {
            max_tokens,
            cwd: cwd.into(),
            file_cache: HashMap::new(),
            repo_map: None,
            repo_map_cached_at: None,
            task_state: TaskState::default(),
            durable_decisions: Vec::new(),
            latest_checkpoint: String::new(),
            turn_history: Vec::new(),
            compaction_events: Vec::new(),
            last_cached_tokens: None,
            last_cache_hit_rate: None,
            total_cached_tokens: 0,
            total_prompt_tokens: 0,
            last_measured_usage: None,
            system_section_hints: None,
            stats: ContextStats::default(),
        }
    }

    pub fn set_max_tokens(&mut self, tokens: usize) {
        self.max_tokens = tokens;
    }

    pub fn get_max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn get_stats(&self) -> ContextStats {
        self.stats
    }

    pub fn set_objective(&mut self, objective: impl Into<String>) {
        let obj = objective.into();
        if self.task_state.objective.is_empty() || self.task_state.objective != obj {
            self.task_state.objective = obj;
        }
    }

    pub fn get_task_state(&self) -> &TaskState {
        &self.task_state
    }

    pub fn get_task_state_mut(&mut self) -> &mut TaskState {
        &mut self.task_state
    }

    pub fn add_decision(&mut self, decision: impl Into<String>) {
        let d = decision.into();
        if !self.durable_decisions.contains(&d) {
            self.durable_decisions.push(d);
            self.task_state.decisions = self.durable_decisions.clone();
        }
    }

    pub fn add_constraint(&mut self, constraint: impl Into<String>) {
        let c = constraint.into();
        if !c.trim().is_empty() && !self.task_state.active_constraints.contains(&c) {
            self.task_state.active_constraints.push(c);
        }
    }

    pub fn add_pending_objective(&mut self, pending: impl Into<String>) {
        let p = pending.into();
        if !p.trim().is_empty() && !self.task_state.pending_objectives.contains(&p) {
            self.task_state.pending_objectives.push(p);
        }
    }

    pub fn complete_objective(&mut self, obj: impl Into<String>) {
        let o = obj.into();
        self.task_state.pending_objectives.retain(|p| p != &o);
        if !self.task_state.completed_objectives.contains(&o) {
            self.task_state.completed_objectives.push(o);
        }
    }

    pub fn record_verification_result(
        &mut self,
        passed: bool,
        command: &str,
        output: Option<&str>,
        status: Option<VerificationStatus>,
    ) {
        let eff_status = status.unwrap_or(if passed {
            VerificationStatus::Passed
        } else {
            VerificationStatus::Failed
        });
        let raw_output = output.unwrap_or("");
        let summary = match eff_status {
            VerificationStatus::Passed => format!("PASSED: `{command}` (0 errors)"),
            VerificationStatus::NotRun => "NOT RUN: No test command configured".to_string(),
            VerificationStatus::Inconclusive => {
                format!("INCONCLUSIVE: `{command}` (execution timed out or indeterminate)")
            }
            VerificationStatus::Failed => {
                format!(
                    "FAILED: `{command}` - {}",
                    extract_top_error_line(raw_output)
                )
            }
        };

        self.task_state.last_verification = Some(LastVerification {
            status: Some(eff_status),
            passed: eff_status == VerificationStatus::Passed,
            command: command.to_string(),
            summary: summary.clone(),
        });

        let (category, cat_key) = if TYPECHECK_CMD_RE.is_match(command) {
            (VerificationCategory::Typecheck, "typecheck")
        } else if TEST_CMD_RE.is_match(command) {
            (VerificationCategory::Test, "test")
        } else if BUILD_CMD_RE.is_match(command) {
            (VerificationCategory::Build, "build")
        } else {
            (VerificationCategory::Custom, "custom")
        };

        self.task_state.verification_results.insert(
            cat_key.to_string(),
            VerificationEntry {
                category,
                status: eff_status,
                passed: eff_status == VerificationStatus::Passed,
                command: command.to_string(),
                summary,
                timestamp: now_epoch_ms(),
            },
        );

        if eff_status == VerificationStatus::Passed {
            self.task_state.unresolved_errors.clear();
        } else if !raw_output.is_empty() && eff_status == VerificationStatus::Failed {
            let top_error = extract_top_error_line(raw_output);
            if !top_error.is_empty() && !self.task_state.unresolved_errors.contains(&top_error) {
                self.task_state.unresolved_errors.push(top_error);
            }
        }
    }

    pub fn get_verification_results(&self) -> &BTreeMap<String, VerificationEntry> {
        &self.task_state.verification_results
    }

    /// File invalidation hook called immediately after any write/edit.
    /// Clears cached file contents and invalidates stale verification results.
    pub fn invalidate_file(&mut self, file_path: &str) {
        let norm = self.normalize_path(file_path);
        self.file_cache.remove(&norm);
        self.task_state.last_verification = None;
        if !self.task_state.relevant_files.contains(&norm) {
            self.task_state.relevant_files.push(norm);
        }
    }

    /// Records a completed file modification so it survives in checkpoints.
    pub fn record_file_edit(&mut self, file_path: &str) {
        let norm = self.normalize_path(file_path);
        self.invalidate_file(file_path);
        self.task_state.recent_edits.retain(|f| f != &norm);
        self.task_state.recent_edits.push(norm);
        if self.task_state.recent_edits.len() > MAX_RECENT_EDITS {
            let drop_n = self.task_state.recent_edits.len() - MAX_RECENT_EDITS;
            self.task_state.recent_edits.drain(..drop_n);
        }
    }

    /// Tracks file reads in cache with content hashing.
    pub fn record_file_read(&mut self, file_path: &str, content: &str) {
        let norm = self.normalize_path(file_path);
        let hash = sha256_hex(content.as_bytes())[..16].to_string();
        let line_count = content.split('\n').count();
        self.file_cache.insert(
            norm.clone(),
            CachedFile {
                path: norm.clone(),
                content: content.to_string(),
                hash,
                line_count,
                timestamp: now_epoch_ms(),
            },
        );
        if !self.task_state.relevant_files.contains(&norm) {
            self.task_state.relevant_files.push(norm);
        }
    }

    pub fn cached_file(&self, file_path: &str) -> Option<&CachedFile> {
        let norm = self.normalize_path(file_path);
        self.file_cache.get(&norm)
    }

    /// Accurate O(n) heuristic token estimator calibrated against prose (~3.6 chars/tok),
    /// code/JSON/diffs (~2.2 chars/tok), and non-ASCII/CJK (~1.3 chars/tok).
    ///
    /// Note: this is a heuristic *estimate*, distinct from provider-reported
    /// [`MeasuredTokenUsage`].
    pub fn estimate_tokens(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        let len = text.chars().count();
        if len == 0 {
            return 0;
        }

        let step = if len > TOKEN_SAMPLE_LIMIT {
            len.div_ceil(TOKEN_SAMPLE_LIMIT)
        } else {
            1
        };

        let mut code_punct = 0usize;
        let mut non_ascii = 0usize;
        let mut sampled = 0usize;

        for (i, ch) in text.chars().enumerate() {
            if step > 1 && i % step != 0 {
                continue;
            }
            sampled += 1;
            let code = ch as u32;
            if code > 127 {
                non_ascii += 1;
            } else if ((33..=47).contains(&code) && code != 46 && code != 44)
                || (58..=64).contains(&code)
                || (91..=96).contains(&code)
                || (123..=126).contains(&code)
            {
                code_punct += 1;
            }
        }

        let non_ascii_ratio = non_ascii as f64 / sampled.max(1) as f64;
        let punct_ratio = code_punct as f64 / sampled.max(1) as f64;
        let non_ascii_chars = non_ascii_ratio * len as f64;
        let ascii_chars = len as f64 - non_ascii_chars;
        let ascii_chars_per_token = if punct_ratio > 0.08 { 2.2 } else { 3.6 };
        (ascii_chars / ascii_chars_per_token + non_ascii_chars / 1.3).ceil() as usize
    }

    pub fn estimate_messages_tokens(&self, messages: &[ChatMessage]) -> usize {
        let mut total = 0usize;
        for msg in messages {
            total += self.estimate_tokens(&msg.content);
            if let Some(images) = &msg.images {
                total += images.len() * IMAGE_TOKEN_ESTIMATE;
            }
            if let Some(tool_calls) = &msg.tool_calls {
                if let Ok(json) = serde_json::to_string(tool_calls) {
                    total += self.estimate_tokens(&json);
                }
            }
        }
        total
    }

    pub fn estimate_tools_tokens(&self, tools: &[ToolDefinitionSchema]) -> usize {
        if tools.is_empty() {
            return 0;
        }
        let mut char_count = 0usize;
        for t in tools {
            let params_len = serde_json::to_string(&t.parameters)
                .map(|s| s.chars().count())
                .unwrap_or(2);
            char_count += t.name.chars().count() + t.description.chars().count() + params_len;
        }
        (char_count as f64 / 2.5).ceil() as usize
    }

    fn get_reserves(&self) -> (usize, usize) {
        if self.max_tokens <= 8192 {
            let total_reserve = self.max_tokens.saturating_sub(self.max_tokens * 3 / 4);
            let response = total_reserve * 3 / 4;
            let slack = total_reserve.saturating_sub(response);
            (response, slack)
        } else {
            let response = 4096.min((self.max_tokens as f64 * 0.15).floor() as usize);
            let slack = 2048.min((self.max_tokens as f64 * 0.05).floor() as usize);
            (response, slack)
        }
    }

    pub fn set_system_section_sizes(&mut self, sections: Option<SystemSectionHints>) {
        self.system_section_hints = sections;
    }

    /// Records provider-measured token usage separately from heuristic estimates.
    pub fn record_measured_usage(&mut self, usage: MeasuredTokenUsage) {
        self.last_measured_usage = Some(usage);
        if let Some(cached) = usage.cached_tokens {
            let denom = if usage.prompt_tokens > 0 {
                usage.prompt_tokens
            } else {
                usage.total_tokens
            };
            self.record_cache_usage(Some(cached), Some(denom));
        }
    }

    pub fn measured_usage(&self) -> Option<MeasuredTokenUsage> {
        self.last_measured_usage
    }

    /// Records measured prompt-cache usage for a single turn and updates the
    /// cumulative token-weighted cache hit ratio `sum(cached) / sum(prompt)`.
    pub fn record_cache_usage(&mut self, cached_tokens: Option<u64>, prompt_tokens: Option<u64>) {
        let Some(cached) = cached_tokens else {
            return;
        };
        self.last_cached_tokens = Some(cached);
        if let Some(prompt) = prompt_tokens.filter(|&p| p > 0) {
            let clamped_cached = cached.min(prompt);
            self.last_cache_hit_rate = Some((cached as f64 / prompt as f64).clamp(0.0, 1.0));
            self.total_cached_tokens = self.total_cached_tokens.saturating_add(clamped_cached);
            self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(prompt);
        }
    }

    /// Returns the aggregate token-weighted cache hit ratio `sum(cached) / sum(total)`
    /// across all recorded turns with valid denominators, clamped to `[0.0, 1.0]`.
    pub fn aggregate_cache_hit_rate(&self) -> Option<f64> {
        if self.total_prompt_tokens == 0 {
            return None;
        }
        Some((self.total_cached_tokens as f64 / self.total_prompt_tokens as f64).clamp(0.0, 1.0))
    }

    pub fn last_cache_hit_rate(&self) -> Option<f64> {
        self.last_cache_hit_rate
    }

    pub fn total_cached_tokens(&self) -> u64 {
        self.total_cached_tokens
    }

    pub fn total_prompt_tokens(&self) -> u64 {
        self.total_prompt_tokens
    }

    pub fn record_turn_snapshot(&mut self, input: TurnSnapshotInput) {
        let prev_total = self
            .turn_history
            .last()
            .map(|p| p.total_tokens)
            .unwrap_or(0);
        let added_tokens = input.total_tokens.saturating_sub(prev_total);
        let point = ContextTurnPoint {
            turn: input.turn,
            added_tokens,
            total_tokens: input.total_tokens,
            cached_tokens: input.cached_tokens,
            prompt_tokens: input.prompt_tokens,
            by_category: input.by_category,
        };
        self.turn_history.push(point);
        if self.turn_history.len() > MAX_TURN_HISTORY {
            let drop_n = self.turn_history.len() - MAX_TURN_HISTORY;
            self.turn_history.drain(..drop_n);
        }
        if let Some(cached) = input.cached_tokens {
            let denom = input
                .prompt_tokens
                .filter(|&p| p > 0)
                .or(Some(input.total_tokens as u64).filter(|&t| t > 0));
            self.record_cache_usage(Some(cached), denom);
        }
    }

    pub fn record_compaction_event(
        &mut self,
        turn: u64,
        before_tokens: usize,
        after_tokens: usize,
        timestamp: Option<String>,
    ) -> ContextCompactionEvent {
        let entry = ContextCompactionEvent {
            turn,
            before_tokens,
            after_tokens,
            timestamp: timestamp.unwrap_or_else(iso8601_now_utc),
        };
        self.compaction_events.push(entry.clone());
        if self.compaction_events.len() > MAX_COMPACTION_EVENTS {
            let drop_n = self.compaction_events.len() - MAX_COMPACTION_EVENTS;
            self.compaction_events.drain(..drop_n);
        }
        entry
    }

    pub fn reset_telemetry(&mut self) {
        self.turn_history.clear();
        self.compaction_events.clear();
        self.last_cached_tokens = None;
        self.last_cache_hit_rate = None;
        self.total_cached_tokens = 0;
        self.total_prompt_tokens = 0;
        self.last_measured_usage = None;
    }

    pub fn get_turn_history(&self) -> Vec<ContextTurnPoint> {
        self.turn_history.clone()
    }

    pub fn get_compaction_events(&self) -> Vec<ContextCompactionEvent> {
        self.compaction_events.clone()
    }

    /// Returns UI-ready compaction divider descriptors matching `ContextInspector.tsx`.
    pub fn get_compaction_dividers(&self) -> Vec<ContextCompactionDivider> {
        self.compaction_events
            .iter()
            .map(|e| {
                let saved_tokens = e.before_tokens.saturating_sub(e.after_tokens);
                let saved_ratio = if e.before_tokens > 0 {
                    (saved_tokens as f64 / e.before_tokens as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let pct = (saved_ratio * 100.0).round() as usize;
                let label = format!(
                    "Compacted turn #{} ({} -> {}, saved {} / {}%)",
                    e.turn, e.before_tokens, e.after_tokens, saved_tokens, pct
                );
                ContextCompactionDivider {
                    turn: e.turn,
                    before_tokens: e.before_tokens,
                    after_tokens: e.after_tokens,
                    saved_tokens,
                    saved_ratio,
                    timestamp: e.timestamp.clone(),
                    label,
                }
            })
            .collect()
    }

    /// Computes available context budget reserving space for response, tools, and slack.
    pub fn get_available_context_budget(&self, tool_overhead: usize) -> usize {
        if self.max_tokens <= 1000 {
            return (self.max_tokens as f64 * 0.75).floor() as usize;
        }
        if self.max_tokens <= 8192 {
            let tool_slack = tool_overhead.min((self.max_tokens as f64 * 0.15).floor() as usize);
            let base = (self.max_tokens as f64 * 0.75).floor() as usize;
            return 1024.max(base.saturating_sub(tool_slack));
        }
        let response_reserve = 4096.min((self.max_tokens as f64 * 0.15).floor() as usize);
        let safety_slack = 2048.min((self.max_tokens as f64 * 0.05).floor() as usize);
        let usable = (self.max_tokens as f64 * 0.80).floor() as usize;
        4096.max(
            usable
                .saturating_sub(response_reserve)
                .saturating_sub(safety_slack)
                .saturating_sub(tool_overhead),
        )
    }

    pub fn should_compact(&self, messages: &[ChatMessage], tool_overhead: usize) -> bool {
        let budget = self.get_available_context_budget(tool_overhead);
        self.estimate_messages_tokens(messages) >= budget
    }

    /// Computes reconciled Session vs Setup budget breakdown for the Context Inspector.
    pub fn get_budget_breakdown(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        system_prompt_override: Option<&str>,
    ) -> ContextBudgetBreakdown {
        let (response_reserve_tokens, safety_slack_tokens) = self.get_reserves();
        let tools_tokens = self.estimate_tools_tokens(tools);
        let mut system_tokens = system_prompt_override
            .map(|s| self.estimate_tokens(s))
            .unwrap_or(0);
        let mut system_texts: Vec<&str> = match system_prompt_override {
            Some(s) => vec![s],
            None => Vec::new(),
        };
        let mut working_set_tokens = 0usize;
        let mut history_tokens = 0usize;
        let mut session_tokens = ContextSessionTokens::default();

        let mut item_totals: HashMap<String, ContextTopItem> = HashMap::new();
        let mut add_item = |kind: ContextTopItemKind, label: &str, tokens: usize| {
            let clean = truncate_chars(label.trim(), 80);
            if clean.is_empty() || tokens == 0 {
                return;
            }
            let key = format!("{}:{clean}", kind.as_str());
            if let Some(existing) = item_totals.get_mut(&key) {
                existing.tokens += tokens;
            } else {
                item_totals.insert(
                    key,
                    ContextTopItem {
                        kind,
                        label: clean.to_string(),
                        tokens,
                    },
                );
            }
        };

        let mut tool_call_meta: HashMap<String, (String, Map<String, Value>)> = HashMap::new();
        let mut last_single_tool: Option<(String, Map<String, Value>)> = None;

        for msg in messages {
            let raw_content = msg.content.as_str();
            let image_tokens = msg
                .images
                .as_ref()
                .map(|imgs| imgs.len() * IMAGE_TOKEN_ESTIMATE)
                .unwrap_or(0);
            let tool_calls_tokens = msg
                .tool_calls
                .as_ref()
                .and_then(|tcs| serde_json::to_string(tcs).ok())
                .map(|json| self.estimate_tokens(&json))
                .unwrap_or(0);

            if msg.role == MessageRole::Assistant {
                if let Some(tcs) = &msg.tool_calls {
                    last_single_tool = None;
                    for tc in tcs {
                        let parsed_args = parse_tool_call_args_map(&tc.function.arguments);
                        let meta = (tc.function.name.clone(), parsed_args);
                        if let Some(id) = &tc.id {
                            tool_call_meta.insert(id.clone(), meta.clone());
                        }
                        if tcs.len() == 1 {
                            last_single_tool = Some(meta);
                        }
                    }
                }
            }

            if msg.role == MessageRole::System {
                if system_prompt_override.is_none() {
                    system_tokens +=
                        self.estimate_tokens(raw_content) + image_tokens + tool_calls_tokens;
                    if !raw_content.is_empty() {
                        system_texts.push(raw_content);
                    }
                }
                continue;
            }

            let content_tokens = self.estimate_tokens(raw_content);
            let msg_tokens = content_tokens + image_tokens + tool_calls_tokens;
            let trimmed = raw_content.trim();

            let is_working_set = msg.role == MessageRole::Tool
                && !raw_content.is_empty()
                && !raw_content.starts_with("[Superseded ")
                && !raw_content.starts_with("[File inspection:")
                && (FILE_SIMPLE_HEADER_RE.is_match(trimmed) || EDIT_CONFIRM_RE.is_match(trimmed));

            if is_working_set {
                working_set_tokens += msg_tokens;
            } else {
                history_tokens += msg_tokens;
            }

            // Checkpoint / compacted summary blocks
            if trimmed.contains("<context_checkpoint>")
                || trimmed.starts_with("[SESSION CONTEXT RESTORED FROM COMPACT STATE]")
                || trimmed.starts_with("[RESUMPTION DIRECTIVE]")
                || trimmed.starts_with("[Superseded view_file")
                || trimmed.starts_with("[File inspection:")
            {
                session_tokens.checkpoint += msg_tokens;
                continue;
            }

            // Tool outputs -> files / shell / chat
            if msg.role == MessageRole::Tool {
                let matched = msg
                    .tool_call_id
                    .as_ref()
                    .and_then(|id| tool_call_meta.get(id))
                    .or(last_single_tool.as_ref());
                let tool_name = msg
                    .name
                    .as_deref()
                    .or_else(|| matched.map(|(n, _)| n.as_str()))
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let args = matched.map(|(_, a)| a);
                let file_header = FILE_SIMPLE_HEADER_RE
                    .captures(trimmed)
                    .and_then(|c| c.get(1))
                    .map(|m| m.as_str());
                let edit_header = EDIT_CONFIRM_RE
                    .captures(trimmed)
                    .and_then(|c| c.get(1))
                    .map(|m| m.as_str());

                if tool_name == "run_command" {
                    session_tokens.shell += msg_tokens;
                    let cmd_label = args
                        .and_then(|a| a.get("command"))
                        .and_then(Value::as_str)
                        .map(|s| WHITESPACE_RUN_RE.replace_all(s.trim(), " ").into_owned())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "run_command".to_string());
                    let short = truncate_chars(&cmd_label, 60);
                    add_item(ContextTopItemKind::Shell, short, msg_tokens);
                } else if is_file_tool_name(&tool_name)
                    || file_header.is_some()
                    || edit_header.is_some()
                {
                    session_tokens.files += msg_tokens;
                    let arg_path = args.and_then(|a| a.get("path")).and_then(Value::as_str);
                    let arg_query = args
                        .and_then(|a| a.get("query"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let arg_pattern = args
                        .and_then(|a| a.get("pattern"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let label = if let Some(p) = arg_path.filter(|s| !s.is_empty()) {
                        p.to_string()
                    } else if let Some(fh) = file_header {
                        fh.to_string()
                    } else if let Some(eh) = edit_header {
                        eh.to_string()
                    } else if let Some(q) = arg_query {
                        format!("{tool_name}: {q}")
                    } else if let Some(p) = arg_pattern {
                        format!("{tool_name}: {p}")
                    } else if !tool_name.is_empty() {
                        tool_name.clone()
                    } else {
                        "file".to_string()
                    };
                    add_item(ContextTopItemKind::File, &label, msg_tokens);
                } else {
                    session_tokens.chat += msg_tokens;
                    if !tool_name.is_empty() {
                        add_item(ContextTopItemKind::Tool, &tool_name, msg_tokens);
                    }
                }
                continue;
            }

            // Assistant messages: separate <think>...</think> blocks into `thinking`
            if msg.role == MessageRole::Assistant {
                let mut thinking_tokens = 0usize;
                for m in THINK_BLOCK_RE.find_iter(raw_content) {
                    thinking_tokens += self.estimate_tokens(m.as_str());
                }
                let capped_thinking = content_tokens.min(thinking_tokens);
                session_tokens.thinking += capped_thinking;
                session_tokens.chat += msg_tokens.saturating_sub(capped_thinking);
                continue;
            }

            session_tokens.chat += msg_tokens;
        }

        // Tool catalog items
        for t in tools {
            let params_len = serde_json::to_string(&t.parameters)
                .map(|s| s.chars().count())
                .unwrap_or(2);
            let t_chars = t.name.chars().count() + t.description.chars().count() + params_len;
            let t_tok = (t_chars as f64 / 2.5).ceil() as usize;
            if !t.name.is_empty() && t_tok > 0 {
                add_item(ContextTopItemKind::Tool, &t.name, t_tok);
            }
        }

        let joined_system = system_texts.join("\n\n");
        let parsed_sections = self.parse_system_sections(&joined_system, system_tokens);
        for ri in parsed_sections.rule_items {
            add_item(ri.kind, &ri.label, ri.tokens);
        }

        let setup_tokens = ContextSetupTokens {
            tool_catalog: tools_tokens,
            repo_map: parsed_sections.repo_map,
            rules: parsed_sections.rules,
            memory: parsed_sections.memory,
            system: parsed_sections.system,
            mcp: parsed_sections.mcp,
        };

        let mut top_items: Vec<ContextTopItem> = item_totals.into_values().collect();
        top_items.sort_by(|a, b| b.tokens.cmp(&a.tokens).then_with(|| a.label.cmp(&b.label)));
        top_items.truncate(MAX_TOP_ITEMS);

        let used_tokens = system_tokens + tools_tokens + history_tokens + working_set_tokens;
        let usable_total = self
            .max_tokens
            .saturating_sub(response_reserve_tokens)
            .saturating_sub(safety_slack_tokens);
        let free_budget_tokens = usable_total.saturating_sub(used_tokens);
        let available_for_conversation = self.get_available_context_budget(tools_tokens);
        let conversation_tokens = system_tokens + history_tokens + working_set_tokens;
        let utilization = if usable_total > 0 {
            used_tokens as f64 / usable_total as f64
        } else {
            1.0
        };

        ContextBudgetBreakdown {
            max_tokens: self.max_tokens,
            response_reserve_tokens,
            safety_slack_tokens,
            system_tokens,
            tools_tokens,
            history_tokens,
            working_set_tokens,
            used_tokens,
            free_budget_tokens,
            available_for_conversation,
            utilization,
            over_budget: used_tokens > usable_total,
            should_compact: conversation_tokens >= available_for_conversation,
            tokens_are_estimated: true,
            cache_hit_rate: self.aggregate_cache_hit_rate(),
            last_cache_hit_rate: self.last_cache_hit_rate,
            cached_tokens: self.last_cached_tokens,
            total_cached_tokens: self.total_cached_tokens,
            total_prompt_tokens: self.total_prompt_tokens,
            measured_usage: self.last_measured_usage,
            session_tokens,
            setup_tokens,
            turn_history: self.get_turn_history(),
            top_items,
            compaction_events: self.get_compaction_events(),
            compaction_dividers: self.get_compaction_dividers(),
        }
    }

    /// Returns a bounded, secret-redacted raw context snapshot for the Context Inspector Raw tab.
    pub fn build_raw_context_preview(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        max_chars_per_message: usize,
        max_messages: usize,
    ) -> RawContextPreview {
        let breakdown = self.get_budget_breakdown(messages, tools, None);
        let redacted = redact_secrets_from_messages(messages);

        let sys_msg = redacted
            .iter()
            .find(|m| m.role == MessageRole::System)
            .map(|m| m.content.as_str())
            .unwrap_or("");
        let sys_cap = max_chars_per_message.saturating_mul(2);
        let system = if sys_msg.chars().count() > sys_cap {
            format!(
                "{}\n... [truncated for preview]",
                truncate_chars(sys_msg, sys_cap)
            )
        } else {
            sys_msg.to_string()
        };

        let non_sys: Vec<&ChatMessage> = redacted
            .iter()
            .filter(|m| m.role != MessageRole::System)
            .collect();
        let keep = max_messages.max(1);
        let start = non_sys.len().saturating_sub(keep);
        let preview_msgs = non_sys[start..]
            .iter()
            .map(|m| {
                let len = m.content.chars().count();
                if len > max_chars_per_message {
                    RawContextMessagePreview {
                        role: m.role,
                        name: m.name.clone(),
                        content: format!(
                            "{}\n... [truncated for preview]",
                            truncate_chars(&m.content, max_chars_per_message)
                        ),
                        truncated: Some(true),
                    }
                } else {
                    RawContextMessagePreview {
                        role: m.role,
                        name: m.name.clone(),
                        content: m.content.clone(),
                        truncated: None,
                    }
                }
            })
            .collect();

        RawContextPreview {
            system,
            tool_names: tools.iter().map(|t| t.name.clone()).collect(),
            messages_count: messages.len(),
            breakdown,
            messages: preview_msgs,
        }
    }

    /// Exports a redacted JSON snapshot matching the Context Inspector Export action.
    pub fn export_inspector_json(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        include_raw_preview: bool,
    ) -> Result<String, serde_json::Error> {
        let breakdown = self.get_budget_breakdown(messages, tools, None);
        let raw_preview = if include_raw_preview {
            Some(self.build_raw_context_preview(messages, tools, 4000, 60))
        } else {
            None
        };
        let export = ContextInspectorExport {
            exported_at: iso8601_now_utc(),
            breakdown,
            stats: self.stats,
            task_state: self.task_state.clone(),
            raw_preview,
        };
        serde_json::to_string_pretty(&export)
    }

    /// Compresses large tool output deterministically, preserving exit codes,
    /// compiler diagnostics, stack traces, paths, line numbers, and assertions.
    pub fn compact_tool_output(&mut self, content: &str, max_len: usize) -> String {
        if content.is_empty() || content.chars().count() <= max_len {
            return content.to_string();
        }

        let lines: Vec<&str> = content.split('\n').collect();
        let mut critical_indices: BTreeSet<usize> = BTreeSet::new();

        for (idx, line) in lines.iter().enumerate() {
            if is_critical_line(line) {
                critical_indices.insert(idx);
                if idx + 1 < lines.len() {
                    critical_indices.insert(idx + 1);
                }
                if idx > 0 {
                    critical_indices.insert(idx - 1);
                }
            }
        }

        if !critical_indices.is_empty() {
            let head_count = 4.min(lines.len());
            let tail_count = 4.min(lines.len());
            for i in 0..head_count {
                critical_indices.insert(i);
            }
            for i in lines.len().saturating_sub(tail_count)..lines.len() {
                critical_indices.insert(i);
            }

            let mut output_parts: Vec<String> = Vec::new();
            let mut last_idx: Option<usize> = None;
            for idx in critical_indices {
                if let Some(prev) = last_idx {
                    if idx > prev + 1 {
                        output_parts
                            .push(format!("  ... [{} lines collapsed] ...", idx - prev - 1));
                    }
                }
                output_parts.push(lines[idx].to_string());
                last_idx = Some(idx);
            }

            let mut compacted_result = output_parts.join("\n");
            if compacted_result.chars().count() > max_len {
                let strict_budget = 200.max(max_len.saturating_sub(80));
                let mut kept_lines: Vec<String> = Vec::new();
                let mut used = 0usize;
                let mut dropped = 0usize;

                for line in &lines {
                    if !is_critical_line(line) {
                        continue;
                    }
                    let line_chars = line.chars().count();
                    let sep = usize::from(!kept_lines.is_empty());
                    let next = used + line_chars + sep;
                    if !kept_lines.is_empty() && next > strict_budget {
                        dropped += 1;
                        continue;
                    }
                    let kept = if line_chars > strict_budget {
                        truncate_chars(line, strict_budget).to_string()
                    } else {
                        (*line).to_string()
                    };
                    used = used + kept.chars().count() + sep;
                    kept_lines.push(kept);
                }

                if !kept_lines.is_empty() {
                    if dropped > 0 {
                        kept_lines.push(format!(
                            "  ... [{dropped} additional critical lines omitted] ..."
                        ));
                    }
                    compacted_result = kept_lines.join("\n");
                }
            }

            let res_len = compacted_result.chars().count();
            if res_len < content.chars().count() && res_len <= max_len + 80 {
                let saved = self
                    .estimate_tokens(content)
                    .saturating_sub(self.estimate_tokens(&compacted_result));
                if saved > 0 {
                    self.stats.tokens_saved_by_compression += saved;
                }
                return format!(
                    "[Compacted Output ({} lines total, preserving key errors & traces)]:\n{compacted_result}",
                    lines.len()
                );
            }
        }

        // Default head/tail split
        let total_chars = content.chars().count();
        let head_chars = (max_len as f64 * 0.6).floor() as usize;
        let tail_chars = (max_len as f64 * 0.3).floor() as usize;
        let head = truncate_chars(content, head_chars);
        let tail = truncate_tail_chars(content, tail_chars);
        let combined_sample = format!("{head}{tail}");
        let saved = self
            .estimate_tokens(content)
            .saturating_sub(self.estimate_tokens(&combined_sample));
        if saved > 0 {
            self.stats.tokens_saved_by_compression += saved;
        }
        let collapsed = total_chars.saturating_sub(head_chars + tail_chars);
        format!("[Output compacted: {head} ... [{collapsed} characters collapsed] ... {tail}]")
    }

    /// Truncates file-inspection outputs on a clean line boundary without ripping
    /// out middle lines on keywords like `error` or `warning` in source code.
    pub fn truncate_file_output(
        &mut self,
        content: &str,
        max_len: usize,
        tool_name: &str,
    ) -> String {
        let total_chars = content.chars().count();
        if content.is_empty() || total_chars <= max_len {
            return content.to_string();
        }

        let lines: Vec<&str> = content.split('\n').collect();
        let note_budget = 180usize;
        let target = 200.max(max_len.saturating_sub(note_budget));
        let mut kept: Vec<&str> = Vec::new();
        let mut used = 0usize;
        let mut last_line_number: Option<usize> = None;

        for line in &lines {
            let line_chars = line.chars().count();
            let sep = usize::from(!kept.is_empty());
            let next_len = used + line_chars + sep;
            if !kept.is_empty() && next_len > target {
                break;
            }
            if kept.is_empty() && line_chars > target {
                kept.push(truncate_chars(line, target));
                used = target;
                break;
            }
            kept.push(line);
            used = next_len;
            if let Some(cap) = LINE_NUM_PREFIX_RE.captures(line) {
                if let Some(m) = cap.get(1) {
                    if let Ok(n) = m.as_str().parse::<usize>() {
                        last_line_number = Some(n);
                    }
                }
            }
        }

        let remaining_chars = total_chars.saturating_sub(used);
        let joined = kept.join("\n");
        let saved = self
            .estimate_tokens(content)
            .saturating_sub(self.estimate_tokens(&joined));
        if saved > 0 {
            self.stats.tokens_saved_by_compression += saved;
        }

        let hint = match (tool_name == "view_file", last_line_number) {
            (true, Some(line_no)) => format!(
                "[Output truncated at line {line_no} ({remaining_chars} chars remaining) to fit tool budget. Call view_file with start_line={} to continue reading.]",
                line_no + 1
            ),
            _ => format!(
                "[Output truncated ({remaining_chars} chars remaining) to fit tool budget. Call view_file with start_line/end_line or search_code for specific sections.]"
            ),
        };

        format!("{joined}\n{hint}")
    }

    /// Discovers and caches high-level repository structure for 60s.
    pub fn get_repository_map(&mut self) -> RepositoryMap {
        if let (Some(map), Some(cached_at)) = (&self.repo_map, self.repo_map_cached_at) {
            if cached_at.elapsed().as_secs() < REPO_MAP_TTL_SECS {
                return map.clone();
            }
        }

        let mut map = RepositoryMap {
            project_type: "unknown".to_string(),
            ..Default::default()
        };

        let pkg_path = self.cwd.join("package.json");
        if let Ok(pkg_raw) = fs::read_to_string(&pkg_path) {
            if let Ok(pkg) = serde_json::from_str::<Value>(&pkg_raw) {
                map.project_type = "Node.js / TypeScript".to_string();
                map.package_manager = Some("npm".to_string());
                if let Some(main) = pkg.get("main").and_then(Value::as_str) {
                    map.entry_points.push(main.to_string());
                }
                if let Some(bin) = pkg.get("bin") {
                    if let Some(s) = bin.as_str() {
                        map.entry_points.push(s.to_string());
                    } else if let Some(obj) = bin.as_object() {
                        for v in obj.values() {
                            if let Some(s) = v.as_str() {
                                map.entry_points.push(s.to_string());
                            }
                        }
                    }
                }
                if let Some(scripts) = pkg.get("scripts").and_then(Value::as_object) {
                    for s in scripts.keys() {
                        map.build_commands.push(format!("npm run {s}"));
                    }
                }
                if let Some(deps) = pkg.get("dependencies").and_then(Value::as_object) {
                    for d in deps.keys().take(15) {
                        map.dependencies.push(d.clone());
                    }
                }
                map.config_files.push("package.json".to_string());
            }
        } else if self.cwd.join("Cargo.toml").is_file() {
            map.project_type = "Rust".to_string();
            map.package_manager = Some("cargo".to_string());
            map.build_commands.push("cargo build".to_string());
            map.build_commands.push("cargo test".to_string());
            map.config_files.push("Cargo.toml".to_string());
        }

        for dir in ["src", "lib", "tests", "test", "dist", "scripts"] {
            if self.cwd.join(dir).is_dir() {
                map.key_directories.push(dir.to_string());
            }
        }

        self.repo_map = Some(map.clone());
        self.repo_map_cached_at = Some(Instant::now());
        map
    }

    /// Tier 1 Compaction:
    /// 1. Replaces older `view_file` outputs ONLY when a later edit touched the same
    ///    file OR a later read covers the entire earlier line range (never superseding
    ///    disjoint or partially overlapping slices!).
    /// 2. Folds intermediate failed error traces to 5 lines + summary ONLY after
    ///    verification transitions to passed. Unresolved errors stay intact.
    pub fn prune_stale_tool_outputs(&mut self, messages: &mut [ChatMessage]) {
        if messages.is_empty() {
            return;
        }

        // 1. 1-based turn numbering
        let mut current_turn = 1usize;
        let mut has_encountered_assistant = false;
        let mut message_turns = Vec::with_capacity(messages.len());

        for (i, msg) in messages.iter().enumerate() {
            if msg.role == MessageRole::Assistant {
                if has_encountered_assistant {
                    current_turn += 1;
                }
                has_encountered_assistant = true;
            } else if msg.role == MessageRole::User && !has_encountered_assistant && i > 1 {
                current_turn += 1;
            }
            message_turns.push(current_turn);
        }

        // 2. Collect file reads and edits across all turns
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum EventKind {
            Read,
            Edit,
        }

        struct FileEvent {
            msg_index: usize,
            turn: usize,
            kind: EventKind,
            file_path: String,
            norm_path: String,
            start_line: Option<usize>,
            end_line: Option<usize>,
        }

        let mut file_events: Vec<FileEvent> = Vec::new();
        let mut last_assistant_tool_calls: Option<&[ToolCall]> = None;

        for (i, msg) in messages.iter().enumerate() {
            let turn = message_turns[i];
            if msg.role == MessageRole::Assistant {
                last_assistant_tool_calls = msg.tool_calls.as_deref();
            }

            let mut tool_call_name: Option<&str> = None;
            let mut tool_call_args: Option<Map<String, Value>> = None;

            if msg.role == MessageRole::Tool {
                if let Some(tcs) = last_assistant_tool_calls.filter(|s| !s.is_empty()) {
                    let matched_tc = if let Some(id) = msg.tool_call_id.as_deref() {
                        tcs.iter().find(|c| c.id.as_deref() == Some(id))
                    } else if tcs.len() == 1 {
                        Some(&tcs[0])
                    } else {
                        None
                    };
                    if let Some(tc) = matched_tc {
                        tool_call_name = Some(tc.function.name.as_str());
                        tool_call_args = Some(parse_tool_call_args_map(&tc.function.arguments));
                    }
                }
            }

            if msg.role == MessageRole::Tool && !msg.content.is_empty() {
                let trimmed = msg.content.trim();
                let mut is_read = false;
                let mut is_edit = false;
                let mut file_path = String::new();
                let mut start_line: Option<usize> = None;
                let mut end_line: Option<usize> = None;

                let view_header_cap = FILE_RANGE_HEADER_RE.captures(trimmed);
                let is_outline = tool_call_args
                    .as_ref()
                    .and_then(|a| a.get("outline"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                if tool_call_name == Some("view_file") && !is_outline {
                    if let Some(p) = tool_call_args
                        .as_ref()
                        .and_then(|a| a.get("path"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        is_read = true;
                        file_path = p.to_string();
                        if let Some(cap) = &view_header_cap {
                            start_line = cap.get(2).and_then(|m| m.as_str().parse().ok());
                            end_line = cap.get(3).and_then(|m| m.as_str().parse().ok());
                        } else if let Some(args) = &tool_call_args {
                            start_line = parse_opt_line_num(args, "start_line")
                                .or_else(|| parse_opt_line_num(args, "startLine"));
                            end_line = parse_opt_line_num(args, "end_line")
                                .or_else(|| parse_opt_line_num(args, "endLine"));
                        }
                    }
                } else if let Some(cap) = &view_header_cap {
                    is_read = true;
                    file_path = cap
                        .get(1)
                        .map(|m| m.as_str().to_string())
                        .unwrap_or_default();
                    start_line = cap.get(2).and_then(|m| m.as_str().parse().ok());
                    end_line = cap.get(3).and_then(|m| m.as_str().parse().ok());
                } else if let Some(cap) = FILE_SIMPLE_HEADER_RE.captures(trimmed) {
                    if !msg.content.contains("Successfully") {
                        is_read = true;
                        file_path = cap
                            .get(1)
                            .map(|m| m.as_str().to_string())
                            .unwrap_or_default();
                    }
                }

                if matches!(
                    tool_call_name,
                    Some("edit_file" | "write_file" | "multi_edit_file" | "patch_file")
                ) {
                    is_edit = true;
                    if let Some(args) = &tool_call_args {
                        file_path = args
                            .get("path")
                            .or_else(|| args.get("filePath"))
                            .or_else(|| args.get("file"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                    }
                } else if let Some(cap) = EDIT_CONFIRM_RE.captures(trimmed) {
                    is_edit = true;
                    file_path = cap
                        .get(1)
                        .map(|m| m.as_str().to_string())
                        .unwrap_or_default();
                } else if let Some(cap) = CHANGES_IN_RE.captures(&msg.content) {
                    is_edit = true;
                    file_path = cap
                        .get(1)
                        .map(|m| m.as_str().to_string())
                        .unwrap_or_default();
                }

                if (is_read || is_edit) && !file_path.is_empty() {
                    file_events.push(FileEvent {
                        msg_index: i,
                        turn,
                        kind: if is_edit {
                            EventKind::Edit
                        } else {
                            EventKind::Read
                        },
                        norm_path: normalize_event_path(&file_path),
                        file_path,
                        start_line,
                        end_line,
                    });
                }
            }
        }

        // Supersede earlier reads ONLY if a later edit modified the file OR a later read
        // covers the ENTIRE earlier line range.
        for r in 0..file_events.len() {
            if file_events[r].kind != EventKind::Read {
                continue;
            }
            let read_event = &file_events[r];
            let mut latest_superseding_turn: Option<usize> = None;

            for later_event in &file_events[r + 1..] {
                if later_event.norm_path != read_event.norm_path {
                    continue;
                }
                match later_event.kind {
                    EventKind::Edit => {
                        latest_superseding_turn = Some(later_event.turn);
                    }
                    EventKind::Read => {
                        let later_covers_earlier =
                            if later_event.start_line.is_none() && later_event.end_line.is_none() {
                                // A full-file read supersedes an earlier read of the same file.
                                true
                            } else if let (Some(read_start), Some(later_start)) =
                                (read_event.start_line, later_event.start_line)
                            {
                                let read_end = read_event.end_line.unwrap_or(usize::MAX);
                                let later_end = later_event.end_line.unwrap_or(usize::MAX);
                                later_start <= read_start && later_end >= read_end
                            } else {
                                false
                            };
                        if later_covers_earlier {
                            latest_superseding_turn = Some(later_event.turn);
                        }
                    }
                }
            }

            if let Some(superseding_turn) = latest_superseding_turn {
                let target_msg = &mut messages[read_event.msg_index];
                let replacement = format!(
                    "[Superseded view_file of {}; latest state is in turn #{superseding_turn}]",
                    read_event.file_path
                );
                if target_msg.content != replacement
                    && !target_msg.content.starts_with("[Superseded view_file")
                {
                    let saved = self
                        .estimate_tokens(&target_msg.content)
                        .saturating_sub(self.estimate_tokens(&replacement));
                    target_msg.content = replacement;
                    if saved > 0 {
                        self.stats.tokens_avoided_by_deduplication += saved;
                    }
                }
            }
        }

        // 3. Error trace folding: once verification passes, compress earlier resolved traces.
        let mut pass_index: Option<usize> = self
            .task_state
            .last_verification
            .as_ref()
            .filter(|v| v.passed)
            .map(|_| messages.len());

        for (i, msg) in messages.iter().enumerate() {
            if VERIF_PASSED_MSG_RE.is_match(&msg.content)
                || (msg.role == MessageRole::Tool && CMD_EXITED_ZERO_RE.is_match(&msg.content))
            {
                pass_index = Some(i);
                break;
            }
        }

        if let Some(limit) = pass_index {
            for msg in messages.iter_mut().take(limit) {
                if msg.role != MessageRole::Tool || msg.content.is_empty() {
                    continue;
                }
                if msg.content.starts_with("[Superseded")
                    || msg.content.contains("[Remaining")
                    || msg.content.contains("[Compacted Output")
                {
                    continue;
                }
                let is_error_output = ERROR_OUTPUT_HEAD_RE.is_match(&msg.content)
                    && (ERROR_OUTPUT_STRUCT_RE.is_match(&msg.content)
                        || EXITED_NONZERO_RE.is_match(&msg.content));
                if is_error_output {
                    let lines: Vec<&str> = msg.content.split('\n').collect();
                    if lines.len() > 5 {
                        let head_lines = lines[..5].join("\n");
                        let folded_count = lines.len() - 5;
                        let replacement = format!(
                            "{head_lines}\n[Remaining {folded_count} lines of resolved error trace folded; verification subsequently passed]"
                        );
                        let saved = self
                            .estimate_tokens(&msg.content)
                            .saturating_sub(self.estimate_tokens(&replacement));
                        msg.content = replacement;
                        if saved > 0 {
                            self.stats.tokens_saved_by_compression += saved;
                        }
                    }
                }
            }
        }
    }

    /// Generates a structured `<context_checkpoint>` XML block preserving goal,
    /// active constraints, completed milestones, pending ops, working set files,
    /// key decisions, and unresolved errors.
    pub fn generate_checkpoint(&mut self, synthesized_findings: Option<&str>) -> String {
        let mut parts = vec!["<context_checkpoint>".to_string()];

        // 1. Active Goal & Constraints
        parts.push("### Active Goal & Constraints".to_string());
        let goal = if self.task_state.objective.is_empty() {
            "Not specified"
        } else {
            self.task_state.objective.as_str()
        };
        if let Some(sub) = &self.task_state.current_subtask {
            parts.push(format!("Goal: {goal}\nCurrent Subtask: {sub}"));
        } else {
            parts.push(format!("Goal: {goal}"));
        }
        if !self.task_state.active_constraints.is_empty() {
            parts.push("Active Constraints:".to_string());
            for c in &self.task_state.active_constraints {
                parts.push(format!("- {c}"));
            }
        }

        // 2. Completed Milestones & Verified Edits
        parts.push("\n### Completed Milestones & Verified Edits".to_string());
        if !self.task_state.completed_objectives.is_empty() {
            parts.push("Completed Milestones:".to_string());
            for obj in &self.task_state.completed_objectives {
                parts.push(format!("- {obj}"));
            }
        } else {
            parts.push("Completed Milestones: None".to_string());
        }
        if !self.task_state.pending_objectives.is_empty() {
            parts.push("Pending Operations:".to_string());
            for p in &self.task_state.pending_objectives {
                parts.push(format!("- {p}"));
            }
        }
        if let Some(verif) = &self.task_state.last_verification {
            parts.push(format!("Verification Status: {}", verif.summary));
        } else {
            parts.push("Verification Status: Not run".to_string());
        }

        // 3. Working Set Files & Recent Edits
        parts.push("\n### Working Set Files".to_string());
        if !self.task_state.relevant_files.is_empty() {
            for f in &self.task_state.relevant_files {
                parts.push(format!("- {f}"));
            }
        } else {
            parts.push("- None".to_string());
        }
        if !self.task_state.recent_edits.is_empty() {
            parts.push("Recent Edits:".to_string());
            for f in &self.task_state.recent_edits {
                parts.push(format!("- edited: {f}"));
            }
        }

        // 4. Key Decisions & Rejected Approaches
        parts.push("\n### Key Decisions & Rejected Approaches".to_string());
        if !self.durable_decisions.is_empty() {
            parts.push("Key Decisions:".to_string());
            for d in &self.durable_decisions {
                parts.push(format!("- {d}"));
            }
        } else {
            parts.push("Key Decisions: None".to_string());
        }
        if !self.task_state.unresolved_errors.is_empty() {
            parts.push("Rejected Approaches / Errors:".to_string());
            for err in &self.task_state.unresolved_errors {
                parts.push(format!("- {err}"));
            }
        } else {
            parts.push("Rejected Approaches / Errors: None".to_string());
        }

        if let Some(findings) = synthesized_findings.filter(|s| !s.is_empty()) {
            parts.push(format!("\nSynthesized Findings: {findings}"));
        }

        parts.push("</context_checkpoint>".to_string());
        let result = parts.join("\n");
        self.latest_checkpoint = result.clone();
        result
    }

    pub fn get_latest_checkpoint(&mut self) -> String {
        if !self.latest_checkpoint.is_empty() {
            self.latest_checkpoint.clone()
        } else {
            self.generate_checkpoint(None)
        }
    }

    /// Tier 2 Compaction returning `(messages, modified)` so callers can preserve
    /// exact prefix-stability when no compaction or deduplication occurred.
    pub fn compact_with_status(
        &mut self,
        messages: &[ChatMessage],
        options: &CompactOptions,
    ) -> (Vec<ChatMessage>, bool) {
        if messages.is_empty() {
            return (Vec::new(), false);
        }

        if let Some(goal) = &options.active_goal {
            if !goal.is_empty() {
                self.set_objective(goal.clone());
            }
        }

        let budget = self.get_available_context_budget(options.tool_overhead);
        self.stats.budget_tokens = budget;

        let mut working = messages.to_vec();
        let before_dedup = self.stats.tokens_avoided_by_deduplication;
        let before_comp = self.stats.tokens_saved_by_compression;

        // Step 0: Tier 1 stale tool output pruning
        self.prune_stale_tool_outputs(&mut working);
        let tier1_changed = self.stats.tokens_avoided_by_deduplication != before_dedup
            || self.stats.tokens_saved_by_compression != before_comp;

        // Preserve recent edits before folding
        if options.preserve_recent_edits {
            for m in &working {
                if m.role == MessageRole::Tool && !m.content.is_empty() {
                    if let Some(cap) = EDIT_CONFIRM_RE.captures(m.content.trim()) {
                        if let Some(raw_path) = cap.get(1) {
                            let norm = self.normalize_path(raw_path.as_str());
                            if !self.task_state.recent_edits.contains(&norm) {
                                self.task_state.recent_edits.push(norm);
                            }
                        }
                    }
                }
            }
        }

        let total_tokens = self.estimate_messages_tokens(&working);
        self.stats.total_tokens_estimated = total_tokens;

        // Check for duplicate non-status tool outputs
        let mut has_duplicate_tools = false;
        let mut seen = HashSet::new();
        for m in &working {
            if m.role == MessageRole::Tool
                && !m.content.trim().is_empty()
                && !VERIF_STATUS_EXEMPT_RE.is_match(m.content.trim())
            {
                let hash = sha256_hex(m.content.as_bytes());
                if !seen.insert(hash) {
                    has_duplicate_tools = true;
                    break;
                }
            }
        }

        // Prefix-stability check: below budget, never fold history or evict file reads
        if total_tokens <= budget {
            if !has_duplicate_tools {
                return (working, tier1_changed);
            }
            let dedup_changed = self.dedupe_tool_outputs(&mut working, 0);
            return (working, tier1_changed || dedup_changed);
        }

        self.stats.compaction_runs += 1;

        // Preserve initial user prompt objective (Layer B)
        if self.task_state.objective.is_empty() {
            if let Some(user_msg) = working.iter().find(|m| m.role == MessageRole::User) {
                self.task_state.objective = truncate_chars(&user_msg.content, 500).to_string();
            }
        }

        // Record any unresolved error traces present before folding so they survive in checkpoint
        let has_pass = self
            .task_state
            .last_verification
            .as_ref()
            .is_some_and(|v| v.passed)
            || working.iter().any(|m| {
                VERIF_PASSED_MSG_RE.is_match(&m.content)
                    || (m.role == MessageRole::Tool && CMD_EXITED_ZERO_RE.is_match(&m.content))
            });
        if !has_pass {
            let preserve_last = 2usize;
            let end_idx = working.len().saturating_sub(preserve_last);
            for m in working.iter().take(end_idx) {
                if m.role == MessageRole::Tool
                    && ERROR_OUTPUT_HEAD_RE.is_match(&m.content)
                    && (ERROR_OUTPUT_STRUCT_RE.is_match(&m.content)
                        || EXITED_NONZERO_RE.is_match(&m.content))
                {
                    let line = extract_top_error_line(&m.content);
                    if !line.is_empty() && !self.task_state.unresolved_errors.contains(&line) {
                        self.task_state.unresolved_errors.push(line);
                    }
                }
            }
        }

        // Step 1: Deduplicate identical tool outputs keeping newest copy
        self.dedupe_tool_outputs(&mut working, 1);

        // Step 2: Compress older tool outputs & evict older view_file raw lines
        let preserve_last = 2usize;
        let end_idx = working.len().saturating_sub(preserve_last);
        for msg in working.iter_mut().take(end_idx).skip(1) {
            if msg.role == MessageRole::Tool && !msg.content.is_empty() {
                if let Some(cap) = FILE_RANGE_HEADER_RE.captures(&msg.content) {
                    let fp = cap.get(1).map(|m| m.as_str()).unwrap_or("");
                    let s_l = cap.get(2).map(|m| m.as_str()).unwrap_or("1");
                    let e_l = cap.get(3).map(|m| m.as_str()).unwrap_or("1");
                    let t_l = cap.get(4).map(|m| m.as_str()).unwrap_or("1");
                    msg.content = format!(
                        "[File inspection: {fp} (lines {s_l}-{e_l} of {t_l}) raw lines were dropped from context to save space. Call view_file again if you need the contents]"
                    );
                } else if msg.content.chars().count() > 500 {
                    let raw = std::mem::take(&mut msg.content);
                    msg.content = self.compact_tool_output(&raw, 500);
                }
            } else if msg.role == MessageRole::Assistant && msg.content.chars().count() > 600 {
                let preview = WHITESPACE_RUN_RE
                    .replace_all(truncate_chars(&msg.content, 250), " ")
                    .into_owned();
                msg.content =
                    format!("{preview}...\n[Older assistant thought compacted for token budget]");
            }
        }

        // Step 3: Fold older middle turns into <context_checkpoint> if still over budget or long
        let mut current_tokens = self.estimate_messages_tokens(&working);
        if (current_tokens > budget || working.len() > options.keep_recent_messages + 2)
            && working.len() > 4
        {
            let checkpoint_xml = self.generate_checkpoint(options.synthesized_findings.as_deref());
            let mut folded_content =
                format!("[SESSION CONTEXT RESTORED FROM COMPACT STATE]\n{checkpoint_xml}");
            if let Some(findings) = options
                .synthesized_findings
                .as_deref()
                .filter(|s| !s.is_empty())
            {
                folded_content =
                    format!("WORKING FINDINGS & SYNTHESIS:\n{findings}\n\n{folded_content}");
            }

            let system_msg = working[0].clone();
            let initial_user_idx = working.iter().position(|m| m.role == MessageRole::User);
            let initial_user = initial_user_idx
                .map(|idx| working[idx].clone())
                .unwrap_or_else(|| ChatMessage {
                    role: MessageRole::User,
                    content: self.task_state.objective.clone(),
                    images: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });

            let mut window_start =
                1.max(working.len().saturating_sub(options.keep_recent_messages));
            while window_start > 1 && working[window_start].role == MessageRole::Tool {
                window_start -= 1;
            }

            let mut initial_user_excluded = false;
            let recent_window: Vec<ChatMessage> = working
                .iter()
                .enumerate()
                .skip(window_start)
                .filter_map(|(idx, m)| {
                    if idx == 0 || m.role == MessageRole::System {
                        return None;
                    }
                    if initial_user_idx == Some(idx) {
                        return None;
                    }
                    if !initial_user_excluded
                        && m.role == MessageRole::User
                        && m.content == initial_user.content
                    {
                        initial_user_excluded = true;
                        return None;
                    }
                    Some(m.clone())
                })
                .collect();

            let mut pruned = Vec::with_capacity(3 + recent_window.len());
            pruned.push(system_msg);
            pruned.push(initial_user);
            pruned.push(ChatMessage {
                role: MessageRole::User,
                content: folded_content,
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            });
            pruned.extend(recent_window);

            working = pruned;
            current_tokens = self.estimate_messages_tokens(&working);
            if current_tokens <= budget {
                return (working, true);
            }
        }

        // Step 4: Emergency ceiling guard
        // Protect system prompt (index 0), initial user goal (index 1), and structured
        // `<context_checkpoint>` messages from keyword-stripping compaction so active
        // constraints, pending ops, decisions, and unresolved errors survive intact.
        current_tokens = self.estimate_messages_tokens(&working);
        if current_tokens > budget {
            let per_msg_cap = 400.max((budget * 2) / working.len().max(1));
            for (idx, msg) in working.iter_mut().enumerate().skip(1) {
                let is_goal = idx == 1 && msg.role == MessageRole::User;
                let is_checkpoint = msg.content.contains("<context_checkpoint>");
                if is_goal || is_checkpoint {
                    continue;
                }
                if msg.content.chars().count() > per_msg_cap {
                    let raw = std::mem::take(&mut msg.content);
                    msg.content = self.compact_tool_output(&raw, per_msg_cap);
                }
            }

            current_tokens = self.estimate_messages_tokens(&working);
            if current_tokens > budget {
                let marker = " [... truncated for budget]";
                let marker_chars = marker.chars().count();
                let mut indices: Vec<usize> = working
                    .iter()
                    .enumerate()
                    .filter(|(idx, m)| {
                        *idx > 0
                            && m.role != MessageRole::System
                            && m.content.chars().count() > marker_chars + 16
                    })
                    .map(|(idx, _)| idx)
                    .collect();

                // Trim ordinary bulky messages (0) before checkpoint (1) and initial goal (2).
                let trim_priority = |idx: usize, m: &ChatMessage| -> u8 {
                    if idx == 1 && m.role == MessageRole::User {
                        2
                    } else if m.content.contains("<context_checkpoint>") {
                        1
                    } else {
                        0
                    }
                };
                indices.sort_by(|&a, &b| {
                    let pa = trim_priority(a, &working[a]);
                    let pb = trim_priority(b, &working[b]);
                    pa.cmp(&pb).then_with(|| {
                        working[b]
                            .content
                            .chars()
                            .count()
                            .cmp(&working[a].content.chars().count())
                    })
                });

                for idx in indices {
                    current_tokens = self.estimate_messages_tokens(&working);
                    if current_tokens <= budget {
                        break;
                    }
                    let msg_len = working[idx].content.chars().count();
                    let excess_tokens = current_tokens.saturating_sub(budget);
                    let min_keep = msg_len.min(60);
                    let max_cut = msg_len.saturating_sub(min_keep);
                    let chars_to_cut =
                        max_cut.min(64.max((excess_tokens as f64 * 3.0).ceil() as usize));
                    if chars_to_cut == 0 {
                        continue;
                    }
                    let keep_len = msg_len.saturating_sub(chars_to_cut + marker_chars);
                    let before = self.estimate_tokens(&working[idx].content);
                    let truncated = truncate_chars(&working[idx].content, keep_len)
                        .trim_end()
                        .to_string();
                    working[idx].content = format!("{truncated}{marker}");
                    let saved = before.saturating_sub(self.estimate_tokens(&working[idx].content));
                    if saved > 0 {
                        self.stats.tokens_saved_by_compression += saved;
                    }
                }
            }
        }

        (working, true)
    }

    pub fn compact(
        &mut self,
        messages: &[ChatMessage],
        options: &CompactOptions,
    ) -> Vec<ChatMessage> {
        self.compact_with_status(messages, options).0
    }

    pub fn compact_messages(
        &mut self,
        messages: &[ChatMessage],
        synthesized_findings: Option<&str>,
    ) -> Vec<ChatMessage> {
        let options = CompactOptions {
            synthesized_findings: synthesized_findings.map(ToOwned::to_owned),
            ..Default::default()
        };
        self.compact(messages, &options)
    }

    /// Runs on-demand compaction (Context Inspector Compact button) and records a
    /// [`ContextCompactionEvent`].
    pub fn force_compact(
        &mut self,
        messages: &mut Vec<ChatMessage>,
        tools: &[ToolDefinitionSchema],
        keep_recent_messages: usize,
        synthesized_findings: Option<&str>,
    ) -> ForceCompactResult {
        let tool_tokens = self.estimate_tools_tokens(tools);
        let before_tokens = self.estimate_messages_tokens(messages);
        let runs_before = self.stats.compaction_runs;
        let objective = if self.task_state.objective.is_empty() {
            None
        } else {
            Some(self.task_state.objective.clone())
        };

        let opts = CompactOptions {
            keep_recent_messages,
            synthesized_findings: synthesized_findings.map(ToOwned::to_owned),
            tool_overhead: tool_tokens,
            active_goal: objective,
            preserve_recent_edits: true,
        };
        let (pruned, modified) = self.compact_with_status(messages, &opts);
        if modified {
            *messages = pruned;
        }

        let mut after_tokens = self.estimate_messages_tokens(messages);
        // Manual compaction can fold history even when below automatic threshold.
        if after_tokens >= before_tokens && messages.len() > 6 {
            let keep_recent = keep_recent_messages.clamp(1, 4);
            let checkpoint_xml = self.generate_checkpoint(synthesized_findings);
            let folded = format!("[SESSION CONTEXT RESTORED FROM COMPACT STATE]\n{checkpoint_xml}");
            let sys = messages[0].clone();
            let init_user_idx = messages.iter().position(|m| m.role == MessageRole::User);
            let init_user = init_user_idx
                .map(|i| messages[i].clone())
                .unwrap_or_else(|| ChatMessage {
                    role: MessageRole::User,
                    content: self.task_state.objective.clone(),
                    images: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });
            let mut win_start = 1.max(messages.len().saturating_sub(keep_recent));
            while win_start > 1 && messages[win_start].role == MessageRole::Tool {
                win_start -= 1;
            }
            let tail: Vec<ChatMessage> = messages
                .iter()
                .enumerate()
                .skip(win_start)
                .filter(|(i, m)| {
                    *i != 0 && m.role != MessageRole::System && init_user_idx != Some(*i)
                })
                .map(|(_, m)| m.clone())
                .collect();
            let mut rebuilt = Vec::with_capacity(3 + tail.len());
            rebuilt.push(sys);
            rebuilt.push(init_user);
            rebuilt.push(ChatMessage {
                role: MessageRole::User,
                content: folded,
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            });
            rebuilt.extend(tail);
            *messages = rebuilt;
            self.stats.compaction_runs += 1;
            after_tokens = self.estimate_messages_tokens(messages);
        }

        let turn = self
            .turn_history
            .last()
            .map(|t| t.turn)
            .unwrap_or(self.stats.compaction_runs as u64);
        let event = self.record_compaction_event(turn, before_tokens, after_tokens, None);
        let compacted = after_tokens < before_tokens || self.stats.compaction_runs > runs_before;
        let breakdown = self.get_budget_breakdown(messages, tools, None);

        ForceCompactResult {
            before_tokens,
            after_tokens,
            compacted,
            event,
            breakdown,
        }
    }

    /// Replaces older duplicate tool outputs with a short note while ALWAYS keeping the newest copy.
    fn dedupe_tool_outputs(&mut self, msgs: &mut [ChatMessage], start_idx: usize) -> bool {
        let mut seen = HashSet::new();
        let mut changed = false;
        if msgs.len() <= start_idx {
            return false;
        }
        for i in (start_idx..msgs.len()).rev() {
            let msg = &mut msgs[i];
            if msg.role != MessageRole::Tool || msg.content.trim().is_empty() {
                continue;
            }
            if VERIF_STATUS_EXEMPT_RE.is_match(msg.content.trim()) {
                continue;
            }
            let hash = sha256_hex(msg.content.as_bytes());
            if !seen.insert(hash) {
                let tokens_saved = self.estimate_tokens(&msg.content).saturating_sub(15);
                if tokens_saved > 0 {
                    self.stats.tokens_avoided_by_deduplication += tokens_saved;
                }
                msg.content = "[Identical output appears again later in this conversation; omitted here to save context]".to_string();
                changed = true;
            }
        }
        changed
    }

    fn parse_system_sections(
        &self,
        system_text: &str,
        total_system_tokens: usize,
    ) -> ParsedSystemSections {
        let mut rule_items = Vec::new();
        if total_system_tokens == 0 {
            return ParsedSystemSections {
                rule_items,
                ..Default::default()
            };
        }

        // Extract `## Guidelines (<source>):\n...` sections up to next `## ` or `Your core principles:`
        let mut parsed_rules = 0usize;
        for cap in GUIDELINE_SECTION_RE.captures_iter(system_text) {
            if let (Some(full), Some(source_m)) = (cap.get(0), cap.get(1)) {
                let section = slice_until_section_end(system_text, full.start(), full.end());
                let body_tokens = self.estimate_tokens(section);
                parsed_rules += body_tokens;
                rule_items.push(ContextTopItem {
                    kind: ContextTopItemKind::Rule,
                    label: source_m.as_str().trim().to_string(),
                    tokens: body_tokens,
                });
            }
        }

        let extract_section_tokens = |re: &Regex| -> usize {
            re.find(system_text)
                .map(|m| {
                    let section = slice_until_section_end(system_text, m.start(), m.end());
                    self.estimate_tokens(section)
                })
                .unwrap_or(0)
        };

        let parsed_repo_map = extract_section_tokens(&REPO_MAP_HEADER_RE);
        let parsed_memory = extract_section_tokens(&MEMORY_HEADER_RE);
        let parsed_mcp = extract_section_tokens(&MCP_HEADER_RE);

        let hints = self.system_section_hints.unwrap_or_default();
        let mut repo_map = hints.repo_map.unwrap_or(parsed_repo_map);
        let mut rules = hints.rules.unwrap_or(parsed_rules);
        let mut memory = hints.memory.unwrap_or(parsed_memory);
        let mut mcp = hints.mcp.unwrap_or(parsed_mcp);

        let sum_sections = repo_map + rules + memory + mcp;
        if sum_sections > total_system_tokens && sum_sections > 0 {
            let scale = total_system_tokens as f64 / sum_sections as f64;
            repo_map = (repo_map as f64 * scale).floor() as usize;
            rules = (rules as f64 * scale).floor() as usize;
            memory = (memory as f64 * scale).floor() as usize;
            mcp = (mcp as f64 * scale).floor() as usize;
        }
        let system = total_system_tokens.saturating_sub(repo_map + rules + memory + mcp);

        ParsedSystemSections {
            repo_map,
            rules,
            memory,
            mcp,
            system,
            rule_items,
        }
    }

    fn normalize_path(&self, p: &str) -> String {
        let candidate = {
            let path = Path::new(p);
            if path.is_absolute() {
                path.to_path_buf()
            } else {
                self.cwd.join(path)
            }
        };
        let norm_cwd = lexical_normalize(&self.cwd);
        let norm_cand = lexical_normalize(&candidate);
        let rel = diff_relative_path(&norm_cand, &norm_cwd).unwrap_or(norm_cand);
        rel.to_string_lossy().replace('\\', "/")
    }
}

#[derive(Default)]
struct ParsedSystemSections {
    repo_map: usize,
    rules: usize,
    memory: usize,
    mcp: usize,
    system: usize,
    rule_items: Vec<ContextTopItem>,
}

// --- Pure helpers ---

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn is_file_tool_name(name: &str) -> bool {
    matches!(
        name,
        "view_file"
            | "batch_read_files"
            | "edit_file"
            | "write_file"
            | "multi_edit_file"
            | "semantic_search"
            | "search_code"
            | "list_dir"
            | "patch_file"
    )
}

fn is_critical_line(line: &str) -> bool {
    let trimmed = line.trim();
    CRITICAL_KEYWORD_RE.is_match(trimmed)
        || STACK_FRAME_RE.is_match(trimmed)
        || LINE_COL_RE.is_match(trimmed)
        || trimmed.starts_with("> ")
}

fn extract_top_error_line(output: &str) -> String {
    let lines: Vec<&str> = output.split('\n').collect();
    for line in &lines {
        let t = line.trim();
        if TOP_ERROR_LINE_RE.is_match(t) {
            return truncate_chars(t, 200).to_string();
        }
    }
    let fallback = lines
        .first()
        .map(|l| truncate_chars(l.trim(), 200))
        .unwrap_or("");
    if fallback.is_empty() {
        "Unknown verification error".to_string()
    } else {
        fallback.to_string()
    }
}

fn parse_tool_call_args_map(args: &ToolCallArguments) -> Map<String, Value> {
    match args {
        ToolCallArguments::Value(Value::Object(map)) => map.clone(),
        ToolCallArguments::String(s) => serde_json::from_str::<Value>(s)
            .ok()
            .and_then(|v| match v {
                Value::Object(map) => Some(map),
                _ => None,
            })
            .unwrap_or_default(),
        _ => Map::new(),
    }
}

fn parse_opt_line_num(args: &Map<String, Value>, key: &str) -> Option<usize> {
    match args.get(key)? {
        Value::Number(n) => n.as_u64().map(|v| v as usize),
        Value::String(s) => s.trim().parse::<usize>().ok(),
        _ => None,
    }
}

fn normalize_event_path(p: &str) -> String {
    let mut s = p.trim().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    s.to_ascii_lowercase()
}

fn slice_until_section_end(text: &str, start: usize, body_start: usize) -> &str {
    let rest = &text[body_start..];
    let mut end_offset = rest.len();
    if let Some(pos) = rest.find("\n## ") {
        end_offset = end_offset.min(pos);
    }
    if let Some(pos) = rest.find("\nYour core principles:") {
        end_offset = end_offset.min(pos);
    }
    &text[start..body_start + end_offset]
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn truncate_tail_chars(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let start_char = total - max_chars;
    match s.char_indices().nth(start_char) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn diff_relative_path(target: &Path, base: &Path) -> Option<PathBuf> {
    let t_comps: Vec<Component<'_>> = target.components().collect();
    let b_comps: Vec<Component<'_>> = base.components().collect();
    let mut i = 0usize;
    while i < t_comps.len() && i < b_comps.len() && t_comps[i] == b_comps[i] {
        i += 1;
    }
    if i == 0 && cfg!(windows) {
        return None;
    }
    let mut result = PathBuf::new();
    for comp in &b_comps[i..] {
        if matches!(comp, Component::Normal(_)) {
            result.push("..");
        }
    }
    for comp in &t_comps[i..] {
        result.push(comp.as_os_str());
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ToolCallFunction, ToolParameters};
    use serde_json::json;

    fn sys_msg(content: &str) -> ChatMessage {
        ChatMessage {
            role: MessageRole::System,
            content: content.to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }

    fn user_msg(content: &str) -> ChatMessage {
        ChatMessage {
            role: MessageRole::User,
            content: content.to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }

    fn assistant_msg(content: &str, tool_calls: Option<Vec<ToolCall>>) -> ChatMessage {
        ChatMessage {
            role: MessageRole::Assistant,
            content: content.to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls,
        }
    }

    fn tool_msg(content: &str, tool_call_id: Option<&str>, name: Option<&str>) -> ChatMessage {
        ChatMessage {
            role: MessageRole::Tool,
            content: content.to_string(),
            images: None,
            name: name.map(ToOwned::to_owned),
            tool_call_id: tool_call_id.map(ToOwned::to_owned),
            tool_calls: None,
        }
    }

    fn tc(id: &str, name: &str, args: Value) -> ToolCall {
        ToolCall {
            id: Some(id.to_string()),
            call_type: Some("function".to_string()),
            function: ToolCallFunction {
                name: name.to_string(),
                arguments: ToolCallArguments::Value(args),
            },
        }
    }

    #[test]
    fn compact_tool_output_preserves_critical_stack_traces_and_errors() {
        let mut cm = ContextManager::new(500, ".");
        let error_output = format!(
            "\n> test-project@1.0.0 test\n> tsc --noEmit\n\nsrc/agent/auth.ts:14:25 - error TS2339: Property 'verifyToken' does not exist on type 'AuthService'.\n  14 const token = authService.verifyToken(req.headers.auth);\n                               ~~~~~~~~~~~\nsrc/agent/auth.ts:28:10 - error TS2304: Cannot find name 'JwtPayload'.\n  28 interface Decoded extends JwtPayload {{}}\n                               ~~~~~~~~~~\n\nFound 2 errors in 2 files.\nErrors  Files\n     2  src/agent/auth.ts:14\n{}",
            "Extra verbose build logging line\n".repeat(40)
        );

        let compacted = cm.compact_tool_output(&error_output, 400);
        assert!(compacted.contains("TS2339"));
        assert!(compacted.contains("TS2304"));
        assert!(compacted.contains("auth.ts:14"));
        assert!(compacted.contains("verifyToken"));
        assert!(compacted.len() < error_output.len());
    }

    #[test]
    fn compact_tool_output_stays_bounded_when_every_line_is_critical() {
        let mut cm = ContextManager::new(32768, ".");
        let noisy_errors: String = (0..120)
            .map(|i| format!("ERROR line {i}: something failed in module_{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let max_len = 900;
        let compacted = cm.compact_tool_output(&noisy_errors, max_len);
        assert!(compacted.len() < noisy_errors.len());
        assert!(compacted.chars().count() <= max_len + 160);
        assert!(compacted.contains("ERROR line 0"));
    }

    #[test]
    fn compact_messages_respects_budget_and_prefix_stability() {
        let mut cm_small = ContextManager::new(1000, ".");
        let messages = vec![
            sys_msg("You are Locode CLI."),
            user_msg("Run test suite"),
            tool_msg(
                &format!(
                    "TypeError: Cannot read properties of undefined (reading \"id\")\n  at getUser (src/user.ts:42:15)\n{}",
                    "Filler log line\n".repeat(50)
                ),
                None,
                None,
            ),
            assistant_msg("I will analyze the error and fix it.", None),
            user_msg("Please proceed"),
        ];
        let compacted = cm_small.compact_messages(&messages, None);
        assert_eq!(compacted.len(), 5);
        assert!(compacted[2].content.contains("TypeError"));
        assert!(compacted[2].content.contains("src/user.ts:42"));

        // Prefix stability under budget
        let mut cm_big = ContextManager::new(8192, ".");
        let small_msgs = vec![
            sys_msg("You are Locode CLI."),
            user_msg("Read package.json"),
            tool_msg("{\"name\": \"test\"}", None, None),
            assistant_msg("Package name is test.", None),
        ];
        let (result, modified) =
            cm_big.compact_with_status(&small_msgs, &CompactOptions::default());
        assert!(!modified, "Below-budget clean history must not mutate");
        assert_eq!(result, small_msgs);
    }

    #[test]
    fn folds_retain_synthesized_findings_constraints_pending_ops_and_errors() {
        let mut cm = ContextManager::new(500, ".");
        cm.add_constraint("Never modify Cargo.lock");
        cm.add_pending_objective("Re-run integration tests after patch");
        cm.add_decision("Keep public API backwards compatible");

        let messages = vec![
            sys_msg("System instruction: remain concise and verified."),
            user_msg("Fix auth bug"),
            tool_msg(
                &format!(
                    "FAIL tests/auth.test.ts\nAssertionError: expected false to equal true\n  at verify (src/auth.ts:12:5)\n{}",
                    "Tool outcome line\n".repeat(50)
                ),
                None,
                None,
            ),
            assistant_msg(&"Thought line\n".repeat(50), None),
            user_msg("Followup user prompt"),
            tool_msg(&"Another tool result\n".repeat(50), None, None),
            assistant_msg("Recent assistant output", None),
        ];

        let digest = "Discovered auth bug in src/auth.ts at line 42.";
        let compacted = cm.compact_messages(&messages, Some(digest));

        assert_eq!(compacted[0].role, MessageRole::System);
        assert!(compacted[0].content.contains("System instruction"));
        assert_eq!(compacted[1].role, MessageRole::User);
        assert_eq!(compacted[1].content, "Fix auth bug");

        let restored = compacted
            .iter()
            .find(|m| {
                m.content
                    .contains("[SESSION CONTEXT RESTORED FROM COMPACT STATE]")
            })
            .expect("restored checkpoint message");
        assert!(restored.content.contains(digest));
        assert!(restored.content.contains("Never modify Cargo.lock"));
        assert!(restored
            .content
            .contains("Re-run integration tests after patch"));
        assert!(restored
            .content
            .contains("Keep public API backwards compatible"));
        assert!(restored.content.contains("AssertionError"));
    }

    #[test]
    fn evicts_older_file_inspections_while_keeping_recent_intact() {
        let mut cm = ContextManager::new(2000, ".");
        let messages = vec![
            sys_msg("System instruction"),
            user_msg("Please inspect the files"),
            tool_msg(
                &format!(
                    "File: src/heavy.ts (lines 1-200 of 500)\n{}",
                    "1: const x = 1;\n".repeat(200)
                ),
                None,
                None,
            ),
            assistant_msg("Now inspecting second file.", None),
            user_msg("Proceed"),
            tool_msg(
                "File: src/second.ts (lines 1-10 of 10)\n1: const y = 2;\n",
                None,
                None,
            ),
            assistant_msg("Analysis done.", None),
        ];

        let compacted = cm.compact_messages(&messages, None);
        assert!(compacted[2]
            .content
            .contains("[File inspection: src/heavy.ts"));
        assert!(compacted[2].content.contains("Call view_file again"));
        assert!(!compacted[2]
            .content
            .contains("const x = 1;\n1: const x = 1;"));
        assert!(compacted[5].content.contains("src/second.ts"));
    }

    #[test]
    fn tool_schema_overhead_and_emergency_ceiling_hold() {
        let cm = ContextManager::new(32768, ".");
        assert!(cm.get_available_context_budget(2500) < cm.get_available_context_budget(0));
        assert!(cm.get_available_context_budget(2500) <= 32768 - 2500);
        assert_eq!(cm.estimate_tools_tokens(&[]), 0);

        let mut cm_tiny = ContextManager::new(1000, ".");
        let messages = vec![
            sys_msg("System instruction"),
            user_msg("Run command"),
            tool_msg(&"Extremely long log output line.\n".repeat(300), None, None),
            assistant_msg("Analysis", None),
        ];
        let compacted = cm_tiny.compact_messages(&messages, None);
        let est = cm_tiny.estimate_messages_tokens(&compacted);
        let budget = cm_tiny.get_available_context_budget(0);
        assert!(est <= budget, "estimated {est} must be <= budget {budget}");
    }

    #[test]
    fn unresolved_errors_are_never_folded_and_utf8_truncation_is_safe() {
        let mut cm = ContextManager::new(16384, ".");
        let trace = [
            "> cargo test",
            "FAIL tests/api.rs",
            "  AssertionError: expected 200 to equal 401",
            "    at handler (src/api.rs:42:9)",
            "    at router (src/api.rs:88:3)",
            "    at server (src/main.rs:12:1)",
            "    at runtime (src/main.rs:50:1)",
        ]
        .join("\n");
        let mut messages = vec![
            sys_msg("Sys"),
            user_msg("Fix api"),
            assistant_msg(
                "Running",
                Some(vec![tc(
                    "t1",
                    "run_command",
                    json!({"command": "cargo test"}),
                )]),
            ),
            tool_msg(&trace, Some("t1"), None),
        ];
        cm.prune_stale_tool_outputs(&mut messages);
        assert_eq!(
            messages[3].content, trace,
            "unresolved error trace must stay intact before verification passes"
        );

        // Multibyte UTF-8 estimation and truncation safety
        let cjk = "日本語テスト文字列".repeat(120);
        let cjk_tokens = cm.estimate_tokens(&cjk);
        assert!(cjk_tokens > cjk.chars().count() / 2);
        let truncated = cm.truncate_file_output(&cjk, 250, "view_file");
        assert!(!truncated.is_empty());
        let compacted = cm.compact_tool_output(&cjk, 250);
        assert!(!compacted.is_empty());
    }

    #[test]
    fn duplicate_outputs_below_budget_keep_newest_and_do_not_evict_file_source() {
        let mut cm = ContextManager::new(8192, ".");
        let file_out =
            "File: src/example.ts (lines 1-3 of 3)\n1: export const a = 1;\n2: export const b = 2;\n3: export const c = 3;";
        let messages = vec![
            sys_msg("System prompt"),
            user_msg("Fix the implementation."),
            tool_msg(file_out, None, None),
            assistant_msg("I inspected the file.", None),
            tool_msg("Directory contents: src, tests", None, None),
            tool_msg("Directory contents: src, tests", None, None),
            assistant_msg("I will use the inspected code.", None),
        ];

        let (result, modified) = cm.compact_with_status(&messages, &CompactOptions::default());
        assert!(modified);
        assert!(result[2].content.contains("export const a = 1;"));
        assert!(result[4]
            .content
            .contains("Identical output appears again later"));
        assert_eq!(result[5].content, "Directory contents: src, tests");
        assert_eq!(cm.get_stats().compaction_runs, 0);
    }

    #[test]
    fn file_invalidation_clears_verification_and_records_edits() {
        let mut engine = ContextManager::new(8192, ".");
        engine.record_verification_result(true, "npm test", None, None);
        assert_eq!(
            engine
                .get_task_state()
                .last_verification
                .as_ref()
                .map(|v| v.passed),
            Some(true)
        );

        engine.invalidate_file("src/changed.ts");
        assert!(engine.get_task_state().last_verification.is_none());

        engine.record_file_read("src/a.ts", "const a = 1;");
        assert!(engine.cached_file("src/a.ts").is_some());
        engine.record_file_edit("src/a.ts");
        assert!(engine.cached_file("src/a.ts").is_none());
        assert!(engine
            .get_task_state()
            .recent_edits
            .iter()
            .any(|p| p.ends_with("src/a.ts")));
    }

    #[test]
    fn prune_stale_tool_outputs_supersedes_after_edit_and_folds_resolved_errors() {
        let mut cm = ContextManager::new(16384, ".");
        let v1 = format!(
            "File: src/service.ts (lines 1-50 of 50)\n{}",
            "const line = 1;\n".repeat(50)
        );
        let v2 = format!(
            "File: src/service.ts (lines 1-50 of 50)\n{}",
            "const line = 2;\n".repeat(50)
        );

        let mut messages = vec![
            sys_msg("You are Locode CLI."),
            user_msg("Inspect and fix src/service.ts"),
            assistant_msg(
                "Inspecting",
                Some(vec![tc(
                    "tc1",
                    "view_file",
                    json!({"path": "src/service.ts", "startLine": 1, "endLine": 50}),
                )]),
            ),
            tool_msg(&v1, Some("tc1"), None),
            assistant_msg(
                "Editing",
                Some(vec![tc(
                    "tc2",
                    "edit_file",
                    json!({"path": "src/service.ts"}),
                )]),
            ),
            tool_msg("✓ Successfully updated src/service.ts", Some("tc2"), None),
            assistant_msg(
                "Verifying",
                Some(vec![tc(
                    "tc3",
                    "view_file",
                    json!({"path": "src/service.ts", "startLine": 1, "endLine": 50}),
                )]),
            ),
            tool_msg(&v2, Some("tc3"), None),
        ];

        cm.prune_stale_tool_outputs(&mut messages);
        assert!(messages[3]
            .content
            .starts_with("[Superseded view_file of src/service.ts; latest state is in turn #3]"));
        assert!(!messages[3].content.contains("const line = 1;"));
        assert_eq!(messages[7].content, v2);

        // Error trace folding after passing verification
        let trace = [
            "> test-runner",
            "FAIL tests/service.test.ts",
            "  ● Service › returns expected token",
            "    AssertionError: expected \"foo\" to equal \"bar\"",
            "      at Object.<anonymous> (tests/service.test.ts:18:12)",
            "      at Promise.then.completed (node_modules/jest/build/runner.js:55:10)",
            "      at runTest (node_modules/jest/build/runner.js:120:14)",
            "      at async TestScheduler.scheduleTests (node_modules/jest/build/scheduler.js:300:20)",
            "      at async runCLI (node_modules/jest/build/cli.js:410:15)",
        ]
        .join("\n");
        let mut err_msgs = vec![
            sys_msg("Sys"),
            user_msg("Run tests"),
            assistant_msg(
                "Run",
                Some(vec![tc(
                    "t1",
                    "run_command",
                    json!({"command": "npm test"}),
                )]),
            ),
            tool_msg(&trace, Some("t1"), None),
            assistant_msg(
                "Fix",
                Some(vec![tc(
                    "t2",
                    "edit_file",
                    json!({"path": "src/service.ts"}),
                )]),
            ),
            tool_msg("✓ Successfully updated src/service.ts", Some("t2"), None),
            assistant_msg(
                "Rerun",
                Some(vec![tc(
                    "t3",
                    "run_command",
                    json!({"command": "npm test"}),
                )]),
            ),
            tool_msg(
                "✓ Verification passed: `npm test` exited with 0 errors.",
                Some("t3"),
                None,
            ),
        ];

        cm.prune_stale_tool_outputs(&mut err_msgs);
        assert!(err_msgs[3].content.contains("AssertionError"));
        assert!(err_msgs[3].content.contains(
            "[Remaining 4 lines of resolved error trace folded; verification subsequently passed]"
        ));
        assert!(!err_msgs[3].content.contains("runCLI"));
    }

    #[test]
    fn disjoint_and_partial_parallel_slice_reads_are_never_superseded() {
        let mut cm = ContextManager::new(32768, ".");
        let slice1 = format!(
            "File: windows/src/core/protocol.cpp (lines 1-265 of 443)\n{}",
            "   1: // part 1\n".repeat(20)
        );
        let slice2 = format!(
            "File: windows/src/core/protocol.cpp (lines 266-443 of 443)\n{}",
            " 266: // part 2\n".repeat(20)
        );
        let slice3 = format!(
            "File: windows/src/core/protocol.cpp (lines 260-443 of 443)\n{}",
            " 260: // partial overlap\n".repeat(20)
        );

        let mut messages = vec![
            sys_msg("System"),
            user_msg("Review protocol.cpp in parallel"),
            assistant_msg(
                "",
                Some(vec![
                    tc(
                        "tc1",
                        "view_file",
                        json!({"path": "windows/src/core/protocol.cpp", "start_line": 1, "end_line": 265}),
                    ),
                    tc(
                        "tc2",
                        "view_file",
                        json!({"path": "windows/src/core/protocol.cpp", "start_line": 266, "end_line": 443}),
                    ),
                ]),
            ),
            tool_msg(&slice1, Some("tc1"), None),
            tool_msg(&slice2, Some("tc2"), None),
            assistant_msg(
                "",
                Some(vec![tc(
                    "tc3",
                    "view_file",
                    json!({"path": "windows/src/core/protocol.cpp", "start_line": 260, "end_line": 443}),
                )]),
            ),
            tool_msg(&slice3, Some("tc3"), None),
        ];

        cm.prune_stale_tool_outputs(&mut messages);
        assert_eq!(
            messages[3].content, slice1,
            "Disjoint slice 1-265 must NEVER be marked [Superseded]"
        );
        assert!(messages[4].content.starts_with(
            "[Superseded view_file of windows/src/core/protocol.cpp; latest state is in turn #2]"
        ));
        assert_eq!(messages[6].content, slice3);
    }

    #[test]
    fn parallel_tool_batch_only_supersedes_edited_file() {
        let mut cm = ContextManager::new(32768, ".");
        let a_read = "File: a.ts (lines 1-50 of 50)\nconst a = 1;\n";
        let b_read = "File: b.ts (lines 1-50 of 50)\nconst b = 2;\n";

        let mut messages = vec![
            sys_msg("System"),
            user_msg("Read a.ts and b.ts, then edit a.ts"),
            assistant_msg(
                "",
                Some(vec![
                    tc(
                        "c1",
                        "view_file",
                        json!({"path": "a.ts", "start_line": 1, "end_line": 50}),
                    ),
                    tc(
                        "c2",
                        "view_file",
                        json!({"path": "b.ts", "start_line": 1, "end_line": 50}),
                    ),
                ]),
            ),
            tool_msg(a_read, Some("c1"), None),
            tool_msg(b_read, Some("c2"), None),
            assistant_msg(
                "",
                Some(vec![tc("c3", "edit_file", json!({"path": "a.ts"}))]),
            ),
            tool_msg("✓ Successfully updated a.ts", Some("c3"), None),
        ];

        cm.prune_stale_tool_outputs(&mut messages);
        assert!(messages[3]
            .content
            .starts_with("[Superseded view_file of a.ts"));
        assert_eq!(messages[4].content, b_read);
    }

    #[test]
    fn truncate_file_output_uses_clean_line_boundaries() {
        let mut cm = ContextManager::new(32768, ".");
        let mut lines = vec!["File: src/protocol.cpp (lines 1-200 of 200)".to_string()];
        for i in 1..=200 {
            lines.push(format!(
                "{i:>4}: int handle_error_{i}(bool fail) {{ return fail ? -1 : 0; }} // warning check"
            ));
        }
        let source = lines.join("\n");
        let truncated = cm.truncate_file_output(&source, 2500, "view_file");
        assert!(truncated.chars().count() <= 2500);
        assert!(!truncated.contains("lines collapsed"));
        assert!(truncated.contains("handle_error_1("));
        assert!(truncated.contains("Call view_file with start_line="));
        // Every source line before the hint must be intact (not cut mid-line)
        let body_lines: Vec<&str> = truncated.split('\n').collect();
        let last_src_line = body_lines[body_lines.len() - 2];
        assert!(last_src_line.ends_with("// warning check"));
    }

    #[test]
    fn compact_does_not_duplicate_initial_user_prompt() {
        let mut cm = ContextManager::new(300, ".");
        let initial_prompt = "Build an ultra-fast search engine with caching and tests";
        let messages = vec![
            sys_msg("You are an AI assistant."),
            user_msg(initial_prompt),
            assistant_msg(&"Let us begin.\n".repeat(30), None),
            tool_msg(&"view_file results\n".repeat(30), None, None),
            assistant_msg(&"Analyzing...\n".repeat(30), None),
            tool_msg(&"edit_file results\n".repeat(30), None, None),
            assistant_msg(&"Finished first phase.\n".repeat(30), None),
            user_msg("Continue to phase 2"),
        ];

        let compacted = cm.compact_messages(&messages, None);
        let count = compacted
            .iter()
            .filter(|m| m.role == MessageRole::User && m.content == initial_prompt)
            .count();
        assert_eq!(count, 1);
    }

    #[test]
    fn budget_breakdown_reconciles_session_setup_and_top_items() {
        let cm = ContextManager::new(32768, ".");
        let sys_prompt = [
            "You are Locode, a coding assistant.",
            "## Guidelines (AGENTS.md):\nAlways keep diffs minimal and verified.\n",
            "## Project Memory:\n- test: npm test\n- convention: Use strict Rust\n",
            "## Repository Codebase Map (Exported Symbols & Architecture):\n• src/index.ts (40 lines):\n    function main()\n",
            "## MCP Servers:\n- github: connected\n",
            "Your core principles:\n1. Be concise.",
        ]
        .join("\n");

        let messages = vec![
            sys_msg(&sys_prompt),
            user_msg("Fix the failing auth test in src/auth.ts"),
            assistant_msg(
                "<think>Need to inspect auth.ts and run tests first.</think>Let me check.",
                Some(vec![
                    tc("c_read", "view_file", json!({"path": "src/auth.ts"})),
                    tc("c_sh", "run_command", json!({"command": "npm test"})),
                ]),
            ),
            tool_msg(
                &format!(
                    "File: src/auth.ts (lines 1-20 of 20)\n{}",
                    "1: export const ok = true;\n".repeat(20)
                ),
                Some("c_read"),
                Some("view_file"),
            ),
            tool_msg(
                "FAIL tests/auth.test.ts\nAssertionError: expected false to equal true\n",
                Some("c_sh"),
                Some("run_command"),
            ),
            user_msg("[SESSION CONTEXT RESTORED FROM COMPACT STATE]\n<context_checkpoint>\nGoal: fix auth\n</context_checkpoint>"),
        ];

        let tools = vec![
            ToolDefinitionSchema {
                name: "view_file".to_string(),
                description: "Read a file".to_string(),
                parameters: ToolParameters::default(),
            },
            ToolDefinitionSchema {
                name: "run_command".to_string(),
                description: "Run shell command".to_string(),
                parameters: ToolParameters::default(),
            },
        ];

        let b = cm.get_budget_breakdown(&messages, &tools, None);
        assert!(b.tokens_are_estimated);
        assert!(b.measured_usage.is_none());
        assert!(b.session_tokens.files > 0);
        assert!(b.session_tokens.shell > 0);
        assert!(b.session_tokens.thinking > 0);
        assert!(b.session_tokens.checkpoint > 0);
        assert!(b.session_tokens.chat > 0);

        assert!(b.setup_tokens.tool_catalog > 0);
        assert!(b.setup_tokens.rules > 0);
        assert!(b.setup_tokens.memory > 0);
        assert!(b.setup_tokens.repo_map > 0);
        assert!(b.setup_tokens.mcp > 0);
        assert!(b.setup_tokens.system > 0);

        let session_sum = b.session_tokens.total();
        let setup_sum = b.setup_tokens.total();
        assert_eq!(session_sum, b.history_tokens + b.working_set_tokens);
        assert_eq!(setup_sum, b.system_tokens + b.tools_tokens);
        assert_eq!(session_sum + setup_sum, b.used_tokens);

        assert!(!b.top_items.is_empty() && b.top_items.len() <= 12);
        for w in b.top_items.windows(2) {
            assert!(w[0].tokens >= w[1].tokens);
        }
        assert!(b
            .top_items
            .iter()
            .any(|i| i.kind == ContextTopItemKind::File && i.label == "src/auth.ts"));
        assert!(b
            .top_items
            .iter()
            .any(|i| i.kind == ContextTopItemKind::Shell && i.label == "npm test"));
    }

    #[test]
    fn aggregate_token_weighted_cache_hit_ratio_and_turn_caps() {
        let mut cm = ContextManager::new(16384, ".");
        let by_cat = ContextSessionTokens {
            files: 100,
            shell: 50,
            thinking: 20,
            checkpoint: 0,
            chat: 30,
        };

        // Heterogeneous turns prove token-weighted ratio sum(cached)/sum(total)
        // NOT unweighted average of per-turn ratios ((0.0 + 0.9)/2 = 0.45).
        cm.record_turn_snapshot(TurnSnapshotInput {
            turn: 1,
            total_tokens: 1000,
            by_category: by_cat,
            cached_tokens: Some(0),
            prompt_tokens: Some(1000),
        });
        cm.record_turn_snapshot(TurnSnapshotInput {
            turn: 2,
            total_tokens: 10000,
            by_category: by_cat,
            cached_tokens: Some(9000),
            prompt_tokens: Some(10000),
        });
        let weighted = cm.aggregate_cache_hit_rate().expect("weighted ratio");
        let expected = 9000.0 / 11000.0;
        assert!(
            (weighted - expected).abs() < 1e-6,
            "expected {expected}, got {weighted}"
        );
        assert!((cm.last_cache_hit_rate().expect("last") - 0.9).abs() < 1e-6);

        // Now verify 100-turn cap and compaction dividers
        cm.reset_telemetry();
        for t in 1..=105u64 {
            cm.record_turn_snapshot(TurnSnapshotInput {
                turn: t,
                total_tokens: (t * 100) as usize,
                by_category: by_cat,
                cached_tokens: Some(t * 60),
                prompt_tokens: Some(t * 100),
            });
        }
        cm.record_compaction_event(50, 5000, 1800, None);
        let b = cm.get_budget_breakdown(&[user_msg("hi")], &[], None);
        assert_eq!(b.turn_history.len(), 100);
        assert_eq!(b.turn_history[0].turn, 6);
        assert_eq!(b.turn_history[99].turn, 105);
        assert_eq!(b.turn_history[99].added_tokens, 100);
        assert_eq!(b.cached_tokens, Some(6300));
        assert!((b.cache_hit_rate.expect("rate") - 0.6).abs() < 1e-6);
        assert_eq!(b.compaction_events.len(), 1);
        assert_eq!(b.compaction_dividers.len(), 1);
        assert_eq!(b.compaction_dividers[0].saved_tokens, 3200);
    }

    #[test]
    fn raw_preview_redacts_secrets_and_export_serializes_cleanly() {
        let mut cm = ContextManager::new(8192, ".");
        let secret = "sk-1234567890abcdefghijklmnop";
        let mut messages = vec![
            sys_msg("You are Locode."),
            user_msg("Show config"),
            assistant_msg(&format!("First reply with key {secret}"), None),
            user_msg("Again"),
            assistant_msg("Done.", None),
            user_msg("More"),
            assistant_msg("All done.", None),
        ];
        let tools = vec![ToolDefinitionSchema {
            name: "view_file".to_string(),
            description: "Read file".to_string(),
            parameters: ToolParameters::default(),
        }];

        let preview = cm.build_raw_context_preview(&messages, &tools, 4000, 60);
        assert_eq!(preview.tool_names, vec!["view_file".to_string()]);
        assert_eq!(preview.messages_count, 7);
        let json_preview = serde_json::to_string(&preview).expect("serialize preview");
        assert!(
            !json_preview.contains(secret),
            "raw preview must redact secrets"
        );

        let compact_res = cm.force_compact(&mut messages, &tools, 2, Some("key findings"));
        assert!(compact_res.compacted);
        assert_eq!(compact_res.breakdown.compaction_events.len(), 1);
        assert_eq!(compact_res.breakdown.compaction_dividers.len(), 1);

        let exported = cm
            .export_inspector_json(&messages, &tools, true)
            .expect("export json");
        assert!(!exported.contains(secret), "export must redact secrets");
        let parsed: Value = serde_json::from_str(&exported).expect("valid export json");
        assert_eq!(parsed["breakdown"]["tokensAreEstimated"], true);
        assert!(parsed["rawPreview"].is_object());
    }
}

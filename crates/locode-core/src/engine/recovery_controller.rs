//! Execution recovery controller and per-file edit oscillation/churn circuit breaker.
//!
//! Faithful port of `src/engine/recovery-controller.ts` (`FP-S19`), preserving
//! the exact `CLOSED -> OPEN -> HALF-OPEN -> LOCKED` circuit breaker state machine
//! (commit `747318d`) and `forceActionNow` deadlock prevention helpers (commit `4e3ce98`).

use crate::agent::stagnation::{
    StagnationDetector, StagnationThresholds, ToolCallInput, DEFAULT_STAGNATION_THRESHOLDS,
};
use crate::util::sha256_hex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;

const MAX_PAST_HASHES: usize = 8;

/// Periodic cycle detection result across recent tool call signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CycleInfo {
    pub detected: bool,
    pub period: usize,
    pub repetitions: usize,
    pub summary: String,
}

/// Action recommended by [`RecoveryController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryActionType {
    Proceed,
    Warn,
    BlockRepetition,
    Halt,
}

/// Outcome returned by [`RecoveryController::evaluate_tool_calls`] or
/// [`RecoveryController::handle_empty_response`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecoveryAction {
    #[serde(rename = "type")]
    pub action_type: RecoveryActionType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directive: Option<String>,
    pub consecutive_cycles: usize,
    pub recovery_attempts: usize,
}

/// Per-file edit circuit breaker state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CircuitBreakerState {
    Closed,
    Open,
    HalfOpen,
    Locked,
}

/// Reason a per-file edit circuit breaker opened or locked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerTripReason {
    Oscillation,
    Churn,
}

/// Tracked per-file edit history and circuit breaker state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileEditBreakerRecord {
    pub past_hashes: Vec<String>,
    pub edit_count: usize,
    pub oscillation_count: usize,
    pub stale_error_edits: usize,
    pub state: CircuitBreakerState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opened_reason: Option<BreakerTripReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error_signature: Option<String>,
    pub half_open_edits_used: usize,
}

/// Decision returned by [`RecoveryController::check_edit_allowed`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditGateDecision {
    pub allowed: bool,
    pub state: CircuitBreakerState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<BreakerTripReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directive: Option<String>,
}

/// Result returned by [`RecoveryController::record_file_hash`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileHashEvaluation {
    pub is_oscillation: bool,
    pub edit_count: usize,
    pub oscillation_count: usize,
    pub breaker_state: CircuitBreakerState,
    pub tripped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<BreakerTripReason>,
}

/// Optional tuning passed to [`RecoveryController::record_file_hash`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FileHashOptions {
    pub max_edit_churn: Option<usize>,
    pub is_cloud: bool,
}

/// Outcome returned by [`RecoveryController::record_tool_result`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolResultBreakerUpdate {
    pub trip_circuit_breaker: bool,
    pub consecutive_failures: usize,
}

fn normalize_breaker_path(file_path: &str) -> String {
    let replaced = file_path.trim().replace('\\', "/");
    let mut norm = replaced.as_str();
    while let Some(stripped) = norm.strip_prefix("./") {
        norm = stripped;
    }
    if cfg!(windows) {
        norm.to_ascii_lowercase()
    } else {
        norm.to_string()
    }
}

/// Coordinates repetition detection, empty-response recovery, consecutive failure
/// halting, and the per-file `CLOSED -> OPEN -> HALF-OPEN -> LOCKED` edit breaker.
#[derive(Debug, Clone)]
pub struct RecoveryController {
    recent_tool_signatures: Vec<String>,
    consecutive_cycle_detections: usize,
    consecutive_tool_failures: usize,
    consecutive_empty_responses: usize,
    file_edit_counts: HashMap<String, usize>,
    file_content_hashes: HashMap<String, Vec<String>>,
    file_breakers: HashMap<String, FileEditBreakerRecord>,
    last_global_error_signature: Option<String>,
    stagnation_detector: StagnationDetector,
    max_consecutive_failures: usize,
}

impl Default for RecoveryController {
    fn default() -> Self {
        Self::new(DEFAULT_STAGNATION_THRESHOLDS, 5)
    }
}

impl RecoveryController {
    pub fn new(thresholds: StagnationThresholds, max_consecutive_failures: usize) -> Self {
        Self {
            recent_tool_signatures: Vec::new(),
            consecutive_cycle_detections: 0,
            consecutive_tool_failures: 0,
            consecutive_empty_responses: 0,
            file_edit_counts: HashMap::new(),
            file_content_hashes: HashMap::new(),
            file_breakers: HashMap::new(),
            last_global_error_signature: None,
            stagnation_detector: StagnationDetector::new(thresholds),
            max_consecutive_failures,
        }
    }

    pub fn with_detector(
        stagnation_detector: StagnationDetector,
        max_consecutive_failures: usize,
    ) -> Self {
        Self {
            recent_tool_signatures: Vec::new(),
            consecutive_cycle_detections: 0,
            consecutive_tool_failures: 0,
            consecutive_empty_responses: 0,
            file_edit_counts: HashMap::new(),
            file_content_hashes: HashMap::new(),
            file_breakers: HashMap::new(),
            last_global_error_signature: None,
            stagnation_detector,
            max_consecutive_failures,
        }
    }

    pub fn stagnation_detector(&self) -> &StagnationDetector {
        &self.stagnation_detector
    }

    pub fn stagnation_detector_mut(&mut self) -> &mut StagnationDetector {
        &mut self.stagnation_detector
    }

    /// Detects periodic cycles in tool signatures:
    /// traps period 1 (4 reps), period 2 (3 reps), period 3 (2 reps), and period 4 (2 reps).
    pub fn detect_tool_cycle(signatures: &[String]) -> CycleInfo {
        let len = signatures.len();
        if len < 4 {
            return CycleInfo {
                detected: false,
                period: 0,
                repetitions: 0,
                summary: String::new(),
            };
        }

        for p in 1..=4usize {
            let min_reps = match p {
                1 => 4,
                2 => 3,
                _ => 2,
            };
            let required_len = p * min_reps;
            if len < required_len {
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
                let summary = pattern
                    .iter()
                    .map(|s| s.split(':').next().unwrap_or(s.as_str()))
                    .collect::<Vec<_>>()
                    .join(" → ");
                return CycleInfo {
                    detected: true,
                    period: p,
                    repetitions: min_reps,
                    summary,
                };
            }
        }

        CycleInfo {
            detected: false,
            period: 0,
            repetitions: 0,
            summary: String::new(),
        }
    }

    /// Records a tool call signature and checks repetition or cycle policies
    /// against this controller's internal [`StagnationDetector`].
    pub fn evaluate_tool_calls(
        &mut self,
        tool_calls: &[ToolCallInput],
        user_input: &str,
    ) -> RecoveryAction {
        Self::evaluate_tool_calls_inner(
            &mut self.recent_tool_signatures,
            &mut self.consecutive_cycle_detections,
            &mut self.stagnation_detector,
            tool_calls,
            user_input,
        )
    }

    /// Records a tool call signature and checks repetition or cycle policies
    /// against an externally owned [`StagnationDetector`] so `AgentLoop` and
    /// `TurnExecutor` always share a single live history (no split-brain).
    pub fn evaluate_tool_calls_with(
        &mut self,
        stagnation_detector: &mut StagnationDetector,
        tool_calls: &[ToolCallInput],
        user_input: &str,
    ) -> RecoveryAction {
        Self::evaluate_tool_calls_inner(
            &mut self.recent_tool_signatures,
            &mut self.consecutive_cycle_detections,
            stagnation_detector,
            tool_calls,
            user_input,
        )
    }

    fn evaluate_tool_calls_inner(
        recent_tool_signatures: &mut Vec<String>,
        consecutive_cycle_detections: &mut usize,
        stagnation_detector: &mut StagnationDetector,
        tool_calls: &[ToolCallInput],
        user_input: &str,
    ) -> RecoveryAction {
        let current_sig = tool_calls
            .iter()
            .map(|tc| {
                let norm = StagnationDetector::normalize_arguments(&tc.arguments);
                format!(
                    "{}:{}",
                    tc.name,
                    StagnationDetector::canonical_args_json(&norm)
                )
            })
            .collect::<Vec<_>>()
            .join(";");

        recent_tool_signatures.push(current_sig.clone());
        if recent_tool_signatures.len() > 16 {
            recent_tool_signatures.remove(0);
        }

        let duplicate_count = recent_tool_signatures
            .iter()
            .filter(|sig| *sig == &current_sig)
            .count();
        let cycle = Self::detect_tool_cycle(recent_tool_signatures);
        let stagnation_diag = stagnation_detector.diagnose();
        let continuing_stagnation =
            stagnation_diag.stagnated && stagnation_detector.is_continuing_stagnation(tool_calls);

        if duplicate_count >= 4 || cycle.detected || continuing_stagnation {
            *consecutive_cycle_detections += 1;
            let recovery_attempts = stagnation_detector.increment_recovery_attempts();
            let max_rec = stagnation_detector.thresholds().max_recovery_attempts;
            let cycle_summary = if cycle.detected {
                cycle.summary.clone()
            } else if stagnation_diag.stagnated {
                stagnation_diag.summary.clone()
            } else {
                current_sig
            };

            if recovery_attempts > max_rec || *consecutive_cycle_detections >= 3 {
                let evidence_text = if !stagnation_diag.evidence.is_empty() {
                    stagnation_diag
                        .evidence
                        .iter()
                        .map(|e| format!("* {e}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    format!("* Pattern repeated across {recovery_attempts} recovery attempts.")
                };
                let reason = if stagnation_diag.summary.is_empty() {
                    format!("Persistent tool repetition: {cycle_summary}")
                } else {
                    stagnation_diag.summary.clone()
                };
                return RecoveryAction {
                    action_type: RecoveryActionType::Halt,
                    message: Some(format!(
                        "Model entered persistent stagnation ({cycle_summary}). Halting cleanly after {recovery_attempts} recovery attempts."
                    )),
                    directive: Some(format!(
                        "[STAGNATION TERMINATION REPORT]\nReason: {reason}\nEvidence:\n{evidence_text}"
                    )),
                    consecutive_cycles: *consecutive_cycle_detections,
                    recovery_attempts,
                };
            }

            if *consecutive_cycle_detections == 2 || recovery_attempts >= 2 {
                let directive = if stagnation_diag.stagnated {
                    stagnation_detector.build_recovery_directive(user_input, &stagnation_diag)
                } else {
                    format!(
                        "[EXECUTION BLOCKED - CYCLE DETECTED] You have repeated the pattern [{cycle_summary}] multiple times without making progress. This tool call was BLOCKED. You must stop repeating this sequence. Either take a completely different approach or conclude and provide your final response."
                    )
                };
                return RecoveryAction {
                    action_type: RecoveryActionType::BlockRepetition,
                    message: Some(format!(
                        "Repeated execution cycle detected ({cycle_summary}). Blocking repeated tool actions and enforcing alternative action."
                    )),
                    directive: Some(directive),
                    consecutive_cycles: *consecutive_cycle_detections,
                    recovery_attempts,
                };
            }

            let directive = if stagnation_diag.stagnated {
                format!(
                    "[PROGRESS GUARD WARNING]\n{}",
                    stagnation_detector.build_recovery_directive(user_input, &stagnation_diag)
                )
            } else {
                let count = if duplicate_count >= 4 {
                    duplicate_count
                } else {
                    cycle.repetitions
                };
                format!(
                    "[PROGRESS GUARD WARNING] This exact tool action has been called {count} times without making new progress. Do not repeat this identical call. Please inspect an alternate file, run verification via run_command, or provide your final response."
                )
            };
            return RecoveryAction {
                action_type: RecoveryActionType::Warn,
                message: Some(format!(
                    "Detected repetitive tool execution loop ({cycle_summary}). Intervening with recovery directive..."
                )),
                directive: Some(directive),
                consecutive_cycles: *consecutive_cycle_detections,
                recovery_attempts,
            };
        }

        *consecutive_cycle_detections = 0;
        RecoveryAction {
            action_type: RecoveryActionType::Proceed,
            message: None,
            directive: None,
            consecutive_cycles: 0,
            recovery_attempts: stagnation_detector.recovery_attempts(),
        }
    }

    /// Tracks empty model responses and returns bounded continuation or halt action.
    pub fn handle_empty_response(
        &mut self,
        user_input: &str,
        last_tool_outcome: Option<&str>,
    ) -> RecoveryAction {
        self.consecutive_empty_responses += 1;
        if self.consecutive_empty_responses <= 3 {
            let outcome_line = match last_tool_outcome {
                Some(outcome) if !outcome.is_empty() => {
                    format!("Most recent tool outcome: {}", truncate_chars(outcome, 300))
                }
                _ => String::new(),
            };
            let directive = format!(
                "[CONTINUATION INSTRUCTION]\nYour previous response contained no text or tool actions.\nCurrent Objective: {user_input}\n{outcome_line}\nPlease proceed with the next tool call (e.g., view_file, edit_file, run_command) to complete the task, or provide your final answer if finished."
            );
            return RecoveryAction {
                action_type: RecoveryActionType::Warn,
                message: Some(format!(
                    "Model generated an empty response without tool calls. Issuing bounded continuation directive ({}/3)...",
                    self.consecutive_empty_responses
                )),
                directive: Some(directive),
                consecutive_cycles: 0,
                recovery_attempts: self.consecutive_empty_responses,
            };
        }

        RecoveryAction {
            action_type: RecoveryActionType::Halt,
            message: Some(
                "Model returned empty responses repeatedly without progressing. Terminating turn cleanly."
                    .to_string(),
            ),
            directive: None,
            consecutive_cycles: 0,
            recovery_attempts: self.consecutive_empty_responses,
        }
    }

    pub fn reset_empty_response_count(&mut self) {
        self.consecutive_empty_responses = 0;
    }

    /// Records a tool result and updates the consecutive failure circuit breaker.
    pub fn record_tool_result(
        &mut self,
        is_error: bool,
        is_command_diagnostic: bool,
    ) -> ToolResultBreakerUpdate {
        if is_error {
            if !is_command_diagnostic {
                self.consecutive_tool_failures += 1;
            }
        } else {
            self.consecutive_tool_failures = 0;
        }
        ToolResultBreakerUpdate {
            trip_circuit_breaker: self.consecutive_tool_failures >= self.max_consecutive_failures,
            consecutive_failures: self.consecutive_tool_failures,
        }
    }

    fn get_or_create_breaker(&mut self, key: &str) -> &mut FileEditBreakerRecord {
        self.file_breakers
            .entry(key.to_string())
            .or_insert_with(|| FileEditBreakerRecord {
                past_hashes: Vec::new(),
                edit_count: 0,
                oscillation_count: 0,
                stale_error_edits: 0,
                state: CircuitBreakerState::Closed,
                opened_reason: None,
                last_error_signature: None,
                half_open_edits_used: 0,
            })
    }

    pub fn get_file_breaker_state(&self, file_path: &str) -> Option<FileEditBreakerRecord> {
        self.file_breakers
            .get(&normalize_breaker_path(file_path))
            .cloned()
    }

    /// Returns true if `file_path` (or any tracked file when `None`) currently has an `OPEN`
    /// edit circuit breaker awaiting an explicit file inspection to enter `HALF-OPEN`.
    pub fn has_open_breaker(&self, file_path: Option<&str>) -> bool {
        match file_path {
            Some(path) => self
                .file_breakers
                .get(&normalize_breaker_path(path))
                .is_some_and(|r| r.state == CircuitBreakerState::Open),
            None => self
                .file_breakers
                .values()
                .any(|r| r.state == CircuitBreakerState::Open),
        }
    }

    /// Encodes the commit `4e3ce98` deadlock-prevention rule for `forceActionNow`:
    /// if an edit circuit breaker is `OPEN` on the target file, allow `view_file` or
    /// `batch_read_files` targeting that file so the breaker can transition `OPEN -> HALF-OPEN`.
    pub fn allows_breaker_inspection(
        &self,
        tool_name: &str,
        tool_args: &Map<String, Value>,
    ) -> bool {
        match tool_name {
            "view_file" => tool_args
                .get("path")
                .and_then(Value::as_str)
                .is_some_and(|p| self.has_open_breaker(Some(p))),
            "batch_read_files" => tool_args
                .get("paths")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|p| self.has_open_breaker(Some(p)))
                }),
            _ => false,
        }
    }

    /// Seeds the initial pre-edit content hash for a file so the very first `A -> B -> A`
    /// revert is detected as oscillation instead of requiring a second revert.
    pub fn seed_file_hash(&mut self, file_path: &str, content: &str) {
        let key = normalize_breaker_path(file_path);
        let hash = sha256_hex(content.as_bytes());
        let rec = self.get_or_create_breaker(&key);
        if !rec.past_hashes.is_empty() {
            return;
        }
        rec.past_hashes.push(hash);
        let snapshot = rec.past_hashes.clone();
        self.file_content_hashes.insert(key, snapshot);
    }

    /// Checks whether a mutating edit tool is permitted to write to `file_path`.
    ///
    /// - `CLOSED` / `HALF-OPEN`: allowed
    /// - `OPEN`: blocks blind edits until the model inspects state
    /// - `LOCKED`: permanently blocks further writes for this turn
    pub fn check_edit_allowed(&self, file_path: &str) -> EditGateDecision {
        let key = normalize_breaker_path(file_path);
        let Some(rec) = self.file_breakers.get(&key) else {
            return EditGateDecision {
                allowed: true,
                state: CircuitBreakerState::Closed,
                reason: None,
                directive: None,
            };
        };

        if matches!(
            rec.state,
            CircuitBreakerState::Closed | CircuitBreakerState::HalfOpen
        ) {
            return EditGateDecision {
                allowed: true,
                state: rec.state,
                reason: None,
                directive: None,
            };
        }

        if rec.state == CircuitBreakerState::Locked {
            let why = match rec.opened_reason {
                Some(BreakerTripReason::Oscillation) => format!(
                    "repeatedly reverted to earlier content ({} oscillations)",
                    rec.oscillation_count
                ),
                _ => format!(
                    "exceeded edit churn ({} edits) without resolving the failure",
                    rec.edit_count
                ),
            };
            return EditGateDecision {
                allowed: false,
                state: CircuitBreakerState::Locked,
                reason: rec.opened_reason,
                directive: Some(format!(
                    "[EDIT CIRCUIT BREAKER LOCKED] Further edits to \"{file_path}\" are blocked for the rest of this turn because the file {why}. Do not attempt another edit on this file. Re-evaluate whether another file is actually buggy, or stop and report the exact blocker and current test output clearly."
                )),
            };
        }

        let why = match rec.opened_reason {
            Some(BreakerTripReason::Oscillation) => format!(
                "reverted to an earlier state ({} oscillation{})",
                rec.oscillation_count,
                if rec.oscillation_count == 1 { "" } else { "s" }
            ),
            _ => format!(
                "reached {} edits without changing the failure signature",
                rec.edit_count
            ),
        };
        EditGateDecision {
            allowed: false,
            state: CircuitBreakerState::Open,
            reason: rec.opened_reason,
            directive: Some(format!(
                "[EDIT CIRCUIT BREAKER OPEN] Blind edits to \"{file_path}\" are blocked because it {why}. Read \"{file_path}\" with 'view_file' (or inspect the failing source/contract rather than toggling values) before retrying one deliberate edit."
            )),
        }
    }

    /// Records a successful read/diagnostic inspection and moves matching `OPEN` breakers
    /// to `HALF-OPEN`.
    ///
    /// - Broad `run_command` (without a specific path) only transitions `CHURN`-opened breakers;
    ///   `OSCILLATION`-opened breakers require reading the file itself.
    /// - Never unlocks `LOCKED` breakers.
    pub fn record_inspection(&mut self, tool_name: &str, inspected_path: Option<&str>) {
        let norm_tool = tool_name.trim().to_ascii_lowercase();
        let is_file_read = matches!(
            norm_tool.as_str(),
            "view_file" | "batch_read_files" | "grep_search" | "search_code"
        );
        let is_command_diag = norm_tool == "run_command";
        if !is_file_read && !is_command_diag {
            return;
        }

        if let Some(path) = inspected_path.filter(|p| !p.is_empty()) {
            let key = normalize_breaker_path(path);
            if let Some(rec) = self.file_breakers.get_mut(&key) {
                if rec.state == CircuitBreakerState::Open {
                    rec.state = CircuitBreakerState::HalfOpen;
                }
            }
            return;
        }

        for rec in self.file_breakers.values_mut() {
            if rec.state == CircuitBreakerState::Open
                && rec.opened_reason == Some(BreakerTripReason::Churn)
            {
                rec.state = CircuitBreakerState::HalfOpen;
            }
        }
    }

    /// Records test/verification output so legitimate multi-step fixes whose failure
    /// signature is actively changing do not falsely trip the edit-churn circuit breaker.
    pub fn record_verification_outcome(
        &mut self,
        error_signature: &str,
        passed: bool,
        files: Option<&[&str]>,
    ) {
        let changed = self
            .last_global_error_signature
            .as_deref()
            .is_some_and(|prev| prev != error_signature);
        if passed {
            self.last_global_error_signature = None;
        } else if !error_signature.is_empty() {
            self.last_global_error_signature = Some(error_signature.to_string());
        }

        let target_keys: Vec<String> = match files {
            Some(list) => list.iter().map(|f| normalize_breaker_path(f)).collect(),
            None => self.file_breakers.keys().cloned().collect(),
        };

        for key in target_keys {
            if let Some(rec) = self.file_breakers.get_mut(&key) {
                if passed {
                    rec.stale_error_edits = 0;
                    if rec.state == CircuitBreakerState::HalfOpen {
                        rec.state = CircuitBreakerState::Closed;
                        rec.opened_reason = None;
                    }
                } else if changed
                    || rec
                        .last_error_signature
                        .as_deref()
                        .is_some_and(|prev| !prev.is_empty() && prev != error_signature)
                {
                    rec.stale_error_edits = 0;
                    if rec.state == CircuitBreakerState::HalfOpen
                        && rec.opened_reason == Some(BreakerTripReason::Churn)
                    {
                        rec.state = CircuitBreakerState::Closed;
                        rec.opened_reason = None;
                    }
                }
                rec.last_error_signature = if passed {
                    None
                } else {
                    Some(error_signature.to_string())
                };
            }
        }
    }

    /// Tracks file oscillation (reverting to a previously observed hash state) and edit churn,
    /// driving the `CLOSED -> OPEN -> HALF-OPEN -> LOCKED` per-file edit circuit breaker.
    pub fn record_file_hash(
        &mut self,
        file_path: &str,
        content: &str,
        options: Option<FileHashOptions>,
    ) -> FileHashEvaluation {
        let opts = options.unwrap_or_default();
        let key = normalize_breaker_path(file_path);
        let hash = sha256_hex(content.as_bytes());
        let max_edit_churn = opts
            .max_edit_churn
            .unwrap_or(if opts.is_cloud { 20 } else { 6 });
        let min_stale_edits = if opts.is_cloud { 5 } else { 3 };

        let rec = self.get_or_create_breaker(&key);
        rec.edit_count += 1;

        let is_oscillation = rec.past_hashes.contains(&hash);
        let mut tripped = false;
        let mut reason = None;

        if is_oscillation {
            rec.oscillation_count += 1;
            rec.stale_error_edits += 1;
            tripped = true;
            reason = Some(BreakerTripReason::Oscillation);
            rec.opened_reason = Some(BreakerTripReason::Oscillation);
            if rec.state == CircuitBreakerState::HalfOpen || rec.oscillation_count >= 2 {
                rec.state = CircuitBreakerState::Locked;
            } else {
                rec.state = CircuitBreakerState::Open;
            }
        } else {
            rec.past_hashes.push(hash);
            if rec.past_hashes.len() > MAX_PAST_HASHES {
                rec.past_hashes.remove(0);
            }
            rec.stale_error_edits += 1;
            if rec.state == CircuitBreakerState::HalfOpen {
                rec.half_open_edits_used += 1;
            }
            if rec.edit_count > max_edit_churn && rec.stale_error_edits >= min_stale_edits {
                tripped = true;
                reason = Some(BreakerTripReason::Churn);
                rec.opened_reason = Some(BreakerTripReason::Churn);
                if rec.state == CircuitBreakerState::HalfOpen && rec.half_open_edits_used >= 1 {
                    rec.state = CircuitBreakerState::Locked;
                } else {
                    rec.state = CircuitBreakerState::Open;
                }
            }
        }

        let edit_count = rec.edit_count;
        let oscillation_count = rec.oscillation_count;
        let breaker_state = rec.state;
        let hashes_snapshot = rec.past_hashes.clone();

        self.file_edit_counts.insert(key.clone(), edit_count);
        self.file_content_hashes.insert(key, hashes_snapshot);

        FileHashEvaluation {
            is_oscillation,
            edit_count,
            oscillation_count,
            breaker_state,
            tripped,
            reason,
        }
    }

    pub fn reset_repetition_on_real_change(&mut self) {
        self.recent_tool_signatures.clear();
        self.consecutive_cycle_detections = 0;
        self.stagnation_detector.reset_recovery_attempts();
    }

    pub fn reset_repetition_on_real_change_with(
        &mut self,
        stagnation_detector: &mut StagnationDetector,
    ) {
        self.recent_tool_signatures.clear();
        self.consecutive_cycle_detections = 0;
        stagnation_detector.reset_recovery_attempts();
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

    #[test]
    fn catches_very_first_a_b_a_revert_via_seed_file_hash() {
        let mut rc = RecoveryController::default();
        rc.seed_file_hash(
            "test/scheduler.test.js",
            "assert.equal(stats.readyNow, 0);\n",
        );

        let first = rc.record_file_hash(
            "test/scheduler.test.js",
            "assert.equal(stats.readyNow, 1);\n",
            None,
        );
        assert!(!first.is_oscillation);
        assert_eq!(first.breaker_state, CircuitBreakerState::Closed);
        assert!(rc.check_edit_allowed("test/scheduler.test.js").allowed);

        let revert = rc.record_file_hash(
            "test/scheduler.test.js",
            "assert.equal(stats.readyNow, 0);\n",
            None,
        );
        assert!(revert.is_oscillation);
        assert!(revert.tripped);
        assert_eq!(revert.reason, Some(BreakerTripReason::Oscillation));
        assert_eq!(revert.breaker_state, CircuitBreakerState::Open);
        assert!(!rc.check_edit_allowed("test/scheduler.test.js").allowed);
    }

    #[test]
    fn normalizes_relative_and_backslash_paths_onto_one_breaker() {
        let mut rc = RecoveryController::default();
        rc.seed_file_hash("./test\\scheduler.test.js", "v0");
        rc.record_file_hash("test/scheduler.test.js", "v1", None);
        let revert = rc.record_file_hash("./test/scheduler.test.js", "v0", None);
        assert!(revert.is_oscillation);
        assert!(!rc.check_edit_allowed("test\\scheduler.test.js").allowed);
    }

    #[test]
    fn oscillation_stays_open_on_run_command_half_open_on_view_file_locked_on_repeat() {
        let mut rc = RecoveryController::default();
        rc.seed_file_hash("src/a.js", "A");
        rc.record_file_hash("src/a.js", "B", None);
        rc.record_file_hash("src/a.js", "A", None);
        assert_eq!(
            rc.check_edit_allowed("src/a.js").state,
            CircuitBreakerState::Open
        );

        // Broad run_command must NOT unlock oscillation-opened breaker
        rc.record_inspection("run_command", None);
        assert!(!rc.check_edit_allowed("src/a.js").allowed);
        assert_eq!(
            rc.check_edit_allowed("src/a.js").state,
            CircuitBreakerState::Open
        );

        // Explicit file read transitions OPEN -> HALF-OPEN
        rc.record_inspection("view_file", Some("src/a.js"));
        let half_open = rc.check_edit_allowed("src/a.js");
        assert!(half_open.allowed);
        assert_eq!(half_open.state, CircuitBreakerState::HalfOpen);

        // Repeat oscillation in HALF-OPEN permanently locks the breaker
        let second_revert = rc.record_file_hash("src/a.js", "B", None);
        assert!(second_revert.is_oscillation);
        assert_eq!(second_revert.breaker_state, CircuitBreakerState::Locked);
        assert!(!rc.check_edit_allowed("src/a.js").allowed);

        // Reading again cannot unlock LOCKED
        rc.record_inspection("view_file", Some("src/a.js"));
        let still_locked = rc.check_edit_allowed("src/a.js");
        assert!(!still_locked.allowed);
        assert_eq!(still_locked.state, CircuitBreakerState::Locked);
        assert!(still_locked
            .directive
            .as_deref()
            .is_some_and(|d| d.contains("[EDIT CIRCUIT BREAKER LOCKED]")));
    }

    #[test]
    fn allows_legitimate_churn_when_error_signatures_change_and_trips_on_stale_churn() {
        let mut rc = RecoveryController::default();
        rc.seed_file_hash("src/parser.js", "v0");
        for i in 1..=9 {
            let res = rc.record_file_hash(
                "src/parser.js",
                &format!("v{i}"),
                Some(FileHashOptions {
                    max_edit_churn: Some(6),
                    is_cloud: false,
                }),
            );
            assert!(!res.tripped, "edit {i} should not trip while errors evolve");
            rc.record_verification_outcome(
                &format!("error-sig-{i}"),
                false,
                Some(&["src/parser.js"]),
            );
        }
        assert!(rc.check_edit_allowed("src/parser.js").allowed);

        let mut stale = RecoveryController::default();
        stale.seed_file_hash("src/parser.js", "v0");
        stale.record_verification_outcome("same-error", false, Some(&["src/parser.js"]));
        let mut last = None;
        for i in 1..=7 {
            last = Some(stale.record_file_hash(
                "src/parser.js",
                &format!("v{i}"),
                Some(FileHashOptions {
                    max_edit_churn: Some(6),
                    is_cloud: false,
                }),
            ));
        }
        let last = last.expect("last eval");
        assert!(last.tripped);
        assert_eq!(last.reason, Some(BreakerTripReason::Churn));
        assert_eq!(last.breaker_state, CircuitBreakerState::Open);
        assert!(!stale.check_edit_allowed("src/parser.js").allowed);

        // Churn-opened breaker transitions OPEN -> HALF-OPEN on broad run_command
        stale.record_inspection("run_command", None);
        let gate = stale.check_edit_allowed("src/parser.js");
        assert!(gate.allowed);
        assert_eq!(gate.state, CircuitBreakerState::HalfOpen);

        // Another edit in HALF-OPEN locks the churn breaker
        let lock_eval = stale.record_file_hash(
            "src/parser.js",
            "v8",
            Some(FileHashOptions {
                max_edit_churn: Some(6),
                is_cloud: false,
            }),
        );
        assert_eq!(lock_eval.breaker_state, CircuitBreakerState::Locked);
    }

    #[test]
    fn force_action_now_deadlock_prevention_allows_only_open_breaker_target() {
        let mut rc = RecoveryController::default();
        rc.seed_file_hash("stuck.js", "export const a = 0;\n");
        rc.record_file_hash("stuck.js", "export const a = 1;\n", None);
        rc.record_file_hash("stuck.js", "export const a = 0;\n", None);

        assert!(rc.has_open_breaker(None));
        assert!(rc.has_open_breaker(Some("stuck.js")));
        assert!(!rc.has_open_breaker(Some("other.js")));

        let other_args = json!({ "path": "other.js" })
            .as_object()
            .cloned()
            .expect("obj");
        let stuck_args = json!({ "path": "stuck.js" })
            .as_object()
            .cloned()
            .expect("obj");
        let batch_hit = json!({ "paths": ["other.js", "stuck.js"] })
            .as_object()
            .cloned()
            .expect("obj");
        let batch_miss = json!({ "paths": ["other.js"] })
            .as_object()
            .cloned()
            .expect("obj");

        assert!(!rc.allows_breaker_inspection("view_file", &other_args));
        assert!(rc.allows_breaker_inspection("view_file", &stuck_args));
        assert!(rc.allows_breaker_inspection("batch_read_files", &batch_hit));
        assert!(!rc.allows_breaker_inspection("batch_read_files", &batch_miss));
        assert!(!rc.allows_breaker_inspection("run_command", &stuck_args));

        // After inspecting stuck.js it moves to HALF-OPEN, no longer open
        rc.record_inspection("view_file", Some("stuck.js"));
        assert!(!rc.has_open_breaker(Some("stuck.js")));
        assert!(!rc.allows_breaker_inspection("view_file", &stuck_args));
    }

    #[test]
    fn detects_tool_cycles_and_empty_responses() {
        let p1: Vec<String> = vec!["edit:a", "edit:a", "edit:a", "edit:a"]
            .into_iter()
            .map(String::from)
            .collect();
        let c1 = RecoveryController::detect_tool_cycle(&p1);
        assert!(c1.detected);
        assert_eq!(c1.period, 1);

        let p2: Vec<String> = vec![
            "read:x", "run:test", "read:x", "run:test", "read:x", "run:test",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let c2 = RecoveryController::detect_tool_cycle(&p2);
        assert!(c2.detected);
        assert_eq!(c2.period, 2);

        let p3: Vec<String> = vec!["read:x", "edit:y", "run:z", "read:x", "edit:y", "run:z"]
            .into_iter()
            .map(String::from)
            .collect();
        let c3 = RecoveryController::detect_tool_cycle(&p3);
        assert!(c3.detected);
        assert_eq!(c3.period, 3);

        let normal: Vec<String> = vec!["read:a", "read:b", "edit:a", "run:test", "read:c"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(!RecoveryController::detect_tool_cycle(&normal).detected);

        let mut rc = RecoveryController::default();
        assert_eq!(
            rc.handle_empty_response("fix bugs", None).action_type,
            RecoveryActionType::Warn
        );
        assert_eq!(
            rc.handle_empty_response("fix bugs", None).action_type,
            RecoveryActionType::Warn
        );
        assert_eq!(
            rc.handle_empty_response("fix bugs", None).action_type,
            RecoveryActionType::Warn
        );
        assert_eq!(
            rc.handle_empty_response("fix bugs", None).action_type,
            RecoveryActionType::Halt
        );
    }

    #[test]
    fn record_tool_result_trips_at_threshold_and_ignores_command_diagnostics() {
        let mut rc = RecoveryController::new(DEFAULT_STAGNATION_THRESHOLDS, 3);
        assert!(!rc.record_tool_result(true, true).trip_circuit_breaker);
        assert!(!rc.record_tool_result(true, false).trip_circuit_breaker);
        assert!(!rc.record_tool_result(true, false).trip_circuit_breaker);
        assert!(rc.record_tool_result(true, false).trip_circuit_breaker);
        let reset = rc.record_tool_result(false, false);
        assert!(!reset.trip_circuit_breaker);
        assert_eq!(reset.consecutive_failures, 0);
    }

    #[test]
    fn cloud_recovery_keeps_block_repetition_on_attempts_3_and_4() {
        use crate::agent::stagnation::{SignalHistoryRecord, CLOUD_STAGNATION_THRESHOLDS};
        let mut rc = RecoveryController::new(CLOUD_STAGNATION_THRESHOLDS, 5);
        let mut sd = StagnationDetector::new(CLOUD_STAGNATION_THRESHOLDS);
        for i in 1..=4 {
            sd.record_step(SignalHistoryRecord {
                turn: i,
                tool_call_id: format!("c-{i}"),
                normalized_tool: "view_file".to_string(),
                normalized_args: StagnationDetector::normalize_arguments(
                    &json!({ "path": "src/app.rs" }),
                ),
                result_fingerprint: "same".to_string(),
                workspace_fingerprint: "clean".to_string(),
                is_error: false,
                test_outcome: None,
                telemetry: None,
            });
        }
        let repeat_call = [ToolCallInput::new(
            "view_file",
            json!({ "path": "src/app.rs" }),
        )];
        // Simulate 2 prior recovery attempts (e.g. consecutive_cycle_detections was reset by an intervening Proceed).
        sd.increment_recovery_attempts();
        sd.increment_recovery_attempts();
        let a3 = rc.evaluate_tool_calls_with(&mut sd, &repeat_call, "fix");
        assert_eq!(a3.recovery_attempts, 3);
        assert_eq!(a3.action_type, RecoveryActionType::BlockRepetition);

        // Reset consecutive_cycle_detections via non-repeating Proceed check? Directly simulate attempt 4:
        let mut rc2 = RecoveryController::new(CLOUD_STAGNATION_THRESHOLDS, 5);
        let a4 = rc2.evaluate_tool_calls_with(&mut sd, &repeat_call, "fix");
        assert_eq!(a4.recovery_attempts, 4);
        assert_eq!(a4.action_type, RecoveryActionType::BlockRepetition);

        rc2.reset_repetition_on_real_change_with(&mut sd);
        assert_eq!(sd.recovery_attempts(), 0);
    }
}

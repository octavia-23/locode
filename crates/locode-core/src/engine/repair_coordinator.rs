//! Verification and repair-loop coordinator with stagnation detection and Architect escalation.
//!
//! Faithful port of `src/engine/repair-coordinator.ts` (`FP-S20`), preserving exact
//! `verification_completed` journal payload statuses via [`crate::journal`].

use crate::agent::stagnation::{SignalHistoryRecord, StagnationDetector, TestOutcome};
use crate::git_checkpoint::{CheckpointManager, UndoResult};
use crate::journal::{
    ExecutionJournal, JournalEventType, VerificationCategory, VerificationCompletedPayload,
    VerificationStatus,
};
use crate::types::{AgentContext, AgentMode, ChatMessage};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

static TYPECHECK_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(tsc|typecheck|check|lint|py_compile)\b").expect("static regex")
});
static TEST_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(test|pytest|cargo\s+test|go\s+test|jest|vitest|mocha)\b")
        .expect("static regex")
});
static BUILD_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(build|tsup|webpack|rollup|vite\s+build|cargo\s+build)\b")
        .expect("static regex")
});

/// Structured verification result matching `VerificationResult` in `src/agent/verifier.ts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifierOutcome {
    pub status: VerificationStatus,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Decoupled runner executing automated workspace verification.
pub trait CodeVerifierRunner {
    fn run(&self, cwd: &Path) -> VerifierOutcome;
}

/// Decoupled diagnosis adapter invoked when repair escalates to Architect mode.
pub trait ArchitectDiagnoser {
    fn diagnose(
        &self,
        error_output: &str,
        command: &str,
        recent_messages: &[ChatMessage],
        context: &AgentContext,
    ) -> String;
}

/// Classifies a verification command into the durable journal category.
pub fn classify_verification_category(v_result: &VerifierOutcome) -> VerificationCategory {
    if v_result.status == VerificationStatus::NotRun {
        return VerificationCategory::Custom;
    }
    let Some(cmd) = v_result.command.as_deref().filter(|c| !c.is_empty()) else {
        return VerificationCategory::Custom;
    };
    if TYPECHECK_CMD_RE.is_match(cmd) {
        return VerificationCategory::Typecheck;
    }
    if TEST_CMD_RE.is_match(cmd) {
        return VerificationCategory::Test;
    }
    if BUILD_CMD_RE.is_match(cmd) {
        return VerificationCategory::Build;
    }
    VerificationCategory::Custom
}

/// Summarizes a verification outcome for durable journal storage (max 500 chars).
pub fn summarize_verification_result(v_result: &VerifierOutcome) -> String {
    let reason = v_result
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let error_output = v_result
        .error_output
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match v_result.status {
        VerificationStatus::Passed => "Verification passed with 0 errors.".to_string(),
        VerificationStatus::NotRun => match reason {
            Some(r) => truncate_chars(&format!("Verification not run: {r}"), 500).to_string(),
            None => "Verification was not run (no verification command configured).".to_string(),
        },
        VerificationStatus::Inconclusive => match reason.or(error_output) {
            Some(detail) => {
                truncate_chars(&format!("Verification inconclusive: {detail}"), 500).to_string()
            }
            None => "Verification was inconclusive.".to_string(),
        },
        VerificationStatus::Failed => {
            if let Some(err) = error_output {
                truncate_chars(err, 500).to_string()
            } else if let Some(r) = reason {
                truncate_chars(&format!("Verification failed: {r}"), 500).to_string()
            } else {
                "Verification failed without error output.".to_string()
            }
        }
    }
}

/// Constructs the exact `verification_completed` journal payload.
pub fn build_verification_payload(v_result: &VerifierOutcome) -> VerificationCompletedPayload {
    VerificationCompletedPayload {
        command: v_result
            .command
            .clone()
            .filter(|c| !c.is_empty())
            .unwrap_or_else(|| "verify".to_string()),
        category: classify_verification_category(v_result),
        status: v_result.status,
        passed: v_result.status == VerificationStatus::Passed,
        summary: summarize_verification_result(v_result),
    }
}

/// Repair evaluation state returned by [`RepairCoordinator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepairStatus {
    Passed,
    RepairFeedback,
    ArchitectEscalated,
    StagnationHalt,
    NotRun,
    Inconclusive,
}

/// Result returned by [`RepairCoordinator::run_verification_and_diagnosis`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepairEvaluationResult {
    pub passed: bool,
    pub should_continue: bool,
    pub status: RepairStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_result: Option<VerifierOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feedback_directive: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architect_diagnosis: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Surfaced explicitly when appending `verification_completed` to the journal fails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub journal_error: Option<String>,
}

/// Coordinates automated verification, journal recording, stagnation detection,
/// and Architect escalation across repair attempts.
pub struct RepairCoordinator {
    cwd: PathBuf,
    checkpoint_manager: Arc<Mutex<CheckpointManager>>,
    max_repair_attempts: usize,
    current_repair_attempts: usize,
}

/// Input bundle for a single verification-and-diagnosis cycle.
pub struct RepairRunRequest<'a> {
    pub user_input: &'a str,
    pub step_count: u64,
    pub recent_messages: &'a [ChatMessage],
    pub context: &'a AgentContext,
}

impl RepairCoordinator {
    pub fn new(
        cwd: impl Into<PathBuf>,
        checkpoint_manager: Option<Arc<Mutex<CheckpointManager>>>,
        max_repair_attempts: usize,
    ) -> Self {
        let cwd = cwd.into();
        let checkpoint_manager = checkpoint_manager
            .unwrap_or_else(|| Arc::new(Mutex::new(CheckpointManager::new(cwd.clone()))));
        Self {
            cwd,
            checkpoint_manager,
            max_repair_attempts,
            current_repair_attempts: 0,
        }
    }

    pub fn repair_attempts(&self) -> usize {
        self.current_repair_attempts
    }

    pub fn max_repair_attempts(&self) -> usize {
        self.max_repair_attempts
    }

    pub fn reset_repair_attempts(&mut self) {
        self.current_repair_attempts = 0;
    }

    /// Runs verification, persists `verification_completed` to `journal` (when supplied),
    /// tracks stagnation signals on the shared `stagnation_detector`, and coordinates
    /// repair-attempt limits and Architect escalation.
    pub fn run_verification_and_diagnosis(
        &mut self,
        request: &RepairRunRequest<'_>,
        verifier: &dyn CodeVerifierRunner,
        architect: &dyn ArchitectDiagnoser,
        journal: Option<&mut ExecutionJournal>,
        stagnation_detector: &mut StagnationDetector,
    ) -> RepairEvaluationResult {
        let v_result = verifier.run(&self.cwd);

        let mut journal_error = None;
        if let Some(j) = journal {
            let payload = build_verification_payload(&v_result);
            if let Err(err) =
                j.record_typed_event(JournalEventType::VerificationCompleted, &payload, None)
            {
                journal_error = Some(err.to_string());
            }
        }

        let cmd_str = v_result
            .command
            .clone()
            .filter(|c| !c.is_empty())
            .unwrap_or_else(|| "verify".to_string());
        let fp_input = v_result
            .error_output
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(if v_result.passed { "PASSED" } else { "FAILED" });
        let current_ws = StagnationDetector::compute_workspace_fingerprint(&self.cwd);
        let mut norm_args = Map::new();
        norm_args.insert("command".to_string(), Value::String(cmd_str.clone()));
        stagnation_detector.record_step(SignalHistoryRecord {
            turn: request.step_count,
            tool_call_id: format!(
                "verify-{}-{}",
                request.step_count, self.current_repair_attempts
            ),
            normalized_tool: "verify".to_string(),
            normalized_args: norm_args,
            result_fingerprint: StagnationDetector::fingerprint_result(fp_input, !v_result.passed),
            workspace_fingerprint: current_ws,
            is_error: v_result.status == VerificationStatus::Failed,
            test_outcome: Some(TestOutcome {
                passed: v_result.status == VerificationStatus::Passed,
                error_signature: StagnationDetector::extract_error_signature(
                    v_result.error_output.as_deref().unwrap_or(""),
                ),
                command: Some(cmd_str.clone()),
            }),
            telemetry: None,
        });

        match v_result.status {
            VerificationStatus::Passed => {
                self.reset_repair_attempts();
                return RepairEvaluationResult {
                    passed: true,
                    should_continue: false,
                    status: RepairStatus::Passed,
                    v_result: Some(v_result),
                    feedback_directive: None,
                    architect_diagnosis: None,
                    reason: None,
                    journal_error,
                };
            }
            VerificationStatus::NotRun => {
                return RepairEvaluationResult {
                    passed: false,
                    should_continue: false,
                    status: RepairStatus::NotRun,
                    v_result: Some(v_result),
                    feedback_directive: None,
                    architect_diagnosis: None,
                    reason: None,
                    journal_error,
                };
            }
            VerificationStatus::Inconclusive => {
                return RepairEvaluationResult {
                    passed: false,
                    should_continue: false,
                    status: RepairStatus::Inconclusive,
                    v_result: Some(v_result),
                    feedback_directive: None,
                    architect_diagnosis: None,
                    reason: None,
                    journal_error,
                };
            }
            VerificationStatus::Failed => {}
        }

        // Failure path
        self.current_repair_attempts += 1;

        if self.current_repair_attempts > self.max_repair_attempts {
            return RepairEvaluationResult {
                passed: false,
                should_continue: false,
                status: RepairStatus::StagnationHalt,
                v_result: Some(v_result),
                feedback_directive: None,
                architect_diagnosis: None,
                reason: Some(format!(
                    "Maximum repair attempts exceeded ({} > {}). Halting cleanly with verification failure evidence.",
                    self.current_repair_attempts, self.max_repair_attempts
                )),
                journal_error,
            };
        }

        let stag_diag = stagnation_detector.diagnose();
        if stag_diag.stagnated {
            let rec_attempts = stagnation_detector.increment_recovery_attempts();
            if rec_attempts > stagnation_detector.thresholds().max_recovery_attempts {
                return RepairEvaluationResult {
                    passed: false,
                    should_continue: false,
                    status: RepairStatus::StagnationHalt,
                    v_result: Some(v_result),
                    feedback_directive: None,
                    architect_diagnosis: None,
                    reason: Some(format!(
                        "Verification failure stagnation limit exceeded ({rec_attempts} recovery attempts). Halting cleanly with evidence."
                    )),
                    journal_error,
                };
            }

            let directive =
                stagnation_detector.build_recovery_directive(request.user_input, &stag_diag);
            return RepairEvaluationResult {
                passed: false,
                should_continue: true,
                status: RepairStatus::RepairFeedback,
                v_result: Some(v_result),
                feedback_directive: Some(directive),
                architect_diagnosis: None,
                reason: Some(format!(
                    "Verification failure stagnation detected: {}",
                    stag_diag.summary
                )),
                journal_error,
            };
        }

        let err_out = v_result.error_output.as_deref().unwrap_or("");
        if self.current_repair_attempts >= 2 || request.context.mode == Some(AgentMode::Architect) {
            let diag_err = if err_out.is_empty() {
                "Verification test failed without output"
            } else {
                err_out
            };
            let diag_text =
                architect.diagnose(diag_err, &cmd_str, request.recent_messages, request.context);
            let directive = format!(
                "[AUTONOMOUS VERIFICATION FAILED - ARCHITECT ESCALATION]\n\
Command executed: `{cmd_str}`\n\
Compiler / Test failure:\n```\n{err_out}\n```\n\n\
Senior Architect Directive:\n{diag_text}\n\n\
Follow the Senior Architect's diagnosis above. Use 'edit_file' to apply the surgical fix to the affected files. Do not deviate from the plan."
            );
            return RepairEvaluationResult {
                passed: false,
                should_continue: true,
                status: RepairStatus::ArchitectEscalated,
                v_result: Some(v_result),
                feedback_directive: Some(directive),
                architect_diagnosis: Some(diag_text),
                reason: None,
                journal_error,
            };
        }

        let directive = format!(
            "[AUTONOMOUS VERIFICATION FAILED]\n\
Command executed: `{cmd_str}`\n\n\
Error output:\n```\n{err_out}\n```\n\n\
The modifications introduced compilation, syntax, or test errors. Analyze the stack trace above, locate the offending file and line, and use 'edit_file' to repair the error. Do not complete the task until the error is resolved."
        );
        RepairEvaluationResult {
            passed: false,
            should_continue: true,
            status: RepairStatus::RepairFeedback,
            v_result: Some(v_result),
            feedback_directive: Some(directive),
            architect_diagnosis: None,
            reason: None,
            journal_error,
        }
    }

    pub fn rollback_to_checkpoint(&mut self) -> UndoResult {
        match self.checkpoint_manager.lock() {
            Ok(mut cm) => cm.undo(),
            Err(_) => UndoResult {
                success: false,
                message: "Checkpoint manager lock poisoned.".to_string(),
            },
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
    use crate::agent::stagnation::StagnationThresholds;
    use crate::journal::ExecutionJournalOptions;
    use crate::secret_redactor::redact_value;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn test_ctx(cwd: &Path) -> AgentContext {
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: cwd.to_string_lossy().to_string(),
            auto_approve: true,
            allow_test_edits: None,
            model: "mock-model".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: None,
            api_base: None,
            api_key: None,
            num_ctx: None,
            interactive: Some(true),
            trust_project_mcp: None,
            hardware_profile: None,
            architect_model: None,
            mode: Some(AgentMode::Worker),
            llama_config: None,
            stagnation_thresholds: None,
            max_output_tokens: None,
            reasoning_budget: None,
            command_timeout_ms: None,
        }
    }

    struct QueueVerifier(RefCell<VecDeque<VerifierOutcome>>);
    impl CodeVerifierRunner for QueueVerifier {
        fn run(&self, _cwd: &Path) -> VerifierOutcome {
            self.0
                .borrow_mut()
                .pop_front()
                .expect("queued verifier outcome")
        }
    }

    struct StubArchitect(&'static str);
    impl ArchitectDiagnoser for StubArchitect {
        fn diagnose(
            &self,
            _error_output: &str,
            _command: &str,
            _recent_messages: &[ChatMessage],
            _context: &AgentContext,
        ) -> String {
            self.0.to_string()
        }
    }

    #[test]
    fn classifies_and_summarizes_all_verification_statuses() {
        let passed = VerifierOutcome {
            status: VerificationStatus::Passed,
            passed: true,
            command: Some("cargo test".to_string()),
            error_output: None,
            reason: None,
        };
        let p_payload = build_verification_payload(&passed);
        assert_eq!(p_payload.category, VerificationCategory::Test);
        assert_eq!(p_payload.status, VerificationStatus::Passed);
        assert!(p_payload.passed);
        assert_eq!(p_payload.summary, "Verification passed with 0 errors.");

        let not_run = VerifierOutcome {
            status: VerificationStatus::NotRun,
            passed: false,
            command: None,
            error_output: None,
            reason: Some("No verification command configured".to_string()),
        };
        let nr_payload = build_verification_payload(&not_run);
        assert_eq!(nr_payload.command, "verify");
        assert_eq!(nr_payload.category, VerificationCategory::Custom);
        assert_eq!(nr_payload.status, VerificationStatus::NotRun);
        assert!(!nr_payload.passed);
        assert!(nr_payload.summary.contains("Verification not run:"));

        let inconcl = VerifierOutcome {
            status: VerificationStatus::Inconclusive,
            passed: false,
            command: Some("npm run typecheck".to_string()),
            error_output: None,
            reason: Some("timed out".to_string()),
        };
        let ic_payload = build_verification_payload(&inconcl);
        assert_eq!(ic_payload.category, VerificationCategory::Typecheck);
        assert_eq!(ic_payload.status, VerificationStatus::Inconclusive);
        assert!(!ic_payload.passed);
        assert!(ic_payload
            .summary
            .contains("Verification inconclusive: timed out"));

        let failed = VerifierOutcome {
            status: VerificationStatus::Failed,
            passed: false,
            command: Some("cargo build".to_string()),
            error_output: Some("error[E0308]: mismatched types".to_string()),
            reason: None,
        };
        let f_payload = build_verification_payload(&failed);
        assert_eq!(f_payload.category, VerificationCategory::Build);
        assert_eq!(f_payload.status, VerificationStatus::Failed);
        assert!(!f_payload.passed);
        assert_eq!(f_payload.summary, "error[E0308]: mismatched types");
    }

    #[test]
    fn journals_verification_events_and_escalates_then_halts_on_stagnation() {
        let dir = temp_dir("locode-repair-coord");
        let ctx = test_ctx(&dir);
        let redactor = Arc::new(|v: &Value| redact_value(v, None));
        let mut journal = ExecutionJournal::new(ExecutionJournalOptions::new(&dir), redactor);
        journal.init().expect("journal init");

        let mut detector = StagnationDetector::new(StagnationThresholds {
            max_unchanged_failures: 3,
            max_recovery_attempts: 1,
            ..Default::default()
        });
        // Set max_repair_attempts above the 6 failure cycles so stagnation halt is exercised.
        let mut coord = RepairCoordinator::new(&dir, None, 10);
        let arch = StubArchitect("ROOT CAUSE: missing field");

        // 1st failure -> standard repair feedback
        let v1 = QueueVerifier(RefCell::new(VecDeque::from([VerifierOutcome {
            status: VerificationStatus::Failed,
            passed: false,
            command: Some("cargo test".to_string()),
            error_output: Some("Error: first failure".to_string()),
            reason: None,
        }])));
        let r1 = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "Fix bug",
                step_count: 1,
                recent_messages: &[],
                context: &ctx,
            },
            &v1,
            &arch,
            Some(&mut journal),
            &mut detector,
        );
        assert_eq!(r1.status, RepairStatus::RepairFeedback);
        assert!(r1.should_continue);
        assert!(r1.journal_error.is_none());

        // 2nd failure (different error) -> Architect escalation
        let v2 = QueueVerifier(RefCell::new(VecDeque::from([VerifierOutcome {
            status: VerificationStatus::Failed,
            passed: false,
            command: Some("cargo test".to_string()),
            error_output: Some("Error: second failure".to_string()),
            reason: None,
        }])));
        let r2 = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "Fix bug",
                step_count: 2,
                recent_messages: &[],
                context: &ctx,
            },
            &v2,
            &arch,
            Some(&mut journal),
            &mut detector,
        );
        assert_eq!(r2.status, RepairStatus::ArchitectEscalated);
        assert_eq!(
            r2.architect_diagnosis.as_deref(),
            Some("ROOT CAUSE: missing field")
        );

        // 3 identical failures -> first triggers recovery directive, next halts cleanly
        let v_same = QueueVerifier(RefCell::new(VecDeque::from([
            VerifierOutcome {
                status: VerificationStatus::Failed,
                passed: false,
                command: Some("cargo test".to_string()),
                error_output: Some("Error: stuck".to_string()),
                reason: None,
            },
            VerifierOutcome {
                status: VerificationStatus::Failed,
                passed: false,
                command: Some("cargo test".to_string()),
                error_output: Some("Error: stuck".to_string()),
                reason: None,
            },
            VerifierOutcome {
                status: VerificationStatus::Failed,
                passed: false,
                command: Some("cargo test".to_string()),
                error_output: Some("Error: stuck".to_string()),
                reason: None,
            },
            VerifierOutcome {
                status: VerificationStatus::Failed,
                passed: false,
                command: Some("cargo test".to_string()),
                error_output: Some("Error: stuck".to_string()),
                reason: None,
            },
        ])));
        let _ = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "Fix",
                step_count: 3,
                recent_messages: &[],
                context: &ctx,
            },
            &v_same,
            &arch,
            Some(&mut journal),
            &mut detector,
        );
        let _ = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "Fix",
                step_count: 4,
                recent_messages: &[],
                context: &ctx,
            },
            &v_same,
            &arch,
            Some(&mut journal),
            &mut detector,
        );
        let r5 = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "Fix",
                step_count: 5,
                recent_messages: &[],
                context: &ctx,
            },
            &v_same,
            &arch,
            Some(&mut journal),
            &mut detector,
        );
        assert_eq!(r5.status, RepairStatus::RepairFeedback);
        assert!(r5
            .reason
            .as_deref()
            .is_some_and(|s| s.contains("stagnation")));
        let r6 = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "Fix",
                step_count: 6,
                recent_messages: &[],
                context: &ctx,
            },
            &v_same,
            &arch,
            Some(&mut journal),
            &mut detector,
        );
        assert_eq!(r6.status, RepairStatus::StagnationHalt);
        assert!(!r6.should_continue);

        // Verify durable journal recorded exact verification_completed payloads
        let events = journal.read_events().expect("read events");
        assert_eq!(events.len(), 6);
        assert!(events
            .iter()
            .all(|e| e.event_type == JournalEventType::VerificationCompleted));
        assert_eq!(events[0].payload["status"], "failed");
        assert_eq!(events[0].payload["category"], "test");
        assert_eq!(events[0].payload["passed"], false);

        // Verify not-run and inconclusive stop cleanly without incrementing attempts
        let before_attempts = coord.repair_attempts();
        let v_nr = QueueVerifier(RefCell::new(VecDeque::from([VerifierOutcome {
            status: VerificationStatus::NotRun,
            passed: false,
            command: None,
            error_output: None,
            reason: Some("no script".to_string()),
        }])));
        let r_nr = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "Fix",
                step_count: 7,
                recent_messages: &[],
                context: &ctx,
            },
            &v_nr,
            &arch,
            Some(&mut journal),
            &mut detector,
        );
        assert_eq!(r_nr.status, RepairStatus::NotRun);
        assert!(!r_nr.should_continue);
        assert_eq!(coord.repair_attempts(), before_attempts);

        // Pass resets attempts
        let v_pass = QueueVerifier(RefCell::new(VecDeque::from([VerifierOutcome {
            status: VerificationStatus::Passed,
            passed: true,
            command: Some("cargo test".to_string()),
            error_output: None,
            reason: None,
        }])));
        let r_pass = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "Fix",
                step_count: 8,
                recent_messages: &[],
                context: &ctx,
            },
            &v_pass,
            &arch,
            Some(&mut journal),
            &mut detector,
        );
        assert_eq!(r_pass.status, RepairStatus::Passed);
        assert!(r_pass.passed);
        assert_eq!(coord.repair_attempts(), 0);

        let all_events = journal.read_events().expect("read all events");
        assert_eq!(all_events[6].payload["status"], "not-run");
        assert_eq!(all_events[7].payload["status"], "passed");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn surfaces_read_only_journal_error_explicitly() {
        let dir = temp_dir("locode-repair-ro-journal");
        let ctx = test_ctx(&dir);
        let mut ro_journal = ExecutionJournal::open_read_only(ExecutionJournalOptions::new(&dir));
        let mut coord = RepairCoordinator::new(&dir, None, 3);
        let mut detector = StagnationDetector::default();
        let v = QueueVerifier(RefCell::new(VecDeque::from([VerifierOutcome {
            status: VerificationStatus::Passed,
            passed: true,
            command: Some("cargo test".to_string()),
            error_output: None,
            reason: None,
        }])));
        let arch = StubArchitect("unused");
        let res = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "check",
                step_count: 1,
                recent_messages: &[],
                context: &ctx,
            },
            &v,
            &arch,
            Some(&mut ro_journal),
            &mut detector,
        );
        assert!(res.passed);
        assert!(res.journal_error.is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn enforces_max_repair_attempts_and_resets_cleanly() {
        let dir = temp_dir("locode-repair-max-attempts");
        let ctx = test_ctx(&dir);
        let mut detector = StagnationDetector::new(StagnationThresholds {
            max_unchanged_failures: 1,
            max_recovery_attempts: 5,
            ..Default::default()
        });
        let mut coord = RepairCoordinator::new(&dir, None, 2);
        let arch = StubArchitect("fix root cause");
        let fail = |msg: &str| VerifierOutcome {
            status: VerificationStatus::Failed,
            passed: false,
            command: Some("cargo test".to_string()),
            error_output: Some(msg.to_string()),
            reason: None,
        };

        // Attempts 1 and 2 are permitted (<= 2)
        let v = QueueVerifier(RefCell::new(VecDeque::from([
            fail("err 1"),
            fail("err 2"),
            fail("err 3"),
        ])));
        let r1 = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "fix",
                step_count: 1,
                recent_messages: &[],
                context: &ctx,
            },
            &v,
            &arch,
            None,
            &mut detector,
        );
        assert!(r1.should_continue);
        assert_eq!(coord.repair_attempts(), 1);

        let r2 = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "fix",
                step_count: 2,
                recent_messages: &[],
                context: &ctx,
            },
            &v,
            &arch,
            None,
            &mut detector,
        );
        assert!(r2.should_continue);
        assert_eq!(coord.repair_attempts(), 2);

        // Attempt 3 (> 2) MUST halt even though stagnation recovery still has budget
        let r3 = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "fix",
                step_count: 3,
                recent_messages: &[],
                context: &ctx,
            },
            &v,
            &arch,
            None,
            &mut detector,
        );
        assert!(!r3.should_continue);
        assert!(!r3.passed);
        assert_eq!(r3.status, RepairStatus::StagnationHalt);
        assert!(r3
            .reason
            .as_deref()
            .is_some_and(|s| s.contains("Maximum repair attempts exceeded")));

        // Reset restores repair budget
        coord.reset_repair_attempts();
        assert_eq!(coord.repair_attempts(), 0);
        let v_after_reset = QueueVerifier(RefCell::new(VecDeque::from([fail("err after reset")])));
        let r_after = coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "new turn",
                step_count: 4,
                recent_messages: &[],
                context: &ctx,
            },
            &v_after_reset,
            &arch,
            None,
            &mut detector,
        );
        assert!(r_after.should_continue);
        assert_eq!(coord.repair_attempts(), 1);

        // Zero max_repair_attempts halts on the very first failure
        let mut zero_coord = RepairCoordinator::new(&dir, None, 0);
        let v_zero = QueueVerifier(RefCell::new(VecDeque::from([fail("instant fail")])));
        let r_zero = zero_coord.run_verification_and_diagnosis(
            &RepairRunRequest {
                user_input: "check",
                step_count: 1,
                recent_messages: &[],
                context: &ctx,
            },
            &v_zero,
            &arch,
            None,
            &mut detector,
        );
        assert!(!r_zero.should_continue);
        assert_eq!(r_zero.status, RepairStatus::StagnationHalt);
        assert_eq!(zero_coord.repair_attempts(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rollback_to_checkpoint_operates_on_shared_checkpoint_manager() {
        let dir = temp_dir("locode-repair-shared-ckpt");
        let file = dir.join("app.rs");
        fs::write(&file, "v1\n").expect("seed");

        let shared_cm = Arc::new(Mutex::new(CheckpointManager::new(&dir)));
        let mut coord = RepairCoordinator::new(&dir, Some(Arc::clone(&shared_cm)), 3);

        // Checkpoint created and file snapshotted via the shared manager (simulating AgentLoop / TurnExecutor)
        {
            let mut cm = shared_cm.lock().expect("lock");
            cm.create_checkpoint(true);
            cm.record_pre_edit_file("app.rs")
                .expect("record pre-edit snapshot");
        }
        fs::write(&file, "v2\n").expect("modify");

        let undo = coord.rollback_to_checkpoint();
        assert!(undo.success, "expected real rollback: {}", undo.message);
        assert_eq!(fs::read_to_string(&file).expect("read"), "v1\n");

        let _ = fs::remove_dir_all(&dir);
    }
}

//! Explicit session lifecycle, budget tracking, cancellation propagation, mode pinning,
//! and journal replay/resume orchestration.
//!
//! Faithful port of `src/engine/session-runner.ts` (`FP-S22`).

use crate::agent::small_model::AgentTaskMode;
use crate::journal::{
    DurableJournalSnapshot, ExecutionJournal, ExecutionJournalOptions, JournalError,
    JournalEventType, JournalRecoveryManager, RecoveryInspectionReport, SnapshotUpdate,
    TaskCompletedPayload, TaskFailedPayload, TaskFinalStatus, TaskInterruptedPayload,
    TaskStartedPayload,
};
use crate::memory::{MemoryError, SaveSessionInput, SessionMemory, SessionMessage};
use crate::providers::types::ProviderUsage;
use crate::runtime::profiles::{CostPolicy, HarnessExecutionProfile};
use crate::secret_redactor::redact_value;
use crate::tools::terminal::CancellationToken;
use crate::types::{AgentContext, ChatMessage};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Explicit session lifecycle state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionLifecycleState {
    Idle,
    Initializing,
    Running,
    Completed,
    Stopped,
    Failed,
    Cancelled,
}

impl SessionLifecycleState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Initializing => "initializing",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Stopped => "stopped",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Stopped | Self::Failed | Self::Cancelled
        )
    }
}

/// Terminal status accepted by [`SessionRunner::finalize_session`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionFinalizeStatus {
    Success,
    Stopped,
    Failed,
    Cancelled,
}

/// Cumulative session execution and efficiency telemetry matching TS `SessionStats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionStats {
    pub turns: u64,
    pub total_tokens: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_duration_ms: f64,
    pub model_calls: u64,
    pub tool_calls: u64,
    pub successful_tool_calls: u64,
    pub failed_tool_calls: u64,
    pub empty_generations: u64,
    pub recoveries: u64,
    pub retries: u64,
    pub progress_loops_detected: u64,
    pub verification_runs: u64,
    pub tokens_saved_by_compression: u64,
    pub tokens_avoided_by_deduplication: u64,
}

/// Metric field identifiers for [`SessionRunner::increment_stat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SessionStatKey {
    Turns,
    TotalTokens,
    PromptTokens,
    CompletionTokens,
    ModelCalls,
    ToolCalls,
    SuccessfulToolCalls,
    FailedToolCalls,
    EmptyGenerations,
    Recoveries,
    Retries,
    ProgressLoopsDetected,
    VerificationRuns,
    TokensSavedByCompression,
    TokensAvoidedByDeduplication,
}

/// Outcome returned by [`SessionRunner::record_turn_metrics`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnMetricsOutcome {
    pub budget_exceeded: bool,
    pub alert_triggered: bool,
    pub reason: Option<String>,
}

/// Outcome returned by [`SessionRunner::check_budget_and_limits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetCheckOutcome {
    pub exceeded: bool,
    pub reason: Option<String>,
}

/// Optional conversation and checkpoint context persisted during finalization.
#[derive(Debug, Clone, Default)]
pub struct SessionFinalizeContext {
    pub model: Option<String>,
    pub messages: Option<Vec<ChatMessage>>,
    pub decisions: Vec<String>,
    pub recent_files: Vec<String>,
    pub pending_objectives: Vec<String>,
    pub completed_objectives: Vec<String>,
    pub checkpoint: Option<String>,
}

/// Errors surfaced by [`SessionRunner`].
#[derive(Debug, thiserror::Error)]
pub enum SessionRunnerError {
    #[error("journal error: {0}")]
    Journal(#[from] JournalError),
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),
    #[error("session lock poisoned: {0}")]
    LockPoisoned(&'static str),
}

/// Manages session state transitions, cancellation tokens, mode pinning,
/// durable execution journaling, and session memory persistence.
pub struct SessionRunner {
    cwd: PathBuf,
    journal_dir: Option<PathBuf>,
    journal: Arc<Mutex<ExecutionJournal>>,
    memory: Arc<Mutex<SessionMemory>>,
    stats: SessionStats,
    turn_cost: f64,
    objective: String,
    step_count: u64,
    state: SessionLifecycleState,
    pinned_mode: Option<AgentTaskMode>,
    cancel_token: CancellationToken,
}

impl SessionRunner {
    pub fn new(
        cwd: impl Into<PathBuf>,
        journal: Option<Arc<Mutex<ExecutionJournal>>>,
        memory: Option<Arc<Mutex<SessionMemory>>>,
    ) -> Self {
        let cwd = cwd.into();
        let journal_dir = journal
            .as_ref()
            .and_then(|j| j.lock().ok().map(|g| g.journal_dir().to_path_buf()));
        let journal = journal.unwrap_or_else(|| {
            let redactor = Arc::new(|v: &Value| redact_value(v, None));
            Arc::new(Mutex::new(ExecutionJournal::new(
                ExecutionJournalOptions::new(cwd.clone()),
                redactor,
            )))
        });
        let memory = memory.unwrap_or_else(|| Arc::new(Mutex::new(SessionMemory::new(&cwd, None))));
        Self {
            cwd,
            journal_dir,
            journal,
            memory,
            stats: SessionStats::default(),
            turn_cost: 0.0,
            objective: String::new(),
            step_count: 0,
            state: SessionLifecycleState::Idle,
            pinned_mode: None,
            cancel_token: CancellationToken::new(),
        }
    }

    pub fn with_journal_dir(mut self, journal_dir: Option<PathBuf>) -> Self {
        self.journal_dir = journal_dir;
        self
    }

    pub fn journal(&self) -> Arc<Mutex<ExecutionJournal>> {
        Arc::clone(&self.journal)
    }

    pub fn session_memory(&self) -> Arc<Mutex<SessionMemory>> {
        Arc::clone(&self.memory)
    }

    pub fn stats(&self) -> &SessionStats {
        &self.stats
    }

    pub fn stats_mut(&mut self) -> &mut SessionStats {
        &mut self.stats
    }

    pub fn state(&self) -> SessionLifecycleState {
        self.state
    }

    pub fn objective(&self) -> &str {
        &self.objective
    }

    pub fn turn_cost(&self) -> f64 {
        self.turn_cost
    }

    pub fn set_turn_cost(&mut self, cost: f64) {
        self.turn_cost = cost;
    }

    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    pub fn increment_step(&mut self) -> u64 {
        self.step_count += 1;
        self.step_count
    }

    pub fn increment_stat(&mut self, key: SessionStatKey, delta: u64) {
        match key {
            SessionStatKey::Turns => self.stats.turns += delta,
            SessionStatKey::TotalTokens => self.stats.total_tokens += delta,
            SessionStatKey::PromptTokens => self.stats.prompt_tokens += delta,
            SessionStatKey::CompletionTokens => self.stats.completion_tokens += delta,
            SessionStatKey::ModelCalls => self.stats.model_calls += delta,
            SessionStatKey::ToolCalls => self.stats.tool_calls += delta,
            SessionStatKey::SuccessfulToolCalls => self.stats.successful_tool_calls += delta,
            SessionStatKey::FailedToolCalls => self.stats.failed_tool_calls += delta,
            SessionStatKey::EmptyGenerations => self.stats.empty_generations += delta,
            SessionStatKey::Recoveries => self.stats.recoveries += delta,
            SessionStatKey::Retries => self.stats.retries += delta,
            SessionStatKey::ProgressLoopsDetected => self.stats.progress_loops_detected += delta,
            SessionStatKey::VerificationRuns => self.stats.verification_runs += delta,
            SessionStatKey::TokensSavedByCompression => {
                self.stats.tokens_saved_by_compression += delta
            }
            SessionStatKey::TokensAvoidedByDeduplication => {
                self.stats.tokens_avoided_by_deduplication += delta
            }
        }
    }

    pub fn pin_mode(&mut self, mode: Option<AgentTaskMode>) {
        self.pinned_mode = mode;
    }

    pub fn pinned_mode(&self) -> Option<AgentTaskMode> {
        self.pinned_mode
    }

    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancel_token.clone()
    }

    pub fn reset_cancellation(&mut self) -> CancellationToken {
        self.cancel_token = CancellationToken::new();
        self.cancel_token.clone()
    }

    pub fn cancel(&mut self) {
        self.cancel_token.cancel();
        if !self.state.is_terminal() {
            self.state = SessionLifecycleState::Cancelled;
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_token.is_cancelled()
    }

    /// Initializes a new turn session, resets per-turn counters, opens the journal,
    /// and emits `task_started`.
    pub fn initialize_session(
        &mut self,
        prompt: &str,
        profile: &HarnessExecutionProfile,
        context: &AgentContext,
    ) -> Result<(), SessionRunnerError> {
        self.state = SessionLifecycleState::Initializing;
        self.objective = prompt.to_string();
        self.step_count = 0;
        self.turn_cost = 0.0;

        let profile_map = match serde_json::to_value(profile) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        };
        let payload = TaskStartedPayload {
            objective: prompt.to_string(),
            model: context.model.clone(),
            provider: context
                .provider
                .map(|p| p.as_str().to_string())
                .unwrap_or_else(|| "ollama".to_string()),
            execution_profile: profile_map,
            cwd: context.cwd.clone(),
        };

        let mut journal = self
            .journal
            .lock()
            .map_err(|_| SessionRunnerError::LockPoisoned("journal"))?;
        journal.init()?;
        journal.record_typed_event(JournalEventType::TaskStarted, &payload, None)?;

        self.state = if self.cancel_token.is_cancelled() {
            SessionLifecycleState::Cancelled
        } else {
            SessionLifecycleState::Running
        };
        Ok(())
    }

    /// Accumulates usage metrics and enforces turn cost policies.
    pub fn record_turn_metrics(
        &mut self,
        usage: Option<&ProviderUsage>,
        reconciled_cost: Option<f64>,
        cost_policy: Option<&CostPolicy>,
    ) -> TurnMetricsOutcome {
        if let Some(u) = usage {
            self.stats.turns += 1;
            self.stats.total_tokens += u.total_tokens;
            self.stats.prompt_tokens += u.prompt_tokens;
            self.stats.completion_tokens += u.completion_tokens;
            self.stats.total_duration_ms += u.duration_ms;
        }

        if let Some(cost) = reconciled_cost {
            self.turn_cost = cost;
        }

        let mut budget_exceeded = false;
        let mut alert_triggered = false;
        let mut reason = None;

        if let Some(policy) = cost_policy {
            if policy.alert_on_cost_threshold == Some(true) && self.turn_cost >= 0.5 {
                alert_triggered = true;
            }
            if let Some(max_cost) = policy.max_cost_per_turn {
                if self.turn_cost >= max_cost {
                    budget_exceeded = true;
                    reason = Some(format!(
                        "Turn cost ${:.4} exceeded maximum allowed cost per turn (${:.2}).",
                        self.turn_cost, max_cost
                    ));
                }
            }
        }

        TurnMetricsOutcome {
            budget_exceeded,
            alert_triggered,
            reason,
        }
    }

    /// Checks whether the current turn cost exceeds the profile ceiling.
    pub fn check_budget_and_limits(&self, profile: &HarnessExecutionProfile) -> BudgetCheckOutcome {
        if let Some(max_cost) = profile.cost_policy.max_cost_per_turn {
            if self.turn_cost >= max_cost {
                return BudgetCheckOutcome {
                    exceeded: true,
                    reason: Some(format!(
                        "Turn cost ${:.4} exceeds maximum spend per turn limit (${:.2}).",
                        self.turn_cost, max_cost
                    )),
                };
            }
        }
        BudgetCheckOutcome {
            exceeded: false,
            reason: None,
        }
    }

    /// Writes a durable journal snapshot.
    pub fn persist_checkpoint(
        &self,
        data: Option<SnapshotUpdate>,
    ) -> Result<DurableJournalSnapshot, SessionRunnerError> {
        let mut journal = self
            .journal
            .lock()
            .map_err(|_| SessionRunnerError::LockPoisoned("journal"))?;
        Ok(journal.create_snapshot(data)?)
    }

    /// Inspects the persisted journal and disk hashes for safe crash-recovery replay.
    pub fn inspect_for_recovery(&self) -> Result<RecoveryInspectionReport, SessionRunnerError> {
        let mut manager = JournalRecoveryManager::new(&self.cwd, self.journal_dir.clone());
        Ok(manager.inspect_workspace_and_journal()?)
    }

    /// Finalizes the session, persists memory and terminal journal events, and writes
    /// a final snapshot.
    pub fn finalize_session(
        &mut self,
        status: SessionFinalizeStatus,
        summary: Option<&str>,
        context_state: Option<SessionFinalizeContext>,
    ) -> Result<(), SessionRunnerError> {
        if let Some(ref ctx) = context_state {
            if let Some(ref messages) = ctx.messages {
                let converted: Vec<SessionMessage> =
                    messages.iter().map(chat_to_session_message).collect();
                let mut memory = self
                    .memory
                    .lock()
                    .map_err(|_| SessionRunnerError::LockPoisoned("session memory"))?;
                memory.save_session(SaveSessionInput {
                    model: ctx.model.clone().unwrap_or_else(|| "default".to_string()),
                    messages: converted,
                    name: None,
                    session_id: None,
                    last_decisions: Some(ctx.decisions.clone()),
                    recent_files: Some(ctx.recent_files.clone()),
                    summary: Some(summary.unwrap_or("").to_string()),
                    objective: if self.objective.is_empty() {
                        None
                    } else {
                        Some(self.objective.clone())
                    },
                    checkpoint: ctx.checkpoint.clone(),
                    provider: None,
                    forked_from: None,
                    parent_session_id: None,
                })?;
            }
        }

        let mut journal = self
            .journal
            .lock()
            .map_err(|_| SessionRunnerError::LockPoisoned("journal"))?;

        match status {
            SessionFinalizeStatus::Success => {
                let payload = TaskCompletedPayload {
                    final_status: TaskFinalStatus::Success,
                    total_turns: self.step_count,
                    total_tool_calls: self.stats.tool_calls,
                    summary: summary.map(str::to_string),
                };
                journal.record_typed_event(JournalEventType::TaskCompleted, &payload, None)?;
                self.state = SessionLifecycleState::Completed;
            }
            SessionFinalizeStatus::Stopped => {
                let payload = TaskCompletedPayload {
                    final_status: TaskFinalStatus::Stopped,
                    total_turns: self.step_count,
                    total_tool_calls: self.stats.tool_calls,
                    summary: summary.map(str::to_string),
                };
                journal.record_typed_event(JournalEventType::TaskCompleted, &payload, None)?;
                self.state = SessionLifecycleState::Stopped;
            }
            SessionFinalizeStatus::Cancelled => {
                let last_seq = journal.snapshot().last_seq;
                let payload = TaskInterruptedPayload {
                    reason: summary.unwrap_or("Session cancelled by caller").to_string(),
                    last_sequence: last_seq,
                    interrupted_tool_calls: Vec::new(),
                };
                journal.record_typed_event(JournalEventType::TaskInterrupted, &payload, None)?;
                self.state = SessionLifecycleState::Cancelled;
            }
            SessionFinalizeStatus::Failed => {
                let payload = TaskFailedPayload {
                    error: summary.unwrap_or("Task execution failed").to_string(),
                    consecutive_failures: 1,
                };
                journal.record_typed_event(JournalEventType::TaskFailed, &payload, None)?;
                self.state = SessionLifecycleState::Failed;
            }
        }

        let snapshot_update = context_state.as_ref().map(|ctx| SnapshotUpdate {
            pending_objectives: Some(ctx.pending_objectives.clone()),
            completed_objectives: Some(ctx.completed_objectives.clone()),
            decisions: Some(ctx.decisions.clone()),
            checkpoint: ctx.checkpoint.clone(),
        });
        journal.create_snapshot(snapshot_update)?;
        Ok(())
    }
}

pub(crate) fn chat_to_session_message(msg: &ChatMessage) -> SessionMessage {
    let role = match msg.role {
        crate::types::MessageRole::System => "system",
        crate::types::MessageRole::User => "user",
        crate::types::MessageRole::Assistant => "assistant",
        crate::types::MessageRole::Tool => "tool",
    };
    let tool_calls = msg.tool_calls.as_ref().map(|calls| {
        calls
            .iter()
            .map(|c| crate::memory::SessionToolCall {
                id: c.id.clone(),
                call_type: c.call_type.clone(),
                function: crate::memory::SessionToolCallFunction {
                    name: c.function.name.clone(),
                    arguments: match &c.function.arguments {
                        crate::types::ToolCallArguments::Value(v) => v.clone(),
                        crate::types::ToolCallArguments::String(s) => Value::String(s.clone()),
                    },
                },
            })
            .collect()
    });
    let images = msg.images.as_ref().map(|imgs| {
        imgs.iter()
            .map(|i| crate::memory::SessionImage {
                url: i.url.clone(),
                name: i.name.clone(),
            })
            .collect()
    });
    SessionMessage {
        role: role.to_string(),
        content: msg.content.clone(),
        name: msg.name.clone(),
        tool_call_id: msg.tool_call_id.clone(),
        tool_calls,
        images,
    }
}

pub(crate) fn session_to_chat_message(msg: &SessionMessage) -> ChatMessage {
    let role = match msg.role.to_ascii_lowercase().as_str() {
        "system" => crate::types::MessageRole::System,
        "assistant" => crate::types::MessageRole::Assistant,
        "tool" => crate::types::MessageRole::Tool,
        _ => crate::types::MessageRole::User,
    };
    let tool_calls = msg.tool_calls.as_ref().map(|calls| {
        calls
            .iter()
            .map(|c| crate::types::ToolCall {
                id: c.id.clone(),
                call_type: c.call_type.clone(),
                function: crate::types::ToolCallFunction {
                    name: c.function.name.clone(),
                    arguments: match &c.function.arguments {
                        Value::String(s) => crate::types::ToolCallArguments::String(s.clone()),
                        other => crate::types::ToolCallArguments::Value(other.clone()),
                    },
                },
            })
            .collect()
    });
    let images = msg.images.as_ref().map(|imgs| {
        imgs.iter()
            .map(|i| crate::types::ChatImage {
                url: i.url.clone(),
                name: i.name.clone(),
            })
            .collect()
    });
    ChatMessage {
        role,
        content: msg.content.clone(),
        images,
        name: msg.name.clone(),
        tool_call_id: msg.tool_call_id.clone(),
        tool_calls,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::profiles::local_conservative_profile;
    use crate::types::ProviderType;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "locode-session-runner-{label}-{}-{nonce}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_ctx(cwd: &str) -> AgentContext {
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: cwd.to_string(),
            auto_approve: true,
            allow_test_edits: None,
            model: "mock-model".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: Some(ProviderType::Ollama),
            api_base: None,
            api_key: None,
            num_ctx: Some(8192),
            interactive: Some(false),
            trust_project_mcp: Some(false),
            hardware_profile: None,
            architect_model: None,
            mode: None,
            llama_config: None,
            stagnation_thresholds: None,
            max_output_tokens: None,
            reasoning_budget: None,
            command_timeout_ms: None,
        }
    }

    #[test]
    fn lifecycle_metrics_budget_pin_mode_and_finalize() {
        let tmp = TempDir::new("lifecycle");
        let journal_dir = tmp.0.join(".journal");
        let redactor = Arc::new(|v: &Value| redact_value(v, None));
        let journal = Arc::new(Mutex::new(ExecutionJournal::new(
            ExecutionJournalOptions {
                cwd: tmp.0.clone(),
                journal_dir: Some(journal_dir.clone()),
                session_id: None,
                task_id: None,
            },
            redactor,
        )));
        let memory = Arc::new(Mutex::new(SessionMemory::new(
            &tmp.0,
            Some(&tmp.0.join(".sessions")),
        )));
        let mut runner = SessionRunner::new(&tmp.0, Some(journal.clone()), Some(memory.clone()))
            .with_journal_dir(Some(journal_dir));

        assert_eq!(runner.state(), SessionLifecycleState::Idle);
        runner.pin_mode(Some(AgentTaskMode::Review));
        assert_eq!(runner.pinned_mode(), Some(AgentTaskMode::Review));

        let mut profile = local_conservative_profile();
        profile.cost_policy = CostPolicy {
            max_cost_per_turn: Some(1.0),
            alert_on_cost_threshold: Some(true),
            require_confirmation_above_cost: None,
        };
        let ctx = test_ctx(&tmp.0.to_string_lossy());
        runner
            .initialize_session("Audit auth", &profile, &ctx)
            .expect("init session");
        assert_eq!(runner.state(), SessionLifecycleState::Running);
        assert_eq!(runner.increment_step(), 1);
        runner.increment_stat(SessionStatKey::ToolCalls, 2);

        let m1 = runner.record_turn_metrics(
            Some(&ProviderUsage {
                prompt_tokens: 100,
                completion_tokens: 50,
                total_tokens: 150,
                duration_ms: 42.0,
                tokens_per_second: 10.0,
                prefill_tokens_per_second: None,
                prompt_ms: None,
                predicted_ms: None,
                cache_read_tokens: None,
                cache_creation_tokens: None,
                reasoning_tokens: None,
            }),
            Some(0.6),
            Some(&profile.cost_policy),
        );
        assert!(m1.alert_triggered);
        assert!(!m1.budget_exceeded);

        let m2 = runner.record_turn_metrics(None, Some(1.2), Some(&profile.cost_policy));
        assert!(m2.budget_exceeded);
        assert!(runner.check_budget_and_limits(&profile).exceeded);

        runner
            .finalize_session(
                SessionFinalizeStatus::Success,
                Some("Completed audit"),
                Some(SessionFinalizeContext {
                    model: Some("mock-model".to_string()),
                    messages: Some(vec![ChatMessage {
                        role: crate::types::MessageRole::User,
                        content: "Audit auth".to_string(),
                        images: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    }]),
                    decisions: vec!["Read-only".to_string()],
                    recent_files: vec!["src/lib.rs".to_string()],
                    pending_objectives: vec![],
                    completed_objectives: vec!["Audit auth".to_string()],
                    checkpoint: Some("ckpt-1".to_string()),
                }),
            )
            .expect("finalize");
        assert_eq!(runner.state(), SessionLifecycleState::Completed);

        let events = journal.lock().expect("lock").read_events().expect("events");
        assert_eq!(
            events.first().map(|e| e.event_type),
            Some(JournalEventType::TaskStarted)
        );
        assert_eq!(
            events.last().map(|e| e.event_type),
            Some(JournalEventType::TaskCompleted)
        );
        assert!(memory.lock().expect("lock").load_session(None).is_some());
    }

    #[test]
    fn cancellation_transitions_cleanly_to_cancelled() {
        let tmp = TempDir::new("cancel");
        let mut runner = SessionRunner::new(&tmp.0, None, None);
        let token = runner.cancellation_token();
        assert!(!token.is_cancelled());
        runner.cancel();
        assert!(token.is_cancelled());
        assert!(runner.is_cancelled());
        assert_eq!(runner.state(), SessionLifecycleState::Cancelled);
    }
}

//! Unified `AgentLoop` execution engine combining providers, context management,
//! tool dispatch, turn execution, session lifecycle, durable journaling, checkpoints,
//! project & session memory, repo maps, review mode, local vector search, skills,
//! MCP servers, verification, and typed [`AgentEvent`] callbacks.
//!
//! Faithful port of `src/agent/loop.ts` (`FP-S03`). Both `locode-cli` and
//! `DesktopHost` consume this single engine.

use crate::agent::architect::ArchitectEngine;
use crate::agent::context::{
    CompactOptions, ContextBudgetBreakdown, ContextCompactionEvent, ContextEngine,
    ForceCompactResult, RawContextPreview, RepositoryMap, TurnSnapshotInput,
};
use crate::agent::mentions::resolve_file_mentions;
use crate::agent::prompt::{build_system_prompt, SystemPromptOptions};
use crate::agent::repomap::RepoMapGenerator;
use crate::agent::review::{is_review_tool, ReviewSession};
use crate::agent::skills::{
    discover_skills, format_skills_index, DiscoverSkillsOptions, DiscoveredSkill,
};
use crate::agent::small_model::{
    collect_known_paths, compact_model_from_context, explicitly_disables_tools, infer_task_mode,
    inspect_small_model_tool_call, request_tools, AgentTaskMode, GuardAction, ToolCallRecord,
};
use crate::agent::stagnation::{
    StagnationDetector, StagnationThresholds, CLOUD_STAGNATION_THRESHOLDS,
    DEFAULT_STAGNATION_THRESHOLDS,
};
use crate::agent::verifier::{CodeVerifier, VerificationStatus as VerifierStatus};
use crate::engine::permission_engine::{PermissionEngine, PermissionPolicy};
use crate::engine::recovery_controller::{RecoveryActionType, RecoveryController};
use crate::engine::repair_coordinator::{
    ArchitectDiagnoser, CodeVerifierRunner, RepairCoordinator, RepairRunRequest, RepairStatus,
    VerifierOutcome,
};
use crate::engine::session_runner::{
    session_to_chat_message, SessionFinalizeContext, SessionFinalizeStatus, SessionRunner,
    SessionStatKey, SessionStats,
};
use crate::engine::tool_dispatcher::{PromptHandler, ToolDispatcher};
use crate::engine::turn_executor::{
    GenerationOutcomeType, NormalizedToolCallItem, TurnBatchExecutionOptions,
    TurnBatchProgressTracker, TurnEventHooks, TurnExecutor,
};
use crate::engine::types::{DurableToolResult, ExecutionState};
use crate::git_checkpoint::{CheckpointManager, UndoResult};
use crate::journal::{
    ExecutionJournal, ExecutionJournalOptions, JournalEventType, JournalRecoveryManager,
    JournalTokenUsage, ModelRequestStartedPayload, ModelResponseReceivedPayload,
    RecoveryInspectionReport, RecoveryTarget, SnapshotUpdate, ToolCallProposedPayload,
    VerificationStatus as JournalVerificationStatus,
};
use crate::mcp::McpManager;
use crate::memory::{
    ForkSessionOptions, MemoryError, ProjectCommandCategory, ProjectMemory, SerializedSession,
    SessionMemory, SessionMetadata,
};
use crate::providers::factory::create_llm_provider;
use crate::providers::types::{
    get_default_capabilities, ChatOptions, LlmProvider, ProviderUsage, ThinkingOption,
    TokenCallback, ToolChoice,
};
use crate::runtime::pricing::{estimate_preflight_cost, reconcile_usage_cost, TokenUsage};
use crate::runtime::profiles::{
    resolve_execution_profile, HarnessExecutionProfile, HarnessExecutionProfileOverrides,
    PrivacyPolicy, PrivacyPolicyOverride,
};
use crate::secret_redactor::{redact_secrets_from_messages, redact_value};
use crate::tools::index::ToolRegistry;
use crate::tools::terminal::CancellationToken;
use crate::types::{
    AgentContext, ChatImage, ChatMessage, CommandProgress, MessageRole, ProviderType,
    ThinkingLevel, ToolCall, ToolCallArguments, ToolCallFunction,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

static COLLOQUIAL_NUDGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:continue|continu3|proceed|go on|work|work man|more|next|do it|keep going|carry on)[\s.!]*$")
        .expect("static regex")
});
static PREAMBLE_THINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)^\s*<think>[\s\S]*?</think>").expect("static regex"));
static PREAMBLE_SENTENCE_BREAK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\r\n]|[.!?:]\s+\S").expect("static regex"));
static PREAMBLE_ACTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:let me|let's|i will|i['’]ll|i(?:['’]m| am) going to|next i need to|proceeding to)\s+(?:now\s+)?(?:read|check|run|inspect|look|see|fix|examine|edit|write|test|verify|update|modify|create)\b")
        .expect("static regex")
});
static PREAMBLE_TARGET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:files?|repo(?:sitory)?|workspace|code(?:base)?|project|tests?|commands?|logs?|diff|build|lint)\b|\b[\w-]+\.[\w-]+\b")
        .expect("static regex")
});
static TASK_MOD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(add|fix|edit|modify|update|change|create|implement|style|improve|refactor|remove|delete|write|build|setup|redesign)\b")
        .expect("static regex")
});
static VERIF_TYPECHECK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(tsc|typecheck|mypy|py_compile)\b").expect("static regex"));
static VERIF_LINT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(eslint|lint|ruff|clippy|flake8)\b").expect("static regex")
});
static VERIF_TEST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(test|pytest|vitest|jest|mocha|cargo\s+test|go\s+test)\b")
        .expect("static regex")
});
static VERIF_BUILD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(build|tsup|vite\s+build|cargo\s+build|go\s+build)\b").expect("static regex")
});

/// Typed lifecycle and streaming events emitted by [`AgentLoop`] to both
/// `locode-cli` and `DesktopHost`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    StateChanged {
        state: ExecutionState,
    },
    Token {
        text: String,
    },
    Reasoning {
        text: String,
    },
    AssistantMessage {
        content: String,
    },
    ToolCallStarted {
        call_id: String,
        tool_name: String,
        arguments: Map<String, Value>,
    },
    ToolCallResult {
        result: DurableToolResult,
    },
    Warning {
        message: String,
    },
    Error {
        message: String,
    },
    Info {
        message: String,
    },
    Usage {
        usage: ProviderUsage,
    },
    Compacted {
        event: ContextCompactionEvent,
    },
    Verification {
        result: VerifierOutcome,
    },
    CommandProgress {
        progress: CommandProgress,
    },
    MentionedFiles {
        files: Vec<String>,
    },
    TurnCompleted {
        final_status: String,
        summary: String,
        steps: u32,
    },
}

/// Callback receiving typed [`AgentEvent`] notifications.
pub type AgentEventSink = Arc<dyn Fn(AgentEvent) + Send + Sync>;

/// Terminal result returned by [`AgentLoop::run`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentRunResult {
    pub final_state: ExecutionState,
    pub final_message: String,
    pub steps_taken: u32,
    pub stats: SessionStats,
    pub cancelled: bool,
    pub review_completed: bool,
}

/// Optional error surfaced by [`AgentLoop`] control operations.
#[derive(Debug, thiserror::Error)]
pub enum AgentLoopError {
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),
    #[error("session runner error: {0}")]
    Session(#[from] crate::engine::session_runner::SessionRunnerError),
    #[error("journal error: {0}")]
    Journal(#[from] crate::journal::JournalError),
    #[error("internal lock poisoned: {0}")]
    LockPoisoned(&'static str),
}

struct EventTurnHooks {
    sink: Option<AgentEventSink>,
}

impl TurnEventHooks for EventTurnHooks {
    fn on_before_tool(&self, tool_name: &str, call_id: &str, args: &Map<String, Value>) {
        if let Some(s) = &self.sink {
            s(AgentEvent::ToolCallStarted {
                call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                arguments: args.clone(),
            });
        }
    }

    fn on_after_tool(&self, item: &crate::engine::turn_executor::ExecutedToolItem) {
        if let Some(s) = &self.sink {
            if let Some(durable) = &item.durable_result {
                s(AgentEvent::ToolCallResult {
                    result: durable.clone(),
                });
            }
        }
    }

    fn on_warning(&self, message: &str) {
        if let Some(s) = &self.sink {
            s(AgentEvent::Warning {
                message: message.to_string(),
            });
        }
    }

    fn on_error(&self, message: &str) {
        if let Some(s) = &self.sink {
            s(AgentEvent::Error {
                message: message.to_string(),
            });
        }
    }

    fn on_info(&self, message: &str) {
        if let Some(s) = &self.sink {
            s(AgentEvent::Info {
                message: message.to_string(),
            });
        }
    }
}

/// Bridges `AgentLoop`'s `PromptHandler` + `AgentEventSink` for approval & progress forwarding.
struct LoopPromptAdapter {
    inner: Option<Arc<dyn PromptHandler>>,
    sink: Option<AgentEventSink>,
}

impl PromptHandler for LoopPromptAdapter {
    fn confirm_approval<'a>(
        &'a self,
        tool_name: &'a str,
        args: &'a Map<String, Value>,
        reason: Option<&'a str>,
    ) -> crate::engine::tool_dispatcher::DispatchFuture<'a, bool> {
        match &self.inner {
            Some(h) => h.confirm_approval(tool_name, args, reason),
            None => Box::pin(async { false }),
        }
    }

    fn on_before_approval(&self) {
        if let Some(h) = &self.inner {
            h.on_before_approval();
        }
    }

    fn on_execution_started(&self, tool_name: &str, args: &Map<String, Value>) {
        if let Some(h) = &self.inner {
            h.on_execution_started(tool_name, args);
        }
    }

    fn on_progress(&self, progress: CommandProgress) {
        if let Some(h) = &self.inner {
            h.on_progress(progress.clone());
        }
        if let Some(s) = &self.sink {
            s(AgentEvent::CommandProgress { progress });
        }
    }
}

struct PrecomputedVerifier(VerifierOutcome);
impl CodeVerifierRunner for PrecomputedVerifier {
    fn run(&self, _cwd: &Path) -> VerifierOutcome {
        self.0.clone()
    }
}

struct PlaceholderArchitect;
impl ArchitectDiagnoser for PlaceholderArchitect {
    fn diagnose(
        &self,
        error_output: &str,
        command: &str,
        _recent_messages: &[ChatMessage],
        _context: &AgentContext,
    ) -> String {
        format!("Automated escalation triggered for failing `{command}`:\n{error_output}")
    }
}

fn is_tool_action_preamble(text: &str) -> bool {
    let preamble = PREAMBLE_THINK_RE.replace(text, "");
    let trimmed = preamble.trim();
    if trimmed.chars().count() > 240 || PREAMBLE_SENTENCE_BREAK_RE.is_match(trimmed) {
        return false;
    }
    PREAMBLE_ACTION_RE.is_match(trimmed) && PREAMBLE_TARGET_RE.is_match(trimmed)
}

fn map_verifier_status(status: VerifierStatus) -> JournalVerificationStatus {
    match status {
        VerifierStatus::Passed => JournalVerificationStatus::Passed,
        VerifierStatus::Failed => JournalVerificationStatus::Failed,
        VerifierStatus::NotRun => JournalVerificationStatus::NotRun,
        VerifierStatus::Inconclusive => JournalVerificationStatus::Inconclusive,
    }
}

fn classify_verified_command(command: &str) -> Option<ProjectCommandCategory> {
    if VERIF_TYPECHECK_RE.is_match(command) {
        return Some(ProjectCommandCategory::Typecheck);
    }
    if VERIF_LINT_RE.is_match(command) {
        return Some(ProjectCommandCategory::Lint);
    }
    if VERIF_TEST_RE.is_match(command) {
        return Some(ProjectCommandCategory::Test);
    }
    if VERIF_BUILD_RE.is_match(command) {
        return Some(ProjectCommandCategory::Build);
    }
    None
}

fn is_cloud_context(context: &AgentContext) -> bool {
    context.provider.is_some_and(ProviderType::is_cloud)
}

fn parse_stagnation_thresholds(value: Option<&Value>, is_cloud: bool) -> StagnationThresholds {
    let base = if is_cloud {
        CLOUD_STAGNATION_THRESHOLDS
    } else {
        DEFAULT_STAGNATION_THRESHOLDS
    };
    let Some(val) = value else {
        return base;
    };
    serde_json::from_value::<StagnationThresholds>(val.clone()).unwrap_or(base)
}

/// Unified native Rust Locode agent engine (`FP-S03`).
pub struct AgentLoop {
    context: AgentContext,
    provider: Arc<dyn LlmProvider>,
    messages: Vec<ChatMessage>,
    context_engine: ContextEngine,
    checkpoint_manager: Arc<Mutex<CheckpointManager>>,
    mcp_manager: Arc<tokio::sync::Mutex<McpManager>>,
    tool_registry: Arc<Mutex<ToolRegistry>>,
    session_memory: Arc<Mutex<SessionMemory>>,
    project_memory: Option<ProjectMemory>,
    project_memory_summary: String,
    project_memory_loaded_for_cwd: String,
    journal: Arc<Mutex<ExecutionJournal>>,
    session_runner: SessionRunner,
    repair_coordinator: RepairCoordinator,
    stagnation_detector: StagnationDetector,
    recovery_controller: RecoveryController,
    tool_dispatcher: Arc<ToolDispatcher>,
    turn_executor: TurnExecutor,
    execution_profile: HarnessExecutionProfile,
    pinned_mode: Option<AgentTaskMode>,
    active_mode: Option<AgentTaskMode>,
    last_prompt_key: String,
    small_model_history: Vec<ToolCallRecord>,
    discovered_skills: Vec<DiscoveredSkill>,
    repo_map_gen: RepoMapGenerator,
    state: ExecutionState,
    event_sink: Option<AgentEventSink>,
    prompt_handler: Option<Arc<dyn PromptHandler>>,
    custom_verify_command: Option<String>,
    skip_auto_verification: bool,
    stats: SessionStats,
    cancel_token: CancellationToken,
    initialized: bool,
}

impl RecoveryTarget for AgentLoop {
    fn set_execution_profile(&mut self, profile: &Map<String, Value>) {
        if let Ok(parsed) =
            serde_json::from_value::<HarnessExecutionProfile>(Value::Object(profile.clone()))
        {
            self.execution_profile = parsed;
        }
    }

    fn set_objective(&mut self, objective: &str) {
        self.context_engine.set_objective(objective);
    }

    fn add_decision(&mut self, decision: &str) {
        self.context_engine.add_decision(decision);
    }
}

impl AgentLoop {
    /// Constructs a new `AgentLoop` using either a caller-supplied provider (e.g. a mock
    /// in tests or a shared host provider) or [`create_llm_provider`].
    pub fn new(
        mut context: AgentContext,
        custom_provider: Option<Arc<dyn LlmProvider>>,
        event_sink: Option<AgentEventSink>,
        prompt_handler: Option<Arc<dyn PromptHandler>>,
    ) -> Self {
        let provider: Arc<dyn LlmProvider> = match custom_provider {
            Some(p) => p,
            None => Arc::from(create_llm_provider(&context)),
        };

        let effective_num_ctx = context
            .num_ctx
            .or_else(|| provider.get_num_ctx())
            .unwrap_or(8192);
        context.num_ctx = Some(effective_num_ctx);

        let cwd = PathBuf::from(&context.cwd);
        let session_dir = context.session_dir.as_deref().map(PathBuf::from);
        let is_cloud = is_cloud_context(&context);

        let context_engine = ContextEngine::new(effective_num_ctx as usize, &cwd);
        let checkpoint_manager = Arc::new(Mutex::new(CheckpointManager::new(&cwd)));
        let mcp_manager = Arc::new(tokio::sync::Mutex::new(McpManager::new(
            &cwd,
            context.trust_project_mcp.unwrap_or(false),
        )));
        let tool_registry = Arc::new(Mutex::new(ToolRegistry::new()));
        let session_memory = Arc::new(Mutex::new(SessionMemory::new(&cwd, session_dir.as_deref())));
        let project_memory = ProjectMemory::new(&cwd, session_dir.as_deref()).ok();

        let redactor = Arc::new(|v: &Value| redact_value(v, None));
        let journal = Arc::new(Mutex::new(ExecutionJournal::new(
            ExecutionJournalOptions {
                cwd: cwd.clone(),
                journal_dir: session_dir.clone(),
                session_id: None,
                task_id: None,
            },
            redactor,
        )));
        let session_runner = SessionRunner::new(
            &cwd,
            Some(Arc::clone(&journal)),
            Some(Arc::clone(&session_memory)),
        )
        .with_journal_dir(session_dir);
        let cancel_token = session_runner.cancellation_token();

        let thresholds =
            parse_stagnation_thresholds(context.stagnation_thresholds.as_ref(), is_cloud);
        let stagnation_detector = StagnationDetector::new(thresholds);
        let repair_coordinator =
            RepairCoordinator::new(&cwd, Some(Arc::clone(&checkpoint_manager)), 3);
        let recovery_controller =
            RecoveryController::new(thresholds, if is_cloud { 10 } else { 5 });

        let execution_profile = resolve_execution_profile(is_cloud, None, None);
        let permission_engine = PermissionEngine::new(PermissionPolicy {
            read_only: Some(false),
            allow_outside_workspace: Some(false),
            allow_network: Some(execution_profile.privacy_policy.allow_web_access),
            allowed_commands: Vec::new(),
            blocked_commands: Vec::new(),
            auto_approve: Some(context.auto_approve),
            allow_test_edits: context.allow_test_edits,
            allow_global_mutations: None,
        });

        let adapter: Arc<dyn PromptHandler> = Arc::new(LoopPromptAdapter {
            inner: prompt_handler.clone(),
            sink: event_sink.clone(),
        });
        let mut dispatcher = ToolDispatcher::new(
            &cwd,
            Some(permission_engine),
            if prompt_handler.is_some() {
                Some(adapter)
            } else {
                None
            },
            Some(Arc::clone(&journal)),
        );
        dispatcher.set_checkpoint_manager(Some(Arc::clone(&checkpoint_manager)));
        dispatcher.set_mcp_manager(Some(Arc::clone(&mcp_manager)));
        dispatcher.set_tool_registry(Arc::clone(&tool_registry));
        dispatcher.set_subagent_provider(Some(Arc::clone(&provider)));
        dispatcher.set_cloud_mode(is_cloud);
        if let Some(allow_tests) = context.allow_test_edits {
            dispatcher.set_allow_test_edits(allow_tests);
        }
        let tool_dispatcher = Arc::new(dispatcher);

        let turn_executor = TurnExecutor::new(
            Arc::clone(&tool_dispatcher),
            Arc::clone(&tool_registry),
            Some(Arc::clone(&journal)),
            Some(Arc::clone(&checkpoint_manager)),
        );

        Self {
            context,
            provider,
            messages: Vec::new(),
            context_engine,
            checkpoint_manager,
            mcp_manager,
            tool_registry,
            session_memory,
            project_memory,
            project_memory_summary: String::new(),
            project_memory_loaded_for_cwd: String::new(),
            journal,
            session_runner,
            repair_coordinator,
            stagnation_detector,
            recovery_controller,
            tool_dispatcher,
            turn_executor,
            execution_profile,
            pinned_mode: None,
            active_mode: None,
            last_prompt_key: String::new(),
            small_model_history: Vec::new(),
            discovered_skills: Vec::new(),
            repo_map_gen: RepoMapGenerator::new(cwd),
            state: ExecutionState::Idle,
            event_sink,
            prompt_handler,
            custom_verify_command: None,
            skip_auto_verification: false,
            stats: SessionStats::default(),
            cancel_token,
            initialized: false,
        }
    }

    pub fn set_event_sink(&mut self, sink: Option<AgentEventSink>) {
        self.event_sink = sink;
    }

    pub fn set_custom_verify_command(&mut self, cmd: Option<String>) {
        self.custom_verify_command = cmd;
    }

    pub fn set_skip_auto_verification(&mut self, skip: bool) {
        self.skip_auto_verification = skip;
    }

    pub fn set_execution_profile(&mut self, overrides: &HarnessExecutionProfileOverrides) {
        let is_cloud = is_cloud_context(&self.context);
        let mut next = resolve_execution_profile(is_cloud, Some(overrides), None);
        if overrides.name.is_none() {
            next.name = self.execution_profile.name.clone();
        }
        self.execution_profile = next;
    }

    pub fn execution_profile(&self) -> &HarnessExecutionProfile {
        &self.execution_profile
    }

    pub fn set_privacy_policy(&mut self, privacy: PrivacyPolicy) {
        let po = PrivacyPolicyOverride {
            allow_full_repo_context: Some(privacy.allow_full_repo_context),
            allow_web_access: Some(privacy.allow_web_access),
            redact_secrets: Some(privacy.redact_secrets),
        };
        let is_cloud = is_cloud_context(&self.context);
        self.execution_profile = resolve_execution_profile(is_cloud, None, Some(&po));
    }

    pub fn set_mode(&mut self, mode: Option<AgentTaskMode>) {
        self.pinned_mode = mode;
        self.active_mode = mode;
        self.session_runner.pin_mode(mode);
        self.last_prompt_key.clear();
    }

    pub fn mode(&self) -> Option<AgentTaskMode> {
        self.pinned_mode.or(self.active_mode)
    }

    pub fn state(&self) -> ExecutionState {
        self.state
    }

    pub fn context(&self) -> &AgentContext {
        &self.context
    }

    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    pub fn stats(&self) -> SessionStats {
        let engine_stats = self.context_engine.get_stats();
        let mut s = self.stats.clone();
        s.tokens_saved_by_compression = engine_stats.tokens_saved_by_compression as u64;
        s.tokens_avoided_by_deduplication = engine_stats.tokens_avoided_by_deduplication as u64;
        s
    }

    pub fn journal(&self) -> Arc<Mutex<ExecutionJournal>> {
        Arc::clone(&self.journal)
    }

    pub fn session_runner(&self) -> &SessionRunner {
        &self.session_runner
    }

    pub fn checkpoint_manager(&self) -> Arc<Mutex<CheckpointManager>> {
        Arc::clone(&self.checkpoint_manager)
    }

    pub fn tool_dispatcher(&self) -> Arc<ToolDispatcher> {
        Arc::clone(&self.tool_dispatcher)
    }

    pub fn context_engine(&self) -> &ContextEngine {
        &self.context_engine
    }

    pub fn recovery_controller(&self) -> &RecoveryController {
        &self.recovery_controller
    }

    pub fn stagnation_detector(&self) -> &StagnationDetector {
        &self.stagnation_detector
    }

    pub fn discovered_skills(&self) -> &[DiscoveredSkill] {
        &self.discovered_skills
    }

    pub fn cancel(&mut self) {
        self.cancel_token.cancel();
        self.session_runner.cancel();
    }

    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancel_token.clone()
    }

    pub fn reset_cancellation(&mut self) -> CancellationToken {
        let tok = self.session_runner.reset_cancellation();
        self.cancel_token = tok.clone();
        tok
    }

    pub fn has_prompt_handler(&self) -> bool {
        self.prompt_handler.is_some()
    }

    pub fn build_repo_map(&mut self) -> RepositoryMap {
        self.context_engine.get_repository_map()
    }

    pub fn undo(&self) -> UndoResult {
        match self.checkpoint_manager.lock() {
            Ok(mut cm) => cm.undo(),
            Err(_) => UndoResult {
                success: false,
                message: "Checkpoint manager lock poisoned.".to_string(),
            },
        }
    }

    pub fn get_context_budget(&self) -> ContextBudgetBreakdown {
        let objective = self.context_engine.get_task_state().objective.clone();
        let active_tools = self.select_active_tools(&objective, self.mode());
        self.context_engine
            .get_budget_breakdown(&self.messages, &active_tools, None)
    }

    pub fn get_raw_context_preview(
        &self,
        max_chars_per_message: usize,
        max_messages: usize,
    ) -> RawContextPreview {
        let objective = self.context_engine.get_task_state().objective.clone();
        let active_tools = self.select_active_tools(&objective, self.mode());
        let redacted = redact_secrets_from_messages(&self.messages);
        self.context_engine.build_raw_context_preview(
            &redacted,
            &active_tools,
            max_chars_per_message,
            max_messages,
        )
    }

    pub fn force_compact(
        &mut self,
        keep_recent_messages: Option<usize>,
        synthesized_findings: Option<&str>,
    ) -> ForceCompactResult {
        let objective = self.context_engine.get_task_state().objective.clone();
        let active_tools = self.select_active_tools(&objective, self.mode());
        let res = self.context_engine.force_compact(
            &mut self.messages,
            &active_tools,
            keep_recent_messages.unwrap_or(6),
            synthesized_findings,
        );
        if res.compacted {
            self.small_model_history.clear();
        }
        self.emit(AgentEvent::Compacted {
            event: res.event.clone(),
        });
        res
    }

    pub fn clear_history(&mut self) -> Result<(), AgentLoopError> {
        self.small_model_history.clear();
        self.repair_coordinator.reset_repair_attempts();
        self.context_engine.reset_telemetry();
        let sys_prompt = self.build_current_system_prompt(self.mode());
        self.messages = vec![ChatMessage {
            role: MessageRole::System,
            content: sys_prompt,
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        if let Ok(mem) = self.session_memory.lock() {
            mem.clear_session()?;
        }
        Ok(())
    }

    pub fn fork_session(&self, name: Option<String>) -> Result<SerializedSession, AgentLoopError> {
        let mut mem = self
            .session_memory
            .lock()
            .map_err(|_| AgentLoopError::LockPoisoned("session memory"))?;
        let state = self.context_engine.get_task_state().clone();
        let msgs = self
            .messages
            .iter()
            .map(crate::engine::session_runner::chat_to_session_message)
            .collect();
        Ok(mem.fork_session(ForkSessionOptions {
            name,
            messages: Some(msgs),
            last_decisions: Some(state.decisions),
            recent_files: Some(state.relevant_files),
            summary: Some(state.objective),
            checkpoint: None,
            model: Some(self.context.model.clone()),
            provider: self.context.provider.map(|p| p.as_str().to_string()),
        })?)
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionMetadata>, AgentLoopError> {
        let mut mem = self
            .session_memory
            .lock()
            .map_err(|_| AgentLoopError::LockPoisoned("session memory"))?;
        Ok(mem.list_sessions()?)
    }

    pub fn switch_session(
        &mut self,
        id_or_name: &str,
    ) -> Result<Option<SerializedSession>, AgentLoopError> {
        let session = {
            let mut mem = self
                .session_memory
                .lock()
                .map_err(|_| AgentLoopError::LockPoisoned("session memory"))?;
            mem.switch_session(id_or_name)?
        };
        if let Some(ref s) = session {
            self.messages = s.messages.iter().map(session_to_chat_message).collect();
            self.refresh_system_prompt(self.mode());
        }
        Ok(session)
    }

    pub async fn generate_commit_message(&self, diff_text: &str) -> String {
        let truncated: String = diff_text.chars().take(4000).collect();
        let prompt = format!(
            "Based on the following git diff, generate a concise Conventional Commit message (e.g. \"feat: add user auth\" or \"fix(parser): handle empty strings\"). Output ONLY the commit message without any quotes or explanations.\n\nGit diff:\n{truncated}"
        );
        let msgs = self.prepare_messages_for_provider(&[ChatMessage {
            role: MessageRole::User,
            content: prompt,
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }]);
        match self.provider.chat(&msgs, &[], None, None).await {
            Ok(res) => res
                .content
                .trim()
                .trim_matches(|c| c == '"' || c == '\'')
                .to_string(),
            Err(_) => "chore: update project files".to_string(),
        }
    }

    /// Initializes the journal, discovers `SKILL.md` entries, connects configured MCP
    /// servers, builds the system prompt, and restores prior session memory if available.
    pub async fn init(&mut self) -> Result<(), AgentLoopError> {
        self.set_state(ExecutionState::Initializing);
        if let Ok(mut j) = self.journal.lock() {
            j.init()?;
        }

        let cwd = PathBuf::from(&self.context.cwd);
        self.discovered_skills = discover_skills(
            &cwd,
            &DiscoverSkillsOptions {
                include_global: false,
                ..Default::default()
            },
        );

        let sys_prompt = self.build_current_system_prompt(self.mode());
        self.messages = vec![ChatMessage {
            role: MessageRole::System,
            content: sys_prompt,
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];

        // Restore previous session memory if present
        let restored = self
            .session_memory
            .lock()
            .ok()
            .and_then(|mut m| m.load_session(None));
        if let Some(prev) = restored {
            if !prev.messages.is_empty() {
                for dec in &prev.last_decisions {
                    self.context_engine.add_decision(dec.clone());
                }
                let turn_count = prev.messages.iter().filter(|m| m.role == "user").count();
                let file_count = prev.recent_files.len();
                for msg in &prev.messages {
                    if msg.role != "system" {
                        self.messages.push(session_to_chat_message(msg));
                    }
                }
                self.emit(AgentEvent::Info {
                    message: format!(
                        "Restored session memory: {turn_count} previous turns reloaded ({file_count} relevant files tracked)"
                    ),
                });
            }
        }

        // Connect MCP servers if configured and register their tools
        let mcp_report = {
            let mut mcp = self.mcp_manager.lock().await;
            mcp.init().await
        };
        if let Ok(report) = mcp_report {
            let tool_count = report.tools.len();
            if let Ok(mut reg) = self.tool_registry.lock() {
                for info in report.tools {
                    reg.register_dynamic_tool(info.schema);
                }
            }
            if tool_count > 0 {
                let servers = self
                    .mcp_manager
                    .lock()
                    .await
                    .get_active_servers()
                    .join(", ");
                self.emit(AgentEvent::Info {
                    message: format!(
                        "Connected to MCP servers [{servers}] with {tool_count} tools"
                    ),
                });
            }
        }

        self.initialized = true;
        self.set_state(ExecutionState::Idle);
        Ok(())
    }

    /// Closes connected MCP servers and unregisters their dynamic tools.
    pub async fn close(&mut self) {
        let removed = self.mcp_manager.lock().await.close_all().await;
        if !removed.is_empty() {
            if let Ok(mut reg) = self.tool_registry.lock() {
                let refs: Vec<&str> = removed.iter().map(String::as_str).collect();
                reg.unregister_dynamic_tools(&refs);
            }
        }
    }

    /// Inspects the durable execution journal and workspace hashes and safely restores
    /// eligible task state for crash-recovery resume.
    pub fn resume_task(&mut self) -> Result<RecoveryInspectionReport, AgentLoopError> {
        let journal_dir = self.context.session_dir.as_deref().map(PathBuf::from);
        let mut manager = JournalRecoveryManager::new(&self.context.cwd, journal_dir);
        let report = manager.inspect_workspace_and_journal()?;

        if report.can_safely_resume {
            manager.apply_recovery_to_agent(self, &report);
            let objective = report
                .snapshot
                .as_ref()
                .map(|s| s.objective.as_str())
                .unwrap_or("unspecified");
            self.emit(AgentEvent::Info {
                message: format!(
                    "[Durable Journal Resume] Restored previous task: \"{objective}\""
                ),
            });
        } else if report.has_journal {
            let reason = report
                .reason
                .as_deref()
                .unwrap_or("Uncertain state detected.");
            self.emit(AgentEvent::Warning {
                message: format!(
                    "[Durable Journal Warning] Cannot automatically resume task: {reason}"
                ),
            });
        }

        Ok(report)
    }

    /// Executes a single full user prompt through the Locode agent state machine.
    pub async fn run(
        &mut self,
        user_input: &str,
        images: Option<Vec<ChatImage>>,
    ) -> Result<AgentRunResult, AgentLoopError> {
        if !self.initialized || self.messages.is_empty() {
            self.init().await?;
        }

        self.set_state(ExecutionState::PromptProcessing);

        // 1. Create checkpoint prior to making any modifications
        if let Ok(mut cm) = self.checkpoint_manager.lock() {
            cm.create_checkpoint(self.context.file_checkpoints_only.unwrap_or(false));
        }

        // 2. Resolve @file mentions
        let cwd = PathBuf::from(&self.context.cwd);
        let mention_res = resolve_file_mentions(user_input, &cwd);
        if !mention_res.injected_files.is_empty() {
            self.emit(AgentEvent::MentionedFiles {
                files: mention_res.injected_files.clone(),
            });
        }

        // 3. Pin or infer task mode & initialize read-only ReviewSession when in review mode
        self.context_engine.set_objective(user_input);
        let effective_mode = self
            .pinned_mode
            .unwrap_or_else(|| infer_task_mode(user_input));
        let tools_disabled = explicitly_disables_tools(user_input);
        self.active_mode = Some(effective_mode);
        let mut review = if !tools_disabled && effective_mode == AgentTaskMode::Review {
            Some(ReviewSession::new(&cwd))
        } else {
            None
        };
        let is_read_only_mode = matches!(
            effective_mode,
            AgentTaskMode::Ask
                | AgentTaskMode::Plan
                | AgentTaskMode::Review
                | AgentTaskMode::Research
        );
        self.small_model_history.clear();
        self.repair_coordinator.reset_repair_attempts();

        // Ensure system prompt reflects active mode & project memory
        let mem_summary = self.ensure_project_memory_loaded();
        let is_cloud = is_cloud_context(&self.context);
        let expected_key = format!(
            "{}|{}|{}|{}|{}|{}",
            self.context.cwd,
            is_cloud,
            self.execution_profile
                .privacy_policy
                .allow_full_repo_context,
            compact_model_from_context(&self.context),
            effective_mode.as_str(),
            mem_summary
        );
        if self.last_prompt_key != expected_key {
            self.refresh_system_prompt(Some(effective_mode));
        }

        // 4. Initialize durable session lifecycle
        self.session_runner.initialize_session(
            user_input,
            &self.execution_profile,
            &self.context,
        )?;

        // 5. Colloquial nudge transform for short continuation prompts
        let final_user_prompt = if !tools_disabled
            && self.messages.len() > 2
            && COLLOQUIAL_NUDGE_RE.is_match(user_input.trim())
        {
            format!(
                    "[USER DIRECTIVE] {}. Resume pending milestones immediately. You MUST call the required tool now rather than outputting conversational status updates.",
                    user_input.trim()
                )
        } else {
            mention_res.processed_prompt
        };

        let review_goal = ChatMessage {
            role: MessageRole::User,
            content: final_user_prompt,
            images,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        };
        self.messages.push(review_goal.clone());

        let absolute_max_steps: u32 = if is_cloud { 250 } else { 120 };
        let mut safety_ceiling = self
            .execution_profile
            .safety_ceiling
            .min(absolute_max_steps);
        let mut step_count: u32 = 0;
        let mut retried_arguments = false;
        let mut argument_correction: Option<String> = None;
        let mut consecutive_guard_blocks: usize = 0;
        let mut recovery_sampling_turns_remaining: usize = 0;
        let mut read_step_count: usize = 0;
        let mut has_modified_code = false;
        let mut disable_thinking_next_call = false;
        let mut turn_cost: f64 = 0.0;
        let mut review_completed = false;
        let mut review_failure = "the review stopped before a final answer".to_string();
        let mut final_message = String::new();
        let mut cancelled = false;
        let mut halted_by_verification = false;
        let mut halted_by_stagnation = false;
        let mut progress = TurnBatchProgressTracker::default();
        let task_requests_mod =
            !tools_disabled && !is_read_only_mode && TASK_MOD_RE.is_match(user_input);
        let max_repair_attempts = self.repair_coordinator.max_repair_attempts();

        let hooks = EventTurnHooks {
            sink: self.event_sink.clone(),
        };

        // Main bounded execution loop
        while step_count < safety_ceiling {
            if self.cancel_token.is_cancelled() {
                cancelled = true;
                self.emit(AgentEvent::Warning {
                    message: "Execution cancelled.".to_string(),
                });
                break;
            }

            step_count += 1;
            self.session_runner.increment_step();

            let mut active_tools = self.select_active_tools(user_input, Some(effective_mode));
            let assessing_review = review.as_ref().is_some_and(ReviewSession::needs_assessment);

            if let Some(ref rev) = review {
                if !assessing_review && (rev.exhausted() || step_count >= 24) {
                    let summary = rev.report(None);
                    self.emit(AgentEvent::AssistantMessage {
                        content: summary.clone(),
                    });
                    self.messages.push(ChatMessage {
                        role: MessageRole::Assistant,
                        content: summary.clone(),
                        images: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    });
                    final_message = summary;
                    review_completed = true;
                    break;
                }
                active_tools = if assessing_review {
                    Vec::new()
                } else {
                    self.tool_registry
                        .lock()
                        .map(|r| {
                            r.all_tools()
                                .iter()
                                .filter(|t| is_review_tool(&t.name))
                                .cloned()
                                .collect()
                        })
                        .unwrap_or_default()
                };
            }

            // Context compaction (skip in review mode; review builds bounded messages directly)
            let tool_tokens = self.context_engine.estimate_tools_tokens(&active_tools);
            let mut just_compacted = false;
            if review.is_none() {
                let before_tokens = self.context_engine.estimate_messages_tokens(&self.messages);
                let compaction_runs_before = self.context_engine.get_stats().compaction_runs;
                let (compacted, modified) = self.context_engine.compact_with_status(
                    &self.messages,
                    &CompactOptions {
                        keep_recent_messages: 8,
                        synthesized_findings: None,
                        tool_overhead: tool_tokens,
                        active_goal: Some(user_input.to_string()),
                        preserve_recent_edits: true,
                    },
                );
                if modified {
                    self.messages = compacted;
                }
                // Match TS loop.ts: only emit Compacted, inject [RESUMPTION DIRECTIVE],
                // and reset stagnation counters when an actual compaction run occurred —
                // NOT on lightweight [Superseded] / duplicate tool-result pruning.
                let ran_compaction =
                    self.context_engine.get_stats().compaction_runs > compaction_runs_before;
                if ran_compaction {
                    just_compacted = true;
                    let after_tokens = self.context_engine.estimate_messages_tokens(&self.messages);
                    let evt = self.context_engine.record_compaction_event(
                        step_count as u64,
                        before_tokens,
                        after_tokens,
                        None,
                    );
                    self.emit(AgentEvent::Compacted { event: evt });
                    progress.file_read_turns.clear();
                    progress.single_file_obsession = false;
                    progress.obsessed_file_path.clear();
                    read_step_count = 0;
                    progress.recent_tool_signatures.clear();
                    self.small_model_history.clear();
                }
            }

            // Post-verification tool restriction & forceActionNow
            let last_verif_passed = has_modified_code
                && self
                    .context_engine
                    .get_task_state()
                    .last_verification
                    .as_ref()
                    .is_some_and(|v| v.status == Some(JournalVerificationStatus::Passed));
            let should_force_mutation = self.execution_profile.force_mutation_after_reads
                && task_requests_mod
                && !last_verif_passed
                && (progress.single_file_obsession
                    || read_step_count >= self.execution_profile.max_exploration_reads as usize);

            if last_verif_passed {
                active_tools.clear();
            } else if should_force_mutation {
                // Deadlock prevention (commit 4e3ce98): keep `view_file` exposed if an edit
                // breaker is OPEN so the model can inspect and transition OPEN -> HALF-OPEN.
                let has_open_breaker = self.recovery_controller.has_open_breaker(None);
                active_tools.retain(|t| {
                    t.name == "edit_file"
                        || t.name == "write_file"
                        || (has_open_breaker && t.name == "view_file")
                });
            }

            // Build ChatOptions (thinking budget exhaustion single-turn recovery)
            let caps = self.provider.get_capabilities().unwrap_or_else(|| {
                get_default_capabilities(&self.context.model, self.context.num_ctx)
            });
            let is_llamacpp = self.context.provider == Some(ProviderType::Llamacpp);
            let mut chat_opts = ChatOptions {
                timeout_ms: if is_llamacpp {
                    (self.execution_profile.timeout_ms > 0)
                        .then_some(self.execution_profile.timeout_ms)
                } else {
                    Some(if self.execution_profile.timeout_ms > 0 {
                        self.execution_profile.timeout_ms.min(120_000)
                    } else {
                        120_000
                    })
                },
                max_tokens: self.context.max_output_tokens,
                ..Default::default()
            };
            if review.is_some() {
                let cap = if assessing_review { 128 } else { 256 };
                chat_opts.max_tokens = Some(chat_opts.max_tokens.unwrap_or(cap).min(cap));
            }
            if assessing_review || last_verif_passed || tools_disabled {
                chat_opts.tool_choice = Some(ToolChoice::None);
            }

            if disable_thinking_next_call {
                disable_thinking_next_call = false;
                chat_opts.thinking = Some(ThinkingOption::Config {
                    kind: Some("disabled".to_string()),
                    budget_tokens: Some(0),
                    effort: Some("none".to_string()),
                });
            } else if let Some(level) = self.context.thinking_level {
                chat_opts.thinking = Some(match level {
                    ThinkingLevel::Off => ThinkingOption::Config {
                        kind: Some("disabled".to_string()),
                        budget_tokens: Some(0),
                        effort: Some("none".to_string()),
                    },
                    ThinkingLevel::Max => ThinkingOption::Config {
                        kind: Some("enabled".to_string()),
                        budget_tokens: None,
                        effort: Some("max".to_string()),
                    },
                    other => {
                        let budget = match other {
                            ThinkingLevel::Minimal => 256,
                            ThinkingLevel::Low => 512,
                            ThinkingLevel::Medium => 1024,
                            ThinkingLevel::High => 4096,
                            ThinkingLevel::Xhigh => 8192,
                            ThinkingLevel::On => self.context.reasoning_budget.unwrap_or(2048),
                            _ => 1024,
                        };
                        ThinkingOption::Config {
                            kind: Some("enabled".to_string()),
                            budget_tokens: Some(budget),
                            effort: if other == ThinkingLevel::On {
                                None
                            } else {
                                Some(other.as_str().to_string())
                            },
                        }
                    }
                });
            } else if self.execution_profile.enable_thinking && caps.supports_thinking {
                chat_opts.thinking = Some(ThinkingOption::Config {
                    kind: Some("enabled".to_string()),
                    budget_tokens: Some(self.context.reasoning_budget.unwrap_or(2048)),
                    effort: None,
                });
            }

            if recovery_sampling_turns_remaining > 0 {
                recovery_sampling_turns_remaining -= 1;
                chat_opts.temperature = Some(0.35);
                chat_opts.repeat_penalty = Some(1.12);
                chat_opts.frequency_penalty = Some(0.15);
                chat_opts.presence_penalty = Some(0.25);
            }

            if let Some(sink) = self.event_sink.clone() {
                chat_opts.on_reasoning = Some(Arc::new(move |chunk: &str| {
                    sink(AgentEvent::Reasoning {
                        text: chunk.to_string(),
                    });
                }));
            }

            // Build outgoing messages with secret redaction at provider boundary
            let review_budget = self
                .context_engine
                .get_max_tokens()
                .min(4096)
                .saturating_sub(tool_tokens + 768)
                .max(128);
            let mut outgoing = if let Some(ref rev) = review {
                let sys = self
                    .messages
                    .first()
                    .map(|m| m.content.as_str())
                    .unwrap_or("");
                rev.messages(sys, &review_goal, review_budget, |msgs| {
                    self.context_engine.estimate_messages_tokens(msgs)
                })
            } else {
                self.prepare_messages_for_provider(&self.messages)
            };
            if let Some(corr) = argument_correction.take() {
                if review.is_none() {
                    outgoing.push(ChatMessage {
                        role: MessageRole::User,
                        content: corr,
                        images: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    });
                }
            }
            if just_compacted && !tools_disabled {
                outgoing.push(ChatMessage {
                    role: MessageRole::User,
                    content: "[RESUMPTION DIRECTIVE] Context was just compacted to preserve budget. You have pending milestones in the checkpoint above. You MUST immediately invoke the next tool call to proceed with execution. Do NOT output conversational status updates or explanations without a tool call.".to_string(),
                    images: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });
            }

            let est_prompt_tokens = self.context_engine.estimate_messages_tokens(&outgoing) as u64;
            if review.is_some() && est_prompt_tokens as usize > review_budget {
                review_failure = "the prompt exceeded the review context budget".to_string();
                break;
            }

            let provider_str = self.context.provider.map(|p| p.as_str());
            let requested_output = chat_opts
                .max_tokens
                .unwrap_or(caps.default_output_tokens.max(1024))
                as u64;
            let mut preflight = estimate_preflight_cost(
                est_prompt_tokens,
                requested_output,
                turn_cost,
                &self.context.model,
                provider_str,
                self.execution_profile.cost_policy.max_cost_per_turn,
                None,
            );
            if preflight.is_known
                && preflight.is_exceeded
                && preflight.can_reduce_output_allowance == Some(true)
            {
                if let Some(max_out) = preflight.max_allowable_output_tokens {
                    chat_opts.max_tokens = Some(max_out.min(u32::MAX as u64) as u32);
                    preflight = estimate_preflight_cost(
                        est_prompt_tokens,
                        max_out,
                        turn_cost,
                        &self.context.model,
                        provider_str,
                        self.execution_profile.cost_policy.max_cost_per_turn,
                        None,
                    );
                }
            }

            if let Ok(mut j) = self.journal.lock() {
                let _ = j.record_typed_event(
                    JournalEventType::ModelRequestStarted,
                    &ModelRequestStartedPayload {
                        turn: step_count as u64,
                        message_count: outgoing.len() as u64,
                        estimated_prompt_tokens: est_prompt_tokens,
                        projected_cost: preflight.projected_turn_cost,
                    },
                    None,
                );
            }

            if preflight.is_known && preflight.is_exceeded {
                let reason = preflight
                    .reason
                    .clone()
                    .unwrap_or_else(|| "Projected turn cost exceeded budget.".to_string());
                self.emit(AgentEvent::Error {
                    message: format!("[Pre-Flight Spending Block]: {reason}"),
                });
                let msg = format!("[EXECUTION BLOCKED: PRE-FLIGHT COST LIMIT] {reason}");
                self.messages.push(ChatMessage {
                    role: MessageRole::Assistant,
                    content: msg.clone(),
                    images: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });
                final_message = msg;
                break;
            }

            self.set_state(ExecutionState::ModelQuerying);
            let token_cb: Option<TokenCallback> = self.event_sink.clone().map(|sink| {
                Arc::new(move |tok: &str| {
                    sink(AgentEvent::Token {
                        text: tok.to_string(),
                    });
                }) as TokenCallback
            });
            let mut outcome = self
                .turn_executor
                .execute_provider_turn(
                    self.provider.as_ref(),
                    &outgoing,
                    &active_tools,
                    Some(&chat_opts),
                    token_cb,
                    Some(&self.cancel_token),
                )
                .await;
            self.stats.model_calls += 1;
            self.session_runner
                .increment_stat(SessionStatKey::ModelCalls, 1);

            if self.cancel_token.is_cancelled() {
                cancelled = true;
                self.emit(AgentEvent::Warning {
                    message: "Execution cancelled mid-turn.".to_string(),
                });
                break;
            }

            self.set_state(ExecutionState::EvaluatingOutcome);

            // Enforce tool_choice=none even if a provider ignores it
            if tools_disabled && outcome.outcome_type == GenerationOutcomeType::ToolCalls {
                outcome.tool_calls = None;
                outcome.raw_content = outcome.cleaned_text.clone();
                outcome.outcome_type = if outcome.cleaned_text.is_empty() {
                    GenerationOutcomeType::EmptyResponse
                } else {
                    GenerationOutcomeType::TextFinal
                };
            }

            let usage_for_cost = outcome.usage.as_ref().map(|u| TokenUsage {
                prompt_tokens: Some(u.prompt_tokens),
                completion_tokens: Some(u.completion_tokens),
                total_tokens: Some(u.total_tokens),
            });
            let reconciled = reconcile_usage_cost(
                &preflight,
                usage_for_cost.as_ref(),
                turn_cost,
                &self.context.model,
                provider_str,
            );

            if let Ok(mut j) = self.journal.lock() {
                let _ = j.record_typed_event(
                    JournalEventType::ModelResponseReceived,
                    &ModelResponseReceivedPayload {
                        turn: step_count as u64,
                        stop_reason: outcome.stop_reason.clone(),
                        usage: outcome.usage.as_ref().map(|u| JournalTokenUsage {
                            prompt_tokens: u.prompt_tokens,
                            completion_tokens: u.completion_tokens,
                            total_tokens: u.total_tokens,
                        }),
                        reconciled_cost: Some(reconciled.actual_cost),
                        cost_variance: Some(reconciled.variance),
                        proposed_tool_calls_count: outcome
                            .tool_calls
                            .as_ref()
                            .map(|c| c.len() as u64)
                            .unwrap_or(0),
                        has_text_content: !outcome.cleaned_text.is_empty(),
                    },
                    None,
                );
            }

            if let Some(ref usage) = outcome.usage {
                self.stats.turns += 1;
                self.stats.total_tokens += usage.total_tokens;
                self.stats.prompt_tokens += usage.prompt_tokens;
                self.stats.completion_tokens += usage.completion_tokens;
                self.stats.total_duration_ms += usage.duration_ms;
                let breakdown =
                    self.context_engine
                        .get_budget_breakdown(&self.messages, &active_tools, None);
                self.context_engine.record_turn_snapshot(TurnSnapshotInput {
                    turn: self.stats.turns,
                    total_tokens: breakdown.used_tokens,
                    by_category: breakdown.session_tokens,
                    cached_tokens: usage.cache_read_tokens,
                    prompt_tokens: Some(usage.prompt_tokens),
                });
                self.emit(AgentEvent::Usage {
                    usage: usage.clone(),
                });
                let metrics = self.session_runner.record_turn_metrics(
                    Some(usage),
                    if reconciled.is_known {
                        Some(reconciled.reconciled_turn_cost)
                    } else {
                        None
                    },
                    Some(&self.execution_profile.cost_policy),
                );
                if reconciled.is_known {
                    turn_cost = reconciled.reconciled_turn_cost;
                }
                if metrics.budget_exceeded {
                    let msg = format!(
                        "[EXECUTION HALTED: COST CEILING] {}",
                        metrics.reason.unwrap_or_default()
                    );
                    self.emit(AgentEvent::Error {
                        message: msg.clone(),
                    });
                    self.messages.push(ChatMessage {
                        role: MessageRole::Assistant,
                        content: msg.clone(),
                        images: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    });
                    final_message = msg;
                    break;
                }
            }

            // Outcome A1: Malformed or truncated tool-call arguments -> single safe retry
            if outcome.outcome_type == GenerationOutcomeType::MalformedToolCall {
                if !retried_arguments
                    && !self.cancel_token.is_cancelled()
                    && step_count < safety_ceiling
                {
                    retried_arguments = true;
                    self.stats.retries += 1;
                    self.emit(AgentEvent::Warning {
                        message:
                            "Invalid or truncated tool call. Retrying once without executing it."
                                .to_string(),
                    });
                    let err_detail = outcome
                        .error_message
                        .as_deref()
                        .unwrap_or("Malformed tool call arguments.");
                    argument_correction = Some(if tools_disabled {
                        "Answer directly in text without making a tool call.".to_string()
                    } else {
                        format!(
                            "{err_detail} No tool ran. Retry using valid complete JSON arguments or answer directly."
                        )
                    });
                    continue;
                }
                let err_msg = outcome
                    .error_message
                    .unwrap_or_else(|| "Malformed tool call could not be recovered.".to_string());
                self.emit(AgentEvent::Error {
                    message: err_msg.clone(),
                });
                final_message = err_msg;
                break;
            }
            retried_arguments = false;

            // Outcome A2: Provider error
            if matches!(
                outcome.outcome_type,
                GenerationOutcomeType::ProviderErrorRetryable
                    | GenerationOutcomeType::ProviderErrorFatal
            ) {
                let err_msg = outcome
                    .error_message
                    .unwrap_or_else(|| "Model request failed.".to_string());
                if review.is_some() {
                    review_failure = err_msg;
                    break;
                }
                if outcome.outcome_type == GenerationOutcomeType::ProviderErrorRetryable
                    && progress.consecutive_no_progress_count < 3
                {
                    progress.consecutive_no_progress_count += 1;
                    self.stats.retries += 1;
                    let backoff_ms = (1500u64
                        * (1u64 << (progress.consecutive_no_progress_count - 1)))
                        .min(6000);
                    self.emit(AgentEvent::Warning {
                        message: format!(
                            "Model connection interrupted ({err_msg}). Retrying ({}/3)...",
                            progress.consecutive_no_progress_count
                        ),
                    });
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {},
                        _ = self.cancel_token.cancelled() => {
                            cancelled = true;
                            break;
                        }
                    }
                    continue;
                }
                self.emit(AgentEvent::Error {
                    message: err_msg.clone(),
                });
                final_message = err_msg;
                break;
            }

            if review.is_some()
                && assessing_review
                && outcome.outcome_type == GenerationOutcomeType::EmptyResponse
            {
                if let Some(ref mut rev) = review {
                    rev.record_assessment_text("", false);
                }
                continue;
            }

            // Outcome B: Empty response (includes single-turn thinking-budget exhaustion recovery)
            if outcome.outcome_type == GenerationOutcomeType::EmptyResponse {
                self.stats.empty_generations += 1;
                let last_tool_out = self
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == MessageRole::Tool)
                    .map(|m| m.content.as_str());
                let action = self
                    .recovery_controller
                    .handle_empty_response(user_input, last_tool_out);

                if action.action_type == RecoveryActionType::Warn {
                    self.stats.recoveries += 1;
                    let hit_output_limit = outcome.stop_reason.as_deref() == Some("length")
                        && (outcome
                            .usage
                            .as_ref()
                            .is_some_and(|u| u.completion_tokens > 0)
                            || outcome.reasoning_content.is_some());
                    if hit_output_limit {
                        if outcome.reasoning_content.is_some() {
                            disable_thinking_next_call = true;
                        }
                        self.emit(AgentEvent::Warning {
                            message: "Model hit output token budget before replying. Requesting concise reply with thinking disabled.".to_string(),
                        });
                        let tokens_str = outcome
                            .usage
                            .as_ref()
                            .map(|u| u.completion_tokens.to_string())
                            .unwrap_or_else(|| "all".to_string());
                        let reason_note = if outcome.reasoning_content.is_some() {
                            " on internal reasoning"
                        } else {
                            ""
                        };
                        let follow_up = if tools_disabled {
                            "Respond concisely in text without tools or extended reasoning."
                        } else {
                            "Respond concisely right now with your answer or next tool call—do not restart extended reasoning."
                        };
                        self.messages.push(ChatMessage {
                            role: MessageRole::User,
                            content: format!(
                                "[OUTPUT LIMIT REACHED]\nYour previous turn consumed {tokens_str} output tokens{reason_note} without returning a final answer or tool call. {follow_up}"
                            ),
                            images: None,
                            name: None,
                            tool_call_id: None,
                            tool_calls: None,
                        });
                    } else {
                        self.emit(AgentEvent::Warning {
                            message: action.message.unwrap_or_else(|| {
                                "Empty model response; nudging continuation.".to_string()
                            }),
                        });
                        self.messages.push(ChatMessage {
                            role: MessageRole::User,
                            content: if tools_disabled {
                                "Answer directly in text without making a tool call.".to_string()
                            } else {
                                action.directive.unwrap_or_else(|| {
                                    "[CONTINUATION INSTRUCTION]\nPlease proceed with the next tool call."
                                        .to_string()
                                })
                            },
                            images: None,
                            name: None,
                            tool_call_id: None,
                            tool_calls: None,
                        });
                    }
                    continue;
                }
                let halt_msg = action.message.unwrap_or_else(|| {
                    "Model returned empty responses repeatedly without progressing.".to_string()
                });
                self.emit(AgentEvent::Error {
                    message: halt_msg.clone(),
                });
                final_message = halt_msg;
                break;
            }

            // Reset empty/transient counters on productive output
            self.recovery_controller.reset_empty_response_count();
            progress.consecutive_empty_responses = 0;
            progress.consecutive_no_progress_count = 0;

            if !outcome.cleaned_text.is_empty() && review.is_none() {
                self.emit(AgentEvent::AssistantMessage {
                    content: outcome.cleaned_text.clone(),
                });
            }

            if review.is_some() && assessing_review {
                let note = if !outcome.cleaned_text.is_empty() {
                    outcome.cleaned_text.as_str()
                } else {
                    outcome.raw_content.as_str()
                };
                if let Some(ref mut rev) = review {
                    rev.record_assessment_text(
                        note,
                        outcome.stop_reason.as_deref() == Some("length"),
                    );
                }
                continue;
            }

            // Outcome C: Text-only final reply (ends cleanly with NO spurious follow-up tool calls!)
            if outcome.outcome_type == GenerationOutcomeType::TextFinal
                || outcome.tool_calls.as_ref().is_none_or(Vec::is_empty)
            {
                let cleaned = if !outcome.cleaned_text.is_empty() {
                    outcome.cleaned_text.clone()
                } else {
                    outcome.raw_content.clone()
                };
                let can_nudge_tools =
                    !active_tools.is_empty() && outcome.stop_reason.as_deref() != Some("length");

                if review.is_none()
                    && can_nudge_tools
                    && is_tool_action_preamble(&cleaned)
                    && progress.consecutive_fluff_count < 2
                {
                    progress.consecutive_fluff_count += 1;
                    self.emit(AgentEvent::Warning {
                        message: "Model promised action without calling a tool. Intercepting Intent-Action gap.".to_string(),
                    });
                    self.messages.push(ChatMessage {
                        role: MessageRole::Assistant,
                        content: outcome.raw_content.clone(),
                        images: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    });
                    self.messages.push(ChatMessage {
                        role: MessageRole::User,
                        content: "[ACTION REQUIRED] You stated an intention to act without calling a tool. If the user's task requires that workspace action, invoke an available tool now. Otherwise give the requested answer directly.".to_string(),
                        images: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    });
                    continue;
                }

                // Anti-Procrastination Nudge (matches TS loop.ts:1453):
                // If user requested code modification on a local model, but model only returned text without edits.
                if review.is_none()
                    && can_nudge_tools
                    && !is_cloud
                    && task_requests_mod
                    && !has_modified_code
                    && read_step_count >= 1
                    && !progress.action_nudge_given
                {
                    progress.action_nudge_given = true;
                    self.emit(AgentEvent::Warning {
                        message: "Model described modifications without invoking edit tools. Nudging to apply changes...".to_string(),
                    });
                    self.messages.push(ChatMessage {
                        role: MessageRole::Assistant,
                        content: outcome.raw_content.clone(),
                        images: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    });
                    self.messages.push(ChatMessage {
                        role: MessageRole::User,
                        content: "[ACTION DIRECTIVE] Do not just describe the plan or findings. Please execute 'edit_file' or 'write_file' now to apply these concrete changes to the codebase.".to_string(),
                        images: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    });
                    continue;
                }

                // Commit assistant final text message
                let assistant_text = if let Some(ref rev) = review {
                    let report = rev.report(None);
                    self.emit(AgentEvent::AssistantMessage {
                        content: report.clone(),
                    });
                    report
                } else {
                    outcome.raw_content.clone()
                };
                self.messages.push(ChatMessage {
                    role: MessageRole::Assistant,
                    content: assistant_text.clone(),
                    images: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });

                // Autonomous verification & self-repair only if code was actually modified
                if has_modified_code
                    && !self.skip_auto_verification
                    && self.repair_coordinator.repair_attempts() <= max_repair_attempts
                {
                    self.set_state(ExecutionState::Verifying);
                    self.stats.verification_runs += 1;
                    let v_res =
                        CodeVerifier::run(&cwd, self.custom_verify_command.as_deref()).await;
                    let verifier_outcome = VerifierOutcome {
                        status: map_verifier_status(v_res.status),
                        passed: v_res.passed,
                        command: v_res.command.clone(),
                        error_output: v_res.error_output.clone(),
                        reason: v_res.reason.clone(),
                    };
                    self.emit(AgentEvent::Verification {
                        result: verifier_outcome.clone(),
                    });

                    let req = RepairRunRequest {
                        user_input,
                        step_count: step_count as u64,
                        recent_messages: &self.messages,
                        context: &self.context,
                    };
                    let mut repair_eval = {
                        let mut j_guard = self.journal.lock().ok();
                        self.repair_coordinator.run_verification_and_diagnosis(
                            &req,
                            &PrecomputedVerifier(verifier_outcome),
                            &PlaceholderArchitect,
                            j_guard.as_deref_mut(),
                            &mut self.stagnation_detector,
                        )
                    };

                    if let Some(ref vr) = repair_eval.v_result {
                        self.context_engine.record_verification_result(
                            repair_eval.passed,
                            vr.command.as_deref().unwrap_or("verify"),
                            vr.error_output.as_deref(),
                            Some(map_verifier_status(v_res.status)),
                        );
                    }

                    match repair_eval.status {
                        RepairStatus::Passed => {
                            self.repair_coordinator.reset_repair_attempts();
                            if let Some(cmd) = repair_eval
                                .v_result
                                .as_ref()
                                .and_then(|v| v.command.as_deref())
                            {
                                self.record_verified_command_memory(cmd);
                            }
                        }
                        RepairStatus::StagnationHalt => {
                            self.stats.progress_loops_detected += 1;
                            self.stats.recoveries += 1;
                            halted_by_verification = true;
                            let halt_msg = format!(
                                "[VERIFICATION STAGNATION TERMINATION]\n{}",
                                repair_eval.reason.unwrap_or_else(|| {
                                    "Verification stagnation limit exceeded.".to_string()
                                })
                            );
                            self.emit(AgentEvent::Warning {
                                message: halt_msg.clone(),
                            });
                            self.messages.push(ChatMessage {
                                role: MessageRole::User,
                                content: halt_msg.clone(),
                                images: None,
                                name: None,
                                tool_call_id: None,
                                tool_calls: None,
                            });
                            final_message = halt_msg;
                            break;
                        }
                        RepairStatus::ArchitectEscalated => {
                            self.stats.progress_loops_detected += 1;
                            self.set_state(ExecutionState::Repairing);
                            let err_out = repair_eval
                                .v_result
                                .as_ref()
                                .and_then(|v| v.error_output.as_deref())
                                .unwrap_or("Verification failed");
                            let cmd_str = repair_eval
                                .v_result
                                .as_ref()
                                .and_then(|v| v.command.as_deref())
                                .unwrap_or("verify");
                            let arch_msgs = ArchitectEngine::build_diagnosis_messages(
                                err_out,
                                cmd_str,
                                &self.messages,
                            );
                            let arch_opts = ChatOptions {
                                timeout_ms: if is_llamacpp {
                                    (self.execution_profile.timeout_ms > 0)
                                        .then_some(self.execution_profile.timeout_ms)
                                } else {
                                    Some(if self.execution_profile.timeout_ms > 0 {
                                        self.execution_profile.timeout_ms.min(120_000)
                                    } else {
                                        120_000
                                    })
                                },
                                max_tokens: Some(
                                    self.context.max_output_tokens.unwrap_or(512).min(1024),
                                ),
                                ..Default::default()
                            };
                            let arch_msgs_prepared = self.prepare_messages_for_provider(&arch_msgs);
                            let arch_resp = tokio::select! {
                                res = self.provider.chat(
                                    &arch_msgs_prepared,
                                    &[],
                                    None,
                                    Some(&arch_opts),
                                ) => Some(res),
                                _ = self.cancel_token.cancelled() => None,
                            };
                            self.stats.model_calls += 1;
                            self.session_runner
                                .increment_stat(SessionStatKey::ModelCalls, 1);
                            let Some(arch_resp) = arch_resp else {
                                cancelled = true;
                                self.emit(AgentEvent::Warning {
                                    message: "Execution cancelled during architect escalation."
                                        .to_string(),
                                });
                                break;
                            };
                            if let Ok(ref r) = arch_resp {
                                if let Some(ref usage) = r.usage {
                                    self.stats.total_tokens += usage.total_tokens;
                                    self.stats.prompt_tokens += usage.prompt_tokens;
                                    self.stats.completion_tokens += usage.completion_tokens;
                                    self.stats.total_duration_ms += usage.duration_ms;
                                    let usage_for_cost = TokenUsage {
                                        prompt_tokens: Some(usage.prompt_tokens),
                                        completion_tokens: Some(usage.completion_tokens),
                                        total_tokens: Some(usage.total_tokens),
                                    };
                                    let arch_preflight = estimate_preflight_cost(
                                        usage.prompt_tokens,
                                        usage.completion_tokens,
                                        turn_cost,
                                        &self.context.model,
                                        provider_str,
                                        self.execution_profile.cost_policy.max_cost_per_turn,
                                        None,
                                    );
                                    let arch_reconciled = reconcile_usage_cost(
                                        &arch_preflight,
                                        Some(&usage_for_cost),
                                        turn_cost,
                                        &self.context.model,
                                        provider_str,
                                    );
                                    let _ = self.session_runner.record_turn_metrics(
                                        Some(usage),
                                        if arch_reconciled.is_known {
                                            Some(arch_reconciled.reconciled_turn_cost)
                                        } else {
                                            None
                                        },
                                        Some(&self.execution_profile.cost_policy),
                                    );
                                    if arch_reconciled.is_known {
                                        turn_cost = arch_reconciled.reconciled_turn_cost;
                                    }
                                    self.emit(AgentEvent::Usage {
                                        usage: usage.clone(),
                                    });
                                }
                            }
                            let directive = match arch_resp {
                                Ok(r) if !r.content.trim().is_empty() => format!(
                                    "[AUTONOMOUS VERIFICATION FAILED - ARCHITECT ESCALATION]\nCommand: `{cmd_str}`\nError:\n```\n{err_out}\n```\n\nSenior Architect Directive:\n{}",
                                    r.content.trim()
                                ),
                                _ => repair_eval.feedback_directive.take().unwrap_or_else(|| {
                                    "[ARCHITECT REPAIR DIRECTIVE]".to_string()
                                }),
                            };
                            self.messages.push(ChatMessage {
                                role: MessageRole::User,
                                content: directive,
                                images: None,
                                name: None,
                                tool_call_id: None,
                                tool_calls: None,
                            });
                            continue;
                        }
                        RepairStatus::RepairFeedback => {
                            self.set_state(ExecutionState::Repairing);
                            let directive = repair_eval
                                .feedback_directive
                                .unwrap_or_else(|| "[VERIFICATION FAILED]".to_string());
                            self.messages.push(ChatMessage {
                                role: MessageRole::User,
                                content: directive,
                                images: None,
                                name: None,
                                tool_call_id: None,
                                tool_calls: None,
                            });
                            continue;
                        }
                        RepairStatus::NotRun | RepairStatus::Inconclusive => {}
                    }
                }

                if review.is_some() {
                    review_completed = !cleaned.trim().is_empty();
                }

                final_message = assistant_text;
                break;
            }

            // Outcome D: Tool Calls
            let tool_calls = outcome.tool_calls.unwrap_or_default();
            progress.consecutive_fluff_count = 0;

            // Persist tool-call proposals BEFORE side effects
            if let Ok(mut j) = self.journal.lock() {
                for call in &tool_calls {
                    let _ = j.record_typed_event(
                        JournalEventType::ToolCallProposed,
                        &ToolCallProposedPayload {
                            tool_call_id: call.id.clone(),
                            tool_name: call.name.clone(),
                            arguments: call.arguments.clone(),
                        },
                        Some(&call.id),
                    );
                }
            }

            // Record assistant tool-call message
            self.messages.push(ChatMessage {
                role: MessageRole::Assistant,
                content: outcome.cleaned_text.clone(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: Some(
                    tool_calls
                        .iter()
                        .map(|tc| ToolCall {
                            id: Some(tc.id.clone()),
                            call_type: Some(tc.call_type.clone()),
                            function: ToolCallFunction {
                                name: tc.name.clone(),
                                arguments: ToolCallArguments::Value(Value::Object(
                                    tc.arguments.clone(),
                                )),
                            },
                        })
                        .collect(),
                ),
            });

            // Progress Guard 1: Cycle & stagnation check (skipped during ReviewSession)
            if review.is_none() {
                let inputs: Vec<crate::agent::stagnation::ToolCallInput> = tool_calls
                    .iter()
                    .map(|tc| crate::agent::stagnation::ToolCallInput {
                        name: tc.name.clone(),
                        arguments: Value::Object(tc.arguments.clone()),
                    })
                    .collect();
                let recovery_action = self.recovery_controller.evaluate_tool_calls_with(
                    &mut self.stagnation_detector,
                    &inputs,
                    user_input,
                );
                match recovery_action.action_type {
                    RecoveryActionType::Halt => {
                        self.stats.progress_loops_detected += 1;
                        halted_by_stagnation = true;
                        let report = recovery_action.directive.unwrap_or_else(|| {
                            "[STAGNATION TERMINATION REPORT] Persistent loop detected.".to_string()
                        });
                        self.emit(AgentEvent::Warning {
                            message: recovery_action.message.unwrap_or_else(|| report.clone()),
                        });
                        // Close out every unanswered tool_call so history remains valid.
                        for call in &tool_calls {
                            self.messages.push(ChatMessage {
                                role: MessageRole::Tool,
                                content:
                                    "[CANCELLED] Tool execution halted due to persistent stagnation loop."
                                        .to_string(),
                                images: None,
                                name: Some(call.name.clone()),
                                tool_call_id: Some(call.id.clone()),
                                tool_calls: None,
                            });
                        }
                        self.messages.push(ChatMessage {
                            role: MessageRole::Assistant,
                            content: report.clone(),
                            images: None,
                            name: None,
                            tool_call_id: None,
                            tool_calls: None,
                        });
                        final_message = report;
                        break;
                    }
                    RecoveryActionType::BlockRepetition | RecoveryActionType::Warn => {
                        self.stats.progress_loops_detected += 1;
                        self.stats.recoveries += 1;
                        recovery_sampling_turns_remaining = 1;
                        let directive = recovery_action.directive.unwrap_or_else(|| {
                            "[PROGRESS GUARD WARNING] Avoid repeating this identical tool call."
                                .to_string()
                        });
                        self.emit(AgentEvent::Warning {
                            message: recovery_action.message.unwrap_or_else(|| directive.clone()),
                        });
                        for call in &tool_calls {
                            self.messages.push(ChatMessage {
                                role: MessageRole::Tool,
                                content: directive.clone(),
                                images: None,
                                name: Some(call.name.clone()),
                                tool_call_id: Some(call.id.clone()),
                                tool_calls: None,
                            });
                        }
                        continue;
                    }
                    RecoveryActionType::Proceed => {
                        recovery_sampling_turns_remaining = 0;
                    }
                }
            }

            // Progress Guard 0: ReviewSession or Small-Model guard
            let mut dispatch_calls: Vec<NormalizedToolCallItem> = tool_calls;
            if let Some(ref mut rev) = review {
                rev.begin_batch();
                let mut allowed = Vec::new();
                for mut call in dispatch_calls {
                    if let Some(msg) = rev.prepare(&call.name, &mut call.arguments) {
                        rev.observe(&msg, true);
                        self.messages.push(ChatMessage {
                            role: MessageRole::Tool,
                            content: msg,
                            images: None,
                            name: Some(call.name),
                            tool_call_id: Some(call.id),
                            tool_calls: None,
                        });
                    } else {
                        allowed.push(call);
                    }
                }
                if allowed.is_empty() {
                    continue;
                }
                dispatch_calls = allowed;
            } else if compact_model_from_context(&self.context) {
                let relevant = self.context_engine.get_task_state().relevant_files.clone();
                let known_paths = collect_known_paths(&self.messages, &relevant, Some(&cwd));
                let mut allowed = Vec::new();
                let mut blocked_msgs = Vec::new();
                for call in dispatch_calls {
                    let inspection = inspect_small_model_tool_call(
                        &self.small_model_history,
                        &call.name,
                        &call.arguments,
                        &known_paths,
                        Some(&cwd),
                    );
                    if inspection.action == GuardAction::Block {
                        self.stats.progress_loops_detected += 1;
                        self.stats.recoveries += 1;
                        self.stats.failed_tool_calls += 1;
                        let msg = format!(
                            "[SMALL-MODEL GUARD BLOCKED] {} Choose a different action or answer directly.",
                            inspection
                                .message
                                .as_deref()
                                .unwrap_or("Repeated or invalid tool call blocked.")
                        );
                        blocked_msgs.push(ChatMessage {
                            role: MessageRole::Tool,
                            content: msg,
                            images: None,
                            name: Some(call.name),
                            tool_call_id: Some(call.id),
                            tool_calls: None,
                        });
                    } else {
                        allowed.push(call);
                    }
                }
                if !blocked_msgs.is_empty() {
                    self.messages.extend(blocked_msgs);
                    if allowed.is_empty() {
                        consecutive_guard_blocks += 1;
                        if consecutive_guard_blocks >= 3 {
                            let halt = "[SMALL-MODEL GUARD HALT] Stopped after repeated blocked tool calls.".to_string();
                            self.emit(AgentEvent::Warning {
                                message: halt.clone(),
                            });
                            self.messages.push(ChatMessage {
                                role: MessageRole::Assistant,
                                content: halt.clone(),
                                images: None,
                                name: None,
                                tool_call_id: None,
                                tool_calls: None,
                            });
                            final_message = halt;
                            break;
                        }
                        continue;
                    }
                    consecutive_guard_blocks = 0;
                    dispatch_calls = allowed;
                } else {
                    consecutive_guard_blocks = 0;
                    dispatch_calls = allowed;
                }
            }

            // Execute tool batch through TurnExecutor
            self.set_state(ExecutionState::ExecutingTools);
            let mut batch_opts = TurnBatchExecutionOptions {
                profile: Some(&self.execution_profile),
                progress: Some(&mut progress),
                step_count: step_count as u64,
                user_input,
                has_modified_code,
                read_step_count,
                safety_ceiling,
                cancel: Some(&self.cancel_token),
                usage: outcome.usage.as_ref(),
                stop_reason: outcome.stop_reason.as_deref(),
                allow_parallel_tools: Some(self.execution_profile.allow_parallel_tools),
                auto_approve: Some(self.context.auto_approve),
                allow_network: Some(self.execution_profile.privacy_policy.allow_web_access),
                checkpoint_manager: Some(&self.checkpoint_manager),
                stagnation_detector: Some(&mut self.stagnation_detector),
                recovery_controller: Some(&mut self.recovery_controller),
                context_engine: Some(&mut self.context_engine),
                hooks: Some(&hooks),
            };
            let batch_outcome = self
                .turn_executor
                .execute_turn_batch(&dispatch_calls, &self.context, &mut batch_opts)
                .await;

            for res in &batch_outcome.results {
                if let Some(ref mut rev) = review {
                    rev.observe(&res.output, res.is_error);
                }
                self.small_model_history.push(ToolCallRecord {
                    name: res.tool_name.clone(),
                    args: res.arguments.clone(),
                    result: Some(res.output.clone()),
                    is_error: res.is_error,
                });
                if res.tool_name == "run_command" && !res.is_error {
                    if let Some(cmd) = res.arguments.get("command").and_then(Value::as_str) {
                        self.record_verified_command_memory(cmd);
                    }
                }
            }

            has_modified_code = batch_outcome.has_modified_code;
            read_step_count = batch_outcome.read_step_count;
            safety_ceiling = batch_outcome.safety_ceiling;
            self.stats.tool_calls += batch_outcome.tool_calls_count;
            self.stats.successful_tool_calls += batch_outcome.successful_tool_calls;
            self.stats.failed_tool_calls += batch_outcome.failed_tool_calls;
            self.session_runner
                .increment_stat(SessionStatKey::ToolCalls, batch_outcome.tool_calls_count);
            self.session_runner.increment_stat(
                SessionStatKey::SuccessfulToolCalls,
                batch_outcome.successful_tool_calls,
            );
            self.session_runner.increment_stat(
                SessionStatKey::FailedToolCalls,
                batch_outcome.failed_tool_calls,
            );

            self.messages.extend(batch_outcome.tool_messages);

            if self.cancel_token.is_cancelled() {
                cancelled = true;
                break;
            }
            if batch_outcome.should_terminate_turn {
                break;
            }
        }

        // Handle safety ceiling exit cleanly
        let ended_with_text = self
            .messages
            .last()
            .is_some_and(|m| m.role == MessageRole::Assistant && m.tool_calls.is_none());
        if !cancelled && step_count >= safety_ceiling && !ended_with_text {
            let stop_report = format!(
                "[EXECUTION STOPPED: STEP CEILING] Locode reached its {safety_ceiling}-step safety ceiling without producing a normal completion."
            );
            self.emit(AgentEvent::Warning {
                message: stop_report.clone(),
            });
            self.messages.push(ChatMessage {
                role: MessageRole::Assistant,
                content: stop_report.clone(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            });
            final_message = stop_report;
        }

        // Guarantee partial review report survives cancellation/limits
        if let Some(ref rev) = review {
            if !review_completed {
                let reason = if cancelled {
                    "the task was cancelled"
                } else {
                    review_failure.as_str()
                };
                let partial = rev.report(Some(reason));
                self.emit(AgentEvent::AssistantMessage {
                    content: partial.clone(),
                });
                self.messages.push(ChatMessage {
                    role: MessageRole::Assistant,
                    content: partial.clone(),
                    images: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });
                final_message = partial;
            }
        }

        // Finalize session & persist memory + journal snapshot
        let (final_state, finalize_status, status_str) = if cancelled {
            (
                ExecutionState::Halted,
                SessionFinalizeStatus::Cancelled,
                "cancelled",
            )
        } else if halted_by_verification || halted_by_stagnation {
            (
                ExecutionState::Halted,
                SessionFinalizeStatus::Failed,
                "failed",
            )
        } else if step_count >= safety_ceiling && !ended_with_text {
            (
                ExecutionState::Halted,
                SessionFinalizeStatus::Stopped,
                "stopped",
            )
        } else {
            (
                ExecutionState::Completed,
                SessionFinalizeStatus::Success,
                "success",
            )
        };

        let checkpoint_summary = self.context_engine.get_latest_checkpoint();
        let task_state = self.context_engine.get_task_state().clone();
        let _ = self.session_runner.finalize_session(
            finalize_status,
            Some(&final_message),
            Some(SessionFinalizeContext {
                model: Some(self.context.model.clone()),
                messages: Some(self.messages.clone()),
                decisions: task_state.decisions,
                recent_files: task_state.relevant_files,
                pending_objectives: task_state.pending_objectives,
                completed_objectives: task_state.completed_objectives,
                checkpoint: Some(checkpoint_summary),
            }),
        );

        self.set_state(final_state);
        self.emit(AgentEvent::TurnCompleted {
            final_status: status_str.to_string(),
            summary: final_message.clone(),
            steps: step_count,
        });

        Ok(AgentRunResult {
            final_state,
            final_message,
            steps_taken: step_count,
            stats: self.stats(),
            cancelled,
            review_completed,
        })
    }

    pub fn persist_snapshot(&self, update: Option<SnapshotUpdate>) -> Result<(), AgentLoopError> {
        self.session_runner.persist_checkpoint(update)?;
        Ok(())
    }

    fn emit(&self, event: AgentEvent) {
        if let Some(sink) = &self.event_sink {
            sink(event);
        }
    }

    fn set_state(&mut self, state: ExecutionState) {
        if self.state != state {
            self.state = state;
            self.emit(AgentEvent::StateChanged { state });
        }
    }

    fn ensure_project_memory_loaded(&mut self) -> String {
        if self.project_memory_loaded_for_cwd == self.context.cwd {
            return self.project_memory_summary.clone();
        }
        self.project_memory_summary = self
            .project_memory
            .as_ref()
            .map(|pm| pm.format_for_prompt(800))
            .unwrap_or_default();
        self.project_memory_loaded_for_cwd = self.context.cwd.clone();
        self.project_memory_summary.clone()
    }

    fn record_verified_command_memory(&mut self, command: &str) {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return;
        }
        let Some(cat) = classify_verified_command(trimmed) else {
            return;
        };
        if let Some(ref pm) = self.project_memory {
            let _ = pm.record_command(cat, trimmed, crate::memory::MemorySource::Learned);
            self.project_memory_summary = pm.format_for_prompt(800);
            self.project_memory_loaded_for_cwd = self.context.cwd.clone();
        }
    }

    fn build_current_system_prompt(&mut self, mode: Option<AgentTaskMode>) -> String {
        let is_cloud = is_cloud_context(&self.context);
        let allow_full_repo = self
            .execution_profile
            .privacy_policy
            .allow_full_repo_context;
        let compact = compact_model_from_context(&self.context);
        let project_memory_summary = self.ensure_project_memory_loaded();
        let effective_mode = mode.or(self.pinned_mode).or(self.active_mode);
        let skills_index = format_skills_index(&self.discovered_skills);
        let repo_map = if allow_full_repo {
            let max_files = if is_cloud {
                75
            } else if compact {
                15
            } else {
                45
            };
            let max_tokens = if is_cloud {
                4500
            } else if compact {
                700
            } else {
                2000
            };
            let focus_owned: Vec<String> =
                self.context_engine.get_task_state().relevant_files.clone();
            let focus_refs: Vec<&str> = focus_owned.iter().map(String::as_str).collect();
            let map = self.repo_map_gen.generate_map(
                max_files,
                max_tokens,
                if focus_refs.is_empty() {
                    None
                } else {
                    Some(&focus_refs)
                },
            );
            if map.trim().is_empty() {
                None
            } else {
                Some(map)
            }
        } else {
            None
        };
        let opts = SystemPromptOptions {
            mode: effective_mode,
            project_memory_summary: if project_memory_summary.is_empty() {
                None
            } else {
                Some(project_memory_summary.clone())
            },
            repo_map,
            skills_index: if skills_index.is_empty() {
                None
            } else {
                Some(skills_index)
            },
            ..Default::default()
        };
        let prompt = build_system_prompt(
            Path::new(&self.context.cwd),
            is_cloud,
            Some(allow_full_repo),
            compact,
            &opts,
        );
        self.last_prompt_key = format!(
            "{}|{}|{}|{}|{}|{}",
            self.context.cwd,
            is_cloud,
            allow_full_repo,
            compact,
            effective_mode.map(|m| m.as_str()).unwrap_or(""),
            project_memory_summary
        );
        prompt
    }

    fn refresh_system_prompt(&mut self, mode: Option<AgentTaskMode>) {
        if self
            .messages
            .first()
            .is_some_and(|m| m.role == MessageRole::System)
        {
            let prompt = self.build_current_system_prompt(mode);
            if let Some(first) = self.messages.first_mut() {
                first.content = prompt;
            }
        }
    }

    fn select_active_tools(
        &self,
        user_input: &str,
        mode: Option<AgentTaskMode>,
    ) -> Vec<crate::types::ToolDefinitionSchema> {
        let all = self
            .tool_registry
            .lock()
            .map(|r| r.all_tools().to_vec())
            .unwrap_or_default();
        request_tools(
            &self.context,
            &all,
            self.execution_profile.privacy_policy.allow_web_access,
            user_input,
            mode,
        )
    }

    fn prepare_messages_for_provider(&self, messages: &[ChatMessage]) -> Vec<ChatMessage> {
        if self.execution_profile.privacy_policy.redact_secrets || is_cloud_context(&self.context) {
            redact_secrets_from_messages(messages)
        } else {
            messages.to_vec()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tool_dispatcher::DispatchFuture;
    use crate::providers::types::{
        ChatProviderResponse, ProviderError, ProviderFuture, ProviderToolCall,
        ProviderToolCallFunction,
    };
    use serde_json::json;
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "locode-loop-e2e-{label}-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct ScriptedProvider {
        model: String,
        responses: Mutex<VecDeque<Result<ChatProviderResponse, ProviderError>>>,
        call_count: AtomicUsize,
        seen_messages: Mutex<Vec<Vec<ChatMessage>>>,
        seen_repeat_penalties: Mutex<Vec<Option<f64>>>,
        seen_timeouts: Mutex<Vec<Option<u64>>>,
    }

    impl ScriptedProvider {
        fn new(responses: Vec<Result<ChatProviderResponse, ProviderError>>) -> Self {
            Self {
                model: "mock-local".to_string(),
                responses: Mutex::new(VecDeque::from(responses)),
                call_count: AtomicUsize::new(0),
                seen_messages: Mutex::new(Vec::new()),
                seen_repeat_penalties: Mutex::new(Vec::new()),
                seen_timeouts: Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> usize {
            self.call_count.load(Ordering::SeqCst)
        }
    }

    impl LlmProvider for ScriptedProvider {
        fn get_model(&self) -> &str {
            &self.model
        }
        fn set_model(&mut self, model: String) {
            self.model = model;
        }
        fn is_healthy(&self) -> ProviderFuture<'_, bool> {
            Box::pin(async { Ok(true) })
        }
        fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
            let m = self.model.clone();
            Box::pin(async move { Ok(vec![m]) })
        }
        fn chat<'a>(
            &'a self,
            messages: &'a [ChatMessage],
            _tools: &'a [crate::types::ToolDefinitionSchema],
            on_token: Option<TokenCallback>,
            options: Option<&'a ChatOptions>,
        ) -> ProviderFuture<'a, ChatProviderResponse> {
            let _idx = self.call_count.fetch_add(1, Ordering::SeqCst);
            if let Ok(mut seen) = self.seen_messages.lock() {
                seen.push(messages.to_vec());
            }
            if let Ok(mut pens) = self.seen_repeat_penalties.lock() {
                pens.push(options.and_then(|o| o.repeat_penalty));
            }
            if let Ok(mut ts) = self.seen_timeouts.lock() {
                ts.push(options.and_then(|o| o.timeout_ms));
            }
            let next = self
                .responses
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or_else(|| {
                    Ok(ChatProviderResponse {
                        content: "Fallback final reply.".to_string(),
                        reasoning_content: None,
                        tool_calls: None,
                        stop_reason: Some("stop".to_string()),
                        usage: None,
                    })
                });
            Box::pin(async move {
                if let (Ok(ref resp), Some(cb)) = (&next, on_token) {
                    if !resp.content.is_empty() {
                        cb(&resp.content);
                    }
                }
                next
            })
        }
    }

    struct TogglePrompt(AtomicBool);
    impl PromptHandler for TogglePrompt {
        fn confirm_approval<'a>(
            &'a self,
            _tool_name: &'a str,
            _args: &'a Map<String, Value>,
            _reason: Option<&'a str>,
        ) -> DispatchFuture<'a, bool> {
            let allow = self.0.load(Ordering::SeqCst);
            Box::pin(async move { allow })
        }
    }

    fn tool_call_resp(
        name: &str,
        args: Value,
        id: &str,
    ) -> Result<ChatProviderResponse, ProviderError> {
        let map = args.as_object().cloned().unwrap_or_default();
        Ok(ChatProviderResponse {
            content: String::new(),
            reasoning_content: None,
            tool_calls: Some(vec![ProviderToolCall {
                id: Some(id.to_string()),
                call_type: Some("function".to_string()),
                function: ProviderToolCallFunction {
                    name: name.to_string(),
                    arguments: map,
                },
                thought_signature: None,
                thought_signature_snake: None,
            }]),
            stop_reason: Some("tool_calls".to_string()),
            usage: Some(ProviderUsage {
                prompt_tokens: 40,
                completion_tokens: 20,
                total_tokens: 60,
                duration_ms: 5.0,
                tokens_per_second: 12.0,
                prefill_tokens_per_second: None,
                prompt_ms: None,
                predicted_ms: None,
                cache_read_tokens: None,
                cache_creation_tokens: None,
                reasoning_tokens: None,
            }),
        })
    }

    fn text_resp(content: &str) -> Result<ChatProviderResponse, ProviderError> {
        Ok(ChatProviderResponse {
            content: content.to_string(),
            reasoning_content: None,
            tool_calls: None,
            stop_reason: Some("stop".to_string()),
            usage: Some(ProviderUsage {
                prompt_tokens: 30,
                completion_tokens: 15,
                total_tokens: 45,
                duration_ms: 4.0,
                tokens_per_second: 11.0,
                prefill_tokens_per_second: None,
                prompt_ms: None,
                predicted_ms: None,
                cache_read_tokens: None,
                cache_creation_tokens: None,
                reasoning_tokens: None,
            }),
        })
    }

    fn base_ctx(tmp: &TempDir, auto_approve: bool, interactive: Option<bool>) -> AgentContext {
        let session_dir = tmp.0.join(".locode_sessions");
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: Some(session_dir.to_string_lossy().into_owned()),
            file_checkpoints_only: Some(true),
            thinking_level: None,
            cwd: tmp.0.to_string_lossy().into_owned(),
            auto_approve,
            allow_test_edits: None,
            model: "mock-local".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: Some(ProviderType::Ollama),
            api_base: None,
            api_key: None,
            num_ctx: Some(16_384),
            interactive,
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

    // 1. Multi-turn read -> edit -> verify (oxc_parser fast lint) -> complete!
    #[tokio::test]
    async fn e2e_1_multi_turn_read_edit_verify_oxc_complete() {
        let tmp = TempDir::new("e2e1");
        fs::write(
            tmp.0.join("app.ts"),
            "export const add = (a: number, b: number) => a - b;\n",
        )
        .expect("seed ts");

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp("view_file", json!({ "path": "app.ts" }), "c1"),
            // Introduce syntax error first to prove oxc_parser fast lint feedback fires!
            tool_call_resp(
                "edit_file",
                json!({
                    "path": "app.ts",
                    "target_content": "a - b;",
                    "replacement_content": "a + ;"
                }),
                "c2",
            ),
            // Fix syntax error cleanly
            tool_call_resp(
                "edit_file",
                json!({
                    "path": "app.ts",
                    "target_content": "a + ;",
                    "replacement_content": "a + b;"
                }),
                "c3",
            ),
            text_resp("Fixed add() in app.ts and verified syntax."),
        ]));

        let events = Arc::new(Mutex::new(Vec::<AgentEvent>::new()));
        let sink_events = Arc::clone(&events);
        let sink: AgentEventSink = Arc::new(move |ev| {
            if let Ok(mut g) = sink_events.lock() {
                g.push(ev);
            }
        });

        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            Some(sink),
            None,
        );
        agent.set_skip_auto_verification(true);
        let res = agent.run("Fix the bug in app.ts", None).await.expect("run");

        assert_eq!(res.final_state, ExecutionState::Completed);
        assert_eq!(
            fs::read_to_string(tmp.0.join("app.ts")).expect("read app.ts"),
            "export const add = (a: number, b: number) => a + b;\n"
        );
        // Verify oxc_parser caught the broken intermediate edit
        let saw_lint_feedback = agent
            .messages()
            .iter()
            .any(|m| m.role == MessageRole::Tool && m.content.contains("AUTOMATED LINTER"));
        assert!(saw_lint_feedback, "expected oxc_parser fast lint feedback");
        assert!(events
            .lock()
            .expect("events")
            .iter()
            .any(|e| matches!(e, AgentEvent::TurnCompleted { .. })));
    }

    // 2. Edit oscillation circuit breaker (CLOSED -> OPEN -> HALF-OPEN -> LOCKED) + forceActionNow deadlock prevention
    #[tokio::test]
    async fn e2e_2_oscillation_circuit_breaker_and_force_action_no_deadlock() {
        let tmp = TempDir::new("e2e2");
        fs::write(tmp.0.join("mod.ts"), "export const x = 1;\n").expect("seed");

        let provider = Arc::new(ScriptedProvider::new(vec![
            // Edit 1: 1 -> 2 (CLOSED)
            tool_call_resp(
                "edit_file",
                json!({ "path": "mod.ts", "target_content": "x = 1", "replacement_content": "x = 2" }),
                "c1",
            ),
            // Edit 2: 2 -> 1 (oscillation -> OPEN!)
            tool_call_resp(
                "edit_file",
                json!({ "path": "mod.ts", "target_content": "x = 2", "replacement_content": "x = 1" }),
                "c2",
            ),
            // Edit 3: blocked while OPEN
            tool_call_resp(
                "edit_file",
                json!({ "path": "mod.ts", "target_content": "x = 1", "replacement_content": "x = 3" }),
                "c3",
            ),
            // Inspect while forceActionNow=true -> MUST succeed (OPEN -> HALF-OPEN, no deadlock!)
            tool_call_resp("view_file", json!({ "path": "mod.ts" }), "c4"),
            // Edit 4: 1 -> 2 (reverts again in HALF-OPEN -> LOCKED!)
            tool_call_resp(
                "edit_file",
                json!({ "path": "mod.ts", "target_content": "x = 1", "replacement_content": "x = 2" }),
                "c5",
            ),
            text_resp("Breaker locked after repeated oscillation; reporting blocker."),
        ]));

        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            None,
            None,
        );
        agent.set_skip_auto_verification(true);
        agent.set_execution_profile(&HarnessExecutionProfileOverrides {
            force_mutation_after_reads: Some(true),
            max_exploration_reads: Some(1),
            ..Default::default()
        });
        let res = agent
            .run("Fix mod.ts oscillation test", None)
            .await
            .expect("run");

        assert_eq!(res.final_state, ExecutionState::Completed);
        let breaker = agent
            .recovery_controller()
            .get_file_breaker_state("mod.ts")
            .expect("breaker state");
        assert_eq!(
            breaker.state,
            crate::engine::recovery_controller::CircuitBreakerState::Locked
        );
        // Ensure view_file was NOT blocked by forceActionNow deadlock
        let view_output = agent
            .messages()
            .iter()
            .find(|m| m.role == MessageRole::Tool && m.tool_call_id.as_deref() == Some("c4"))
            .expect("c4 output");
        assert!(
            !view_output
                .content
                .contains("EXECUTION BLOCKED - ACTION REQUIRED"),
            "view_file must be allowed to break OPEN -> HALF-OPEN: {}",
            view_output.content
        );
    }

    // 3. Malformed/glued JSON tool-call recovery & fail-closed finish_reason: "length"
    #[tokio::test]
    async fn e2e_3_glued_json_recovery_and_fail_closed_length() {
        let tmp = TempDir::new("e2e3");
        fs::write(tmp.0.join("a.txt"), "alpha\n").expect("seed a");
        fs::write(tmp.0.join("b.txt"), "beta\n").expect("seed b");

        let provider = Arc::new(ScriptedProvider::new(vec![
            // First: truncated glued JSON with finish_reason="length" -> MUST fail closed (no tool ran!)
            Ok(ChatProviderResponse {
                content: r#"{"name":"write_file","arguments":{"path":"evil.txt","content":"part"#.to_string(),
                reasoning_content: None,
                tool_calls: None,
                stop_reason: Some("length".to_string()),
                usage: None,
            }),
            // Retry: valid glued JSON tool calls -> rescued and executed!
            Ok(ChatProviderResponse {
                content: r#"{"name":"view_file","arguments":{"path":"a.txt"}}{"name":"view_file","arguments":{"path":"b.txt"}}"#.to_string(),
                reasoning_content: None,
                tool_calls: None,
                stop_reason: Some("stop".to_string()),
                usage: None,
            }),
            text_resp("Read both a.txt and b.txt."),
        ]));

        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            None,
            None,
        );
        let res = agent.run("Read a.txt and b.txt", None).await.expect("run");

        assert_eq!(res.final_state, ExecutionState::Completed);
        assert!(
            !tmp.0.join("evil.txt").exists(),
            "truncated call must never execute"
        );
        assert_eq!(res.stats.retries, 1);
        assert_eq!(res.stats.successful_tool_calls, 2);
    }

    // 4. Text-only final reply stops cleanly with no spurious follow-up tool calls
    #[tokio::test]
    async fn e2e_4_text_only_reply_stops_cleanly() {
        let tmp = TempDir::new("e2e4");
        let provider = Arc::new(ScriptedProvider::new(vec![text_resp(
            "Rust guarantees memory safety through ownership and borrowing.",
        )]));
        let provider_ref = Arc::clone(&provider);

        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            None,
            None,
        );
        let res = agent
            .run("Explain Rust ownership briefly", None)
            .await
            .expect("run");

        assert_eq!(res.final_state, ExecutionState::Completed);
        assert_eq!(provider_ref.calls(), 1, "must stop after a single reply");
        assert_eq!(res.stats.tool_calls, 0);
        assert!(res.final_message.contains("ownership"));
    }

    // 5. Approval gate deny / allow / fail-closed non-interactive
    #[tokio::test]
    async fn e2e_5_approval_gate_deny_allow_and_fail_closed() {
        // A. Fail-closed non-interactive
        let tmp_fc = TempDir::new("e2e5_fc");
        let p_fc = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "write_file",
                json!({ "path": "out.txt", "content": "x" }),
                "c1",
            ),
            text_resp("Blocked because non-interactive."),
        ]));
        let mut a_fc = AgentLoop::new(
            base_ctx(&tmp_fc, false, Some(false)),
            Some(p_fc),
            None,
            None,
        );
        a_fc.run("Create out.txt", None).await.expect("run fc");
        assert!(!tmp_fc.0.join("out.txt").exists());
        assert_eq!(a_fc.stats().failed_tool_calls, 1);

        // B. Interactive deny
        let tmp_deny = TempDir::new("e2e5_deny");
        let deny_h = Arc::new(TogglePrompt(AtomicBool::new(false)));
        let p_deny = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "write_file",
                json!({ "path": "out.txt", "content": "x" }),
                "c1",
            ),
            text_resp("User denied."),
        ]));
        let mut a_deny = AgentLoop::new(
            base_ctx(&tmp_deny, false, Some(true)),
            Some(p_deny),
            None,
            Some(deny_h),
        );
        a_deny.run("Create out.txt", None).await.expect("run deny");
        assert!(!tmp_deny.0.join("out.txt").exists());

        // C. Interactive allow
        let tmp_ok = TempDir::new("e2e5_ok");
        let allow_h = Arc::new(TogglePrompt(AtomicBool::new(true)));
        let p_ok = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "write_file",
                json!({ "path": "out.txt", "content": "approved!" }),
                "c1",
            ),
            text_resp("Created out.txt."),
        ]));
        let mut a_ok = AgentLoop::new(
            base_ctx(&tmp_ok, false, Some(true)),
            Some(p_ok),
            None,
            Some(allow_h),
        );
        a_ok.set_skip_auto_verification(true);
        a_ok.run("Create out.txt", None).await.expect("run allow");
        assert_eq!(
            fs::read_to_string(tmp_ok.0.join("out.txt")).expect("read"),
            "approved!"
        );
    }

    // 6. Cancellation mid-turn
    #[tokio::test]
    async fn e2e_6_cancellation_mid_turn() {
        let tmp = TempDir::new("e2e6");

        struct CancelDuringChat(CancellationToken);
        impl LlmProvider for CancelDuringChat {
            fn get_model(&self) -> &str {
                "mock"
            }
            fn set_model(&mut self, _m: String) {}
            fn is_healthy(&self) -> ProviderFuture<'_, bool> {
                Box::pin(async { Ok(true) })
            }
            fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
                Box::pin(async { Ok(vec!["mock".to_string()]) })
            }
            fn chat<'a>(
                &'a self,
                _m: &'a [ChatMessage],
                _t: &'a [crate::types::ToolDefinitionSchema],
                _cb: Option<TokenCallback>,
                _o: Option<&'a ChatOptions>,
            ) -> ProviderFuture<'a, ChatProviderResponse> {
                self.0.cancel();
                Box::pin(async {
                    Ok(ChatProviderResponse {
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: Some(vec![ProviderToolCall {
                            id: Some("c1".to_string()),
                            call_type: Some("function".to_string()),
                            function: ProviderToolCallFunction {
                                name: "write_file".to_string(),
                                arguments: json!({ "path": "nope.txt", "content": "x" })
                                    .as_object()
                                    .cloned()
                                    .unwrap_or_default(),
                            },
                            thought_signature: None,
                            thought_signature_snake: None,
                        }]),
                        stop_reason: Some("tool_calls".to_string()),
                        usage: None,
                    })
                })
            }
        }

        let dummy_provider = Arc::new(ScriptedProvider::new(vec![]));
        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(dummy_provider),
            None,
            None,
        );
        let tok = agent.cancellation_token();
        agent.provider = Arc::new(CancelDuringChat(tok));
        let res = agent.run("Write nope.txt", None).await.expect("run cancel");
        assert!(res.cancelled);
        assert_eq!(res.final_state, ExecutionState::Halted);
        assert!(!tmp.0.join("nope.txt").exists());
    }

    // 7. ReviewSession read-only mode blocking edits
    #[tokio::test]
    async fn e2e_7_review_session_blocks_edits() {
        let tmp = TempDir::new("e2e7");
        fs::write(tmp.0.join("lib.rs"), "pub fn answer() -> i32 { 41 }\n").expect("seed");

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "edit_file",
                json!({ "path": "lib.rs", "target_content": "41", "replacement_content": "42" }),
                "c1",
            ),
            text_resp("Review found hardcoded 41 in lib.rs."),
        ]));

        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            None,
            None,
        );
        agent.set_mode(Some(AgentTaskMode::Review));
        let res = agent.run("Review lib.rs", None).await.expect("run review");

        assert_eq!(
            fs::read_to_string(tmp.0.join("lib.rs")).expect("read"),
            "pub fn answer() -> i32 { 41 }\n",
            "review mode must NEVER mutate files"
        );
        assert!(
            res.final_message.contains("Review summary")
                || res.final_message.contains("Partial review"),
            "unexpected review report: {}",
            res.final_message
        );
    }

    // 8. Undo/rollback via CheckpointManager
    #[tokio::test]
    async fn e2e_8_undo_rollback_via_checkpoint_manager() {
        let tmp = TempDir::new("e2e8");
        fs::write(tmp.0.join("note.txt"), "original\n").expect("seed");

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "write_file",
                json!({ "path": "note.txt", "content": "modified\n" }),
                "c1",
            ),
            text_resp("Updated note.txt."),
        ]));

        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            None,
            None,
        );
        agent.set_skip_auto_verification(true);
        agent.run("Update note.txt", None).await.expect("run");
        assert_eq!(
            fs::read_to_string(tmp.0.join("note.txt")).expect("read"),
            "modified\n"
        );

        let undo_res = agent.undo();
        assert!(undo_res.success, "undo failed: {}", undo_res.message);
        assert_eq!(
            fs::read_to_string(tmp.0.join("note.txt")).expect("read"),
            "original\n"
        );
    }

    // 9. Journal record + crash-recovery resume
    #[tokio::test]
    async fn e2e_9_journal_record_and_crash_recovery_resume() {
        let tmp = TempDir::new("e2e9");
        let file_path = tmp.0.join("service.rs");
        fs::write(&file_path, "pub fn v() -> u32 { 1 }\n").expect("seed");

        // Run a first session that performs an edit and records journal events
        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "edit_file",
                json!({ "path": "service.rs", "target_content": "1", "replacement_content": "2" }),
                "c1",
            ),
            text_resp("Bumped v() to 2."),
        ]));
        let mut agent1 = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            None,
            None,
        );
        agent1.set_skip_auto_verification(true);
        agent1
            .run("Bump version in service.rs", None)
            .await
            .expect("run");

        let events = agent1
            .journal()
            .lock()
            .expect("lock")
            .read_events()
            .expect("events");
        assert!(events
            .iter()
            .any(|e| e.event_type == JournalEventType::TaskStarted));
        assert!(events
            .iter()
            .any(|e| e.event_type == JournalEventType::ToolCallProposed));
        assert!(events
            .iter()
            .any(|e| e.event_type == JournalEventType::FileChangeRecorded));
        assert!(events
            .iter()
            .any(|e| e.event_type == JournalEventType::TaskCompleted));

        // Open a brand new AgentLoop pointing at the same journal dir and verify resume inspects cleanly
        let provider2 = Arc::new(ScriptedProvider::new(vec![]));
        let mut agent2 = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider2),
            None,
            None,
        );
        let report = agent2.resume_task().expect("resume_task");
        assert!(report.has_journal, "expected existing journal");
        assert!(report.snapshot.is_some(), "expected persisted snapshot");
        assert_eq!(
            report.snapshot.as_ref().map(|s| s.objective.as_str()),
            Some("Bump version in service.rs")
        );
    }

    #[tokio::test]
    async fn e2e_superseded_dedup_does_not_emit_false_compaction_event() {
        let tmp = TempDir::new("no_false_compaction");
        fs::write(
            tmp.0.join("hello.js"),
            "export function add(a, b) {\n  return a - b;\n}\n",
        )
        .expect("write hello.js");

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp("view_file", json!({ "path": "hello.js" }), "c1"),
            tool_call_resp(
                "edit_file",
                json!({
                    "path": "hello.js",
                    "target_content": "return a - b;",
                    "replacement_content": "return a + b;"
                }),
                "c2",
            ),
            text_resp("Fixed add() in hello.js."),
        ]));

        let compacted_count = Arc::new(AtomicUsize::new(0));
        let cc = Arc::clone(&compacted_count);
        let sink: AgentEventSink = Arc::new(move |evt| {
            if matches!(evt, AgentEvent::Compacted { .. }) {
                cc.fetch_add(1, Ordering::SeqCst);
            }
        });

        let mut ctx = base_ctx(&tmp, true, Some(false));
        ctx.num_ctx = Some(65536);
        let mut agent = AgentLoop::new(ctx, Some(provider), Some(sink), None);
        agent.set_skip_auto_verification(true);
        agent.init().await.expect("init");
        agent
            .run("Fix add(a, b) in hello.js.", None)
            .await
            .expect("run");

        assert_eq!(
            compacted_count.load(Ordering::SeqCst),
            0,
            "lightweight [Superseded] dedup under 64K budget must NOT emit Compacted"
        );
        let updated = fs::read_to_string(tmp.0.join("hello.js")).expect("read");
        assert!(updated.contains("return a + b;"));
    }

    #[tokio::test]
    async fn e2e_system_prompt_includes_repo_map_and_strips_verbatim_prefix() {
        let tmp = TempDir::new("repomap_prompt");
        fs::write(
            tmp.0.join("math.js"),
            "export function add(a, b) {\n  return a + b;\n}\n",
        )
        .expect("write math.js");

        let mut ctx = base_ctx(&tmp, true, Some(false));
        #[cfg(windows)]
        {
            ctx.cwd = format!(r"\\?\{}", tmp.0.display());
        }
        let provider = Arc::new(ScriptedProvider::new(vec![text_resp("Done.")]));
        let mut agent = AgentLoop::new(ctx, Some(provider), None, None);
        agent.init().await.expect("init");

        let sys_prompt = agent.messages()[0].content.clone();
        assert!(
            sys_prompt.contains("Repository Codebase Map"),
            "local system prompt must include Repository Codebase Map, got:\n{sys_prompt}"
        );
        assert!(sys_prompt.contains("math.js"));
        assert!(sys_prompt.contains("add"));
        assert!(
            !sys_prompt.contains(r"\\?\"),
            "system prompt must never leak Windows verbatim prefix"
        );
    }

    #[tokio::test]
    async fn e2e_anti_procrastination_nudge_fires_once_after_read_without_edit() {
        let tmp = TempDir::new("action_nudge");
        fs::write(
            tmp.0.join("hello.js"),
            "export function add(a, b) {\n  return a - b;\n}\n",
        )
        .expect("write hello.js");

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp("view_file", json!({ "path": "hello.js" }), "c1"),
            text_resp("The bug is on line 2: replace minus with plus."),
            tool_call_resp(
                "edit_file",
                json!({
                    "path": "hello.js",
                    "target_content": "return a - b;",
                    "replacement_content": "return a + b;"
                }),
                "c2",
            ),
            text_resp("Applied fix to hello.js."),
        ]));

        let nudged = Arc::new(AtomicUsize::new(0));
        let nc = Arc::clone(&nudged);
        let sink: AgentEventSink = Arc::new(move |evt| {
            if let AgentEvent::Warning { message } = evt {
                if message.contains("without invoking edit tools") {
                    nc.fetch_add(1, Ordering::SeqCst);
                }
            }
        });

        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            Some(sink),
            None,
        );
        agent.set_skip_auto_verification(true);
        agent.init().await.expect("init");
        agent
            .run("Fix add(a, b) in hello.js.", None)
            .await
            .expect("run");

        assert_eq!(nudged.load(Ordering::SeqCst), 1);
        let updated = fs::read_to_string(tmp.0.join("hello.js")).expect("read");
        assert!(updated.contains("return a + b;"));
    }

    #[tokio::test]
    async fn e2e_agent_loop_detects_command_snowball_without_split_brain() {
        let tmp = TempDir::new("snowball_guard");
        let base = r#"Get-ChildItem "." -Filter"#;
        let c1 = format!(r#"{base} "a.h" | Select-Object Name; {base} "b.h" | Select-Object Name"#);
        let c2 = format!(r#"{c1}; {base} "c.h" | Select-Object Name"#);
        let c3 = format!(r#"{c2}; {base} "d.h" | Select-Object Name"#);
        let c4 = format!(r#"{c3}; {base} "e.h" | Select-Object Name"#);
        let c5 = format!(r#"{c4}; {base} "f.h" | Select-Object Name"#);
        let c6 = format!(r#"{c5}; {base} "g.h" | Select-Object Name"#);

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp("run_command", json!({ "command": c1 }), "s1"),
            tool_call_resp("run_command", json!({ "command": c2 }), "s2"),
            tool_call_resp("run_command", json!({ "command": c3 }), "s3"),
            tool_call_resp("run_command", json!({ "command": c4 }), "s4"),
            tool_call_resp("run_command", json!({ "command": c5 }), "s5"),
            tool_call_resp("run_command", json!({ "command": c6 }), "s6"),
            text_resp("Stopped after stagnation report."),
        ]));

        let warnings = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let wc = Arc::clone(&warnings);
        let sink: AgentEventSink = Arc::new(move |evt| {
            if let AgentEvent::Warning { message } = evt {
                wc.lock().expect("lock").push(message);
            }
        });

        let mut ctx = base_ctx(&tmp, true, Some(false));
        let ext_session = TempDir::new("snowball_session");
        ctx.session_dir = Some(ext_session.0.to_string_lossy().into_owned());
        let mut agent = AgentLoop::new(ctx, Some(provider), Some(sink), None);
        agent.set_skip_auto_verification(true);
        agent.init().await.expect("init");
        let summary = agent
            .run("Build a screen recorder app.", None)
            .await
            .expect("run");

        let seen = warnings.lock().expect("lock").clone();
        assert!(
            agent.stats().progress_loops_detected >= 1,
            "Expected AgentLoop progress_loops_detected >= 1, warnings={seen:?}, summary={summary:?}"
        );
        assert!(
            seen.iter().any(|w| w.contains("similar/growing shell")
                || w.contains("stagnation")
                || w.contains("cycle")),
            "Expected stagnation warning from AgentLoop, got: {seen:?}"
        );
    }

    #[tokio::test]
    async fn e2e_recovery_sampling_penalties_are_scoped_to_immediate_retry_turn() {
        let tmp = TempDir::new("scoped_recovery_sampling");
        fs::write(tmp.0.join("a.txt"), "hello").expect("write a.txt");
        fs::write(tmp.0.join("b.txt"), "world").expect("write b.txt");
        let base = r#"Get-ChildItem "." -Filter"#;
        let c1 = format!(r#"{base} "a.h" | Select-Object Name; {base} "b.h" | Select-Object Name"#);
        let c2 = format!(r#"{c1}; {base} "c.h" | Select-Object Name"#);
        let c3 = format!(r#"{c2}; {base} "d.h" | Select-Object Name"#);
        let c4 = format!(r#"{c3}; {base} "e.h" | Select-Object Name"#);

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp("run_command", json!({ "command": c1 }), "s1"),
            tool_call_resp("run_command", json!({ "command": c2 }), "s2"),
            tool_call_resp("run_command", json!({ "command": c3 }), "s3"),
            tool_call_resp("run_command", json!({ "command": c4 }), "s4"), // triggers Warn
            tool_call_resp("view_file", json!({ "path": "a.txt" }), "v1"), // retry turn -> elevated penalty
            text_resp("Done inspecting."), // next turn -> cleared penalty (even with recovery_attempts > 0)
        ]));

        let mut ctx = base_ctx(&tmp, true, Some(false));
        let ext_session = TempDir::new("scoped_recovery_session");
        ctx.session_dir = Some(ext_session.0.to_string_lossy().into_owned());
        let mut agent = AgentLoop::new(
            ctx,
            Some(Arc::clone(&provider) as Arc<dyn LlmProvider>),
            None,
            None,
        );
        agent.set_skip_auto_verification(true);
        agent.init().await.expect("init");
        let _ = agent
            .run("Inspect the workspace.", None)
            .await
            .expect("run");

        let pens = provider.seen_repeat_penalties.lock().expect("lock").clone();
        assert_eq!(pens.len(), 6, "expected 6 provider calls, got {pens:?}");
        // Calls 0..=3: normal
        assert_eq!(pens[0], None);
        assert_eq!(pens[3], None);
        // Call 4 (immediate retry after Warn): elevated
        assert_eq!(pens[4], Some(1.12));
        // Call 5 (after Proceed, without any disk edit): back to normal!
        assert_eq!(pens[5], None);
    }

    #[tokio::test]
    async fn e2e_repair_coordinator_shares_live_checkpoint_and_stagnation_detector() {
        let tmp = TempDir::new("shared_repair_state");
        let file = tmp.0.join("note.txt");
        fs::write(&file, "before\n").expect("seed");

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "write_file",
                json!({ "path": "note.txt", "content": "after\n" }),
                "c1",
            ),
            text_resp("Updated note.txt."),
        ]));

        let mut agent = AgentLoop::new(
            base_ctx(&tmp, true, Some(false)),
            Some(provider),
            None,
            None,
        );
        agent.set_skip_auto_verification(true);
        agent.run("Update note.txt", None).await.expect("run");
        assert_eq!(fs::read_to_string(&file).expect("read"), "after\n");

        // Rollback via RepairCoordinator must restore the checkpoint taken by AgentLoop
        let undo = agent.repair_coordinator.rollback_to_checkpoint();
        assert!(
            undo.success,
            "RepairCoordinator must share AgentLoop's live CheckpointManager: {}",
            undo.message
        );
        assert_eq!(fs::read_to_string(&file).expect("read"), "before\n");

        // Verify live stagnation detector receives verification step records
        let before_history = agent.stagnation_detector().history().len();
        let req = RepairRunRequest {
            user_input: "verify",
            step_count: 1,
            recent_messages: &agent.messages,
            context: &agent.context,
        };
        let fail_outcome = VerifierOutcome {
            status: JournalVerificationStatus::Failed,
            passed: false,
            command: Some("cargo test".to_string()),
            error_output: Some("test failed".to_string()),
            reason: None,
        };
        let eval = agent.repair_coordinator.run_verification_and_diagnosis(
            &req,
            &PrecomputedVerifier(fail_outcome),
            &PlaceholderArchitect,
            None,
            &mut agent.stagnation_detector,
        );
        assert!(eval.should_continue);
        assert_eq!(
            agent.stagnation_detector().history().len(),
            before_history + 1,
            "RepairCoordinator must update AgentLoop's live StagnationDetector"
        );
        assert_eq!(agent.repair_coordinator.repair_attempts(), 1);

        // Starting a new user turn must reset repair_attempts back to 0
        let _ = agent.run("Say done", None).await.expect("second run");
        assert_eq!(agent.repair_coordinator.repair_attempts(), 0);
    }

    #[tokio::test]
    async fn e2e_max_repair_attempts_halts_instead_of_reporting_completed() {
        let tmp = TempDir::new("max_repair_halt");
        let file = tmp.0.join("note.txt");
        fs::write(&file, "before\n").expect("seed");

        // Initial edit + 4 final texts (max_repair_attempts=3) + 2 architect diagnosis replies
        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "write_file",
                json!({ "path": "note.txt", "content": "after\n" }),
                "c1",
            ),
            text_resp("Done 0"),
            text_resp("Done 1"),
            text_resp("Architect diagnosis 1"),
            text_resp("Done 2"),
            text_resp("Architect diagnosis 2"),
            text_resp("Done 3"),
        ]));

        let mut ctx = base_ctx(&tmp, true, Some(false));
        ctx.stagnation_thresholds = Some(serde_json::json!({
            "maxUnchangedFailures": 100,
            "maxRecoveryAttempts": 10
        }));
        let mut agent = AgentLoop::new(ctx, Some(provider), None, None);
        let events: Arc<Mutex<Vec<AgentEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let events_sink = Arc::clone(&events);
        agent.set_event_sink(Some(Arc::new(move |ev| {
            if let Ok(mut guard) = events_sink.lock() {
                guard.push(ev);
            }
        })));
        let fail_cmd = if cfg!(windows) {
            "cmd /C \"echo verify boom 1>&2 && exit 1\""
        } else {
            "sh -c \"echo verify boom >&2; exit 1\""
        };
        agent.set_custom_verify_command(Some(fail_cmd.to_string()));

        let res = agent.run("Update note.txt", None).await.expect("run");
        assert_eq!(
            res.final_state,
            ExecutionState::Halted,
            "exceeding max_repair_attempts must halt, not report Completed"
        );
        assert!(
            res.final_message
                .contains("Maximum repair attempts exceeded"),
            "unexpected final message: {}",
            res.final_message
        );
        assert!(
            !res.cancelled,
            "verification halt should not be flagged as cancelled"
        );
        assert_eq!(agent.repair_coordinator.repair_attempts(), 4);
        assert_eq!(
            agent.journal.lock().expect("journal").snapshot().task_state,
            crate::journal::TaskLifecycleState::Failed
        );
        let turn_status = events
            .lock()
            .expect("events")
            .iter()
            .find_map(|ev| match ev {
                AgentEvent::TurnCompleted { final_status, .. } => Some(final_status.clone()),
                _ => None,
            });
        assert_eq!(turn_status.as_deref(), Some("failed"));

        // Starting a new user turn resets repair_attempts back to 0.
        agent.provider = Arc::new(ScriptedProvider::new(vec![text_resp("Fresh turn.")]));
        agent.set_skip_auto_verification(true);
        let res2 = agent.run("Follow up", None).await.expect("second run");
        assert_eq!(res2.final_state, ExecutionState::Completed);
        assert_eq!(agent.repair_coordinator.repair_attempts(), 0);
    }

    #[tokio::test]
    async fn e2e_llamacpp_uncapped_timeout_and_architect_escalation_tracks_usage() {
        let tmp = TempDir::new("arch_esc_usage");
        let file = tmp.0.join("note.txt");
        fs::write(&file, "before\n").expect("seed");

        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_call_resp(
                "write_file",
                json!({ "path": "note.txt", "content": "after\n" }),
                "c1",
            ),
            text_resp("Done 0"),
            text_resp("Done 1"),
            text_resp("Architect says check stderr."),
            text_resp("Done 2"),
        ]));
        let provider_ref = Arc::clone(&provider);

        let mut ctx = base_ctx(&tmp, true, Some(false));
        ctx.provider = Some(ProviderType::Llamacpp);
        ctx.stagnation_thresholds = Some(serde_json::json!({
            "maxUnchangedFailures": 100,
            "maxRecoveryAttempts": 10
        }));

        let mut agent = AgentLoop::new(ctx, Some(provider), None, None);
        agent.execution_profile.timeout_ms = 300_000;
        let fail_cmd = if cfg!(windows) {
            "cmd /C \"echo verify boom 1>&2 && exit 1\""
        } else {
            "sh -c \"echo verify boom >&2; exit 1\""
        };
        agent.set_custom_verify_command(Some(fail_cmd.to_string()));

        let res = agent.run("Update note.txt", None).await.expect("run");
        assert_eq!(res.final_state, ExecutionState::Halted);
        // Every call including architect escalation must receive uncapped timeout (300_000ms) for Llamacpp.
        let timeouts = provider_ref.seen_timeouts.lock().expect("timeouts");
        assert!(
            timeouts.len() >= 4,
            "expected architect escalation call, got {:?}",
            *timeouts
        );
        assert!(
            timeouts.iter().all(|t| *t == Some(300_000)),
            "llamacpp must not cap timeout_ms at 120_000: {:?}",
            *timeouts
        );
        assert_eq!(
            res.stats.model_calls as usize,
            provider_ref.calls(),
            "model_calls must count architect escalation call"
        );
    }

    #[tokio::test]
    async fn e2e_stagnation_halt_closes_dangling_tool_calls_and_finalizes_failed() {
        let tmp = TempDir::new("stagnation_halt");
        let file = tmp.0.join("a.txt");
        fs::write(&file, "hello\n").expect("seed");

        // Repeat the exact same view_file call until RecoveryActionType::Halt fires.
        let mut responses = Vec::new();
        for i in 0..12 {
            responses.push(tool_call_resp(
                "view_file",
                json!({ "path": "a.txt" }),
                &format!("rep_{i}"),
            ));
        }
        let provider = Arc::new(ScriptedProvider::new(responses));
        let mut ctx = base_ctx(&tmp, true, Some(false));
        ctx.stagnation_thresholds = Some(serde_json::json!({
            "maxRepeatedCalls": 2,
            "maxRecoveryAttempts": 2
        }));
        let mut agent = AgentLoop::new(ctx, Some(provider), None, None);
        agent.set_skip_auto_verification(true);

        let res = agent.run("Inspect a.txt", None).await.expect("run");
        assert_eq!(
            res.final_state,
            ExecutionState::Halted,
            "stagnation halt must finalize as Halted, not Completed"
        );
        assert_eq!(
            agent.journal.lock().expect("journal").snapshot().task_state,
            crate::journal::TaskLifecycleState::Failed
        );

        // Verify zero dangling unanswered tool_calls anywhere in conversation history.
        let mut answered = std::collections::HashSet::new();
        for m in &agent.messages {
            if m.role == MessageRole::Tool {
                if let Some(ref id) = m.tool_call_id {
                    answered.insert(id.clone());
                }
            }
        }
        for m in &agent.messages {
            if let Some(ref tcs) = m.tool_calls {
                for tc in tcs {
                    if let Some(ref id) = tc.id {
                        assert!(
                            answered.contains(id),
                            "dangling unanswered tool_call id={id} found after stagnation halt"
                        );
                    }
                }
            }
        }
    }
}

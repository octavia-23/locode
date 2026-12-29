//! Turn execution state machine, streaming provider calls, fallback tool-call
//! rescue, parallel read-only batching, action gate with deadlock prevention,
//! edit circuit breaker enforcement, and fast syntax lint feedback.
//!
//! Faithful port of `src/engine/turn-executor.ts` (`FP-S24`).

use crate::agent::context::ContextEngine;
use crate::agent::stagnation::{
    command_arg, is_read_only_shell_command, SignalHistoryRecord, StagnationDetector, TestOutcome,
};
use crate::agent::verifier::CodeVerifier;
use crate::engine::recovery_controller::{
    BreakerTripReason, CircuitBreakerState, FileHashOptions, RecoveryController,
};
use crate::engine::tool_dispatcher::{
    extract_mutation_paths, is_read_only_tool_name, ToolDispatcher,
};
use crate::engine::types::{DurableToolResult, DurableToolStatus, ToolDispatchOptions};
use crate::git_checkpoint::CheckpointManager;
use crate::journal::{
    ExecutionJournal, JournalEventType, VerificationCategory, VerificationCompletedPayload,
    VerificationStatus as JournalVerificationStatus,
};
use crate::providers::tool_arguments::{
    guard_native_tool_calls_finish_reason, parse_tool_arguments, resolve_fallback_tool_calls,
    InvalidToolArguments,
};
use crate::providers::types::{
    ChatOptions, ChatProviderResponse, LlmProvider, ProviderError, ProviderUsage, TokenCallback,
};
use crate::runtime::profiles::HarnessExecutionProfile;
use crate::tools::index::ToolRegistry;
use crate::tools::terminal::CancellationToken;
use crate::types::{AgentContext, ChatMessage, MessageRole, ToolDefinitionSchema};
use crate::util::sha256_hex;
use futures_util::future::join_all;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static CALL_ID_SEQ: AtomicU64 = AtomicU64::new(1);

static RETRYABLE_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)ECONNRESET|ETIMEDOUT|ENOTFOUND|rate\s*limit|429|500|502|503|504|timeout|socket\s*hang\s*up")
        .expect("static regex")
});
static ABORT_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)Task timeout:|aborted|cancelled|SIGINT").expect("static regex")
});
static TASK_MOD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(add|fix|edit|modify|update|change|create|implement|style|improve|refactor|remove|delete|write|build|setup|redesign)\b")
        .expect("static regex")
});
static VERIF_CMD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(?:python\s+-m\s+py_compile|pytest|npm\s+test|npm\s+run\s+(?:typecheck|lint|build|check)\b|npx\s+tsc|tsc\b|cargo\s+(?:test|check|clippy)\b|go\s+test\b)",
    )
    .expect("static regex")
});
static LEAKED_XML_TOOL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<tool_call>[\s\S]*?</tool_call>").expect("static regex"));
static LEAKED_FUNC_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<(?:function|call)[=:\s]+[\s\S]*?</(?:function|call)>").expect("static regex")
});
static LEAKED_FENCE_TOOL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?is)```(?:tool_call|json)?\s*\{\s*"name"\s*:\s*"[^"]+".*?\}\s*```"#)
        .expect("static regex")
});

static TRUNCATED_SINGLE_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?is)<tool_call>|<(?:function|call)[=:\s]+|^\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"(?:arguments|parameters|args)"\s*:"#)
        .expect("static regex")
});

/// Canonical read-only tool names matching `READ_ONLY_TOOLS` in `src/engine/turn-executor.ts`.
pub const READ_ONLY_TOOLS: &[&str] = &[
    "view_file",
    "dir_list",
    "dir_tree",
    "file_info",
    "search",
    "web_search",
    "web_fetch",
    "fetch_web",
    "search_web",
    "list_dir",
    "search_code",
    "semantic_search",
    "batch_read_files",
    "find_by_name",
    "grep_search",
    "file_search",
];

/// Returns true if `tool_name` is safe for parallel read-only execution.
pub fn is_read_only_tool(tool_name: &str) -> bool {
    is_read_only_tool_name(tool_name)
}

fn is_passive_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "view_file"
            | "search_code"
            | "semantic_search"
            | "batch_read_files"
            | "list_dir"
            | "find_by_name"
            | "grep_search"
            | "file_search"
    )
}

fn is_code_mutation_tool(tool_name: &str) -> bool {
    matches!(tool_name, "edit_file" | "write_file" | "multi_edit_file")
}

fn next_call_id(index: usize) -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = CALL_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("call_{ts}_{seq}_{index}")
}

fn strip_leaked_tool_markup(text: &str) -> String {
    let s = LEAKED_XML_TOOL_RE.replace_all(text, "");
    let s = LEAKED_FUNC_TAG_RE.replace_all(&s, "");
    let s = LEAKED_FENCE_TOOL_RE.replace_all(&s, "");
    s.trim().to_string()
}

fn resolve_join(cwd: &Path, target: &str) -> PathBuf {
    let p = Path::new(target);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

/// Explicit turn-level state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnState {
    Idle,
    Streaming,
    Normalizing,
    Validating,
    ExecutingBatch,
    Verifying,
    Completed,
    Cancelled,
    Failed,
}

/// Normalized outcome category for a single LLM provider response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GenerationOutcomeType {
    ToolCalls,
    TextFinal,
    EmptyResponse,
    MalformedToolCall,
    ProviderErrorRetryable,
    ProviderErrorFatal,
}

/// Standardized tool call extracted from either native provider output or text fallback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedToolCallItem {
    pub id: String,
    pub call_type: String,
    pub name: String,
    pub arguments: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature_snake: Option<String>,
}

/// Structured normalized outcome of an LLM generation call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedGeneration {
    #[serde(rename = "type")]
    pub outcome_type: GenerationOutcomeType,
    pub raw_content: String,
    pub cleaned_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<NormalizedToolCallItem>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ProviderUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_arguments_reason: Option<String>,
}

/// Individual tool execution record returned from a batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExecutedToolItem {
    pub call_id: String,
    pub tool_name: String,
    pub arguments: Map<String, Value>,
    pub output: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub durable_result: Option<DurableToolResult>,
}

/// Result returned by [`TurnExecutor::execute_tool_batch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolBatchExecutionResult {
    pub results: Vec<ExecutedToolItem>,
    pub executed_in_parallel: bool,
    pub total_duration_ms: u64,
}

/// Mutable per-turn progress tracker mirrored from `TurnBatchProgressTracker`.
#[derive(Debug, Clone, Default)]
pub struct TurnBatchProgressTracker {
    pub recent_tool_signatures: Vec<String>,
    pub recent_failure_signatures: Vec<String>,
    pub files_modified: HashSet<String>,
    pub file_read_turns: HashMap<String, usize>,
    pub file_edit_counts: HashMap<String, usize>,
    pub file_content_hashes: HashMap<String, Vec<String>>,
    pub fast_lint_failures_per_file: HashMap<String, usize>,
    pub consecutive_cycle_detections: usize,
    pub consecutive_tool_failures: usize,
    pub successful_tool_count: usize,
    pub failed_tool_count: usize,
    pub consecutive_no_progress_count: usize,
    pub consecutive_empty_responses: usize,
    pub consecutive_fluff_count: usize,
    pub action_nudge_given: bool,
    pub single_file_obsession: bool,
    pub obsessed_file_path: String,
}

/// Observer hooks fired during turn batch execution (for CLI rendering or Desktop events).
pub trait TurnEventHooks: Send + Sync {
    fn on_before_tool(&self, _tool_name: &str, _call_id: &str, _args: &Map<String, Value>) {}
    fn on_after_tool(&self, _item: &ExecutedToolItem) {}
    fn on_warning(&self, _message: &str) {}
    fn on_error(&self, _message: &str) {}
    fn on_info(&self, _message: &str) {}
}

/// Options for [`TurnExecutor::execute_turn_batch`].
pub struct TurnBatchExecutionOptions<'a> {
    pub profile: Option<&'a HarnessExecutionProfile>,
    pub progress: Option<&'a mut TurnBatchProgressTracker>,
    pub step_count: u64,
    pub user_input: &'a str,
    pub has_modified_code: bool,
    pub read_step_count: usize,
    pub safety_ceiling: u32,
    pub cancel: Option<&'a CancellationToken>,
    pub usage: Option<&'a ProviderUsage>,
    pub stop_reason: Option<&'a str>,
    pub allow_parallel_tools: Option<bool>,
    pub auto_approve: Option<bool>,
    pub allow_network: Option<bool>,
    pub checkpoint_manager: Option<&'a Arc<Mutex<CheckpointManager>>>,
    pub stagnation_detector: Option<&'a mut StagnationDetector>,
    pub recovery_controller: Option<&'a mut RecoveryController>,
    pub context_engine: Option<&'a mut ContextEngine>,
    pub hooks: Option<&'a dyn TurnEventHooks>,
}

/// Outcome returned by [`TurnExecutor::execute_turn_batch`].
#[derive(Debug, Clone)]
pub struct TurnBatchExecutionOutcome {
    pub tool_messages: Vec<ChatMessage>,
    pub results: Vec<ExecutedToolItem>,
    pub should_terminate_turn: bool,
    pub has_modified_code: bool,
    pub read_step_count: usize,
    pub safety_ceiling: u32,
    pub successful_tool_calls: u64,
    pub failed_tool_calls: u64,
    pub tool_calls_count: u64,
    pub executed_in_parallel: bool,
}

/// Executes individual LLM turns and tool batches with full state-machine guards.
pub struct TurnExecutor {
    dispatcher: Arc<ToolDispatcher>,
    registry: Arc<Mutex<ToolRegistry>>,
    journal: Option<Arc<Mutex<ExecutionJournal>>>,
    checkpoint_manager: Option<Arc<Mutex<CheckpointManager>>>,
    state: TurnState,
}

/// Execution options for [`TurnExecutor::execute_tool_batch`].
pub struct ToolBatchOptions<'a> {
    pub allow_parallel_tools: bool,
    pub auto_approve: Option<bool>,
    pub allow_network: Option<bool>,
    pub cancel: Option<&'a CancellationToken>,
    pub hooks: Option<&'a dyn TurnEventHooks>,
}

/// Executes a batch of tool calls concurrently when all are read-only and
/// `allow_parallel_tools` is enabled; otherwise runs sequentially.
/// Always preserves deterministic declaration ordering in results.
impl TurnExecutor {
    pub fn new(
        dispatcher: Arc<ToolDispatcher>,
        registry: Arc<Mutex<ToolRegistry>>,
        journal: Option<Arc<Mutex<ExecutionJournal>>>,
        checkpoint_manager: Option<Arc<Mutex<CheckpointManager>>>,
    ) -> Self {
        Self {
            dispatcher,
            registry,
            journal,
            checkpoint_manager,
            state: TurnState::Idle,
        }
    }

    pub fn state(&self) -> TurnState {
        self.state
    }

    pub fn dispatcher(&self) -> Arc<ToolDispatcher> {
        Arc::clone(&self.dispatcher)
    }

    /// Executes a streaming provider call racing against `cancel` and normalizes the outcome.
    pub async fn execute_provider_turn(
        &mut self,
        provider: &dyn LlmProvider,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        options: Option<&ChatOptions>,
        on_token: Option<TokenCallback>,
        cancel: Option<&CancellationToken>,
    ) -> NormalizedGeneration {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            self.state = TurnState::Cancelled;
            return Self::normalize_response(None, Some(&ProviderError::Cancelled), tools);
        }

        self.state = TurnState::Streaming;
        let call_result = if let Some(tok) = cancel {
            tokio::select! {
                res = provider.chat(messages, tools, on_token, options) => res,
                _ = tok.cancelled() => Err(ProviderError::Cancelled),
            }
        } else {
            provider.chat(messages, tools, on_token, options).await
        };

        self.state = TurnState::Normalizing;
        let was_cancelled = matches!(call_result, Err(ProviderError::Cancelled));
        let outcome = match &call_result {
            Ok(resp) => Self::normalize_response(Some(resp), None, tools),
            Err(err) => Self::normalize_response(None, Some(err), tools),
        };
        if matches!(
            outcome.outcome_type,
            GenerationOutcomeType::ProviderErrorFatal
                | GenerationOutcomeType::ProviderErrorRetryable
                | GenerationOutcomeType::MalformedToolCall
        ) {
            self.state = if was_cancelled {
                TurnState::Cancelled
            } else {
                TurnState::Failed
            };
        }
        outcome
    }

    /// Normalizes a raw provider response or error into a structured [`NormalizedGeneration`].
    ///
    /// Enforces:
    /// - Retryable vs fatal error classification (aborts/timeouts never retry)
    /// - Fail-closed `finish_reason == "length"` guard for native AND fallback tool calls
    /// - Non-inventive JSON argument recovery (`parse_tool_arguments`)
    /// - Glued JSON splitting + XML/fenced/Python tool-call rescue (`resolve_fallback_tool_calls`)
    /// - Preservation of `reasoning_content` for single-turn thinking-budget recovery
    pub fn normalize_response(
        response: Option<&ChatProviderResponse>,
        error: Option<&ProviderError>,
        tools: &[ToolDefinitionSchema],
    ) -> NormalizedGeneration {
        if let Some(err) = error {
            let msg = err.to_string();
            let is_abort = matches!(err, ProviderError::Cancelled) || ABORT_ERROR_RE.is_match(&msg);
            let is_retryable = !is_abort
                && (matches!(err, ProviderError::Transport(_) | ProviderError::Timeout(_))
                    || RETRYABLE_ERROR_RE.is_match(&msg));
            return NormalizedGeneration {
                outcome_type: if is_retryable {
                    GenerationOutcomeType::ProviderErrorRetryable
                } else {
                    GenerationOutcomeType::ProviderErrorFatal
                },
                raw_content: String::new(),
                cleaned_text: String::new(),
                reasoning_content: None,
                tool_calls: None,
                error_message: Some(msg),
                stop_reason: None,
                usage: None,
                invalid_arguments_reason: None,
            };
        }

        let Some(resp) = response else {
            return NormalizedGeneration {
                outcome_type: GenerationOutcomeType::EmptyResponse,
                raw_content: String::new(),
                cleaned_text: String::new(),
                reasoning_content: None,
                tool_calls: None,
                error_message: None,
                stop_reason: None,
                usage: None,
                invalid_arguments_reason: None,
            };
        };

        let content = resp.content.clone();
        let stop_reason = resp.stop_reason.clone();
        let usage = resp.usage.clone();
        let reasoning_content = resp.reasoning_content.clone();

        let has_native = resp
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty());

        // Fail-closed guard for truncated native tool calls
        if let Err(inv) = guard_native_tool_calls_finish_reason(stop_reason.as_deref(), has_native)
        {
            return malformed_generation(content, reasoning_content, stop_reason, usage, inv);
        }

        let mut formatted_tool_calls: Option<Vec<NormalizedToolCallItem>> = None;
        let mut cleaned_text = content.trim().to_string();

        if has_native {
            let native_calls = resp.tool_calls.as_deref().unwrap_or(&[]);
            let mut normalized = Vec::with_capacity(native_calls.len());
            for (idx, tc) in native_calls.iter().enumerate() {
                let raw_name = tc.function.name.clone();
                let args_val = Value::Object(tc.function.arguments.clone());
                let parsed_args = match parse_tool_arguments(&raw_name, &args_val, tools) {
                    Ok(map) => map,
                    Err(inv) => {
                        return malformed_generation(
                            content,
                            reasoning_content,
                            stop_reason,
                            usage,
                            inv,
                        );
                    }
                };
                normalized.push(NormalizedToolCallItem {
                    id: tc.id.clone().unwrap_or_else(|| next_call_id(idx)),
                    call_type: tc
                        .call_type
                        .clone()
                        .unwrap_or_else(|| "function".to_string()),
                    name: raw_name,
                    arguments: parsed_args,
                    thought_signature: tc.thought_signature.clone(),
                    thought_signature_snake: tc.thought_signature_snake.clone(),
                });
            }
            cleaned_text = strip_leaked_tool_markup(&cleaned_text);
            formatted_tool_calls = Some(normalized);
        } else {
            // Rescue XML / fenced / Python / glued JSON tool calls with fail-closed length guard
            match resolve_fallback_tool_calls(&content, tools, stop_reason.as_deref()) {
                Ok(res) if !res.tool_calls.is_empty() => {
                    let rescued = res
                        .tool_calls
                        .into_iter()
                        .map(|tc| NormalizedToolCallItem {
                            id: tc.id,
                            call_type: tc.call_type,
                            name: tc.function.name,
                            arguments: tc.function.arguments,
                            thought_signature: None,
                            thought_signature_snake: None,
                        })
                        .collect();
                    formatted_tool_calls = Some(rescued);
                    cleaned_text = res.cleaned_content;
                }
                Ok(res) => {
                    if stop_reason.as_deref() == Some("length")
                        && TRUNCATED_SINGLE_CALL_RE.is_match(&content)
                    {
                        return malformed_generation(
                            content,
                            reasoning_content,
                            stop_reason,
                            usage,
                            InvalidToolArguments::new(
                                crate::providers::tool_arguments::TRUNCATED_TOOL_CALL_MESSAGE,
                                "truncated_length",
                            ),
                        );
                    }
                    cleaned_text = res.cleaned_content.trim().to_string();
                }
                Err(inv) => {
                    return malformed_generation(
                        content,
                        reasoning_content,
                        stop_reason,
                        usage,
                        inv,
                    );
                }
            }
        }

        if let Some(calls) = formatted_tool_calls {
            if !calls.is_empty() {
                return NormalizedGeneration {
                    outcome_type: GenerationOutcomeType::ToolCalls,
                    raw_content: content,
                    cleaned_text,
                    reasoning_content,
                    tool_calls: Some(calls),
                    error_message: None,
                    stop_reason,
                    usage,
                    invalid_arguments_reason: None,
                };
            }
        }

        if cleaned_text.is_empty() && content.trim().is_empty() {
            return NormalizedGeneration {
                outcome_type: GenerationOutcomeType::EmptyResponse,
                raw_content: String::new(),
                cleaned_text: String::new(),
                reasoning_content,
                tool_calls: None,
                error_message: None,
                stop_reason,
                usage,
                invalid_arguments_reason: None,
            };
        }

        NormalizedGeneration {
            outcome_type: GenerationOutcomeType::TextFinal,
            raw_content: content,
            cleaned_text,
            reasoning_content,
            tool_calls: None,
            error_message: None,
            stop_reason,
            usage,
            invalid_arguments_reason: None,
        }
    }

    /// Executes a batch of tool calls concurrently when all are read-only and
    /// `allow_parallel_tools` is enabled; otherwise runs sequentially.
    /// Always preserves deterministic declaration ordering in results.
    pub async fn execute_tool_batch(
        tool_calls: &[NormalizedToolCallItem],
        dispatcher: &ToolDispatcher,
        registry: &Arc<Mutex<ToolRegistry>>,
        context: &AgentContext,
        opts: &ToolBatchOptions<'_>,
    ) -> ToolBatchExecutionResult {
        let allow_parallel_tools = opts.allow_parallel_tools;
        let auto_approve = opts.auto_approve;
        let allow_network = opts.allow_network;
        let cancel = opts.cancel;
        let hooks = opts.hooks;
        let started = Instant::now();
        let can_parallel = allow_parallel_tools
            && tool_calls.len() > 1
            && tool_calls.iter().all(|c| is_read_only_tool(&c.name));

        let dispatch_opts = ToolDispatchOptions {
            auto_approve: Some(auto_approve.unwrap_or(context.auto_approve)),
            allow_outside_workspace: None,
            allow_network,
            approval_available: context.interactive,
            interactive: context.interactive,
            authorized_for_cloud: None,
            allow_global_mutations: None,
        };

        if can_parallel {
            let futs = tool_calls.iter().enumerate().map(|(index, call)| {
                let opts = dispatch_opts.clone();
                async move {
                    let call_id = if call.id.is_empty() {
                        next_call_id(index)
                    } else {
                        call.id.clone()
                    };
                    if let Some(h) = hooks {
                        h.on_before_tool(&call.name, &call_id, &call.arguments);
                    }
                    let schema = registry
                        .lock()
                        .ok()
                        .and_then(|r| r.get(&call.name).cloned());
                    let item = match schema {
                        Some(tool_schema) => {
                            let args_val = Value::Object(call.arguments.clone());
                            let durable = dispatcher
                                .dispatch(
                                    &tool_schema,
                                    &args_val,
                                    context,
                                    &call_id,
                                    Some(&opts),
                                    cancel,
                                )
                                .await;
                            ExecutedToolItem {
                                call_id,
                                tool_name: call.name.clone(),
                                arguments: call.arguments.clone(),
                                output: durable.output.clone(),
                                is_error: durable.is_error,
                                durable_result: Some(durable),
                            }
                        }
                        None => ExecutedToolItem {
                            call_id,
                            tool_name: call.name.clone(),
                            arguments: call.arguments.clone(),
                            output: format!("Tool \"{}\" is not registered.", call.name),
                            is_error: true,
                            durable_result: None,
                        },
                    };
                    if let Some(h) = hooks {
                        h.on_after_tool(&item);
                    }
                    (index, item)
                }
            });

            let mut settled = join_all(futs).await;
            settled.sort_by_key(|(idx, _)| *idx);
            return ToolBatchExecutionResult {
                results: settled.into_iter().map(|(_, item)| item).collect(),
                executed_in_parallel: true,
                total_duration_ms: started.elapsed().as_millis() as u64,
            };
        }

        let mut results = Vec::with_capacity(tool_calls.len());
        for (index, call) in tool_calls.iter().enumerate() {
            let call_id = if call.id.is_empty() {
                next_call_id(index)
            } else {
                call.id.clone()
            };
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                results.push(ExecutedToolItem {
                    call_id,
                    tool_name: call.name.clone(),
                    arguments: call.arguments.clone(),
                    output: "Execution was cancelled.".to_string(),
                    is_error: true,
                    durable_result: None,
                });
                break;
            }
            if let Some(h) = hooks {
                h.on_before_tool(&call.name, &call_id, &call.arguments);
            }
            let schema = registry
                .lock()
                .ok()
                .and_then(|r| r.get(&call.name).cloned());
            let item = match schema {
                Some(tool_schema) => {
                    let args_val = Value::Object(call.arguments.clone());
                    let durable = dispatcher
                        .dispatch(
                            &tool_schema,
                            &args_val,
                            context,
                            &call_id,
                            Some(&dispatch_opts),
                            cancel,
                        )
                        .await;
                    ExecutedToolItem {
                        call_id,
                        tool_name: call.name.clone(),
                        arguments: call.arguments.clone(),
                        output: durable.output.clone(),
                        is_error: durable.is_error,
                        durable_result: Some(durable),
                    }
                }
                None => ExecutedToolItem {
                    call_id,
                    tool_name: call.name.clone(),
                    arguments: call.arguments.clone(),
                    output: format!("Tool \"{}\" is not registered.", call.name),
                    is_error: true,
                    durable_result: None,
                },
            };
            if let Some(h) = hooks {
                h.on_after_tool(&item);
            }
            results.push(item);
        }

        ToolBatchExecutionResult {
            results,
            executed_in_parallel: false,
            total_duration_ms: started.elapsed().as_millis() as u64,
        }
    }

    /// Executes a turn batch with safe chunked parallel read acceleration,
    /// post-verification completion gating, `forceActionNow` with deadlock prevention,
    /// pre-dispatch edit circuit breaker gating, fast syntax lint (`oxc_parser`),
    /// stagnation tracking, and durable verification journaling.
    pub async fn execute_turn_batch(
        &mut self,
        tool_calls: &[NormalizedToolCallItem],
        context: &AgentContext,
        opts: &mut TurnBatchExecutionOptions<'_>,
    ) -> TurnBatchExecutionOutcome {
        self.state = TurnState::ExecutingBatch;

        let mut tool_messages = Vec::new();
        let mut results = Vec::new();
        let mut has_modified_code = opts.has_modified_code;
        let mut read_step_count = opts.read_step_count;
        let mut safety_ceiling = opts.safety_ceiling;
        let mut successful_tool_calls: u64 = 0;
        let mut failed_tool_calls: u64 = 0;
        let mut tool_calls_count: u64 = 0;
        let mut should_terminate_turn = false;

        let is_cloud = opts.profile.is_some_and(|p| p.name == "cloud-frontier");
        let absolute_max_steps: u32 = if is_cloud { 250 } else { 120 };
        let max_consecutive_failures: usize = if is_cloud { 10 } else { 5 };
        let allow_parallel = opts
            .allow_parallel_tools
            .or_else(|| opts.profile.map(|p| p.allow_parallel_tools))
            .unwrap_or(false);
        let allow_network = opts
            .allow_network
            .or_else(|| opts.profile.map(|p| p.privacy_policy.allow_web_access));
        let force_mutation_after_reads = opts.profile.is_some_and(|p| p.force_mutation_after_reads);
        let max_exploration_reads = opts
            .profile
            .map(|p| p.max_exploration_reads as usize)
            .unwrap_or(8);
        let task_requests_mod = TASK_MOD_RE.is_match(opts.user_input);
        let cwd_path = Path::new(&context.cwd);
        let effective_cm = opts.checkpoint_manager.or(self.checkpoint_manager.as_ref());

        // Track single-file read obsession
        if force_mutation_after_reads {
            if let Some(progress) = opts.progress.as_deref_mut() {
                for call in tool_calls {
                    if call.name == "view_file" {
                        if let Some(p) = call.arguments.get("path").and_then(Value::as_str) {
                            let count = *progress.file_read_turns.get(p).unwrap_or(&0) + 1;
                            progress.file_read_turns.insert(p.to_string(), count);
                            let thresh = max_exploration_reads.min(2);
                            if count >= thresh && !has_modified_code {
                                progress.single_file_obsession = true;
                                progress.obsessed_file_path = p.to_string();
                                break;
                            }
                        }
                    }
                }
                if progress.single_file_obsession {
                    read_step_count = read_step_count.max(max_exploration_reads.min(2));
                }
            }
        }

        // Fast path: all read-only batch executes in parallel (unless completion/action gates apply)
        let pre_last_verif_passed = opts
            .context_engine
            .as_deref()
            .and_then(|ce| ce.get_task_state().last_verification.as_ref())
            .is_some_and(|v| v.status == Some(JournalVerificationStatus::Passed));
        let pre_post_verif_blocked = !is_cloud && has_modified_code && pre_last_verif_passed;
        let pre_verification_current = has_modified_code && pre_last_verif_passed;
        let pre_single_obsessed = opts
            .progress
            .as_deref()
            .is_some_and(|p| p.single_file_obsession);
        let pre_force_action_active = force_mutation_after_reads
            && task_requests_mod
            && !pre_verification_current
            && (pre_single_obsessed || read_step_count >= max_exploration_reads);
        let can_parallelize_reads =
            allow_parallel && !pre_post_verif_blocked && !pre_force_action_active;

        let all_read_only = can_parallelize_reads
            && tool_calls.len() > 1
            && tool_calls.iter().all(|c| is_read_only_tool(&c.name));
        if all_read_only {
            let batch_res = Self::execute_tool_batch(
                tool_calls,
                &self.dispatcher,
                &self.registry,
                context,
                &ToolBatchOptions {
                    allow_parallel_tools: true,
                    auto_approve: opts.auto_approve,
                    allow_network,
                    cancel: opts.cancel,
                    hooks: opts.hooks,
                },
            )
            .await;

            let mut hit_failure_breaker = false;
            for res in &batch_res.results {
                tool_calls_count += 1;
                read_step_count += 1;
                if res.is_error {
                    failed_tool_calls += 1;
                } else {
                    successful_tool_calls += 1;
                }
                if let Some(progress) = opts.progress.as_deref_mut() {
                    if res.is_error {
                        progress.failed_tool_count += 1;
                        progress.consecutive_tool_failures += 1;
                        if progress.consecutive_tool_failures >= max_consecutive_failures {
                            hit_failure_breaker = true;
                        }
                    } else {
                        progress.successful_tool_count += 1;
                        progress.consecutive_tool_failures = 0;
                    }
                    let args_json =
                        serde_json::to_string(&res.arguments).unwrap_or_else(|_| "{}".to_string());
                    progress
                        .recent_tool_signatures
                        .push(format!("{}:{args_json}", res.tool_name));
                }
                if !res.is_error {
                    if let Some(rc) = opts.recovery_controller.as_deref_mut() {
                        record_recovery_inspection(rc, &res.tool_name, &res.arguments);
                    }
                }
                tool_messages.push(tool_chat_message(&res.tool_name, &res.call_id, &res.output));
            }
            if hit_failure_breaker {
                should_terminate_turn = true;
                if let Some(h) = opts.hooks {
                    h.on_error(&format!(
                        "Execution halted: {max_consecutive_failures} consecutive tool execution errors encountered."
                    ));
                }
            }
            self.state = TurnState::Completed;
            return TurnBatchExecutionOutcome {
                tool_messages,
                results: batch_res.results,
                should_terminate_turn,
                has_modified_code,
                read_step_count,
                safety_ceiling,
                successful_tool_calls,
                failed_tool_calls,
                tool_calls_count,
                executed_in_parallel: true,
            };
        }

        // Sequential execution with chunked parallel read acceleration
        let mut i = 0;
        while i < tool_calls.len() {
            let call = &tool_calls[i];
            let tool_name = call.name.as_str();
            let call_id = if call.id.is_empty() {
                next_call_id(i)
            } else {
                call.id.clone()
            };

            if opts.cancel.is_some_and(CancellationToken::is_cancelled) {
                tool_calls_count += 1;
                let msg = "Execution was cancelled.".to_string();
                tool_messages.push(tool_chat_message(tool_name, &call_id, &msg));
                results.push(ExecutedToolItem {
                    call_id,
                    tool_name: tool_name.to_string(),
                    arguments: call.arguments.clone(),
                    output: msg,
                    is_error: true,
                    durable_result: None,
                });
                should_terminate_turn = true;
                self.state = TurnState::Cancelled;
                break;
            }

            // Chunked parallel read execution for consecutive read-only spans
            let chunk_last_verif_passed = opts
                .context_engine
                .as_deref()
                .and_then(|ce| ce.get_task_state().last_verification.as_ref())
                .is_some_and(|v| v.status == Some(JournalVerificationStatus::Passed));
            let chunk_post_verif_blocked =
                !is_cloud && has_modified_code && chunk_last_verif_passed;
            let chunk_verification_current = has_modified_code && chunk_last_verif_passed;
            let chunk_single_obsessed = opts
                .progress
                .as_deref()
                .is_some_and(|p| p.single_file_obsession);
            let chunk_force_action_active = force_mutation_after_reads
                && task_requests_mod
                && !chunk_verification_current
                && (chunk_single_obsessed || read_step_count >= max_exploration_reads);
            let chunk_can_parallelize =
                allow_parallel && !chunk_post_verif_blocked && !chunk_force_action_active;

            if chunk_can_parallelize && is_read_only_tool(tool_name) {
                let mut end = i;
                while end + 1 < tool_calls.len() && is_read_only_tool(&tool_calls[end + 1].name) {
                    end += 1;
                }
                if end > i {
                    let chunk = &tool_calls[i..=end];
                    let batch_res = Self::execute_tool_batch(
                        chunk,
                        &self.dispatcher,
                        &self.registry,
                        context,
                        &ToolBatchOptions {
                            allow_parallel_tools: true,
                            auto_approve: opts.auto_approve,
                            allow_network,
                            cancel: opts.cancel,
                            hooks: opts.hooks,
                        },
                    )
                    .await;
                    let mut hit_failure_breaker = false;
                    for res in batch_res.results {
                        tool_calls_count += 1;
                        read_step_count += 1;
                        if res.is_error {
                            failed_tool_calls += 1;
                            if let Some(p) = opts.progress.as_deref_mut() {
                                p.failed_tool_count += 1;
                                p.consecutive_tool_failures += 1;
                                if p.consecutive_tool_failures >= max_consecutive_failures {
                                    hit_failure_breaker = true;
                                }
                            }
                        } else {
                            successful_tool_calls += 1;
                            if let Some(p) = opts.progress.as_deref_mut() {
                                p.successful_tool_count += 1;
                                p.consecutive_tool_failures = 0;
                            }
                            if let Some(rc) = opts.recovery_controller.as_deref_mut() {
                                record_recovery_inspection(rc, &res.tool_name, &res.arguments);
                            }
                        }
                        if let Some(p) = opts.progress.as_deref_mut() {
                            let args_json = serde_json::to_string(&res.arguments)
                                .unwrap_or_else(|_| "{}".to_string());
                            p.recent_tool_signatures
                                .push(format!("{}:{args_json}", res.tool_name));
                        }
                        tool_messages.push(tool_chat_message(
                            &res.tool_name,
                            &res.call_id,
                            &res.output,
                        ));
                        results.push(res);
                    }
                    if hit_failure_breaker {
                        if let Some(h) = opts.hooks {
                            h.on_error(&format!(
                                "Execution halted: {max_consecutive_failures} consecutive tool execution errors encountered."
                            ));
                        }
                        should_terminate_turn = true;
                        for (j, skipped) in tool_calls.iter().enumerate().skip(end + 1) {
                            let skip_id = if skipped.id.is_empty() {
                                next_call_id(j)
                            } else {
                                skipped.id.clone()
                            };
                            let msg = "[CANCELLED] Tool execution aborted due to preceding consecutive failures."
                                .to_string();
                            tool_messages.push(tool_chat_message(&skipped.name, &skip_id, &msg));
                            results.push(ExecutedToolItem {
                                call_id: skip_id,
                                tool_name: skipped.name.clone(),
                                arguments: skipped.arguments.clone(),
                                output: msg,
                                is_error: true,
                                durable_result: None,
                            });
                        }
                        break;
                    }
                    i = end + 1;
                    continue;
                }
            }

            tool_calls_count += 1;

            // POST-VERIFICATION COMPLETION GATE (non-cloud)
            let last_verif = opts
                .context_engine
                .as_deref()
                .and_then(|ce| ce.get_task_state().last_verification.clone());
            if !is_cloud && has_modified_code {
                if let Some(verif) = last_verif
                    .as_ref()
                    .filter(|v| v.status == Some(JournalVerificationStatus::Passed))
                {
                    failed_tool_calls += 1;
                    if let Some(p) = opts.progress.as_deref_mut() {
                        p.failed_tool_count += 1;
                    }
                    let directive = format!(
                        "[GOAL VERIFIED AND COMPLETE]\nYour codebase modifications have already been verified cleanly ({}).\nAll further tool execution is disabled to preserve the verified file state.\nYou must now deliver your final summary and conclusion to the user to conclude the task.",
                        verif.summary
                    );
                    if let Some(h) = opts.hooks {
                        h.on_info(&directive);
                    }
                    tool_messages.push(tool_chat_message(tool_name, &call_id, &directive));
                    results.push(ExecutedToolItem {
                        call_id,
                        tool_name: tool_name.to_string(),
                        arguments: call.arguments.clone(),
                        output: directive,
                        is_error: true,
                        durable_result: None,
                    });
                    i += 1;
                    continue;
                }
            }

            // RUNTIME ACTION GATE (forceActionNow) with commit 4e3ce98 deadlock prevention
            let verification_current = has_modified_code
                && last_verif
                    .as_ref()
                    .is_some_and(|v| v.status == Some(JournalVerificationStatus::Passed));
            let single_obsessed = opts
                .progress
                .as_deref()
                .is_some_and(|p| p.single_file_obsession);
            let force_action_now = force_mutation_after_reads
                && task_requests_mod
                && !verification_current
                && (single_obsessed || read_step_count >= max_exploration_reads);

            let allows_breaker_inspection = opts
                .recovery_controller
                .as_deref()
                .is_some_and(|rc| rc.allows_breaker_inspection(tool_name, &call.arguments));

            if force_action_now && !allows_breaker_inspection && !is_code_mutation_tool(tool_name) {
                failed_tool_calls += 1;
                if let Some(p) = opts.progress.as_deref_mut() {
                    p.failed_tool_count += 1;
                }
                let target_file = call
                    .arguments
                    .get("path")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        call.arguments
                            .get("paths")
                            .and_then(Value::as_array)
                            .and_then(|arr| arr.first())
                            .and_then(Value::as_str)
                    })
                    .or_else(|| {
                        opts.progress
                            .as_deref()
                            .map(|p| p.obsessed_file_path.as_str())
                            .filter(|s| !s.is_empty())
                    })
                    .unwrap_or("");
                let target_hint = if target_file.is_empty() {
                    String::new()
                } else {
                    format!(" on \"{target_file}\"")
                };
                let directive = format!(
                    "[EXECUTION BLOCKED - ACTION REQUIRED] Inspection has repeated without a real file change ({read_step_count} inspections). Tool \"{tool_name}\" is blocked now.\nYou MUST invoke 'edit_file' or 'write_file' to make a meaningful change{target_hint}. A shell command or no-op write does not count as progress. If no change is justified, explain the blocker instead of continuing tool calls."
                );
                if let Some(h) = opts.hooks {
                    h.on_warning(&format!(
                        "Blocked \"{tool_name}\" — requiring a meaningful file edit or final answer."
                    ));
                }
                tool_messages.push(tool_chat_message(tool_name, &call_id, &directive));
                results.push(ExecutedToolItem {
                    call_id,
                    tool_name: tool_name.to_string(),
                    arguments: call.arguments.clone(),
                    output: directive,
                    is_error: true,
                    durable_result: None,
                });
                i += 1;
                continue;
            }

            // Tool lookup
            let schema = self
                .registry
                .lock()
                .ok()
                .and_then(|r| r.get(tool_name).cloned());
            let Some(tool_schema) = schema else {
                failed_tool_calls += 1;
                if let Some(p) = opts.progress.as_deref_mut() {
                    p.failed_tool_count += 1;
                }
                let available = self
                    .registry
                    .lock()
                    .map(|r| {
                        r.all_tools()
                            .iter()
                            .map(|t| t.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_default();
                let err_msg =
                    format!("Tool \"{tool_name}\" is not registered. Available tools: {available}");
                if let Some(h) = opts.hooks {
                    h.on_error(&err_msg);
                }
                tool_messages.push(tool_chat_message(tool_name, &call_id, &err_msg));
                results.push(ExecutedToolItem {
                    call_id,
                    tool_name: tool_name.to_string(),
                    arguments: call.arguments.clone(),
                    output: err_msg,
                    is_error: true,
                    durable_result: None,
                });
                i += 1;
                continue;
            };

            // Pre-dispatch EDIT OSCILLATION / CHURN CIRCUIT BREAKER
            let is_mutation = is_code_mutation_tool(tool_name);
            let mutation_paths = if is_mutation {
                extract_mutation_paths(tool_name, &call.arguments)
            } else {
                Vec::new()
            };
            if is_mutation && !mutation_paths.is_empty() {
                if let Some(rc) = opts.recovery_controller.as_deref() {
                    let mut blocked_directive = None;
                    for target in &mutation_paths {
                        let gate = rc.check_edit_allowed(target);
                        if !gate.allowed {
                            blocked_directive = Some(gate.directive.unwrap_or_else(|| {
                                "[EDIT CIRCUIT BREAKER OPEN] Further blind edits to this file are blocked."
                                    .to_string()
                            }));
                            break;
                        }
                    }
                    if let Some(directive) = blocked_directive {
                        failed_tool_calls += 1;
                        if let Some(p) = opts.progress.as_deref_mut() {
                            p.failed_tool_count += 1;
                        }
                        if let Some(h) = opts.hooks {
                            h.on_warning(&directive);
                        }
                        tool_messages.push(tool_chat_message(tool_name, &call_id, &directive));
                        results.push(ExecutedToolItem {
                            call_id,
                            tool_name: tool_name.to_string(),
                            arguments: call.arguments.clone(),
                            output: directive,
                            is_error: true,
                            durable_result: None,
                        });
                        i += 1;
                        continue;
                    }
                }
            }

            // Seed pre-edit hashes so the very first A -> B -> A revert is caught as oscillation
            let mut pre_edit_hashes: HashMap<String, Option<String>> = HashMap::new();
            if is_mutation {
                for target in &mutation_paths {
                    let full = resolve_join(cwd_path, target);
                    match fs::read_to_string(&full) {
                        Ok(before) => {
                            pre_edit_hashes
                                .insert(target.clone(), Some(sha256_hex(before.as_bytes())));
                            if let Some(rc) = opts.recovery_controller.as_deref_mut() {
                                rc.seed_file_hash(target, &before);
                            }
                        }
                        Err(_) => {
                            pre_edit_hashes.insert(target.clone(), None);
                        }
                    }
                }
            }

            // Checkpoint record pre-edit files
            if let Some(cm) = effective_cm {
                if let Ok(mut guard) = cm.lock() {
                    if tool_name == "move_file" {
                        for key in [
                            "sourcePath",
                            "source",
                            "path",
                            "targetPath",
                            "target",
                            "destination",
                        ] {
                            if let Some(p) = call.arguments.get(key).and_then(Value::as_str) {
                                let _ = guard.record_pre_edit_file(p);
                            }
                        }
                    } else {
                        for target in &mutation_paths {
                            let _ = guard.record_pre_edit_file(target);
                        }
                    }
                }
            }

            if let Some(h) = opts.hooks {
                h.on_before_tool(tool_name, &call_id, &call.arguments);
            }

            let dispatch_opts = ToolDispatchOptions {
                auto_approve: Some(opts.auto_approve.unwrap_or(context.auto_approve)),
                allow_outside_workspace: None,
                allow_network,
                approval_available: context.interactive,
                interactive: context.interactive,
                authorized_for_cloud: None,
                allow_global_mutations: None,
            };
            let args_val = Value::Object(call.arguments.clone());
            let durable = self
                .dispatcher
                .dispatch(
                    &tool_schema,
                    &args_val,
                    context,
                    &call_id,
                    Some(&dispatch_opts),
                    opts.cancel,
                )
                .await;

            // Validation / permission / blocked / cancelled fast-return paths
            if matches!(
                durable.status,
                DurableToolStatus::ValidationFailed
                    | DurableToolStatus::PermissionDenied
                    | DurableToolStatus::Blocked
                    | DurableToolStatus::Cancelled
            ) {
                failed_tool_calls += 1;
                let mut hit_failure_breaker = false;
                if let Some(p) = opts.progress.as_deref_mut() {
                    p.failed_tool_count += 1;
                    if durable.status == DurableToolStatus::ValidationFailed {
                        p.consecutive_tool_failures += 1;
                        if p.consecutive_tool_failures >= max_consecutive_failures {
                            hit_failure_breaker = true;
                        }
                    }
                }
                if let Some(h) = opts.hooks {
                    h.on_error(&durable.output);
                }
                let item = ExecutedToolItem {
                    call_id: call_id.clone(),
                    tool_name: tool_name.to_string(),
                    arguments: call.arguments.clone(),
                    output: durable.output.clone(),
                    is_error: true,
                    durable_result: Some(durable),
                };
                if let Some(h) = opts.hooks {
                    h.on_after_tool(&item);
                }
                tool_messages.push(tool_chat_message(tool_name, &call_id, &item.output));
                let was_cancelled = item
                    .durable_result
                    .as_ref()
                    .is_some_and(|d| d.status == DurableToolStatus::Cancelled);
                results.push(item);
                if was_cancelled {
                    should_terminate_turn = true;
                    self.state = TurnState::Cancelled;
                    break;
                }
                if hit_failure_breaker {
                    if let Some(h) = opts.hooks {
                        h.on_error(&format!(
                            "Execution halted: {max_consecutive_failures} consecutive tool execution errors encountered."
                        ));
                    }
                    should_terminate_turn = true;
                    for (j, skipped) in tool_calls.iter().enumerate().skip(i + 1) {
                        let skip_id = if skipped.id.is_empty() {
                            next_call_id(j)
                        } else {
                            skipped.id.clone()
                        };
                        let msg =
                            "[CANCELLED] Tool execution aborted due to preceding consecutive failures."
                                .to_string();
                        tool_messages.push(tool_chat_message(&skipped.name, &skip_id, &msg));
                        results.push(ExecutedToolItem {
                            call_id: skip_id,
                            tool_name: skipped.name.clone(),
                            arguments: skipped.arguments.clone(),
                            output: msg,
                            is_error: true,
                            durable_result: None,
                        });
                    }
                    break;
                }
                i += 1;
                continue;
            }

            let mut tool_output = durable.output.clone();
            let is_error = durable.is_error;
            let file_content_changed = durable.file_changes.as_ref().is_some_and(|fc| fc.changed);

            let is_passive_shell_probe = tool_name == "run_command"
                && !file_content_changed
                && command_arg(&call.arguments).is_some_and(is_read_only_shell_command);
            if is_passive_tool(tool_name) || is_passive_shell_probe {
                read_step_count += 1;
            }
            if file_content_changed {
                read_step_count = 0;
            }

            let is_cmd_diagnostic = tool_name == "run_command"
                && !tool_output.starts_with("Failed to execute command:");

            if is_error {
                failed_tool_calls += 1;
                let mut hit_failure_breaker = false;
                if let Some(p) = opts.progress.as_deref_mut() {
                    p.failed_tool_count += 1;
                    if !is_cmd_diagnostic {
                        p.consecutive_tool_failures += 1;
                    } else {
                        p.consecutive_tool_failures = 0;
                    }
                    if is_mutation {
                        p.single_file_obsession = false;
                        if let Some(path_arg) = call.arguments.get("path").and_then(Value::as_str) {
                            p.file_read_turns.remove(path_arg);
                        }
                    }
                    if p.consecutive_tool_failures >= max_consecutive_failures {
                        hit_failure_breaker = true;
                    } else if p.consecutive_tool_failures >= 3 {
                        tool_output.push_str(&format!(
                            "\n\n[CIRCUIT BREAKER WARNING] {} consecutive tool actions have failed. Stop guessing tool arguments. Re-read the target file with 'view_file' or check directory paths before proceeding.",
                            p.consecutive_tool_failures
                        ));
                    }
                }
                if hit_failure_breaker {
                    if let Some(h) = opts.hooks {
                        h.on_error(&format!(
                            "Execution halted: {max_consecutive_failures} consecutive tool execution errors encountered."
                        ));
                    }
                    should_terminate_turn = true;
                    let item = ExecutedToolItem {
                        call_id: call_id.clone(),
                        tool_name: tool_name.to_string(),
                        arguments: call.arguments.clone(),
                        output: tool_output.clone(),
                        is_error: true,
                        durable_result: Some(durable),
                    };
                    if let Some(h) = opts.hooks {
                        h.on_after_tool(&item);
                    }
                    tool_messages.push(tool_chat_message(tool_name, &call_id, &tool_output));
                    results.push(item);

                    // Emit cancelled responses for remaining calls in this batch
                    for (j, skipped) in tool_calls.iter().enumerate().skip(i + 1) {
                        let skip_id = if skipped.id.is_empty() {
                            next_call_id(j)
                        } else {
                            skipped.id.clone()
                        };
                        let msg =
                            "[CANCELLED] Tool execution aborted due to preceding consecutive failures."
                                .to_string();
                        tool_messages.push(tool_chat_message(&skipped.name, &skip_id, &msg));
                        results.push(ExecutedToolItem {
                            call_id: skip_id,
                            tool_name: skipped.name.clone(),
                            arguments: skipped.arguments.clone(),
                            output: msg,
                            is_error: true,
                            durable_result: None,
                        });
                    }
                    break;
                }
            } else {
                successful_tool_calls += 1;
                if let Some(p) = opts.progress.as_deref_mut() {
                    p.successful_tool_count += 1;
                    p.consecutive_tool_failures = 0;
                }

                if is_mutation && !mutation_paths.is_empty() {
                    let max_edit_churn = if is_cloud { 20 } else { 6 };
                    let mut any_changed = false;
                    let mut any_oscillation = false;
                    let mut any_breaker_tripped = false;
                    let mut max_target_edit_count = 0usize;

                    for target in &mutation_paths {
                        let full = resolve_join(cwd_path, target);
                        let after_content = fs::read_to_string(&full).ok();
                        let path_changed = match (pre_edit_hashes.get(target), &after_content) {
                            (Some(before_hash), Some(after)) => {
                                before_hash.as_deref()
                                    != Some(sha256_hex(after.as_bytes()).as_str())
                            }
                            _ => tool_name != "multi_edit_file" && file_content_changed,
                        };
                        if !path_changed {
                            continue;
                        }
                        any_changed = true;
                        has_modified_code = true;

                        let edit_count = if let Some(p) = opts.progress.as_deref_mut() {
                            let c = *p.file_edit_counts.get(target).unwrap_or(&0) + 1;
                            p.file_edit_counts.insert(target.clone(), c);
                            p.files_modified.insert(target.clone());
                            c
                        } else {
                            1
                        };
                        if edit_count > max_target_edit_count {
                            max_target_edit_count = edit_count;
                        }
                        if let Some(ce) = opts.context_engine.as_deref_mut() {
                            ce.record_file_edit(target);
                        }

                        if let (Some(rc), Some(content)) = (
                            opts.recovery_controller.as_deref_mut(),
                            after_content.as_deref(),
                        ) {
                            let eval = rc.record_file_hash(
                                target,
                                content,
                                Some(FileHashOptions {
                                    max_edit_churn: Some(max_edit_churn),
                                    is_cloud,
                                }),
                            );
                            if eval.is_oscillation {
                                any_oscillation = true;
                                any_breaker_tripped = true;
                                let warning = if eval.breaker_state == CircuitBreakerState::Locked {
                                    format!(
                                        "\n\n[OSCILLATION WARNING][EDIT CIRCUIT BREAKER LOCKED] Your modification reverted \"{target}\" to an earlier state again. Further edits to \"{target}\" are BLOCKED for the rest of this turn. Pivot to inspect another file or explain the blocker."
                                    )
                                } else {
                                    format!(
                                        "\n\n[OSCILLATION WARNING][EDIT CIRCUIT BREAKER OPEN] Your modification reverted \"{target}\" to an earlier state from this turn. Blind edits to \"{target}\" are now BLOCKED until you inspect it with 'view_file' and form an alternate hypothesis."
                                    )
                                };
                                if let Some(h) = opts.hooks {
                                    h.on_warning(&format!(
                                        "Detected edit oscillation on \"{target}\" (breaker={:?}).",
                                        eval.breaker_state
                                    ));
                                }
                                tool_output.push_str(&warning);
                            } else if eval.tripped && eval.reason == Some(BreakerTripReason::Churn)
                            {
                                any_breaker_tripped = true;
                                let warning = if eval.breaker_state == CircuitBreakerState::Locked {
                                    format!(
                                        "\n\n[CHURN LIMIT REACHED][EDIT CIRCUIT BREAKER LOCKED] \"{target}\" has been modified {edit_count} times without resolving the failure. Further edits to \"{target}\" are BLOCKED for this turn."
                                    )
                                } else {
                                    format!(
                                        "\n\n[CHURN LIMIT REACHED][EDIT CIRCUIT BREAKER OPEN] \"{target}\" has been modified {edit_count} times without changing the failure signature. Blind edits are now BLOCKED until you inspect the file or run verification."
                                    )
                                };
                                if let Some(h) = opts.hooks {
                                    h.on_warning(&format!(
                                        "High edit churn on \"{target}\" ({edit_count} edits; breaker={:?}).",
                                        eval.breaker_state
                                    ));
                                }
                                tool_output.push_str(&warning);
                            }
                        }

                        // Fast syntax/lint feedback (oxc_parser for JS/TS)
                        let lint_res = CodeVerifier::run_fast_lint(cwd_path, Some(target)).await;
                        if !lint_res.passed {
                            if let Some(err_out) =
                                lint_res.error_output.as_deref().filter(|s| !s.is_empty())
                            {
                                let fails = if let Some(p) = opts.progress.as_deref_mut() {
                                    let f =
                                        *p.fast_lint_failures_per_file.get(target).unwrap_or(&0)
                                            + 1;
                                    p.fast_lint_failures_per_file.insert(target.clone(), f);
                                    f
                                } else {
                                    1
                                };
                                let cmd_name = lint_res.command.as_deref().unwrap_or("lint");
                                if is_cloud || fails <= 2 {
                                    tool_output.push_str(&format!(
                                        "\n\n[AUTOMATED LINTER / TYPECHECK FEEDBACK]:\nYour modification to \"{target}\" introduced compiler/type diagnostics (`{cmd_name}`):\n```\n{err_out}\n```\nPlease inspect the diagnostic above and invoke 'edit_file' to resolve it on your next step."
                                    ));
                                } else {
                                    tool_output.push_str(&format!(
                                        "\n\n[AUTOMATED LINTER CEILING REACHED]:\nRepeated attempts ({fails}) to auto-heal compiler diagnostics in \"{target}\" have failed:\n```\n{err_out}\n```\nDo not attempt further blind edits to this file. Explain the error or formulate an alternative approach."
                                    ));
                                }
                            }
                        } else if let Some(p) = opts.progress.as_deref_mut() {
                            p.fast_lint_failures_per_file.insert(target.clone(), 0);
                        }
                    }

                    if any_changed {
                        if !any_oscillation && !any_breaker_tripped {
                            if let Some(p) = opts.progress.as_deref_mut() {
                                p.single_file_obsession = false;
                                p.obsessed_file_path.clear();
                                p.consecutive_cycle_detections = 0;
                                p.recent_tool_signatures.clear();
                            }
                            match (
                                opts.recovery_controller.as_deref_mut(),
                                opts.stagnation_detector.as_deref_mut(),
                            ) {
                                (Some(rc), Some(sd)) => rc.reset_repetition_on_real_change_with(sd),
                                (Some(rc), None) => rc.reset_repetition_on_real_change(),
                                (None, Some(sd)) => sd.reset_recovery_attempts(),
                                (None, None) => {}
                            }
                            if (is_cloud || max_target_edit_count <= 4)
                                && safety_ceiling < absolute_max_steps
                            {
                                let base_ceil = opts
                                    .profile
                                    .map(|p| p.safety_ceiling)
                                    .unwrap_or(30)
                                    .saturating_mul(2);
                                let next_ceiling = (opts.step_count as u32 + 15)
                                    .min(absolute_max_steps)
                                    .min(base_ceil);
                                safety_ceiling = safety_ceiling.max(next_ceiling);
                            }
                        }
                    } else if tool_name == "edit_file" || tool_name == "write_file" {
                        let p = call
                            .arguments
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        tool_output.push_str(&format!(
                            "\n\n[NO-OP EDIT DETECTED] The operation succeeded but left \"{p}\" unchanged. This is not progress. Do not repeat the same edit/write; inspect the exact target or explain the blocker."
                        ));
                    } else {
                        tool_output.push_str(
                            "\n\n[NO-OP EDIT DETECTED] multi_edit_file succeeded but left all target files unchanged. This is not progress.",
                        );
                    }
                } else if let Some(rc) = opts.recovery_controller.as_deref_mut() {
                    record_recovery_inspection(rc, tool_name, &call.arguments);
                }
            }

            let cmd_opt = call
                .arguments
                .get("command")
                .or_else(|| call.arguments.get("cmd"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let is_verif_cmd = tool_name == "run_command"
                && cmd_opt
                    .as_deref()
                    .is_some_and(|cmd| VERIF_CMD_RE.is_match(cmd));

            if tool_name == "run_command" {
                if let Some(rc) = opts.recovery_controller.as_deref_mut() {
                    if is_verif_cmd {
                        let sig = StagnationDetector::extract_error_signature(&tool_output);
                        rc.record_verification_outcome(&sig, !is_error, None);
                    }
                    rc.record_inspection("run_command", None);
                }
            }

            if let Some(sd) = opts.stagnation_detector.as_deref_mut() {
                let ws_fp = StagnationDetector::compute_workspace_fingerprint(cwd_path);
                let test_outcome = if is_verif_cmd {
                    Some(TestOutcome {
                        passed: !is_error,
                        error_signature: StagnationDetector::extract_error_signature(&tool_output),
                        command: cmd_opt.clone(),
                    })
                } else {
                    None
                };
                let telemetry = opts
                    .usage
                    .map(|u| crate::agent::stagnation::SignalTelemetry {
                        prompt_tokens: Some(u.prompt_tokens),
                        completion_tokens: Some(u.completion_tokens),
                        total_tokens: Some(u.total_tokens),
                        stop_reason: opts.stop_reason.map(str::to_string),
                    });
                sd.record_step(SignalHistoryRecord {
                    turn: opts.step_count,
                    tool_call_id: call_id.clone(),
                    normalized_tool: tool_name.to_string(),
                    normalized_args: StagnationDetector::normalize_arguments(&Value::Object(
                        call.arguments.clone(),
                    )),
                    result_fingerprint: StagnationDetector::fingerprint_result(
                        &tool_output,
                        is_error,
                    ),
                    workspace_fingerprint: ws_fp,
                    is_error,
                    test_outcome,
                    telemetry,
                });

                if tool_name == "run_command" {
                    if let Some(cmd) = cmd_opt.as_deref().map(str::trim) {
                        if VERIF_CMD_RE.is_match(cmd) {
                            if let Some(ce) = opts.context_engine.as_deref_mut() {
                                ce.record_verification_result(
                                    !is_error,
                                    cmd,
                                    if is_error {
                                        Some(tool_output.as_str())
                                    } else {
                                        None
                                    },
                                    Some(if is_error {
                                        JournalVerificationStatus::Failed
                                    } else {
                                        JournalVerificationStatus::Passed
                                    }),
                                );
                            }
                            if let Some(journal) = &self.journal {
                                if let Ok(mut j) = journal.lock() {
                                    let payload = VerificationCompletedPayload {
                                        command: cmd.to_string(),
                                        category: VerificationCategory::Test,
                                        status: if is_error {
                                            JournalVerificationStatus::Failed
                                        } else {
                                            JournalVerificationStatus::Passed
                                        },
                                        passed: !is_error,
                                        summary: if is_error {
                                            tool_output.chars().take(500).collect()
                                        } else {
                                            format!("Command `{cmd}` passed with 0 errors.")
                                        },
                                    };
                                    let _ = j.record_typed_event(
                                        JournalEventType::VerificationCompleted,
                                        &payload,
                                        Some(&call_id),
                                    );
                                }
                            }
                            if !is_error && tool_output.trim().is_empty() {
                                tool_output = format!(
                                    "[Command `{cmd}` exited cleanly with status code 0 and 0 errors. Verification passed. Please formulate your final response to complete the task.]"
                                );
                            }
                        }
                    }
                }
            }

            // Proportional tool output ingestion cap
            let ctx_size = context.num_ctx.unwrap_or(8192);
            let max_ingest = if ctx_size >= 65_536 {
                40_000
            } else if ctx_size >= 32_768 {
                24_000
            } else if ctx_size >= 16_384 {
                14_000
            } else if ctx_size >= 8_192 {
                8_000
            } else {
                4_000
            };
            if tool_output.chars().count() > max_ingest {
                if let Some(ce) = opts.context_engine.as_deref_mut() {
                    if !is_error && (tool_name == "view_file" || tool_name == "batch_read_files") {
                        tool_output = ce.truncate_file_output(&tool_output, max_ingest, tool_name);
                    } else {
                        tool_output = ce.compact_tool_output(&tool_output, max_ingest);
                    }
                }
            }

            let item = ExecutedToolItem {
                call_id: call_id.clone(),
                tool_name: tool_name.to_string(),
                arguments: call.arguments.clone(),
                output: tool_output.clone(),
                is_error,
                durable_result: Some(durable),
            };
            if let Some(h) = opts.hooks {
                h.on_after_tool(&item);
            }
            tool_messages.push(tool_chat_message(tool_name, &call_id, &tool_output));
            results.push(item);
            i += 1;
        }

        if self.state == TurnState::ExecutingBatch {
            self.state = TurnState::Completed;
        }

        TurnBatchExecutionOutcome {
            tool_messages,
            results,
            should_terminate_turn,
            has_modified_code,
            read_step_count,
            safety_ceiling,
            successful_tool_calls,
            failed_tool_calls,
            tool_calls_count,
            executed_in_parallel: false,
        }
    }
}

fn malformed_generation(
    raw_content: String,
    reasoning_content: Option<String>,
    stop_reason: Option<String>,
    usage: Option<ProviderUsage>,
    inv: InvalidToolArguments,
) -> NormalizedGeneration {
    NormalizedGeneration {
        outcome_type: GenerationOutcomeType::MalformedToolCall,
        raw_content,
        cleaned_text: String::new(),
        reasoning_content,
        tool_calls: None,
        error_message: Some(inv.message),
        stop_reason,
        usage,
        invalid_arguments_reason: Some(inv.reason),
    }
}

fn record_recovery_inspection(
    rc: &mut RecoveryController,
    tool_name: &str,
    args: &Map<String, Value>,
) {
    if tool_name == "batch_read_files" {
        if let Some(paths) = args.get("paths").and_then(Value::as_array) {
            for p in paths.iter().filter_map(Value::as_str) {
                rc.record_inspection("view_file", Some(p));
            }
        }
    } else {
        let p = args.get("path").and_then(Value::as_str);
        rc.record_inspection(tool_name, p);
    }
}

fn tool_chat_message(tool_name: &str, call_id: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: MessageRole::Tool,
        content: content.to_string(),
        images: None,
        name: Some(tool_name.to_string()),
        tool_call_id: Some(call_id.to_string()),
        tool_calls: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::types::{ProviderToolCall, ProviderToolCallFunction};
    use crate::tools::index::canonical_tool_schemas;
    use serde_json::json;

    #[test]
    fn normalizes_native_fallback_glued_and_truncated_responses() {
        let tools = canonical_tool_schemas();

        // 1. Clean text final
        let txt = ChatProviderResponse {
            content: "All done!".to_string(),
            reasoning_content: None,
            tool_calls: None,
            stop_reason: Some("stop".to_string()),
            usage: None,
        };
        let norm = TurnExecutor::normalize_response(Some(&txt), None, &tools);
        assert_eq!(norm.outcome_type, GenerationOutcomeType::TextFinal);
        assert_eq!(norm.cleaned_text, "All done!");

        // 2. Rescued XML tool call
        let xml = ChatProviderResponse {
            content: r#"Checking file <tool_call>{"name":"view_file","arguments":{"path":"src/lib.rs"}}</tool_call>"#.to_string(),
            reasoning_content: None,
            tool_calls: None,
            stop_reason: Some("stop".to_string()),
            usage: None,
        };
        let norm_xml = TurnExecutor::normalize_response(Some(&xml), None, &tools);
        assert_eq!(norm_xml.outcome_type, GenerationOutcomeType::ToolCalls);
        let calls = norm_xml.tool_calls.expect("rescued calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "view_file");
        assert_eq!(calls[0].arguments["path"], "src/lib.rs");

        // 3. Glued JSON tool calls
        let glued = ChatProviderResponse {
            content: r#"{"name":"list_dir","arguments":{"path":"."}}{"name":"view_file","arguments":{"path":"README.md"}}"#.to_string(),
            reasoning_content: None,
            tool_calls: None,
            stop_reason: Some("stop".to_string()),
            usage: None,
        };
        let norm_glued = TurnExecutor::normalize_response(Some(&glued), None, &tools);
        assert_eq!(norm_glued.outcome_type, GenerationOutcomeType::ToolCalls);
        assert_eq!(norm_glued.tool_calls.expect("glued calls").len(), 2);

        // 4. Fail-closed native tool call on finish_reason == "length"
        let mut args = Map::new();
        args.insert("path".to_string(), json!("a.rs"));
        let trunc_native = ChatProviderResponse {
            content: String::new(),
            reasoning_content: None,
            tool_calls: Some(vec![ProviderToolCall {
                id: Some("c1".to_string()),
                call_type: Some("function".to_string()),
                function: ProviderToolCallFunction {
                    name: "write_file".to_string(),
                    arguments: args,
                },
                thought_signature: None,
                thought_signature_snake: None,
            }]),
            stop_reason: Some("length".to_string()),
            usage: None,
        };
        let norm_trunc = TurnExecutor::normalize_response(Some(&trunc_native), None, &tools);
        assert_eq!(
            norm_trunc.outcome_type,
            GenerationOutcomeType::MalformedToolCall
        );
        assert_eq!(
            norm_trunc.invalid_arguments_reason.as_deref(),
            Some("truncated_length")
        );

        // 5. Fail-closed fallback tool call on finish_reason == "length"
        let trunc_xml = ChatProviderResponse {
            content: r#"<tool_call>{"name":"write_file","arguments":{"path":"a.rs","content":"x"#
                .to_string(),
            reasoning_content: None,
            tool_calls: None,
            stop_reason: Some("length".to_string()),
            usage: None,
        };
        let norm_trunc_xml = TurnExecutor::normalize_response(Some(&trunc_xml), None, &tools);
        assert_eq!(
            norm_trunc_xml.outcome_type,
            GenerationOutcomeType::MalformedToolCall
        );

        // 6. Empty response preserves reasoning_content for thinking-budget recovery
        let empty_think = ChatProviderResponse {
            content: String::new(),
            reasoning_content: Some("Let me analyze...".to_string()),
            tool_calls: None,
            stop_reason: Some("length".to_string()),
            usage: None,
        };
        let norm_empty = TurnExecutor::normalize_response(Some(&empty_think), None, &tools);
        assert_eq!(
            norm_empty.outcome_type,
            GenerationOutcomeType::EmptyResponse
        );
        assert_eq!(
            norm_empty.reasoning_content.as_deref(),
            Some("Let me analyze...")
        );
    }

    #[test]
    fn classifies_retryable_vs_fatal_errors() {
        let tools = canonical_tool_schemas();
        let retry = TurnExecutor::normalize_response(
            None,
            Some(&ProviderError::Transport("ECONNRESET".to_string())),
            &tools,
        );
        assert_eq!(
            retry.outcome_type,
            GenerationOutcomeType::ProviderErrorRetryable
        );

        let cancel =
            TurnExecutor::normalize_response(None, Some(&ProviderError::Cancelled), &tools);
        assert_eq!(
            cancel.outcome_type,
            GenerationOutcomeType::ProviderErrorFatal
        );
    }

    #[tokio::test]
    async fn parallel_read_breaker_and_validation_breaker_and_verif_cmd_gate_and_ceiling_monotonic()
    {
        let tmp =
            std::env::temp_dir().join(format!("locode-te-regressions-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        let f = tmp.join("a.txt");
        fs::write(&f, "hello\n").expect("write");

        let ctx = AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: tmp.to_string_lossy().into_owned(),
            auto_approve: true,
            allow_test_edits: None,
            model: "mock".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: Some(crate::types::ProviderType::Ollama),
            api_base: None,
            api_key: None,
            num_ctx: None,
            interactive: Some(false),
            trust_project_mcp: None,
            hardware_profile: None,
            architect_model: None,
            mode: None,
            llama_config: None,
            stagnation_thresholds: None,
            max_output_tokens: None,
            reasoning_budget: None,
            command_timeout_ms: None,
        };
        let registry = Arc::new(Mutex::new(crate::tools::index::ToolRegistry::new()));
        let dispatcher = Arc::new(ToolDispatcher::new(&tmp, None, None, None));
        let mut exec = TurnExecutor::new(dispatcher, registry, None, None);

        // 1. Parallel all_read_only batch trips consecutive_tool_failures breaker
        let missing_calls: Vec<NormalizedToolCallItem> = (0..6)
            .map(|i| {
                let mut args = Map::new();
                args.insert("path".to_string(), json!(format!("missing_{i}.txt")));
                NormalizedToolCallItem {
                    id: format!("r{i}"),
                    call_type: "function".to_string(),
                    name: "view_file".to_string(),
                    arguments: args,
                    thought_signature: None,
                    thought_signature_snake: None,
                }
            })
            .collect();
        let mut progress = TurnBatchProgressTracker::default();
        let out_parallel = exec
            .execute_turn_batch(
                &missing_calls,
                &ctx,
                &mut TurnBatchExecutionOptions {
                    profile: None,
                    progress: Some(&mut progress),
                    step_count: 1,
                    user_input: "read files",
                    has_modified_code: false,
                    read_step_count: 0,
                    safety_ceiling: 30,
                    cancel: None,
                    usage: None,
                    stop_reason: None,
                    allow_parallel_tools: Some(true),
                    auto_approve: Some(true),
                    allow_network: None,
                    checkpoint_manager: None,
                    stagnation_detector: None,
                    recovery_controller: None,
                    context_engine: None,
                    hooks: None,
                },
            )
            .await;
        assert!(out_parallel.executed_in_parallel);
        assert!(
            out_parallel.should_terminate_turn,
            "parallel read failures must trip breaker"
        );
        assert!(progress.consecutive_tool_failures >= 5);

        // 2. ValidationFailed trips breaker and cancels remaining calls
        let invalid_calls: Vec<NormalizedToolCallItem> = (0..6)
            .map(|i| NormalizedToolCallItem {
                id: format!("v{i}"),
                call_type: "function".to_string(),
                name: "view_file".to_string(),
                arguments: Map::new(), // missing required `path`
                thought_signature: None,
                thought_signature_snake: None,
            })
            .collect();
        let mut progress2 = TurnBatchProgressTracker::default();
        let out_val = exec
            .execute_turn_batch(
                &invalid_calls,
                &ctx,
                &mut TurnBatchExecutionOptions {
                    profile: None,
                    progress: Some(&mut progress2),
                    step_count: 1,
                    user_input: "read files",
                    has_modified_code: false,
                    read_step_count: 0,
                    safety_ceiling: 30,
                    cancel: None,
                    usage: None,
                    stop_reason: None,
                    allow_parallel_tools: Some(false),
                    auto_approve: Some(true),
                    allow_network: None,
                    checkpoint_manager: None,
                    stagnation_detector: None,
                    recovery_controller: None,
                    context_engine: None,
                    hooks: None,
                },
            )
            .await;
        assert!(
            out_val.should_terminate_turn,
            "ValidationFailed must trip breaker"
        );
        assert_eq!(out_val.results.len(), 6);
        assert!(out_val.results[5].output.contains("[CANCELLED]"));

        // 3. Non-verification command (ls/echo) does not record verification outcome or test_outcome
        let mut rc = RecoveryController::new(Default::default(), 5);
        let mut sd = StagnationDetector::new(Default::default());
        let mut cmd_args = Map::new();
        cmd_args.insert(
            "command".to_string(),
            json!(if cfg!(windows) { "echo hi" } else { "ls" }),
        );
        let cmd_call = vec![NormalizedToolCallItem {
            id: "c_ls".to_string(),
            call_type: "function".to_string(),
            name: "run_command".to_string(),
            arguments: cmd_args,
            thought_signature: None,
            thought_signature_snake: None,
        }];
        let _ = exec
            .execute_turn_batch(
                &cmd_call,
                &ctx,
                &mut TurnBatchExecutionOptions {
                    profile: None,
                    progress: None,
                    step_count: 1,
                    user_input: "list files",
                    has_modified_code: false,
                    read_step_count: 0,
                    safety_ceiling: 30,
                    cancel: None,
                    usage: None,
                    stop_reason: None,
                    allow_parallel_tools: Some(false),
                    auto_approve: Some(true),
                    allow_network: None,
                    checkpoint_manager: None,
                    stagnation_detector: Some(&mut sd),
                    recovery_controller: Some(&mut rc),
                    context_engine: None,
                    hooks: None,
                },
            )
            .await;
        assert!(
            sd.history().iter().all(|rec| rec.test_outcome.is_none()),
            "non-verification command must not populate test_outcome"
        );

        // 4. safety_ceiling never shrinks on edit
        let mut edit_args = Map::new();
        edit_args.insert("path".to_string(), json!("a.txt"));
        edit_args.insert("target_content".to_string(), json!("hello"));
        edit_args.insert("replacement_content".to_string(), json!("world"));
        let edit_call = vec![NormalizedToolCallItem {
            id: "e1".to_string(),
            call_type: "function".to_string(),
            name: "edit_file".to_string(),
            arguments: edit_args,
            thought_signature: None,
            thought_signature_snake: None,
        }];
        let out_edit = exec
            .execute_turn_batch(
                &edit_call,
                &ctx,
                &mut TurnBatchExecutionOptions {
                    profile: None,
                    progress: None,
                    step_count: 1,
                    user_input: "update a.txt",
                    has_modified_code: false,
                    read_step_count: 0,
                    safety_ceiling: 30,
                    cancel: None,
                    usage: None,
                    stop_reason: None,
                    allow_parallel_tools: Some(false),
                    auto_approve: Some(true),
                    allow_network: None,
                    checkpoint_manager: None,
                    stagnation_detector: None,
                    recovery_controller: None,
                    context_engine: None,
                    hooks: None,
                },
            )
            .await;
        assert!(
            out_edit.safety_ceiling >= 30,
            "safety_ceiling must never shrink from 30, got {}",
            out_edit.safety_ceiling
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn read_only_shell_probes_advance_read_step_count_and_trigger_action_gate() {
        let tmp = std::env::temp_dir().join(format!(
            "locode_passive_shell_gate_{}_{}",
            std::process::id(),
            next_call_id(0)
        ));
        fs::create_dir_all(&tmp).expect("mkdir");
        fs::write(tmp.join("a.txt"), "hello").expect("write");
        let ctx = AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: tmp.to_string_lossy().into_owned(),
            auto_approve: true,
            allow_test_edits: None,
            model: "test".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: Some(crate::types::ProviderType::Llamacpp),
            api_base: None,
            api_key: None,
            num_ctx: None,
            interactive: Some(false),
            trust_project_mcp: None,
            hardware_profile: None,
            architect_model: None,
            mode: None,
            llama_config: None,
            stagnation_thresholds: None,
            max_output_tokens: None,
            reasoning_budget: None,
            command_timeout_ms: None,
        };
        let registry = Arc::new(Mutex::new(crate::tools::index::ToolRegistry::new()));
        let dispatcher = Arc::new(ToolDispatcher::new(&tmp, None, None, None));
        let mut exec = TurnExecutor::new(dispatcher, registry, None, None);
        let mut profile = crate::runtime::profiles::local_conservative_profile();
        profile.max_exploration_reads = 2;

        // 1. Read-only shell probe increments read_step_count.
        let mut ls_args = Map::new();
        ls_args.insert("command".to_string(), json!("ls"));
        let ls_call = vec![NormalizedToolCallItem {
            id: "ls1".to_string(),
            call_type: "function".to_string(),
            name: "run_command".to_string(),
            arguments: ls_args,
            thought_signature: None,
            thought_signature_snake: None,
        }];
        let out1 = exec
            .execute_turn_batch(
                &ls_call,
                &ctx,
                &mut TurnBatchExecutionOptions {
                    profile: Some(&profile),
                    progress: None,
                    step_count: 1,
                    user_input: "build a hello world app",
                    has_modified_code: false,
                    read_step_count: 0,
                    safety_ceiling: 30,
                    cancel: None,
                    usage: None,
                    stop_reason: None,
                    allow_parallel_tools: Some(false),
                    auto_approve: Some(true),
                    allow_network: None,
                    checkpoint_manager: None,
                    stagnation_detector: None,
                    recovery_controller: None,
                    context_engine: None,
                    hooks: None,
                },
            )
            .await;
        assert_eq!(out1.read_step_count, 1, "read-only shell probe must count");

        // 2. Non-read-only command does NOT increment read_step_count.
        let mut mut_args = Map::new();
        mut_args.insert("command".to_string(), json!("echo hi > b.txt"));
        let mut_call = vec![NormalizedToolCallItem {
            id: "m1".to_string(),
            call_type: "function".to_string(),
            name: "run_command".to_string(),
            arguments: mut_args,
            thought_signature: None,
            thought_signature_snake: None,
        }];
        let out_mut = exec
            .execute_turn_batch(
                &mut_call,
                &ctx,
                &mut TurnBatchExecutionOptions {
                    profile: Some(&profile),
                    progress: None,
                    step_count: 2,
                    user_input: "build a hello world app",
                    has_modified_code: false,
                    read_step_count: out1.read_step_count,
                    safety_ceiling: 30,
                    cancel: None,
                    usage: None,
                    stop_reason: None,
                    allow_parallel_tools: Some(false),
                    auto_approve: Some(true),
                    allow_network: None,
                    checkpoint_manager: None,
                    stagnation_detector: None,
                    recovery_controller: None,
                    context_engine: None,
                    hooks: None,
                },
            )
            .await;
        assert_eq!(
            out_mut.read_step_count, 1,
            "mutating shell command must not count as passive read"
        );

        // 3. Once read_step_count reaches max_exploration_reads, another read-only probe is blocked.
        let out2 = exec
            .execute_turn_batch(
                &ls_call,
                &ctx,
                &mut TurnBatchExecutionOptions {
                    profile: Some(&profile),
                    progress: None,
                    step_count: 3,
                    user_input: "build a hello world app",
                    has_modified_code: false,
                    read_step_count: 2,
                    safety_ceiling: 30,
                    cancel: None,
                    usage: None,
                    stop_reason: None,
                    allow_parallel_tools: Some(false),
                    auto_approve: Some(true),
                    allow_network: None,
                    checkpoint_manager: None,
                    stagnation_detector: None,
                    recovery_controller: None,
                    context_engine: None,
                    hooks: None,
                },
            )
            .await;
        assert!(
            out2.results[0].is_error
                && out2.results[0]
                    .output
                    .contains("[EXECUTION BLOCKED - ACTION REQUIRED]"),
            "expected action gate to block read-only shell probe, got: {}",
            out2.results[0].output
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}

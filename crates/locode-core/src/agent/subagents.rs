//! Isolated Subagent types and execution runner.
//!
//! Faithful port of `src/agent/subagents/types.ts` (`FP-S14`) and
//! `src/agent/subagents/runner.ts` (`FP-S15`), featuring:
//! - Role-scoped read-only enforcement (`explorer`, `architect`, `verifier`).
//! - Trait-based tool execution decoupled from concrete tool implementations.
//! - Strict inheritance of the parent's `auto_approve` policy and approval handler,
//!   **failing closed** whenever approval is required and unavailable.
//! - Isolated ephemeral [`ContextEngine`] and optional token/step budgets.
//! - Secret redaction and bounded output summaries so subagents cannot blow up
//!   the parent conversation context.

use crate::agent::context::ContextEngine;
use crate::engine::permission_engine::{PermissionEngine, PermissionPolicy};
use crate::engine::schema_validator::ToolSchemaValidator;
use crate::engine::types::ToolDispatchOptions;
use crate::providers::types::{LlmProvider, ProviderToolCall};
use crate::secret_redactor::redact_secrets;
use crate::tool_parser::extract_tool_calls_with_tools;
use crate::types::{
    AgentContext, ChatMessage, MessageRole, ToolCall, ToolCallArguments, ToolCallFunction,
    ToolDefinitionSchema,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, LazyLock};
use std::time::Instant;

/// Boxed future returned by subagent traits (no extra `async-trait` dep).
pub type SubagentFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

const DEFAULT_MAX_STEPS: usize = 5;
const MAX_ALLOWED_STEPS: usize = 10;
const DEFAULT_SUBAGENT_CONTEXT_TOKENS: usize = 32_768;
const DEFAULT_MAX_SUMMARY_CHARS: usize = 4_000;
const DEFAULT_MAX_TOOL_OUTPUT_CHARS: usize = 8_000;

static FINDINGS_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)findings|discovered|root cause").expect("regex"));
static ACTIONS_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)actions|suggested|surgical fix|next steps").expect("regex"));
static NUMBERED_BULLET_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\d+\.").expect("regex"));

// --- Role definitions (`FP-S14`) ---

pub const EXPLORER_ALLOWED_TOOLS: &[&str] = &[
    "view_file",
    "batch_read_files",
    "list_dir",
    "search_code",
    "fetch_web",
    "search_web",
];
pub const ARCHITECT_ALLOWED_TOOLS: &[&str] =
    &["view_file", "batch_read_files", "search_code", "list_dir"];
pub const VERIFIER_ALLOWED_TOOLS: &[&str] = &["run_command", "view_file"];

pub const EXPLORER_SYSTEM_PROMPT: &str = "You are an elite Explorer Subagent in Locode.
Your sole mission is to rapidly explore the repository, inspect file contents, search for code patterns, and discover relevant context.
You have strictly READ-ONLY tools. You CANNOT edit files, write files, or run dangerous terminal commands.
When your exploration is complete, summarize your findings clearly with:
- DISCOVERED FILES: Relevant files found
- KEY FINDINGS: Key insights, structures, or definitions discovered
- SUGGESTED ACTIONS: Next steps for the main agent";

pub const ARCHITECT_SYSTEM_PROMPT: &str = "You are an authoritative Senior Systems Architect Subagent in Locode.
Your mission is to perform deep cross-file diagnosis on verification failures or complex architectural tasks.
You have READ-ONLY tools to inspect files and search code. You CANNOT edit files directly.
Conclude with:
- ROOT CAUSE: Precise reason for the issue or failure
- AFFECTED CONTRACTS: Specific files, functions, and interfaces
- SURGICAL FIX DIRECTIVE: Exact instructions on what to edit";

pub const VERIFIER_SYSTEM_PROMPT: &str = "You are a rigorous Quality Verifier Subagent in Locode.
Your mission is to run automated verification, tests, or linters, inspect the output, and determine if code changes are valid.
You have tools to run commands and view files. You CANNOT edit code.
Conclude with:
- STATUS: PASSED or FAILED
- FAILING TESTS / ERRORS: Exact error lines and file locations
- VERIFICATION SUMMARY: Brief concise summary of test results";

/// Subagent role matching TS `SubagentRole`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubagentRole {
    Explorer,
    Architect,
    Verifier,
}

impl SubagentRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Explorer => "explorer",
            Self::Architect => "architect",
            Self::Verifier => "verifier",
        }
    }

    pub const fn is_read_only(self) -> bool {
        matches!(self, Self::Explorer | Self::Architect)
    }

    pub const fn allowed_tools(self) -> &'static [&'static str] {
        match self {
            Self::Explorer => EXPLORER_ALLOWED_TOOLS,
            Self::Architect => ARCHITECT_ALLOWED_TOOLS,
            Self::Verifier => VERIFIER_ALLOWED_TOOLS,
        }
    }

    pub const fn system_prompt(self) -> &'static str {
        match self {
            Self::Explorer => EXPLORER_SYSTEM_PROMPT,
            Self::Architect => ARCHITECT_SYSTEM_PROMPT,
            Self::Verifier => VERIFIER_SYSTEM_PROMPT,
        }
    }
}

// --- Traits ---

/// Interactive approval callback inherited from the parent session.
pub trait ApprovalHandler: Send + Sync {
    fn confirm_approval<'a>(
        &'a self,
        tool_name: &'a str,
        args: &'a Map<String, Value>,
        reason: &'a str,
    ) -> SubagentFuture<'a, bool>;
}

/// Tool schema metadata exposed to [`SubagentRunner`].
#[derive(Debug, Clone)]
pub struct SubagentToolSpec {
    pub schema: ToolDefinitionSchema,
    pub needs_approval: bool,
}

/// Tool execution boundary decoupled from concrete tool registries.
pub trait SubagentToolExecutor: Send + Sync {
    fn available_tools(&self) -> Vec<ToolDefinitionSchema>;
    fn get_tool(&self, name: &str) -> Option<SubagentToolSpec>;
    fn execute<'a>(
        &'a self,
        tool_name: &'a str,
        args: &'a Map<String, Value>,
        context: &'a AgentContext,
        call_id: &'a str,
    ) -> SubagentFuture<'a, Result<String, String>>;
}

/// Optional lifecycle event sink (e.g. forwarding `subagent_spawned` / `subagent_completed`).
pub trait SubagentEventSink: Send + Sync {
    fn on_event<'a>(&'a self, event_name: &'a str, payload: Value) -> SubagentFuture<'a, ()>;
}

// --- Session config & outcome ---

/// Configuration for a single isolated subagent invocation (`FP-S14`).
#[derive(Clone)]
pub struct SubagentSessionConfig {
    pub role: SubagentRole,
    pub objective: String,
    pub context: AgentContext,
    /// Overrides `context.auto_approve` when `Some`. Defaults to inheriting parent
    /// `context.auto_approve` (never hardcoded `true`).
    pub auto_approve: Option<bool>,
    /// Parent approval callback. When `effective_auto_approve` is `false` and a tool
    /// requires approval, absence of this handler causes execution to **fail closed**.
    pub approval_handler: Option<Arc<dyn ApprovalHandler>>,
    /// Maximum tool-execution turns (clamped to `1..=10`, default `5`).
    pub max_steps: Option<usize>,
    /// Isolated ephemeral context window budget in tokens (default `32_768`).
    pub max_context_tokens: Option<usize>,
    /// Optional hard cap on cumulative tokens consumed by this subagent.
    pub max_tokens_budget: Option<u64>,
    /// Bounded output summary cap in characters (default `4_000`).
    pub max_summary_chars: Option<usize>,
    /// Bounded per-tool-output cap stored inside the ephemeral context (default `8_000`).
    pub max_tool_output_chars: Option<usize>,
    pub allowed_tools: Option<Vec<String>>,
    pub initial_context: Option<String>,
    pub parent_session_id: Option<String>,
    pub event_sink: Option<Arc<dyn SubagentEventSink>>,
}

/// Structured outcome returned to the parent agent (`FP-S14`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubagentOutcome {
    pub role: SubagentRole,
    pub success: bool,
    pub summary: String,
    pub findings: Vec<String>,
    pub suggested_actions: Vec<String>,
    pub steps_used: usize,
    pub total_tokens_used: u64,
    pub duration_ms: u64,
    pub inspected_files: Vec<String>,
    pub approval_denials: usize,
}

/// Isolated subagent execution engine (`FP-S15`).
pub struct SubagentRunner;

impl SubagentRunner {
    /// Spawns and executes an isolated subagent with ephemeral context, role-scoped
    /// tool allowlists, fail-closed parent approval inheritance, and bounded summaries.
    pub async fn run(
        config: SubagentSessionConfig,
        provider: &dyn LlmProvider,
        executor: &dyn SubagentToolExecutor,
    ) -> SubagentOutcome {
        let start = Instant::now();
        let role = config.role;
        let max_steps = config
            .max_steps
            .unwrap_or(DEFAULT_MAX_STEPS)
            .clamp(1, MAX_ALLOWED_STEPS);
        let max_context_tokens = config
            .max_context_tokens
            .unwrap_or(DEFAULT_SUBAGENT_CONTEXT_TOKENS)
            .max(500);
        let max_summary_chars = config
            .max_summary_chars
            .unwrap_or(DEFAULT_MAX_SUMMARY_CHARS)
            .max(64);
        let max_tool_output_chars = config
            .max_tool_output_chars
            .unwrap_or(DEFAULT_MAX_TOOL_OUTPUT_CHARS)
            .max(256);

        let allowed_tools: Vec<String> = config.allowed_tools.unwrap_or_else(|| {
            role.allowed_tools()
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        });
        let allowed_set: HashSet<String> = allowed_tools
            .iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .collect();

        // Isolated ephemeral context engine
        let mut ephemeral_context = ContextEngine::new(max_context_tokens, &config.context.cwd);
        ephemeral_context.set_objective(config.objective.clone());

        // Strict fail-closed parent approval policy inheritance
        let is_read_only = role.is_read_only();
        let effective_auto_approve = config.auto_approve.unwrap_or(config.context.auto_approve);
        let approval_available =
            config.approval_handler.is_some() && config.context.interactive != Some(false);
        let allow_network = config
            .context
            .provider
            .map(|p| !p.is_cloud())
            .unwrap_or(true);

        let mut effective_context = config.context.clone();
        effective_context.auto_approve = effective_auto_approve;
        if !approval_available {
            effective_context.interactive = Some(false);
        }

        let permission_engine = PermissionEngine::new(PermissionPolicy {
            read_only: Some(is_read_only),
            allow_network: Some(allow_network),
            auto_approve: Some(effective_auto_approve),
            ..Default::default()
        });

        let dispatch_opts = ToolDispatchOptions {
            auto_approve: Some(effective_auto_approve),
            allow_network: Some(allow_network),
            approval_available: Some(approval_available),
            interactive: Some(approval_available),
            ..Default::default()
        };

        if let Some(sink) = &config.event_sink {
            sink.on_event(
                "subagent_spawned",
                json!({
                    "role": role.as_str(),
                    "objective": config.objective,
                    "maxSteps": max_steps,
                    "allowedTools": allowed_tools,
                    "readOnly": is_read_only,
                    "autoApprove": effective_auto_approve,
                    "approvalAvailable": approval_available,
                    "parentSessionId": config.parent_session_id,
                }),
            )
            .await;
        }

        let initial_user_prompt = match config.initial_context.as_deref() {
            Some(ctx) if !ctx.is_empty() => format!("{}\n\nCONTEXT:\n{ctx}", config.objective),
            _ => config.objective.clone(),
        };

        let mut subagent_messages = vec![
            ChatMessage {
                role: MessageRole::System,
                content: role.system_prompt().to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::User,
                content: initial_user_prompt,
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];

        let role_tools: Vec<ToolDefinitionSchema> = executor
            .available_tools()
            .into_iter()
            .filter(|t| allowed_set.contains(&t.name.trim().to_ascii_lowercase()))
            .collect();

        let mut inspected_files = BTreeSet::new();
        let mut step_count = 0usize;
        let mut total_tokens = 0u64;
        let mut approval_denials = 0usize;
        let mut final_summary = String::new();
        let mut had_provider_error = false;

        while step_count < max_steps {
            if let Some(budget) = config.max_tokens_budget {
                if total_tokens >= budget {
                    break;
                }
            }

            // Keep ephemeral context inside its isolated token budget before each call
            let tool_overhead = ephemeral_context.estimate_tools_tokens(&role_tools);
            if ephemeral_context.should_compact(&subagent_messages, tool_overhead) {
                subagent_messages = ephemeral_context.compact_messages(&subagent_messages, None);
            }

            step_count += 1;

            let response = match provider
                .chat(&subagent_messages, &role_tools, None, None)
                .await
            {
                Ok(resp) => resp,
                Err(err) => {
                    had_provider_error = true;
                    final_summary = format!("Subagent chat execution error: {err}");
                    break;
                }
            };

            if let Some(usage) = &response.usage {
                total_tokens = total_tokens.saturating_add(usage.total_tokens);
            }

            let raw_content = response.content.as_str();
            let mut cleaned_text = raw_content.to_string();
            let tool_calls: Vec<ToolCall> = if let Some(native) = response.tool_calls {
                if !native.is_empty() {
                    native
                        .into_iter()
                        .enumerate()
                        .map(|(idx, tc)| provider_tc_to_chat_tc(tc, idx))
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

            let tool_calls = if tool_calls.is_empty() {
                let allowed_refs: Vec<&str> = allowed_tools.iter().map(String::as_str).collect();
                let parsed = extract_tool_calls_with_tools(raw_content, &allowed_refs);
                if parsed.has_tool_calls && !parsed.tool_calls.is_empty() {
                    cleaned_text = parsed.cleaned_text;
                    parsed
                        .tool_calls
                        .into_iter()
                        .map(|nc| ToolCall {
                            id: Some(nc.id),
                            call_type: Some(nc.call_type),
                            function: ToolCallFunction {
                                name: nc.function.name,
                                arguments: ToolCallArguments::Value(Value::Object(
                                    nc.function.arguments,
                                )),
                            },
                        })
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                tool_calls
            };

            if tool_calls.is_empty() {
                final_summary = raw_content.trim().to_string();
                subagent_messages.push(ChatMessage {
                    role: MessageRole::Assistant,
                    content: response.content,
                    images: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });
                break;
            }

            subagent_messages.push(ChatMessage {
                role: MessageRole::Assistant,
                content: cleaned_text,
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: Some(tool_calls.clone()),
            });

            let mut batch_failed = false;
            for (idx, call) in tool_calls.iter().enumerate() {
                let tool_name = call.function.name.as_str();
                let normalized_name = tool_name.trim().to_ascii_lowercase();
                let call_id = call
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("subagent_call_{step_count}_{idx}"));

                if batch_failed {
                    subagent_messages.push(tool_reply(
                        tool_name,
                        &call_id,
                        "[Skipped due to preceding tool error in batch]",
                    ));
                    continue;
                }

                if !allowed_set.contains(&normalized_name) {
                    subagent_messages.push(tool_reply(
                        tool_name,
                        &call_id,
                        &format!(
                            "Error: Tool '{tool_name}' is prohibited for {} subagent. Allowed tools: {}",
                            role.as_str(),
                            allowed_tools.join(", ")
                        ),
                    ));
                    batch_failed = true;
                    continue;
                }

                let tool_spec = executor
                    .get_tool(tool_name)
                    .or_else(|| executor.get_tool(&normalized_name));
                let Some(tool_spec) = tool_spec else {
                    subagent_messages.push(tool_reply(
                        tool_name,
                        &call_id,
                        &format!("Error: Unknown tool '{tool_name}'"),
                    ));
                    batch_failed = true;
                    continue;
                };

                let args_map = parse_args_map(&call.function.arguments);
                let args_value = Value::Object(args_map.clone());

                // 1. Validate schema
                let validation = ToolSchemaValidator::validate(&tool_spec.schema, &args_value);
                if !validation.valid {
                    subagent_messages.push(tool_reply(
                        tool_name,
                        &call_id,
                        &format!(
                            "Error: Schema validation failed for '{tool_name}': {}",
                            validation.errors.join("; ")
                        ),
                    ));
                    batch_failed = true;
                    continue;
                }

                // 2. Evaluate permissions (strictly fail-closed when approval unavailable)
                let eval = permission_engine.evaluate(
                    tool_name,
                    tool_spec.needs_approval,
                    &args_map,
                    &effective_context,
                    Some(&dispatch_opts),
                );
                if !eval.allowed {
                    approval_denials += 1;
                    let reason = eval
                        .reason
                        .unwrap_or_else(|| "Permission denied.".to_string());
                    subagent_messages.push(tool_reply(tool_name, &call_id, &reason));
                    batch_failed = true;
                    continue;
                }

                // 3. If explicit prompt required, invoke inherited handler (fail closed if missing/denied)
                if eval.requires_prompt == Some(true) {
                    let reason = eval
                        .reason
                        .as_deref()
                        .unwrap_or("Tool requires explicit approval.");
                    let approved = match &config.approval_handler {
                        Some(handler) if approval_available => {
                            handler.confirm_approval(tool_name, &args_map, reason).await
                        }
                        _ => false,
                    };
                    if !approved {
                        approval_denials += 1;
                        let msg = if approval_available {
                            format!("Permission Denied: User rejected tool '{tool_name}'.")
                        } else {
                            format!(
                                "Permission Denied: Tool '{tool_name}' requires approval, but no approval handler is available (fail-closed)."
                            )
                        };
                        subagent_messages.push(tool_reply(tool_name, &call_id, &msg));
                        batch_failed = true;
                        continue;
                    }
                }

                // 4. Execute tool
                match executor
                    .execute(tool_name, &args_map, &effective_context, &call_id)
                    .await
                {
                    Ok(raw_output) => {
                        let redacted = redact_secrets(&raw_output);
                        let bounded = if redacted.chars().count() > max_tool_output_chars {
                            ephemeral_context.truncate_file_output(
                                &redacted,
                                max_tool_output_chars,
                                tool_name,
                            )
                        } else {
                            redacted
                        };
                        subagent_messages.push(tool_reply(tool_name, &call_id, &bounded));

                        if matches!(normalized_name.as_str(), "view_file" | "batch_read_files") {
                            if let Some(p) = args_map.get("path").and_then(Value::as_str) {
                                if !p.is_empty() {
                                    inspected_files.insert(p.to_string());
                                }
                            }
                            if let Some(arr) = args_map.get("paths").and_then(Value::as_array) {
                                for item in arr {
                                    if let Some(p) = item.as_str() {
                                        if !p.is_empty() {
                                            inspected_files.insert(p.to_string());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(err_output) => {
                        let redacted = redact_secrets(&err_output);
                        let bounded = truncate_bounded_utf8(&redacted, max_tool_output_chars);
                        subagent_messages.push(tool_reply(tool_name, &call_id, &bounded));
                        batch_failed = true;
                    }
                }
            }
        }

        // Force tool-free synthesis when step/token budget exhausted before final text
        if final_summary.trim().is_empty() && !had_provider_error {
            subagent_messages.push(ChatMessage {
                role: MessageRole::User,
                content: "You have reached the maximum tool step limit. Synthesize all findings, file paths, and conclusions from the tool outputs above into a concise final report. Do not invoke any tools.".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            });
            if let Ok(synth) = provider.chat(&subagent_messages, &[], None, None).await {
                if let Some(usage) = &synth.usage {
                    total_tokens = total_tokens.saturating_add(usage.total_tokens);
                }
                final_summary = synth.content.trim().to_string();
            }
        }

        // Deterministic fallback summary if synthesis returned empty
        if final_summary.trim().is_empty() {
            let tool_outputs: Vec<String> = subagent_messages
                .iter()
                .filter(|m| {
                    m.role == MessageRole::Tool
                        && !m.content.is_empty()
                        && !m.content.starts_with("[Skipped")
                })
                .map(|m| truncate_chars(&m.content, 150).replace('\n', " "))
                .filter(|s| !s.is_empty())
                .collect();

            if !tool_outputs.is_empty() {
                let files_desc = if inspected_files.is_empty() {
                    "workspace files".to_string()
                } else {
                    inspected_files
                        .iter()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let bullets = tool_outputs
                    .iter()
                    .map(|o| format!("- {o}"))
                    .collect::<Vec<_>>()
                    .join("\n");
                final_summary = format!(
                    "Subagent {} executed {step_count} steps inspecting: {files_desc}.\nFindings:\n{bullets}",
                    role.as_str()
                );
            } else {
                final_summary = format!(
                    "Subagent {} completed exploration within {step_count} steps for objective: \"{}\".",
                    role.as_str(),
                    config.objective
                );
            }
        }

        // Redact secrets & bound output summary cleanly
        final_summary = redact_secrets(&final_summary);
        final_summary = truncate_bounded_utf8(&final_summary, max_summary_chars);

        let (findings, suggested_actions) = extract_findings_and_actions(&final_summary);
        let duration_ms = start.elapsed().as_millis() as u64;

        if let Some(sink) = &config.event_sink {
            sink.on_event(
                "subagent_completed",
                json!({
                    "role": role.as_str(),
                    "stepsUsed": step_count,
                    "durationMs": duration_ms,
                    "success": !had_provider_error,
                    "totalTokensUsed": total_tokens,
                    "approvalDenials": approval_denials,
                    "summary": truncate_chars(&final_summary, 500),
                }),
            )
            .await;
        }

        SubagentOutcome {
            role,
            success: !had_provider_error,
            summary: final_summary,
            findings,
            suggested_actions,
            steps_used: step_count,
            total_tokens_used: total_tokens,
            duration_ms,
            inspected_files: inspected_files.into_iter().collect(),
            approval_denials,
        }
    }
}

// --- Helpers ---

fn provider_tc_to_chat_tc(tc: ProviderToolCall, idx: usize) -> ToolCall {
    ToolCall {
        id: tc.id.or_else(|| Some(format!("subagent_tc_{idx}"))),
        call_type: tc.call_type.or_else(|| Some("function".to_string())),
        function: ToolCallFunction {
            name: tc.function.name,
            arguments: ToolCallArguments::Value(Value::Object(tc.function.arguments)),
        },
    }
}

fn tool_reply(tool_name: &str, call_id: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: MessageRole::Tool,
        content: content.to_string(),
        images: None,
        name: Some(tool_name.to_string()),
        tool_call_id: Some(call_id.to_string()),
        tool_calls: None,
    }
}

fn parse_args_map(args: &ToolCallArguments) -> Map<String, Value> {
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

fn extract_findings_and_actions(summary: &str) -> (Vec<String>, Vec<String>) {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Findings,
        Actions,
        Other,
    }

    let mut findings = Vec::new();
    let mut actions = Vec::new();
    let mut section = Section::Other;

    for line in summary.split('\n') {
        let t = line.trim();
        if FINDINGS_HEADER_RE.is_match(t) {
            section = Section::Findings;
            continue;
        } else if ACTIONS_HEADER_RE.is_match(t) {
            section = Section::Actions;
            continue;
        }

        let is_bullet = t.starts_with('-') || t.starts_with('*') || NUMBERED_BULLET_RE.is_match(t);
        if is_bullet {
            let owned_item: String;
            let cleaned = if let Some(rest) = t.strip_prefix('-').or_else(|| t.strip_prefix('*')) {
                rest.trim()
            } else {
                owned_item = NUMBERED_BULLET_RE.replace(t, "").trim().to_string();
                owned_item.as_str()
            };
            if !cleaned.is_empty() {
                match section {
                    Section::Findings => findings.push(cleaned.to_string()),
                    Section::Actions => actions.push(cleaned.to_string()),
                    Section::Other => {}
                }
            }
        }
    }

    if findings.is_empty() && !summary.is_empty() {
        findings.push(truncate_chars(summary, 300).to_string());
    }
    (findings, actions)
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn truncate_bounded_utf8(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let suffix = "... [truncated]";
    let keep = max_chars.saturating_sub(suffix.chars().count());
    format!("{}{suffix}", truncate_chars(s, keep))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::types::{
        ChatOptions, ChatProviderResponse, ProviderError, ProviderFuture, ProviderToolCallFunction,
        ProviderUsage, TokenCallback,
    };
    use crate::types::{ToolParameterProperty, ToolParameters};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    fn test_ctx(auto_approve: bool, interactive: Option<bool>) -> AgentContext {
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: std::env::current_dir()
                .expect("cwd")
                .to_string_lossy()
                .to_string(),
            auto_approve,
            allow_test_edits: None,
            model: "mock-model".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: None,
            api_base: None,
            api_key: None,
            num_ctx: None,
            interactive,
            trust_project_mcp: None,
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

    fn make_schema(name: &str, required: &[&str]) -> ToolDefinitionSchema {
        let mut properties = BTreeMap::new();
        for field in required {
            properties.insert(
                (*field).to_string(),
                ToolParameterProperty {
                    param_type: "string".to_string(),
                    description: None,
                    enum_values: None,
                    items: None,
                    properties: None,
                    required: None,
                },
            );
        }
        ToolDefinitionSchema {
            name: name.to_string(),
            description: format!("Mock {name}"),
            parameters: ToolParameters {
                schema_type: "object".to_string(),
                properties,
                required: if required.is_empty() {
                    None
                } else {
                    Some(required.iter().map(|s| (*s).to_string()).collect())
                },
            },
        }
    }

    struct MockExecutor {
        executed: Mutex<Vec<String>>,
        tools: Vec<SubagentToolSpec>,
    }

    impl MockExecutor {
        fn new(tools: Vec<SubagentToolSpec>) -> Self {
            Self {
                executed: Mutex::new(Vec::new()),
                tools,
            }
        }
    }

    impl SubagentToolExecutor for MockExecutor {
        fn available_tools(&self) -> Vec<ToolDefinitionSchema> {
            self.tools.iter().map(|t| t.schema.clone()).collect()
        }
        fn get_tool(&self, name: &str) -> Option<SubagentToolSpec> {
            self.tools
                .iter()
                .find(|t| t.schema.name.eq_ignore_ascii_case(name))
                .cloned()
        }
        fn execute<'a>(
            &'a self,
            tool_name: &'a str,
            args: &'a Map<String, Value>,
            _context: &'a AgentContext,
            _call_id: &'a str,
        ) -> SubagentFuture<'a, Result<String, String>> {
            let name = tool_name.to_string();
            let args_str = serde_json::to_string(args).unwrap_or_default();
            self.executed.lock().expect("lock").push(name.clone());
            Box::pin(async move { Ok(format!("mock output for {name}({args_str})")) })
        }
    }

    struct FnProvider<F>(F);

    impl<F> LlmProvider for FnProvider<F>
    where
        F: Fn(
                &[ChatMessage],
                &[ToolDefinitionSchema],
            ) -> Result<ChatProviderResponse, ProviderError>
            + Send
            + Sync,
    {
        fn get_model(&self) -> &str {
            "mock-model"
        }
        fn set_model(&mut self, _model: String) {}
        fn is_healthy(&self) -> ProviderFuture<'_, bool> {
            Box::pin(async { Ok(true) })
        }
        fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
            Box::pin(async { Ok(vec!["mock-model".to_string()]) })
        }
        fn chat<'a>(
            &'a self,
            messages: &'a [ChatMessage],
            tools: &'a [ToolDefinitionSchema],
            _on_token: Option<TokenCallback>,
            _options: Option<&'a ChatOptions>,
        ) -> ProviderFuture<'a, ChatProviderResponse> {
            let res = (self.0)(messages, tools);
            Box::pin(async move { res })
        }
    }

    struct StaticApprovalHandler {
        approve: bool,
        calls: AtomicUsize,
    }

    impl ApprovalHandler for StaticApprovalHandler {
        fn confirm_approval<'a>(
            &'a self,
            _tool_name: &'a str,
            _args: &'a Map<String, Value>,
            _reason: &'a str,
        ) -> SubagentFuture<'a, bool> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let ok = self.approve;
            Box::pin(async move { ok })
        }
    }

    fn resp_tc(id: &str, name: &str, args: Value, tokens: u64) -> ChatProviderResponse {
        let map = args.as_object().cloned().unwrap_or_default();
        ChatProviderResponse {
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
                prompt_tokens: tokens,
                completion_tokens: 0,
                total_tokens: tokens,
                duration_ms: 1.0,
                tokens_per_second: 1.0,
                prefill_tokens_per_second: None,
                prompt_ms: None,
                predicted_ms: None,
                cache_read_tokens: None,
                cache_creation_tokens: None,
                reasoning_tokens: None,
            }),
        }
    }

    fn resp_text(text: &str, tokens: u64) -> ChatProviderResponse {
        ChatProviderResponse {
            content: text.to_string(),
            reasoning_content: None,
            tool_calls: None,
            stop_reason: Some("stop".to_string()),
            usage: Some(ProviderUsage {
                prompt_tokens: tokens,
                completion_tokens: 0,
                total_tokens: tokens,
                duration_ms: 1.0,
                tokens_per_second: 1.0,
                prefill_tokens_per_second: None,
                prompt_ms: None,
                predicted_ms: None,
                cache_read_tokens: None,
                cache_creation_tokens: None,
                reasoning_tokens: None,
            }),
        }
    }

    fn base_executor() -> MockExecutor {
        MockExecutor::new(vec![
            SubagentToolSpec {
                schema: make_schema("view_file", &["path"]),
                needs_approval: false,
            },
            SubagentToolSpec {
                schema: make_schema("search_code", &["query"]),
                needs_approval: false,
            },
            SubagentToolSpec {
                schema: make_schema("edit_file", &["path"]),
                needs_approval: true,
            },
            SubagentToolSpec {
                schema: make_schema("run_command", &["command"]),
                needs_approval: true,
            },
        ])
    }

    #[tokio::test]
    async fn explorer_blocks_unauthorized_tools() {
        let rejected = Arc::new(Mutex::new(Vec::new()));
        let rejected_ref = Arc::clone(&rejected);
        let provider = FnProvider(
            move |messages: &[ChatMessage], _tools: &[ToolDefinitionSchema]| {
                if let Some(last) = messages.last() {
                    if last.role == MessageRole::Tool && last.content.contains("is prohibited") {
                        rejected_ref
                            .lock()
                            .expect("lock")
                            .push(last.content.clone());
                        return Ok(resp_text(
                        "EXPLORATION FINDINGS:\n- Found project structure\nSUGGESTED ACTIONS:\n- Proceed to edit",
                        50,
                    ));
                    }
                }
                Ok(resp_tc(
                    "tc-bad",
                    "edit_file",
                    json!({"path": "src/index.ts"}),
                    50,
                ))
            },
        );

        let executor = base_executor();
        let outcome = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Explorer,
                objective: "Inspect project structure".to_string(),
                context: test_ctx(true, Some(true)),
                auto_approve: None,
                approval_handler: None,
                max_steps: Some(3),
                max_context_tokens: None,
                max_tokens_budget: None,
                max_summary_chars: None,
                max_tool_output_chars: None,
                allowed_tools: None,
                initial_context: None,
                parent_session_id: None,
                event_sink: None,
            },
            &provider,
            &executor,
        )
        .await;

        assert_eq!(outcome.role, SubagentRole::Explorer);
        assert!(outcome.success);
        assert_eq!(rejected.lock().expect("lock").len(), 1);
        assert!(rejected.lock().expect("lock")[0]
            .contains("Tool 'edit_file' is prohibited for explorer subagent"));
        assert!(outcome
            .findings
            .iter()
            .any(|f| f.contains("Found project structure")));
        assert!(executor.executed.lock().expect("lock").is_empty());
    }

    #[tokio::test]
    async fn inherits_parent_auto_approve_and_fails_closed_without_handler() {
        let saw_denied = Arc::new(Mutex::new(false));
        let saw_denied_ref = Arc::clone(&saw_denied);
        let provider = FnProvider(
            move |messages: &[ChatMessage], _tools: &[ToolDefinitionSchema]| {
                if let Some(last) = messages.last() {
                    if last.role == MessageRole::Tool && last.content.contains("Permission Denied")
                    {
                        *saw_denied_ref.lock().expect("lock") = true;
                        return Ok(resp_text("STATUS: FAILED\n- Approval denied cleanly", 10));
                    }
                }
                Ok(resp_tc(
                    "cmd-1",
                    "run_command",
                    json!({"command": "cargo test"}),
                    10,
                ))
            },
        );

        let executor = base_executor();
        // Parent has auto_approve = false and NO approval handler -> MUST FAIL CLOSED
        let outcome = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Verifier,
                objective: "Run cargo test".to_string(),
                context: test_ctx(false, Some(true)),
                auto_approve: None,
                approval_handler: None,
                max_steps: Some(3),
                max_context_tokens: None,
                max_tokens_budget: None,
                max_summary_chars: None,
                max_tool_output_chars: None,
                allowed_tools: None,
                initial_context: None,
                parent_session_id: None,
                event_sink: None,
            },
            &provider,
            &executor,
        )
        .await;

        assert!(
            *saw_denied.lock().expect("lock"),
            "must fail closed when handler missing"
        );
        assert_eq!(outcome.approval_denials, 1);
        assert!(
            executor.executed.lock().expect("lock").is_empty(),
            "tool must NOT execute without approval"
        );

        // Now attach an approval handler that explicitly approves -> tool executes
        let handler = Arc::new(StaticApprovalHandler {
            approve: true,
            calls: AtomicUsize::new(0),
        });
        let provider2 = FnProvider(
            |messages: &[ChatMessage], _tools: &[ToolDefinitionSchema]| {
                if messages.last().is_some_and(|m| m.role == MessageRole::Tool) {
                    return Ok(resp_text("STATUS: PASSED\n- Tests green", 10));
                }
                Ok(resp_tc(
                    "cmd-2",
                    "run_command",
                    json!({"command": "cargo test"}),
                    10,
                ))
            },
        );
        let executor2 = base_executor();
        let outcome2 = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Verifier,
                objective: "Run cargo test".to_string(),
                context: test_ctx(false, Some(true)),
                auto_approve: None,
                approval_handler: Some(handler.clone()),
                max_steps: Some(3),
                max_context_tokens: None,
                max_tokens_budget: None,
                max_summary_chars: None,
                max_tool_output_chars: None,
                allowed_tools: None,
                initial_context: None,
                parent_session_id: None,
                event_sink: None,
            },
            &provider2,
            &executor2,
        )
        .await;
        assert_eq!(handler.calls.load(Ordering::SeqCst), 1);
        assert_eq!(outcome2.approval_denials, 0);
        assert_eq!(executor2.executed.lock().expect("lock").len(), 1);
    }

    #[tokio::test]
    async fn enforces_step_budget_and_forces_synthesis_turn() {
        let steps = Arc::new(AtomicUsize::new(0));
        let steps_ref = Arc::clone(&steps);
        let synth = Arc::new(Mutex::new(false));
        let synth_ref = Arc::clone(&synth);

        let provider = FnProvider(
            move |messages: &[ChatMessage], tools: &[ToolDefinitionSchema]| {
                if tools.is_empty() {
                    *synth_ref.lock().expect("lock") = true;
                    assert!(messages
                        .last()
                        .is_some_and(|m| m.content.contains("maximum tool step limit")));
                    return Ok(resp_text(
                    "DISCOVERED FINDINGS:\n- Found auth handler in src/auth.ts\nSUGGESTED ACTIONS:\n- Refactor auth middleware",
                    25,
                ));
                }
                let n = steps_ref.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(resp_tc(
                    &format!("c_{n}"),
                    "view_file",
                    json!({"path": "Cargo.toml"}),
                    20,
                ))
            },
        );

        let executor = base_executor();
        let outcome = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Explorer,
                objective: "Inspect files up to max steps".to_string(),
                context: test_ctx(true, Some(true)),
                auto_approve: None,
                approval_handler: None,
                max_steps: Some(3),
                max_context_tokens: None,
                max_tokens_budget: None,
                max_summary_chars: None,
                max_tool_output_chars: None,
                allowed_tools: None,
                initial_context: None,
                parent_session_id: None,
                event_sink: None,
            },
            &provider,
            &executor,
        )
        .await;

        assert_eq!(outcome.steps_used, 3);
        assert_eq!(steps.load(Ordering::SeqCst), 3);
        assert!(*synth.lock().expect("lock"));
        assert!(outcome.inspected_files.contains(&"Cargo.toml".to_string()));
        assert!(outcome.findings.iter().any(|f| f.contains("src/auth.ts")));
        assert!(outcome
            .suggested_actions
            .iter()
            .any(|a| a.contains("Refactor auth middleware")));
    }

    #[tokio::test]
    async fn blocks_path_traversal_invalid_schema_and_skips_rest_of_batch() {
        let saw_skipped = Arc::new(Mutex::new(false));
        let saw_skipped_ref = Arc::clone(&saw_skipped);
        let turn = Arc::new(AtomicUsize::new(0));
        let turn_ref = Arc::clone(&turn);

        let provider = FnProvider(
            move |messages: &[ChatMessage], _tools: &[ToolDefinitionSchema]| {
                let t = turn_ref.fetch_add(1, Ordering::SeqCst) + 1;
                if t == 1 {
                    // Batch of 2: first escapes cwd, second must be skipped
                    return Ok(ChatProviderResponse {
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: Some(vec![
                            ProviderToolCall {
                                id: Some("bad-1".to_string()),
                                call_type: Some("function".to_string()),
                                function: ProviderToolCallFunction {
                                    name: "view_file".to_string(),
                                    arguments: json!({"path": "../../etc/passwd"})
                                        .as_object()
                                        .cloned()
                                        .unwrap_or_default(),
                                },
                                thought_signature: None,
                                thought_signature_snake: None,
                            },
                            ProviderToolCall {
                                id: Some("dep-2".to_string()),
                                call_type: Some("function".to_string()),
                                function: ProviderToolCallFunction {
                                    name: "view_file".to_string(),
                                    arguments: json!({"path": "Cargo.toml"})
                                        .as_object()
                                        .cloned()
                                        .unwrap_or_default(),
                                },
                                thought_signature: None,
                                thought_signature_snake: None,
                            },
                        ]),
                        stop_reason: Some("tool_calls".to_string()),
                        usage: None,
                    });
                }
                if t == 2 {
                    if messages.iter().any(|m| {
                        m.content
                            .contains("[Skipped due to preceding tool error in batch]")
                    }) {
                        *saw_skipped_ref.lock().expect("lock") = true;
                    }
                    // Invalid schema (missing required path)
                    return Ok(resp_tc("bad-schema", "view_file", json!({}), 10));
                }
                assert!(messages
                    .last()
                    .is_some_and(|m| m.content.contains("Schema validation failed")));
                Ok(resp_text("FINDINGS:\n- Security checks enforced", 10))
            },
        );

        let executor = base_executor();
        let outcome = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Explorer,
                objective: "Verify boundaries".to_string(),
                context: test_ctx(true, Some(true)),
                auto_approve: None,
                approval_handler: None,
                max_steps: Some(4),
                max_context_tokens: None,
                max_tokens_budget: None,
                max_summary_chars: None,
                max_tool_output_chars: None,
                allowed_tools: None,
                initial_context: None,
                parent_session_id: None,
                event_sink: None,
            },
            &provider,
            &executor,
        )
        .await;

        assert!(outcome.success);
        assert!(*saw_skipped.lock().expect("lock"));
        assert!(executor.executed.lock().expect("lock").is_empty());
    }

    #[tokio::test]
    async fn enforces_isolated_token_budget_and_bounds_redacted_summary() {
        let provider = FnProvider(
            |_messages: &[ChatMessage], tools: &[ToolDefinitionSchema]| {
                if tools.is_empty() {
                    return Ok(resp_text(
                        &format!(
                            "FINDINGS:\n- Key sk-1234567890abcdefghijklmnop {}",
                            "x".repeat(500)
                        ),
                        10,
                    ));
                }
                Ok(resp_tc(
                    "c1",
                    "view_file",
                    json!({"path": "Cargo.toml"}),
                    200,
                ))
            },
        );
        let executor = base_executor();
        let outcome = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Architect,
                objective: "Diagnose budget".to_string(),
                context: test_ctx(true, Some(true)),
                auto_approve: None,
                approval_handler: None,
                max_steps: Some(10),
                max_context_tokens: Some(4096),
                max_tokens_budget: Some(150),
                max_summary_chars: Some(120),
                max_tool_output_chars: Some(512),
                allowed_tools: None,
                initial_context: None,
                parent_session_id: None,
                event_sink: None,
            },
            &provider,
            &executor,
        )
        .await;

        assert_eq!(
            outcome.steps_used, 1,
            "token budget must halt loop after 1 step"
        );
        assert!(outcome.summary.chars().count() <= 120);
        assert!(!outcome.summary.contains("sk-1234567890abcdefghijklmnop"));
    }

    #[tokio::test]
    async fn handler_rejection_and_non_interactive_context_fail_closed() {
        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        struct RecordingSink(Arc<Mutex<Vec<String>>>);
        impl SubagentEventSink for RecordingSink {
            fn on_event<'a>(
                &'a self,
                event_name: &'a str,
                _payload: Value,
            ) -> SubagentFuture<'a, ()> {
                self.0.lock().expect("lock").push(event_name.to_string());
                Box::pin(async {})
            }
        }

        // Case 1: handler explicitly rejects
        let reject_handler = Arc::new(StaticApprovalHandler {
            approve: false,
            calls: AtomicUsize::new(0),
        });
        let provider = FnProvider(
            |messages: &[ChatMessage], _tools: &[ToolDefinitionSchema]| {
                if messages.last().is_some_and(|m| m.role == MessageRole::Tool) {
                    return Ok(resp_text("STATUS: FAILED\n- User rejected command", 10));
                }
                Ok(resp_tc(
                    "cmd-r",
                    "run_command",
                    json!({"command": "cargo test"}),
                    10,
                ))
            },
        );
        let executor = base_executor();
        let outcome = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Verifier,
                objective: "Run tests".to_string(),
                context: test_ctx(false, Some(true)),
                auto_approve: None,
                approval_handler: Some(reject_handler.clone()),
                max_steps: Some(2),
                max_context_tokens: None,
                max_tokens_budget: None,
                max_summary_chars: None,
                max_tool_output_chars: None,
                allowed_tools: None,
                initial_context: None,
                parent_session_id: Some("parent-1".to_string()),
                event_sink: Some(Arc::new(RecordingSink(Arc::clone(&events)))),
            },
            &provider,
            &executor,
        )
        .await;
        assert_eq!(reject_handler.calls.load(Ordering::SeqCst), 1);
        assert_eq!(outcome.approval_denials, 1);
        assert!(executor.executed.lock().expect("lock").is_empty());
        assert_eq!(
            *events.lock().expect("lock"),
            vec![
                "subagent_spawned".to_string(),
                "subagent_completed".to_string()
            ]
        );

        // Case 2: non-interactive parent STILL fails closed even with handler attached
        let approve_handler = Arc::new(StaticApprovalHandler {
            approve: true,
            calls: AtomicUsize::new(0),
        });
        let executor2 = base_executor();
        let outcome2 = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Verifier,
                objective: "Run tests non-interactively".to_string(),
                context: test_ctx(false, Some(false)),
                auto_approve: None,
                approval_handler: Some(approve_handler.clone()),
                max_steps: Some(2),
                max_context_tokens: None,
                max_tokens_budget: None,
                max_summary_chars: None,
                max_tool_output_chars: None,
                allowed_tools: None,
                initial_context: None,
                parent_session_id: None,
                event_sink: None,
            },
            &provider,
            &executor2,
        )
        .await;
        assert_eq!(approve_handler.calls.load(Ordering::SeqCst), 0);
        assert_eq!(outcome2.approval_denials, 1);
        assert!(executor2.executed.lock().expect("lock").is_empty());
    }

    #[tokio::test]
    async fn rescues_xml_tool_calls_from_text_when_native_empty() {
        let provider = FnProvider(
            |messages: &[ChatMessage], _tools: &[ToolDefinitionSchema]| {
                if messages.last().is_some_and(|m| m.role == MessageRole::Tool) {
                    return Ok(resp_text(
                        "FINDINGS:\n- Read Cargo.toml via rescued XML call",
                        10,
                    ));
                }
                Ok(resp_text(
                "Inspecting now:\n<tool_call>{\"name\":\"view_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>",
                10,
            ))
            },
        );
        let executor = base_executor();
        let outcome = SubagentRunner::run(
            SubagentSessionConfig {
                role: SubagentRole::Explorer,
                objective: "Check Cargo.toml".to_string(),
                context: test_ctx(true, Some(true)),
                auto_approve: None,
                approval_handler: None,
                max_steps: Some(3),
                max_context_tokens: None,
                max_tokens_budget: None,
                max_summary_chars: None,
                max_tool_output_chars: None,
                allowed_tools: None,
                initial_context: None,
                parent_session_id: None,
                event_sink: None,
            },
            &provider,
            &executor,
        )
        .await;
        assert!(outcome.success);
        assert!(outcome.inspected_files.contains(&"Cargo.toml".to_string()));
        assert_eq!(
            executor.executed.lock().expect("lock").as_slice(),
            &["view_file"]
        );
    }
}

//! Validated, permission-gated, journaled tool dispatcher wired to all real
//! `locode-core` tool backends.
//!
//! Faithful port of `src/engine/tool-dispatcher.ts` (`FP-S23`).
//!
//! Pipeline:
//! 1. Cancellation check
//! 2. JSON Schema validation ([`ToolSchemaValidator`])
//! 3. Security & permission policy ([`PermissionEngine`])
//! 4. Interactive approval gate (fail-closed when unavailable)
//! 5. Test assertion integrity check ([`TestAssertionGuard`])
//! 6. Pre-execution file snapshots + [`CheckpointManager`] hook
//! 7. Real tool dispatch (`file_ops`, `edit_engine`, `search`, `semantic_search`,
//!    `terminal`, `web`, `subagent`, `mcp`) with optimistic concurrency
//!    ([`crate::tools::file_ops::FileVersionGuard`]) and parent approval inheritance
//! 8. Secret redaction ([`redact_secrets`])
//! 9. Post-execution file hash diff + durable journal persistence

use crate::agent::subagents::{
    ApprovalHandler, SubagentFuture, SubagentRole as RunnerSubagentRole, SubagentRunner,
    SubagentSessionConfig, SubagentToolExecutor, SubagentToolSpec,
};
use crate::agent::vector_index::LocalVectorIndexOptions;
use crate::engine::assertion_guard::TestAssertionGuard;
use crate::engine::hooks::{load_hooks_config, run_matching_hooks, HookEvent};
use crate::engine::permission_engine::PermissionEngine;
use crate::engine::schema_validator::ToolSchemaValidator;
use crate::engine::types::{
    DurableToolResult, DurableToolStatus, FileChangeRecord, ToolDispatchOptions,
};
use crate::git_checkpoint::CheckpointManager;
use crate::journal::{
    ExecutionJournal, FileChangeRecordedPayload, JournalEventType, PermissionDecidedPayload,
    PermissionDecision, ToolExecutionCompletedPayload, ToolExecutionStartedPayload,
    ToolExecutionStatus,
};
use crate::mcp::McpManager;
use crate::providers::types::LlmProvider;
use crate::secret_redactor::redact_secrets;
use crate::tools::diagnostics::{self, GetDiagnosticsArgs};
use crate::tools::edit_engine::MultiStrategyEditEngine;
use crate::tools::file_ops::{
    self, BatchReadFilesArgs, EditFileArgs, FileOpsContext, MultiEditFileArgs, ViewFileArgs,
    WriteFileArgs,
};
use crate::tools::index::ToolRegistry;
use crate::tools::search::{self, ListDirArgs, SearchCodeArgs};
use crate::tools::semantic_search::{
    execute_semantic_search, LocalVectorIndexBackend, SemanticSearchArgs,
};
use crate::tools::subagent::{
    clamp_max_steps, format_subagent_outcome, DelegateTaskArgs,
    SubagentOutcome as ToolSubagentOutcome, SubagentRole as ToolSubagentRole,
};
use crate::tools::terminal::{self, CancellationToken, RunCommandArgs, RunCommandRuntime};
use crate::tools::web::{self, fetch_web_needs_approval, FetchWebArgs, SearchWebArgs};
use crate::tools::worktree;
use crate::types::{AgentContext, CommandProgress, ProviderType, ToolDefinitionSchema, ToolResult};
use crate::util::sha256_hex;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Boxed future returned by [`PromptHandler`].
pub type DispatchFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Interactive approval and execution-progress callbacks for [`ToolDispatcher`].
pub trait PromptHandler: Send + Sync {
    fn confirm_approval<'a>(
        &'a self,
        tool_name: &'a str,
        args: &'a Map<String, Value>,
        reason: Option<&'a str>,
    ) -> DispatchFuture<'a, bool>;

    fn on_before_approval(&self) {}

    fn on_execution_started(&self, _tool_name: &str, _args: &Map<String, Value>) {}

    fn on_progress(&self, _progress: CommandProgress) {}
}

/// Returns whether a built-in (or unknown/MCP) tool requires approval by default.
pub fn tool_needs_approval(tool_name: &str, args: &Map<String, Value>) -> bool {
    match tool_name {
        "view_file" | "batch_read_files" | "list_dir" | "search_code" | "semantic_search"
        | "search_web" | "get_diagnostics" | "worktree_list" => false,
        "fetch_web" => args
            .get("url")
            .and_then(Value::as_str)
            .is_some_and(fetch_web_needs_approval),
        // All mutating, shell, subagent, and dynamic/MCP tools fail closed to requiring approval.
        _ => true,
    }
}

/// Returns true for tools that only inspect state and are safe to execute concurrently.
pub fn is_read_only_tool_name(tool_name: &str) -> bool {
    matches!(
        tool_name.trim().to_ascii_lowercase().as_str(),
        "view_file"
            | "dir_list"
            | "dir_tree"
            | "file_info"
            | "search"
            | "web_search"
            | "web_fetch"
            | "fetch_web"
            | "search_web"
            | "list_dir"
            | "search_code"
            | "semantic_search"
            | "batch_read_files"
            | "find_by_name"
            | "grep_search"
            | "file_search"
            | "get_diagnostics"
            | "worktree_list"
    )
}

fn is_file_mutation_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "edit_file" | "write_file" | "multi_edit_file" | "delete_file"
    )
}

/// Extracts all unique target file paths referenced by a mutating tool call.
pub fn extract_mutation_paths(tool_name: &str, args: &Map<String, Value>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push_unique = |p: &str| {
        let trimmed = p.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    };

    match tool_name {
        "multi_edit_file" => {
            if let Some(p) = args.get("path").and_then(Value::as_str) {
                push_unique(p);
            }
            if let Some(files) = args.get("files").and_then(Value::as_array) {
                for f in files {
                    if let Some(p) = f.get("path").and_then(Value::as_str) {
                        push_unique(p);
                    }
                }
            }
            if let Some(edits) = args.get("edits").and_then(Value::as_array) {
                for e in edits {
                    if let Some(p) = e.get("path").and_then(Value::as_str) {
                        push_unique(p);
                    }
                }
            }
        }
        "edit_file" | "write_file" | "delete_file" => {
            if let Some(p) = args.get("path").and_then(Value::as_str) {
                push_unique(p);
            }
        }
        _ => {}
    }
    out
}

/// Validates proposed file edits against [`TestAssertionGuard`] before writing to disk.
fn check_test_assertion_guard(
    tool_name: &str,
    args: &Map<String, Value>,
    cwd: &Path,
    allow_test_edits: bool,
) -> Option<String> {
    if allow_test_edits {
        return None;
    }
    match tool_name {
        "write_file" => {
            let rel = args.get("path").and_then(Value::as_str)?;
            let new_content = args.get("content").and_then(Value::as_str)?;
            if !TestAssertionGuard::is_test_file(rel) {
                return None;
            }
            let full = resolve_join(cwd, rel);
            let old_content = fs::read_to_string(full).ok()?;
            let res = TestAssertionGuard::validate_edit(rel, &old_content, new_content, false);
            if res.allowed {
                None
            } else {
                res.reason.or_else(|| {
                    res.violation
                        .map(|v| v.message)
                        .or_else(|| Some("Blocked edit that violates test integrity.".to_string()))
                })
            }
        }
        "edit_file" => {
            let rel = args.get("path").and_then(Value::as_str)?;
            let target = args.get("target_content").and_then(Value::as_str)?;
            let replacement = args.get("replacement_content").and_then(Value::as_str)?;
            if !TestAssertionGuard::is_test_file(rel) {
                return None;
            }
            let full = resolve_join(cwd, rel);
            let old_content = fs::read_to_string(full).ok()?;
            let edit_res = MultiStrategyEditEngine::apply(&old_content, target, replacement, rel);
            if !edit_res.success {
                return None;
            }
            let res =
                TestAssertionGuard::validate_edit(rel, &old_content, &edit_res.content, false);
            if res.allowed {
                None
            } else {
                res.reason.or_else(|| {
                    res.violation
                        .map(|v| v.message)
                        .or_else(|| Some("Blocked edit that violates test integrity.".to_string()))
                })
            }
        }
        "multi_edit_file" => {
            let parsed: MultiEditFileArgs =
                serde_json::from_value(Value::Object(args.clone())).ok()?;
            let mut per_file: HashMap<String, Vec<(String, String)>> = HashMap::new();
            if let Some(files) = parsed.files {
                for f in files {
                    if f.path.trim().is_empty() {
                        return Some(
                            "Invalid multi_edit_file arguments: file entry is missing a non-empty \"path\"."
                                .to_string(),
                        );
                    }
                    let entry = per_file.entry(f.path).or_default();
                    for h in f.edits {
                        entry.push((h.target_content, h.replacement_content));
                    }
                }
            }
            if let Some(edits) = parsed.edits {
                for h in edits {
                    let Some(p) = h.path.or_else(|| parsed.path.clone()) else {
                        return Some(
                            "Invalid multi_edit_file arguments: edit hunk is missing a target \"path\"."
                                .to_string(),
                        );
                    };
                    if p.trim().is_empty() {
                        return Some(
                            "Invalid multi_edit_file arguments: edit hunk has an empty target \"path\"."
                                .to_string(),
                        );
                    }
                    per_file
                        .entry(p)
                        .or_default()
                        .push((h.target_content, h.replacement_content));
                }
            }
            for (rel, hunks) in per_file {
                if !TestAssertionGuard::is_test_file(&rel) {
                    continue;
                }
                let full = resolve_join(cwd, &rel);
                let Ok(old_content) = fs::read_to_string(full) else {
                    continue;
                };
                let mut candidate = old_content.clone();
                let mut all_ok = true;
                for (t, r) in hunks {
                    let er = MultiStrategyEditEngine::apply(&candidate, &t, &r, &rel);
                    if !er.success {
                        all_ok = false;
                        break;
                    }
                    candidate = er.content;
                }
                if !all_ok {
                    continue;
                }
                let res = TestAssertionGuard::validate_edit(&rel, &old_content, &candidate, false);
                if !res.allowed {
                    return res.reason.or_else(|| {
                        res.violation.map(|v| v.message).or_else(|| {
                            Some("Blocked edit that violates test integrity.".to_string())
                        })
                    });
                }
            }
            None
        }
        _ => None,
    }
}

fn resolve_join(cwd: &Path, target: &str) -> PathBuf {
    let p = Path::new(target);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

fn truncate_summary(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Bridges [`PromptHandler`] to the subagent [`ApprovalHandler`] trait.
struct PromptApprovalAdapter {
    handler: Arc<dyn PromptHandler>,
}

impl ApprovalHandler for PromptApprovalAdapter {
    fn confirm_approval<'a>(
        &'a self,
        tool_name: &'a str,
        args: &'a Map<String, Value>,
        reason: &'a str,
    ) -> SubagentFuture<'a, bool> {
        let handler = Arc::clone(&self.handler);
        let name = tool_name.to_string();
        let args = args.clone();
        let reason_owned = reason.to_string();
        Box::pin(async move {
            handler.on_before_approval();
            handler
                .confirm_approval(&name, &args, Some(&reason_owned))
                .await
        })
    }
}

/// Executes subagent tool calls directly through the same real `locode-core` backends.
struct DispatcherSubagentExecutor {
    cwd: PathBuf,
    file_ops: Arc<Mutex<FileOpsContext>>,
    vector_index: Arc<Mutex<LocalVectorIndexBackend>>,
    registry: Arc<Mutex<ToolRegistry>>,
    cancel: Option<CancellationToken>,
}

impl SubagentToolExecutor for DispatcherSubagentExecutor {
    fn available_tools(&self) -> Vec<ToolDefinitionSchema> {
        self.registry
            .lock()
            .map(|r| r.all_tools().to_vec())
            .unwrap_or_default()
    }

    fn get_tool(&self, name: &str) -> Option<SubagentToolSpec> {
        let schema = self.registry.lock().ok()?.get(name)?.clone();
        Some(SubagentToolSpec {
            needs_approval: tool_needs_approval(name, &Map::new()),
            schema,
        })
    }

    fn execute<'a>(
        &'a self,
        tool_name: &'a str,
        args: &'a Map<String, Value>,
        context: &'a AgentContext,
        _call_id: &'a str,
    ) -> SubagentFuture<'a, Result<String, String>> {
        let name = tool_name.to_string();
        let args_val = Value::Object(args.clone());
        let ctx = context.clone();
        let cwd = self.cwd.clone();
        let file_ops = Arc::clone(&self.file_ops);
        let vector_index = Arc::clone(&self.vector_index);
        let cancel = self.cancel.clone();
        Box::pin(async move {
            let result = match name.as_str() {
                "view_file" => {
                    let parsed: ViewFileArgs =
                        serde_json::from_value(args_val).map_err(|e| e.to_string())?;
                    let mut guard = file_ops
                        .lock()
                        .map_err(|_| "file ops lock poisoned".to_string())?;
                    file_ops::view_file(&parsed, &mut guard)
                }
                "batch_read_files" => {
                    let parsed: BatchReadFilesArgs =
                        serde_json::from_value(args_val).map_err(|e| e.to_string())?;
                    let mut guard = file_ops
                        .lock()
                        .map_err(|_| "file ops lock poisoned".to_string())?;
                    file_ops::batch_read_files(&parsed, &mut guard)
                }
                "list_dir" => {
                    let parsed: ListDirArgs =
                        serde_json::from_value(args_val).map_err(|e| e.to_string())?;
                    search::list_dir(&parsed, &cwd)
                }
                "search_code" => {
                    let parsed: SearchCodeArgs =
                        serde_json::from_value(args_val).map_err(|e| e.to_string())?;
                    search::search_code(&parsed, &cwd)
                }
                "semantic_search" => {
                    let parsed: SemanticSearchArgs =
                        serde_json::from_value(args_val).map_err(|e| e.to_string())?;
                    let mut guard = vector_index
                        .lock()
                        .map_err(|_| "vector index lock poisoned".to_string())?;
                    execute_semantic_search(&mut *guard, &parsed)
                }
                "run_command" => {
                    let parsed: RunCommandArgs =
                        serde_json::from_value(args_val).map_err(|e| e.to_string())?;
                    let runtime = RunCommandRuntime {
                        cancel,
                        on_progress: None,
                    };
                    terminal::run_command(&parsed, &ctx, &runtime).await
                }
                "fetch_web" => {
                    let parsed: FetchWebArgs =
                        serde_json::from_value(args_val).map_err(|e| e.to_string())?;
                    web::fetch_web(&parsed).await
                }
                "search_web" => {
                    let parsed: SearchWebArgs =
                        serde_json::from_value(args_val).map_err(|e| e.to_string())?;
                    web::search_web(&parsed).await
                }
                "get_diagnostics" => match serde_json::from_value::<GetDiagnosticsArgs>(args_val) {
                    Ok(parsed) => {
                        diagnostics::get_diagnostics(&parsed, &cwd, cancel.as_ref()).await
                    }
                    Err(e) => err_result(format!("Invalid get_diagnostics arguments: {e}")),
                },
                other => {
                    return Err(format!("Subagent cannot execute tool \"{other}\"."));
                }
            };
            if result.is_error == Some(true) {
                Err(result.result)
            } else {
                Ok(result.result)
            }
        })
    }
}

/// Core tool dispatcher routing every tool call through schema validation,
/// permission checks, test assertion integrity, pre/post SHA-256 snapshots,
/// optimistic concurrency (`FileVersionGuard`), real backends, secret redaction,
/// and durable execution journaling.
pub struct ToolDispatcher {
    cwd: PathBuf,
    permission_engine: PermissionEngine,
    prompt_handler: Option<Arc<dyn PromptHandler>>,
    journal: Option<Arc<Mutex<ExecutionJournal>>>,
    checkpoint_manager: Option<Arc<Mutex<CheckpointManager>>>,
    file_ops: Arc<Mutex<FileOpsContext>>,
    vector_index: Arc<Mutex<LocalVectorIndexBackend>>,
    mcp_manager: Option<Arc<tokio::sync::Mutex<McpManager>>>,
    subagent_provider: Option<Arc<dyn LlmProvider>>,
    registry: Arc<Mutex<ToolRegistry>>,
    allow_test_edits: bool,
}

impl ToolDispatcher {
    pub fn new(
        cwd: impl Into<PathBuf>,
        permission_engine: Option<PermissionEngine>,
        prompt_handler: Option<Arc<dyn PromptHandler>>,
        journal: Option<Arc<Mutex<ExecutionJournal>>>,
    ) -> Self {
        let cwd = cwd.into();
        let file_ops = Arc::new(Mutex::new(FileOpsContext::local(&cwd)));
        let vector_index = Arc::new(Mutex::new(LocalVectorIndexBackend::for_workspace(
            &cwd,
            LocalVectorIndexOptions::default(),
        )));
        Self {
            cwd,
            permission_engine: permission_engine.unwrap_or_default(),
            prompt_handler,
            journal,
            checkpoint_manager: None,
            file_ops,
            vector_index,
            mcp_manager: None,
            subagent_provider: None,
            registry: Arc::new(Mutex::new(ToolRegistry::new())),
            allow_test_edits: false,
        }
    }

    pub fn set_prompt_handler(&mut self, handler: Option<Arc<dyn PromptHandler>>) {
        self.prompt_handler = handler;
    }

    pub fn set_journal(&mut self, journal: Option<Arc<Mutex<ExecutionJournal>>>) {
        self.journal = journal;
    }

    pub fn set_checkpoint_manager(&mut self, cm: Option<Arc<Mutex<CheckpointManager>>>) {
        self.checkpoint_manager = cm;
    }

    pub fn set_mcp_manager(&mut self, mcp: Option<Arc<tokio::sync::Mutex<McpManager>>>) {
        self.mcp_manager = mcp;
    }

    pub fn set_subagent_provider(&mut self, provider: Option<Arc<dyn LlmProvider>>) {
        self.subagent_provider = provider;
    }

    pub fn set_tool_registry(&mut self, registry: Arc<Mutex<ToolRegistry>>) {
        self.registry = registry;
    }

    pub fn tool_registry(&self) -> Arc<Mutex<ToolRegistry>> {
        Arc::clone(&self.registry)
    }

    pub fn set_allow_test_edits(&mut self, allow: bool) {
        self.allow_test_edits = allow;
    }

    pub fn set_cloud_mode(&self, is_cloud: bool) {
        if let Ok(mut guard) = self.file_ops.lock() {
            guard.is_cloud = is_cloud;
            guard.block_unredactable_sensitive_files = is_cloud;
        }
    }

    pub fn set_cwd(&mut self, cwd: impl Into<PathBuf>) {
        let new_cwd = cwd.into();
        if new_cwd != self.cwd {
            self.cwd = new_cwd.clone();
            self.file_ops = Arc::new(Mutex::new(FileOpsContext::local(&new_cwd)));
            self.vector_index = Arc::new(Mutex::new(LocalVectorIndexBackend::for_workspace(
                &new_cwd,
                LocalVectorIndexOptions::default(),
            )));
        }
    }

    pub fn permission_engine(&self) -> &PermissionEngine {
        &self.permission_engine
    }

    pub fn permission_engine_mut(&mut self) -> &mut PermissionEngine {
        &mut self.permission_engine
    }

    pub fn file_ops(&self) -> Arc<Mutex<FileOpsContext>> {
        Arc::clone(&self.file_ops)
    }

    pub fn vector_index(&self) -> Arc<Mutex<LocalVectorIndexBackend>> {
        Arc::clone(&self.vector_index)
    }

    pub async fn request_approval(
        &self,
        tool_name: &str,
        args: &Map<String, Value>,
        reason: Option<&str>,
    ) -> bool {
        if let Some(handler) = &self.prompt_handler {
            handler.on_before_approval();
            handler.confirm_approval(tool_name, args, reason).await
        } else {
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_permission_decided(
        &self,
        call_id: &str,
        tool_name: &str,
        decision: PermissionDecision,
        allowed: bool,
        requires_prompt: bool,
        auto_approved: bool,
        reason: Option<&str>,
    ) {
        let Some(journal) = &self.journal else {
            return;
        };
        if let Ok(mut j) = journal.lock() {
            let payload = PermissionDecidedPayload {
                tool_call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                decision,
                allowed,
                requires_prompt,
                auto_approved,
                reason: reason.map(str::to_string),
            };
            let _ =
                j.record_typed_event(JournalEventType::PermissionDecided, &payload, Some(call_id));
        }
    }

    fn record_execution_started(&self, call_id: &str, tool_name: &str) {
        let Some(journal) = &self.journal else {
            return;
        };
        if let Ok(mut j) = journal.lock() {
            let start_time = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let payload = ToolExecutionStartedPayload {
                tool_call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                start_time,
            };
            let _ = j.record_typed_event(
                JournalEventType::ToolExecutionStarted,
                &payload,
                Some(call_id),
            );
        }
    }

    fn record_file_change(
        &self,
        call_id: &str,
        path: &str,
        before_hash: Option<&str>,
        after_hash: Option<&str>,
        changed: bool,
    ) {
        let Some(journal) = &self.journal else {
            return;
        };
        if let Ok(mut j) = journal.lock() {
            let payload = FileChangeRecordedPayload {
                tool_call_id: Some(call_id.to_string()),
                path: path.to_string(),
                before_hash: before_hash.map(str::to_string),
                after_hash: after_hash.map(str::to_string),
                changed,
            };
            let _ = j.record_typed_event(
                JournalEventType::FileChangeRecorded,
                &payload,
                Some(call_id),
            );
        }
    }

    fn record_execution_completed(
        &self,
        call_id: &str,
        tool_name: &str,
        status: ToolExecutionStatus,
        is_error: bool,
        duration_ms: u64,
        output_summary: &str,
    ) {
        let Some(journal) = &self.journal else {
            return;
        };
        if let Ok(mut j) = journal.lock() {
            let safe_summary = truncate_summary(&redact_secrets(output_summary), 500);
            let payload = ToolExecutionCompletedPayload {
                tool_call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                status,
                is_error,
                duration_ms,
                output_summary: safe_summary,
            };
            let _ = j.record_typed_event(
                JournalEventType::ToolExecutionCompleted,
                &payload,
                Some(call_id),
            );
        }
    }

    /// Dispatches a single tool invocation through validation, permissions, assertion
    /// integrity checks, snapshotting, real execution, secret redaction, and journaling.
    pub async fn dispatch(
        &self,
        tool: &ToolDefinitionSchema,
        raw_args: &Value,
        context: &AgentContext,
        call_id: &str,
        options: Option<&ToolDispatchOptions>,
        cancel: Option<&CancellationToken>,
    ) -> DurableToolResult {
        let started = Instant::now();
        let tool_name = tool.name.as_str();

        // STEP 0: Pre-dispatch cancellation check
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            let args_map = raw_args.as_object().cloned().unwrap_or_default();
            let duration_ms = started.elapsed().as_millis() as u64;
            let output = "Tool execution was cancelled before start.".to_string();
            self.record_execution_completed(
                call_id,
                tool_name,
                ToolExecutionStatus::Cancelled,
                true,
                duration_ms,
                &output,
            );
            return DurableToolResult {
                call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                arguments: args_map,
                status: DurableToolStatus::Cancelled,
                output,
                is_error: true,
                duration_ms,
                file_changes: None,
            };
        }

        // STEP 1: Schema Validation
        let validation = ToolSchemaValidator::validate(tool, raw_args);
        if !validation.valid {
            let mut args_map = Map::new();
            if let Some(obj) = raw_args.as_object() {
                args_map = obj.clone();
            } else {
                args_map.insert("raw".to_string(), raw_args.clone());
            }
            let output = format!(
                "[SCHEMA VALIDATION ERROR] Invalid arguments for tool \"{tool_name}\":\n- {}",
                validation.errors.join("\n- ")
            );
            let duration_ms = started.elapsed().as_millis() as u64;
            self.record_execution_completed(
                call_id,
                tool_name,
                ToolExecutionStatus::ValidationFailed,
                true,
                duration_ms,
                &format!("Invalid arguments: {}", validation.errors.join(", ")),
            );
            return DurableToolResult {
                call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                arguments: args_map,
                status: DurableToolStatus::ValidationFailed,
                output,
                is_error: true,
                duration_ms,
                file_changes: None,
            };
        }

        let clean_args: Map<String, Value> = raw_args.as_object().cloned().unwrap_or_default();
        let needs_approval = tool_needs_approval(tool_name, &clean_args);

        // STEP 2: Permission & Security Check
        let perm_eval = self.permission_engine.evaluate(
            tool_name,
            needs_approval,
            &clean_args,
            context,
            options,
        );
        let is_auto_approve = options
            .and_then(|o| o.auto_approve)
            .unwrap_or(context.auto_approve);

        if !perm_eval.allowed {
            let reason = perm_eval.reason.clone().unwrap_or_else(|| {
                format!("Permission denied: Tool \"{tool_name}\" execution blocked.")
            });
            self.record_permission_decided(
                call_id,
                tool_name,
                PermissionDecision::Deny,
                false,
                perm_eval.requires_prompt.unwrap_or(false),
                is_auto_approve,
                Some(&reason),
            );
            let duration_ms = started.elapsed().as_millis() as u64;
            self.record_execution_completed(
                call_id,
                tool_name,
                ToolExecutionStatus::PermissionDenied,
                true,
                duration_ms,
                &reason,
            );
            return DurableToolResult {
                call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                arguments: clean_args,
                status: DurableToolStatus::PermissionDenied,
                output: reason,
                is_error: true,
                duration_ms,
                file_changes: None,
            };
        }

        // STEP 3: User confirmation if required (fails closed if prompt handler missing)
        let is_unredactable_secret = perm_eval
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("cannot be safely redacted"));
        let needs_user_prompt =
            perm_eval.requires_prompt == Some(true) && (is_unredactable_secret || !is_auto_approve);

        if needs_user_prompt {
            let Some(handler) = &self.prompt_handler else {
                let msg = format!(
                    "Permission Denied: Tool \"{tool_name}\" requires user approval, but approval is unavailable (no prompt handler configured)."
                );
                self.record_permission_decided(
                    call_id,
                    tool_name,
                    PermissionDecision::Ask,
                    false,
                    true,
                    false,
                    Some("Approval handler unavailable"),
                );
                let duration_ms = started.elapsed().as_millis() as u64;
                self.record_execution_completed(
                    call_id,
                    tool_name,
                    ToolExecutionStatus::PermissionDenied,
                    true,
                    duration_ms,
                    "Approval unavailable",
                );
                return DurableToolResult {
                    call_id: call_id.to_string(),
                    tool_name: tool_name.to_string(),
                    arguments: clean_args,
                    status: DurableToolStatus::PermissionDenied,
                    output: msg,
                    is_error: true,
                    duration_ms,
                    file_changes: None,
                };
            };

            handler.on_before_approval();
            let approved = handler
                .confirm_approval(tool_name, &clean_args, perm_eval.reason.as_deref())
                .await;
            self.record_permission_decided(
                call_id,
                tool_name,
                PermissionDecision::Ask,
                approved,
                true,
                false,
                Some(if approved {
                    "User approved"
                } else {
                    "User rejected"
                }),
            );
            if !approved {
                let msg = format!("Execution of \"{tool_name}\" was rejected by user.");
                let duration_ms = started.elapsed().as_millis() as u64;
                self.record_execution_completed(
                    call_id,
                    tool_name,
                    ToolExecutionStatus::PermissionDenied,
                    true,
                    duration_ms,
                    "Rejected by user",
                );
                return DurableToolResult {
                    call_id: call_id.to_string(),
                    tool_name: tool_name.to_string(),
                    arguments: clean_args,
                    status: DurableToolStatus::PermissionDenied,
                    output: msg,
                    is_error: true,
                    duration_ms,
                    file_changes: None,
                };
            }
        } else {
            self.record_permission_decided(
                call_id,
                tool_name,
                PermissionDecision::Allow,
                true,
                false,
                is_auto_approve,
                Some("Auto-approved or allowed by policy"),
            );
        }

        // STEP 3.5: Test assertion integrity guard
        let cwd_path = Path::new(&context.cwd);
        let allow_test_edits = self.allow_test_edits
            || self
                .permission_engine
                .policy()
                .allow_test_edits
                .unwrap_or(false)
            || context.allow_test_edits.unwrap_or(false);
        if is_file_mutation_tool(tool_name) {
            if let Some(violation_msg) =
                check_test_assertion_guard(tool_name, &clean_args, cwd_path, allow_test_edits)
            {
                let duration_ms = started.elapsed().as_millis() as u64;
                self.record_execution_completed(
                    call_id,
                    tool_name,
                    ToolExecutionStatus::PermissionDenied,
                    true,
                    duration_ms,
                    &violation_msg,
                );
                return DurableToolResult {
                    call_id: call_id.to_string(),
                    tool_name: tool_name.to_string(),
                    arguments: clean_args,
                    status: DurableToolStatus::Blocked,
                    output: violation_msg,
                    is_error: true,
                    duration_ms,
                    file_changes: None,
                };
            }
        }

        // STEP 3.6: Deterministic lifecycle hooks (pre_tool) from .locode/hooks.json
        let hooks_cfg = match load_hooks_config(cwd_path) {
            Ok(cfg) => cfg,
            Err(msg) => {
                let duration_ms = started.elapsed().as_millis() as u64;
                self.record_execution_completed(
                    call_id,
                    tool_name,
                    ToolExecutionStatus::PermissionDenied,
                    true,
                    duration_ms,
                    &msg,
                );
                return DurableToolResult {
                    call_id: call_id.to_string(),
                    tool_name: tool_name.to_string(),
                    arguments: clean_args,
                    status: DurableToolStatus::Blocked,
                    output: format!("[HOOK CONFIG ERROR] {msg}"),
                    is_error: true,
                    duration_ms,
                    file_changes: None,
                };
            }
        };
        let pre_hook_file = clean_args.get("path").and_then(Value::as_str);
        if let Some(ref cfg) = hooks_cfg {
            let pre_results =
                run_matching_hooks(cfg, cwd_path, HookEvent::PreTool, tool_name, pre_hook_file)
                    .await;
            if let Some(failed) = pre_results.into_iter().find(|r| !r.passed) {
                let msg = format!(
                    "[PRE-TOOL HOOK BLOCKED: {}] {}",
                    failed.name,
                    if failed.output.is_empty() {
                        format!("exited with {:?}", failed.exit_code)
                    } else {
                        failed.output
                    }
                );
                let duration_ms = started.elapsed().as_millis() as u64;
                self.record_execution_completed(
                    call_id,
                    tool_name,
                    ToolExecutionStatus::PermissionDenied,
                    true,
                    duration_ms,
                    &msg,
                );
                return DurableToolResult {
                    call_id: call_id.to_string(),
                    tool_name: tool_name.to_string(),
                    arguments: clean_args,
                    status: DurableToolStatus::Blocked,
                    output: msg,
                    is_error: true,
                    duration_ms,
                    file_changes: None,
                };
            }
        }

        // STEP 4: Pre-execution File Snapshots & Checkpoint Hook
        let mutation_paths = extract_mutation_paths(tool_name, &clean_args);
        let mut pre_snapshots: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
        for p in &mutation_paths {
            let full = resolve_join(cwd_path, p);
            match fs::read_to_string(&full) {
                Ok(content) => {
                    let hash = sha256_hex(content.as_bytes());
                    pre_snapshots.insert(p.clone(), (Some(content), Some(hash)));
                }
                Err(_) => {
                    pre_snapshots.insert(p.clone(), (None, None));
                }
            }
            if let Some(cm) = &self.checkpoint_manager {
                if let Ok(mut guard) = cm.lock() {
                    let _ = guard.record_pre_edit_file(p);
                }
            }
        }

        // STEP 5: Tool Execution
        self.record_execution_started(call_id, tool_name);
        if let Some(handler) = &self.prompt_handler {
            handler.on_execution_started(tool_name, &clean_args);
        }

        if cancel.is_some_and(CancellationToken::is_cancelled) {
            let duration_ms = started.elapsed().as_millis() as u64;
            let output = "Tool execution was cancelled before start.".to_string();
            self.record_execution_completed(
                call_id,
                tool_name,
                ToolExecutionStatus::Cancelled,
                true,
                duration_ms,
                &output,
            );
            return DurableToolResult {
                call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                arguments: clean_args,
                status: DurableToolStatus::Cancelled,
                output,
                is_error: true,
                duration_ms,
                file_changes: None,
            };
        }

        let exec_result = self
            .execute_backend(tool_name, &clean_args, context, cancel)
            .await;

        let is_cloud = context.provider.is_some_and(ProviderType::is_cloud);
        let raw_output = exec_result.result;
        let mut output = if is_cloud {
            redact_secrets(&raw_output)
        } else {
            raw_output
        };
        let is_error = exec_result.is_error == Some(true);

        // STEP 6: Post-execution File Snapshots & Hash Verification
        let mut primary_change: Option<FileChangeRecord> = None;
        let mut recorded_changes: Vec<(String, Option<String>, Option<String>)> = Vec::new();

        for p in &mutation_paths {
            let full = resolve_join(cwd_path, p);
            let (before_content, before_hash) = pre_snapshots.remove(p).unwrap_or((None, None));
            let (after_content, after_hash) = match fs::read_to_string(&full) {
                Ok(c) => {
                    let h = sha256_hex(c.as_bytes());
                    (Some(c), Some(h))
                }
                Err(_) => (None, None),
            };
            let changed = before_hash != after_hash;
            if changed {
                recorded_changes.push((p.clone(), before_hash.clone(), after_hash.clone()));
            }
            let should_record_primary = matches!(
                tool_name,
                "edit_file" | "write_file" | "multi_edit_file" | "delete_file"
            );
            if should_record_primary {
                let candidate = FileChangeRecord {
                    path: p.clone(),
                    changed,
                    content_before: before_content,
                    content_after: after_content,
                    hash_before: before_hash,
                    hash_after: after_hash,
                };
                match &primary_change {
                    None => primary_change = Some(candidate),
                    Some(existing) if !existing.changed && changed => {
                        primary_change = Some(candidate);
                    }
                    _ => {}
                }
            }
        }

        let duration_ms = started.elapsed().as_millis() as u64;
        for (p, bh, ah) in &recorded_changes {
            self.record_file_change(call_id, p, bh.as_deref(), ah.as_deref(), true);
        }

        // STEP 6.5: Deterministic post_edit / on_failure lifecycle hooks
        if let Some(ref cfg) = hooks_cfg {
            if !recorded_changes.is_empty() && !is_error {
                for (changed_path, _, _) in &recorded_changes {
                    let post_res = run_matching_hooks(
                        cfg,
                        cwd_path,
                        HookEvent::PostEdit,
                        tool_name,
                        Some(changed_path.as_str()),
                    )
                    .await;
                    for r in post_res {
                        if !r.passed {
                            output.push_str(&format!(
                                "\n[POST-EDIT HOOK FAILED: {}] {}",
                                r.name,
                                if r.output.is_empty() {
                                    format!("exited with {:?}", r.exit_code)
                                } else {
                                    r.output
                                }
                            ));
                        }
                    }
                }
            } else if is_error {
                let fail_res = run_matching_hooks(
                    cfg,
                    cwd_path,
                    HookEvent::OnFailure,
                    tool_name,
                    pre_hook_file,
                )
                .await;
                for r in fail_res {
                    if !r.output.is_empty() {
                        output.push_str(&format!("\n[ON-FAILURE HOOK: {}] {}", r.name, r.output));
                    }
                }
            }
        }

        let was_cancelled = cancel.is_some_and(CancellationToken::is_cancelled) && is_error;
        let (durable_status, journal_status) = if was_cancelled {
            (DurableToolStatus::Cancelled, ToolExecutionStatus::Cancelled)
        } else if is_error {
            (
                DurableToolStatus::ExecutionError,
                ToolExecutionStatus::ExecutionError,
            )
        } else {
            (DurableToolStatus::Success, ToolExecutionStatus::Success)
        };

        self.record_execution_completed(
            call_id,
            tool_name,
            journal_status,
            is_error,
            duration_ms,
            &output,
        );

        DurableToolResult {
            call_id: call_id.to_string(),
            tool_name: tool_name.to_string(),
            arguments: clean_args,
            status: durable_status,
            output,
            is_error,
            duration_ms,
            file_changes: primary_change,
        }
    }

    async fn execute_backend(
        &self,
        tool_name: &str,
        args: &Map<String, Value>,
        context: &AgentContext,
        cancel: Option<&CancellationToken>,
    ) -> ToolResult {
        let args_val = Value::Object(args.clone());
        let cwd = Path::new(&context.cwd);

        match tool_name {
            "view_file" => match serde_json::from_value::<ViewFileArgs>(args_val) {
                Ok(parsed) => match self.file_ops.lock() {
                    Ok(mut guard) => file_ops::view_file(&parsed, &mut guard),
                    Err(_) => err_result("file ops lock poisoned"),
                },
                Err(e) => err_result(format!("Invalid view_file arguments: {e}")),
            },
            "batch_read_files" => match serde_json::from_value::<BatchReadFilesArgs>(args_val) {
                Ok(parsed) => match self.file_ops.lock() {
                    Ok(mut guard) => file_ops::batch_read_files(&parsed, &mut guard),
                    Err(_) => err_result("file ops lock poisoned"),
                },
                Err(e) => err_result(format!("Invalid batch_read_files arguments: {e}")),
            },
            "write_file" => match serde_json::from_value::<WriteFileArgs>(args_val) {
                Ok(parsed) => {
                    let mut guard = match self.file_ops.lock() {
                        Ok(g) => g,
                        Err(_) => return err_result("file ops lock poisoned"),
                    };
                    if let Some(cm) = &self.checkpoint_manager {
                        if let Ok(mut cm_guard) = cm.lock() {
                            return file_ops::write_file(&parsed, &mut guard, Some(&mut cm_guard));
                        }
                    }
                    file_ops::write_file(&parsed, &mut guard, None)
                }
                Err(e) => err_result(format!("Invalid write_file arguments: {e}")),
            },
            "edit_file" => match serde_json::from_value::<EditFileArgs>(args_val) {
                Ok(parsed) => {
                    let mut guard = match self.file_ops.lock() {
                        Ok(g) => g,
                        Err(_) => return err_result("file ops lock poisoned"),
                    };
                    if let Some(cm) = &self.checkpoint_manager {
                        if let Ok(mut cm_guard) = cm.lock() {
                            return file_ops::edit_file(&parsed, &mut guard, Some(&mut cm_guard));
                        }
                    }
                    file_ops::edit_file(&parsed, &mut guard, None)
                }
                Err(e) => err_result(format!("Invalid edit_file arguments: {e}")),
            },
            "multi_edit_file" => match serde_json::from_value::<MultiEditFileArgs>(args_val) {
                Ok(parsed) => {
                    let mut guard = match self.file_ops.lock() {
                        Ok(g) => g,
                        Err(_) => return err_result("file ops lock poisoned"),
                    };
                    if let Some(cm) = &self.checkpoint_manager {
                        if let Ok(mut cm_guard) = cm.lock() {
                            return file_ops::multi_edit_file(
                                &parsed,
                                &mut guard,
                                Some(&mut cm_guard),
                            );
                        }
                    }
                    file_ops::multi_edit_file(&parsed, &mut guard, None)
                }
                Err(e) => err_result(format!("Invalid multi_edit_file arguments: {e}")),
            },
            "list_dir" => match serde_json::from_value::<ListDirArgs>(args_val) {
                Ok(parsed) => search::list_dir(&parsed, cwd),
                Err(e) => err_result(format!("Invalid list_dir arguments: {e}")),
            },
            "search_code" => match serde_json::from_value::<SearchCodeArgs>(args_val) {
                Ok(parsed) => search::search_code(&parsed, cwd),
                Err(e) => err_result(format!("Invalid search_code arguments: {e}")),
            },
            "semantic_search" => match serde_json::from_value::<SemanticSearchArgs>(args_val) {
                Ok(parsed) => match self.vector_index.lock() {
                    Ok(mut guard) => execute_semantic_search(&mut *guard, &parsed),
                    Err(_) => err_result("vector index lock poisoned"),
                },
                Err(e) => err_result(format!("Invalid semantic_search arguments: {e}")),
            },
            "run_command" => match serde_json::from_value::<RunCommandArgs>(args_val) {
                Ok(parsed) => {
                    let handler = self.prompt_handler.clone();
                    let progress_cb = handler.as_ref().map(|h| {
                        let h = Arc::clone(h);
                        move |p: CommandProgress| h.on_progress(p)
                    });
                    let runtime = RunCommandRuntime {
                        cancel: cancel.cloned(),
                        on_progress: progress_cb
                            .as_ref()
                            .map(|cb| cb as &(dyn Fn(CommandProgress) + Send + Sync)),
                    };
                    terminal::run_command(&parsed, context, &runtime).await
                }
                Err(e) => err_result(format!("Invalid run_command arguments: {e}")),
            },
            "fetch_web" => match serde_json::from_value::<FetchWebArgs>(args_val) {
                Ok(parsed) => web::fetch_web(&parsed).await,
                Err(e) => err_result(format!("Invalid fetch_web arguments: {e}")),
            },
            "search_web" => match serde_json::from_value::<SearchWebArgs>(args_val) {
                Ok(parsed) => web::search_web(&parsed).await,
                Err(e) => err_result(format!("Invalid search_web arguments: {e}")),
            },
            "delegate_task" => {
                let parsed: DelegateTaskArgs = match serde_json::from_value(args_val) {
                    Ok(p) => p,
                    Err(e) => return err_result(format!("Invalid delegate_task arguments: {e}")),
                };
                let Some(provider) = self.subagent_provider.clone() else {
                    return err_result(
                        "delegate_task requires a configured subagent LLM provider.",
                    );
                };
                let runner_role = match parsed.role {
                    ToolSubagentRole::Explorer => RunnerSubagentRole::Explorer,
                    ToolSubagentRole::Architect => RunnerSubagentRole::Architect,
                    ToolSubagentRole::Verifier => RunnerSubagentRole::Verifier,
                };
                let approval_handler = self.prompt_handler.as_ref().map(|h| {
                    Arc::new(PromptApprovalAdapter {
                        handler: Arc::clone(h),
                    }) as Arc<dyn ApprovalHandler>
                });
                let config = SubagentSessionConfig {
                    role: runner_role,
                    objective: parsed.prompt.clone(),
                    context: context.clone(),
                    // Strict parent policy inheritance: never hardcode auto_approve=true.
                    auto_approve: Some(context.auto_approve),
                    approval_handler,
                    max_steps: Some(clamp_max_steps(parsed.max_steps) as usize),
                    max_context_tokens: None,
                    max_tokens_budget: None,
                    max_summary_chars: None,
                    max_tool_output_chars: None,
                    allowed_tools: None,
                    initial_context: None,
                    parent_session_id: self
                        .journal
                        .as_ref()
                        .and_then(|j| j.lock().ok().map(|g| g.session_id().to_string())),
                    event_sink: None,
                };
                let sub_exec = DispatcherSubagentExecutor {
                    cwd: self.cwd.clone(),
                    file_ops: Arc::clone(&self.file_ops),
                    vector_index: Arc::clone(&self.vector_index),
                    registry: Arc::clone(&self.registry),
                    cancel: cancel.cloned(),
                };
                let outcome = SubagentRunner::run(config, provider.as_ref(), &sub_exec).await;
                let tool_outcome = ToolSubagentOutcome {
                    role: parsed.role,
                    summary: outcome.summary,
                    findings: outcome.findings,
                    inspected_files: outcome.inspected_files,
                    suggested_actions: outcome.suggested_actions,
                    steps_used: outcome.steps_used as u32,
                    duration_ms: outcome.duration_ms,
                };
                ToolResult {
                    result: format_subagent_outcome(&tool_outcome),
                    is_error: if outcome.success { None } else { Some(true) },
                }
            }
            "get_diagnostics" => match serde_json::from_value::<GetDiagnosticsArgs>(args_val) {
                Ok(parsed) => diagnostics::get_diagnostics(&parsed, cwd, cancel).await,
                Err(e) => err_result(format!("Invalid get_diagnostics arguments: {e}")),
            },
            name if worktree::is_worktree_tool(name) => {
                worktree::dispatch_worktree_tool(name, args_val, cwd)
            }
            other => {
                if let Some(mcp) = &self.mcp_manager {
                    let guard = mcp.lock().await;
                    match guard.call_tool(other, Value::Object(args.clone())).await {
                        Ok(res) => res,
                        Err(err) => err_result(format!("MCP tool \"{other}\" failed: {err}")),
                    }
                } else {
                    err_result(format!("Tool \"{other}\" is not registered."))
                }
            }
        }
    }
}

fn err_result(msg: impl Into<String>) -> ToolResult {
    ToolResult {
        result: msg.into(),
        is_error: Some(true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::permission_engine::PermissionPolicy;
    use crate::tools::index::{edit_file_schema, view_file_schema, write_file_schema};
    use serde_json::json;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "locode-dispatcher-{label}-{}-{nonce}",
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

    struct FixedPrompt(AtomicBool);
    impl PromptHandler for FixedPrompt {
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

    fn make_ctx(cwd: &Path, auto_approve: bool, interactive: Option<bool>) -> AgentContext {
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: cwd.to_string_lossy().into_owned(),
            auto_approve,
            allow_test_edits: None,
            model: "test-model".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: Some(ProviderType::Ollama),
            api_base: None,
            api_key: None,
            num_ctx: Some(8192),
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

    #[tokio::test]
    async fn approval_gate_deny_allow_and_fail_closed_noninteractive() {
        let tmp = TempDir::new("approval");
        let tool = write_file_schema();

        // 1. Fail-closed when non-interactive and auto_approve=false
        let dispatcher = ToolDispatcher::new(&tmp.0, None, None, None);
        let ctx = make_ctx(&tmp.0, false, Some(false));
        let denied = dispatcher
            .dispatch(
                &tool,
                &json!({ "path": "a.txt", "content": "hi" }),
                &ctx,
                "c1",
                None,
                None,
            )
            .await;
        assert_eq!(denied.status, DurableToolStatus::PermissionDenied);
        assert!(denied.is_error);
        assert!(!tmp.0.join("a.txt").exists());

        // 2. Deny via interactive prompt handler
        let deny_handler = Arc::new(FixedPrompt(AtomicBool::new(false)));
        let dispatcher_deny = ToolDispatcher::new(&tmp.0, None, Some(deny_handler), None);
        let ctx_int = make_ctx(&tmp.0, false, Some(true));
        let rejected = dispatcher_deny
            .dispatch(
                &tool,
                &json!({ "path": "a.txt", "content": "hi" }),
                &ctx_int,
                "c2",
                None,
                None,
            )
            .await;
        assert_eq!(rejected.status, DurableToolStatus::PermissionDenied);
        assert!(!tmp.0.join("a.txt").exists());

        // 3. Allow via interactive prompt handler
        let allow_handler = Arc::new(FixedPrompt(AtomicBool::new(true)));
        let dispatcher_allow = ToolDispatcher::new(&tmp.0, None, Some(allow_handler), None);
        let ok = dispatcher_allow
            .dispatch(
                &tool,
                &json!({ "path": "a.txt", "content": "hello" }),
                &ctx_int,
                "c3",
                None,
                None,
            )
            .await;
        assert_eq!(ok.status, DurableToolStatus::Success);
        assert_eq!(
            fs::read_to_string(tmp.0.join("a.txt")).expect("read"),
            "hello"
        );
        assert!(ok.file_changes.as_ref().is_some_and(|fc| fc.changed));
    }

    #[tokio::test]
    async fn blocks_test_assertion_tampering_and_read_only_policy() {
        let tmp = TempDir::new("guards");
        let test_file = tmp.0.join("tests/sample.test.ts");
        fs::create_dir_all(test_file.parent().expect("parent")).expect("mkdir");
        fs::write(
            &test_file,
            "test('adds', () => {\n  expect(add(1, 2)).toBe(3);\n});\n",
        )
        .expect("write test");

        let dispatcher = ToolDispatcher::new(&tmp.0, None, None, None);
        let ctx = make_ctx(&tmp.0, true, Some(false));
        let blocked = dispatcher
            .dispatch(
                &edit_file_schema(),
                &json!({
                    "path": "tests/sample.test.ts",
                    "target_content": "expect(add(1, 2)).toBe(3);",
                    "replacement_content": "expect(true).toBe(true);"
                }),
                &ctx,
                "c1",
                None,
                None,
            )
            .await;
        assert_eq!(blocked.status, DurableToolStatus::Blocked);
        assert!(blocked.is_error);

        let ro_engine = PermissionEngine::new(PermissionPolicy {
            read_only: Some(true),
            ..Default::default()
        });
        let ro_dispatcher = ToolDispatcher::new(&tmp.0, Some(ro_engine), None, None);
        let ro_blocked = ro_dispatcher
            .dispatch(
                &write_file_schema(),
                &json!({ "path": "new.txt", "content": "nope" }),
                &ctx,
                "c2",
                None,
                None,
            )
            .await;
        assert_eq!(ro_blocked.status, DurableToolStatus::PermissionDenied);
    }

    #[tokio::test]
    async fn view_and_edit_update_version_guard_and_redact_cloud_secrets() {
        let tmp = TempDir::new("redact");
        let secret = ["sk", "ant", "supersecretvalue1234567890"].join("-");
        fs::write(tmp.0.join("cfg.env"), format!("API_KEY={secret}\n")).expect("write");

        let dispatcher = ToolDispatcher::new(&tmp.0, None, None, None);
        let mut ctx = make_ctx(&tmp.0, true, Some(false));
        ctx.provider = Some(ProviderType::Openai);
        dispatcher.set_cloud_mode(true);

        let res = dispatcher
            .dispatch(
                &view_file_schema(),
                &json!({ "path": "cfg.env" }),
                &ctx,
                "c1",
                None,
                None,
            )
            .await;
        assert_eq!(res.status, DurableToolStatus::Success);
        assert!(!res.output.contains(&secret));
    }

    #[tokio::test]
    async fn multi_edit_file_populates_file_changes_and_rejects_pathless_assertion_bypass() {
        let tmp = TempDir::new("multi-edit-fc");
        let a = tmp.0.join("a.txt");
        let b = tmp.0.join("b.txt");
        fs::write(&a, "hello a\n").expect("write a");
        fs::write(&b, "hello b\n").expect("write b");

        let dispatcher = ToolDispatcher::new(&tmp.0, None, None, None);
        let ctx = make_ctx(&tmp.0, true, Some(false));
        let schema = crate::tools::index::ToolRegistry::new()
            .get("multi_edit_file")
            .expect("multi_edit_file schema")
            .clone();

        let ok = dispatcher
            .dispatch(
                &schema,
                &json!({
                    "files": [
                        { "path": "a.txt", "edits": [{ "target_content": "hello a", "replacement_content": "hello a" }] },
                        { "path": "b.txt", "edits": [{ "target_content": "hello b", "replacement_content": "updated b" }] }
                    ]
                }),
                &ctx,
                "mc1",
                None,
                None,
            )
            .await;
        assert_eq!(ok.status, DurableToolStatus::Success, "{}", ok.output);
        let fc = ok
            .file_changes
            .expect("expected file_changes for multi_edit_file");
        assert!(fc.changed);
        assert_eq!(fc.path, "b.txt");

        // Pathless hunk must not silently bypass TestAssertionGuard for test files in the same batch.
        let blocked = check_test_assertion_guard(
            "multi_edit_file",
            json!({
                "edits": [
                    { "target_content": "a", "replacement_content": "b" }
                ]
            })
            .as_object()
            .expect("obj"),
            &tmp.0,
            false,
        );
        assert!(blocked.is_some());
    }
}

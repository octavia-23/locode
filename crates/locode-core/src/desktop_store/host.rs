//! Complete in-process `DesktopHost` porting `desktop/agent.ts` (`FP-D01`).
//!
//! Replaces the `node.exe` / `agent.mjs` stdio JSONL sidecar with direct in-process
//! dispatch across all 13 RPC handler groups (101 `op` cases) and all 14 non-RPC
//! lifecycle request types, preserving exact event names and JSON payload shapes
//! emitted on Tauri event channel `"agent"`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use serde_json::{json, Map, Value};
use tokio::sync::{oneshot, Mutex as AsyncMutex, Notify};
use url::Url;

use crate::agent::loop_runner::{AgentEvent, AgentEventSink, AgentLoop};
use crate::agent::small_model::AgentTaskMode;
use crate::agent::vector_index::{LocalVectorIndex, LocalVectorIndexOptions, VectorSearchOptions};
use crate::config::home_dir;
use crate::desktop_store::changes::{
    accept_or_reject_hunk, apply_hunk_selection, changes as compute_patch_data,
    detect_external_modification, group_changes_by_task, list_task_checkpoints,
    parse_unified_hunks_diff, parse_unified_hunks_pair, prune_snapshots_policy,
    restore_task_checkpoint, save_task_checkpoint, ChangeRecord, ExpectedContent,
    ExpectedFileState, HunkApplyContext, HunkDecision, HunkDecisions, PatchData,
};
use crate::desktop_store::demos::{check_demo, create_demo};
use crate::desktop_store::diagnostics::{
    export_diagnostic_bundle, DiagnosticActiveModel, DiagnosticHardware, DiagnosticInput,
};
use crate::desktop_store::git::{self, DiffOptions, LogOptions};
use crate::desktop_store::image_formats::image_mime_from_path;
use crate::desktop_store::memory::{OptimizationMode, TensorLayoutSummary};
use crate::desktop_store::metrics::{
    clear_metrics, compare_configs, export_metrics, query_metrics, record_metric,
    summarize_by_model, ExportFormat, InferenceMetricInput, MetricFilter,
};
use crate::desktop_store::prompts::{
    delete_prompt_template, duplicate_prompt_template, list_prompt_templates,
    render_prompt_template, save_prompt_template, toggle_pin_prompt_template, PromptCategory,
    RenderPromptVars, SavePromptTemplateInput,
};
use crate::desktop_store::terminal::{
    detect_listening_ports, detect_shell_profiles, StartSessionRequest, TerminalEvent,
    TerminalManager,
};
use crate::desktop_store::workspace::{
    create_directory, create_file, delete_entry, delete_snapshot, inspect_file, list_files,
    list_pinned_files, list_snapshots, move_entry, pin_file, prune_snapshots, read_code,
    read_image_preview, rename_entry, replace_in_workspace, restore_snapshot, reveal_in_explorer,
    save_file, save_snapshot, search_workspace, set_pinned_files, strip_verbatim_prefix,
    unpin_file, ListFilesOptions, PrunePolicy, ReplaceOptions, SaveFileOptions, SearchOptions,
    Snapshot, WorkspaceError,
};
use crate::engine::tool_dispatcher::PromptHandler;
use crate::memory::{
    delete_instruction_file, generate_uuid_v4, load_instruction_files, save_instruction_file,
    LoadInstructionOptions, MemorySource, ProjectMemory, ProjectMemoryKind, SaveMemoryEntryInput,
    EDITABLE_INSTRUCTION_FILES,
};
use crate::providers::factory::SUPPORTED_PROVIDERS;
use crate::runtime::calibration::{
    calibrate_with_measure, parse_completion_timings, CalibrateModelInput, CalibrationError,
    Profile,
};
use crate::runtime::catalog::{
    find_catalog_entry_by_path, resolve_context, resolve_thinking, EngineConfig, QuantFit,
    ThinkingLevel, CATALOG,
};
use crate::runtime::cuda_runtime::{
    get_cuda_runtime_status, install_cuda_runtime, remove_cuda_runtime, InstallCudaOptions,
};
use crate::runtime::discovery::{
    default_model_search_dirs, discover_local_models, CatalogMatch, DiscoveryHardware as ScanHw,
    DiscoveryHooks, DiscoveryScanOptions, QuantFit as ScanQuantFit,
};
use crate::runtime::local::{ActiveModelInfo, LocalLoadRequest, LocalModelController};
use crate::runtime::manager::{chat_completions_url, CancelSignal};
use crate::runtime::recommendations::{
    evaluate_fit, rank_quants, recommend_catalog_models, ArchitectureMap, DiscoveryHardware,
    GgufArchitectureHint,
};
use crate::runtime::strata::{
    discover_strata_runtime, inspect_strata_pack, prepare_strata_pack, select_inference_engine,
    InferenceEngineId, PreferredInferenceEngine, StrataSelectionInput,
};
use crate::secret_redactor::redact_secrets;
use crate::security::resolve_safe_path;
use crate::tools::terminal::CancellationToken;
use crate::types::{
    AgentContext, ChatImage, CommandProgress, ProviderType, ThinkingLevel as CoreThinkingLevel,
};
use crate::util::write_file_atomic;
use crate::version::LOCODE_VERSION;

const MAX_IMAGE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_CHATS_BYTES: usize = 32 * 1024 * 1024;
const MAX_RULE_BYTES: usize = 256 * 1024;
const MAX_WORKER_LOGS: usize = 200;
const MAX_RETAINED_CONTEXT_AGENTS: usize = 3;
const DEFAULT_OLLAMA_ENDPOINT: &str = "http://127.0.0.1:11434";
const EXIT_MONITOR_INTERVAL: Duration = Duration::from_secs(3);
const CHAT_IMAGE_MIMES: &[&str] = &["image/png", "image/jpeg", "image/webp", "image/gif"];

/// Canonical list of the 13 RPC handler group keys supported by [`DesktopHost`].
pub const RPC_HANDLER_KEYS: &[&str] = &[
    "workspace",
    "git",
    "changes",
    "terminal",
    "inference",
    "discovery",
    "metrics",
    "diagnostics",
    "prompts",
    "memory",
    "vector",
    "context",
    "chats",
];

/// Canonical list of the 14 non-RPC request types supported by [`DesktopHost`].
pub const NON_RPC_REQUEST_TYPES: &[&str] = &[
    "init",
    "refreshLibrary",
    "benchmark",
    "cancelBenchmark",
    "demo",
    "load",
    "cancelLoad",
    "unload",
    "run",
    "models",
    "cancel",
    "answer",
    "allowImage",
    "readImage",
];

/// Callback receiving JSON event payloads equivalent to `LOCODE:{...}` frames
/// (emitted on Tauri channel `"agent"`).
pub type HostEventSink = Arc<dyn Fn(Value) + Send + Sync>;

/// Structured RPC error preserving `WorkspaceConflictError` fields.
#[derive(Debug)]
pub struct RpcError {
    pub message: String,
    pub code: Option<&'static str>,
    pub path: Option<String>,
    pub current_mtime_ms: Option<f64>,
    pub current_hash: Option<String>,
}

impl RpcError {
    fn msg(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
            path: None,
            current_mtime_ms: None,
            current_hash: None,
        }
    }

    fn from_workspace(err: WorkspaceError) -> Self {
        match err {
            WorkspaceError::Conflict {
                message,
                path,
                current_mtime_ms,
                current_hash,
            } => Self {
                message,
                code: Some("CONFLICT"),
                path: Some(path),
                current_mtime_ms,
                current_hash,
            },
            other => Self::msg(other.to_string()),
        }
    }
}

impl<E: std::fmt::Display> From<E> for RpcError {
    fn from(err: E) -> Self {
        Self::msg(err.to_string())
    }
}

pub type RpcResult<T> = Result<T, RpcError>;

struct ActiveTask {
    id: String,
    cancel: CancellationToken,
    load_cancel: CancelSignal,
}

#[derive(Default)]
struct HostState {
    current: Option<ActiveTask>,
    current_gen: u64,
    loading: Option<CancelSignal>,
    loading_gen: u64,
    measuring: Option<CancelSignal>,
    measuring_gen: u64,
    measured: bool,
    cuda_install_in_flight: bool,
    approvals: HashMap<String, oneshot::Sender<bool>>,
    allowed_image_paths: HashSet<String>,
    context_agents: Vec<(String, Arc<AsyncMutex<AgentLoop>>)>,
    last_context_chat_id: Option<String>,
    vector_indexes: HashMap<String, Arc<AsyncMutex<LocalVectorIndex>>>,
    model_architectures: ArchitectureMap,
    recent_worker_logs: VecDeque<String>,
}

struct CudaInstallGuard<'a>(&'a Mutex<HostState>);

impl Drop for CudaInstallGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.0.lock() {
            state.cuda_install_in_flight = false;
        }
    }
}

struct LoadingGuard<'a> {
    state: &'a Mutex<HostState>,
    generation: u64,
}

impl LoadingGuard<'_> {
    fn clear(&self) {
        if let Ok(mut state) = self.state.lock() {
            if state.loading_gen == self.generation {
                state.loading = None;
            }
        }
    }
}

impl Drop for LoadingGuard<'_> {
    fn drop(&mut self) {
        self.clear();
    }
}

struct MeasuringGuard<'a> {
    state: &'a Mutex<HostState>,
    generation: u64,
}

impl Drop for MeasuringGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            if state.measuring_gen == self.generation {
                state.measuring = None;
            }
        }
    }
}

struct ActiveTaskGuard<'a> {
    state: &'a Mutex<HostState>,
    generation: u64,
}

impl Drop for ActiveTaskGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            if state.current_gen == self.generation {
                state.current = None;
            }
        }
    }
}

/// In-process desktop engine host replacing the legacy Node.js sidecar.
pub struct DesktopHost {
    data_dir: PathBuf,
    bundled_server: PathBuf,
    emitter: HostEventSink,
    http: reqwest::Client,
    local: Arc<LocalModelController>,
    terminal: Arc<TerminalManager>,
    state: Mutex<HostState>,
    shutting_down: AtomicBool,
    shutdown_notify: Notify,
}

impl DesktopHost {
    /// Constructs a new [`DesktopHost`] backed by `data_dir`, `bundled_server`, and
    /// an event sink receiving serialized `"agent"` payloads.
    pub fn new(data_dir: PathBuf, bundled_server: PathBuf, emitter: HostEventSink) -> Arc<Self> {
        let term_emitter = Arc::clone(&emitter);
        let terminal = Arc::new(TerminalManager::with_event_callback(move |evt| {
            let payload = match evt {
                TerminalEvent::Output { session, text } => json!({
                    "type": "terminal",
                    "event": "output",
                    "session": session,
                    "text": text,
                }),
                TerminalEvent::Exit { session, exit_code } => json!({
                    "type": "terminal",
                    "event": "exit",
                    "session": session,
                    "exitCode": exit_code,
                }),
            };
            term_emitter(payload);
        }));

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let local = Arc::new(LocalModelController::new(
            data_dir.clone(),
            bundled_server.clone(),
        ));

        let host = Arc::new(Self {
            data_dir,
            bundled_server,
            emitter,
            http,
            local,
            terminal,
            state: Mutex::new(HostState::default()),
            shutting_down: AtomicBool::new(false),
            shutdown_notify: Notify::new(),
        });

        host.spawn_exit_monitor_if_runtime_available();
        host
    }

    /// Returns the configured app local data directory.
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Returns the bundled `llama-server` binary path.
    pub fn bundled_server(&self) -> &Path {
        &self.bundled_server
    }

    /// Returns `true` after [`DesktopHost::shutdown`] or [`DesktopHost::shutdown_sync`] has run.
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::SeqCst)
    }

    /// Returns the number of active PTY sessions owned by this host.
    pub fn active_terminal_count(&self) -> usize {
        self.terminal.list_sessions(None).len()
    }

    fn spawn_exit_monitor_if_runtime_available(self: &Arc<Self>) {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let weak = Arc::downgrade(self);
            handle.spawn(async move {
                loop {
                    let Some(host) = weak.upgrade() else {
                        break;
                    };
                    if host.is_shutting_down() {
                        break;
                    }
                    tokio::select! {
                        () = tokio::time::sleep(EXIT_MONITOR_INTERVAL) => {
                            if !host.is_shutting_down() && host.local.server_exited() {
                                host.send("localError", json!({
                                    "text": "Local server stopped. Send a message to restart it."
                                }));
                            }
                        }
                        () = host.shutdown_notify.notified() => break,
                    }
                }
            });
        }
    }

    /// Sends a typed event payload matching `desktop/agent.ts`'s `send(type, data)`.
    pub fn send(&self, event_type: &str, data: Value) {
        if matches!(event_type, "error" | "localError" | "warning") {
            if let Some(text) = data.get("text").and_then(Value::as_str) {
                if !text.trim().is_empty() {
                    self.record_worker_log(event_type, text);
                }
            }
        }
        let active_id = self
            .state
            .lock()
            .ok()
            .and_then(|s| s.current.as_ref().map(|t| t.id.clone()));

        let mut obj = Map::new();
        obj.insert("type".to_string(), Value::String(event_type.to_string()));
        if let Some(id) = active_id {
            obj.insert("id".to_string(), Value::String(id));
        }
        if let Value::Object(extra) = data {
            for (k, v) in extra {
                obj.insert(k, v);
            }
        }
        (self.emitter)(Value::Object(obj));
    }

    fn send_reply_ok(&self, rid: Option<&str>, value: Value) {
        if let Some(rid) = rid {
            self.send("reply", json!({ "rid": rid, "value": value }));
        }
    }

    fn send_reply_err(&self, rid: Option<&str>, err: RpcError) {
        let Some(rid) = rid else {
            return;
        };
        let mut obj = json!({
            "rid": rid,
            "error": err.message,
        });
        if let Value::Object(ref mut map) = obj {
            if let Some(code) = err.code {
                map.insert("code".to_string(), Value::String(code.to_string()));
            }
            if let Some(path) = err.path {
                map.insert("path".to_string(), Value::String(path));
            }
            if let Some(mtime) = err.current_mtime_ms {
                map.insert("currentMtimeMs".to_string(), json!(mtime));
            }
            if let Some(hash) = err.current_hash {
                map.insert("currentHash".to_string(), Value::String(hash));
            }
        }
        self.send("reply", obj);
    }

    fn record_worker_log(&self, level: &str, text: &str) {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let mut line = format!("[{now_ms}] [{level}] {text}");
        if line.len() > 400 {
            let mut end = 400;
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            line.truncate(end);
        }
        if let Ok(mut state) = self.state.lock() {
            state.recent_worker_logs.push_back(line);
            while state.recent_worker_logs.len() > MAX_WORKER_LOGS {
                state.recent_worker_logs.pop_front();
            }
        }
    }

    fn has_active_task(&self) -> bool {
        self.state
            .lock()
            .map(|s| s.current.is_some())
            .unwrap_or(false)
    }

    fn is_loading(&self) -> bool {
        self.state
            .lock()
            .map(|s| s.loading.is_some())
            .unwrap_or(false)
    }

    fn is_measuring(&self) -> bool {
        self.state
            .lock()
            .map(|s| s.measuring.is_some())
            .unwrap_or(false)
    }

    fn remember_context_agent(&self, chat_id: &str, agent: Arc<AsyncMutex<AgentLoop>>) {
        if let Ok(mut state) = self.state.lock() {
            state.context_agents.retain(|(id, _)| id != chat_id);
            state.context_agents.push((chat_id.to_string(), agent));
            state.last_context_chat_id = Some(chat_id.to_string());
            while state.context_agents.len() > MAX_RETAINED_CONTEXT_AGENTS {
                state.context_agents.remove(0);
            }
        }
    }

    fn get_context_agent(
        &self,
        chat_id: Option<&str>,
    ) -> Option<(String, Arc<AsyncMutex<AgentLoop>>)> {
        let state = self.state.lock().ok()?;
        let key = chat_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| state.last_context_chat_id.clone())?;
        state
            .context_agents
            .iter()
            .find(|(id, _)| id == &key)
            .map(|(id, a)| (id.clone(), Arc::clone(a)))
    }

    /// Cancels the active agent task and denies all pending approval tickets.
    pub fn cancel(&self) {
        let (task_cancel, load_cancel, pending) = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            let (tc, lc) = match state.current.as_ref() {
                Some(task) => (Some(task.cancel.clone()), Some(task.load_cancel.clone())),
                None => (None, None),
            };
            let pending: Vec<_> = state.approvals.drain().map(|(_, tx)| tx).collect();
            (tc, lc, pending)
        };
        if let Some(c) = task_cancel {
            c.cancel();
        }
        if let Some(c) = load_cancel {
            c.cancel();
        }
        for tx in pending {
            let _ = tx.send(false);
        }
    }

    fn pause_benchmark(&self) {
        let signal = self.state.lock().ok().and_then(|mut s| s.measuring.take());
        if let Some(sig) = signal {
            sig.cancel();
            self.send("calibration", json!({ "phase": "paused" }));
        }
    }

    /// Synchronously cancels active tasks, closes all PTY sessions, and rejects
    /// pending approvals. Call [`DesktopHost::shutdown`] when an async runtime is
    /// available to also await clean `llama-server` / Strata exit.
    pub fn shutdown_sync(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        self.shutdown_notify.notify_waiters();
        let (measuring, loading) = self
            .state
            .lock()
            .ok()
            .map(|mut s| (s.measuring.take(), s.loading.take()))
            .unwrap_or((None, None));
        if let Some(sig) = measuring {
            sig.cancel();
        }
        if let Some(sig) = loading {
            sig.cancel();
        }
        self.cancel();
        let _ = self.terminal.close_all();
    }

    /// Full graceful shutdown: cancels benchmarks/loads/tasks, denies approvals,
    /// closes all PTY terminals, and stops any managed `llama-server` / Strata process.
    pub async fn shutdown(&self) {
        self.shutdown_sync();
        self.local.stop_local().await;
    }

    /// Dispatches a JSON request object identically to `desktop/agent.ts`'s stdin loop.
    pub async fn handle_message(self: &Arc<Self>, request: Value) {
        if self.is_shutting_down() {
            if let Some(rid) = request.get("rid").and_then(Value::as_str) {
                self.send_reply_err(Some(rid), RpcError::msg("Engine shutting down."));
            }
            return;
        }
        let Some(req) = request.as_object() else {
            self.send("error", json!({ "text": "Malformed IPC request payload." }));
            return;
        };
        let Some(msg_type) = req.get("type").and_then(Value::as_str) else {
            return;
        };

        // 13 RPC handler groups
        if RPC_HANDLER_KEYS.contains(&msg_type) {
            let rid = req
                .get("rid")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let result = self.dispatch_rpc(msg_type, req).await;
            match result {
                Ok(val) => self.send_reply_ok(rid.as_deref(), val),
                Err(err) => self.send_reply_err(rid.as_deref(), err),
            }
            return;
        }

        // 14 non-RPC request types
        match msg_type {
            "benchmark" => {
                if !self.is_loading() && !self.has_active_task() {
                    let host = Arc::clone(self);
                    tokio::spawn(async move {
                        host.benchmark(true).await;
                    });
                }
            }
            "cancelBenchmark" => {
                self.pause_benchmark();
                if let Ok(mut s) = self.state.lock() {
                    s.measured = true;
                }
            }
            "demo" => {
                let demo_id = req
                    .get("demo")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let host = Arc::clone(self);
                let res =
                    tokio::task::spawn_blocking(move || create_demo(&host.data_dir, &demo_id))
                        .await;
                match res {
                    Ok(Ok(demo)) => match serde_json::to_value(demo) {
                        Ok(val) => self.send("demoReady", val),
                        Err(e) => self.send("demoError", json!({ "text": e.to_string() })),
                    },
                    Ok(Err(e)) => self.send("demoError", json!({ "text": e.to_string() })),
                    Err(e) => self.send("demoError", json!({ "text": e.to_string() })),
                }
            }
            "init" | "refreshLibrary" => {
                let mode =
                    parse_optimization_mode(req.get("optimizationMode").and_then(Value::as_str));
                let is_init = msg_type == "init";
                let host = Arc::clone(self);
                tokio::spawn(async move {
                    host.emit_library(mode).await;
                });
                if is_init {
                    self.send(
                        "ready",
                        json!({
                            "providers": build_ready_providers(),
                        }),
                    );
                }
            }
            "load" => {
                let load_req = parse_load_request(req);
                let host = Arc::clone(self);
                tokio::spawn(async move {
                    host.load(load_req).await;
                });
            }
            "cancelLoad" => {
                let sig = self.state.lock().ok().and_then(|s| s.loading.clone());
                if let Some(s) = sig {
                    s.cancel();
                }
            }
            "unload" => {
                if !self.has_active_task() && !self.is_loading() {
                    self.pause_benchmark();
                    let host = Arc::clone(self);
                    tokio::spawn(async move {
                        host.local.stop_local().await;
                        host.send("unloaded", json!({}));
                    });
                }
            }
            "run" => {
                self.pause_benchmark();
                let id = req.get("id").and_then(Value::as_str).map(ToOwned::to_owned);
                if self.is_loading() {
                    let mut err_obj = json!({ "text": "Wait for the model to finish loading." });
                    let mut done_obj = json!({});
                    if let Some(ref task_id) = id {
                        if let Value::Object(ref mut m) = err_obj {
                            m.insert("id".to_string(), Value::String(task_id.clone()));
                        }
                        if let Value::Object(ref mut m) = done_obj {
                            m.insert("id".to_string(), Value::String(task_id.clone()));
                        }
                    }
                    self.send("error", err_obj);
                    self.send("done", done_obj);
                } else {
                    let task_val = Value::Object(req.clone());
                    let host = Arc::clone(self);
                    tokio::spawn(async move {
                        host.run_task(task_val).await;
                    });
                }
            }
            "models" => {
                let endpoint = req
                    .get("endpoint")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let host = Arc::clone(self);
                tokio::spawn(async move {
                    match host.ollama_models(&endpoint, None).await {
                        Ok(models) => {
                            host.send("models", json!({ "models": models, "endpoint": endpoint }))
                        }
                        Err(err) => host.send(
                            "models",
                            json!({ "models": [], "endpoint": endpoint, "text": err }),
                        ),
                    }
                });
            }
            "cancel" => self.cancel(),
            "answer" => {
                if let Some(ticket) = req.get("ticket").and_then(Value::as_str) {
                    let allow = req.get("allow").and_then(Value::as_bool) == Some(true);
                    let tx = self
                        .state
                        .lock()
                        .ok()
                        .and_then(|mut s| s.approvals.remove(ticket));
                    if let Some(sender) = tx {
                        let _ = sender.send(allow);
                    }
                }
            }
            "allowImage" => {
                if let Some(raw_path) = req.get("path").and_then(Value::as_str) {
                    let p = Path::new(raw_path);
                    if p.is_absolute() && !raw_path.contains('\0') {
                        let key = normalize_compare_path(p);
                        if let Ok(mut s) = self.state.lock() {
                            s.allowed_image_paths.insert(key);
                        }
                    }
                }
            }
            "readImage" => {
                let path = req
                    .get("path")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let cwd = req
                    .get("cwd")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                self.handle_read_image(path.as_deref(), cwd.as_deref());
            }
            _ => {}
        }
    }

    /// Directly dispatches an RPC envelope and returns its JSON result (useful for tests
    /// and synchronous callers).
    pub async fn dispatch_rpc(
        self: &Arc<Self>,
        group: &str,
        req: &Map<String, Value>,
    ) -> RpcResult<Value> {
        match group {
            "workspace" => self.handle_workspace(req),
            "git" => self.handle_git(req).await,
            "changes" => self.handle_changes(req),
            "terminal" => self.handle_terminal(req).await,
            "inference" => self.handle_inference(req).await,
            "discovery" => self.handle_discovery(req).await,
            "metrics" => self.handle_metrics(req),
            "diagnostics" => self.handle_diagnostics(req).await,
            "prompts" => self.handle_prompts(req),
            "memory" => self.handle_memory(req),
            "vector" => self.handle_vector(req).await,
            "context" => self.handle_context(req),
            "chats" => self.handle_chats(req),
            other => Err(RpcError::msg(format!("Unknown RPC handler: {other}"))),
        }
    }

    // -----------------------------------------------------------------------
    // 1. workspace (21 ops)
    // -----------------------------------------------------------------------
    fn handle_workspace(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "workspace operation")?;
        match op {
            "files" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = req.get("path").and_then(Value::as_str).unwrap_or("");
                let query = req.get("query").and_then(Value::as_str).unwrap_or("");
                let opts = ListFilesOptions {
                    include_ignored: req.get("includeIgnored").and_then(Value::as_bool)
                        == Some(true),
                    max_entries: opt_usize(req, "maxEntries"),
                    max_scanned: opt_usize(req, "maxScanned"),
                };
                let res = list_files(&cwd, path, query, &opts).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "read" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "file path")?;
                let res = read_code(&cwd, path).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "inspect" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "file path")?;
                let res = inspect_file(&cwd, path).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "imagePreview" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "image path")?;
                let max_bytes = opt_u64(req, "maxBytes");
                let res =
                    read_image_preview(&cwd, path, max_bytes).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "save" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "file path")?;
                let content = req.get("content").and_then(Value::as_str).unwrap_or("");
                let opts = SaveFileOptions {
                    expected_mtime_ms: opt_f64(req, "expectedMtimeMs"),
                    expected_hash: opt_string(req, "expectedHash").map(ToOwned::to_owned),
                    create_if_missing: req.get("createIfMissing").and_then(Value::as_bool),
                };
                let res =
                    save_file(&cwd, path, content, &opts).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "createFile" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "file path")?;
                let content = req.get("content").and_then(Value::as_str).unwrap_or("");
                let overwrite = req.get("overwrite").and_then(Value::as_bool) == Some(true);
                let res = create_file(&cwd, path, content, overwrite)
                    .map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "createDirectory" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "folder path")?;
                let res = create_directory(&cwd, path).map_err(RpcError::from_workspace)?;
                Ok(json!({ "path": res }))
            }
            "rename" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let from = req
                    .get("fromPath")
                    .or_else(|| req.get("path"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| RpcError::msg("Invalid source path."))?;
                let new_name = require_string(req, "newName", "new name")?;
                let res = rename_entry(&cwd, from, new_name).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "move" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let from = req
                    .get("fromPath")
                    .or_else(|| req.get("path"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| RpcError::msg("Invalid source path."))?;
                let to = require_string(req, "toPath", "target path")?;
                let overwrite = req.get("overwrite").and_then(Value::as_bool) == Some(true);
                let res =
                    move_entry(&cwd, from, to, overwrite).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "delete" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "target path")?;
                let recursive = req.get("recursive").and_then(Value::as_bool) == Some(true);
                let res = delete_entry(&cwd, path, recursive).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "search" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let query = require_string(req, "query", "search query")?;
                let opts = parse_search_options(req.get("options"));
                let res = search_workspace(&cwd, query, &opts).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "replace" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let query = require_string(req, "query", "search query")?;
                let replacement = req.get("replacement").and_then(Value::as_str).unwrap_or("");
                let opts = parse_replace_options(req.get("options"));
                let res = replace_in_workspace(&cwd, query, replacement, &opts)
                    .map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "pinned" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                Ok(serde_json::to_value(list_pinned_files(
                    &self.data_dir,
                    &cwd,
                ))?)
            }
            "pin" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "file path")?;
                let res = pin_file(&self.data_dir, &cwd, path).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "unpin" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "file path")?;
                let res =
                    unpin_file(&self.data_dir, &cwd, path).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "setPinned" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let paths = require_string_array(req, "paths", "pinned paths")?;
                let res = set_pinned_files(&self.data_dir, &cwd, &paths)
                    .map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            "reveal" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = req.get("path").and_then(Value::as_str).unwrap_or(".");
                let res = reveal_in_explorer(&cwd, path).map_err(RpcError::from_workspace)?;
                Ok(json!({ "path": res.to_string_lossy() }))
            }
            "restore" => {
                if self.has_active_task() {
                    return Err(RpcError::msg("Wait for the current task to finish."));
                }
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let snapshot_id = require_string(req, "snapshotId", "snapshot ID")?;
                let redo = req.get("redo").and_then(Value::as_bool) == Some(true);
                let res = restore_snapshot(&self.data_dir, &cwd, snapshot_id, redo)
                    .map_err(RpcError::from_workspace)?;
                Ok(Value::String(res))
            }
            "snapshots" => {
                let cwd = opt_string(req, "cwd").map(PathBuf::from);
                let res = list_snapshots(&self.data_dir, cwd.as_deref());
                Ok(serde_json::to_value(res)?)
            }
            "deleteSnapshot" => {
                let snapshot_id = require_string(req, "snapshotId", "snapshot ID")?;
                let res = delete_snapshot(&self.data_dir, snapshot_id)
                    .map_err(RpcError::from_workspace)?;
                Ok(Value::Bool(res))
            }
            "pruneSnapshots" => {
                let policy = parse_prune_policy(req.get("policy"));
                let res =
                    prune_snapshots(&self.data_dir, &policy).map_err(RpcError::from_workspace)?;
                Ok(serde_json::to_value(res)?)
            }
            other => Err(RpcError::msg(format!(
                "Unknown workspace operation: {other}"
            ))),
        }
    }

    // -----------------------------------------------------------------------
    // 2. git (19 ops)
    // -----------------------------------------------------------------------
    async fn handle_git(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "git operation")?;
        let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
        match op {
            "info" => Ok(serde_json::to_value(git::info(&cwd)?)?),
            "status" => Ok(serde_json::to_value(git::status(&cwd)?)?),
            "branches" => Ok(serde_json::to_value(git::branches(&cwd)?)?),
            "checkout" => {
                let branch = req
                    .get("branch")
                    .or_else(|| req.get("name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| RpcError::msg("Invalid branch name."))?;
                let create = req.get("create").and_then(Value::as_bool) == Some(true);
                let start_point = opt_string(req, "startPoint");
                Ok(serde_json::to_value(git::checkout(
                    &cwd,
                    branch,
                    create,
                    start_point,
                )?)?)
            }
            "diff" => {
                let path = opt_string(req, "path");
                let opts = DiffOptions {
                    staged: req.get("staged").and_then(Value::as_bool) == Some(true),
                    context: opt_usize(req, "context"),
                    max_bytes: opt_usize(req, "maxBytes"),
                };
                Ok(serde_json::to_value(git::diff(&cwd, path, &opts)?)?)
            }
            "log" => {
                let opts = LogOptions {
                    limit: opt_usize(req, "limit"),
                    path: opt_string(req, "path").map(ToOwned::to_owned),
                    git_ref: opt_string(req, "ref").map(ToOwned::to_owned),
                };
                Ok(serde_json::to_value(git::log(&cwd, &opts)?)?)
            }
            "stage" => {
                let paths = require_string_array(req, "paths", "paths")?;
                let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
                Ok(serde_json::to_value(git::stage(&cwd, &refs)?)?)
            }
            "unstage" => {
                let paths = require_string_array(req, "paths", "paths")?;
                let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
                Ok(serde_json::to_value(git::unstage(&cwd, &refs)?)?)
            }
            "stageAll" => Ok(serde_json::to_value(git::stage_all(&cwd)?)?),
            "unstageAll" => Ok(serde_json::to_value(git::unstage_all(&cwd)?)?),
            "commit" => {
                let message = req.get("message").and_then(Value::as_str).unwrap_or("");
                let amend = req.get("amend").and_then(Value::as_bool) == Some(true);
                let allow_empty = req.get("allowEmpty").and_then(Value::as_bool) == Some(true);
                Ok(serde_json::to_value(git::commit(
                    &cwd,
                    message,
                    amend,
                    allow_empty,
                )?)?)
            }
            "discard" => {
                let paths = require_string_array(req, "paths", "paths")?;
                let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
                Ok(serde_json::to_value(git::discard(&cwd, &refs)?)?)
            }
            "stashes" => Ok(serde_json::to_value(git::stashes(&cwd)?)?),
            "stashSave" => {
                let message = opt_string(req, "message");
                let include_untracked =
                    req.get("includeUntracked").and_then(Value::as_bool) == Some(true);
                Ok(serde_json::to_value(git::stash_save(
                    &cwd,
                    message,
                    include_untracked,
                )?)?)
            }
            "stashPop" => {
                let stash_ref = opt_string(req, "ref");
                Ok(serde_json::to_value(git::stash_pop(&cwd, stash_ref)?)?)
            }
            "stashApply" => {
                let stash_ref = opt_string(req, "ref");
                Ok(serde_json::to_value(git::stash_apply(&cwd, stash_ref)?)?)
            }
            "stashDrop" => {
                let stash_ref = require_string(req, "ref", "stash ref")?;
                Ok(serde_json::to_value(git::stash_drop(&cwd, stash_ref)?)?)
            }
            "init" => Ok(serde_json::to_value(git::init(&cwd)?)?),
            "generateCommitMessage" => {
                let res = self.generate_commit_message(&cwd).await?;
                Ok(res)
            }
            other => Err(RpcError::msg(format!("Unknown git operation: {other}"))),
        }
    }

    async fn generate_commit_message(&self, cwd: &Path) -> RpcResult<Value> {
        let fallback = git::summarize_staged_diff_for_commit(cwd)?;
        let active = self.local.active_model();
        if active.is_none() || self.has_active_task() || self.is_loading() || self.is_measuring() {
            return Ok(json!({ "message": fallback, "source": "diff-summary" }));
        }
        let diff = git::diff(
            cwd,
            None,
            &DiffOptions {
                staged: true,
                context: Some(2),
                max_bytes: Some(12_000),
            },
        );
        let Ok(diff) = diff else {
            return Ok(json!({ "message": fallback, "source": "diff-summary" }));
        };
        if diff.raw.trim().is_empty() {
            return Ok(json!({ "message": fallback, "source": "diff-summary" }));
        }
        let api_base = self.local.get_active_api_base();
        let model_alias = self.local.get_active_model_alias();
        let url = chat_completions_url(&api_base);
        if url.is_empty() {
            return Ok(json!({ "message": fallback, "source": "diff-summary" }));
        }
        let snippet: String = diff.raw.chars().take(8000).collect();
        let body = json!({
            "model": model_alias,
            "temperature": 0.2,
            "max_tokens": 48,
            "stream": false,
            "messages": [
                {
                    "role": "system",
                    "content": "Write exactly one concise conventional commit subject line (max 72 chars, e.g. \"feat: add ...\"). Output only the subject line with no quotes, markdown, or extra text."
                },
                {
                    "role": "user",
                    "content": format!("Staged diff:\n{snippet}")
                }
            ]
        });
        let resp = self
            .http
            .post(url)
            .timeout(Duration::from_secs(12))
            .json(&body)
            .send()
            .await;
        let Ok(resp) = resp else {
            return Ok(json!({ "message": fallback, "source": "diff-summary" }));
        };
        if !resp.status().is_success() {
            return Ok(json!({ "message": fallback, "source": "diff-summary" }));
        }
        let Ok(data) = resp.json::<Value>().await else {
            return Ok(json!({ "message": fallback, "source": "diff-summary" }));
        };
        let raw = data
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or("");
        let stripped = strip_think_tags(raw);
        let cleaned = stripped
            .lines()
            .next()
            .unwrap_or("")
            .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
            .trim();
        if cleaned.len() < 4 || cleaned.len() > 100 {
            return Ok(json!({ "message": fallback, "source": "diff-summary" }));
        }
        let clipped: String = cleaned.chars().take(72).collect();
        Ok(json!({ "message": clipped, "source": "model" }))
    }

    // -----------------------------------------------------------------------
    // 3. changes (9 ops)
    // -----------------------------------------------------------------------
    fn handle_changes(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "changes operation")?;
        match op {
            "parseHunks" => {
                let before_or_diff = req
                    .get("beforeOrDiff")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let hunks = match req.get("after").and_then(Value::as_str) {
                    Some(after) => parse_unified_hunks_pair(before_or_diff, after),
                    None => parse_unified_hunks_diff(before_or_diff),
                };
                Ok(serde_json::to_value(hunks)?)
            }
            "applyHunks" => {
                let before = req.get("before").and_then(Value::as_str).unwrap_or("");
                let after = req.get("after").and_then(Value::as_str).unwrap_or("");
                let decisions = parse_hunk_decisions(req.get("decisions"));
                let default_decision = match req.get("defaultDecision").and_then(Value::as_str) {
                    Some("reject") => HunkDecision::Reject,
                    _ => HunkDecision::Accept,
                };
                let res = apply_hunk_selection(before, after, &decisions, default_decision);
                Ok(json!({
                    "content": res.content,
                    "hunks": res.hunks,
                    "appliedCount": res.applied_count,
                    "rejectedCount": res.rejected_count,
                }))
            }
            "decideHunk" => {
                if self.has_active_task() {
                    return Err(RpcError::msg("Wait for the current task to finish."));
                }
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "file path")?;
                let hunk_id = require_string(req, "hunkId", "hunk ID")?;
                let decision = match req.get("decision").and_then(Value::as_str) {
                    Some("reject") => HunkDecision::Reject,
                    _ => HunkDecision::Accept,
                };
                let ctx_obj = req.get("context").and_then(Value::as_object);
                let context = HunkApplyContext {
                    before: ctx_obj
                        .and_then(|o| o.get("before"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    after: ctx_obj
                        .and_then(|o| o.get("after"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    expected_current_hash: ctx_obj
                        .and_then(|o| o.get("expectedCurrentHash"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                };
                let res = accept_or_reject_hunk(&cwd, path, hunk_id, decision, &context)?;
                Ok(serde_json::to_value(res)?)
            }
            "detectExternal" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let path = require_string(req, "path", "file path")?;
                let exp_obj = req.get("expected").and_then(Value::as_object);
                let expected = ExpectedFileState {
                    content: match exp_obj.and_then(|o| o.get("content")) {
                        Some(Value::Null) => ExpectedContent::Deleted,
                        Some(Value::String(s)) => ExpectedContent::Text(s.clone()),
                        _ => ExpectedContent::Unset,
                    },
                    hash: exp_obj
                        .and_then(|o| o.get("hash"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    mtime_ms: exp_obj
                        .and_then(|o| o.get("mtimeMs"))
                        .and_then(Value::as_f64),
                };
                let res = detect_external_modification(&cwd, path, &expected)?;
                Ok(serde_json::to_value(res)?)
            }
            "groupByTask" => {
                let records: Vec<ChangeRecord> = match req.get("records") {
                    Some(Value::Array(arr)) => arr
                        .iter()
                        .filter_map(|v| serde_json::from_value(v.clone()).ok())
                        .collect(),
                    _ => Vec::new(),
                };
                Ok(serde_json::to_value(group_changes_by_task(&records))?)
            }
            "saveCheckpoint" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let task_id = require_string(req, "taskId", "task ID")?;
                let snapshots: Vec<Snapshot> = match req.get("snapshots") {
                    Some(Value::Array(arr)) => arr
                        .iter()
                        .filter_map(|v| serde_json::from_value(v.clone()).ok())
                        .collect(),
                    _ => Vec::new(),
                };
                let meta = req.get("meta").and_then(Value::as_object);
                let chat_id = meta.and_then(|m| m.get("chatId")).and_then(Value::as_str);
                let label = meta.and_then(|m| m.get("label")).and_then(Value::as_str);
                let cp = save_task_checkpoint(
                    &self.data_dir,
                    &cwd,
                    task_id,
                    &snapshots,
                    chat_id,
                    label,
                )?;
                Ok(serde_json::to_value(cp)?)
            }
            "checkpoints" => {
                let cwd = opt_string(req, "cwd").map(PathBuf::from);
                let task_id = opt_string(req, "taskId");
                Ok(serde_json::to_value(list_task_checkpoints(
                    &self.data_dir,
                    cwd.as_deref(),
                    task_id,
                ))?)
            }
            "restoreCheckpoint" => {
                if self.has_active_task() {
                    return Err(RpcError::msg("Wait for the current task to finish."));
                }
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let checkpoint_id = require_string(req, "checkpointId", "checkpoint ID")?;
                let redo = req.get("redo").and_then(Value::as_bool) == Some(true);
                let skip_conflicts =
                    req.get("skipConflicts").and_then(Value::as_bool) == Some(true);
                let res = restore_task_checkpoint(
                    &self.data_dir,
                    &cwd,
                    checkpoint_id,
                    redo,
                    skip_conflicts,
                )?;
                Ok(serde_json::to_value(res)?)
            }
            "prune" => {
                let policy = parse_prune_policy(req.get("policy"));
                Ok(serde_json::to_value(prune_snapshots_policy(
                    &self.data_dir,
                    &policy,
                )?)?)
            }
            other => Err(RpcError::msg(format!("Unknown changes operation: {other}"))),
        }
    }

    // -----------------------------------------------------------------------
    // 4. terminal (9 ops)
    // -----------------------------------------------------------------------
    async fn handle_terminal(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "terminal operation")?;
        match op {
            "profiles" => {
                let force = req.get("refresh").and_then(Value::as_bool) == Some(true);
                Ok(serde_json::to_value(detect_shell_profiles(force))?)
            }
            "list" => {
                let cwd = opt_string(req, "cwd").map(PathBuf::from);
                Ok(serde_json::to_value(
                    self.terminal.list_sessions(cwd.as_deref()),
                )?)
            }
            "start" => {
                let session = require_string(req, "session", "terminal session ID")?;
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let start_req = StartSessionRequest {
                    session: session.to_string(),
                    cwd,
                    shell: opt_string(req, "shell").map(ToOwned::to_owned),
                    label: opt_string(req, "label").map(ToOwned::to_owned),
                    cols: opt_usize(req, "cols").map(|v| v as u16),
                    rows: opt_usize(req, "rows").map(|v| v as u16),
                };
                let pid = self.terminal.start_session(start_req)?;
                Ok(json!({ "ok": true, "session": session, "pid": pid }))
            }
            "write" => {
                let session = require_string(req, "session", "terminal session ID")?;
                let data = req.get("data").and_then(Value::as_str).unwrap_or("");
                self.terminal.write(session, data)?;
                Ok(json!({ "ok": true }))
            }
            "resize" => {
                let session = require_string(req, "session", "terminal session ID")?;
                let cols = opt_usize(req, "cols").unwrap_or(80) as u16;
                let rows = opt_usize(req, "rows").unwrap_or(24) as u16;
                self.terminal.resize(session, cols, rows)?;
                Ok(json!({ "ok": true }))
            }
            "close" => {
                let session = require_string(req, "session", "terminal session ID")?;
                let closed = self.terminal.kill_session(session);
                Ok(json!({ "ok": true, "closed": closed }))
            }
            "killProject" => {
                let cwd = PathBuf::from(require_string(req, "cwd", "project path")?);
                let killed = self.terminal.kill_project_terminals(&cwd);
                Ok(json!({ "ok": true, "killed": killed }))
            }
            "killAll" => {
                let killed = self.terminal.close_all();
                Ok(json!({ "ok": true, "killed": killed }))
            }
            "ports" => {
                // Intentionally ignores `cwd`: listening ports are filtered by optional `pids`
                // and scanned with `timeoutMs`.
                let pids: Option<Vec<u32>> = req.get("pids").and_then(Value::as_array).map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
                        .collect()
                });
                let timeout_ms = opt_u64(req, "timeoutMs").unwrap_or(2500);
                let ports = detect_listening_ports(pids.as_deref(), timeout_ms).await;
                Ok(serde_json::to_value(ports)?)
            }
            other => Err(RpcError::msg(format!(
                "Unknown terminal operation: {other}"
            ))),
        }
    }

    // -----------------------------------------------------------------------
    // 5. inference (12 ops)
    // -----------------------------------------------------------------------
    async fn handle_inference(self: &Arc<Self>, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "inference operation")?;
        match op {
            "hardware" => Ok(serde_json::to_value(self.local.detect_hardware().await)?),
            "modes" => Ok(serde_json::to_value(self.local.list_optimization_modes())?),
            "active" => Ok(serde_json::to_value(self.local.active_model())?),
            "inspectModel" => {
                let path = PathBuf::from(require_string(req, "path", "model path")?);
                Ok(serde_json::to_value(self.local.inspect_model_file(&path))?)
            }
            "estimateLoad" => {
                let path = PathBuf::from(require_string(req, "path", "model path")?);
                let context = opt_usize(req, "context");
                let mmproj: Option<Option<PathBuf>> = match req.get("mmproj") {
                    Some(Value::Null) => Some(None),
                    Some(Value::String(s)) => Some(Some(PathBuf::from(s))),
                    _ => None,
                };
                let mmproj_ref = mmproj.as_ref().map(|o| o.as_deref());
                let engine: Option<EngineConfig> = req
                    .get("engine")
                    .and_then(|v| serde_json::from_value(v.clone()).ok());
                let est = self
                    .local
                    .estimate_model_load(&path, context, mmproj_ref, engine.as_ref())
                    .await;
                Ok(serde_json::to_value(est)?)
            }
            "clearWorkingConfig" => {
                let path = require_string(req, "path", "model path")?;
                self.local.clear_last_working_config(path);
                Ok(json!({ "ok": true }))
            }
            "engines" => Ok(serde_json::to_value(self.local.list_available_engines())?),
            "selectEngine" => {
                let model_path = require_string(req, "path", "model path")?;
                let hw = self.local.detect_hardware().await;
                let strata = discover_strata_runtime(&self.data_dir);
                let pack = inspect_strata_pack(&self.data_dir, model_path);
                let validation = self.local.inspect_model_file(Path::new(model_path));
                let preferred = match req.get("preferredEngine").and_then(Value::as_str) {
                    Some("llamacpp") => Some(PreferredInferenceEngine::Llamacpp),
                    Some("strata") => Some(PreferredInferenceEngine::Strata),
                    _ => Some(PreferredInferenceEngine::Auto),
                };
                let sel = select_inference_engine(&StrataSelectionInput {
                    preferred_engine: preferred,
                    explicit_server_path: opt_string(req, "serverPath"),
                    strata_installed: strata.installed,
                    has_prepared_pack: pack.ready,
                    arch: validation.info.as_ref().map(|i| &i.arch),
                    total_vram_mb: hw.vram,
                    free_vram_mb: hw.free_vram,
                    total_ram_mb: hw.ram,
                    available_ram_mb: hw.available,
                    commit_free_mb: hw.commit_free_mb,
                    expert_complement_mb: None,
                    optimization_mode: None,
                });
                Ok(serde_json::to_value(sel)?)
            }
            "prepareStrataPack" => {
                let model_path = require_string(req, "path", "model path")?;
                let strata = discover_strata_runtime(&self.data_dir);
                let validation = self.local.inspect_model_file(Path::new(model_path));
                let n_layers = validation
                    .info
                    .as_ref()
                    .and_then(|i| i.arch.block_count)
                    .unwrap_or(40) as u16;
                let n_experts = validation
                    .info
                    .as_ref()
                    .and_then(|i| i.arch.expert_count)
                    .unwrap_or(0) as u16;
                let host = Arc::clone(self);
                let cb = move |text: &str| {
                    host.send("strataProgress", json!({ "text": text }));
                };
                let cancel = CancelSignal::new();
                let res = prepare_strata_pack(
                    &strata,
                    &self.data_dir,
                    model_path,
                    n_layers,
                    n_experts,
                    &cancel,
                    Some(&cb),
                )
                .await?;
                Ok(serde_json::to_value(res)?)
            }
            "cudaRuntimeStatus" => Ok(serde_json::to_value(
                get_cuda_runtime_status(&self.data_dir, None).await,
            )?),
            "installCudaRuntime" => {
                {
                    let mut state = self
                        .state
                        .lock()
                        .map_err(|_| RpcError::msg("Host state unavailable."))?;
                    if state.cuda_install_in_flight {
                        return Err(RpcError::msg(
                            "CUDA runtime installation is already in progress.",
                        ));
                    }
                    state.cuda_install_in_flight = true;
                }
                let _cuda_guard = CudaInstallGuard(&self.state);
                let host = Arc::clone(self);
                let opts = InstallCudaOptions {
                    cancel: None,
                    manifest: None,
                    on_progress: Some(Arc::new(move |progress| {
                        host.send(
                            "cudaProgress",
                            json!({ "text": progress.message, "cudaRuntime": progress }),
                        );
                    })),
                    extract_zip: None,
                    reserve_bytes: None,
                    available_disk_bytes: None,
                };
                let res = install_cuda_runtime(&self.data_dir, Some(opts)).await;
                Ok(serde_json::to_value(res?)?)
            }
            "removeCudaRuntime" => {
                {
                    let state = self
                        .state
                        .lock()
                        .map_err(|_| RpcError::msg("Host state unavailable."))?;
                    if state.cuda_install_in_flight {
                        return Err(RpcError::msg(
                            "Cannot remove CUDA runtime while an installation is in progress.",
                        ));
                    }
                    if state.loading.is_some() {
                        return Err(RpcError::msg(
                            "Cannot remove CUDA runtime while a model is loading.",
                        ));
                    }
                    if state.measuring.is_some() {
                        return Err(RpcError::msg(
                            "Cannot remove CUDA runtime while calibration is running.",
                        ));
                    }
                }
                if let Some(active) = self.local.active_model() {
                    if active.backend.to_ascii_lowercase().contains("cuda") {
                        return Err(RpcError::msg(
                            "Unload the active CUDA model before removing the managed CUDA runtime.",
                        ));
                    }
                }
                remove_cuda_runtime(&self.data_dir)?;
                Ok(serde_json::to_value(
                    get_cuda_runtime_status(&self.data_dir, None).await,
                )?)
            }
            other => Err(RpcError::msg(format!(
                "Unknown inference operation: {other}"
            ))),
        }
    }

    // -----------------------------------------------------------------------
    // 6. discovery (3 ops)
    // -----------------------------------------------------------------------
    async fn resolve_discovery_hardware(&self, explicit: Option<&Value>) -> DiscoveryHardware {
        if let Some(obj) = explicit.and_then(Value::as_object) {
            if let (Some(total_ram), Some(avail_ram)) = (
                obj.get("totalRamMb").and_then(Value::as_f64),
                obj.get("availableRamMb").and_then(Value::as_f64),
            ) {
                return DiscoveryHardware {
                    total_ram_mb: total_ram,
                    available_ram_mb: avail_ram,
                    commit_free_mb: obj.get("commitFreeMb").and_then(Value::as_f64),
                    total_vram_mb: obj
                        .get("totalVramMb")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                    free_vram_mb: obj.get("freeVramMb").and_then(Value::as_f64).unwrap_or(0.0),
                    is_unified_memory: obj
                        .get("isUnifiedMemory")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                };
            }
        }
        let hw = self.local.detect_hardware().await;
        DiscoveryHardware {
            total_ram_mb: hw.ram,
            available_ram_mb: hw.available,
            commit_free_mb: hw.commit_free_mb,
            total_vram_mb: hw.vram,
            free_vram_mb: hw.free_vram,
            is_unified_memory: hw.is_unified_memory,
        }
    }

    async fn handle_discovery(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "discovery operation")?;
        match op {
            "dirs" => {
                let models_dir = self.data_dir.join("models");
                let home = home_dir().unwrap_or_else(|| PathBuf::from("."));
                let dirs: Vec<Value> = default_model_search_dirs(&home, Some(&models_dir))
                    .into_iter()
                    .map(|r| json!({ "dir": r.dir.to_string_lossy(), "source": r.source }))
                    .collect();
                Ok(Value::Array(dirs))
            }
            "scan" => {
                let hw = self.resolve_discovery_hardware(req.get("hardware")).await;
                let models_dir = self.data_dir.join("models");
                let custom_dirs = req
                    .get("customDirs")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(PathBuf::from)
                            .collect()
                    })
                    .unwrap_or_default();
                let mut opts = DiscoveryScanOptions {
                    custom_dirs,
                    include_default_dirs: req
                        .get("includeDefaultDirs")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    locode_models_dir: Some(models_dir.clone()),
                    compute_full_hash: req.get("computeFullHash").and_then(Value::as_bool)
                        == Some(true),
                    hardware: Some(ScanHw {
                        total_ram_mb: hw.total_ram_mb.max(0.0).round() as u64,
                        available_ram_mb: hw.available_ram_mb.max(0.0).round() as u64,
                        total_vram_mb: hw.total_vram_mb.max(0.0).round() as u64,
                        free_vram_mb: hw.free_vram_mb.max(0.0).round() as u64,
                        is_unified_memory: Some(hw.is_unified_memory),
                    }),
                    ..Default::default()
                };
                if let Some(v) = opt_usize(req, "maxDepth") {
                    opts.max_depth = v;
                }
                if let Some(v) = opt_usize(req, "maxScannedEntries") {
                    opts.max_scanned_entries = v;
                }
                if let Some(v) = opt_usize(req, "maxFiles") {
                    opts.max_files = v;
                }
                let catalog_matcher = |file_path: &str, _total_size: u64| {
                    find_catalog_entry_by_path(&models_dir, Path::new(file_path)).map(
                        |(model, quant)| CatalogMatch {
                            model_id: model.id.to_string(),
                            model_name: model.name.to_string(),
                            quant_id: quant.id.to_string(),
                        },
                    )
                };
                let fit_evaluator =
                    |total_size: u64,
                     scan_hw: &ScanHw,
                     arch: &crate::runtime::gguf::GgufArchitectureInfo| {
                        let rec_hw = DiscoveryHardware {
                            total_ram_mb: scan_hw.total_ram_mb as f64,
                            available_ram_mb: scan_hw.available_ram_mb as f64,
                            commit_free_mb: None,
                            total_vram_mb: scan_hw.total_vram_mb as f64,
                            free_vram_mb: scan_hw.free_vram_mb as f64,
                            is_unified_memory: scan_hw.is_unified_memory.unwrap_or(false),
                        };
                        let hint = arch_to_hint(arch);
                        let eval = evaluate_fit(
                            total_size,
                            &rec_hw,
                            Some(&hint),
                            OptimizationMode::Balanced,
                        );
                        let fit = match eval.fit {
                            QuantFit::Gpu => ScanQuantFit::Gpu,
                            QuantFit::Tight => ScanQuantFit::Tight,
                            QuantFit::Ram => ScanQuantFit::Ram,
                            QuantFit::Heavy => ScanQuantFit::Heavy,
                        };
                        Some((fit, eval.context as u64))
                    };
                let hooks = DiscoveryHooks {
                    catalog_matcher: Some(&catalog_matcher),
                    fit_evaluator: Some(&fit_evaluator),
                };
                let res = discover_local_models(&opts, &hooks);
                Ok(serde_json::to_value(res)?)
            }
            "recommend" => {
                let hw = self.resolve_discovery_hardware(req.get("hardware")).await;
                let mode = parse_optimization_mode(opt_string(req, "mode"));
                let limit = opt_usize(req, "limit");
                let arch_map = self
                    .state
                    .lock()
                    .ok()
                    .map(|s| s.model_architectures.clone())
                    .unwrap_or_default();
                let recs = recommend_catalog_models(&hw, mode, limit, Some(&arch_map));
                Ok(serde_json::to_value(recs)?)
            }
            other => Err(RpcError::msg(format!(
                "Unknown discovery operation: {other}"
            ))),
        }
    }

    // -----------------------------------------------------------------------
    // 7. metrics (6 ops)
    // -----------------------------------------------------------------------
    fn handle_metrics(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "metrics operation")?;
        match op {
            "record" => {
                let metric_val = req
                    .get("metric")
                    .filter(|v| v.is_object())
                    .ok_or_else(|| RpcError::msg("Metric payload is required."))?;
                let input: InferenceMetricInput = serde_json::from_value(metric_val.clone())?;
                let max_entries = opt_usize(req, "maxEntries")
                    .unwrap_or(crate::desktop_store::metrics::DEFAULT_MAX_METRICS);
                let rec = record_metric(&self.data_dir, input, max_entries)?;
                Ok(serde_json::to_value(rec)?)
            }
            "query" => {
                let filter = parse_metric_filter(req.get("filter"));
                Ok(serde_json::to_value(query_metrics(
                    &self.data_dir,
                    &filter,
                ))?)
            }
            "summary" => {
                let filter = parse_metric_filter(req.get("filter"));
                let entries = query_metrics(&self.data_dir, &filter);
                Ok(serde_json::to_value(summarize_by_model(&entries))?)
            }
            "compare" => {
                let entries = query_metrics(&self.data_dir, &MetricFilter::default());
                let label_a = require_string(req, "labelA", "labelA")?;
                let label_b = require_string(req, "labelB", "labelB")?;
                let filter_a = parse_metric_filter(req.get("filterA"));
                let filter_b = parse_metric_filter(req.get("filterB"));
                Ok(serde_json::to_value(compare_configs(
                    &entries, label_a, &filter_a, label_b, &filter_b,
                ))?)
            }
            "export" => {
                let format = match req.get("format").and_then(Value::as_str) {
                    Some("csv") => ExportFormat::Csv,
                    _ => ExportFormat::Json,
                };
                let filter = parse_metric_filter(req.get("filter"));
                Ok(Value::String(export_metrics(
                    &self.data_dir,
                    format,
                    &filter,
                )?))
            }
            "clear" => {
                clear_metrics(&self.data_dir)?;
                Ok(json!({ "ok": true }))
            }
            other => Err(RpcError::msg(format!("Unknown metrics operation: {other}"))),
        }
    }

    // -----------------------------------------------------------------------
    // 8. diagnostics (1 op)
    // -----------------------------------------------------------------------
    async fn handle_diagnostics(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "diagnostics operation")?;
        if op != "export" {
            return Err(RpcError::msg(format!(
                "Unknown diagnostics operation: {op}"
            )));
        }
        let hw = self.local.detect_hardware().await;
        let metrics = query_metrics(
            &self.data_dir,
            &MetricFilter {
                limit: Some(100),
                ..Default::default()
            },
        );
        let active = self.local.active_model();
        let mut logs: Vec<String> = self
            .state
            .lock()
            .ok()
            .map(|s| s.recent_worker_logs.iter().cloned().collect())
            .unwrap_or_default();
        if let Some(extra) = req.get("logs").and_then(Value::as_array) {
            for item in extra {
                if let Some(s) = item.as_str() {
                    logs.push(s.to_string());
                }
            }
        }
        let input = DiagnosticInput {
            app_version: opt_string(req, "appVersion")
                .map(ToOwned::to_owned)
                .or_else(|| Some(LOCODE_VERSION.to_string())),
            hardware: Some(DiagnosticHardware {
                cpu: Some(hw.cpu),
                threads: Some(hw.threads),
                ram_mb: Some(hw.ram),
                available_ram_mb: Some(hw.available),
                gpu: Some(hw.gpu),
                vram_mb: Some(hw.vram),
                free_vram_mb: Some(hw.free_vram),
                is_unified_memory: Some(hw.is_unified_memory),
                fingerprint: Some(hw.fingerprint),
            }),
            active_model: active.map(active_model_to_diagnostic),
            metrics,
            logs,
            extra_notes: opt_string(req, "notes").map(ToOwned::to_owned),
            ..Default::default()
        };
        let bundle = export_diagnostic_bundle(&input, &redact_secrets)?;
        Ok(serde_json::to_value(bundle)?)
    }

    // -----------------------------------------------------------------------
    // 9. prompts (6 ops)
    // -----------------------------------------------------------------------
    fn handle_prompts(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "prompts operation")?;
        match op {
            "list" => Ok(serde_json::to_value(list_prompt_templates(&self.data_dir))?),
            "save" => {
                let src = req
                    .get("template")
                    .and_then(Value::as_object)
                    .unwrap_or(req);
                let input = SavePromptTemplateInput {
                    id: opt_string(src, "id").map(ToOwned::to_owned),
                    title: src
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    category: src
                        .get("category")
                        .and_then(Value::as_str)
                        .map(|c| PromptCategory::from_opt_str(Some(c))),
                    description: opt_string(src, "description").map(ToOwned::to_owned),
                    content: src
                        .get("content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    pinned: src.get("pinned").and_then(Value::as_bool),
                };
                Ok(serde_json::to_value(save_prompt_template(
                    &self.data_dir,
                    input,
                )?)?)
            }
            "delete" => {
                let id = require_string(req, "id", "template ID")?;
                Ok(Value::Bool(delete_prompt_template(&self.data_dir, id)?))
            }
            "duplicate" => {
                let id = require_string(req, "id", "template ID")?;
                Ok(serde_json::to_value(duplicate_prompt_template(
                    &self.data_dir,
                    id,
                )?)?)
            }
            "pin" => {
                let id = require_string(req, "id", "template ID")?;
                let pinned = req.get("pinned").and_then(Value::as_bool);
                Ok(serde_json::to_value(toggle_pin_prompt_template(
                    &self.data_dir,
                    id,
                    pinned,
                )?)?)
            }
            "render" => {
                let content = req.get("content").and_then(Value::as_str).unwrap_or("");
                let vars_obj = req.get("vars").and_then(Value::as_object);
                let vars = RenderPromptVars {
                    file: vars_obj
                        .and_then(|v| v.get("file"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    selection: vars_obj
                        .and_then(|v| v.get("selection"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    diff: vars_obj
                        .and_then(|v| v.get("diff"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    cwd: vars_obj
                        .and_then(|v| v.get("cwd"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                };
                Ok(Value::String(render_prompt_template(content, &vars)))
            }
            other => Err(RpcError::msg(format!("Unknown prompts operation: {other}"))),
        }
    }

    // -----------------------------------------------------------------------
    // 10. memory (7 ops)
    // -----------------------------------------------------------------------
    fn handle_memory(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "memory operation")?;
        let cwd = require_workspace_dir(req.get("cwd"))?;
        match op {
            "rules" => {
                let loaded = load_instruction_files(
                    &cwd,
                    &LoadInstructionOptions {
                        include_global: true,
                        ..Default::default()
                    },
                );
                let files: Vec<Value> = loaded
                    .into_iter()
                    .map(|f| {
                        let chars = f.content.len();
                        let estimated_tokens = ((chars as f64) / 3.5).ceil() as usize;
                        json!({
                            "file": f.filename,
                            "path": f.path,
                            "source": f.source,
                            "scope": f.scope,
                            "content": f.content,
                            "truncated": f.truncated,
                            "chars": chars,
                            "estimatedTokens": estimated_tokens,
                        })
                    })
                    .collect();
                Ok(json!({ "files": files, "editable": EDITABLE_INSTRUCTION_FILES }))
            }
            "saveRule" => {
                let filename = req
                    .get("filename")
                    .or_else(|| req.get("file"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        RpcError::msg(format!(
                            "Instruction file must be one of: {}",
                            EDITABLE_INSTRUCTION_FILES.join(", ")
                        ))
                    })?;
                if !EDITABLE_INSTRUCTION_FILES.contains(&filename) {
                    return Err(RpcError::msg(format!(
                        "Instruction file must be one of: {}",
                        EDITABLE_INSTRUCTION_FILES.join(", ")
                    )));
                }
                let content = req
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| RpcError::msg("Rule content must be a string."))?;
                if content.len() > MAX_RULE_BYTES {
                    return Err(RpcError::msg("Instruction file exceeds 256 KB limit."));
                }
                let saved = save_instruction_file(&cwd, filename, content)?;
                Ok(json!({ "ok": true, "filename": filename, "path": saved }))
            }
            "deleteRule" => {
                let filename = req
                    .get("filename")
                    .or_else(|| req.get("file"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        RpcError::msg(format!(
                            "Instruction file must be one of: {}",
                            EDITABLE_INSTRUCTION_FILES.join(", ")
                        ))
                    })?;
                if !EDITABLE_INSTRUCTION_FILES.contains(&filename) {
                    return Err(RpcError::msg(format!(
                        "Instruction file must be one of: {}",
                        EDITABLE_INSTRUCTION_FILES.join(", ")
                    )));
                }
                let deleted = delete_instruction_file(&cwd, filename)?;
                Ok(json!({ "ok": true, "deleted": deleted, "filename": filename }))
            }
            "list" => {
                let store = ProjectMemory::new(&cwd, None)?.load();
                Ok(serde_json::to_value(store)?)
            }
            "save" => {
                let entry = req.get("entry").and_then(Value::as_object).unwrap_or(req);
                let kind_str = require_string(entry, "kind", "memory kind")?;
                let kind = parse_memory_kind(kind_str)?;
                let key = require_string(entry, "key", "memory key")?.to_string();
                let value = require_string(entry, "value", "memory value")?.to_string();
                let source = match entry.get("source").and_then(Value::as_str) {
                    Some("learned") => MemorySource::Learned,
                    Some("auto") => MemorySource::Auto,
                    _ => MemorySource::User,
                };
                let saved = ProjectMemory::new(&cwd, None)?.save_entry(SaveMemoryEntryInput {
                    id: opt_string(entry, "id").map(ToOwned::to_owned),
                    kind,
                    key,
                    value,
                    source: Some(source),
                })?;
                Ok(serde_json::to_value(saved)?)
            }
            "delete" => {
                let id = require_string(req, "id", "memory entry ID")?;
                let deleted = ProjectMemory::new(&cwd, None)?.delete_entry(id)?;
                Ok(Value::Bool(deleted))
            }
            "clear" => {
                let keep_user = req.get("keepUserEntries").and_then(Value::as_bool) == Some(true);
                ProjectMemory::new(&cwd, None)?.clear(keep_user)?;
                Ok(json!({ "ok": true }))
            }
            other => Err(RpcError::msg(format!("Unknown memory operation: {other}"))),
        }
    }

    // -----------------------------------------------------------------------
    // 11. vector (4 ops)
    // -----------------------------------------------------------------------
    async fn handle_vector(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "vector operation")?.to_string();
        let cwd = require_workspace_dir(req.get("cwd"))?;
        let key = normalize_compare_path(&cwd);

        enum VectorOp {
            Status,
            Index {
                force: bool,
            },
            Search {
                query: String,
                limit: Option<usize>,
                path_prefix: Option<String>,
            },
            Clear,
        }

        let parsed_op = match op.as_str() {
            "status" => VectorOp::Status,
            "index" => {
                let options = req.get("options").and_then(Value::as_object);
                let force = req.get("force").and_then(Value::as_bool) == Some(true)
                    || options
                        .and_then(|o| o.get("force"))
                        .and_then(Value::as_bool)
                        == Some(true);
                VectorOp::Index { force }
            }
            "search" => {
                let options = req.get("options").and_then(Value::as_object);
                let query = require_string(req, "query", "search query")?.to_string();
                let limit = opt_usize(req, "limit").or_else(|| {
                    options
                        .and_then(|o| o.get("limit"))
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                });
                let path_prefix = opt_string(req, "pathPrefix")
                    .or_else(|| {
                        options
                            .and_then(|o| o.get("pathPrefix"))
                            .and_then(Value::as_str)
                    })
                    .map(ToOwned::to_owned);
                VectorOp::Search {
                    query,
                    limit,
                    path_prefix,
                }
            }
            "clear" => VectorOp::Clear,
            other => return Err(RpcError::msg(format!("Unknown vector operation: {other}"))),
        };

        let index = {
            let state = self
                .state
                .lock()
                .map_err(|_| RpcError::msg("Vector index state unavailable."))?;
            state.vector_indexes.get(&key).cloned()
        };
        let index = match index {
            Some(existing) => existing,
            None => {
                let cwd_for_new = cwd.clone();
                let created = tokio::task::spawn_blocking(move || {
                    Arc::new(AsyncMutex::new(LocalVectorIndex::new(
                        &cwd_for_new,
                        LocalVectorIndexOptions::default(),
                    )))
                })
                .await
                .map_err(|e| RpcError::msg(format!("Vector index init failed: {e}")))?;
                let mut state = self
                    .state
                    .lock()
                    .map_err(|_| RpcError::msg("Vector index state unavailable."))?;
                Arc::clone(state.vector_indexes.entry(key).or_insert(created))
            }
        };

        let mut guard = index.lock_owned().await;
        tokio::task::spawn_blocking(move || {
            guard.load();
            match parsed_op {
                VectorOp::Status => Ok(serde_json::to_value(guard.status())?),
                VectorOp::Index { force } => {
                    let status = guard.index_workspace(force)?;
                    Ok(serde_json::to_value(status)?)
                }
                VectorOp::Search {
                    query,
                    limit,
                    path_prefix,
                } => {
                    let hits = guard.search(&query, &VectorSearchOptions { limit, path_prefix });
                    Ok(serde_json::to_value(hits)?)
                }
                VectorOp::Clear => {
                    guard.clear()?;
                    Ok(json!({ "ok": true }))
                }
            }
        })
        .await
        .map_err(|e| RpcError::msg(format!("Vector index task failed: {e}")))?
    }

    // -----------------------------------------------------------------------
    // 12. context (2 ops)
    // -----------------------------------------------------------------------
    fn handle_context(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "context operation")?;
        let chat_id = opt_string(req, "chatId");
        let entry = self.get_context_agent(chat_id);
        match op {
            "raw" => {
                let Some((_, agent)) = entry else {
                    return Ok(Value::Null);
                };
                let Ok(guard) = agent.try_lock() else {
                    return Ok(Value::Null);
                };
                let max_chars = opt_usize(req, "maxCharsPerMessage").unwrap_or(12_000);
                let max_messages = opt_usize(req, "maxMessages").unwrap_or(60);
                Ok(serde_json::to_value(
                    guard.get_raw_context_preview(max_chars, max_messages),
                )?)
            }
            "compact" => {
                let Some((resolved_chat_id, agent)) = entry else {
                    return Ok(json!({
                        "beforeTokens": 0,
                        "afterTokens": 0,
                        "compacted": false,
                        "event": null,
                        "breakdown": null,
                    }));
                };
                let Ok(mut guard) = agent.try_lock() else {
                    return Err(RpcError::msg("Context is busy while a task is running."));
                };
                let options = req.get("options").and_then(Value::as_object);
                let keep_recent = options.and_then(|o| opt_usize(o, "keepRecentMessages"));
                let synthesized = options
                    .and_then(|o| o.get("synthesizedFindings"))
                    .and_then(Value::as_str);
                let result = guard.force_compact(keep_recent, synthesized);
                self.send(
                    "contextBudget",
                    json!({
                        "chatId": resolved_chat_id,
                        "budget": result.breakdown,
                    }),
                );
                Ok(serde_json::to_value(result)?)
            }
            other => Err(RpcError::msg(format!("Unknown context operation: {other}"))),
        }
    }

    // -----------------------------------------------------------------------
    // 13. chats (2 ops)
    // -----------------------------------------------------------------------
    fn handle_chats(&self, req: &Map<String, Value>) -> RpcResult<Value> {
        let op = require_string(req, "op", "chats operation")?;
        let file = self.data_dir.join("chats.json");
        match op {
            "load" => {
                let meta = match fs::symlink_metadata(&file) {
                    Ok(m) => m,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Ok(Value::Array(Vec::new()));
                    }
                    Err(e) => {
                        return Err(RpcError::msg(format!("Failed to stat chats.json: {e}")));
                    }
                };
                if !meta.file_type().is_file() {
                    return Err(RpcError::msg("chats.json is not a regular file."));
                }
                if meta.len() > MAX_CHATS_BYTES as u64 {
                    return Err(RpcError::msg(
                        "Chat history exceeds maximum storage limit (32 MB).",
                    ));
                }
                let raw = match fs::read_to_string(&file) {
                    Ok(s) => s,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Ok(Value::Array(Vec::new()));
                    }
                    Err(e) => {
                        return Err(RpcError::msg(format!("Failed to read chats.json: {e}")));
                    }
                };
                match serde_json::from_str::<Value>(&raw) {
                    Ok(Value::Array(arr)) => Ok(Value::Array(arr)),
                    Ok(_) => Err(RpcError::msg("chats.json must contain a JSON array.")),
                    Err(e) => Err(RpcError::msg(format!("Failed to parse chats.json: {e}"))),
                }
            }
            "save" => {
                let chats = req
                    .get("chats")
                    .filter(|v| v.is_array())
                    .ok_or_else(|| RpcError::msg("Chats payload must be an array."))?;
                let bytes = serde_json::to_vec(chats)?;
                if bytes.len() > MAX_CHATS_BYTES {
                    return Err(RpcError::msg(
                        "Chat history exceeds maximum storage limit (32 MB).",
                    ));
                }
                write_file_atomic(&file, &bytes, true)?;
                Ok(json!({ "ok": true, "bytes": bytes.len() }))
            }
            other => Err(RpcError::msg(format!("Unknown chats operation: {other}"))),
        }
    }

    // -----------------------------------------------------------------------
    // Non-RPC operations
    // -----------------------------------------------------------------------
    async fn emit_library(&self, mode: OptimizationMode) {
        let dir = self.local.models_dir();
        let mut hardware = self.local.detect_hardware().await;
        let snapshot = DiscoveryHardware {
            total_ram_mb: hardware.ram,
            available_ram_mb: hardware.available,
            commit_free_mb: hardware.commit_free_mb,
            total_vram_mb: hardware.vram,
            free_vram_mb: hardware.free_vram,
            is_unified_memory: hardware.is_unified_memory,
        };

        let mut arch_map = self
            .state
            .lock()
            .ok()
            .map(|s| s.model_architectures.clone())
            .unwrap_or_default();

        for m in CATALOG {
            for q in m.quants {
                let Some(part0) = q.parts.first() else {
                    continue;
                };
                let key = part0.file;
                let file_name = Path::new(key)
                    .file_name()
                    .unwrap_or_else(|| std::ffi::OsStr::new(key));
                let path = dir.join(file_name);
                let size_ok = fs::metadata(&path).map(|s| s.len()).ok() == Some(part0.size);
                if !size_ok {
                    arch_map.remove(key);
                    continue;
                }
                if !arch_map.contains_key(key) {
                    let info = self.local.inspect_model_file(&path);
                    if info.valid {
                        if let Some(gguf) = info.info {
                            arch_map.insert(key.to_string(), arch_to_hint(&gguf.arch));
                        }
                    }
                }
            }
        }

        if let Ok(mut state) = self.state.lock() {
            state.model_architectures = arch_map.clone();
        }

        let ranking = rank_quants(&snapshot, mode, Some(&arch_map));
        if let Some(first) = ranking.first() {
            hardware.recommended = first.best.model_id.clone();
            hardware.context = first.best.recommended_context;
        }

        let models: Vec<Value> = CATALOG
            .iter()
            .filter_map(|m| {
                let ranked = ranking.iter().find(|r| r.best.model_id == m.id)?;
                let quants: Vec<Value> = m
                    .quants
                    .iter()
                    .map(|q| {
                        let mut installed_all = true;
                        let mut partial_bytes = 0u64;
                        for part in q.parts {
                            let fname = Path::new(part.file)
                                .file_name()
                                .unwrap_or_else(|| std::ffi::OsStr::new(part.file));
                            let p_path = dir.join(fname);
                            let full_size = fs::metadata(&p_path).map(|s| s.len()).ok();
                            if full_size == Some(part.size) {
                                partial_bytes = partial_bytes.saturating_add(part.size);
                            } else {
                                installed_all = false;
                                let mut part_os = p_path.into_os_string();
                                part_os.push(".part");
                                let p_len = fs::metadata(PathBuf::from(part_os))
                                    .map(|s| s.len())
                                    .unwrap_or(0);
                                partial_bytes = partial_bytes.saturating_add(p_len);
                            }
                        }
                        let primary_name = q
                            .parts
                            .first()
                            .and_then(|p| Path::new(p.file).file_name())
                            .unwrap_or_else(|| std::ffi::OsStr::new(m.file));
                        let primary_path = dir.join(primary_name);
                        let variant = ranked.variants.iter().find(|v| v.quant_id == q.id);
                        json!({
                            "id": q.id,
                            "label": q.label,
                            "size": q.size,
                            "parts": q.parts.len(),
                            "path": primary_path.to_string_lossy(),
                            "installed": installed_all,
                            "partial": if installed_all { 0 } else { partial_bytes },
                            "fit": variant.map(|v| v.fit),
                            "explanation": variant.map(|v| v.reason.as_str()).unwrap_or(""),
                        })
                    })
                    .collect();

                let rec_quant_id = &ranked.best.quant_id;
                let rec = quants
                    .iter()
                    .find(|q| q.get("id").and_then(Value::as_str) == Some(rec_quant_id.as_str()))
                    .or_else(|| quants.first());
                Some(json!({
                    "id": m.id,
                    "name": m.name,
                    "publisher": m.publisher,
                    "tag": m.tag,
                    "defaultQuant": m.default_quant,
                    "recommendedQuant": rec_quant_id,
                    "quants": quants,
                    "size": rec.and_then(|r| r.get("size")).cloned().unwrap_or(json!(m.size)),
                    "path": rec.and_then(|r| r.get("path")).cloned().unwrap_or(json!("")),
                    "installed": rec.and_then(|r| r.get("installed")).cloned().unwrap_or(json!(false)),
                    "partial": rec.and_then(|r| r.get("partial")).cloned().unwrap_or(json!(0)),
                }))
            })
            .collect();

        self.send("library", json!({ "hardware": hardware, "models": models }));
    }

    async fn load(self: &Arc<Self>, req: LocalLoadRequest) {
        let (cancel, loading_gen) = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.loading.is_some() || state.current.is_some() {
                let busy_loading = state.loading.is_some();
                drop(state);
                let mut payload = active_model_to_json(self.local.active_model().as_ref());
                if let Value::Object(ref mut m) = payload {
                    m.insert("busy".to_string(), Value::Bool(true));
                    m.insert(
                        "text".to_string(),
                        Value::String(
                            if busy_loading {
                                "A model is already loading. Wait or cancel it first."
                            } else {
                                "Wait for the current task to finish before loading a model."
                            }
                            .to_string(),
                        ),
                    );
                }
                self.send("localError", payload);
                return;
            }
            let sig = CancelSignal::new();
            state.measured = false;
            state.loading_gen = state.loading_gen.wrapping_add(1);
            let generation = state.loading_gen;
            state.loading = Some(sig.clone());
            (sig, generation)
        };
        let loading_guard = LoadingGuard {
            state: &self.state,
            generation: loading_gen,
        };
        self.pause_benchmark();

        self.send("localProgress", json!({ "text": "Preparing model…" }));
        let host = Arc::clone(self);
        let progress_cb = move |text: &str| {
            host.send("localProgress", json!({ "text": text }));
        };
        let opt_mode = req.engine.as_ref().and_then(|e| e.optimization_mode);
        match self
            .local
            .load_local(&req, &cancel, Some(&progress_cb))
            .await
        {
            Ok(_ctx) => {
                if let Some(active) = self.local.active_model() {
                    if let Ok(val) = serde_json::to_value(active) {
                        self.send("localReady", val);
                    }
                }
                loading_guard.clear();
                let host_bench = Arc::clone(self);
                tokio::spawn(async move {
                    host_bench.benchmark(false).await;
                });
            }
            Err(err) => {
                self.emit_library(opt_mode.unwrap_or_default()).await;
                let mut payload = active_model_to_json(self.local.active_model().as_ref());
                if let Value::Object(ref mut m) = payload {
                    m.insert(
                        "text".to_string(),
                        Value::String(if cancel.is_cancelled() {
                            "Cancelled. Partial downloads can be resumed.".to_string()
                        } else {
                            err.to_string()
                        }),
                    );
                }
                self.send("localError", payload);
                loading_guard.clear();
            }
        }
    }

    async fn benchmark(&self, force: bool) {
        let Some(model) = self.local.active_model() else {
            return;
        };
        let (cancel, measuring_gen) = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.current.is_some() || state.measuring.is_some() {
                return;
            }
            let sig = CancelSignal::new();
            state.measuring_gen = state.measuring_gen.wrapping_add(1);
            let generation = state.measuring_gen;
            state.measuring = Some(sig.clone());
            (sig, generation)
        };
        let _measuring_guard = MeasuringGuard {
            state: &self.state,
            generation: measuring_gen,
        };
        self.send("calibration", json!({ "phase": "measuring" }));

        let hw = self.local.detect_hardware().await;
        let device = hw
            .devices
            .iter()
            .find(|d| d.id == model.backend)
            .map(|d| d.name.clone())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| {
                if hw.cpu.is_empty() {
                    model.backend.clone()
                } else {
                    hw.cpu.clone()
                }
            });
        let api_base = self.local.get_active_api_base();
        let model_alias = self.local.get_active_model_alias();
        let client = self.http.clone();

        let measure_result: Result<crate::runtime::calibration::TuneResult, String> = async {
            let url = chat_completions_url(&api_base);
            if url.is_empty() {
                return Err("No active local inference endpoint configured.".to_string());
            }
            let resp = client
                .post(url)
                .timeout(Duration::from_secs(30))
                .json(&json!({
                    "model": model_alias,
                    "max_tokens": 24,
                    "temperature": 0,
                    "stream": false,
                    "messages": [{ "role": "user", "content": "Say ok." }]
                }))
                .send()
                .await
                .map_err(|e| e.to_string())?;
            if !resp.status().is_success() {
                return Err(format!(
                    "Calibration request returned HTTP {}",
                    resp.status()
                ));
            }
            let body = resp.text().await.map_err(|e| e.to_string())?;
            parse_completion_timings(&body).map_err(|e| e.to_string())
        }
        .await;

        let cal_res: Result<Profile, String> = if cancel.is_cancelled() {
            Err("paused".to_string())
        } else {
            let model_path = Path::new(&model.path);
            let fp = model
                .hardware_fingerprint
                .as_deref()
                .unwrap_or(hw.fingerprint.as_str());
            let cal_input = CalibrateModelInput {
                path: model_path,
                name: &model.name,
                context: model.context,
                backend: &model.backend,
                kv_cache: &model.kv_cache,
                trial_speed: None,
                n_gpu_layers: model.n_gpu_layers,
                cpu_moe_layers: None,
                batch_size: model.batch_size,
                ubatch_size: model.ubatch_size,
                engine_key: match model.engine {
                    Some(InferenceEngineId::Strata) => "strata",
                    _ => "llamacpp",
                },
            };
            calibrate_with_measure(&self.data_dir, &cal_input, &device, fp, force, || {
                match &measure_result {
                    Ok(t) => Ok(t.clone()),
                    Err(e) => Err(CalibrationError::InvalidPayload(e.clone())),
                }
            })
            .map_err(|e| e.to_string())
        };

        if !cancel.is_cancelled() {
            if let Ok(mut s) = self.state.lock() {
                s.measured = true;
            }
            match cal_res {
                Ok(result) => {
                    let _ = record_metric(
                        &self.data_dir,
                        InferenceMetricInput {
                            model_id: model.path.clone(),
                            model_name: model.name.clone(),
                            optimization_mode: model
                                .optimization_mode
                                .or(Some(OptimizationMode::Balanced)),
                            context_size: model.context as u64,
                            gpu_layers: model.n_gpu_layers.map(|v| v as f64),
                            kv_cache: Some(model.kv_cache.clone()),
                            backend: Some(model.backend.clone()),
                            prompt_tps: (result.prefill > 0).then_some(result.prefill as f64),
                            gen_tps: (result.decode > 0.0).then_some(result.decode),
                            peak_ram_mb: Some((hw.ram - hw.available).max(0.0).round()),
                            peak_vram_mb: (model.backend != "cpu")
                                .then_some((hw.vram - hw.free_vram).max(0.0).round()),
                            hardware_fingerprint: model
                                .hardware_fingerprint
                                .clone()
                                .or(Some(hw.fingerprint)),
                            ..Default::default()
                        },
                        crate::desktop_store::metrics::DEFAULT_MAX_METRICS,
                    );
                    self.send("calibration", json!({ "phase": "ready", "result": result }));
                }
                Err(err) => {
                    self.send("calibration", json!({ "phase": "failed", "text": err }));
                }
            }
        }
    }

    async fn ollama_models(
        &self,
        endpoint: &str,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<String>, String> {
        let host = validate_http_endpoint(endpoint)?;
        let url = Url::parse(&host)
            .and_then(|u| u.join("/api/tags"))
            .map_err(|_| {
                "Invalid server URL. Enter a valid http:// or https:// address.".to_string()
            })?;
        let req = self.http.get(url).timeout(Duration::from_secs(4)).send();
        let resp = match cancel {
            Some(tok) => tokio::select! {
                r = req => r,
                () = tok.cancelled() => return Err("Operation cancelled.".to_string()),
            },
            None => req.await,
        }
        .map_err(|_| {
            "Could not reach Ollama. Start Ollama or choose a different server in Models."
                .to_string()
        })?;
        if !resp.status().is_success() {
            return Err(
                "Could not reach Ollama. Start Ollama or choose a different server in Models."
                    .to_string(),
            );
        }
        let data: Value = resp.json().await.map_err(|_| {
            "Could not reach Ollama. Start Ollama or choose a different server in Models."
                .to_string()
        })?;
        let models = data
            .get("models")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("name").and_then(Value::as_str).map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        Ok(models)
    }

    async fn run_task(self: &Arc<Self>, task: Value) {
        let task_id = task
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let cancel_token = CancellationToken::new();
        let load_cancel = CancelSignal::new();
        let current_gen = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.current.is_some() {
                drop(state);
                self.send(
                    "error",
                    json!({ "id": task_id, "text": "Another task is running." }),
                );
                return;
            }
            state.current_gen = state.current_gen.wrapping_add(1);
            let generation = state.current_gen;
            state.current = Some(ActiveTask {
                id: task_id.clone(),
                cancel: cancel_token.clone(),
                load_cancel: load_cancel.clone(),
            });
            generation
        };
        let _active_task_guard = ActiveTaskGuard {
            state: &self.state,
            generation: current_gen,
        };

        let run_start = Instant::now();
        let first_token_ms: Arc<Mutex<Option<u64>>> = Arc::new(Mutex::new(None));
        let last_usage: Arc<Mutex<Option<crate::providers::types::ProviderUsage>>> =
            Arc::new(Mutex::new(None));

        let chat = task.get("chat").and_then(Value::as_str).unwrap_or("");
        let target_chat_id = task
            .get("chatId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(chat)
            .to_string();
        let endpoint_raw = task.get("endpoint").and_then(Value::as_str).unwrap_or("");
        let provider_str = task
            .get("provider")
            .and_then(Value::as_str)
            .unwrap_or("llamacpp");
        let provider = provider_str
            .parse::<ProviderType>()
            .unwrap_or(ProviderType::Llamacpp);

        let mut agent_arc: Option<Arc<AsyncMutex<AgentLoop>>> = None;

        let outcome: Result<(), String> = async {
            if !is_uuid_like(chat) {
                return Err("Select an existing project folder.".to_string());
            }
            let cwd_str = task
                .get("cwd")
                .and_then(Value::as_str)
                .ok_or_else(|| "Select an existing project folder.".to_string())?;
            let cwd_path = Path::new(cwd_str);
            if !cwd_path.is_absolute() || !cwd_path.is_dir() {
                return Err("Select an existing project folder.".to_string());
            }
            let prompt = task
                .get("prompt")
                .and_then(Value::as_str)
                .ok_or_else(|| "Prompt must be a string.".to_string())?;
            let endpoint = if endpoint_raw.trim().is_empty() {
                String::new()
            } else {
                validate_http_endpoint(endpoint_raw)?
            };
            let demo_file = task
                .get("demoFile")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let fast_local = provider == ProviderType::Llamacpp
                && endpoint.is_empty()
                && (task.get("fast").and_then(Value::as_bool) == Some(true) || demo_file.is_some());
            let thinking_raw = if fast_local {
                Some("off")
            } else {
                task.get("thinking").and_then(Value::as_str)
            };
            let thinking_spec = resolve_thinking(thinking_raw);
            let core_thinking = map_thinking_level(thinking_spec.id);
            let engine_cfg: Option<EngineConfig> = task
                .get("engine")
                .and_then(|v| serde_json::from_value(v.clone()).ok());
            let requested_ctx = task.get("context").and_then(Value::as_f64);
            let mmproj: Option<Option<String>> = match task.get("mmproj") {
                Some(Value::Null) => Some(None),
                Some(Value::String(s)) => Some(Some(s.clone())),
                _ => None,
            };

            let mut model_name = task
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let mut api_base = (!endpoint.is_empty()).then(|| endpoint.clone());
            let mut num_ctx: Option<u32> = None;

            if provider == ProviderType::Llamacpp {
                if !endpoint.is_empty() {
                    if let Some(req_ctx) = requested_ctx {
                        num_ctx = Some(
                            resolve_context(Some(req_ctx), req_ctx as usize)
                                .map_err(|e| e.to_string())? as u32,
                        );
                    }
                } else {
                    let gguf = task
                        .get("gguf")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            "Select a local file in Models before sending a message.".to_string()
                        })?;
                    let host = Arc::clone(self);
                    let progress_cb = move |text: &str| {
                        host.send("status", json!({ "text": text }));
                    };
                    let mmproj_ref = mmproj.as_ref().map(|o| o.as_deref());
                    let activated_ctx = self
                        .local
                        .activate(
                            gguf,
                            &load_cancel,
                            Some(&progress_cb),
                            requested_ctx.map(|v| v as usize),
                            mmproj_ref,
                            engine_cfg.as_ref(),
                        )
                        .await
                        .map_err(|e| e.to_string())?;
                    num_ctx = Some(activated_ctx as u32);
                    model_name = self.local.get_active_model_alias();
                    if let Some(active) = self.local.active_model() {
                        if active.engine == Some(InferenceEngineId::Strata) {
                            api_base = Some(self.local.get_active_api_base());
                        }
                        let has_images = task
                            .get("images")
                            .and_then(Value::as_array)
                            .is_some_and(|a| !a.is_empty());
                        if has_images && !active.vision {
                            return Err(
                                "Attach a vision projector (mmproj) in Models to send images to this local model."
                                    .to_string(),
                            );
                        }
                    }
                }
            } else if let Some(req_ctx) = requested_ctx {
                num_ctx = Some(
                    resolve_context(Some(req_ctx), req_ctx as usize)
                        .map_err(|e| e.to_string())? as u32,
                );
            }

            if provider == ProviderType::Ollama {
                self.send("status", json!({ "text": "Checking Ollama…" }));
                let models = self.ollama_models(&endpoint, Some(&cancel_token)).await?;
                let found = models
                    .iter()
                    .any(|m| m == &model_name || m == &format!("{model_name}:latest"));
                if !found {
                    return Err(format!(
                        "Ollama does not have {model_name}. Choose an installed model in Models."
                    ));
                }
            }

            let session_dir = self.data_dir.join("chats").join(chat);
            let ctx = AgentContext {
                fast_local: Some(fast_local),
                demo_file: demo_file.clone(),
                session_dir: Some(session_dir.to_string_lossy().into_owned()),
                file_checkpoints_only: Some(true),
                thinking_level: Some(core_thinking),
                cwd: cwd_str.to_string(),
                auto_approve: demo_file.is_none()
                    && task.get("auto").and_then(Value::as_bool) == Some(true),
                allow_test_edits: None,
                model: model_name,
                ollama_host: if endpoint.is_empty() {
                    DEFAULT_OLLAMA_ENDPOINT.to_string()
                } else {
                    endpoint.clone()
                },
                provider: Some(provider),
                api_base,
                api_key: task
                    .get("key")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned),
                num_ctx,
                interactive: Some(true),
                trust_project_mcp: Some(false),
                hardware_profile: None,
                architect_model: None,
                mode: None,
                llama_config: None,
                stagnation_thresholds: None,
                max_output_tokens: Some(thinking_spec.max_output_tokens as u32),
                reasoning_budget: (thinking_spec.budget > 0)
                    .then_some(thinking_spec.budget as u32),
                command_timeout_ms: None,
            };

            let host_for_sink = Arc::clone(self);
            let chat_id_for_sink = target_chat_id.clone();
            let task_id_for_sink = task_id.clone();
            let cwd_for_sink = cwd_str.to_string();
            let ft_sink = Arc::clone(&first_token_ms);
            let usage_sink = Arc::clone(&last_usage);
            let event_sink: AgentEventSink = Arc::new(move |evt: AgentEvent| match evt {
                AgentEvent::Token { text } => {
                    if let Ok(mut ft) = ft_sink.lock() {
                        if ft.is_none() {
                            *ft = Some(run_start.elapsed().as_millis() as u64);
                        }
                    }
                    host_for_sink.send("token", json!({ "text": text }));
                }
                AgentEvent::Reasoning { text } => {
                    if let Ok(mut ft) = ft_sink.lock() {
                        if ft.is_none() {
                            *ft = Some(run_start.elapsed().as_millis() as u64);
                        }
                    }
                    host_for_sink.send("reasoning", json!({ "text": text }));
                }
                AgentEvent::AssistantMessage { content } => {
                    host_for_sink.send("assistant", json!({ "text": content }));
                }
                AgentEvent::ToolCallStarted {
                    tool_name,
                    arguments,
                    ..
                } => {
                    let mut parts = vec![tool_name.replace('_', " ")];
                    if let Some(p) = arguments.get("path").and_then(Value::as_str) {
                        parts.push(p.to_string());
                    }
                    host_for_sink.send(
                        "status",
                        json!({ "text": parts.join(" "), "transient": true }),
                    );
                }
                AgentEvent::ToolCallResult { result } => {
                    let truncated: String = result.output.chars().take(8000).collect();
                    let failed = result.is_error;
                    host_for_sink.send(
                        "tool",
                        json!({ "name": result.tool_name, "text": truncated, "failed": failed }),
                    );
                    emit_patch_events_for_tool_result(
                        &host_for_sink,
                        &cwd_for_sink,
                        &task_id_for_sink,
                        &chat_id_for_sink,
                        &result,
                    );
                }
                AgentEvent::Warning { message } => {
                    host_for_sink.send("warning", json!({ "text": message }));
                }
                AgentEvent::Error { message } => {
                    host_for_sink.send("error", json!({ "text": message }));
                }
                AgentEvent::Info { message } => {
                    host_for_sink.send("status", json!({ "text": message }));
                }
                AgentEvent::Usage { usage } => {
                    if let Ok(mut u) = usage_sink.lock() {
                        *u = Some(usage.clone());
                    }
                    host_for_sink.send(
                        "usage",
                        json!({
                            "tokens": usage.total_tokens,
                            "promptTokens": usage.prompt_tokens,
                            "completionTokens": usage.completion_tokens,
                            "durationMs": usage.duration_ms,
                            "genTps": (usage.tokens_per_second > 0.0).then_some(usage.tokens_per_second),
                            "prefillTps": usage.prefill_tokens_per_second.filter(|&v| v > 0.0),
                            "promptMs": usage.prompt_ms,
                            "predictedMs": usage.predicted_ms,
                        }),
                    );
                }
                AgentEvent::Compacted { event } => {
                    host_for_sink.send(
                        "compacted",
                        json!({
                            "chatId": chat_id_for_sink,
                            "turn": event.turn,
                            "beforeTokens": event.before_tokens,
                            "afterTokens": event.after_tokens,
                            "timestamp": event.timestamp,
                        }),
                    );
                }
                AgentEvent::MentionedFiles { files } => {
                    host_for_sink.send(
                        "status",
                        json!({ "text": format!("Reading {}", files.join(", ")) }),
                    );
                }
                AgentEvent::StateChanged { .. }
                | AgentEvent::Verification { .. }
                | AgentEvent::CommandProgress { .. }
                | AgentEvent::TurnCompleted { .. } => {}
            });

            let prompt_handler: Arc<dyn PromptHandler> = Arc::new(HostPromptHandler {
                host: Arc::clone(self),
                cancel: cancel_token.clone(),
            });

            let mut agent = AgentLoop::new(ctx, None, Some(event_sink), Some(prompt_handler));
            if let Some(mode_str) = task.get("mode").and_then(Value::as_str) {
                if mode_str != "auto" {
                    agent.set_mode(parse_task_mode(mode_str));
                }
            }

            self.send("status", json!({ "text": "Opening workspace…" }));
            agent.init().await.map_err(|e| e.to_string())?;
            let budget = agent.get_context_budget();
            self.send(
                "contextBudget",
                json!({ "chatId": target_chat_id, "budget": budget }),
            );

            let valid_images: Option<Vec<ChatImage>> =
                task.get("images").and_then(Value::as_array).map(|arr| {
                    arr.iter()
                        .filter_map(|v| serde_json::from_value::<ChatImage>(v.clone()).ok())
                        .filter(|img| is_valid_data_image_url(&img.url))
                        .collect()
                });

            if !cancel_token.is_cancelled() {
                if let Err(err) = agent.run(prompt, valid_images).await {
                    if !cancel_token.is_cancelled() {
                        self.send("error", json!({ "text": err.to_string() }));
                    }
                }
            }
            let end_budget = agent.get_context_budget();
            self.send(
                "contextBudget",
                json!({ "chatId": target_chat_id, "budget": end_budget }),
            );

            if let Some(ref df) = demo_file {
                if !cancel_token.is_cancelled()
                    && Path::new(df).file_name().and_then(|n| n.to_str()) == Some(df.as_str())
                {
                    if let Ok(content) = fs::read_to_string(cwd_path.join(df)) {
                        let passed = check_demo(df, &content);
                        self.send(
                            if passed { "success" } else { "warning" },
                            json!({
                                "text": if passed {
                                    "Demo complete. The file matches the expected edit."
                                } else {
                                    "The demo file does not match the expected edit. Review the changes or try a fresh copy."
                                }
                            }),
                        );
                    }
                }
            }

            let wrapped = Arc::new(AsyncMutex::new(agent));
            self.remember_context_agent(&target_chat_id, Arc::clone(&wrapped));
            agent_arc = Some(wrapped);
            Ok(())
        }
        .await;

        if let Err(err) = outcome {
            if !cancel_token.is_cancelled() {
                self.send("error", json!({ "text": err }));
            }
        }

        // Record local inference metric when applicable.
        if let Some(active) = self.local.active_model() {
            if provider == ProviderType::Llamacpp
                && endpoint_raw.trim().is_empty()
                && !cancel_token.is_cancelled()
            {
                let hw = self.local.detect_hardware().await;
                let usage = last_usage.lock().ok().and_then(|g| g.clone());
                let ft = first_token_ms.lock().ok().and_then(|g| *g);
                let utilization = if let Some(ref a) = agent_arc {
                    a.try_lock()
                        .ok()
                        .map(|g| g.get_context_budget().utilization)
                } else {
                    None
                };
                let _ = record_metric(
                    &self.data_dir,
                    InferenceMetricInput {
                        model_id: active.path.clone(),
                        model_name: active.name.clone(),
                        optimization_mode: active.optimization_mode,
                        context_size: active.context as u64,
                        gpu_layers: active.n_gpu_layers.map(|v| v as f64),
                        kv_cache: Some(active.kv_cache.clone()),
                        backend: Some(active.backend.clone()),
                        ttft_ms: ft.map(|v| v as f64),
                        prompt_tps: usage
                            .as_ref()
                            .and_then(|u| u.prefill_tokens_per_second)
                            .filter(|&v| v > 0.0),
                        gen_tps: usage
                            .as_ref()
                            .map(|u| u.tokens_per_second)
                            .filter(|&v| v > 0.0),
                        prompt_tokens: usage.as_ref().map(|u| u.prompt_tokens as f64),
                        tokens_generated: usage.as_ref().map(|u| u.completion_tokens as f64),
                        peak_ram_mb: Some((hw.ram - hw.available).max(0.0).round()),
                        peak_vram_mb: (active.backend != "cpu")
                            .then_some((hw.vram - hw.free_vram).max(0.0).round()),
                        context_utilization: utilization,
                        hardware_fingerprint: active
                            .hardware_fingerprint
                            .clone()
                            .or(Some(hw.fingerprint)),
                        ..Default::default()
                    },
                    crate::desktop_store::metrics::DEFAULT_MAX_METRICS,
                );
            }
        }

        if let Some(a) = agent_arc {
            if let Ok(mut guard) = a.try_lock() {
                guard.close().await;
            }
        }

        self.send("done", json!({ "cancelled": cancel_token.is_cancelled() }));

        let should_bench = {
            if let Ok(mut s) = self.state.lock() {
                if s.current_gen == current_gen {
                    s.current = None;
                }
                !s.measured
            } else {
                false
            }
        };
        if should_bench && self.local.active_model().is_some() {
            let host = Arc::clone(self);
            tokio::spawn(async move {
                host.benchmark(false).await;
            });
        }
    }

    fn handle_read_image(&self, path_opt: Option<&str>, cwd_opt: Option<&str>) {
        let result: Result<(String, String), String> = (|| {
            let raw_path = path_opt
                .filter(|p| !p.is_empty() && !p.contains('\0'))
                .ok_or_else(|| "Choose a local image file.".to_string())?;
            let path = Path::new(raw_path);
            if !path.is_absolute() {
                return Err("Choose a local image file.".to_string());
            }
            let detected_mime = image_mime_from_path(raw_path)
                .filter(|m| CHAT_IMAGE_MIMES.contains(m))
                .ok_or_else(|| {
                    "Unsupported image format. Choose PNG, JPEG, WebP, or GIF.".to_string()
                })?;

            let resolved_str = path.to_string_lossy();
            let key = normalize_compare_path(path);
            if let Some(cwd_raw) = cwd_opt {
                let cwd = Path::new(cwd_raw);
                if cwd.is_absolute() {
                    let _ =
                        resolve_safe_path(&resolved_str, cwd, false).map_err(|e| e.to_string())?;
                } else {
                    return Err(
                        "Image path was not authorized. Select it with the file picker."
                            .to_string(),
                    );
                }
            } else {
                let allowed = self
                    .state
                    .lock()
                    .map(|s| s.allowed_image_paths.contains(&key))
                    .unwrap_or(false);
                if !allowed {
                    return Err(
                        "Image path was not authorized. Select it with the file picker."
                            .to_string(),
                    );
                }
            }

            let meta = fs::symlink_metadata(path)
                .map_err(|_| "Image must be a regular file under 8 MB.".to_string())?;
            if !meta.file_type().is_file() || meta.len() > MAX_IMAGE_BYTES {
                return Err("Image must be a regular file under 8 MB.".to_string());
            }
            let bytes = fs::read(path).map_err(|e| e.to_string())?;
            if !has_valid_image_magic(&bytes, detected_mime) {
                return Err("Selected file is not a valid image.".to_string());
            }
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let data_url = format!(
                "data:{detected_mime};base64,{}",
                BASE64_STANDARD.encode(&bytes)
            );
            Ok((name, data_url))
        })();

        match result {
            Ok((name, url)) => self.send("imageData", json!({ "name": name, "url": url })),
            Err(text) => self.send("imageError", json!({ "text": text })),
        }
    }
}

impl Drop for DesktopHost {
    fn drop(&mut self) {
        self.shutdown_sync();
    }
}

struct HostPromptHandler {
    host: Arc<DesktopHost>,
    cancel: CancellationToken,
}

impl PromptHandler for HostPromptHandler {
    fn confirm_approval<'a>(
        &'a self,
        tool_name: &'a str,
        args: &'a Map<String, Value>,
        reason: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = bool> + Send + 'a>> {
        Box::pin(async move {
            if self.cancel.is_cancelled() || self.host.is_shutting_down() {
                return false;
            }
            let ticket = generate_uuid_v4();
            let (tx, rx) = oneshot::channel();
            {
                let Ok(mut state) = self.host.state.lock() else {
                    return false;
                };
                state.approvals.insert(ticket.clone(), tx);
            }
            let text = serde_json::to_string_pretty(args).unwrap_or_else(|_| "{}".to_string());
            self.host.send(
                "approval",
                json!({
                    "ticket": ticket,
                    "name": tool_name,
                    "reason": reason,
                    "text": text,
                }),
            );
            tokio::select! {
                res = rx => res.unwrap_or(false),
                () = self.cancel.cancelled() => {
                    if let Ok(mut state) = self.host.state.lock() {
                        state.approvals.remove(&ticket);
                    }
                    false
                }
            }
        })
    }

    fn on_progress(&self, progress: CommandProgress) {
        if let Some(last) = progress.last_output {
            self.host
                .send("status", json!({ "text": last, "transient": true }));
        }
    }
}

// ===========================================================================
// Helpers & Parsers
// ===========================================================================

fn relative_change_path(cwd: &Path, raw: &str) -> String {
    let clean_raw = strip_verbatim_prefix(Path::new(raw));
    let clean_cwd = strip_verbatim_prefix(cwd);
    let raw_str = clean_raw.to_string_lossy().replace('\\', "/");
    let cwd_str = clean_cwd.to_string_lossy().replace('\\', "/");
    let cwd_trimmed = cwd_str.trim_end_matches('/');

    if clean_raw.is_absolute() && !cwd_trimmed.is_empty() {
        let matched = if cfg!(windows) {
            raw_str
                .get(..cwd_trimmed.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(cwd_trimmed))
        } else {
            raw_str.starts_with(cwd_trimmed)
        };
        if matched {
            let rest = &raw_str[cwd_trimmed.len()..];
            if let Some(rel) = rest.strip_prefix('/') {
                return rel.to_string();
            }
        }
    }
    raw_str
}

fn emit_patch_events_for_tool_result(
    host: &DesktopHost,
    cwd_str: &str,
    task_id: &str,
    chat_id: &str,
    result: &crate::engine::types::DurableToolResult,
) {
    let Some(fc) = result.file_changes.as_ref() else {
        return;
    };
    if !fc.changed && fc.content_before == fc.content_after {
        return;
    }
    let name = relative_change_path(Path::new(cwd_str), &fc.path);
    if crate::secret_redactor::is_sensitive_file(&name) {
        return;
    }
    let before_str = fc.content_before.as_deref().unwrap_or("");
    let after_str = fc.content_after.as_deref().unwrap_or("");
    let patch = match compute_patch_data(before_str, after_str) {
        Some(p) => {
            if p.rows.is_empty() && p.added == 0 && p.removed == 0 && !p.truncated {
                return;
            }
            p
        }
        None => {
            // Myers diff complexity cap exceeded on a real change: still emit a truncated
            // preview and persist the undo snapshot so large edits remain recoverable.
            if !fc.changed || before_str == after_str {
                return;
            }
            PatchData {
                added: 0,
                removed: 0,
                rows: Vec::new(),
                truncated: true,
                hunks: None,
            }
        }
    };
    let change_id = result.call_id.clone();
    host.send(
        "patch",
        json!({
            "name": name,
            "patch": patch,
            "changeId": change_id,
            "before": fc.content_before,
            "after": fc.content_after,
        }),
    );

    let snapshot_id = if !result.is_error && fc.changed {
        fc.content_after.as_deref().and_then(|after| {
            save_snapshot(
                &host.data_dir,
                &Snapshot {
                    root: cwd_str.to_string(),
                    name: name.clone(),
                    before: fc.content_before.clone(),
                    after: after.to_string(),
                    task_id: Some(task_id.to_string()),
                    chat_id: Some(chat_id.to_string()),
                    created_at: None,
                },
            )
            .ok()
            .flatten()
        })
    } else {
        None
    };

    host.send(
        "patchStatus",
        json!({
            "status": result.status.as_str(),
            "snapshotId": snapshot_id,
            "changeId": change_id,
            "name": name,
        }),
    );
}

fn require_string<'a>(req: &'a Map<String, Value>, key: &str, label: &str) -> RpcResult<&'a str> {
    req.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| RpcError::msg(format!("Invalid {label}.")))
}

fn opt_string<'a>(req: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    req.get(key).and_then(Value::as_str)
}

fn opt_usize(req: &Map<String, Value>, key: &str) -> Option<usize> {
    req.get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as usize)
}

fn opt_u64(req: &Map<String, Value>, key: &str) -> Option<u64> {
    req.get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as u64)
}

fn opt_f64(req: &Map<String, Value>, key: &str) -> Option<f64> {
    req.get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
}

fn require_string_array(
    req: &Map<String, Value>,
    key: &str,
    label: &str,
) -> RpcResult<Vec<String>> {
    let arr = req
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| RpcError::msg(format!("Invalid {label}.")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| RpcError::msg(format!("Invalid {label}.")))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn require_workspace_dir(raw: Option<&Value>) -> RpcResult<PathBuf> {
    let s = raw
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty() && !s.contains('\0'))
        .ok_or_else(|| RpcError::msg("Open a valid project folder."))?;
    let p = Path::new(s);
    if !p.is_absolute() || !p.is_dir() {
        return Err(RpcError::msg("Open a valid project folder."));
    }
    Ok(p.canonicalize().unwrap_or_else(|_| p.to_path_buf()))
}

fn normalize_compare_path(path: &Path) -> String {
    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let mut s = resolved.to_string_lossy().into_owned();
    if cfg!(windows) {
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            s = stripped.to_string();
        }
        s.make_ascii_lowercase();
    }
    s
}

fn validate_http_endpoint(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_OLLAMA_ENDPOINT.to_string());
    }
    let parsed = Url::parse(trimmed).map_err(|_| {
        "Invalid server URL. Enter a valid http:// or https:// address.".to_string()
    })?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return Err("Server URL must use http:// or https://.".to_string());
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err("Server URL is missing a hostname.".to_string());
    }
    Ok(parsed.to_string())
}

fn has_valid_image_magic(bytes: &[u8], mime: &str) -> bool {
    match mime {
        "image/png" => {
            bytes.len() >= 8 && bytes[..8] == [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
        }
        "image/jpeg" => bytes.len() >= 3 && bytes[..3] == [0xff, 0xd8, 0xff],
        "image/gif" => bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a"),
        "image/webp" => bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP",
        _ => false,
    }
}

fn is_valid_data_image_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.starts_with("data:image/png;base64,")
        || lower.starts_with("data:image/jpeg;base64,")
        || lower.starts_with("data:image/webp;base64,")
        || lower.starts_with("data:image/gif;base64,")
}

fn is_uuid_like(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    bytes.iter().enumerate().all(|(i, &b)| match i {
        8 | 13 | 18 | 23 => b == b'-',
        _ => b.is_ascii_hexdigit(),
    })
}

fn strip_think_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    loop {
        let lower = rest.to_ascii_lowercase();
        let Some(start) = lower.find("<think>") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 7..];
        let after_lower = after_open.to_ascii_lowercase();
        match after_lower.find("</think>") {
            Some(end) => rest = &after_open[end + 8..],
            None => break,
        }
    }
    out.trim().to_string()
}

fn build_ready_providers() -> Vec<Value> {
    let mut out: Vec<Value> = SUPPORTED_PROVIDERS
        .iter()
        .map(|p| {
            json!({
                "name": p.name.as_str(),
                "defaultModel": p.default_model,
                "type": if p.is_cloud { "cloud" } else { "local" },
            })
        })
        .collect();
    out.push(json!({ "name": "lmstudio", "defaultModel": "local-model", "type": "local" }));
    out.push(json!({ "name": "vllm", "defaultModel": "local-model", "type": "local" }));
    out
}

fn parse_optimization_mode(raw: Option<&str>) -> OptimizationMode {
    match raw {
        Some("performance") => OptimizationMode::Performance,
        Some("low-memory") => OptimizationMode::LowMemory,
        Some("battery-saver") => OptimizationMode::BatterySaver,
        _ => OptimizationMode::Balanced,
    }
}

fn parse_search_options(val: Option<&Value>) -> SearchOptions {
    let Some(obj) = val.and_then(Value::as_object) else {
        return SearchOptions::default();
    };
    SearchOptions {
        regex: obj.get("regex").and_then(Value::as_bool) == Some(true),
        case_sensitive: obj.get("caseSensitive").and_then(Value::as_bool) == Some(true),
        whole_word: obj.get("wholeWord").and_then(Value::as_bool) == Some(true),
        include_ignored: obj.get("includeIgnored").and_then(Value::as_bool) == Some(true),
        max_results: opt_usize(obj, "maxResults").or_else(|| opt_usize(obj, "maxMatches")),
        max_files: opt_usize(obj, "maxFiles"),
        max_file_bytes: opt_u64(obj, "maxFileBytes"),
        max_matches_per_file: opt_usize(obj, "maxMatchesPerFile"),
        skip_sensitive: obj.get("skipSensitive").and_then(Value::as_bool) == Some(true),
    }
}

fn parse_replace_options(val: Option<&Value>) -> ReplaceOptions {
    let Some(obj) = val.and_then(Value::as_object) else {
        return ReplaceOptions::default();
    };
    let expected_hashes = obj
        .get("expectedHashes")
        .and_then(Value::as_object)
        .map(|m| {
            let mut map = BTreeMap::new();
            for (k, v) in m {
                if let Some(s) = v.as_str() {
                    map.insert(k.clone(), s.to_string());
                }
            }
            map
        });
    let paths = obj.get("paths").and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect()
    });
    ReplaceOptions {
        search: parse_search_options(val),
        paths,
        apply: obj.get("apply").and_then(Value::as_bool) == Some(true),
        expected_hashes,
    }
}

fn parse_prune_policy(val: Option<&Value>) -> PrunePolicy {
    let Some(obj) = val.and_then(Value::as_object) else {
        return PrunePolicy::default();
    };
    let keep_task_ids = obj
        .get("keepTaskIds")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    PrunePolicy {
        max_age_ms: opt_f64(obj, "maxAgeMs"),
        max_count: opt_usize(obj, "maxCount"),
        max_total_bytes: opt_u64(obj, "maxTotalBytes"),
        keep_task_ids,
    }
}

fn parse_hunk_decisions(val: Option<&Value>) -> HunkDecisions {
    let Some(obj) = val.and_then(Value::as_object) else {
        return HunkDecisions::default();
    };
    if obj.contains_key("acceptedIds") || obj.contains_key("rejectedIds") {
        let accepted_ids = obj
            .get("acceptedIds")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let rejected_ids = obj
            .get("rejectedIds")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        return HunkDecisions::Sets {
            accepted_ids,
            rejected_ids,
        };
    }
    let mut map = BTreeMap::new();
    for (k, v) in obj {
        let d = match v.as_str() {
            Some("reject") => HunkDecision::Reject,
            _ => HunkDecision::Accept,
        };
        map.insert(k.clone(), d);
    }
    HunkDecisions::Map(map)
}

fn parse_metric_filter(val: Option<&Value>) -> MetricFilter {
    let Some(obj) = val.and_then(Value::as_object) else {
        return MetricFilter::default();
    };
    MetricFilter {
        model_id: opt_string(obj, "modelId").map(ToOwned::to_owned),
        optimization_mode: opt_string(obj, "optimizationMode")
            .map(|s| parse_optimization_mode(Some(s))),
        backend: opt_string(obj, "backend").map(ToOwned::to_owned),
        hardware_fingerprint: opt_string(obj, "hardwareFingerprint").map(ToOwned::to_owned),
        since_ms: opt_u64(obj, "sinceMs"),
        until_ms: opt_u64(obj, "untilMs"),
        limit: opt_usize(obj, "limit"),
    }
}

fn parse_memory_kind(raw: &str) -> RpcResult<ProjectMemoryKind> {
    match raw {
        "command" => Ok(ProjectMemoryKind::Command),
        "convention" => Ok(ProjectMemoryKind::Convention),
        "fact" | "architecture" => Ok(ProjectMemoryKind::Fact),
        "note" => Ok(ProjectMemoryKind::Note),
        other => Err(RpcError::msg(format!("Invalid memory kind: {other}"))),
    }
}

fn parse_task_mode(raw: &str) -> Option<AgentTaskMode> {
    match raw {
        "ask" => Some(AgentTaskMode::Ask),
        "plan" => Some(AgentTaskMode::Plan),
        "build" | "edit" => Some(AgentTaskMode::Build),
        "debug" => Some(AgentTaskMode::Debug),
        "review" => Some(AgentTaskMode::Review),
        "refactor" => Some(AgentTaskMode::Refactor),
        "test" | "verify" => Some(AgentTaskMode::Test),
        "research" => Some(AgentTaskMode::Research),
        _ => None,
    }
}

fn parse_load_request(req: &Map<String, Value>) -> LocalLoadRequest {
    let mmproj = match req.get("mmproj") {
        Some(Value::Null) => Some(None),
        Some(Value::String(s)) => Some(Some(s.clone())),
        _ => None,
    };
    LocalLoadRequest {
        model_id: opt_string(req, "modelId").map(ToOwned::to_owned),
        quant_id: opt_string(req, "quantId").map(ToOwned::to_owned),
        path: opt_string(req, "path").map(ToOwned::to_owned),
        context: opt_usize(req, "context"),
        mmproj,
        thinking: req
            .get("thinking")
            .and_then(|v| serde_json::from_value(v.clone()).ok()),
        engine: req
            .get("engine")
            .and_then(|v| serde_json::from_value(v.clone()).ok()),
    }
}

fn map_thinking_level(level: ThinkingLevel) -> CoreThinkingLevel {
    match level {
        ThinkingLevel::Off => CoreThinkingLevel::Off,
        ThinkingLevel::Minimal => CoreThinkingLevel::Minimal,
        ThinkingLevel::Low => CoreThinkingLevel::Low,
        ThinkingLevel::Medium => CoreThinkingLevel::Medium,
        ThinkingLevel::High => CoreThinkingLevel::High,
        ThinkingLevel::Xhigh => CoreThinkingLevel::Xhigh,
        ThinkingLevel::Max => CoreThinkingLevel::Max,
        ThinkingLevel::On => CoreThinkingLevel::On,
    }
}

fn arch_to_hint(arch: &crate::runtime::gguf::GgufArchitectureInfo) -> GgufArchitectureHint {
    let layout = arch.layout.as_ref().map(|l| TensorLayoutSummary {
        count: l.count as usize,
        bytes: l.bytes as f64,
        experts: l.experts as f64,
        layers: l.layers.iter().map(|&v| v as f64).collect(),
        routed: l.routed.iter().map(|&v| v as f64).collect(),
        ffn: l
            .ffn
            .as_ref()
            .map(|vec| vec.iter().map(|&v| v as f64).collect()),
        groups: l
            .groups
            .iter()
            .map(|(k, &v)| (k.clone(), v as f64))
            .collect(),
        types: l
            .types
            .iter()
            .map(|(k, &v)| (k.clone(), v as f64))
            .collect(),
    });
    GgufArchitectureHint {
        architecture: arch.architecture.clone(),
        name: arch.name.clone(),
        file_type: arch.file_type.map(|v| v as u32),
        block_count: arch.block_count.map(|v| v as usize),
        context_length: arch.context_length.map(|v| v as usize),
        embedding_length: arch.embedding_length.map(|v| v as usize),
        feed_forward_length: arch.feed_forward_length.map(|v| v as usize),
        attention_head_count: arch.attention_head_count.map(|v| v as usize),
        attention_head_count_kv: arch.attention_head_count_kv.map(|v| v as usize),
        key_length: arch.key_length.map(|v| v as usize),
        value_length: arch.value_length.map(|v| v as usize),
        attention_layer_count: arch.attention_layer_count.map(|v| v as usize),
        recurrent_layer_count: arch.recurrent_layer_count.map(|v| v as usize),
        sliding_window: arch.sliding_window.map(|v| v as usize),
        swa_layer_count: arch.swa_layer_count.map(|v| v as usize),
        full_attention_layer_count: arch.full_attention_layer_count.map(|v| v as usize),
        expert_count: arch.expert_count.map(|v| v as usize),
        expert_used_count: arch.expert_used_count.map(|v| v as usize),
        expert_feed_forward_length: arch.expert_feed_forward_length.map(|v| v as usize),
        expert_shared_count: arch.expert_shared_count.map(|v| v as usize),
        expert_shared_feed_forward_length: arch
            .expert_shared_feed_forward_length
            .map(|v| v as usize),
        leading_dense_block_count: arch.leading_dense_block_count.map(|v| v as usize),
        eager_table: arch.eager_table,
        is_moe: arch.is_moe,
        layout,
    }
}

fn active_model_to_json(active: Option<&ActiveModelInfo>) -> Value {
    match active.and_then(|m| serde_json::to_value(m).ok()) {
        Some(v) if v.is_object() => v,
        _ => json!({}),
    }
}

fn active_model_to_diagnostic(model: ActiveModelInfo) -> DiagnosticActiveModel {
    DiagnosticActiveModel {
        name: Some(model.name),
        path: Some(model.path),
        backend: Some(model.backend),
        context: Some(model.context),
        kv_cache: Some(model.kv_cache),
        n_gpu_layers: model.n_gpu_layers,
        batch_size: model.batch_size,
        ubatch_size: model.ubatch_size,
        threads: model.threads,
        flash_attn: model.flash_attn,
        optimization_mode: model.optimization_mode,
        vision: Some(model.vision),
        restored_from_last_good: model.restored_from_last_good,
        recovery_attempts: model.recovery_attempts,
        memory_estimate: model.memory_estimate,
    }
}

// ===========================================================================
// Focused unit tests covering all 13 RPC handler groups & lifecycle actions
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "locode-desktop-host-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn make_host(label: &str) -> (Arc<DesktopHost>, Arc<Mutex<Vec<Value>>>, PathBuf, PathBuf) {
        let data_dir = temp_dir(&format!("{label}-data"));
        let work_dir = temp_dir(&format!("{label}-work"));
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_sink = Arc::clone(&events);
        let host = DesktopHost::new(
            data_dir.clone(),
            PathBuf::from("llama-server"),
            Arc::new(move |evt| {
                events_sink.lock().expect("events lock").push(evt);
            }),
        );
        (host, events, data_dir, work_dir)
    }

    async fn rpc_call(host: &Arc<DesktopHost>, req: Value) -> Value {
        let map = req.as_object().expect("object request");
        let group = map.get("type").and_then(Value::as_str).expect("type");
        host.dispatch_rpc(group, map).await.expect("rpc ok")
    }

    #[tokio::test]
    async fn init_and_refresh_library_emit_ready_and_library() {
        let (host, events, data_dir, work_dir) = make_host("init");
        host.handle_message(json!({ "type": "init" })).await;
        tokio::time::sleep(Duration::from_millis(120)).await;

        let captured = events.lock().expect("events lock").clone();
        let ready = captured
            .iter()
            .find(|e| e.get("type").and_then(Value::as_str) == Some("ready"))
            .expect("ready event");
        let providers = ready
            .get("providers")
            .and_then(Value::as_array)
            .expect("providers array");
        assert!(providers
            .iter()
            .any(|p| p.get("name") == Some(&json!("lmstudio"))));
        assert!(providers
            .iter()
            .any(|p| p.get("name") == Some(&json!("vllm"))));
        assert!(providers
            .iter()
            .any(|p| p.get("name") == Some(&json!("ollama"))));

        assert!(
            captured
                .iter()
                .any(|e| e.get("type").and_then(Value::as_str) == Some("library")),
            "expected library event"
        );

        host.shutdown().await;
        let _ = fs::remove_dir_all(data_dir);
        let _ = fs::remove_dir_all(work_dir);
    }

    #[tokio::test]
    async fn all_13_rpc_handler_groups_dispatch_end_to_end() {
        assert_eq!(RPC_HANDLER_KEYS.len(), 13);
        assert_eq!(NON_RPC_REQUEST_TYPES.len(), 14);

        let (host, events, data_dir, work_dir) = make_host("all13");
        let cwd = work_dir.to_string_lossy().into_owned();

        // 1. workspace
        let created = rpc_call(
            &host,
            json!({
                "type": "workspace",
                "op": "createFile",
                "cwd": cwd,
                "path": "hello.txt",
                "content": "hello world",
            }),
        )
        .await;
        assert_eq!(created.get("created"), Some(&json!(true)));
        let read_res = rpc_call(
            &host,
            json!({ "type": "workspace", "op": "read", "cwd": cwd, "path": "hello.txt" }),
        )
        .await;
        assert_eq!(read_res.get("text"), Some(&json!("hello world")));
        let files_res = rpc_call(
            &host,
            json!({ "type": "workspace", "op": "files", "cwd": cwd }),
        )
        .await;
        assert!(files_res
            .get("entries")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|e| e.get("name") == Some(&json!("hello.txt")))));

        // 2. git
        let git_info = rpc_call(&host, json!({ "type": "git", "op": "info", "cwd": cwd })).await;
        assert_eq!(git_info.get("isRepo"), Some(&json!(false)));

        // 3. changes
        let hunks = rpc_call(
            &host,
            json!({
                "type": "changes",
                "op": "parseHunks",
                "beforeOrDiff": "a\nb\n",
                "after": "a\nc\n",
            }),
        )
        .await;
        assert!(hunks.as_array().is_some_and(|a| !a.is_empty()));

        // 4. terminal
        let profiles = rpc_call(&host, json!({ "type": "terminal", "op": "profiles" })).await;
        assert!(profiles.is_array());
        let list = rpc_call(&host, json!({ "type": "terminal", "op": "list" })).await;
        assert_eq!(list.as_array().map(Vec::len), Some(0));

        // 5. inference
        let modes = rpc_call(&host, json!({ "type": "inference", "op": "modes" })).await;
        assert!(modes.as_array().is_some_and(|a| !a.is_empty()));
        let active = rpc_call(&host, json!({ "type": "inference", "op": "active" })).await;
        assert!(active.is_null());
        let hw = rpc_call(&host, json!({ "type": "inference", "op": "hardware" })).await;
        assert!(hw.get("threads").is_some());

        // 6. discovery
        let dirs = rpc_call(&host, json!({ "type": "discovery", "op": "dirs" })).await;
        assert!(dirs.is_array());
        let recs = rpc_call(
            &host,
            json!({
                "type": "discovery",
                "op": "recommend",
                "limit": 3,
                "hardware": {
                    "totalRamMb": 16384.0,
                    "availableRamMb": 12000.0,
                    "totalVramMb": 8192.0,
                    "freeVramMb": 7000.0
                }
            }),
        )
        .await;
        assert!(recs
            .as_array()
            .is_some_and(|a| !a.is_empty() && a.len() <= 3));

        // 7. metrics
        let recorded = rpc_call(
            &host,
            json!({
                "type": "metrics",
                "op": "record",
                "metric": {
                    "modelId": "test-model",
                    "modelName": "Test Model",
                    "contextSize": 8192,
                    "genTps": 42.5
                }
            }),
        )
        .await;
        assert_eq!(recorded.get("modelId"), Some(&json!("test-model")));
        let summary = rpc_call(&host, json!({ "type": "metrics", "op": "summary" })).await;
        assert!(summary.as_array().is_some_and(|a| a.len() == 1));

        // 8. diagnostics
        let diag = rpc_call(&host, json!({ "type": "diagnostics", "op": "export" })).await;
        assert!(diag.get("markdown").and_then(Value::as_str).is_some());
        assert!(diag.get("json").and_then(Value::as_str).is_some());

        // 9. prompts
        let prompts = rpc_call(&host, json!({ "type": "prompts", "op": "list" })).await;
        assert!(prompts.as_array().is_some_and(|a| !a.is_empty()));
        let rendered = rpc_call(
            &host,
            json!({
                "type": "prompts",
                "op": "render",
                "content": "Review {{file}}",
                "vars": { "file": "main.rs" }
            }),
        )
        .await;
        assert_eq!(rendered, json!("Review main.rs"));

        // 10. memory
        let rules = rpc_call(
            &host,
            json!({ "type": "memory", "op": "rules", "cwd": cwd }),
        )
        .await;
        assert!(rules.get("editable").is_some());
        let saved_mem = rpc_call(
            &host,
            json!({
                "type": "memory",
                "op": "save",
                "cwd": cwd,
                "kind": "note",
                "key": "arch",
                "value": "in-process rust host"
            }),
        )
        .await;
        assert_eq!(saved_mem.get("key"), Some(&json!("arch")));

        // 11. vector
        let vec_status = rpc_call(
            &host,
            json!({ "type": "vector", "op": "status", "cwd": cwd }),
        )
        .await;
        assert!(vec_status.is_object());

        // 12. context
        let ctx_raw = rpc_call(&host, json!({ "type": "context", "op": "raw" })).await;
        assert!(ctx_raw.is_null());
        let ctx_compact = rpc_call(&host, json!({ "type": "context", "op": "compact" })).await;
        assert_eq!(ctx_compact.get("compacted"), Some(&json!(false)));

        // 13. chats
        let save_chats = rpc_call(
            &host,
            json!({
                "type": "chats",
                "op": "save",
                "chats": [{ "id": "c1", "title": "Hello" }]
            }),
        )
        .await;
        assert_eq!(save_chats.get("ok"), Some(&json!(true)));
        let loaded_chats = rpc_call(&host, json!({ "type": "chats", "op": "load" })).await;
        assert_eq!(
            loaded_chats
                .as_array()
                .and_then(|a| a.first())
                .and_then(|c| c.get("id")),
            Some(&json!("c1"))
        );

        // Verify reply envelope via handle_message
        host.handle_message(json!({ "type": "prompts", "rid": "rid-42", "op": "list" }))
            .await;
        let has_reply = events.lock().expect("events lock").iter().any(|e| {
            e.get("type") == Some(&json!("reply"))
                && e.get("rid") == Some(&json!("rid-42"))
                && e.get("value").is_some()
        });
        assert!(has_reply);

        host.shutdown().await;
        let _ = fs::remove_dir_all(data_dir);
        let _ = fs::remove_dir_all(work_dir);
    }

    #[tokio::test]
    async fn demo_read_image_cancel_and_shutdown_behave_correctly() {
        let (host, events, data_dir, work_dir) = make_host("lifecycle");

        // Demo creation
        let first_demo = crate::desktop_store::demos::DEMO_SAMPLES[0].id;
        host.handle_message(json!({ "type": "demo", "demo": first_demo }))
            .await;
        assert!(events
            .lock()
            .expect("events lock")
            .iter()
            .any(|e| e.get("type") == Some(&json!("demoReady"))));

        // readImage security: rejects unauthorized absolute path
        let png_path = work_dir.join("dot.png");
        let png_bytes: [u8; 8] = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
        fs::write(&png_path, png_bytes).expect("write png");

        host.handle_message(json!({
            "type": "readImage",
            "path": png_path.to_string_lossy(),
        }))
        .await;
        assert!(events
            .lock()
            .expect("events lock")
            .iter()
            .any(|e| e.get("type") == Some(&json!("imageError"))));

        // allowImage authorizes the file and emits imageData
        host.handle_message(json!({
            "type": "allowImage",
            "path": png_path.to_string_lossy(),
        }))
        .await;
        host.handle_message(json!({
            "type": "readImage",
            "path": png_path.to_string_lossy(),
        }))
        .await;
        assert!(events.lock().expect("events lock").iter().any(|e| {
            e.get("type") == Some(&json!("imageData"))
                && e.get("name") == Some(&json!("dot.png"))
                && e.get("url")
                    .and_then(Value::as_str)
                    .is_some_and(|u| u.starts_with("data:image/png;base64,"))
        }));

        // cancel resolves pending approval to false
        let (tx, rx) = oneshot::channel();
        host.state
            .lock()
            .expect("state lock")
            .approvals
            .insert("ticket-1".to_string(), tx);
        host.handle_message(json!({ "type": "cancel" })).await;
        assert_eq!(rx.await.ok(), Some(false));

        // clean shutdown sets flag and closes terminals
        host.shutdown().await;
        assert!(host.is_shutting_down());
        assert_eq!(host.active_terminal_count(), 0);

        let _ = fs::remove_dir_all(data_dir);
        let _ = fs::remove_dir_all(work_dir);
    }

    #[tokio::test]
    async fn chats_load_returns_empty_only_for_not_found_and_errors_otherwise() {
        let (host, _events, data_dir, work_dir) = make_host("chats-err");
        let load_req = json!({ "type": "chats", "op": "load" })
            .as_object()
            .cloned()
            .expect("req map");

        // Missing file -> Ok([])
        let missing = host
            .dispatch_rpc("chats", &load_req)
            .await
            .expect("missing chats.json should return Ok([])");
        assert_eq!(missing, json!([]));

        // Corrupt JSON -> Err
        let chats_path = data_dir.join("chats.json");
        fs::write(&chats_path, "{not valid json").expect("write corrupt chats");
        assert!(host.dispatch_rpc("chats", &load_req).await.is_err());

        // Empty file -> Err (corrupted/truncated, not NotFound)
        fs::write(&chats_path, "").expect("write empty chats");
        assert!(host.dispatch_rpc("chats", &load_req).await.is_err());

        // Invalid UTF-8 bytes -> Err
        fs::write(&chats_path, [0xffu8, 0xfeu8]).expect("write non-utf8 chats");
        assert!(host.dispatch_rpc("chats", &load_req).await.is_err());

        // Non-array JSON -> Err
        fs::write(&chats_path, r#"{"not":"an array"}"#).expect("write object chats");
        assert!(host.dispatch_rpc("chats", &load_req).await.is_err());

        // Valid JSON array -> Ok([...])
        let valid_chats = json!([{ "id": "chat-1", "title": "Saved" }]);
        fs::write(
            &chats_path,
            serde_json::to_vec(&valid_chats).expect("serialize chats"),
        )
        .expect("write valid chats");
        assert_eq!(
            host.dispatch_rpc("chats", &load_req)
                .await
                .expect("valid chats should load"),
            valid_chats
        );

        // Directory instead of file -> Err
        fs::remove_file(&chats_path).expect("remove chats file");
        fs::create_dir(&chats_path).expect("create chats dir");
        assert!(host.dispatch_rpc("chats", &load_req).await.is_err());

        host.shutdown().await;
        let _ = fs::remove_dir_all(data_dir);
        let _ = fs::remove_dir_all(work_dir);
    }

    #[tokio::test]
    async fn handle_vector_does_not_hold_host_state_lock_during_io() {
        let (host, _events, data_dir, work_dir) = make_host("vector-lock");
        let src_dir = work_dir.join("src");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        fs::write(
            src_dir.join("lib.rs"),
            "pub fn needle_token() -> usize { 42 }\n",
        )
        .expect("write lib.rs");
        let cwd = work_dir.to_string_lossy().into_owned();

        // Populate index once so entry exists in host.state.vector_indexes.
        let indexed = rpc_call(
            &host,
            json!({ "type": "vector", "op": "index", "cwd": cwd, "force": true }),
        )
        .await;
        assert!(indexed.is_object());

        let key = normalize_compare_path(&work_dir);
        let per_ws_index = {
            let guard = host.state.lock().expect("state lock");
            Arc::clone(
                guard
                    .vector_indexes
                    .get(&key)
                    .expect("workspace vector index registered"),
            )
        };

        // Hold the per-workspace AsyncMutex to simulate a slow in-flight index/search.
        let held = Arc::clone(&per_ws_index).lock_owned().await;
        let host_bg = Arc::clone(&host);
        let cwd_bg = cwd.clone();
        let bg = tokio::spawn(async move {
            let req =
                json!({ "type": "vector", "op": "search", "cwd": cwd_bg, "query": "needle_token" })
                    .as_object()
                    .cloned()
                    .expect("req map");
            host_bg.dispatch_rpc("vector", &req).await
        });

        // Wait until the background vector task has looked up and released `host.state`,
        // holding its own Arc clone while waiting on `per_ws_index.lock_owned().await`.
        // Refcounts: host.state (1) + per_ws_index (1) + held guard (1) + bg task (1) = 4.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while Arc::strong_count(&per_ws_index) < 4 && tokio::time::Instant::now() < deadline {
            tokio::task::yield_now().await;
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(Arc::strong_count(&per_ws_index), 4);

        // HostState mutex MUST remain immediately acquirable while vector waits/runs.
        assert!(host.state.try_lock().is_ok());

        // Concurrent non-vector RPC also completes immediately while vector is blocked.
        let load_req = json!({ "type": "chats", "op": "load" })
            .as_object()
            .cloned()
            .expect("chats req");
        assert_eq!(
            host.dispatch_rpc("chats", &load_req)
                .await
                .expect("concurrent chats load"),
            json!([])
        );

        drop(held);
        let hits = bg.await.expect("join").expect("search result");
        assert!(hits.as_array().is_some_and(|a| !a.is_empty()));

        host.shutdown().await;
        let _ = fs::remove_dir_all(data_dir);
        let _ = fs::remove_dir_all(work_dir);
    }

    #[tokio::test]
    async fn emit_patch_events_emits_patch_patch_status_and_restorable_snapshot() {
        let (host, events, data_dir, work_dir) = make_host("patch-events");
        let file = work_dir.join("hello.rs");
        let before = "fn main() { println!(\"old\"); }\n";
        let after = "fn main() { println!(\"new\"); }\n";
        fs::write(&file, after).expect("write updated file");

        let cwd = work_dir.to_string_lossy().into_owned();
        let result = crate::engine::types::DurableToolResult {
            call_id: "call-1".to_string(),
            tool_name: "edit_file".to_string(),
            arguments: Map::new(),
            status: crate::engine::types::DurableToolStatus::Success,
            output: "updated hello.rs".to_string(),
            is_error: false,
            duration_ms: 5,
            file_changes: Some(crate::engine::types::FileChangeRecord {
                path: file.to_string_lossy().into_owned(),
                changed: true,
                content_before: Some(before.to_string()),
                content_after: Some(after.to_string()),
                hash_before: None,
                hash_after: None,
            }),
        };

        emit_patch_events_for_tool_result(&host, &cwd, "task-1", "chat-1", &result);

        let captured = events.lock().expect("events lock").clone();
        let patch_evt = captured
            .iter()
            .find(|e| e.get("type") == Some(&json!("patch")))
            .expect("patch event emitted");
        assert_eq!(patch_evt.get("name"), Some(&json!("hello.rs")));
        assert_eq!(patch_evt.get("changeId"), Some(&json!("call-1")));
        assert_eq!(patch_evt.get("before"), Some(&json!(before)));
        assert_eq!(patch_evt.get("after"), Some(&json!(after)));
        assert!(patch_evt
            .pointer("/patch/rows")
            .and_then(Value::as_array)
            .is_some_and(|r| !r.is_empty()));

        let status_evt = captured
            .iter()
            .find(|e| e.get("type") == Some(&json!("patchStatus")))
            .expect("patchStatus event emitted");
        assert_eq!(status_evt.get("status"), Some(&json!("success")));
        assert_eq!(status_evt.get("changeId"), Some(&json!("call-1")));
        assert_eq!(status_evt.get("name"), Some(&json!("hello.rs")));
        let snap_id = status_evt
            .get("snapshotId")
            .and_then(Value::as_str)
            .expect("snapshotId saved");

        // Snapshot actually restores the file back to `before`.
        restore_snapshot(&data_dir, &work_dir, snap_id, false).expect("restore snapshot");
        assert_eq!(fs::read_to_string(&file).expect("read restored"), before);

        // No-op change emits nothing.
        events.lock().expect("events lock").clear();
        let noop = crate::engine::types::DurableToolResult {
            call_id: "call-noop".to_string(),
            tool_name: "edit_file".to_string(),
            arguments: Map::new(),
            status: crate::engine::types::DurableToolStatus::Success,
            output: "unchanged".to_string(),
            is_error: false,
            duration_ms: 1,
            file_changes: Some(crate::engine::types::FileChangeRecord {
                path: "hello.rs".to_string(),
                changed: false,
                content_before: Some(before.to_string()),
                content_after: Some(before.to_string()),
                hash_before: None,
                hash_after: None,
            }),
        };
        emit_patch_events_for_tool_result(&host, &cwd, "task-1", "chat-1", &noop);
        assert!(events.lock().expect("events lock").is_empty());

        // New file creation emits before: null and a restorable snapshot.
        let created = work_dir.join("new.rs");
        fs::write(&created, "pub const X: u8 = 1;\n").expect("write new file");
        let create_res = crate::engine::types::DurableToolResult {
            call_id: "call-create".to_string(),
            tool_name: "write_file".to_string(),
            arguments: Map::new(),
            status: crate::engine::types::DurableToolStatus::Success,
            output: "created".to_string(),
            is_error: false,
            duration_ms: 2,
            file_changes: Some(crate::engine::types::FileChangeRecord {
                path: "new.rs".to_string(),
                changed: true,
                content_before: None,
                content_after: Some("pub const X: u8 = 1;\n".to_string()),
                hash_before: None,
                hash_after: None,
            }),
        };
        emit_patch_events_for_tool_result(&host, &cwd, "task-1", "chat-1", &create_res);
        let created_evts = events.lock().expect("events lock").clone();
        let created_patch = created_evts
            .iter()
            .find(|e| e.get("type") == Some(&json!("patch")))
            .expect("create patch event");
        assert_eq!(created_patch.get("before"), Some(&Value::Null));
        assert_eq!(
            created_patch.get("after"),
            Some(&json!("pub const X: u8 = 1;\n"))
        );
        let created_snap = created_evts
            .iter()
            .find(|e| e.get("type") == Some(&json!("patchStatus")))
            .and_then(|e| e.get("snapshotId"))
            .and_then(Value::as_str)
            .expect("create snapshotId");
        restore_snapshot(&data_dir, &work_dir, created_snap, false).expect("undo create");
        assert!(!created.exists());

        // Sensitive file (.env) emits no raw secret patch or status event.
        events.lock().expect("events lock").clear();
        let env_file = work_dir.join(".env");
        fs::write(&env_file, "SECRET_KEY=supersecret\n").expect("write .env");
        let env_res = crate::engine::types::DurableToolResult {
            call_id: "call-env".to_string(),
            tool_name: "write_file".to_string(),
            arguments: Map::new(),
            status: crate::engine::types::DurableToolStatus::Success,
            output: "wrote .env".to_string(),
            is_error: false,
            duration_ms: 1,
            file_changes: Some(crate::engine::types::FileChangeRecord {
                path: env_file.to_string_lossy().into_owned(),
                changed: true,
                content_before: None,
                content_after: Some("SECRET_KEY=supersecret\n".to_string()),
                hash_before: None,
                hash_after: None,
            }),
        };
        emit_patch_events_for_tool_result(&host, &cwd, "task-1", "chat-1", &env_res);
        assert!(events.lock().expect("events lock").is_empty());

        // Huge diff exceeding Myers MAX_EDIT_LENGTH (4000) still emits truncated patch +
        // restorable snapshot + patchStatus.
        events.lock().expect("events lock").clear();
        let huge_before: String = (0..4100).map(|i| format!("old line {i}\n")).collect();
        let huge_after: String = (0..4100).map(|i| format!("new line {i}\n")).collect();
        let huge_file = work_dir.join("huge.txt");
        fs::write(&huge_file, &huge_after).expect("write huge file");
        let huge_res = crate::engine::types::DurableToolResult {
            call_id: "call-huge".to_string(),
            tool_name: "write_file".to_string(),
            arguments: Map::new(),
            status: crate::engine::types::DurableToolStatus::Success,
            output: "rewrote huge.txt".to_string(),
            is_error: false,
            duration_ms: 10,
            file_changes: Some(crate::engine::types::FileChangeRecord {
                path: huge_file.to_string_lossy().into_owned(),
                changed: true,
                content_before: Some(huge_before.clone()),
                content_after: Some(huge_after.clone()),
                hash_before: None,
                hash_after: None,
            }),
        };
        emit_patch_events_for_tool_result(&host, &cwd, "task-1", "chat-1", &huge_res);
        let huge_evts = events.lock().expect("events lock").clone();
        let huge_patch = huge_evts
            .iter()
            .find(|e| e.get("type") == Some(&json!("patch")))
            .expect("huge patch event");
        assert_eq!(huge_patch.pointer("/patch/truncated"), Some(&json!(true)));
        let huge_snap = huge_evts
            .iter()
            .find(|e| e.get("type") == Some(&json!("patchStatus")))
            .and_then(|e| e.get("snapshotId"))
            .and_then(Value::as_str)
            .expect("huge snapshotId");
        restore_snapshot(&data_dir, &work_dir, huge_snap, false).expect("undo huge rewrite");
        assert_eq!(
            fs::read_to_string(&huge_file).expect("read huge"),
            huge_before
        );

        // Windows drive-letter case difference resolves to relative path cleanly.
        #[cfg(windows)]
        {
            let upper = "C:\\Temp\\Repo";
            let lower = "c:\\Temp\\Repo\\src\\main.rs";
            assert_eq!(relative_change_path(Path::new(upper), lower), "src/main.rs");
        }

        host.shutdown().await;
        let _ = fs::remove_dir_all(data_dir);
        let _ = fs::remove_dir_all(work_dir);
    }

    #[tokio::test]
    async fn wave2_host_guards_and_ipc_contracts() {
        let data_dir = temp_dir("wave2-contracts");
        let work_dir = temp_dir("wave2-work");
        let events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_events = Arc::clone(&events);
        let host = DesktopHost::new(
            data_dir.clone(),
            PathBuf::from("llama-server"),
            Arc::new(move |evt| {
                sink_events.lock().expect("events lock").push(evt);
            }),
        );

        // createDirectory returns { path }.
        host.handle_message(json!({
            "type": "workspace",
            "rid": "cd1",
            "op": "createDirectory",
            "cwd": work_dir,
            "path": "nested/dir"
        }))
        .await;
        let created = events
            .lock()
            .expect("events lock")
            .iter()
            .find(|e| e.get("rid") == Some(&json!("cd1")))
            .cloned()
            .expect("createDirectory reply");
        assert!(created
            .pointer("/value/path")
            .and_then(Value::as_str)
            .is_some());

        // parse_search_options accepts maxResults and falls back to maxMatches.
        let opts_new = parse_search_options(Some(&json!({ "maxResults": 12 })));
        assert_eq!(opts_new.max_results, Some(12));
        let opts_old = parse_search_options(Some(&json!({ "maxMatches": 7 })));
        assert_eq!(opts_old.max_results, Some(7));
        let opts_both = parse_search_options(Some(&json!({ "maxResults": 5, "maxMatches": 9 })));
        assert_eq!(opts_both.max_results, Some(5));

        // removeCudaRuntime is blocked while loading or measuring is active.
        events.lock().expect("events lock").clear();
        {
            let mut st = host.state.lock().expect("state lock");
            st.loading_gen = 1;
            st.loading = Some(CancelSignal::new());
        }
        host.handle_message(json!({
            "type": "inference",
            "rid": "rm-load",
            "op": "removeCudaRuntime"
        }))
        .await;
        let rm_load_err = events
            .lock()
            .expect("events lock")
            .iter()
            .find(|e| e.get("rid") == Some(&json!("rm-load")))
            .and_then(|e| e.get("error"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        assert!(
            rm_load_err.contains("loading"),
            "expected loading error, got: {rm_load_err}"
        );

        {
            let mut st = host.state.lock().expect("state lock");
            st.loading = None;
            st.measuring_gen = 1;
            st.measuring = Some(CancelSignal::new());
        }
        host.handle_message(json!({
            "type": "inference",
            "rid": "rm-meas",
            "op": "removeCudaRuntime"
        }))
        .await;
        let rm_meas_err = events
            .lock()
            .expect("events lock")
            .iter()
            .find(|e| e.get("rid") == Some(&json!("rm-meas")))
            .and_then(|e| e.get("error"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        assert!(
            rm_meas_err.contains("calibration"),
            "expected calibration error, got: {rm_meas_err}"
        );

        // RAII drop guards clear flags on drop, and stale generation guards do not clear newer state.
        {
            let mut st = host.state.lock().expect("state lock");
            st.cuda_install_in_flight = true;
            st.loading_gen = 2;
            st.loading = Some(CancelSignal::new());
            st.measuring_gen = 2;
            st.measuring = Some(CancelSignal::new());
            st.current_gen = 2;
            st.current = Some(ActiveTask {
                id: "t2".to_string(),
                cancel: CancellationToken::new(),
                load_cancel: CancelSignal::new(),
            });
        }
        {
            let _stale_load = LoadingGuard {
                state: &host.state,
                generation: 1,
            };
            let _stale_meas = MeasuringGuard {
                state: &host.state,
                generation: 1,
            };
            let _stale_task = ActiveTaskGuard {
                state: &host.state,
                generation: 1,
            };
        }
        {
            let st = host.state.lock().expect("state lock");
            assert!(st.loading.is_some());
            assert!(st.measuring.is_some());
            assert!(st.current.is_some());
        }
        {
            let _cuda = CudaInstallGuard(&host.state);
            let _load = LoadingGuard {
                state: &host.state,
                generation: 2,
            };
            let _meas = MeasuringGuard {
                state: &host.state,
                generation: 2,
            };
            let _task = ActiveTaskGuard {
                state: &host.state,
                generation: 2,
            };
        }
        {
            let st = host.state.lock().expect("state lock");
            assert!(!st.cuda_install_in_flight);
            assert!(st.loading.is_none());
            assert!(st.measuring.is_none());
            assert!(st.current.is_none());
        }

        host.shutdown().await;
        let _ = fs::remove_dir_all(data_dir);
        let _ = fs::remove_dir_all(work_dir);
    }

    #[test]
    fn is_uuid_like_accepts_uppercase_hex_and_checks_hyphens() {
        assert!(is_uuid_like("550E8400-E29B-41D4-A716-446655440000"));
        assert!(is_uuid_like("550e8400-e29b-41d4-a716-446655440000"));
        assert!(!is_uuid_like("550e8400e29b-41d4-a716-4466554400000"));
        assert!(!is_uuid_like("550e8400_e29b-41d4-a716-446655440000"));
        assert!(!is_uuid_like("550e8400-e29b-41d4-a716-44665544000g"));
    }
}

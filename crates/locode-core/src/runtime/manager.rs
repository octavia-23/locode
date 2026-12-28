//! Managed `llama-server` process lifecycle, port allocation, flag sanitization,
//! health probing, and Job Object ownership.
//!
//! Faithful port of `src/runtime/manager.ts` (`FP-S44`). Never terminates external
//! servers that were not spawned by this [`LlamaCppRuntime`] instance.

use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::Notify;

use crate::runtime::detector::{BinaryFlagSupport, RuntimeDetector};
use crate::runtime::job::{assign_tokio_kill_on_close, JobObject};
use crate::runtime::profiles::{
    resolve_profile_config, InferenceProfileName, KvType, LlamaRuntimeConfig,
    LlamaRuntimeOverrides, ReasoningFormat, ReasoningMode,
};

const READINESS_TIMEOUT: Duration = Duration::from_secs(90);
const READINESS_POLL_INTERVAL: Duration = Duration::from_millis(1500);
const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_millis(1500);
const READINESS_PROBE_TIMEOUT: Duration = Duration::from_millis(1000);
const MAX_LOG_LINES: usize = 200;
const PORT_SEARCH_WINDOW: u16 = 50;

const BLOCKED_EXTRA_VALUE_FLAGS: &[&str] = &[
    "--host",
    "--port",
    "--alias",
    "--log-file",
    "-m",
    "--model",
    "--model-url",
    "--hf-repo",
    "--hf-file",
    "--api-key",
    "--api-key-file",
    "--ssl-key-file",
    "--ssl-cert-file",
    "--path",
    "--webui-config",
    "--webui-config-file",
];

const BLOCKED_EXTRA_BOOL_FLAGS: &[&str] = &[
    "--webui",
    "--no-webui",
    "--webui-mcp-proxy",
    "--offline",
    "--no-offline",
];

/// Lightweight cloneable cancellation signal backed by `AtomicBool` + `tokio::sync::Notify`.
#[derive(Clone, Default)]
pub struct CancelSignal {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelSignal {
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cancellation and wakes all pending waiters.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Returns `true` if cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Completes once cancellation has been requested.
    pub async fn cancelled(&self) {
        let notified = self.notify.notified();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

static SHARED_LLAMA_RUNTIME: OnceLock<Mutex<Option<Arc<LlamaCppRuntime>>>> = OnceLock::new();

/// Returns or lazily constructs the process-wide shared [`LlamaCppRuntime`] instance.
pub fn get_shared_llama_runtime(overrides: Option<LlamaRuntimeOverrides>) -> Arc<LlamaCppRuntime> {
    let cell = SHARED_LLAMA_RUNTIME.get_or_init(|| Mutex::new(None));
    let mut guard = cell
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(rt) = guard.as_ref() {
        return Arc::clone(rt);
    }
    let rt = Arc::new(LlamaCppRuntime::new(overrides));
    *guard = Some(Arc::clone(&rt));
    rt
}

/// Normalizes an OpenAI-compatible server base URL so it ends with `/v1`
/// (with no trailing slash). Returns an empty string for empty input.
pub fn normalize_api_base_v1(api_base: &str) -> String {
    let trimmed = api_base.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(prefix) = trimmed.strip_suffix("/v1") {
        format!("{}/v1", prefix.trim_end_matches('/'))
    } else {
        format!("{trimmed}/v1")
    }
}

/// Builds the `/v1/chat/completions` endpoint URL from either an origin base
/// (e.g. `http://127.0.0.1:8080`) or a `/v1` base (e.g. `http://127.0.0.1:8080/v1`).
pub fn chat_completions_url(api_base: &str) -> String {
    let base = normalize_api_base_v1(api_base);
    if base.is_empty() {
        return String::new();
    }
    format!("{base}/chat/completions")
}

/// Output of [`sanitize_extra_args`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedArgs {
    pub args: Vec<String>,
    pub stripped: Vec<String>,
}

/// Strips dangerous flag overrides (host/port/webui/offline/log-file/alias/model/etc.)
/// from user-supplied `llama-server` `extraArgs` so safe defaults cannot be overridden.
pub fn sanitize_extra_args(extra_args: &[String]) -> SanitizedArgs {
    if extra_args.is_empty() {
        return SanitizedArgs {
            args: Vec::new(),
            stripped: Vec::new(),
        };
    }

    let mut args = Vec::new();
    let mut stripped = Vec::new();
    let mut i = 0;
    while i < extra_args.len() {
        let token = &extra_args[i];
        let eq_idx = token.find('=');
        let flag = eq_idx
            .map(|idx| &token[..idx])
            .unwrap_or(token.as_str())
            .to_ascii_lowercase();

        if BLOCKED_EXTRA_VALUE_FLAGS.contains(&flag.as_str()) {
            stripped.push(token.clone());
            if eq_idx.is_none() {
                if let Some(next) = extra_args.get(i + 1) {
                    if !next.starts_with('-') {
                        stripped.push(next.clone());
                        i += 1;
                    }
                }
            }
            i += 1;
            continue;
        }

        if BLOCKED_EXTRA_BOOL_FLAGS.contains(&flag.as_str()) {
            stripped.push(token.clone());
            i += 1;
            continue;
        }

        args.push(token.clone());
        i += 1;
    }

    SanitizedArgs { args, stripped }
}

/// Observable status snapshot of a [`LlamaCppRuntime`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeStatus {
    pub is_running: bool,
    pub is_ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    pub port: u16,
    pub api_base: String,
    pub model_alias: String,
    pub model_path: String,
    pub config: LlamaRuntimeConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub startup_time_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flag_support: Option<BinaryFlagSupport>,
}

/// Result of [`LlamaCppRuntime::ensure_ready`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsureReadyResult {
    pub api_base: String,
    pub reused: bool,
}

/// Errors produced by [`LlamaCppRuntime`].
#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("Operation aborted")]
    Aborted,
    #[error("Local model file not found at: {0}. Please verify the file path.")]
    ModelNotFound(String),
    #[error("Target model path is not a file: {0}")]
    ModelNotAFile(String),
    #[error(
        "llama-server.exe could not be found. Please ensure it is in your PATH or set LOCODE_LLAMA_SERVER_PATH."
    )]
    ServerBinaryNotFound,
    #[error("Port allocation error: {0}")]
    PortUnavailable(String),
    #[error("Failed to start llama-server after {attempts} attempt(s).\n{last_error}\n\nServer Diagnostics:\n{diagnostics}")]
    StartFailed {
        attempts: u32,
        last_error: String,
        diagnostics: String,
    },
    #[error("llama-server process exited unexpectedly with code {0:?}")]
    ExitedUnexpectedly(Option<i32>),
    #[error("Timeout waiting for llama-server readiness at {0}")]
    ReadinessTimeout(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

fn kv_type_str(kv: KvType) -> &'static str {
    match kv {
        KvType::Turbo4 => "turbo4",
        KvType::Turbo3 => "turbo3",
        KvType::Turbo2 => "turbo2",
        KvType::F16 => "f16",
        KvType::Q8_0 => "q8_0",
        KvType::Q4_0 => "q4_0",
        KvType::Q5_1 => "q5_1",
        KvType::Q5_0 => "q5_0",
        KvType::Bf16 => "bf16",
    }
}

fn reasoning_format_str(fmt: ReasoningFormat) -> &'static str {
    match fmt {
        ReasoningFormat::None => "none",
        ReasoningFormat::Deepseek => "deepseek",
        ReasoningFormat::Qwen => "qwen",
    }
}

fn is_turbo_kv(kv: KvType) -> bool {
    matches!(kv, KvType::Turbo4 | KvType::Turbo3 | KvType::Turbo2)
}

fn has_flash_attn_flag(args: &[String]) -> bool {
    args.iter().any(|a| {
        let lower = a.to_ascii_lowercase();
        let flag = lower
            .split_once('=')
            .map(|(f, _)| f)
            .unwrap_or(lower.as_str());
        flag == "-fa" || flag == "--flash-attn"
    })
}

fn absolutize_arg_path(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return raw.to_string();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(p).to_string_lossy().into_owned())
        .unwrap_or_else(|_| raw.to_string())
}

fn absolutize_path_args(args: &[String]) -> Vec<String> {
    const PATH_FLAGS: &[&str] = &["-m", "--model", "--mmproj", "--ple"];
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let token = &args[i];
        if let Some((flag, val)) = token.split_once('=') {
            let lower = flag.to_ascii_lowercase();
            if PATH_FLAGS.contains(&lower.as_str()) {
                out.push(format!("{flag}={}", absolutize_arg_path(val)));
                i += 1;
                continue;
            }
        }
        let lower = token.to_ascii_lowercase();
        if PATH_FLAGS.contains(&lower.as_str()) {
            out.push(token.clone());
            if let Some(next) = args.get(i + 1) {
                out.push(absolutize_arg_path(next));
                i += 2;
                continue;
            }
        }
        out.push(token.clone());
        i += 1;
    }
    out
}

struct OwnedProcess {
    child: Child,
    pid: u32,
    _job: Option<JobObject>,
}

struct RuntimeState {
    config: LlamaRuntimeConfig,
    /// Actual bound port when launched (kept separate from `config.port` so `auto_port`
    /// never permanently mutates the user's configured port).
    active_port: Option<u16>,
    process: Option<OwnedProcess>,
    is_owned_process: bool,
    existing_server_active: bool,
    log_buffer: VecDeque<String>,
    startup_time_ms: u64,
    last_error: Option<String>,
    flag_support: Option<BinaryFlagSupport>,
}

/// Manages a local `llama-server` process or attaches to a compatible external instance.
///
/// Dropping this handle kills any child process owned by this instance and closes its
/// Win32 Job Object so no orphaned servers remain.
pub struct LlamaCppRuntime {
    state: Arc<Mutex<RuntimeState>>,
    client: reqwest::Client,
}

impl Default for LlamaCppRuntime {
    fn default() -> Self {
        Self::new(None)
    }
}

impl LlamaCppRuntime {
    /// Creates a runtime configured from the requested profile and optional overrides.
    pub fn new(custom_config: Option<LlamaRuntimeOverrides>) -> Self {
        let requested_profile = custom_config
            .as_ref()
            .and_then(|c| c.profile_name)
            .unwrap_or(InferenceProfileName::Balanced);
        let mut config = resolve_profile_config(requested_profile, custom_config.as_ref());
        if custom_config
            .as_ref()
            .and_then(|c| c.context_size)
            .is_none()
        {
            if let Some(ctx) = std::env::var("LOCODE_LOCAL_MODEL_CONTEXT")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|&n| n > 0)
            {
                config.context_size = ctx;
            }
        }
        let client = reqwest::Client::builder()
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            state: Arc::new(Mutex::new(RuntimeState {
                config,
                active_port: None,
                process: None,
                is_owned_process: false,
                existing_server_active: false,
                log_buffer: VecDeque::new(),
                startup_time_ms: 0,
                last_error: None,
                flag_support: None,
            })),
            client,
        }
    }

    pub fn get_config(&self) -> LlamaRuntimeConfig {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.config.clone()
    }

    pub fn set_config(&self, new_config: LlamaRuntimeConfig) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.config = new_config;
    }

    pub fn update_config<F>(&self, f: F)
    where
        F: FnOnce(&mut LlamaRuntimeConfig),
    {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard.config);
    }

    pub fn get_api_base(&self) -> String {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let port = guard.active_port.unwrap_or(guard.config.port);
        format!("http://{}:{port}/v1", guard.config.host)
    }

    pub fn get_status(&self) -> RuntimeStatus {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let running = if guard.is_owned_process {
            guard
                .process
                .as_mut()
                .is_some_and(|p| matches!(p.child.try_wait(), Ok(None)))
        } else {
            guard.existing_server_active
        };
        let pid = guard.process.as_ref().map(|p| p.pid);
        let port = guard.active_port.unwrap_or(guard.config.port);
        RuntimeStatus {
            is_running: running,
            is_ready: running && guard.existing_server_active,
            pid,
            port,
            api_base: format!("http://{}:{port}/v1", guard.config.host),
            model_alias: guard.config.model_alias.clone(),
            model_path: guard.config.model_path.clone(),
            config: guard.config.clone(),
            last_error: guard.last_error.clone(),
            startup_time_ms: Some(guard.startup_time_ms),
            flag_support: guard.flag_support,
        }
    }

    pub fn get_recent_logs(&self, lines: usize) -> String {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let skip = guard.log_buffer.len().saturating_sub(lines);
        guard
            .log_buffer
            .iter()
            .skip(skip)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Finds an available localhost port starting at `start_port` (checks 50 consecutive ports).
    pub async fn find_available_port(&self, start_port: u16) -> Result<u16, RuntimeError> {
        let host = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.config.host.clone()
        };
        let end = start_port.saturating_add(PORT_SEARCH_WINDOW);
        for port in start_port..end {
            let addr = format!("{host}:{port}");
            if let Ok(listener) = TcpListener::bind(&addr).await {
                drop(listener);
                return Ok(port);
            }
        }
        Err(RuntimeError::PortUnavailable(format!(
            "Could not find an available localhost port in range {start_port}-{end}"
        )))
    }

    /// Checks whether a compatible healthy server is already listening on `host:port`.
    pub async fn check_existing_server(&self) -> bool {
        let (host, port, alias, req_ctx, auto_port) = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.config.host.clone(),
                guard.active_port.unwrap_or(guard.config.port),
                guard.config.model_alias.clone(),
                guard.config.context_size,
                guard.config.auto_port,
            )
        };

        let models_url = format!("http://{host}:{port}/v1/models");
        let res = match self
            .client
            .get(&models_url)
            .timeout(HEALTH_PROBE_TIMEOUT)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => r,
            _ => {
                self.set_existing_active(false);
                return false;
            }
        };

        let data: serde_json::Value = match res.json().await {
            Ok(v) => v,
            Err(_) => {
                self.set_existing_active(false);
                return false;
            }
        };
        let first_model = data
            .get("data")
            .and_then(|d| d.as_array())
            .and_then(|arr| arr.first())
            .and_then(|m| m.get("id"))
            .and_then(|id| id.as_str())
            .map(ToOwned::to_owned);

        let Some(first_id) = first_model else {
            self.set_existing_active(false);
            return false;
        };
        if !alias.is_empty() && first_id != alias {
            self.set_existing_active(false);
            return false;
        }

        // Inspect running server's actual context size from /props.
        let mut aligned_ctx = None;
        let props_url = format!("http://{host}:{port}/props");
        if let Ok(props_res) = self
            .client
            .get(&props_url)
            .timeout(HEALTH_PROBE_TIMEOUT)
            .send()
            .await
        {
            if props_res.status().is_success() {
                if let Ok(props) = props_res.json::<serde_json::Value>().await {
                    if let Some(server_ctx) = props
                        .get("default_generation_settings")
                        .and_then(|s| s.get("n_ctx"))
                        .and_then(|n| n.as_u64())
                        .filter(|&n| n > 0)
                    {
                        if req_ctx > 0 && server_ctx < req_ctx && auto_port {
                            // Never terminate unowned process; caller allocates a new port instead.
                            self.set_existing_active(false);
                            return false;
                        }
                        aligned_ctx = Some(server_ctx);
                    }
                }
            }
        }

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.config.model_alias = first_id;
        if let Some(ctx) = aligned_ctx {
            guard.config.context_size = ctx;
        }
        guard.existing_server_active = true;
        true
    }

    fn set_existing_active(&self, active: bool) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.existing_server_active = active;
    }

    /// Stops ONLY a process owned by this instance on `port`.
    /// Never kills external servers that Locode did not spawn.
    pub fn kill_process_on_port(&self, port: u16) {
        let should_stop = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.is_owned_process && guard.active_port.unwrap_or(guard.config.port) == port
        };
        if should_stop {
            self.stop();
        }
    }

    /// Builds the CLI argument vector for `llama-server`.
    pub fn build_args(&self, flags: &BinaryFlagSupport) -> Vec<String> {
        let cfg = self.get_config();
        Self::build_args_for_config(&cfg, flags)
    }

    /// Pure helper building `llama-server` CLI arguments for any config + flag set.
    pub fn build_args_for_config(
        cfg: &LlamaRuntimeConfig,
        flags: &BinaryFlagSupport,
    ) -> Vec<String> {
        if cfg.managed == Some(true) {
            let is_cpu = cfg.n_gpu_layers == 0
                || cfg.device.as_deref().is_none()
                || cfg.device.as_deref() == Some("cpu");
            let budget = cfg.reasoning_budget.unwrap_or(4096);
            let mut args = vec![
                "-m".to_string(),
                cfg.model_path.clone(),
                "--alias".to_string(),
                cfg.model_alias.clone(),
                "--host".to_string(),
                cfg.host.clone(),
                "--port".to_string(),
                cfg.port.to_string(),
                "-c".to_string(),
                cfg.context_size.to_string(),
                "-np".to_string(),
                "1".to_string(),
                "--jinja".to_string(),
                "--no-webui".to_string(),
                "--offline".to_string(),
            ];

            if cfg.reasoning == Some(ReasoningMode::Off) || budget == 0 {
                args.extend([
                    "--reasoning".to_string(),
                    "off".to_string(),
                    "--reasoning-budget".to_string(),
                    "0".to_string(),
                ]);
            } else if budget < 0 {
                args.extend([
                    "--reasoning".to_string(),
                    "on".to_string(),
                    "--reasoning-budget".to_string(),
                    "-1".to_string(),
                ]);
            } else {
                args.extend([
                    "--reasoning-budget".to_string(),
                    budget.to_string(),
                    "--reasoning-budget-message".to_string(),
                    "Let me give my response now.".to_string(),
                ]);
            }

            let mut kv_args = Vec::new();
            if cfg.cache_type_k != KvType::F16 {
                kv_args.push("--cache-type-k".to_string());
                kv_args.push(kv_type_str(cfg.cache_type_k).to_string());
            }
            if cfg.cache_type_v != KvType::F16 {
                kv_args.push("--cache-type-v".to_string());
                kv_args.push(kv_type_str(cfg.cache_type_v).to_string());
            }
            let safe_extra = cfg
                .extra_args
                .as_deref()
                .map(sanitize_extra_args)
                .map(|s| s.args)
                .unwrap_or_default();
            if !kv_args.is_empty()
                && flags.supports_flash_attn
                && cfg.flash_attention
                && !has_flash_attn_flag(&safe_extra)
            {
                kv_args.push("-fa".to_string());
                kv_args.push("on".to_string());
            }
            args.extend(kv_args);

            if cfg.threads > 0 {
                args.push("-t".to_string());
                args.push(cfg.threads.to_string());
            }
            if let Some(ref mmproj) = cfg.mmproj_path {
                args.push("--mmproj".to_string());
                args.push(mmproj.clone());
                if is_cpu {
                    args.push("--no-mmproj-offload".to_string());
                }
            }
            if is_cpu {
                args.extend([
                    "--device".to_string(),
                    "none".to_string(),
                    "-ngl".to_string(),
                    "0".to_string(),
                ]);
            } else if let Some(ref dev) = cfg.device {
                args.push("--device".to_string());
                args.push(dev.clone());
                args.push("-ngl".to_string());
                args.push(cfg.n_gpu_layers.to_string());
            }
            args.extend(safe_extra);
            return args;
        }

        let mut args = vec![
            "-m".to_string(),
            cfg.model_path.clone(),
            "--alias".to_string(),
            cfg.model_alias.clone(),
            "--host".to_string(),
            cfg.host.clone(),
            "--port".to_string(),
            cfg.port.to_string(),
            "-c".to_string(),
            cfg.context_size.to_string(),
            "-b".to_string(),
            cfg.batch_size.to_string(),
            "-ub".to_string(),
            cfg.ubatch_size.to_string(),
            "-t".to_string(),
            cfg.threads.to_string(),
            "-ngl".to_string(),
            cfg.n_gpu_layers.to_string(),
        ];

        if flags.supports_cpu_moe && cfg.n_cpu_moe > 0 {
            args.push("--n-cpu-moe".to_string());
            args.push(cfg.n_cpu_moe.to_string());
        }
        if flags.supports_flash_attn && cfg.flash_attention {
            args.push("--flash-attn".to_string());
            args.push("on".to_string());
        }
        if flags.supports_cache_type_k && (!is_turbo_kv(cfg.cache_type_k) || flags.supports_turbo4)
        {
            args.push("--cache-type-k".to_string());
            args.push(kv_type_str(cfg.cache_type_k).to_string());
        }
        if flags.supports_cache_type_v && (!is_turbo_kv(cfg.cache_type_v) || flags.supports_turbo4)
        {
            args.push("--cache-type-v".to_string());
            args.push(kv_type_str(cfg.cache_type_v).to_string());
        }
        if flags.supports_no_mmap && cfg.no_mmap {
            args.push("--no-mmap".to_string());
        }
        if flags.supports_mlock && cfg.mlock {
            args.push("--mlock".to_string());
        }
        if flags.supports_jinja && cfg.jinja {
            args.push("--jinja".to_string());
        }
        if flags.supports_cache_reuse && cfg.cache_reuse > 0 {
            args.push("--cache-reuse".to_string());
            args.push(cfg.cache_reuse.to_string());
        }
        if flags.supports_fit_off {
            args.push("--fit".to_string());
            args.push("off".to_string());
        }
        if flags.supports_reasoning_format {
            if let Some(fmt) = cfg.reasoning_format {
                args.push("--reasoning-format".to_string());
                args.push(reasoning_format_str(fmt).to_string());
            }
        }
        args.push("-np".to_string());
        args.push("1".to_string());
        args
    }

    /// Starts `llama-server` or connects to a compatible existing instance.
    pub async fn ensure_ready(
        &self,
        on_progress: Option<&(dyn Fn(&str) + Send + Sync)>,
        cancel: &CancelSignal,
    ) -> Result<EnsureReadyResult, RuntimeError> {
        let start = Instant::now();
        let cfg = self.get_config();

        // 1. Verify model file exists.
        match fs::metadata(&cfg.model_path) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => return Err(RuntimeError::ModelNotAFile(cfg.model_path)),
            Err(_) => return Err(RuntimeError::ModelNotFound(cfg.model_path)),
        }

        // 2. Reuse existing healthy server in unmanaged mode.
        if cfg.managed != Some(true) && self.check_existing_server().await {
            if let Some(cb) = on_progress {
                cb(&format!(
                    "Existing healthy llama-server detected on port {}. Reusing.",
                    self.get_status().port
                ));
            }
            return Ok(EnsureReadyResult {
                api_base: self.get_api_base(),
                reused: true,
            });
        }

        // Stop any previously owned child before locating/spawning a replacement.
        self.stop_and_wait(Duration::from_secs(5)).await;

        // 3. Locate binary.
        if let Some(cb) = on_progress {
            cb("Locating llama-server...");
        }
        let server_binary = RuntimeDetector::find_llama_server(cfg.server_path.as_deref())
            .ok_or(RuntimeError::ServerBinaryNotFound)?;
        let server_str = server_binary.to_string_lossy().into_owned();
        self.update_config(|c| c.server_path = Some(server_str.clone()));

        // 4. Probe flags.
        if let Some(cb) = on_progress {
            cb("Checking llama-server binary capabilities and flags...");
        }
        let probed_flags = RuntimeDetector::check_flag_support(&server_binary).await;
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.flag_support = Some(probed_flags);
        }

        // 5. Port allocation (stored in `active_port`, never mutating configured `config.port`).
        let bind_port = if cfg.auto_port {
            let port = self.find_available_port(cfg.port).await?;
            if port != cfg.port {
                if let Some(cb) = on_progress {
                    cb(&format!(
                        "Port {} occupied. Switching to available port {port}.",
                        cfg.port
                    ));
                }
            }
            port
        } else {
            cfg.port
        };
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.active_port = Some(bind_port);
        }

        // 6. Spawn with bounded flag-relaxation retries.
        let max_retries: u32 = if cfg.managed == Some(true) { 0 } else { 2 };
        let mut attempt: u32 = 0;
        let mut last_error = String::new();

        while attempt <= max_retries {
            attempt += 1;
            let mut current_flags = probed_flags;
            if attempt == 2 {
                if let Some(cb) = on_progress {
                    cb("Adjusting runtime flags for compatibility retry...");
                }
                current_flags.supports_no_mmap = false;
                current_flags.supports_mlock = false;
            } else if attempt == 3 {
                current_flags.supports_flash_attn = false;
            }

            let mut launch_cfg = self.get_config();
            launch_cfg.port = bind_port;
            let args = Self::build_args_for_config(&launch_cfg, &current_flags);
            if let Some(cb) = on_progress {
                let name = server_binary
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("llama-server");
                cb(&format!(
                    "Launching llama-server: {name} on port {bind_port}..."
                ));
            }

            if cancel.is_cancelled() {
                self.stop_and_wait(Duration::from_secs(5)).await;
                return Err(RuntimeError::Aborted);
            }

            // Re-assert `active_port` on every attempt (previous retry's `stop_and_wait` clears it).
            {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.active_port = Some(bind_port);
            }

            let spawn_res = self
                .spawn_server_process(&server_binary, &args, on_progress)
                .await;
            let ready_res = match spawn_res {
                Ok(()) => {
                    self.wait_for_readiness(bind_port, on_progress, cancel)
                        .await
                }
                Err(e) => Err(e),
            };

            match ready_res {
                Ok(()) => {
                    let elapsed = start.elapsed().as_millis() as u64;
                    {
                        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        guard.existing_server_active = true;
                        guard.startup_time_ms = elapsed;
                        guard.is_owned_process = true;
                        guard.active_port = Some(bind_port);
                    }
                    if let Some(cb) = on_progress {
                        cb(&format!(
                            "Model loaded and server ready in {:.1}s!",
                            elapsed as f64 / 1000.0
                        ));
                    }
                    return Ok(EnsureReadyResult {
                        api_base: self.get_api_base(),
                        reused: false,
                    });
                }
                Err(err) => {
                    last_error = err.to_string();
                    self.stop_and_wait(Duration::from_secs(5)).await;
                    if cancel.is_cancelled() {
                        return Err(RuntimeError::Aborted);
                    }
                    if attempt > max_retries {
                        break;
                    }
                }
            }
        }

        Err(RuntimeError::StartFailed {
            attempts: attempt,
            last_error,
            diagnostics: self.get_recent_logs(15),
        })
    }

    async fn spawn_server_process(
        &self,
        server_binary: &Path,
        args: &[String],
        on_progress: Option<&(dyn Fn(&str) + Send + Sync)>,
    ) -> Result<(), RuntimeError> {
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.log_buffer.clear();
            guard.existing_server_active = false;
        }

        let abs_args = absolutize_path_args(args);
        let mut cmd = Command::new(server_binary);
        cmd.args(&abs_args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(parent) = server_binary.parent() {
            cmd.current_dir(parent);
        }
        #[cfg(windows)]
        cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

        let mut child = cmd.spawn().map_err(|e| {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.last_error = Some(e.to_string());
            RuntimeError::Io(e)
        })?;
        let pid = child.id().unwrap_or(0);
        let job = assign_tokio_kill_on_close(&child).ok();

        let state_out = Arc::clone(&self.state);
        if let Some(stdout) = child.stdout.take() {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push_log(&state_out, line);
                }
            });
        }
        let state_err = Arc::clone(&self.state);
        let emit_load = on_progress.is_some();
        if let Some(stderr) = child.stderr.take() {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let _ = emit_load;
                    push_log(&state_err, line);
                }
            });
        }

        let replaced = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let prev = guard.process.take();
            guard.process = Some(OwnedProcess {
                child,
                pid,
                _job: job,
            });
            guard.is_owned_process = true;
            prev
        };
        if let Some(mut old) = replaced {
            let _ = old.child.start_kill();
        }
        Ok(())
    }

    async fn wait_for_readiness(
        &self,
        port: u16,
        on_progress: Option<&(dyn Fn(&str) + Send + Sync)>,
        cancel: &CancelSignal,
    ) -> Result<(), RuntimeError> {
        let start = Instant::now();
        let cfg = self.get_config();
        let url = format!("http://{}:{port}/v1/models", cfg.host);
        let managed = cfg.managed == Some(true);
        let alias = cfg.model_alias.clone();

        while start.elapsed() < READINESS_TIMEOUT {
            if cancel.is_cancelled() {
                return Err(RuntimeError::Aborted);
            }
            let exited = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .process
                    .as_mut()
                    .and_then(|p| p.child.try_wait().ok().flatten())
            };
            if let Some(status) = exited {
                return Err(RuntimeError::ExitedUnexpectedly(status.code()));
            }

            if let Ok(res) = self
                .client
                .get(&url)
                .timeout(READINESS_PROBE_TIMEOUT)
                .send()
                .await
            {
                if res.status().is_success() {
                    if managed {
                        if let Ok(data) = res.json::<serde_json::Value>().await {
                            let found =
                                data.get("data")
                                    .and_then(|d| d.as_array())
                                    .is_some_and(|arr| {
                                        arr.iter().any(|m| {
                                            m.get("id").and_then(|id| id.as_str())
                                                == Some(alias.as_str())
                                        })
                                    });
                            if found {
                                return Ok(());
                            }
                        }
                    } else {
                        return Ok(());
                    }
                }
            }

            let elapsed = start.elapsed().as_secs();
            if let Some(cb) = on_progress {
                if elapsed.is_multiple_of(5) {
                    cb(&format!(
                        "Waiting for model server to become ready... ({elapsed}s elapsed)"
                    ));
                }
            }

            tokio::select! {
                _ = cancel.cancelled() => return Err(RuntimeError::Aborted),
                _ = tokio::time::sleep(READINESS_POLL_INTERVAL) => {}
            }
        }

        Err(RuntimeError::ReadinessTimeout(url))
    }

    /// Immediately initiates termination of any owned child process.
    pub fn stop(&self) {
        let owned = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.existing_server_active = false;
            guard.active_port = None;
            if !guard.is_owned_process {
                return;
            }
            guard.is_owned_process = false;
            guard.process.take()
        };
        if let Some(mut proc) = owned {
            let _ = proc.child.start_kill();
            // `proc._job` drops here, closing the Win32 Job Object and killing descendants.
        }
    }

    /// Stops any owned child process and awaits exit within `timeout`.
    pub async fn stop_and_wait(&self, timeout: Duration) {
        let owned = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.existing_server_active = false;
            guard.active_port = None;
            if !guard.is_owned_process {
                guard.process = None;
                return;
            }
            guard.is_owned_process = false;
            guard.process.take()
        };
        let Some(mut proc) = owned else {
            return;
        };
        if matches!(proc.child.try_wait(), Ok(None)) {
            let _ = proc.child.start_kill();
            let _ = tokio::time::timeout(timeout, proc.child.wait()).await;
        }
        // `proc._job` drops here, closing the Win32 Job Object.
    }
}

impl Drop for LlamaCppRuntime {
    fn drop(&mut self) {
        self.stop();
    }
}

fn push_log(state: &Mutex<RuntimeState>, line: String) {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    guard.log_buffer.push_back(line);
    while guard.log_buffer.len() > MAX_LOG_LINES {
        guard.log_buffer.pop_front();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn all_flags() -> BinaryFlagSupport {
        BinaryFlagSupport {
            supports_turbo4: true,
            supports_cache_type_k: true,
            supports_cache_type_v: true,
            supports_cpu_moe: true,
            supports_flash_attn: true,
            supports_no_mmap: true,
            supports_mlock: true,
            supports_jinja: true,
            supports_cache_reuse: true,
            supports_fit_off: true,
            supports_reasoning_format: true,
        }
    }

    async fn spawn_mock_http(
        models_body: &'static str,
        props_body: &'static str,
    ) -> (u16, Arc<AtomicBool>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let hit = Arc::new(AtomicBool::new(false));
        let hit_ref = Arc::clone(&hit);
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hit_ref.store(true, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let n = match sock.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let body = if req.contains("GET /props") {
                        props_body
                    } else {
                        models_body
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        (port, hit, handle)
    }

    #[test]
    fn sanitize_extra_args_strips_blocked_and_preserves_safe() {
        let raw = vec![
            "--host".to_string(),
            "0.0.0.0".to_string(),
            "--PORT=9999".to_string(),
            "--webui".to_string(),
            "--no-offline".to_string(),
            "-m".to_string(),
            "evil.gguf".to_string(),
            "--api-key=secret".to_string(),
            "--flash-attn".to_string(),
            "on".to_string(),
            "--n-cpu-moe".to_string(),
            "20".to_string(),
        ];
        let res = sanitize_extra_args(&raw);
        assert_eq!(res.args, vec!["--flash-attn", "on", "--n-cpu-moe", "20"]);
        assert!(res.stripped.contains(&"--host".to_string()));
        assert!(res.stripped.contains(&"0.0.0.0".to_string()));
        assert!(res.stripped.contains(&"--PORT=9999".to_string()));
        assert!(res.stripped.contains(&"--webui".to_string()));
        assert!(res.stripped.contains(&"--no-offline".to_string()));
        assert!(res.stripped.contains(&"-m".to_string()));
        assert!(res.stripped.contains(&"evil.gguf".to_string()));
        assert!(res.stripped.contains(&"--api-key=secret".to_string()));
    }

    #[test]
    fn build_args_generates_exact_unmanaged_turboquant_args_and_drops_unsupported() {
        let runtime = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            model_path: Some("C:\\models\\qwen35b.gguf".to_string()),
            model_alias: Some("locode-qwen35b-a3b".to_string()),
            port: Some(8081),
            context_size: Some(32768),
            n_cpu_moe: Some(24),
            n_gpu_layers: Some(999),
            batch_size: Some(2048),
            ubatch_size: Some(512),
            threads: Some(12),
            flash_attention: Some(true),
            cache_type_k: Some(KvType::Turbo4),
            cache_type_v: Some(KvType::Turbo4),
            no_mmap: Some(true),
            mlock: Some(true),
            jinja: Some(true),
            ..Default::default()
        }));
        let args = runtime.build_args(&all_flags());
        for expected in [
            "-m",
            "C:\\models\\qwen35b.gguf",
            "--alias",
            "locode-qwen35b-a3b",
            "-c",
            "32768",
            "-ngl",
            "999",
            "--n-cpu-moe",
            "24",
            "-b",
            "2048",
            "-ub",
            "512",
            "-t",
            "12",
            "--flash-attn",
            "--cache-type-k",
            "turbo4",
            "--cache-type-v",
            "--no-mmap",
            "--mlock",
            "--jinja",
            "--reasoning-format",
            "none",
            "-np",
            "1",
        ] {
            assert!(
                args.iter().any(|a| a == expected),
                "missing {expected} in {args:?}"
            );
        }

        let limited = BinaryFlagSupport {
            supports_turbo4: false,
            supports_cache_type_k: false,
            supports_cache_type_v: false,
            supports_cpu_moe: false,
            supports_flash_attn: false,
            supports_no_mmap: false,
            supports_mlock: false,
            supports_jinja: true,
            supports_cache_reuse: false,
            supports_fit_off: false,
            supports_reasoning_format: false,
        };
        let stripped = runtime.build_args(&limited);
        for absent in [
            "--cache-type-k",
            "--n-cpu-moe",
            "--flash-attn",
            "--no-mmap",
            "--mlock",
            "--fit",
            "--reasoning-format",
        ] {
            assert!(!stripped.iter().any(|a| a == absent), "unexpected {absent}");
        }
        assert!(stripped.iter().any(|a| a == "--jinja"));
    }

    #[test]
    fn build_args_managed_mode_enforces_safe_flags_and_reasoning() {
        let runtime = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            managed: Some(true),
            model_path: Some("C:\\m.gguf".to_string()),
            model_alias: Some("local".to_string()),
            port: Some(8085),
            context_size: Some(8192),
            device: Some("CUDA0".to_string()),
            n_gpu_layers: Some(40),
            cache_type_k: Some(KvType::Q8_0),
            cache_type_v: Some(KvType::Q8_0),
            reasoning_budget: Some(0),
            extra_args: Some(vec![
                "--host".to_string(),
                "0.0.0.0".to_string(),
                "--n-cpu-moe".to_string(),
                "16".to_string(),
            ]),
            ..Default::default()
        }));
        let args = runtime.build_args(&all_flags());
        assert!(args.iter().any(|a| a == "--no-webui"));
        assert!(args.iter().any(|a| a == "--offline"));
        assert!(args.iter().any(|a| a == "--reasoning"));
        assert!(args.iter().any(|a| a == "off"));
        assert!(args.iter().any(|a| a == "-fa"));
        assert!(args.iter().any(|a| a == "--n-cpu-moe"));
        assert!(!args.iter().any(|a| a == "0.0.0.0"));
    }

    #[tokio::test]
    async fn find_available_port_skips_occupied_port() {
        let occupied = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = occupied.local_addr().expect("addr").port();
        let runtime = LlamaCppRuntime::new(None);
        let found = runtime.find_available_port(port).await.expect("find port");
        assert!(found > port);
        drop(occupied);
    }

    #[tokio::test]
    async fn check_existing_server_and_never_kill_external_server() {
        let (port, _hit, srv) = spawn_mock_http(
            r#"{"data":[{"id":"demo-model"}]}"#,
            r#"{"default_generation_settings":{"n_ctx":4096}}"#,
        )
        .await;

        let rt = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            model_alias: Some("demo-model".to_string()),
            context_size: Some(4096),
            managed: Some(false),
            auto_port: Some(true),
            ..Default::default()
        }));
        assert!(rt.check_existing_server().await);
        assert_eq!(rt.get_config().model_alias, "demo-model");
        assert_eq!(rt.get_config().context_size, 4096);

        // External server must NEVER be killed by kill_process_on_port.
        rt.kill_process_on_port(port);
        assert!(rt.check_existing_server().await);

        // Unmanaged mode with mismatched alias must NOT hijack unrelated server.
        let rt_unmanaged_mismatch = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            model_alias: Some("other-alias".to_string()),
            context_size: Some(4096),
            managed: Some(false),
            ..Default::default()
        }));
        assert!(!rt_unmanaged_mismatch.check_existing_server().await);

        // Managed mode with mismatched alias rejects reuse.
        let rt_managed = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            model_alias: Some("other-alias".to_string()),
            managed: Some(true),
            ..Default::default()
        }));
        assert!(!rt_managed.check_existing_server().await);

        // Smaller context with auto_port rejects reuse so caller picks a new port.
        let rt_big_ctx = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            model_alias: Some("demo-model".to_string()),
            context_size: Some(16384),
            managed: Some(false),
            auto_port: Some(true),
            ..Default::default()
        }));
        assert!(!rt_big_ctx.check_existing_server().await);

        srv.abort();
    }

    #[test]
    fn api_base_normalization_and_chat_completions_url_handle_origin_and_v1() {
        assert_eq!(
            normalize_api_base_v1("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            normalize_api_base_v1("http://127.0.0.1:8080/"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            normalize_api_base_v1("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            normalize_api_base_v1("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(normalize_api_base_v1(""), "");
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080/"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(chat_completions_url("   "), "");
    }

    #[test]
    fn managed_flash_attn_respects_capabilities_config_and_extra_args() {
        let base_overrides = |flash_attention: bool, extra: Vec<String>| LlamaRuntimeOverrides {
            managed: Some(true),
            model_path: Some("C:\\m.gguf".to_string()),
            model_alias: Some("local".to_string()),
            cache_type_k: Some(KvType::Q8_0),
            cache_type_v: Some(KvType::Q8_0),
            flash_attention: Some(flash_attention),
            extra_args: Some(extra),
            ..Default::default()
        };

        // Capability false suppresses -fa on.
        let mut no_fa_caps = all_flags();
        no_fa_caps.supports_flash_attn = false;
        let args = LlamaCppRuntime::new(Some(base_overrides(true, vec![]))).build_args(&no_fa_caps);
        assert!(!args.iter().any(|a| a == "-fa" || a == "--flash-attn"));

        // cfg.flash_attention == false suppresses -fa on (disables retries cleanly).
        let args =
            LlamaCppRuntime::new(Some(base_overrides(false, vec![]))).build_args(&all_flags());
        assert!(!args.iter().any(|a| a == "-fa" || a == "--flash-attn"));

        // Explicit -fa=off / --flash-attn=off in extra_args prevents injecting -fa on.
        for form in ["-fa=off", "--flash-attn=off"] {
            let args = LlamaCppRuntime::new(Some(base_overrides(true, vec![form.to_string()])))
                .build_args(&all_flags());
            assert_eq!(
                args.iter()
                    .filter(|a| a.to_ascii_lowercase().starts_with("-fa")
                        || a.to_ascii_lowercase().starts_with("--flash-attn"))
                    .count(),
                1,
                "unexpected duplicate FA flag for {form}: {args:?}"
            );
        }
    }

    #[test]
    fn unmanaged_cache_type_decoupled_from_turbo4_and_path_args_absolutized() {
        let stock_flags = BinaryFlagSupport {
            supports_turbo4: false,
            supports_cache_type_k: true,
            supports_cache_type_v: true,
            ..Default::default()
        };
        let q8_args = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            managed: Some(false),
            cache_type_k: Some(KvType::Q8_0),
            cache_type_v: Some(KvType::Q4_0),
            ..Default::default()
        }))
        .build_args(&stock_flags);
        assert!(q8_args.contains(&"--cache-type-k".to_string()));
        assert!(q8_args.contains(&"q8_0".to_string()));
        assert!(q8_args.contains(&"--cache-type-v".to_string()));
        assert!(q8_args.contains(&"q4_0".to_string()));

        // Turbo KV is still gated on supports_turbo4.
        let turbo_args = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            managed: Some(false),
            cache_type_k: Some(KvType::Turbo4),
            cache_type_v: Some(KvType::Turbo3),
            ..Default::default()
        }))
        .build_args(&stock_flags);
        assert!(!turbo_args.contains(&"--cache-type-k".to_string()));
        assert!(!turbo_args.contains(&"--cache-type-v".to_string()));

        // Relative model/mmproj/--ple args are absolutized before spawning in binary dir.
        let abs = absolutize_path_args(&[
            "-m".to_string(),
            "models/foo.gguf".to_string(),
            "--mmproj".to_string(),
            "models/mm.gguf".to_string(),
            "--ple=models/ple.gguf".to_string(),
            "--ple".to_string(),
            "".to_string(),
        ]);
        assert!(Path::new(&abs[1]).is_absolute());
        assert!(Path::new(&abs[3]).is_absolute());
        assert!(Path::new(abs[4].strip_prefix("--ple=").expect("ple=")).is_absolute());
        assert_eq!(abs[6], "");
    }

    #[tokio::test]
    async fn wait_for_readiness_uses_explicit_bind_port_after_stop_clears_active_port() {
        let (bind_port, _hit, srv) = spawn_mock_http(
            r#"{"object":"list","data":[{"id":"demo-model"}]}"#,
            r#"{"default_generation_settings":{"n_ctx":8192}}"#,
        )
        .await;
        // Configured port is intentionally different from `bind_port` (auto_port scenario).
        let rt = LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(1),
            model_alias: Some("demo-model".to_string()),
            managed: Some(true),
            auto_port: Some(true),
            ..Default::default()
        }));
        rt.state.lock().expect("lock").active_port = Some(bind_port);
        // Simulate retry cleanup clearing `active_port`.
        rt.stop_and_wait(Duration::from_secs(1)).await;
        assert_eq!(rt.state.lock().expect("lock").active_port, None);
        // `config.port` must remain unchanged.
        assert_eq!(rt.get_config().port, 1);

        let cancel = CancelSignal::new();
        rt.wait_for_readiness(bind_port, None, &cancel)
            .await
            .expect("readiness polls explicit bind_port");
        srv.abort();
    }
}

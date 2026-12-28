//! Unified local model controller: binary/device discovery, `/props` thinking
//! capability detection, resumable SHA-256 + GGUF-validated multi-part downloads,
//! Strata-with-llama.cpp-fallback activation, recovery ladder, and LKG caching.
//!
//! Faithful port of `desktop/local.ts` (`FP-D13`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::StreamExt;
use regex::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

pub use crate::runtime::autotune::{
    autotune_model_config, build_optimal_launch_plan, build_recovery_ladder,
    merge_runtime_extra_args, should_use_hybrid_memory_flags, AutotuneCandidate, AutotuneResult,
    RecoveryAttempt, ServerCapabilities, DEFAULT_AGENT_CACHE_REUSE,
};
pub use crate::runtime::strata::{
    build_strata_args, build_strata_env, discover_strata_runtime, inspect_strata_pack,
    map_kv_type_to_strata_kv_mode, prepare_strata_pack, select_inference_engine, InferenceEngineId,
    StrataPackPaths, StrataRuntimeInfo, StrataServerProcess,
};

use crate::desktop_store::memory::{
    estimate_load_memory, resolve_optimization_preset, ArchitectureInfo, HardwareBudget,
    MemoryEstimate, MemoryEstimateInput, OffloadStrategy, OptimizationMode, OptimizationPreset,
    TensorLayoutSummary,
};
use crate::desktop_store::metrics::{record_metric, InferenceMetricInput};
use crate::hardware::HardwareDetector;
use crate::runtime::calibration::{
    clear_working_config, compute_hardware_fingerprint, load_working_config,
    prune_stale_calibrations, save_working_config, ExpectedWorkingConfig, HardwareDeviceIdentity,
    HardwareFingerprintInput, WorkingConfig,
};
use crate::runtime::catalog::{
    check_gguf_header, ensure_shared_shard_link, find_catalog_entry_by_path, find_mmproj_for_model,
    format_download_url, is_mmproj_file, normalize_engine_config, resolve_context,
    resolve_flash_attn_compatibility, resolve_quant, CatalogModel, EngineConfig, ModelFile,
    ThinkingLevel, CATALOG,
};
use crate::runtime::gguf::{
    validate_gguf, validate_gguf_header, GgufArchitectureInfo, GgufInspectOptions,
    GgufValidationResult,
};
use crate::runtime::job::assign_tokio_kill_on_close;
use crate::runtime::manager::{CancelSignal, LlamaCppRuntime};
use crate::runtime::ple::{build_ple_args, find_standalone_ple_table, supports_ple_flag};
use crate::runtime::profiles::{KvType as ProfileKvType, LlamaRuntimeOverrides, ReasoningMode};
use crate::runtime::recommendations::{
    evaluate_fit, rank_quants, DiscoveryHardware, GgufArchitectureHint,
};
use crate::runtime::sysmem::get_system_memory;

const LIST_DEVICES_TIMEOUT: Duration = Duration::from_secs(15);
const HELP_PROBE_TIMEOUT: Duration = Duration::from_secs(8);
const PROPS_TIMEOUT: Duration = Duration::from_secs(2);
const DOWNLOAD_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const DOWNLOAD_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_DOWNLOAD_RETRIES: u32 = 2;

static DEVICE_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"((?:CUDA|Vulkan|ROCm|Metal)\d*): (.+) \((\d+) MiB, (\d+) MiB free\)")
        .expect("static regex")
});
static DEDICATED_GPU_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)GeForce|Radeon RX|Arc\(TM\) [AB]\d").expect("static regex"));
static EAGER_LZM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:-lzm|--lazy-mode)=off$").expect("static regex"));
static EAGER_MMAP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:--no-mmap|--mlock)(?:=|$)").expect("static regex"));
static EAGER_LM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:-lm|--load-mode)=(?:mmap|auto)").expect("static regex"));
static SPEC_NGRAM_SIMPLE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bngram-simple\b").expect("static regex"));
static SPEC_DRAFT_MTP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bdraft-mtp\b").expect("static regex"));

/// Reasoning/thinking capability flags detected from `/props`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingCaps {
    pub supported: bool,
    pub efforts: Vec<String>,
}

impl Default for ThinkingCaps {
    fn default() -> Self {
        Self {
            supported: true,
            efforts: Vec::new(),
        }
    }
}

/// Classification of local model activation failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadFailureKind {
    Aborted,
    MissingFile,
    InvalidBinary,
    Oom,
    FlashAttn,
    KvCache,
    Unknown,
}

/// Discovered compute device exposed by a `llama-server` binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareDevice {
    pub id: String,
    pub name: String,
    pub total_mb: u64,
    pub free_mb: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_path: Option<String>,
}

/// Full local hardware report matching `desktop/local.ts::HardwareInfo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    pub cpu: String,
    pub threads: usize,
    pub ram: f64,
    pub available: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_free_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_limit_mb: Option<f64>,
    pub gpu: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_path: Option<String>,
    pub devices: Vec<HardwareDevice>,
    pub vram: f64,
    pub free_vram: f64,
    pub is_unified_memory: bool,
    pub fingerprint: String,
    pub recommended: String,
    pub context: usize,
}

/// Discovered CUDA and Vulkan `llama-server` binary paths.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeBinaries {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vulkan: Option<String>,
}

/// Available inference engine binaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AvailableEngines {
    pub llamacpp: RuntimeBinaries,
    pub strata: StrataRuntimeInfo,
}

/// Progress phase emitted during model downloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DownloadPhase {
    Downloading,
    Resuming,
    Verifying,
}

/// Download telemetry emitted per chunk/phase.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadStats {
    pub bytes: u64,
    pub total: u64,
    pub bytes_per_second: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta_seconds: Option<u64>,
    pub phase: DownloadPhase,
    pub resumed_bytes: u64,
    pub part_index: usize,
    pub part_count: usize,
}

/// Active local model metadata matching `desktop/local.ts::active`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveModelInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<InferenceEngineId>,
    pub path: String,
    pub name: String,
    pub backend: String,
    pub context: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_context: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<String>,
    pub vision: bool,
    pub thinking_caps: ThinkingCaps,
    pub engine_key: String,
    pub kv_cache: String,
    pub auto_kv: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_gpu_layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_moe_layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<OffloadStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_mode: Option<OptimizationMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_estimate: Option<MemoryEstimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restored_from_last_good: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_attempts: Option<usize>,
}

/// Request accepted by [`LocalModelController::load_local`].
#[derive(Debug, Clone, Default)]
pub struct LocalLoadRequest {
    pub model_id: Option<String>,
    pub quant_id: Option<String>,
    pub path: Option<String>,
    pub context: Option<usize>,
    pub mmproj: Option<Option<String>>,
    pub thinking: Option<ThinkingLevel>,
    pub engine: Option<EngineConfig>,
}

/// Result of [`LocalModelController::estimate_model_load`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelLoadEstimate {
    pub validation: GgufValidationResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimate: Option<MemoryEstimate>,
    pub hardware: HardwareInfo,
}

/// Errors produced by local model loading and downloads.
#[derive(Debug, Error)]
pub enum LocalModelError {
    #[error("Operation aborted")]
    Aborted,
    #[error("Choose a local GGUF model.")]
    InvalidPath,
    #[error(
        "That file is a vision projector (mmproj), not a standalone model. Open the main model GGUF first, then attach this file as its vision projector."
    )]
    MmprojNotStandalone,
    #[error("{0}")]
    InvalidGguf(String),
    #[error("Disallowed engine flag(s) in extraArgs: {0}. Locode restricts network, WebUI, offline, and file-path overrides.")]
    BlockedExtraArgs(String),
    #[error("Choose an absolute path for the engine binary.")]
    RelativeEngineBinary,
    #[error("Custom engine binary not found: {0}")]
    CustomBinaryNotFound(String),
    #[error("Choose a local mmproj GGUF file.")]
    InvalidMmprojPath,
    #[error("Download failed for {file} (HTTP {status}).")]
    DownloadHttp { file: String, status: u16 },
    #[error("Unexpected HTTP {status} while resuming {file}.")]
    UnexpectedResumeStatus { file: String, status: u16 },
    #[error("Downloaded size mismatch for {file} ({actual} vs {expected}).")]
    SizeMismatch {
        file: String,
        actual: u64,
        expected: u64,
    },
    #[error("SHA-256 verification failed for {0}. Retry the download.")]
    ChecksumMismatch(String),
    #[error("Downloaded file failed GGUF header validation: {0}")]
    InvalidDownloadedGguf(String),
    #[error("Unable to load this GGUF: {0}")]
    ActivationFailed(String),
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Options for [`download_model_parts`].
pub struct DownloadPartsOptions<'a> {
    pub base_url: Option<&'a str>,
    pub validate_gguf: bool,
    pub on_stats: Option<&'a (dyn Fn(DownloadStats) + Send + Sync)>,
}

/// Formats bytes/second for progress display.
pub fn format_rate(bytes_per_second: f64) -> String {
    if bytes_per_second <= 0.0 || !bytes_per_second.is_finite() {
        return String::new();
    }
    if bytes_per_second >= 1_048_576.0 {
        format!("{:.1} MB/s", bytes_per_second / 1_048_576.0)
    } else {
        format!("{} KB/s", (bytes_per_second / 1024.0).round() as u64)
    }
}

/// Formats an estimated remaining time in seconds.
pub fn format_eta(seconds: Option<u64>) -> String {
    let Some(s) = seconds.filter(|&v| v > 0) else {
        return String::new();
    };
    if s < 60 {
        format!("{s}s left")
    } else {
        let m = s / 60;
        let rem = s % 60;
        if rem > 0 {
            format!("{m}m {rem}s left")
        } else {
            format!("{m}m left")
        }
    }
}

fn is_file(path: Option<&Path>) -> bool {
    path.and_then(|p| fs::metadata(p).ok())
        .is_some_and(|m| m.is_file())
}

fn is_dedicated_name(name: &str) -> bool {
    DEDICATED_GPU_RE.is_match(name)
}

/// Discovers installed CUDA and Vulkan `llama-server` binaries without hardcoded user paths.
pub fn discover_runtime_binaries(data_dir: &Path, bundled_server: &Path) -> RuntimeBinaries {
    let env_cuda = std::env::var("LOCODE_CUDA_SERVER").ok();
    discover_runtime_binaries_with_env(data_dir, bundled_server, env_cuda.as_deref())
}

/// Injectable variant of [`discover_runtime_binaries`] for deterministic unit tests.
pub fn discover_runtime_binaries_with_env(
    data_dir: &Path,
    bundled_server: &Path,
    env_cuda: Option<&str>,
) -> RuntimeBinaries {
    let exe = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let mut cuda_candidates: Vec<PathBuf> = Vec::new();
    if let Some(c) = env_cuda.filter(|s| !s.trim().is_empty()) {
        cuda_candidates.push(PathBuf::from(c));
    }
    cuda_candidates.push(data_dir.join("runtimes").join("cuda").join(exe));
    cuda_candidates.push(data_dir.join("qwen-bench").join("cuda").join(exe));

    let cuda = cuda_candidates
        .into_iter()
        .find(|p| is_file(Some(p.as_path())))
        .map(|p| p.to_string_lossy().into_owned());
    let vulkan =
        is_file(Some(bundled_server)).then(|| bundled_server.to_string_lossy().into_owned());
    RuntimeBinaries { cuda, vulkan }
}

fn flag_in_help(help_text: &str, flag: &str) -> bool {
    let escaped = regex::escape(flag);
    let pattern = format!(r"(?m)(?:^|[\s,\[|(]){escaped}(?:[\s,\]|)=]|$)");
    Regex::new(&pattern).is_ok_and(|re| re.is_match(help_text))
}

/// Parses `llama-server --help` output into [`ServerCapabilities`].
pub fn parse_server_capabilities(
    help_text: &str,
    binary_path: &str,
    probed: bool,
) -> ServerCapabilities {
    let text = help_text;
    let has_spec_type = flag_in_help(text, "--spec-type");
    ServerCapabilities {
        binary_path: binary_path.to_string(),
        probed,
        n_cpu_moe: flag_in_help(text, "--n-cpu-moe"),
        override_tensor: flag_in_help(text, "--override-tensor") || flag_in_help(text, "-ot"),
        flash_attn: flag_in_help(text, "--flash-attn") || flag_in_help(text, "-fa"),
        cache_type_k: flag_in_help(text, "--cache-type-k") || flag_in_help(text, "-ctk"),
        cache_type_v: flag_in_help(text, "--cache-type-v") || flag_in_help(text, "-ctv"),
        cache_reuse: flag_in_help(text, "--cache-reuse"),
        slot_prompt_similarity: flag_in_help(text, "--slot-prompt-similarity"),
        mmap: flag_in_help(text, "--no-mmap") || flag_in_help(text, "--mmap"),
        mlock: flag_in_help(text, "--mlock"),
        fit: flag_in_help(text, "--fit") || flag_in_help(text, "-fit"),
        lazy_mode: Some(flag_in_help(text, "--lazy-mode") || flag_in_help(text, "-lzm")),
        load_mode: Some(flag_in_help(text, "--load-mode") || flag_in_help(text, "-lm")),
        no_repack: Some(flag_in_help(text, "--no-repack") || flag_in_help(text, "-nr")),
        cache_ram: Some(flag_in_help(text, "--cache-ram") || flag_in_help(text, "-cram")),
        moe_cache_fit: Some(flag_in_help(text, "--moe-cache-fit")),
        ple: Some(supports_ple_flag(text)),
        spec_type: Some(has_spec_type),
        ngram_simple: Some(has_spec_type && SPEC_NGRAM_SIMPLE_RE.is_match(text)),
        draft_mtp: Some(has_spec_type && SPEC_DRAFT_MTP_RE.is_match(text)),
        spec_draft_n_max: Some(flag_in_help(text, "--spec-draft-n-max")),
    }
}

fn default_unprobed_capabilities(binary_path: &str) -> ServerCapabilities {
    ServerCapabilities {
        binary_path: binary_path.to_string(),
        probed: false,
        n_cpu_moe: false,
        override_tensor: false,
        flash_attn: true,
        cache_type_k: true,
        cache_type_v: true,
        cache_reuse: false,
        slot_prompt_similarity: false,
        mmap: false,
        mlock: false,
        fit: false,
        lazy_mode: Some(false),
        load_mode: Some(false),
        no_repack: Some(false),
        cache_ram: Some(false),
        moe_cache_fit: Some(false),
        ple: Some(false),
        spec_type: Some(false),
        ngram_simple: Some(false),
        draft_mtp: Some(false),
        spec_draft_n_max: Some(false),
    }
}

static CAPABILITY_CACHE: LazyLock<Mutex<BTreeMap<String, ServerCapabilities>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

/// Clears the global `probe_server_capabilities` cache.
pub fn clear_server_capabilities_cache() {
    if let Ok(mut guard) = CAPABILITY_CACHE.lock() {
        guard.clear();
    }
}

/// Probes a `llama-server` binary via explicit-argv `--help` with mtime+size caching.
pub async fn probe_server_capabilities(binary_path: &str) -> ServerCapabilities {
    if binary_path.is_empty() {
        return default_unprobed_capabilities(binary_path);
    }
    let meta = match fs::metadata(binary_path) {
        Ok(m) if m.is_file() => m,
        _ => return default_unprobed_capabilities(binary_path),
    };
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let cache_key = format!("{binary_path}|{mtime_ms}|{}", meta.len());
    if let Ok(guard) = CAPABILITY_CACHE.lock() {
        if let Some(cached) = guard.get(&cache_key) {
            return cached.clone();
        }
    }

    let mut cmd = Command::new(binary_path);
    cmd.arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    let Ok(child) = cmd.spawn() else {
        return default_unprobed_capabilities(binary_path);
    };
    let _job = assign_tokio_kill_on_close(&child).ok();
    let combined = match tokio::time::timeout(HELP_PROBE_TIMEOUT, child.wait_with_output()).await {
        Ok(Ok(out)) => format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
        _ => return default_unprobed_capabilities(binary_path),
    };
    if combined.trim().is_empty() {
        return default_unprobed_capabilities(binary_path);
    }
    let parsed = parse_server_capabilities(&combined, binary_path, true);
    if let Ok(mut guard) = CAPABILITY_CACHE.lock() {
        guard.insert(cache_key, parsed.clone());
    }
    parsed
}

/// Classifies a model activation error string into a structured [`LoadFailureKind`].
pub fn classify_load_error(error_msg: &str, aborted: bool) -> LoadFailureKind {
    if aborted {
        return LoadFailureKind::Aborted;
    }
    let msg = error_msg.to_ascii_lowercase();
    if msg.contains("aborted") || msg.contains("cancelled") {
        return LoadFailureKind::Aborted;
    }
    if msg.contains("not found") && msg.contains("model") {
        return LoadFailureKind::MissingFile;
    }
    if msg.contains("enoent") || msg.contains("could not be found") {
        return LoadFailureKind::InvalidBinary;
    }
    if msg.contains("invalid or unsupported gguf") || msg.contains("corrupt gguf") {
        return LoadFailureKind::InvalidBinary;
    }
    if msg.contains("flash")
        && (msg.contains("unsupported")
            || msg.contains("not supported")
            || msg.contains("invalid")
            || msg.contains("error"))
    {
        return LoadFailureKind::FlashAttn;
    }
    if msg.contains("out of memory")
        || msg.contains("failed to allocate")
        || msg.contains("cuda_error_out_of_memory")
        || msg.contains("vk::erroroutofdevicememory")
        || msg.contains("vk_error_out_of_device_memory")
        || msg.contains("erroroutofdevicememory")
        || msg.contains("insufficient memory")
        || (msg.contains("alloc") && msg.contains("buffer"))
        || msg.contains("oom")
        || msg.contains("bad_alloc")
    {
        return LoadFailureKind::Oom;
    }
    if msg.contains("cache-type") || msg.contains("cache_type") || msg.contains("kv cache") {
        return LoadFailureKind::KvCache;
    }
    LoadFailureKind::Unknown
}

/// Probes `/props` on a running server to detect reasoning/thinking capabilities.
pub async fn probe_thinking_caps(client: &reqwest::Client, api_base: &str) -> ThinkingCaps {
    let base = api_base
        .trim_end_matches('/')
        .strip_suffix("/v1")
        .unwrap_or(api_base.trim_end_matches('/'));
    let url = format!("{base}/props");
    let res = match client.get(&url).timeout(PROPS_TIMEOUT).send().await {
        Ok(r) if r.status().is_success() => r,
        _ => return ThinkingCaps::default(),
    };
    let props: serde_json::Value = match res.json().await {
        Ok(v) => v,
        Err(_) => return ThinkingCaps::default(),
    };
    let caps = props.get("chat_template_caps");
    let tpl = props
        .get("chat_template")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let efforts: Vec<String> = caps
        .and_then(|c| c.get("reasoning_effort_levels"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let supports_effort = caps
        .and_then(|c| c.get("supports_reasoning_effort"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let supports_preserve = caps
        .and_then(|c| c.get("supports_preserve_reasoning"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let supported = !efforts.is_empty()
        || supports_effort
        || supports_preserve
        || tpl.contains("enable_thinking")
        || tpl.contains("<think>");
    ThinkingCaps { supported, efforts }
}

/// Marks whether per-layer n-gram tables must be treated as eagerly resident.
pub fn account_for_table(
    arch: &mut GgufArchitectureInfo,
    extra_args: &[String],
    server_path: Option<&str>,
    caps: Option<&ServerCapabilities>,
) {
    let has_ngram = arch
        .layout
        .as_ref()
        .and_then(|l| l.groups.get("ngram"))
        .is_some_and(|&v| v > 0);
    if !has_ngram {
        return;
    }
    let explicit_eager = extra_args.iter().enumerate().any(|(i, a)| {
        let lower = a.to_ascii_lowercase();
        if EAGER_LZM_RE.is_match(a)
            || EAGER_MMAP_RE.is_match(a)
            || (lower.starts_with("-lm=") || lower.starts_with("--load-mode="))
                && !EAGER_LM_RE.is_match(a)
        {
            return true;
        }
        if (lower == "-lzm" || lower == "--lazy-mode")
            && extra_args
                .get(i + 1)
                .is_some_and(|v| v.eq_ignore_ascii_case("off"))
        {
            return true;
        }
        if (lower == "-lm" || lower == "--load-mode")
            && extra_args.get(i + 1).is_some_and(|v| {
                let vl = v.to_ascii_lowercase();
                !vl.starts_with("mmap") && !vl.starts_with("auto")
            })
        {
            return true;
        }
        false
    });
    let unsupported_custom = caps.and_then(|c| c.lazy_mode) == Some(false)
        || (server_path.is_some() && !caps.and_then(|c| c.lazy_mode).unwrap_or(false));
    arch.eager_table = Some(explicit_eager || unsupported_custom);
}

/// Lists compute devices reported by `llama-server --list-devices`.
pub async fn list_devices_for_binary(binary_path: &str) -> Vec<HardwareDevice> {
    let mut cmd = Command::new(binary_path);
    cmd.arg("--list-devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    let Ok(child) = cmd.spawn() else {
        return Vec::new();
    };
    let _job = assign_tokio_kill_on_close(&child).ok();
    let combined = match tokio::time::timeout(LIST_DEVICES_TIMEOUT, child.wait_with_output()).await
    {
        Ok(Ok(out)) => format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
        _ => return Vec::new(),
    };
    parse_device_list(&combined, binary_path)
}

/// Parses `--list-devices` stdout/stderr output into [`HardwareDevice`] entries.
pub fn parse_device_list(output: &str, binary_path: &str) -> Vec<HardwareDevice> {
    DEVICE_LINE_RE
        .captures_iter(output)
        .filter_map(|cap| {
            let id = cap.get(1)?.as_str().to_string();
            let name = cap.get(2)?.as_str().trim().to_string();
            let total_mb = cap.get(3)?.as_str().parse::<u64>().ok()?;
            let free_mb = cap.get(4)?.as_str().parse::<u64>().ok()?;
            Some(HardwareDevice {
                id,
                name,
                total_mb,
                free_mb,
                server_path: Some(binary_path.to_string()),
            })
        })
        .collect()
}

/// Owned descriptor for a model shard to download (usable from both static catalog and tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadPart {
    pub file: String,
    pub size: u64,
    pub digest: String,
    pub link_as: Option<String>,
}

impl From<&ModelFile> for DownloadPart {
    fn from(m: &ModelFile) -> Self {
        Self {
            file: m.file.to_string(),
            size: m.size,
            digest: m.digest.to_string(),
            link_as: m.link_as.map(ToOwned::to_owned),
        }
    }
}

/// Resumable multi-part model downloader verifying SHA-256 and GGUF header before rename.
pub async fn download_model_parts(
    client: &reqwest::Client,
    models_dir: &Path,
    item: &CatalogModel,
    parts: &[DownloadPart],
    cancel: &CancelSignal,
    options: DownloadPartsOptions<'_>,
) -> Result<PathBuf, LocalModelError> {
    fs::create_dir_all(models_dir)?;
    let total_all: u64 = parts.iter().fold(0u64, |acc, p| acc.saturating_add(p.size));
    let mut completed_before: u64 = 0;
    let mut primary_path: Option<PathBuf> = None;

    for (idx, part) in parts.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(LocalModelError::Aborted);
        }
        let canonical_name = Path::new(&part.file)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or(LocalModelError::InvalidPath)?;
        let canonical_path = models_dir.join(canonical_name);
        let final_path = if let Some(ref link_as) = part.link_as {
            let link_name = Path::new(link_as)
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or(LocalModelError::InvalidPath)?;
            models_dir.join(link_name)
        } else {
            canonical_path.clone()
        };
        if idx == 0 {
            primary_path = Some(final_path.clone());
        }

        // Reuse valid already-downloaded canonical shard.
        let have_canonical = fs::metadata(&canonical_path)
            .ok()
            .filter(|m| m.is_file())
            .is_some_and(|m| m.len() == part.size);

        if !have_canonical {
            let part_path = PathBuf::from(format!("{}.part", canonical_path.display()));
            let mut start = fs::metadata(&part_path)
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len())
                .unwrap_or(0);
            if start > part.size {
                let _ = fs::remove_file(&part_path);
                start = 0;
            }
            let resumed_bytes = start;
            let url = format_download_url(options.base_url, item.repo, item.revision, &part.file);
            let started_at = Instant::now();

            if start > 0 {
                if let Some(cb) = options.on_stats {
                    cb(DownloadStats {
                        bytes: completed_before.saturating_add(start),
                        total: total_all,
                        bytes_per_second: 0.0,
                        eta_seconds: None,
                        phase: DownloadPhase::Resuming,
                        resumed_bytes,
                        part_index: idx,
                        part_count: parts.len(),
                    });
                }
            }

            if start < part.size {
                for attempt in 0..=MAX_DOWNLOAD_RETRIES {
                    if cancel.is_cancelled() {
                        return Err(LocalModelError::Aborted);
                    }
                    let attempt_res = async {
                        let mut req = client.get(&url);
                        if start > 0 {
                            req = req.header(reqwest::header::RANGE, format!("bytes={start}-"));
                        }
                        let res = tokio::select! {
                            _ = cancel.cancelled() => return Err(LocalModelError::Aborted),
                            r = tokio::time::timeout(DOWNLOAD_CONNECT_TIMEOUT, req.send()) => {
                                r.map_err(|_| LocalModelError::Io(std::io::Error::new(
                                    std::io::ErrorKind::TimedOut,
                                    format!("Connection timed out downloading {canonical_name}"),
                                )))??
                            }
                        };
                        let status = res.status().as_u16();
                        let append = if status == 200 && start > 0 {
                            start = 0;
                            false
                        } else if start > 0 && status != 206 {
                            return Err(LocalModelError::UnexpectedResumeStatus {
                                file: canonical_name.to_string(),
                                status,
                            });
                        } else if !(200..300).contains(&status) {
                            return Err(LocalModelError::DownloadHttp {
                                file: canonical_name.to_string(),
                                status,
                            });
                        } else {
                            start > 0
                        };

                        let mut file = tokio::fs::OpenOptions::new()
                            .create(true)
                            .write(true)
                            .append(append)
                            .truncate(!append)
                            .open(&part_path)
                            .await?;

                        let mut downloaded = start;
                        let mut stream = res.bytes_stream();
                        while let Some(chunk_res) = tokio::select! {
                            _ = cancel.cancelled() => return Err(LocalModelError::Aborted),
                            next = tokio::time::timeout(DOWNLOAD_IDLE_TIMEOUT, stream.next()) => {
                                next.map_err(|_| LocalModelError::Io(std::io::Error::new(
                                    std::io::ErrorKind::TimedOut,
                                    format!("Download stalled while receiving {canonical_name}"),
                                )))?
                            }
                        } {
                            let chunk = chunk_res?;
                            if chunk.is_empty() {
                                continue;
                            }
                            file.write_all(&chunk).await?;
                            downloaded = downloaded.saturating_add(chunk.len() as u64);
                            if let Some(cb) = options.on_stats {
                                let elapsed = started_at.elapsed().as_secs_f64().max(0.001);
                                let net_bytes = downloaded.saturating_sub(resumed_bytes);
                                let rate = net_bytes as f64 / elapsed;
                                let overall = completed_before.saturating_add(downloaded);
                                let rem = total_all.saturating_sub(overall);
                                let eta = if rate > 1.0 {
                                    Some((rem as f64 / rate).ceil() as u64)
                                } else {
                                    None
                                };
                                cb(DownloadStats {
                                    bytes: overall,
                                    total: total_all,
                                    bytes_per_second: rate,
                                    eta_seconds: eta,
                                    phase: DownloadPhase::Downloading,
                                    resumed_bytes,
                                    part_index: idx,
                                    part_count: parts.len(),
                                });
                            }
                        }
                        file.flush().await?;
                        file.sync_all().await?;
                        Ok(())
                    }
                    .await;

                    match attempt_res {
                        Ok(()) => break,
                        Err(LocalModelError::Aborted) => return Err(LocalModelError::Aborted),
                        Err(err) => {
                            if attempt >= MAX_DOWNLOAD_RETRIES || cancel.is_cancelled() {
                                return Err(err);
                            }
                            start = fs::metadata(&part_path)
                                .ok()
                                .filter(|m| m.is_file())
                                .map(|m| m.len())
                                .unwrap_or(0);
                            let backoff = Duration::from_secs(1u64 << attempt);
                            tokio::select! {
                                _ = cancel.cancelled() => return Err(LocalModelError::Aborted),
                                _ = tokio::time::sleep(backoff) => {}
                            }
                        }
                    }
                }
            }

            let actual_size = fs::metadata(&part_path)?.len();
            if actual_size != part.size {
                let _ = fs::remove_file(&part_path);
                return Err(LocalModelError::SizeMismatch {
                    file: canonical_name.to_string(),
                    actual: actual_size,
                    expected: part.size,
                });
            }

            if let Some(cb) = options.on_stats {
                cb(DownloadStats {
                    bytes: completed_before.saturating_add(part.size),
                    total: total_all,
                    bytes_per_second: 0.0,
                    eta_seconds: None,
                    phase: DownloadPhase::Verifying,
                    resumed_bytes,
                    part_index: idx,
                    part_count: parts.len(),
                });
            }

            // Verify SHA-256 on the .part file BEFORE atomic rename.
            let verify_path = part_path.clone();
            let expected_digest = part.digest.clone();
            let sha_check = tokio::task::spawn_blocking(move || {
                crate::runtime::catalog::verify_file_sha256(&verify_path, &expected_digest)
            })
            .await
            .map_err(|e| LocalModelError::ActivationFailed(e.to_string()))?
            .map_err(|e| LocalModelError::ActivationFailed(e.to_string()))?;
            if !sha_check.ok {
                let _ = fs::remove_file(&part_path);
                return Err(LocalModelError::ChecksumMismatch(
                    canonical_name.to_string(),
                ));
            }

            // Validate GGUF magic/version on the .part file BEFORE atomic rename.
            if options.validate_gguf {
                if let Err(err) = validate_gguf_header(&part_path, true) {
                    let _ = fs::remove_file(&part_path);
                    return Err(LocalModelError::InvalidDownloadedGguf(err.to_string()));
                }
            }

            fs::rename(&part_path, &canonical_path)?;
        }

        if part.link_as.is_some() {
            ensure_shared_shard_link(&canonical_path, &final_path, part.size)
                .map_err(|e| LocalModelError::ActivationFailed(e.to_string()))?;
        }
        completed_before = completed_before.saturating_add(part.size);
    }

    primary_path.ok_or(LocalModelError::InvalidPath)
}

/// Converts a `GgufArchitectureInfo` into `recommendations::GgufArchitectureHint`.
fn to_arch_hint(arch: &GgufArchitectureInfo) -> GgufArchitectureHint {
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
        is_moe: arch.is_moe,
        eager_table: arch.eager_table,
        layout: arch.layout.as_ref().map(|l| TensorLayoutSummary {
            count: l.count as usize,
            bytes: l.bytes as f64,
            experts: l.experts as f64,
            layers: l.layers.iter().map(|&v| v as f64).collect(),
            routed: l.routed.iter().map(|&v| v as f64).collect(),
            ffn: l
                .ffn
                .as_ref()
                .map(|v| v.iter().map(|&x| x as f64).collect()),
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
        }),
    }
}

fn to_memory_arch(arch: &GgufArchitectureInfo) -> ArchitectureInfo {
    let hint = to_arch_hint(arch);
    ArchitectureInfo {
        architecture: hint.architecture,
        name: arch.name.clone(),
        block_count: hint.block_count,
        embedding_length: hint.embedding_length,
        feed_forward_length: hint.feed_forward_length,
        attention_head_count: hint.attention_head_count,
        attention_head_count_kv: hint.attention_head_count_kv,
        key_length: hint.key_length,
        value_length: hint.value_length,
        attention_layer_count: hint.attention_layer_count,
        recurrent_layer_count: hint.recurrent_layer_count,
        sliding_window: hint.sliding_window,
        swa_layer_count: hint.swa_layer_count,
        full_attention_layer_count: hint.full_attention_layer_count,
        expert_count: hint.expert_count,
        expert_used_count: hint.expert_used_count,
        expert_feed_forward_length: hint.expert_feed_forward_length,
        expert_shared_count: hint.expert_shared_count,
        expert_shared_feed_forward_length: hint.expert_shared_feed_forward_length,
        leading_dense_block_count: hint.leading_dense_block_count,
        layout: hint.layout,
        eager_table: hint.eager_table,
        is_moe: hint.is_moe,
    }
}

fn map_catalog_kv_to_profile(kv: Option<crate::runtime::catalog::KvType>) -> ProfileKvType {
    match kv {
        Some(crate::runtime::catalog::KvType::Q8_0) => ProfileKvType::Q8_0,
        Some(crate::runtime::catalog::KvType::Q4_0) => ProfileKvType::Q4_0,
        Some(crate::runtime::catalog::KvType::Q5_1) => ProfileKvType::Q5_1,
        Some(crate::runtime::catalog::KvType::Q5_0) => ProfileKvType::Q5_0,
        Some(crate::runtime::catalog::KvType::Bf16) => ProfileKvType::Bf16,
        _ => ProfileKvType::F16,
    }
}

fn kv_type_label(kv: Option<crate::runtime::catalog::KvType>) -> &'static str {
    match kv {
        Some(crate::runtime::catalog::KvType::Q8_0) => "q8_0",
        Some(crate::runtime::catalog::KvType::Q4_0) => "q4_0",
        Some(crate::runtime::catalog::KvType::Q5_1) => "q5_1",
        Some(crate::runtime::catalog::KvType::Q5_0) => "q5_0",
        Some(crate::runtime::catalog::KvType::Bf16) => "bf16",
        _ => "f16",
    }
}

/// Thread-safe controller managing local GGUF discovery, downloads, and engine lifecycle.
pub struct LocalModelController {
    data_dir: PathBuf,
    bundled_server: PathBuf,
    runtime: Arc<LlamaCppRuntime>,
    /// Serializes concurrent `activate()` calls so loads never race each other.
    activate_lock: tokio::sync::Mutex<()>,
    /// Lock order invariant: ALWAYS acquire `active` before `active_strata`.
    active: Mutex<Option<ActiveModelInfo>>,
    active_strata: Mutex<Option<Arc<StrataServerProcess>>>,
    model_architectures: Mutex<BTreeMap<String, GgufArchitectureHint>>,
    client: reqwest::Client,
}

impl LocalModelController {
    pub fn new(data_dir: PathBuf, bundled_server: PathBuf) -> Self {
        Self::with_runtime(
            data_dir,
            bundled_server,
            crate::runtime::manager::get_shared_llama_runtime(None),
        )
    }

    pub fn with_runtime(
        data_dir: PathBuf,
        bundled_server: PathBuf,
        runtime: Arc<LlamaCppRuntime>,
    ) -> Self {
        let client = reqwest::Client::builder()
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            data_dir,
            bundled_server,
            runtime,
            activate_lock: tokio::sync::Mutex::new(()),
            active: Mutex::new(None),
            active_strata: Mutex::new(None),
            model_architectures: Mutex::new(BTreeMap::new()),
            client,
        }
    }

    /// Returns a clone of the shared [`LlamaCppRuntime`] handle used by this controller.
    pub fn shared_runtime(&self) -> Arc<LlamaCppRuntime> {
        Arc::clone(&self.runtime)
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn models_dir(&self) -> PathBuf {
        self.data_dir.join("models")
    }

    pub fn active_model(&self) -> Option<ActiveModelInfo> {
        let active = self
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()?;
        if active.engine == Some(InferenceEngineId::Strata) {
            let guard = self.active_strata.lock().unwrap_or_else(|e| e.into_inner());
            return guard
                .as_deref()
                .is_some_and(StrataServerProcess::is_running)
                .then_some(active);
        }
        self.runtime.get_status().is_running.then_some(active)
    }

    pub fn get_active_api_base(&self) -> String {
        let is_strata = self
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|a| a.engine == Some(InferenceEngineId::Strata));
        if is_strata {
            let guard = self.active_strata.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = guard.as_ref().filter(|s| s.is_running()) {
                return s.get_api_base();
            }
            return String::new();
        }
        self.runtime.get_api_base()
    }

    pub fn get_active_model_alias(&self) -> String {
        let is_strata = self
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|a| a.engine == Some(InferenceEngineId::Strata));
        if is_strata {
            let guard = self.active_strata.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = guard.as_ref().filter(|s| s.is_running()) {
                return s.get_model_alias();
            }
        }
        self.runtime.get_config().model_alias
    }

    pub fn server_exited(&self) -> bool {
        let mut a_guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref info) = *a_guard else {
            return false;
        };
        let is_running = if info.engine == Some(InferenceEngineId::Strata) {
            let s_guard = self.active_strata.lock().unwrap_or_else(|e| e.into_inner());
            s_guard
                .as_deref()
                .is_some_and(StrataServerProcess::is_running)
        } else {
            self.runtime.get_status().is_running
        };
        if !is_running {
            *a_guard = None;
            let mut s_guard = self.active_strata.lock().unwrap_or_else(|e| e.into_inner());
            *s_guard = None;
            return true;
        }
        false
    }

    pub fn list_available_engines(&self) -> AvailableEngines {
        AvailableEngines {
            llamacpp: discover_runtime_binaries(&self.data_dir, &self.bundled_server),
            strata: discover_strata_runtime(&self.data_dir),
        }
    }

    pub fn inspect_model_file(&self, path: &Path) -> GgufValidationResult {
        validate_gguf(
            path,
            GgufInspectOptions {
                check_shards: true,
                ..Default::default()
            },
        )
    }

    pub fn clear_last_working_config(&self, model_path: &str) {
        clear_working_config(&self.data_dir, model_path);
    }

    pub fn list_optimization_modes(&self) -> &'static [OptimizationPreset] {
        &crate::desktop_store::memory::OPTIMIZATION_PRESETS
    }

    pub async fn detect_hardware(&self) -> HardwareInfo {
        let mut detector = HardwareDetector::new();
        let profile = detector.get_profile(None, None);
        let sys_mem = get_system_memory(false);
        let runtimes = discover_runtime_binaries(&self.data_dir, &self.bundled_server);

        let mut devices = Vec::new();
        if let Some(ref cuda) = runtimes.cuda {
            devices.extend(list_devices_for_binary(cuda).await);
        }
        if let Some(ref vulkan) = runtimes.vulkan {
            devices.extend(list_devices_for_binary(vulkan).await);
        }

        let pick_best = |prefix: &str| {
            let subset: Vec<&HardwareDevice> = devices
                .iter()
                .filter(|d| d.id.starts_with(prefix))
                .collect();
            subset
                .iter()
                .copied()
                .find(|d| d.name == profile.device_name)
                .or_else(|| subset.iter().copied().find(|d| is_dedicated_name(&d.name)))
                .or_else(|| subset.first().copied())
        };
        let gpu = pick_best("CUDA")
            .or_else(|| pick_best("Vulkan"))
            .or_else(|| devices.first());

        let ram = if profile.total_ram_mb > 0 {
            profile.total_ram_mb as f64
        } else {
            sys_mem.total_physical_mb as f64
        };
        let available = sys_mem.free_physical_mb as f64;
        let dedicated = gpu.is_some_and(|g| {
            g.id.starts_with("CUDA") || g.name == profile.device_name || is_dedicated_name(&g.name)
        });
        let total_vram = if dedicated {
            if profile.total_vram_mb > 0 {
                profile.total_vram_mb as f64
            } else {
                gpu.map(|g| g.total_mb as f64).unwrap_or(0.0)
            }
        } else {
            0.0
        };
        let free_vram = if dedicated {
            gpu.map(|g| g.free_mb as f64).unwrap_or(0.0)
        } else {
            0.0
        };
        let is_unified_memory = profile.kind == crate::hardware::HardwareKind::AppleSilicon;
        let runtime_backend = gpu.map(|g| {
            if g.id.starts_with("CUDA") {
                "cuda".to_string()
            } else if g.id.starts_with("Vulkan") {
                "vulkan".to_string()
            } else {
                "cpu".to_string()
            }
        });
        let runtime_path = gpu
            .and_then(|g| g.server_path.clone())
            .or(runtimes.vulkan)
            .or(runtimes.cuda)
            .or_else(|| Some(self.bundled_server.to_string_lossy().into_owned()));

        let cpu_model = profile.cpu_model.unwrap_or_else(|| "CPU".to_string());
        let cpu_threads = profile.cpu_threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        });
        let fingerprint = compute_hardware_fingerprint(&HardwareFingerprintInput {
            cpu_model: Some(cpu_model.clone()),
            cpu_threads: Some(cpu_threads),
            total_ram_mb: Some(ram.max(0.0) as u64),
            devices: devices
                .iter()
                .map(|d| HardwareDeviceIdentity {
                    id: d.id.clone(),
                    name: d.name.clone(),
                    total_mb: Some(d.total_mb),
                })
                .collect(),
            driver_version: None,
        });
        let _ = prune_stale_calibrations(&self.data_dir, &fingerprint);

        let arch_map = self
            .model_architectures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let ranking = rank_quants(
            &DiscoveryHardware {
                total_ram_mb: ram,
                available_ram_mb: available,
                total_vram_mb: total_vram,
                free_vram_mb: free_vram,
                is_unified_memory,
                ..Default::default()
            },
            OptimizationMode::Balanced,
            Some(&arch_map),
        );
        let (recommended, context) = ranking
            .first()
            .map(|r| (r.best.model_id.clone(), r.best.recommended_context))
            .unwrap_or_default();

        HardwareInfo {
            cpu: cpu_model,
            threads: cpu_threads,
            ram,
            available,
            commit_free_mb: sys_mem.commit_free_mb.map(|v| v as f64),
            commit_limit_mb: sys_mem.commit_limit_mb.map(|v| v as f64),
            gpu: gpu
                .map(|g| g.name.clone())
                .unwrap_or_else(|| "CPU mode".to_string()),
            device: gpu.map(|g| g.id.clone()),
            runtime_backend,
            runtime_path,
            devices,
            vram: total_vram,
            free_vram,
            is_unified_memory,
            fingerprint,
            recommended,
            context,
        }
    }

    pub async fn stop_local(&self) {
        {
            let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            *active = None;
        }
        let strata = {
            let mut guard = self.active_strata.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(s) = strata {
            s.stop_and_wait().await;
        }
        self.runtime.stop_and_wait(Duration::from_secs(5)).await;
    }

    pub async fn activate(
        &self,
        model_path: &str,
        cancel: &CancelSignal,
        on_progress: Option<&(dyn Fn(&str) + Send + Sync)>,
        requested_context: Option<usize>,
        requested_mmproj: Option<Option<&str>>,
        requested_engine: Option<&EngineConfig>,
    ) -> Result<usize, LocalModelError> {
        let _activate_guard = self.activate_lock.lock().await;
        let p = Path::new(model_path);
        if !p.is_absolute() {
            return Err(LocalModelError::InvalidPath);
        }
        if is_mmproj_file(p) {
            return Err(LocalModelError::MmprojNotStandalone);
        }
        let validation = validate_gguf(
            p,
            GgufInspectOptions {
                check_shards: true,
                ..Default::default()
            },
        );
        let Some(mut model_info) = validation.info.filter(|_| validation.valid) else {
            let msg = validation
                .errors
                .first()
                .cloned()
                .unwrap_or_else(|| "Invalid or unsupported GGUF file.".to_string());
            return Err(LocalModelError::InvalidGguf(msg));
        };
        let model_stat = fs::metadata(p)?;
        let model_mtime_ms = model_stat
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let engine = normalize_engine_config(requested_engine);
        if !engine.blocked_extra_args.is_empty() {
            return Err(LocalModelError::BlockedExtraArgs(
                engine.blocked_extra_args.join(", "),
            ));
        }
        if let Some(ref srv_path) = engine.server_path {
            let sp = Path::new(srv_path);
            if !sp.is_absolute() {
                return Err(LocalModelError::RelativeEngineBinary);
            }
            if !is_file(Some(sp)) {
                return Err(LocalModelError::CustomBinaryNotFound(srv_path.clone()));
            }
        }

        let mmproj_path: Option<PathBuf> = match requested_mmproj {
            Some(None) => None,
            Some(Some(mp)) => {
                let mp_path = Path::new(mp);
                if !mp_path.is_absolute() {
                    return Err(LocalModelError::InvalidMmprojPath);
                }
                check_gguf_header(mp_path, false)
                    .map_err(|e| LocalModelError::InvalidGguf(e.to_string()))?;
                Some(mp_path.to_path_buf())
            }
            None => find_mmproj_for_model(p),
        };
        let mmproj_str = mmproj_path
            .as_ref()
            .map(|mp| mp.to_string_lossy().into_owned());
        let mmproj_size_bytes = mmproj_path
            .as_ref()
            .and_then(|mp| fs::metadata(mp).ok())
            .map(|m| m.len());

        let known = find_catalog_entry_by_path(&self.models_dir(), p);
        let name = if let Some((model, quant)) = known {
            if model.quants.len() > 1 {
                format!("{} ({})", model.name, quant.label)
            } else {
                model.name.to_string()
            }
        } else {
            model_info.arch.name.clone().unwrap_or_else(|| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("local-gguf")
                    .to_string()
            })
        };
        let model_alias = known
            .map(|(m, _)| m.id.to_string())
            .unwrap_or_else(|| "locode-gguf".to_string());

        if let Some(ctx) = requested_context {
            resolve_context(Some(ctx as f64), 8192)
                .map_err(|e| LocalModelError::InvalidGguf(e.to_string()))?;
        }

        // Reuse if already active with matching parameters and healthy.
        if let Some(cur) = self.active_model() {
            let healthy = if cur.engine == Some(InferenceEngineId::Strata) {
                let strata = {
                    let guard = self.active_strata.lock().unwrap_or_else(|e| e.into_inner());
                    guard.clone()
                };
                if let Some(s) = strata {
                    s.check_health(Duration::from_secs(2)).await
                } else {
                    false
                }
            } else {
                self.runtime.check_existing_server().await
            };
            let ctx_match = cur.context == requested_context.unwrap_or(usize::MAX)
                || (requested_context.is_none() && cur.requested_context.is_none());
            if cur.path == model_path
                && cur.mmproj == mmproj_str
                && cur.engine_key == engine.key
                && ctx_match
                && healthy
            {
                if cancel.is_cancelled() {
                    return Err(LocalModelError::Aborted);
                }
                return Ok(cur.context);
            }
        }

        if cancel.is_cancelled() {
            return Err(LocalModelError::Aborted);
        }
        self.stop_local().await;

        let hw = self.detect_hardware().await;
        if cancel.is_cancelled() {
            return Err(LocalModelError::Aborted);
        }
        let sys_mem = get_system_memory(true);
        let live_avail_ram = sys_mem.free_physical_mb as f64;
        let live_commit_free = sys_mem.commit_free_mb.map(|v| v as f64);

        let preferred_binary = engine
            .server_path
            .clone()
            .or_else(|| hw.runtime_path.clone())
            .unwrap_or_else(|| self.bundled_server.to_string_lossy().into_owned());
        let capabilities = probe_server_capabilities(&preferred_binary).await;
        account_for_table(
            &mut model_info.arch,
            &engine.extra_args,
            engine.server_path.as_deref(),
            Some(&capabilities),
        );

        let model_size_bytes = model_info
            .split
            .as_ref()
            .map(|s| s.total_shard_size)
            .unwrap_or(model_info.file_size);
        let arch_hint = to_arch_hint(&model_info.arch);
        let fit = evaluate_fit(
            model_size_bytes,
            &DiscoveryHardware {
                total_ram_mb: hw.ram,
                available_ram_mb: live_avail_ram,
                commit_free_mb: live_commit_free,
                total_vram_mb: if engine.device.as_deref() == Some("cpu") {
                    0.0
                } else {
                    hw.vram
                },
                free_vram_mb: if engine.device.as_deref() == Some("cpu") {
                    0.0
                } else {
                    hw.free_vram
                },
                is_unified_memory: hw.is_unified_memory,
            },
            Some(&arch_hint),
            engine
                .optimization_mode
                .unwrap_or(OptimizationMode::Balanced),
        );
        let target_context = resolve_context(requested_context.map(|c| c as f64), fit.context)
            .map_err(|e| LocalModelError::InvalidGguf(e.to_string()))?;
        let emit = |text: &str| {
            if let Some(cb) = on_progress {
                cb(text);
            }
        };

        // Optional pluggable Strata engine path (auto-falls back to llama.cpp on failure).
        let strata_info = discover_strata_runtime(&self.data_dir);
        let existing_pack = inspect_strata_pack(&self.data_dir, model_path);
        let preferred_strata = match engine.preferred_engine {
            crate::runtime::catalog::PreferredEngine::Auto => {
                crate::runtime::strata::PreferredInferenceEngine::Auto
            }
            crate::runtime::catalog::PreferredEngine::LlamaCpp => {
                crate::runtime::strata::PreferredInferenceEngine::Llamacpp
            }
            crate::runtime::catalog::PreferredEngine::Strata => {
                crate::runtime::strata::PreferredInferenceEngine::Strata
            }
        };
        let opt_mode = engine
            .optimization_mode
            .unwrap_or(OptimizationMode::Balanced);
        let selection = select_inference_engine(&crate::runtime::strata::StrataSelectionInput {
            preferred_engine: Some(preferred_strata),
            explicit_server_path: engine.server_path.as_deref(),
            strata_installed: strata_info.installed,
            has_prepared_pack: existing_pack.ready,
            arch: Some(&model_info.arch),
            total_vram_mb: hw.vram,
            free_vram_mb: hw.free_vram,
            total_ram_mb: hw.ram,
            available_ram_mb: live_avail_ram,
            commit_free_mb: live_commit_free,
            expert_complement_mb: None,
            optimization_mode: Some(opt_mode),
        });

        if selection.engine == InferenceEngineId::Strata && strata_info.can_serve_open_ai {
            for w in &selection.warnings {
                emit(w);
            }
            let strata_result = async {
                let pack = if existing_pack.ready {
                    existing_pack
                } else {
                    if !strata_info.can_prepare_pack {
                        return Err(
                            "Strata pack preparation scripts are not installed.".to_string()
                        );
                    }
                    prepare_strata_pack(
                        &strata_info,
                        &self.data_dir,
                        model_path,
                        model_info.arch.block_count.unwrap_or(40).clamp(1, 40) as u16,
                        model_info.arch.expert_count.unwrap_or(256) as u16,
                        cancel,
                        on_progress,
                    )
                    .await
                    .map_err(|e| e.to_string())?
                };
                let expert_complement_mb = model_info
                    .arch
                    .layout
                    .as_ref()
                    .filter(|l| l.experts > 0)
                    .map(|l| {
                        (l.experts as f64 / 1_048_576.0 - (hw.free_vram - 2200.0).max(0.0))
                            .max(0.0)
                            .round()
                    });
                let kv_mode = map_kv_type_to_strata_kv_mode(
                    engine.cache_type_k.map(|k| kv_type_label(Some(k))),
                );
                let strata_args =
                    build_strata_args(&crate::runtime::strata::StrataLaunchConfigInput {
                        pack_dir: pack.pack_dir.clone(),
                        trunk_path: pack.trunk_path.clone(),
                        ple_path: pack.ple_path.clone(),
                        profile_path: Some(pack.profile_path.clone()),
                        context_size: target_context,
                        kv_mode: Some(kv_mode),
                        optimization_mode: Some(opt_mode),
                        has_display_on_gpu: Some(true),
                        gpu_name: Some(hw.gpu.clone()),
                        commit_free_mb: live_commit_free,
                        available_ram_mb: Some(live_avail_ram),
                        expert_complement_mb,
                        ..Default::default()
                    });
                let strata_env = build_strata_env(None, Some(&hw.gpu));
                let load_start = Instant::now();
                let proc = StrataServerProcess::new();
                let started = proc
                    .start(crate::runtime::strata::StrataStartOptions {
                        runtime: &strata_info,
                        pack: &pack,
                        model_alias: &model_alias,
                        args: &strata_args,
                        env: Some(&strata_env),
                        arch: model_info.arch.architecture.as_deref(),
                        timeout: None,
                        cancel,
                        on_progress,
                    })
                    .await
                    .map_err(|e| e.to_string())?;
                let load_ms = load_start.elapsed().as_millis() as u64;
                let thinking_caps = probe_thinking_caps(&self.client, &started.api_base).await;
                let info = ActiveModelInfo {
                    engine: Some(InferenceEngineId::Strata),
                    path: model_path.to_string(),
                    name: name.clone(),
                    backend: "cuda".to_string(),
                    context: target_context,
                    requested_context,
                    mmproj: None,
                    vision: false,
                    thinking_caps,
                    engine_key: engine.key.clone(),
                    kv_cache: kv_mode.as_str().to_string(),
                    auto_kv: engine.cache_type_k.is_none(),
                    n_gpu_layers: Some(model_info.arch.block_count.unwrap_or(40) as usize),
                    cpu_moe_layers: None,
                    batch_size: None,
                    ubatch_size: None,
                    threads: Some(hw.threads),
                    flash_attn: None,
                    server_path: strata_info.exe_path.clone(),
                    strategy: Some(OffloadStrategy::MoeHybrid),
                    optimization_mode: Some(opt_mode),
                    memory_estimate: None,
                    hardware_fingerprint: Some(hw.fingerprint.clone()),
                    restored_from_last_good: None,
                    recovery_attempts: Some(1),
                };
                {
                    // Enforce `active` -> `active_strata` lock order matching `active_model()`.
                    let mut a_guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
                    let mut s_guard = self.active_strata.lock().unwrap_or_else(|e| e.into_inner());
                    *s_guard = Some(Arc::new(proc));
                    *a_guard = Some(info);
                }
                let _ = record_metric(
                    &self.data_dir,
                    InferenceMetricInput {
                        model_id: model_path.to_string(),
                        model_name: name.clone(),
                        quant: model_info.arch.file_type.map(|ft| ft.to_string()),
                        optimization_mode: Some(opt_mode),
                        context_size: target_context as u64,
                        gpu_layers: None,
                        kv_cache: Some(kv_mode.as_str().to_string()),
                        backend: Some("strata".to_string()),
                        load_ms: Some(load_ms as f64),
                        peak_ram_mb: Some((hw.ram - live_avail_ram).max(0.0).round()),
                        peak_vram_mb: Some((hw.vram - hw.free_vram).max(0.0).round()),
                        hardware_fingerprint: Some(hw.fingerprint.clone()),
                        ..Default::default()
                    },
                    crate::desktop_store::metrics::DEFAULT_MAX_METRICS,
                );
                Ok(target_context)
            }
            .await;

            match strata_result {
                Ok(ctx) => return Ok(ctx),
                Err(detail) => {
                    self.stop_local().await;
                    if cancel.is_cancelled() {
                        return Err(LocalModelError::Aborted);
                    }
                    emit(&format!(
                        "Strata failed to start ({detail}). Falling back to llama.cpp…"
                    ));
                }
            }
        }

        // Standard llama.cpp activation path with recovery ladder.
        let device_choice = engine.device.as_deref();
        let mut backends = Vec::new();
        if device_choice == Some("cpu") {
            backends.push("cpu".to_string());
        } else if let Some(dev) = device_choice.filter(|&d| d != "auto") {
            backends.push(dev.to_string());
            backends.push("cpu".to_string());
        } else if let Some(ref primary) = hw.device {
            backends.push(primary.clone());
            for d in &hw.devices {
                if &d.id != primary && is_dedicated_name(&d.name) {
                    backends.push(d.id.clone());
                }
            }
            backends.push("cpu".to_string());
        } else {
            backends.push("cpu".to_string());
        }

        let ple_table = find_standalone_ple_table(model_path);
        let binary_mtime_ms = fs::metadata(&preferred_binary)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64);
        let config_key = serde_json::json!([
            "tune3",
            engine.key,
            preferred_binary,
            binary_mtime_ms,
            mmproj_str,
            mmproj_size_bytes,
            ple_table.as_ref().map(|t| &t.path),
            ple_table.as_ref().map(|t| t.size_bytes),
            model_info.split.as_ref().map(|s| &s.shard_sizes),
            requested_context
                .map(|c| c.to_string())
                .unwrap_or_else(|| "auto".to_string()),
        ])
        .to_string();

        let last_known_good = load_working_config(
            &self.data_dir,
            model_path,
            &hw.fingerprint,
            ExpectedWorkingConfig {
                model_size: model_stat.len(),
                model_mtime_ms,
                engine_key: &config_key,
            },
        );

        let ladder = build_recovery_ladder(&crate::runtime::autotune::BuildRecoveryLadderInput {
            backends: backends.clone(),
            detected_device: hw.device.clone(),
            detected_devices: hw
                .devices
                .iter()
                .map(|d| crate::runtime::autotune::HardwareDeviceInfo {
                    id: d.id.clone(),
                    name: d.name.clone(),
                    total_mb: d.total_mb as f64,
                    free_mb: d.free_mb as f64,
                    server_path: d.server_path.clone(),
                })
                .collect::<Vec<_>>(),
            detected_free_vram: hw.free_vram,
            detected_total_vram: hw.vram,
            total_ram_mb: hw.ram,
            available_ram_mb: live_avail_ram,
            commit_free_mb: live_commit_free,
            is_unified_memory: hw.is_unified_memory,
            logical_cores: hw.threads,
            target_context,
            requested_context,
            model_size_bytes,
            mmproj_size_bytes,
            arch: Some(arch_hint),
            engine: &engine,
            last_known_good: last_known_good.as_ref(),
            capabilities: Some(&capabilities),
        });

        let has_extra_fa =
            crate::runtime::autotune::has_flag(&engine.extra_args, &["-fa", "--flash-attn"]);
        let mut disable_fa = false;
        let mut last_error: Option<String> = None;

        for (i, step) in ladder.iter().enumerate() {
            let use_fa = if disable_fa && !has_extra_fa {
                false
            } else {
                step.flash_attn
            };
            let step_server = engine
                .server_path
                .clone()
                .or_else(|| step.server_path.clone())
                .unwrap_or_else(|| preferred_binary.clone());
            let step_caps = if step_server == preferred_binary {
                capabilities.clone()
            } else {
                probe_server_capabilities(&step_server).await
            };
            let mut merged_extra = merge_runtime_extra_args(
                &engine.extra_args,
                &crate::runtime::autotune::RuntimeExtraArgOptions {
                    batch_size: step.batch_size,
                    ubatch_size: step.ubatch_size,
                    flash_attn: use_fa,
                    cpu_moe_layers: step.cpu_moe_layers,
                    cache_reuse: step.cache_reuse,
                    lazy_mode: step.lazy_mode,
                    load_mode: step.load_mode,
                    no_repack: step.no_repack,
                    cache_ram: step.cache_ram,
                    fit_off: step.fit_off,
                    spec_type: step.spec_type,
                    spec_draft_max: step.spec_draft_max,
                    tensor_overrides: step.tensor_overrides.clone(),
                },
                &crate::runtime::autotune::RuntimeExtraArgFlags {
                    has_extra_batch: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["-b", "--batch-size"],
                    ),
                    has_extra_ubatch: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["-ub", "--ubatch-size"],
                    ),
                    has_extra_flash_attn: has_extra_fa,
                    has_extra_cpu_moe: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["--n-cpu-moe"],
                    ),
                    has_extra_cache_reuse: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["--cache-reuse"],
                    ),
                    has_extra_lazy_mode: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["-lzm", "--lazy-mode"],
                    ),
                    has_extra_load_mode: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["-lm", "--load-mode"],
                    ),
                    has_extra_no_repack: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["--no-repack", "-nr", "--repack"],
                    ),
                    has_extra_cache_ram: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["--cache-ram", "-cram"],
                    ),
                    has_extra_fit: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["--fit", "-fit"],
                    ),
                    has_extra_spec_type: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["--spec-type"],
                    ),
                    has_extra_spec_draft_max: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["--spec-draft-n-max"],
                    ),
                    has_extra_override_tensor: crate::runtime::autotune::has_flag(
                        &engine.extra_args,
                        &["-ot", "--override-tensor"],
                    ),
                },
                Some(&step_caps),
            );
            let ple_args = build_ple_args(
                ple_table.as_ref().map(|t| t.path.as_str()),
                Some(&merged_extra),
                step_caps.ple.unwrap_or(false),
            );
            merged_extra.extend(ple_args);

            let resolved_cfg = crate::runtime::profiles::resolve_profile_config(
                crate::runtime::profiles::InferenceProfileName::Balanced,
                Some(&LlamaRuntimeOverrides {
                    managed: Some(true),
                    server_path: Some(step_server.clone()),
                    model_path: Some(model_path.to_string()),
                    model_alias: Some(model_alias.clone()),
                    port: Some(8081),
                    host: Some("127.0.0.1".to_string()),
                    auto_port: Some(true),
                    device: Some(step.backend.clone()),
                    n_gpu_layers: Some(if step.backend == "cpu" {
                        0
                    } else {
                        step.n_gpu_layers as u32
                    }),
                    threads: Some(step.threads as u32),
                    cache_type_k: Some(map_catalog_kv_to_profile(step.cache_type_k)),
                    cache_type_v: Some(map_catalog_kv_to_profile(step.cache_type_v)),
                    extra_args: Some(merged_extra),
                    context_size: Some(step.context_size as u64),
                    flash_attention: Some(use_fa),
                    mmproj_path: mmproj_str.clone(),
                    reasoning: Some(if engine.reasoning_budget == 0 {
                        ReasoningMode::Off
                    } else {
                        ReasoningMode::Auto
                    }),
                    reasoning_budget: Some(engine.reasoning_budget),
                    ..Default::default()
                }),
            );
            self.runtime.set_config(resolved_cfg);

            let load_start = Instant::now();
            match self.runtime.ensure_ready(on_progress, cancel).await {
                Ok(_) => {
                    let load_ms = load_start.elapsed().as_millis() as u64;
                    let thinking_caps =
                        probe_thinking_caps(&self.client, &self.runtime.get_api_base()).await;
                    let actual_ctx = self.runtime.get_config().context_size as usize;
                    let kv_cache = if step.cache_type_k == step.cache_type_v {
                        kv_type_label(step.cache_type_k).to_string()
                    } else {
                        format!(
                            "{}/{}",
                            kv_type_label(step.cache_type_k),
                            kv_type_label(step.cache_type_v)
                        )
                    };
                    let now_ms = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);
                    let opt_preset = crate::desktop_store::memory::preset_for_mode(opt_mode);
                    let has_explicit_kv = engine.cache_type_k.is_some()
                        || engine.cache_type_v.is_some()
                        || crate::runtime::autotune::has_flag(
                            &engine.extra_args,
                            &["--cache-type-k", "-ctk", "--cache-type-v", "-ctv"],
                        );
                    let is_auto_q4_kv = step.auto_kv
                        && (step.cache_type_k == Some(crate::runtime::catalog::KvType::Q4_0)
                            || step.cache_type_v == Some(crate::runtime::catalog::KvType::Q4_0))
                        && !has_explicit_kv
                        && !opt_preset.prefer_quantized_kv;
                    let is_reduced_context =
                        requested_context.is_none() && actual_ctx < target_context;
                    let _ = save_working_config(
                        &self.data_dir,
                        &WorkingConfig {
                            model_path: model_path.to_string(),
                            model_size: model_stat.len(),
                            model_mtime_ms,
                            engine_key: config_key.clone(),
                            hardware_fingerprint: hw.fingerprint.clone(),
                            backend: step.backend.clone(),
                            n_gpu_layers: if step.backend == "cpu" {
                                0
                            } else {
                                step.n_gpu_layers
                            },
                            cpu_moe_layers: step.cpu_moe_layers,
                            context: actual_ctx,
                            cache_type_k: step.cache_type_k,
                            cache_type_v: step.cache_type_v,
                            batch_size: Some(step.batch_size),
                            ubatch_size: Some(step.ubatch_size),
                            threads: Some(step.threads),
                            flash_attn: Some(use_fa),
                            flash_attn_mode: engine.flash_attn,
                            cache_reuse: step.cache_reuse,
                            lazy_mode: step.lazy_mode,
                            load_mode: step.load_mode,
                            no_repack: step.no_repack,
                            cache_ram: step.cache_ram,
                            fit_off: step.fit_off,
                            server_path: Some(step_server.clone()),
                            strategy: Some(step.strategy),
                            optimization_mode: Some(opt_mode),
                            auto_kv: Some(step.auto_kv),
                            degraded: Some(
                                matches!(
                                    step.source,
                                    crate::runtime::autotune::RecoverySource::KvFallback
                                        | crate::runtime::autotune::RecoverySource::PartialOffload
                                        | crate::runtime::autotune::RecoverySource::ContextFallback
                                        | crate::runtime::autotune::RecoverySource::CpuFallback
                                ) || matches!(
                                    step.strategy,
                                    crate::desktop_store::memory::OffloadStrategy::PartialGpu
                                        | crate::desktop_store::memory::OffloadStrategy::CpuOnly
                                ) || (step.strategy
                                    == crate::desktop_store::memory::OffloadStrategy::MoeHybrid
                                    && model_info.arch.block_count.unwrap_or(0) > 0
                                    && step.cpu_moe_layers.is_some_and(|n| {
                                        n >= model_info.arch.block_count.unwrap_or(0) as usize
                                    }))
                                    || is_auto_q4_kv
                                    || is_reduced_context,
                            ),
                            verified_at: now_ms,
                            last_load_ms: Some(load_ms),
                            last_error: None,
                        },
                    );
                    let active_info = ActiveModelInfo {
                        engine: Some(InferenceEngineId::Llamacpp),
                        path: model_path.to_string(),
                        name: name.clone(),
                        backend: step.backend.clone(),
                        context: actual_ctx,
                        requested_context,
                        mmproj: mmproj_str.clone(),
                        vision: mmproj_str.is_some(),
                        thinking_caps,
                        engine_key: engine.key.clone(),
                        kv_cache: kv_cache.clone(),
                        auto_kv: step.auto_kv,
                        n_gpu_layers: Some(if step.backend == "cpu" {
                            0
                        } else {
                            step.n_gpu_layers
                        }),
                        cpu_moe_layers: step.cpu_moe_layers,
                        batch_size: Some(step.batch_size),
                        ubatch_size: Some(step.ubatch_size),
                        threads: Some(step.threads),
                        flash_attn: Some(use_fa),
                        server_path: Some(step_server),
                        strategy: Some(step.strategy),
                        optimization_mode: Some(opt_mode),
                        memory_estimate: Some(step.estimate.clone()),
                        hardware_fingerprint: Some(hw.fingerprint.clone()),
                        restored_from_last_good: Some(
                            step.source == crate::runtime::autotune::RecoverySource::LastGood,
                        ),
                        recovery_attempts: Some(i + 1),
                    };
                    {
                        let mut a_guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
                        *a_guard = Some(active_info);
                    }
                    let _ = record_metric(
                        &self.data_dir,
                        InferenceMetricInput {
                            model_id: model_path.to_string(),
                            model_name: name.clone(),
                            quant: model_info.arch.file_type.map(|ft| ft.to_string()),
                            optimization_mode: Some(opt_mode),
                            context_size: actual_ctx as u64,
                            gpu_layers: Some(if step.backend == "cpu" {
                                0.0
                            } else {
                                step.n_gpu_layers as f64
                            }),
                            kv_cache: Some(kv_cache),
                            backend: Some(step.backend.clone()),
                            load_ms: Some(load_ms as f64),
                            peak_ram_mb: Some((hw.ram - live_avail_ram).max(0.0).round()),
                            peak_vram_mb: Some(if step.backend == "cpu" {
                                0.0
                            } else {
                                (hw.vram - hw.free_vram).max(0.0).round()
                            }),
                            hardware_fingerprint: Some(hw.fingerprint.clone()),
                            ..Default::default()
                        },
                        crate::desktop_store::metrics::DEFAULT_MAX_METRICS,
                    );
                    return Ok(actual_ctx);
                }
                Err(err) => {
                    let msg = err.to_string();
                    self.stop_local().await;
                    if cancel.is_cancelled() {
                        return Err(LocalModelError::Aborted);
                    }
                    let kind = classify_load_error(&msg, false);
                    let has_alternate_server = kind == LoadFailureKind::InvalidBinary
                        && engine.server_path.is_none()
                        && ladder.iter().skip(i + 1).any(|next| {
                            next.server_path
                                .as_deref()
                                .is_some_and(|p| p != step_server.as_str())
                        });
                    if matches!(
                        kind,
                        LoadFailureKind::MissingFile | LoadFailureKind::Aborted
                    ) || (kind == LoadFailureKind::InvalidBinary && !has_alternate_server)
                    {
                        return Err(LocalModelError::ActivationFailed(msg));
                    }
                    if kind == LoadFailureKind::FlashAttn && !has_extra_fa {
                        disable_fa = true;
                    }
                    last_error = Some(msg);
                    if let Some(next) = ladder.get(i + 1) {
                        emit(&format!(
                            "Retrying with {} after failure on {}…",
                            next.label, step.label
                        ));
                    }
                }
            }
        }

        Err(LocalModelError::ActivationFailed(
            last_error.unwrap_or_else(|| "Unable to load this GGUF.".to_string()),
        ))
    }

    pub async fn load_local(
        &self,
        request: &LocalLoadRequest,
        cancel: &CancelSignal,
        on_progress: Option<&(dyn Fn(&str) + Send + Sync)>,
    ) -> Result<usize, LocalModelError> {
        let mut target_path = request.path.clone();
        if let Some(ref model_id) = request.model_id {
            if let Some(item) = CATALOG.iter().find(|m| m.id == model_id.as_str()) {
                let quant = resolve_quant(item, request.quant_id.as_deref());
                let parts: Vec<DownloadPart> = quant.parts.iter().map(DownloadPart::from).collect();
                let downloaded = download_model_parts(
                    &self.client,
                    &self.models_dir(),
                    item,
                    &parts,
                    cancel,
                    DownloadPartsOptions {
                        base_url: None,
                        validate_gguf: true,
                        on_stats: None,
                    },
                )
                .await?;
                target_path = Some(downloaded.to_string_lossy().into_owned());
            }
        }
        let path = target_path.ok_or(LocalModelError::InvalidPath)?;
        let mmproj_ref = request.mmproj.as_ref().map(|o| o.as_deref());
        self.activate(
            &path,
            cancel,
            on_progress,
            request.context,
            mmproj_ref,
            request.engine.as_ref(),
        )
        .await
    }

    pub async fn estimate_model_load(
        &self,
        path: &Path,
        context: Option<usize>,
        mmproj: Option<Option<&Path>>,
        engine_raw: Option<&EngineConfig>,
    ) -> ModelLoadEstimate {
        let hardware = self.detect_hardware().await;
        let validation = self.inspect_model_file(path);
        let Some(mut info) = validation.info.clone().filter(|_| validation.valid) else {
            return ModelLoadEstimate {
                validation,
                estimate: None,
                hardware,
            };
        };
        let engine = normalize_engine_config(engine_raw);
        let binary = engine
            .server_path
            .clone()
            .or_else(|| hardware.runtime_path.clone())
            .unwrap_or_else(|| self.bundled_server.to_string_lossy().into_owned());
        let caps = probe_server_capabilities(&binary).await;
        account_for_table(
            &mut info.arch,
            &engine.extra_args,
            engine.server_path.as_deref(),
            Some(&caps),
        );
        let mode = engine
            .optimization_mode
            .unwrap_or(OptimizationMode::Balanced);
        let preset = resolve_optimization_preset(Some(match mode {
            OptimizationMode::Performance => "performance",
            OptimizationMode::Balanced => "balanced",
            OptimizationMode::LowMemory => "low-memory",
            OptimizationMode::BatterySaver => "battery-saver",
        }));
        let model_size_bytes = info
            .split
            .as_ref()
            .map(|s| s.total_shard_size)
            .unwrap_or(info.file_size);
        let arch_hint = to_arch_hint(&info.arch);
        let fit = evaluate_fit(
            model_size_bytes,
            &DiscoveryHardware {
                total_ram_mb: hardware.ram,
                available_ram_mb: hardware.available,
                commit_free_mb: hardware.commit_free_mb,
                total_vram_mb: hardware.vram,
                free_vram_mb: hardware.free_vram,
                is_unified_memory: hardware.is_unified_memory,
            },
            Some(&arch_hint),
            mode,
        );
        let context_size =
            resolve_context(context.map(|c| c as f64), fit.context).unwrap_or(fit.context);
        let mmproj_path = match mmproj {
            Some(None) => None,
            Some(Some(mp)) => Some(mp.to_path_buf()),
            None => find_mmproj_for_model(path),
        };
        let mmproj_size_bytes = mmproj_path
            .as_ref()
            .and_then(|mp| fs::metadata(mp).ok())
            .map(|m| m.len() as f64);
        let strict_accuracy = engine.strict_accuracy == Some(true);
        let default_kv = preset
            .default_kv
            .and_then(crate::runtime::catalog::KvType::parse)
            .map(|kv| {
                if strict_accuracy && kv == crate::runtime::catalog::KvType::Q4_0 {
                    crate::runtime::catalog::KvType::Q8_0
                } else {
                    kv
                }
            })
            .unwrap_or(crate::runtime::catalog::KvType::Q8_0);
        let kv_k = engine
            .cache_type_k
            .or_else(|| preset.prefer_quantized_kv.then_some(default_kv));
        let kv_v = engine
            .cache_type_v
            .or_else(|| preset.prefer_quantized_kv.then_some(default_kv));
        let fa = resolve_flash_attn_compatibility(
            engine
                .device
                .as_deref()
                .or(hardware.device.as_deref())
                .unwrap_or("cpu"),
            kv_k,
            kv_v,
            engine.flash_attn.or(Some(preset.flash_attn)),
        );
        let estimate = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: model_size_bytes as f64,
            context_size,
            cache_type_k: kv_k.map(|k| kv_type_label(Some(k)).to_string()),
            cache_type_v: kv_v.map(|k| kv_type_label(Some(k)).to_string()),
            batch_size: Some(engine.batch_size.unwrap_or(preset.batch_size)),
            ubatch_size: Some(engine.ubatch_size.unwrap_or(preset.ubatch_size)),
            flash_attn: Some(fa.enabled),
            mmproj_size_bytes,
            n_gpu_layers: engine.n_gpu_layers,
            cpu_moe_layers: engine.cpu_moe_layers,
            arch: Some(to_memory_arch(&info.arch)),
            hardware: HardwareBudget {
                total_ram_mb: hardware.ram,
                available_ram_mb: hardware.available,
                commit_free_mb: hardware.commit_free_mb,
                total_vram_mb: Some(hardware.vram),
                free_vram_mb: Some(hardware.free_vram),
                is_unified_memory: Some(hardware.is_unified_memory),
            },
            optimization_mode: Some(mode),
        });
        ModelLoadEstimate {
            validation,
            estimate: Some(estimate),
            hardware,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::sha256_hex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-local-test-{label}-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("mkdir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn synthetic_gguf(len: usize) -> Vec<u8> {
        let mut buf = Vec::with_capacity(len.max(24));
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        if buf.len() < len {
            buf.resize(len, 0xAB);
        }
        buf
    }

    async fn spawn_http_server(
        payload: Vec<u8>,
        props_json: &'static str,
    ) -> (u16, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let data = payload.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = match sock.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if req.contains("GET /props") {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            props_json.len(),
                            props_json
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.shutdown().await;
                        return;
                    }
                    let range_start = req.lines().find_map(|line| {
                        let lower = line.to_ascii_lowercase();
                        let rest = lower.strip_prefix("range: bytes=")?;
                        rest.split('-').next()?.trim().parse::<usize>().ok()
                    });
                    if let Some(start) = range_start.filter(|&s| s < data.len()) {
                        let slice = &data[start..];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                            slice.len(),
                            start,
                            data.len() - 1,
                            data.len()
                        );
                        let _ = sock.write_all(header.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(header.as_bytes()).await;
                        let _ = sock.write_all(&data).await;
                    }
                    let _ = sock.shutdown().await;
                });
            }
        });
        (port, handle)
    }

    #[test]
    fn parse_server_capabilities_detects_hybrid_ple_and_spec_flags() {
        let help = "\
--n-cpu-moe N
--flash-attn
--cache-type-k
--cache-type-v
--lazy-mode MODE
--load-mode MODE
--no-repack
--cache-ram N
--fit [on|off]
--cache-reuse N
--ple PATH
--spec-type none,draft-mtp,ngram-mod,ngram-simple
--spec-draft-n-max N
";
        let caps = parse_server_capabilities(help, "cuda/llama-server.exe", true);
        assert!(caps.n_cpu_moe);
        assert!(caps.flash_attn);
        assert_eq!(caps.lazy_mode, Some(true));
        assert_eq!(caps.load_mode, Some(true));
        assert_eq!(caps.no_repack, Some(true));
        assert_eq!(caps.cache_ram, Some(true));
        assert!(caps.fit);
        assert_eq!(caps.ple, Some(true));
        assert_eq!(caps.spec_type, Some(true));
        assert_eq!(caps.draft_mtp, Some(true));
        assert_eq!(caps.ngram_simple, Some(true));
        assert_eq!(caps.spec_draft_n_max, Some(true));
    }

    #[test]
    fn classify_load_error_covers_all_failure_kinds() {
        assert_eq!(classify_load_error("boom", true), LoadFailureKind::Aborted);
        assert_eq!(
            classify_load_error("request cancelled by user", false),
            LoadFailureKind::Aborted
        );
        assert_eq!(
            classify_load_error("Local model file not found at x", false),
            LoadFailureKind::MissingFile
        );
        assert_eq!(
            classify_load_error("spawn llama-server ENOENT", false),
            LoadFailureKind::InvalidBinary
        );
        assert_eq!(
            classify_load_error("CUDA_ERROR_OUT_OF_MEMORY allocating buffer", false),
            LoadFailureKind::Oom
        );
        assert_eq!(
            classify_load_error("vk::ErrorOutOfDeviceMemory", false),
            LoadFailureKind::Oom
        );
        assert_eq!(
            classify_load_error("flash attention is not supported", false),
            LoadFailureKind::FlashAttn
        );
        assert_eq!(
            classify_load_error("invalid cache-type-k value", false),
            LoadFailureKind::KvCache
        );
        assert_eq!(
            classify_load_error("something unexpected happened", false),
            LoadFailureKind::Unknown
        );
    }

    #[tokio::test]
    async fn probe_thinking_caps_reads_props_and_handles_offline() {
        let (port, srv) = spawn_http_server(
            Vec::new(),
            r#"{"chat_template_caps":{"supports_reasoning_effort":true,"reasoning_effort_levels":["low","medium","high"]},"chat_template":"<think>"}"#,
        )
        .await;
        let client = reqwest::Client::new();
        let caps = probe_thinking_caps(&client, &format!("http://127.0.0.1:{port}/v1")).await;
        assert!(caps.supported);
        assert_eq!(caps.efforts, vec!["low", "medium", "high"]);

        srv.abort();
        // Offline / unreachable returns conservative default.
        let fallback = probe_thinking_caps(&client, "http://127.0.0.1:1/v1").await;
        assert!(fallback.supported);
        assert!(fallback.efforts.is_empty());
    }

    #[tokio::test]
    async fn download_model_parts_resumes_verifies_sha256_and_gguf_before_rename() {
        let dir = TempDir::new("dl");
        let valid_payload = synthetic_gguf(128);
        let valid_sha = sha256_hex(&valid_payload);
        let (port, srv) = spawn_http_server(valid_payload.clone(), "{}").await;
        let base_url = format!("http://127.0.0.1:{port}");
        let client = reqwest::Client::new();
        let cancel = CancelSignal::new();

        let item = CatalogModel {
            id: "test-model",
            name: "Test Model",
            publisher: "Test",
            tag: Some("test"),
            repo: "org/repo",
            revision: "deadbeef",
            file: "valid.gguf",
            size: valid_payload.len() as u64,
            digest: "0000000000000000000000000000000000000000000000000000000000000000",
            default_quant: "Q4_K_M",
            quants: &[],
        };

        // 1. Corrupt SHA-256 must fail and NOT create final file.
        let bad_sha_part = [DownloadPart {
            file: "bad-sha.gguf".to_string(),
            size: valid_payload.len() as u64,
            digest: "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
            link_as: None,
        }];
        let err = download_model_parts(
            &client,
            &dir.0,
            &item,
            &bad_sha_part,
            &cancel,
            DownloadPartsOptions {
                base_url: Some(&base_url),
                validate_gguf: true,
                on_stats: None,
            },
        )
        .await
        .expect_err("bad sha256 must fail");
        assert!(matches!(err, LocalModelError::ChecksumMismatch(_)));
        assert!(!dir.0.join("bad-sha.gguf").exists());

        // 2. Resumed valid download passes SHA-256 + GGUF check and renames atomically.
        fs::write(dir.0.join("valid.gguf.part"), &valid_payload[..32]).expect("seed part");
        let phases = std::sync::Arc::new(Mutex::new(Vec::new()));
        let phases_ref = std::sync::Arc::clone(&phases);
        let good_part = [DownloadPart {
            file: "valid.gguf".to_string(),
            size: valid_payload.len() as u64,
            digest: valid_sha.clone(),
            link_as: None,
        }];
        let on_stats = move |s: DownloadStats| {
            phases_ref.lock().expect("lock").push(s.phase);
        };
        let out_path = download_model_parts(
            &client,
            &dir.0,
            &item,
            &good_part,
            &cancel,
            DownloadPartsOptions {
                base_url: Some(&base_url),
                validate_gguf: true,
                on_stats: Some(&on_stats),
            },
        )
        .await
        .expect("valid download");
        assert_eq!(out_path, dir.0.join("valid.gguf"));
        assert!(out_path.exists());
        assert!(!dir.0.join("valid.gguf.part").exists());
        let recorded = phases.lock().expect("lock").clone();
        assert!(recorded.contains(&DownloadPhase::Resuming));
        assert!(recorded.contains(&DownloadPhase::Verifying));

        srv.abort();

        // 3. Invalid GGUF header (valid SHA-256, non-GGUF bytes) must fail BEFORE rename.
        let bad_gguf_payload = b"NOT_A_GGUF_FILE_CONTENT_1234567890".to_vec();
        let bad_gguf_sha = sha256_hex(&bad_gguf_payload);
        let (port2, srv2) = spawn_http_server(bad_gguf_payload.clone(), "{}").await;
        let base_url2 = format!("http://127.0.0.1:{port2}");
        let bad_gguf_part = [DownloadPart {
            file: "not-gguf.gguf".to_string(),
            size: bad_gguf_payload.len() as u64,
            digest: bad_gguf_sha,
            link_as: None,
        }];
        let err2 = download_model_parts(
            &client,
            &dir.0,
            &item,
            &bad_gguf_part,
            &cancel,
            DownloadPartsOptions {
                base_url: Some(&base_url2),
                validate_gguf: true,
                on_stats: None,
            },
        )
        .await
        .expect_err("invalid gguf must fail");
        assert!(matches!(err2, LocalModelError::InvalidDownloadedGguf(_)));
        assert!(!dir.0.join("not-gguf.gguf").exists());
        srv2.abort();

        // 4. Cancellation stops immediately.
        let pre_cancelled = CancelSignal::new();
        pre_cancelled.cancel();
        let err3 = download_model_parts(
            &client,
            &dir.0,
            &item,
            &good_part,
            &pre_cancelled,
            DownloadPartsOptions {
                base_url: Some(&base_url),
                validate_gguf: true,
                on_stats: None,
            },
        )
        .await
        .expect_err("cancelled must fail");
        assert!(matches!(err3, LocalModelError::Aborted));
    }

    #[tokio::test]
    async fn controller_rejects_relative_mmproj_and_blocked_flags() {
        let dir = TempDir::new("ctrl");
        let ctrl = LocalModelController::new(dir.0.clone(), dir.0.join("missing.exe"));
        let cancel = CancelSignal::new();

        let rel_err = ctrl
            .activate("relative.gguf", &cancel, None, None, None, None)
            .await
            .expect_err("relative path");
        assert!(matches!(rel_err, LocalModelError::InvalidPath));

        let mmproj_path = dir.0.join("model-mmproj-f16.gguf");
        fs::write(&mmproj_path, synthetic_gguf(64)).expect("write");
        let mm_err = ctrl
            .activate(
                &mmproj_path.to_string_lossy(),
                &cancel,
                None,
                None,
                None,
                None,
            )
            .await
            .expect_err("mmproj rejected");
        assert!(matches!(mm_err, LocalModelError::MmprojNotStandalone));

        let model_path = dir.0.join("demo.gguf");
        fs::write(&model_path, synthetic_gguf(64)).expect("write");
        let blocked_err = ctrl
            .activate(
                &model_path.to_string_lossy(),
                &cancel,
                None,
                None,
                None,
                Some(&EngineConfig {
                    extra_args: Some("--host 0.0.0.0".to_string()),
                    ..Default::default()
                }),
            )
            .await
            .expect_err("blocked flag");
        assert!(matches!(blocked_err, LocalModelError::BlockedExtraArgs(_)));
    }

    #[test]
    fn discover_binaries_format_helpers_and_table_accounting() {
        let dir = TempDir::new("bins");
        let exe = if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        };
        let cuda_path = dir.0.join("runtimes").join("cuda").join(exe);
        fs::create_dir_all(cuda_path.parent().expect("parent")).expect("mkdir");
        fs::write(&cuda_path, b"bin").expect("write");

        let found = discover_runtime_binaries_with_env(&dir.0, &dir.0.join("absent.exe"), None);
        assert_eq!(
            found.cuda.as_deref(),
            Some(cuda_path.to_string_lossy().as_ref())
        );
        assert!(found.vulkan.is_none());

        assert_eq!(format_rate(0.0), "");
        assert_eq!(format_rate(2048.0), "2 KB/s");
        assert_eq!(format_rate(5.0 * 1_048_576.0), "5.0 MB/s");
        assert_eq!(format_eta(None), "");
        assert_eq!(format_eta(Some(45)), "45s left");
        assert_eq!(format_eta(Some(125)), "2m 5s left");

        let mut arch = GgufArchitectureInfo {
            layout: Some(crate::runtime::tensors::TensorLayout {
                groups: BTreeMap::from([("ngram".to_string(), 5_000_000_000u64)]),
                ..Default::default()
            }),
            ..Default::default()
        };
        account_for_table(&mut arch, &[], None, None);
        assert_eq!(arch.eager_table, Some(false));
        account_for_table(&mut arch, &["--no-mmap".to_string()], None, None);
        assert_eq!(arch.eager_table, Some(true));
    }

    #[test]
    fn local_controller_shares_singleton_llama_runtime_with_factory() {
        struct PortRestore {
            rt: Arc<LlamaCppRuntime>,
            orig: u16,
        }
        impl Drop for PortRestore {
            fn drop(&mut self) {
                self.rt.update_config(|c| c.port = self.orig);
            }
        }

        let dir = TempDir::new("shared-rt");
        let ctrl = LocalModelController::new(dir.0.clone(), dir.0.join("missing.exe"));
        let from_factory = crate::providers::factory::get_shared_llama_runtime(None);
        let from_manager = crate::runtime::manager::get_shared_llama_runtime(None);
        assert!(Arc::ptr_eq(&ctrl.shared_runtime(), &from_factory));
        assert!(Arc::ptr_eq(&ctrl.shared_runtime(), &from_manager));

        let orig_port = ctrl.shared_runtime().get_config().port;
        let _restore = PortRestore {
            rt: ctrl.shared_runtime(),
            orig: orig_port,
        };
        ctrl.shared_runtime().update_config(|c| c.port = 18082);
        assert_eq!(from_factory.get_api_base(), "http://127.0.0.1:18082/v1");
    }

    #[test]
    fn account_for_table_handles_two_token_flags_and_lazy_mode_false_on_default_binary() {
        let mut arch = GgufArchitectureInfo {
            layout: Some(crate::runtime::tensors::TensorLayout {
                groups: BTreeMap::from([("ngram".to_string(), 5_000_000_000u64)]),
                ..Default::default()
            }),
            ..Default::default()
        };

        // Explicit lazy_mode == Some(false) must mark eager even when server_path is None.
        let caps = ServerCapabilities {
            lazy_mode: Some(false),
            ..Default::default()
        };
        account_for_table(&mut arch, &[], None, Some(&caps));
        assert_eq!(arch.eager_table, Some(true));

        // Two-token forms: -lzm off and --load-mode read.
        account_for_table(
            &mut arch,
            &["-lzm".to_string(), "off".to_string()],
            None,
            None,
        );
        assert_eq!(arch.eager_table, Some(true));

        account_for_table(
            &mut arch,
            &["--load-mode".to_string(), "read".to_string()],
            None,
            None,
        );
        assert_eq!(arch.eager_table, Some(true));

        account_for_table(
            &mut arch,
            &["--load-mode".to_string(), "mmap".to_string()],
            None,
            None,
        );
        assert_eq!(arch.eager_table, Some(false));

        // Uppercase equals forms must also mark eager.
        account_for_table(&mut arch, &["-LM=read".to_string()], None, None);
        assert_eq!(arch.eager_table, Some(true));
        account_for_table(&mut arch, &["--LOAD-MODE=read".to_string()], None, None);
        assert_eq!(arch.eager_table, Some(true));
    }

    #[test]
    fn server_exited_does_not_falsely_clear_strata_without_running_llamacpp() {
        let dir = TempDir::new("strata-exited");
        let ctrl = LocalModelController::new(dir.0.clone(), dir.0.join("missing.exe"));
        // Seed an active Strata entry with no live StrataServerProcess -> must clear and return true.
        *ctrl.active.lock().unwrap_or_else(|e| e.into_inner()) = Some(ActiveModelInfo {
            engine: Some(InferenceEngineId::Strata),
            path: "C:\\model.gguf".to_string(),
            name: "test".to_string(),
            backend: "cuda".to_string(),
            context: 8192,
            requested_context: None,
            mmproj: None,
            vision: false,
            thinking_caps: ThinkingCaps::default(),
            engine_key: String::new(),
            kv_cache: "f16".to_string(),
            auto_kv: true,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            batch_size: None,
            ubatch_size: None,
            threads: None,
            flash_attn: None,
            server_path: None,
            strategy: None,
            optimization_mode: None,
            memory_estimate: None,
            hardware_fingerprint: None,
            restored_from_last_good: None,
            recovery_attempts: None,
        });
        assert!(ctrl.server_exited());
        assert!(ctrl.active_model().is_none());
    }
}

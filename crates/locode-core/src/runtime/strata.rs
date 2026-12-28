//! Strata MoE expert-caching runtime discovery, RAM/commit gate, Turing `sm_75`
//! env auto-config, pack preparation, and managed `serve/server.py` lifecycle.
//!
//! Faithful port of `desktop/strata.ts` (`FP-D19`).

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};

use crate::desktop_store::memory::OptimizationMode;
use crate::runtime::gguf::GgufArchitectureInfo;
use crate::runtime::job::{assign_tokio_kill_on_close, JobObject};
use crate::runtime::manager::CancelSignal;

const PACK_PREP_TIMEOUT: Duration = Duration::from_secs(600);
const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(120);
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(400);
const STDERR_TAIL_MAX_CHARS: usize = 2048;

/// Supported local inference backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InferenceEngineId {
    Llamacpp,
    Strata,
}

/// User preference for engine selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PreferredInferenceEngine {
    Auto,
    Llamacpp,
    Strata,
}

/// KV cache precision modes accepted by Strata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StrataKvMode {
    Fp16,
    Int8,
    Fp8,
    K8v4,
    #[serde(rename = "q4_0")]
    Q4_0,
}

impl StrataKvMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
            Self::K8v4 => "k8v4",
            Self::Q4_0 => "q4_0",
        }
    }
}

/// Discovered Strata runtime installation layout.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataRuntimeInfo {
    pub installed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exe_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub python_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_script: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pack_script: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serve_script: Option<String>,
    pub can_prepare_pack: bool,
    pub can_serve_open_ai: bool,
}

/// Resolved filesystem paths for a model's Strata pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataPackPaths {
    pub dir: String,
    pub pack_dir: String,
    pub trunk_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ple_path: Option<String>,
    pub profile_path: String,
    pub ready: bool,
}

/// Inputs to the benchmark-grounded engine selector.
#[derive(Debug, Clone, Default)]
pub struct StrataSelectionInput<'a> {
    pub preferred_engine: Option<PreferredInferenceEngine>,
    pub explicit_server_path: Option<&'a str>,
    pub strata_installed: bool,
    pub has_prepared_pack: bool,
    pub arch: Option<&'a GgufArchitectureInfo>,
    pub total_vram_mb: f64,
    pub free_vram_mb: f64,
    pub total_ram_mb: f64,
    pub available_ram_mb: f64,
    pub commit_free_mb: Option<f64>,
    pub expert_complement_mb: Option<f64>,
    pub optimization_mode: Option<OptimizationMode>,
}

/// Decision emitted by [`select_inference_engine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataSelectionResult {
    pub engine: InferenceEngineId,
    pub reason: String,
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requires_pack_preparation: Option<bool>,
}

/// Arguments for [`build_strata_args`].
#[derive(Debug, Clone, Default)]
pub struct StrataLaunchConfigInput {
    pub pack_dir: String,
    pub trunk_path: String,
    pub ple_path: Option<String>,
    pub profile_path: Option<String>,
    pub context_size: usize,
    pub kv_mode: Option<StrataKvMode>,
    pub optimization_mode: Option<OptimizationMode>,
    pub has_display_on_gpu: Option<bool>,
    pub compute_cap: Option<String>,
    pub gpu_name: Option<String>,
    pub commit_free_mb: Option<f64>,
    pub available_ram_mb: Option<f64>,
    pub expert_complement_mb: Option<f64>,
    pub spec: Option<u32>,
    pub kv_grow: Option<bool>,
    pub gpu_index: Option<i32>,
}

/// Errors produced by Strata runtime operations.
#[derive(Debug, Error)]
pub enum StrataError {
    #[error("Operation aborted")]
    Aborted,
    #[error("Strata pack preparation tools are not installed.")]
    PackToolsMissing,
    #[error("Strata pack preparation did not produce native_experts.txt.")]
    PackIncomplete,
    #[error("Strata engine executable path is missing.")]
    MissingExecutable,
    #[error("Strata OpenAI server runtime (python + serve/server.py + strata.exe) is incomplete.")]
    IncompleteRuntime,
    #[error("Strata pack is not prepared for this model.")]
    PackNotReady,
    #[error("Strata command failed (code {code:?}): {detail}")]
    CommandFailed { code: Option<i32>, detail: String },
    #[error("Strata server exited early (code {code:?}): {stderr}")]
    ExitedEarly { code: Option<i32>, stderr: String },
    #[error("Strata server timed out waiting for /health after {seconds}s.")]
    StartTimeout { seconds: u64 },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

fn default_vram_reserve_mib(mode: OptimizationMode) -> u32 {
    match mode {
        OptimizationMode::Performance => 256,
        OptimizationMode::Balanced => 512,
        OptimizationMode::LowMemory | OptimizationMode::BatterySaver => 768,
    }
}

fn default_ram_keep_gib(mode: OptimizationMode) -> u32 {
    match mode {
        OptimizationMode::Performance => 2,
        OptimizationMode::Balanced => 4,
        OptimizationMode::LowMemory => 6,
        OptimizationMode::BatterySaver => 5,
    }
}

fn is_file(path: Option<&Path>) -> bool {
    path.and_then(|p| fs::metadata(p).ok())
        .is_some_and(|m| m.is_file())
}

fn is_dir(path: Option<&Path>) -> bool {
    path.and_then(|p| fs::metadata(p).ok())
        .is_some_and(|m| m.is_dir())
}

/// Discovers an installed Strata runtime without hardcoding personal user paths.
/// Supports `LOCODE_STRATA_SERVER`, `<data_dir>/runtimes/strata`, and `<data_dir>/strata-bench`.
pub fn discover_strata_runtime(data_dir: &Path) -> StrataRuntimeInfo {
    let env_server = std::env::var("LOCODE_STRATA_SERVER").ok();
    let env_control = std::env::var("LOCODE_STRATA_CONTROL").ok();
    discover_strata_runtime_with_env(data_dir, env_server.as_deref(), env_control.as_deref())
}

/// Injectable variant of [`discover_strata_runtime`] for deterministic unit tests.
pub fn discover_strata_runtime_with_env(
    data_dir: &Path,
    env_server: Option<&str>,
    env_control: Option<&str>,
) -> StrataRuntimeInfo {
    let exe = if cfg!(windows) {
        "strata.exe"
    } else {
        "strata"
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(s) = env_server.filter(|s| !s.trim().is_empty()) {
        candidates.push(PathBuf::from(s));
    }
    candidates.push(
        data_dir
            .join("runtimes")
            .join("strata")
            .join("engine")
            .join(exe),
    );
    candidates.push(data_dir.join("runtimes").join("strata").join(exe));
    candidates.push(data_dir.join("strata-bench").join("engine").join(exe));

    let Some(exe_path) = candidates.into_iter().find(|p| is_file(Some(p.as_path()))) else {
        return StrataRuntimeInfo::default();
    };

    let root_dir = exe_path
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf);
    let mut control_candidates: Vec<PathBuf> = Vec::new();
    if let Some(c) = env_control.filter(|s| !s.trim().is_empty()) {
        control_candidates.push(PathBuf::from(c));
    }
    control_candidates.push(data_dir.join("runtimes").join("strata").join("control"));
    if let Some(ref root) = root_dir {
        control_candidates.push(root.join("control"));
    }
    control_candidates.push(data_dir.join("strata-bench").join("control"));

    let control_dir = control_candidates
        .into_iter()
        .find(|p| is_dir(Some(p.as_path())));

    let py_rel = if cfg!(windows) {
        PathBuf::from("python").join("python.exe")
    } else {
        PathBuf::from("python").join("bin").join("python3")
    };
    let python_path = control_dir
        .as_ref()
        .map(|c| c.join(&py_rel))
        .filter(|p| is_file(Some(p.as_path())));
    let split_script = control_dir
        .as_ref()
        .map(|c| c.join("tools").join("qwen4_split_gguf.py"))
        .filter(|p| is_file(Some(p.as_path())));
    let pack_script = control_dir
        .as_ref()
        .map(|c| c.join("tools").join("iq_pack.py"))
        .filter(|p| is_file(Some(p.as_path())));
    let serve_script = control_dir
        .as_ref()
        .map(|c| c.join("serve").join("server.py"))
        .filter(|p| is_file(Some(p.as_path())));

    let can_prepare_pack = split_script.is_some() && pack_script.is_some() && python_path.is_some();
    let can_serve_open_ai = serve_script.is_some() && python_path.is_some();

    StrataRuntimeInfo {
        installed: true,
        exe_path: Some(exe_path.to_string_lossy().into_owned()),
        control_dir: control_dir.map(|p| p.to_string_lossy().into_owned()),
        python_path: python_path.map(|p| p.to_string_lossy().into_owned()),
        split_script: split_script.map(|p| p.to_string_lossy().into_owned()),
        pack_script: pack_script.map(|p| p.to_string_lossy().into_owned()),
        serve_script: serve_script.map(|p| p.to_string_lossy().into_owned()),
        can_prepare_pack,
        can_serve_open_ai,
    }
}

/// Returns `true` when `arch` is a Qwen4 MoE model supported by Strata.
pub fn is_strata_supported_architecture(arch: Option<&GgufArchitectureInfo>) -> bool {
    let Some(a) = arch else {
        return false;
    };
    let name = a.architecture.as_deref().unwrap_or("").to_ascii_lowercase();
    let is_moe = a.is_moe.unwrap_or(false)
        || a.expert_count.unwrap_or(0) > 1
        || a.layout.as_ref().is_some_and(|l| l.experts > 0);
    is_moe && name.starts_with("qwen4")
}

/// Resolves the sibling shard holding `per_layer_token_embd.weight` for split Qwen4 GGUFs.
pub fn resolve_ple_shard_path(model_path: &str) -> Option<String> {
    let lower = model_path.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let stem = &model_path[..model_path.len() - 5];
    // Expect suffix -DDDDD-of-DDDDD (17 bytes).
    if stem.len() < 16 {
        return None;
    }
    let bytes = stem.as_bytes();
    let of_pos = stem.len() - 9;
    if &bytes[of_pos..of_pos + 4] != b"-of-" {
        return None;
    }
    let total_str = &stem[of_pos + 4..];
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if of_pos < 6 || bytes[of_pos - 6] != b'-' {
        return None;
    }
    let idx_str = &stem[of_pos - 5..of_pos];
    if !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total: u32 = total_str.parse().ok()?;
    if total < 2 {
        return None;
    }
    let prefix = &stem[..of_pos - 6];
    Some(format!("{prefix}-00002-of-{total:05}.gguf"))
}

fn sanitize_pack_stem(model_path: &str) -> String {
    let base = Path::new(model_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(model_path);
    let mut stem = base;
    if stem.len() >= 5 && stem[stem.len() - 5..].eq_ignore_ascii_case(".gguf") {
        stem = &stem[..stem.len() - 5];
    }
    if stem.len() >= 15 {
        let tail = &stem[stem.len() - 15..];
        let b = tail.as_bytes();
        if b[0] == b'-'
            && b[1..6].iter().all(u8::is_ascii_digit)
            && &b[6..10] == b"-of-"
            && b[10..15].iter().all(u8::is_ascii_digit)
        {
            stem = &stem[..stem.len() - 15];
        }
    }
    let mut safe = String::with_capacity(stem.len().min(80));
    let mut last_underscore = false;
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            safe.push(ch);
            last_underscore = false;
        } else if !last_underscore {
            safe.push('_');
            last_underscore = true;
        }
    }
    safe.chars().take(80).collect()
}

/// Inspects `<data_dir>/strata-packs/<stem>` to see whether a Strata pack is ready.
pub fn inspect_strata_pack(data_dir: &Path, model_path: &str) -> StrataPackPaths {
    let safe_stem = sanitize_pack_stem(model_path);
    let dir = data_dir.join("strata-packs").join(safe_stem);
    let pack_dir = dir.join("pack");
    let trunk_path = dir.join("qwen4-trunk40.gguf");
    let profile_path = dir.join("profile.bin");
    let ple_path = resolve_ple_shard_path(model_path).filter(|p| is_file(Some(Path::new(p))));
    let marker = pack_dir.join("native_experts.txt");
    let ready = is_file(Some(&marker)) && is_file(Some(&trunk_path));
    StrataPackPaths {
        dir: dir.to_string_lossy().into_owned(),
        pack_dir: pack_dir.to_string_lossy().into_owned(),
        trunk_path: trunk_path.to_string_lossy().into_owned(),
        ple_path,
        profile_path: profile_path.to_string_lossy().into_owned(),
        ready,
    }
}

/// Pure, benchmark-grounded engine selection between `llama.cpp` and `Strata`.
pub fn select_inference_engine(input: &StrataSelectionInput<'_>) -> StrataSelectionResult {
    let preferred = input
        .preferred_engine
        .unwrap_or(PreferredInferenceEngine::Auto);
    let mut warnings = Vec::new();

    if input
        .explicit_server_path
        .is_some_and(|p| !p.trim().is_empty())
    {
        return StrataSelectionResult {
            engine: InferenceEngineId::Llamacpp,
            reason: "Using explicit custom llama-server binary.".to_string(),
            warnings,
            requires_pack_preparation: None,
        };
    }
    if preferred == PreferredInferenceEngine::Llamacpp {
        return StrataSelectionResult {
            engine: InferenceEngineId::Llamacpp,
            reason: "llama.cpp selected by user preference.".to_string(),
            warnings,
            requires_pack_preparation: None,
        };
    }
    if !input.strata_installed {
        if preferred == PreferredInferenceEngine::Strata {
            warnings
                .push("Strata runtime is not installed; falling back to llama.cpp.".to_string());
        }
        return StrataSelectionResult {
            engine: InferenceEngineId::Llamacpp,
            reason: "Strata runtime not installed.".to_string(),
            warnings,
            requires_pack_preparation: None,
        };
    }
    if !is_strata_supported_architecture(input.arch) {
        if preferred == PreferredInferenceEngine::Strata {
            warnings.push(
                "Model architecture is not currently supported by the Strata adapter; using llama.cpp.".to_string(),
            );
        }
        return StrataSelectionResult {
            engine: InferenceEngineId::Llamacpp,
            reason: "Dense or non-Qwen4 MoE architecture uses llama.cpp.".to_string(),
            warnings,
            requires_pack_preparation: None,
        };
    }

    let derived_complement = input
        .arch
        .and_then(|a| a.layout.as_ref())
        .filter(|l| l.experts > 0)
        .map(|l| l.experts as f64 / 1_048_576.0 - (input.free_vram_mb - 2200.0).max(0.0))
        .unwrap_or(0.0);
    let expert_complement_mb = input
        .expert_complement_mb
        .unwrap_or(derived_complement)
        .max(0.0)
        .round();

    let commit_tight = input
        .commit_free_mb
        .is_some_and(|c| expert_complement_mb > 0.0 && c < expert_complement_mb + 2048.0);
    let ram_tight =
        expert_complement_mb > 0.0 && input.available_ram_mb < expert_complement_mb + 1536.0;

    if preferred == PreferredInferenceEngine::Strata {
        if commit_tight || ram_tight {
            warnings.push(format!(
                "System memory/commit is tight for Strata's ~{} MiB expert complement; Strata will fall back to disk mmap and may be slower than llama.cpp.",
                expert_complement_mb as u64
            ));
        }
        return StrataSelectionResult {
            engine: InferenceEngineId::Strata,
            reason: "Strata selected by user preference.".to_string(),
            warnings,
            requires_pack_preparation: Some(!input.has_prepared_pack),
        };
    }

    let total_layout_mb = input
        .arch
        .and_then(|a| a.layout.as_ref())
        .map(|l| l.bytes as f64 / 1_048_576.0);
    if input.total_vram_mb >= 20480.0
        && total_layout_mb.is_some_and(|mb| mb > 0.0 && mb < input.free_vram_mb)
    {
        return StrataSelectionResult {
            engine: InferenceEngineId::Llamacpp,
            reason: "Model fits fully in VRAM; llama.cpp gives lowest overhead.".to_string(),
            warnings,
            requires_pack_preparation: None,
        };
    }
    if !input.has_prepared_pack {
        return StrataSelectionResult {
            engine: InferenceEngineId::Llamacpp,
            reason: "Strata pack not prepared yet; using llama.cpp immediately.".to_string(),
            warnings,
            requires_pack_preparation: Some(true),
        };
    }
    if commit_tight || ram_tight {
        return StrataSelectionResult {
            engine: InferenceEngineId::Llamacpp,
            reason: format!(
                "Tight free RAM/commit for Strata's ~{} MiB expert complement; llama.cpp mmap outperforms disk-paged Strata on this machine.",
                expert_complement_mb as u64
            ),
            warnings,
            requires_pack_preparation: None,
        };
    }
    StrataSelectionResult {
        engine: InferenceEngineId::Strata,
        reason: "Strata expert-caching runtime selected for large MoE on constrained VRAM with sufficient RAM/commit headroom.".to_string(),
        warnings,
        requires_pack_preparation: None,
    }
}

/// Generates Strata's binary uniform expert profile (`STRP` v1, interleaved across layers).
pub fn build_uniform_strata_profile_buffer(n_layers: u16, n_experts: u16) -> Vec<u8> {
    let total = (n_layers as u32).saturating_mul(n_experts as u32);
    let mut buf = Vec::with_capacity(24 + (total as usize) * 4);
    buf.extend_from_slice(b"STRP");
    buf.extend_from_slice(&1u32.to_le_bytes()); // version
    buf.extend_from_slice(&(n_layers as u32).to_le_bytes());
    buf.extend_from_slice(&(n_experts as u32).to_le_bytes());
    buf.extend_from_slice(&total.to_le_bytes());
    buf.extend_from_slice(&total.to_le_bytes());
    for expert in 0..n_experts {
        for layer in 0..n_layers {
            buf.extend_from_slice(&layer.to_le_bytes());
            buf.extend_from_slice(&expert.to_le_bytes());
        }
    }
    buf
}

/// Writes the uniform STRP v1 profile file atomically.
pub fn write_uniform_strata_profile(
    file_path: &Path,
    n_layers: u16,
    n_experts: u16,
) -> Result<PathBuf, StrataError> {
    let buf = build_uniform_strata_profile_buffer(n_layers, n_experts);
    crate::util::write_file_atomic(file_path, &buf, false)?;
    Ok(file_path.to_path_buf())
}

/// Builds architecture-aware Strata environment variables.
/// Automatically configures Turing (`sm_75`) tuning flags without manual setup.
pub fn build_strata_env(
    compute_cap: Option<&str>,
    gpu_name: Option<&str>,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    let cc = compute_cap.unwrap_or("").trim();
    if cc == "7.5" {
        env.insert("STRATA_SM75_PERF".to_string(), "1".to_string());
        env.insert("STRATA_SELECT_SIMT".to_string(), "1".to_string());
        let name = gpu_name.unwrap_or("");
        let no_tc = is_gtx_16xx(name);
        env.insert(
            "STRATA_BF16_TC".to_string(),
            if no_tc { "0" } else { "1" }.to_string(),
        );
    }
    env
}

fn is_gtx_16xx(name: &str) -> bool {
    static GTX_16XX_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)\bGTX\s*16\d\d\b").expect("static regex")
    });
    GTX_16XX_RE.is_match(name)
}

/// Builds safe argv for `strata.exe`. Never sets `--vram-reserve-mib 0` on a display GPU.
pub fn build_strata_args(input: &StrataLaunchConfigInput) -> Vec<String> {
    let mode = input
        .optimization_mode
        .unwrap_or(OptimizationMode::Balanced);
    let base_reserve = default_vram_reserve_mib(mode);
    let vram_reserve_mib =
        if input.has_display_on_gpu == Some(false) && mode == OptimizationMode::Performance {
            64
        } else {
            base_reserve
        };
    let ram_keep_gib = default_ram_keep_gib(mode);
    let kv_mode = input.kv_mode.unwrap_or(StrataKvMode::Int8);
    let spec = input.spec.unwrap_or(2).max(2);
    let max_ctx = if input.context_size == 0 {
        8192
    } else {
        input.context_size.max(4096)
    };

    let mut args = vec![
        "--pack".to_string(),
        input.pack_dir.clone(),
        "--native".to_string(),
        input.trunk_path.clone(),
        "--native-dense-gguf".to_string(),
        input.trunk_path.clone(),
    ];
    if let Some(ref ple) = input.ple_path {
        args.push("--ple-gguf".to_string());
        args.push(ple.clone());
        args.push("--ple-io".to_string());
        args.push("direct".to_string());
    }
    args.push("--kv".to_string());
    args.push(kv_mode.as_str().to_string());
    if input.kv_grow != Some(false) {
        args.push("--kv-grow".to_string());
    }
    args.push("--spec".to_string());
    args.push(spec.to_string());
    args.push("--prefill".to_string());
    args.push("auto".to_string());
    args.push("--pool-affinity".to_string());
    args.push("auto".to_string());
    args.push("--vram-reserve-mib".to_string());
    args.push(vram_reserve_mib.to_string());
    args.push("--ram-keep-gib".to_string());
    args.push(ram_keep_gib.to_string());
    args.push("--max-context".to_string());
    args.push(max_ctx.to_string());
    if let Some(ref profile) = input.profile_path {
        args.push("--expert-profile".to_string());
        args.push(profile.clone());
        args.push("--expert-cache".to_string());
        args.push("auto".to_string());
    }
    if let Some(gpu_idx) = input.gpu_index.filter(|&i| i >= 0) {
        args.push("--gpu".to_string());
        args.push(gpu_idx.to_string());
    }

    let tight_commit = match (input.commit_free_mb, input.expert_complement_mb) {
        (Some(c), Some(e)) => c < e + 2048.0,
        _ => false,
    };
    let tight_ram = match (input.available_ram_mb, input.expert_complement_mb) {
        (Some(r), Some(e)) => r < e + 1536.0,
        _ => false,
    };
    if tight_commit || tight_ram {
        args.push("--mmap-experts".to_string());
    }
    args
}

/// Maps a llama.cpp KV cache quantization name to a Strata KV mode.
pub fn map_kv_type_to_strata_kv_mode(kv_type: Option<&str>) -> StrataKvMode {
    match kv_type {
        Some("f16") | Some("bf16") => StrataKvMode::Fp16,
        Some("q4_0") => StrataKvMode::Q4_0,
        _ => StrataKvMode::Int8,
    }
}

/// Inputs for [`build_strata_server_config`].
pub struct StrataServerConfigInput<'a> {
    pub runtime: &'a StrataRuntimeInfo,
    pub pack: &'a StrataPackPaths,
    pub model_alias: &'a str,
    pub args: &'a [String],
    pub env: Option<&'a BTreeMap<String, String>>,
    pub arch: Option<&'a str>,
}

/// Builds the JSON config consumed by Strata's `serve/server.py`.
pub fn build_strata_server_config(
    input: &StrataServerConfigInput<'_>,
) -> Result<serde_json::Value, StrataError> {
    let exe = input
        .runtime
        .exe_path
        .as_deref()
        .filter(|s| !s.is_empty())
        .ok_or(StrataError::MissingExecutable)?;
    let tokenizer = Path::new(&input.pack.pack_dir)
        .join("tokenizer")
        .to_string_lossy()
        .into_owned();
    let mut obj = serde_json::json!({
        "exe": exe,
        "args": input.args,
        "cwd": input.pack.dir,
        "tokenizer": tokenizer,
        "model_name": input.model_alias,
        "arch": input.arch.unwrap_or("qwen4exp"),
        "parallel": 1,
        "offline": true,
    });
    if let Some(env) = input.env.filter(|m| !m.is_empty()) {
        if let Some(map) = obj.as_object_mut() {
            map.insert(
                "env".to_string(),
                serde_json::to_value(env).unwrap_or(serde_json::Value::Null),
            );
        }
    }
    Ok(obj)
}

async fn run_python_script(
    python: &str,
    args: &[&str],
    cancel: &CancelSignal,
) -> Result<(), StrataError> {
    if cancel.is_cancelled() {
        return Err(StrataError::Aborted);
    }
    let mut cmd = Command::new(python);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    let child = cmd.spawn()?;
    let _job = assign_tokio_kill_on_close(&child).ok();
    let output = tokio::select! {
        _ = cancel.cancelled() => return Err(StrataError::Aborted),
        res = tokio::time::timeout(PACK_PREP_TIMEOUT, child.wait_with_output()) => {
            res.map_err(|_| StrataError::CommandFailed {
                code: None,
                detail: "Timed out preparing Strata pack".to_string(),
            })??
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = stderr
            .trim()
            .chars()
            .rev()
            .take(400)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        return Err(StrataError::CommandFailed {
            code: output.status.code(),
            detail: tail,
        });
    }
    Ok(())
}

/// Prepares a Strata pack from an existing Qwen4 GGUF using Strata's bundled Python.
pub async fn prepare_strata_pack(
    runtime: &StrataRuntimeInfo,
    data_dir: &Path,
    model_path: &str,
    n_layers: u16,
    n_experts: u16,
    cancel: &CancelSignal,
    on_progress: Option<&(dyn Fn(&str) + Send + Sync)>,
) -> Result<StrataPackPaths, StrataError> {
    let (Some(split_script), Some(pack_script)) = (
        runtime.split_script.as_deref(),
        runtime.pack_script.as_deref(),
    ) else {
        return Err(StrataError::PackToolsMissing);
    };
    if !runtime.installed {
        return Err(StrataError::PackToolsMissing);
    }
    let paths = inspect_strata_pack(data_dir, model_path);
    if paths.ready {
        return Ok(paths);
    }
    let python = runtime.python_path.as_deref().unwrap_or(if cfg!(windows) {
        "python.exe"
    } else {
        "python3"
    });
    fs::create_dir_all(&paths.dir)?;

    if let Some(cb) = on_progress {
        cb("Preparing Strata 40-layer trunk view…");
    }
    run_python_script(
        python,
        &[
            split_script,
            "--gguf",
            model_path,
            "--out",
            &paths.trunk_path,
        ],
        cancel,
    )
    .await?;

    if let Some(cb) = on_progress {
        cb("Packing dense weights & tokenizer for Strata…");
    }
    run_python_script(
        python,
        &[
            pack_script,
            "--gguf",
            &paths.trunk_path,
            "--out",
            &paths.pack_dir,
            "--compat-bf16",
        ],
        cancel,
    )
    .await?;

    if let Some(cb) = on_progress {
        cb("Writing uniform Strata expert profile…");
    }
    write_uniform_strata_profile(Path::new(&paths.profile_path), n_layers, n_experts)?;

    let verified = inspect_strata_pack(data_dir, model_path);
    if !verified.ready {
        return Err(StrataError::PackIncomplete);
    }
    Ok(verified)
}

async fn allocate_loopback_port() -> Result<u16, StrataError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

struct RunningStrata {
    child: Child,
    _job: Option<JobObject>,
    port: u16,
    model_alias: String,
    api_base: String,
}

/// Options for [`StrataServerProcess::start`].
pub struct StrataStartOptions<'a> {
    pub runtime: &'a StrataRuntimeInfo,
    pub pack: &'a StrataPackPaths,
    pub model_alias: &'a str,
    pub args: &'a [String],
    pub env: Option<&'a BTreeMap<String, String>>,
    pub arch: Option<&'a str>,
    pub timeout: Option<Duration>,
    pub cancel: &'a CancelSignal,
    pub on_progress: Option<&'a (dyn Fn(&str) + Send + Sync)>,
}

/// Result returned by [`StrataServerProcess::start`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataStartResult {
    pub api_base: String,
    pub port: u16,
    pub config_path: String,
}

/// Managed lifecycle wrapper for Strata's OpenAI-compatible `serve/server.py` child process.
///
/// The child is bound to a Win32 Job Object on Windows and killed on drop so no
/// orphan server processes can survive.
pub struct StrataServerProcess {
    state: Arc<Mutex<Option<RunningStrata>>>,
    client: reqwest::Client,
}

impl Default for StrataServerProcess {
    fn default() -> Self {
        Self::new()
    }
}

impl StrataServerProcess {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            state: Arc::new(Mutex::new(None)),
            client,
        }
    }

    pub fn is_running(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ref mut running) = *guard else {
            return false;
        };
        if running.port == 0 {
            return false;
        }
        matches!(running.child.try_wait(), Ok(None))
    }

    pub fn get_api_base(&self) -> String {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map(|r| crate::runtime::manager::normalize_api_base_v1(&r.api_base))
            .unwrap_or_default()
    }

    pub fn get_model_alias(&self) -> String {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map(|r| r.model_alias.clone())
            .unwrap_or_else(|| "strata-local".to_string())
    }

    pub fn get_port(&self) -> u16 {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|r| r.port).unwrap_or(0)
    }

    pub async fn check_health(&self, timeout: Duration) -> bool {
        let api_base = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref mut running) = *guard else {
                return false;
            };
            if !matches!(running.child.try_wait(), Ok(None)) {
                return false;
            }
            running.api_base.clone()
        };
        if api_base.is_empty() {
            return false;
        }
        let origin = api_base.trim_end_matches('/');
        let origin = origin.strip_suffix("/v1").unwrap_or(origin);
        self.client
            .get(format!("{origin}/health"))
            .timeout(timeout)
            .send()
            .await
            .is_ok_and(|res| res.status().is_success())
    }

    pub async fn start(
        &self,
        opts: StrataStartOptions<'_>,
    ) -> Result<StrataStartResult, StrataError> {
        let (Some(_exe), Some(python), Some(serve_script)) = (
            opts.runtime.exe_path.as_deref(),
            opts.runtime.python_path.as_deref(),
            opts.runtime.serve_script.as_deref(),
        ) else {
            return Err(StrataError::IncompleteRuntime);
        };
        if !opts.runtime.installed {
            return Err(StrataError::IncompleteRuntime);
        }
        if !opts.pack.ready {
            return Err(StrataError::PackNotReady);
        }

        self.stop_and_wait().await;
        if opts.cancel.is_cancelled() {
            return Err(StrataError::Aborted);
        }

        let port = allocate_loopback_port().await?;
        let config_path = Path::new(&opts.pack.dir).join("strata-locode.json");
        let cfg = build_strata_server_config(&StrataServerConfigInput {
            runtime: opts.runtime,
            pack: opts.pack,
            model_alias: opts.model_alias,
            args: opts.args,
            env: opts.env,
            arch: opts.arch,
        })?;
        fs::create_dir_all(&opts.pack.dir)?;
        let cfg_bytes = serde_json::to_vec_pretty(&cfg)?;
        crate::util::write_file_atomic(&config_path, &cfg_bytes, false)?;

        if let Some(cb) = opts.on_progress {
            cb(&format!("Starting Strata server on 127.0.0.1:{port}…"));
        }

        let mut cmd = Command::new(python);
        cmd.args([
            serve_script,
            "--engine",
            "strata",
            "--config",
            &config_path.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--offline",
            "--any-model",
        ])
        .current_dir(
            opts.runtime
                .control_dir
                .as_deref()
                .unwrap_or(&opts.pack.dir),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
        if let Some(env) = opts.env {
            cmd.envs(env);
        }
        #[cfg(windows)]
        cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

        let mut child = cmd.spawn()?;
        let job = assign_tokio_kill_on_close(&child).ok();
        let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));

        if let Some(stdout) = child.stdout.take() {
            let tail_ref = Arc::clone(&tail);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push_tail(&tail_ref, line);
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let tail_ref = Arc::clone(&tail);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push_tail(&tail_ref, line);
                }
            });
        }

        let api_base =
            crate::runtime::manager::normalize_api_base_v1(&format!("http://127.0.0.1:{port}"));
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(RunningStrata {
                child,
                _job: job,
                port,
                model_alias: opts.model_alias.to_string(),
                api_base: api_base.clone(),
            });
        }

        let timeout = opts.timeout.unwrap_or(DEFAULT_START_TIMEOUT);
        let deadline = Instant::now() + timeout;
        loop {
            if opts.cancel.is_cancelled() {
                self.stop_and_wait().await;
                return Err(StrataError::Aborted);
            }
            let exited = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .as_mut()
                    .and_then(|r| r.child.try_wait().ok().flatten())
            };
            if let Some(status) = exited {
                let stderr = snapshot_tail(&tail);
                self.stop_and_wait().await;
                return Err(StrataError::ExitedEarly {
                    code: status.code(),
                    stderr,
                });
            }
            if self.check_health(Duration::from_millis(1500)).await {
                return Ok(StrataStartResult {
                    api_base,
                    port,
                    config_path: config_path.to_string_lossy().into_owned(),
                });
            }
            if Instant::now() >= deadline {
                self.stop_and_wait().await;
                return Err(StrataError::StartTimeout {
                    seconds: timeout.as_secs(),
                });
            }
            tokio::select! {
                _ = opts.cancel.cancelled() => {
                    self.stop_and_wait().await;
                    return Err(StrataError::Aborted);
                }
                _ = tokio::time::sleep(HEALTH_POLL_INTERVAL) => {}
            }
        }
    }

    pub async fn stop_and_wait(&self) {
        let running = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        let Some(mut r) = running else {
            return;
        };
        if matches!(r.child.try_wait(), Ok(None)) {
            let _ = r.child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(3), r.child.wait()).await;
        }
        // `r._job` drops here, closing the Win32 Job Object and killing any descendants.
    }
}

impl Drop for StrataServerProcess {
    fn drop(&mut self) {
        let running = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(mut r) = running {
            let _ = r.child.start_kill();
            // `r._job` drops here, guaranteeing cleanup even if runtime is shutting down.
        }
    }
}

fn push_tail(tail: &Mutex<VecDeque<String>>, line: String) {
    let mut guard = tail.lock().unwrap_or_else(|e| e.into_inner());
    guard.push_back(line);
    while guard.iter().map(|s| s.len() + 1).sum::<usize>() > STDERR_TAIL_MAX_CHARS
        && guard.len() > 1
    {
        guard.pop_front();
    }
}

fn snapshot_tail(tail: &Mutex<VecDeque<String>>) -> String {
    let guard = tail.lock().unwrap_or_else(|e| e.into_inner());
    let joined = guard.iter().cloned().collect::<Vec<_>>().join("\n");
    let count = joined.chars().count();
    if count > 400 {
        joined.chars().skip(count - 400).collect()
    } else {
        joined
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::tensors::TensorLayout;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-strata-test-{label}-{}-{nonce}",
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

    fn qwen4_arch() -> GgufArchitectureInfo {
        GgufArchitectureInfo {
            architecture: Some("qwen4exp".to_string()),
            is_moe: Some(true),
            expert_count: Some(256),
            block_count: Some(41),
            layout: Some(TensorLayout {
                count: 912,
                bytes: 37_287_394_816,
                experts: 12_561_940_480,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn discover_strata_runtime_finds_datadir_install_without_hardcoded_paths() {
        let dir = TempDir::new("discover");
        let empty = discover_strata_runtime_with_env(&dir.0, None, None);
        assert!(!empty.installed);
        assert!(!empty.can_prepare_pack);
        assert!(!empty.can_serve_open_ai);

        let exe = if cfg!(windows) {
            "strata.exe"
        } else {
            "strata"
        };
        let py_dir = if cfg!(windows) {
            dir.0
                .join("runtimes")
                .join("strata")
                .join("control")
                .join("python")
        } else {
            dir.0
                .join("runtimes")
                .join("strata")
                .join("control")
                .join("python")
                .join("bin")
        };
        let py_name = if cfg!(windows) {
            "python.exe"
        } else {
            "python3"
        };

        let engine_dir = dir.0.join("runtimes").join("strata").join("engine");
        let tools_dir = dir
            .0
            .join("runtimes")
            .join("strata")
            .join("control")
            .join("tools");
        let serve_dir = dir
            .0
            .join("runtimes")
            .join("strata")
            .join("control")
            .join("serve");
        for d in [&engine_dir, &tools_dir, &serve_dir, &py_dir] {
            fs::create_dir_all(d).expect("mkdir");
        }
        fs::write(engine_dir.join(exe), b"bin").expect("write");
        fs::write(tools_dir.join("qwen4_split_gguf.py"), b"#").expect("write");
        fs::write(tools_dir.join("iq_pack.py"), b"#").expect("write");
        fs::write(serve_dir.join("server.py"), b"#").expect("write");
        fs::write(py_dir.join(py_name), b"py").expect("write");

        let found = discover_strata_runtime_with_env(&dir.0, None, None);
        assert!(found.installed);
        assert!(found.can_prepare_pack);
        assert!(found.can_serve_open_ai);
    }

    #[test]
    fn select_inference_engine_applies_rtx_4050_ram_commit_gate() {
        let arch = qwen4_arch();
        assert!(is_strata_supported_architecture(Some(&arch)));
        let llama = GgufArchitectureInfo {
            architecture: Some("llama".to_string()),
            is_moe: Some(false),
            ..Default::default()
        };
        assert!(!is_strata_supported_architecture(Some(&llama)));
        assert_eq!(
            resolve_ple_shard_path("C:\\models\\Qwen4-IQ3_XXS-00001-of-00002.gguf").as_deref(),
            Some("C:\\models\\Qwen4-IQ3_XXS-00002-of-00002.gguf")
        );

        let tight = select_inference_engine(&StrataSelectionInput {
            strata_installed: true,
            has_prepared_pack: true,
            arch: Some(&arch),
            total_vram_mb: 6141.0,
            free_vram_mb: 5080.0,
            total_ram_mb: 16025.0,
            available_ram_mb: 7400.0,
            commit_free_mb: Some(1520.0),
            ..Default::default()
        });
        assert_eq!(tight.engine, InferenceEngineId::Llamacpp);
        assert!(tight.reason.contains("RAM/commit"));

        let roomy = select_inference_engine(&StrataSelectionInput {
            strata_installed: true,
            has_prepared_pack: true,
            arch: Some(&arch),
            total_vram_mb: 6141.0,
            free_vram_mb: 5080.0,
            total_ram_mb: 32768.0,
            available_ram_mb: 20000.0,
            commit_free_mb: Some(24000.0),
            ..Default::default()
        });
        assert_eq!(roomy.engine, InferenceEngineId::Strata);

        let no_pack = select_inference_engine(&StrataSelectionInput {
            strata_installed: true,
            has_prepared_pack: false,
            arch: Some(&arch),
            total_vram_mb: 6141.0,
            free_vram_mb: 5080.0,
            total_ram_mb: 32768.0,
            available_ram_mb: 20000.0,
            commit_free_mb: Some(24000.0),
            ..Default::default()
        });
        assert_eq!(no_pack.engine, InferenceEngineId::Llamacpp);
        assert_eq!(no_pack.requires_pack_preparation, Some(true));

        let forced = select_inference_engine(&StrataSelectionInput {
            preferred_engine: Some(PreferredInferenceEngine::Strata),
            strata_installed: true,
            has_prepared_pack: true,
            arch: Some(&arch),
            total_vram_mb: 6141.0,
            free_vram_mb: 5080.0,
            total_ram_mb: 16025.0,
            available_ram_mb: 7400.0,
            commit_free_mb: Some(1520.0),
            ..Default::default()
        });
        assert_eq!(forced.engine, InferenceEngineId::Strata);
        assert_eq!(forced.warnings.len(), 1);

        let custom = select_inference_engine(&StrataSelectionInput {
            preferred_engine: Some(PreferredInferenceEngine::Strata),
            explicit_server_path: Some("C:\\custom\\llama-server.exe"),
            strata_installed: true,
            has_prepared_pack: true,
            arch: Some(&arch),
            total_vram_mb: 6141.0,
            free_vram_mb: 5080.0,
            total_ram_mb: 32768.0,
            available_ram_mb: 20000.0,
            ..Default::default()
        });
        assert_eq!(custom.engine, InferenceEngineId::Llamacpp);
    }

    #[test]
    fn env_and_args_configure_turing_and_ada_safely() {
        let gtx = build_strata_env(Some("7.5"), Some("NVIDIA GeForce GTX 1660 Ti"));
        assert_eq!(gtx.get("STRATA_SM75_PERF").map(String::as_str), Some("1"));
        assert_eq!(gtx.get("STRATA_SELECT_SIMT").map(String::as_str), Some("1"));
        assert_eq!(gtx.get("STRATA_BF16_TC").map(String::as_str), Some("0"));

        let rtx = build_strata_env(Some("7.5"), Some("NVIDIA GeForce RTX 2060"));
        assert_eq!(rtx.get("STRATA_BF16_TC").map(String::as_str), Some("1"));

        let ada = build_strata_env(Some("8.9"), Some("NVIDIA GeForce RTX 4050 Laptop GPU"));
        assert!(ada.is_empty());

        let args = build_strata_args(&StrataLaunchConfigInput {
            pack_dir: "/pack".to_string(),
            trunk_path: "/trunk.gguf".to_string(),
            ple_path: Some("/shard2.gguf".to_string()),
            profile_path: Some("/profile.bin".to_string()),
            context_size: 32768,
            optimization_mode: Some(OptimizationMode::Performance),
            has_display_on_gpu: Some(true),
            commit_free_mb: Some(2000.0),
            expert_complement_mb: Some(9600.0),
            ..Default::default()
        });
        let idx = args
            .iter()
            .position(|a| a == "--vram-reserve-mib")
            .expect("reserve flag");
        assert_eq!(args[idx + 1], "256");
        assert!(args.iter().any(|a| a == "--ple-io"));
        assert!(args.iter().any(|a| a == "direct"));
        assert!(args.iter().any(|a| a == "--kv-grow"));
        assert!(args.iter().any(|a| a == "--mmap-experts"));
    }

    #[test]
    fn uniform_profile_buffer_emits_valid_strp_v1_header_and_pairs() {
        let buf = build_uniform_strata_profile_buffer(40, 256);
        assert_eq!(&buf[0..4], b"STRP");
        assert_eq!(u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]), 1);
        assert_eq!(u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]), 40);
        assert_eq!(
            u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            256
        );
        assert_eq!(
            u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            10240
        );
        assert_eq!(
            u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            10240
        );
        assert_eq!(buf.len(), 24 + 10240 * 4);
        assert_eq!(u16::from_le_bytes([buf[24], buf[25]]), 0);
        assert_eq!(u16::from_le_bytes([buf[26], buf[27]]), 0);
        assert_eq!(u16::from_le_bytes([buf[28], buf[29]]), 1);
        assert_eq!(u16::from_le_bytes([buf[30], buf[31]]), 0);

        let dir = TempDir::new("pack");
        let model = dir.0.join("Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf");
        let info = inspect_strata_pack(&dir.0, &model.to_string_lossy());
        assert!(!info.ready);
    }

    #[tokio::test]
    async fn kv_mapping_server_config_and_process_lifecycle() {
        assert_eq!(map_kv_type_to_strata_kv_mode(None), StrataKvMode::Int8);
        assert_eq!(
            map_kv_type_to_strata_kv_mode(Some("q8_0")),
            StrataKvMode::Int8
        );
        assert_eq!(
            map_kv_type_to_strata_kv_mode(Some("q4_0")),
            StrataKvMode::Q4_0
        );
        assert_eq!(
            map_kv_type_to_strata_kv_mode(Some("f16")),
            StrataKvMode::Fp16
        );
        assert_eq!(
            map_kv_type_to_strata_kv_mode(Some("bf16")),
            StrataKvMode::Fp16
        );

        let mut env = BTreeMap::new();
        env.insert("STRATA_SM75_PERF".to_string(), "1".to_string());
        let cfg = build_strata_server_config(&StrataServerConfigInput {
            runtime: &StrataRuntimeInfo {
                installed: true,
                exe_path: Some("/opt/strata/strata.exe".to_string()),
                can_prepare_pack: true,
                can_serve_open_ai: true,
                ..Default::default()
            },
            pack: &StrataPackPaths {
                dir: "/data/pack-root".to_string(),
                pack_dir: "/data/pack-root/pack".to_string(),
                trunk_path: "/data/pack-root/qwen4-trunk40.gguf".to_string(),
                ple_path: None,
                profile_path: "/data/pack-root/profile.bin".to_string(),
                ready: true,
            },
            model_alias: "qwen4-35b",
            args: &["--pack".to_string(), "/data/pack-root/pack".to_string()],
            env: Some(&env),
            arch: None,
        })
        .expect("config");
        assert_eq!(cfg["exe"], "/opt/strata/strata.exe");
        assert_eq!(cfg["model_name"], "qwen4-35b");
        assert_eq!(cfg["parallel"], 1);
        assert_eq!(cfg["offline"], true);
        assert_eq!(cfg["env"]["STRATA_SM75_PERF"], "1");

        let proc = StrataServerProcess::new();
        assert!(!proc.is_running());
        assert_eq!(proc.get_api_base(), "");
        assert!(!proc.check_health(Duration::from_millis(200)).await);
        proc.stop_and_wait().await;

        let cancel = CancelSignal::new();
        let err = proc
            .start(StrataStartOptions {
                runtime: &StrataRuntimeInfo::default(),
                pack: &StrataPackPaths {
                    dir: "/data/pack-root".to_string(),
                    pack_dir: "/data/pack-root/pack".to_string(),
                    trunk_path: "/data/pack-root/qwen4-trunk40.gguf".to_string(),
                    ple_path: None,
                    profile_path: "/data/pack-root/profile.bin".to_string(),
                    ready: false,
                },
                model_alias: "qwen4",
                args: &[],
                env: None,
                arch: None,
                timeout: None,
                cancel: &cancel,
                on_progress: None,
            })
            .await
            .expect_err("incomplete runtime should fail");
        assert!(matches!(err, StrataError::IncompleteRuntime));
    }

    #[tokio::test]
    async fn strata_get_api_base_normalizes_v1_and_check_health_hits_root_health() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let req_path = Arc::new(Mutex::new(String::new()));
        let req_path_srv = Arc::clone(&req_path);
        let srv = tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let n = socket.read(&mut buf).await.unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]).to_string();
                let first = head.lines().next().unwrap_or("").to_string();
                *req_path_srv.lock().unwrap_or_else(|e| e.into_inner()) = first;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                    )
                    .await;
            }
        });

        let proc = StrataServerProcess::new();
        let mut child_cmd = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", "ping", "-n", "10", "127.0.0.1"]);
            c
        } else {
            let mut c = Command::new("sleep");
            c.arg("10");
            c
        };
        child_cmd.stdout(Stdio::null()).stderr(Stdio::null());
        let child = child_cmd.spawn().expect("spawn dummy child");
        {
            let mut guard = proc.state.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(RunningStrata {
                child,
                _job: None,
                port,
                model_alias: "strata-test".to_string(),
                // Simulate an un-normalized origin stored inside RunningStrata.
                api_base: format!("http://127.0.0.1:{port}"),
            });
        }

        let api_base = proc.get_api_base();
        assert_eq!(api_base, format!("http://127.0.0.1:{port}/v1"));
        assert_eq!(
            crate::runtime::manager::chat_completions_url(&api_base),
            format!("http://127.0.0.1:{port}/v1/chat/completions")
        );

        assert!(proc.check_health(Duration::from_secs(2)).await);
        let first_line = req_path.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert!(
            first_line.starts_with("GET /health "),
            "expected GET /health, got: {first_line}"
        );

        proc.stop_and_wait().await;
        let _ = srv.await;
    }
}

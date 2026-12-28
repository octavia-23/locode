//! Hardware detection for CPU, RAM, GPU, and VRAM.
//!
//! Faithful port of `src/hardware/detector.ts`. External probes execute with
//! explicit argument vectors (zero shell interpolation) and bounded timeouts,
//! and profile construction is pure and testable via [`SystemProbeSnapshot`].

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::runtime::profiles::{default_qwen_model_path, DEFAULT_QWEN_MODEL_ALIAS};
use crate::runtime::sysmem::get_system_memory;

const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(3);
const SYSCTL_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_PROBE_OUTPUT_BYTES: u64 = 64 * 1024;
const DEFAULT_FALLBACK_MODEL: &str = "qwen3.6:35b-a3b";

/// Status qualifier distinguishing detected vs recommended vs measured values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HardwareStatusType {
    Detected,
    Recommended,
    Measured,
}

/// Detected compute device class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HardwareKind {
    Nvidia,
    AppleSilicon,
    Cpu,
}

/// Inference backend selected for a detected hardware profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HardwareBackend {
    Ollama,
    OpenaiCompatible,
    Llamacpp,
    Cpu,
}

/// Recommended KV cache quantization hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvCacheHint {
    #[serde(rename = "turbo4")]
    Turbo4,
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "q8_0")]
    Q8_0,
    #[serde(rename = "q4_0")]
    Q4_0,
}

/// Truthful hardware profile distinguishing detected capabilities from heuristics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareProfile {
    #[serde(rename = "type")]
    pub kind: HardwareKind,
    pub device_name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub total_ram_mb: u64,
    pub free_ram_mb: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<usize>,
    pub recommended_ctx: u64,
    pub backend: HardwareBackend,
    pub selected_model: String,
    pub selected_ctx: u64,
    pub recommended_kv_cache: KvCacheHint,
    pub is_kv_cache_runtime_enforced: bool,
    #[serde(rename = "estimatedFullOffload7B")]
    pub estimated_full_offload_7b: bool,
    pub measured_gpu_offload_verified: bool,
    pub notes: Vec<String>,
}

/// Runtime throughput measurement status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RuntimeMetricsStatus {
    Idle,
    Running,
    Measured,
}

/// Measured runtime performance metrics matching `RuntimeMetrics` in TS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeMetrics {
    pub status: RuntimeMetricsStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_second: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured_at: Option<String>,
}

/// Parsed output from `nvidia-smi`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvidiaGpuInfo {
    pub name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
}

/// Injectable raw system probe data for deterministic testing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemProbeSnapshot {
    pub total_ram_mb: u64,
    pub free_ram_mb: u64,
    pub cpu_model: String,
    pub cpu_threads: usize,
    pub platform: String,
    pub nvidia_smi_stdout: Option<String>,
    pub apple_cpu_brand_stdout: Option<String>,
    pub has_default_35b_model: bool,
}

/// Parses CSV output from `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_output(stdout: &str) -> Option<NvidiaGpuInfo> {
    let first_line = stdout
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let mut parts = first_line.split(',').map(str::trim);
    let name = parts.next()?.to_string();
    let total_raw = parts.next()?;
    let free_raw = parts.next()?;
    if name.is_empty() {
        return None;
    }
    let total_vram_mb = total_raw.parse::<u64>().unwrap_or(0);
    let free_vram_mb = free_raw.parse::<u64>().unwrap_or(0);
    Some(NvidiaGpuInfo {
        name,
        total_vram_mb,
        free_vram_mb,
    })
}

/// Parses `sysctl -n machdep.cpu.brand_string` output and returns the brand string if Apple Silicon.
pub fn parse_apple_silicon_brand(stdout: &str) -> Option<String> {
    let trimmed = stdout.trim();
    if trimmed.to_ascii_lowercase().contains("apple") {
        Some(trimmed.to_string())
    } else {
        None
    }
}

/// Hardware detector with optional in-memory caching.
#[derive(Debug, Default)]
pub struct HardwareDetector {
    cached_profile: Option<HardwareProfile>,
}

impl HardwareDetector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear_cache(&mut self) {
        self.cached_profile = None;
    }

    /// Pure profile builder operating strictly on an injected [`SystemProbeSnapshot`].
    pub fn build_profile(
        snapshot: &SystemProbeSnapshot,
        active_model: Option<&str>,
        requested_ctx: Option<u64>,
    ) -> HardwareProfile {
        let model_to_evaluate = match active_model.filter(|m| !m.is_empty()) {
            Some(m) => m.to_string(),
            None if snapshot.has_default_35b_model => DEFAULT_QWEN_MODEL_ALIAS.to_string(),
            None => DEFAULT_FALLBACK_MODEL.to_string(),
        };

        let cpu_model = {
            let trimmed = snapshot.cpu_model.trim();
            if trimmed.is_empty() {
                "Generic CPU".to_string()
            } else {
                trimmed.to_string()
            }
        };
        let cpu_threads = snapshot.cpu_threads;

        // 1. NVIDIA GPU detection.
        if let Some(nvidia) = snapshot
            .nvidia_smi_stdout
            .as_deref()
            .and_then(parse_nvidia_smi_output)
        {
            let mut notes = Vec::new();
            let model_lower = model_to_evaluate.to_ascii_lowercase();
            let is_qwen_35b = model_lower.contains("35b") || model_lower.contains("a3b");
            let recommended_ctx: u64;
            let recommended_kv_cache;
            let estimated_full_offload_7b = true;

            if nvidia.total_vram_mb <= 6500 {
                recommended_ctx = if is_qwen_35b { 262_144 } else { 8192 };
                recommended_kv_cache = if is_qwen_35b {
                    KvCacheHint::Turbo4
                } else {
                    KvCacheHint::F16
                };
                notes.push(
                    "Heuristic: 6GB VRAM detected (RTX 4050 Laptop). Auto-tuning TurboQuant profile."
                        .to_string(),
                );
                if is_qwen_35b {
                    notes.push(
                        "TurboQuant + MoE 34 CPU offload enables 262K (262,144) context with Turbo4 K / Turbo3 V within 5.8GB VRAM."
                            .to_string(),
                    );
                } else {
                    notes.push(
                        "Context tuned to 8,192 to prevent 7B weights from spilling to system RAM."
                            .to_string(),
                    );
                }
            } else if nvidia.total_vram_mb <= 8500 {
                recommended_ctx = if is_qwen_35b { 262_144 } else { 16_384 };
                recommended_kv_cache = if is_qwen_35b {
                    KvCacheHint::Turbo4
                } else {
                    KvCacheHint::F16
                };
                notes.push(if is_qwen_35b {
                    "Heuristic: 8GB VRAM detected. TurboQuant + MoE offload enables 262K context."
                        .to_string()
                } else {
                    "Heuristic: 8GB VRAM detected: 16k context recommended for GPU headroom."
                        .to_string()
                });
            } else if nvidia.total_vram_mb >= 12_000 {
                recommended_ctx = if is_qwen_35b { 262_144 } else { 32_768 };
                recommended_kv_cache = if is_qwen_35b {
                    KvCacheHint::Turbo4
                } else {
                    KvCacheHint::F16
                };
                notes.push(
                    "Heuristic: High-capacity VRAM detected: extended context recommended."
                        .to_string(),
                );
            } else {
                recommended_ctx = if is_qwen_35b { 262_144 } else { 16_384 };
                recommended_kv_cache = if is_qwen_35b {
                    KvCacheHint::Turbo4
                } else {
                    KvCacheHint::F16
                };
                notes.push(
                    "Heuristic: Mid-capacity VRAM detected: balanced context recommended."
                        .to_string(),
                );
            }

            return HardwareProfile {
                kind: HardwareKind::Nvidia,
                device_name: nvidia.name,
                total_vram_mb: nvidia.total_vram_mb,
                free_vram_mb: nvidia.free_vram_mb,
                total_ram_mb: snapshot.total_ram_mb,
                free_ram_mb: snapshot.free_ram_mb,
                cpu_model: Some(cpu_model),
                cpu_threads: Some(cpu_threads),
                recommended_ctx,
                backend: if is_qwen_35b {
                    HardwareBackend::Llamacpp
                } else {
                    HardwareBackend::Ollama
                },
                selected_model: model_to_evaluate,
                selected_ctx: requested_ctx.unwrap_or(recommended_ctx),
                recommended_kv_cache,
                is_kv_cache_runtime_enforced: recommended_kv_cache == KvCacheHint::Turbo4,
                estimated_full_offload_7b,
                measured_gpu_offload_verified: false,
                notes,
            };
        }

        // 2. Apple Silicon detection (darwin only).
        if snapshot.platform == "darwin" || snapshot.platform == "macos" {
            if let Some(brand) = snapshot
                .apple_cpu_brand_stdout
                .as_deref()
                .and_then(parse_apple_silicon_brand)
            {
                let recommended_ctx = if snapshot.total_ram_mb >= 32_000 {
                    32_768
                } else if snapshot.total_ram_mb >= 16_000 {
                    16_384
                } else {
                    8192
                };
                return HardwareProfile {
                    kind: HardwareKind::AppleSilicon,
                    device_name: brand,
                    total_vram_mb: snapshot.total_ram_mb,
                    free_vram_mb: snapshot.free_ram_mb,
                    total_ram_mb: snapshot.total_ram_mb,
                    free_ram_mb: snapshot.free_ram_mb,
                    cpu_model: Some(cpu_model),
                    cpu_threads: Some(cpu_threads),
                    recommended_ctx,
                    backend: HardwareBackend::Ollama,
                    selected_model: model_to_evaluate,
                    selected_ctx: requested_ctx.unwrap_or(recommended_ctx),
                    recommended_kv_cache: KvCacheHint::F16,
                    is_kv_cache_runtime_enforced: false,
                    estimated_full_offload_7b: true,
                    measured_gpu_offload_verified: false,
                    notes: vec![
                        "Unified Memory architecture detected. Metal acceleration active."
                            .to_string(),
                    ],
                };
            }
        }

        // 3. Fallback: CPU only.
        HardwareProfile {
            kind: HardwareKind::Cpu,
            device_name: format!("{cpu_model} ({cpu_threads} cores)"),
            total_vram_mb: 0,
            free_vram_mb: 0,
            total_ram_mb: snapshot.total_ram_mb,
            free_ram_mb: snapshot.free_ram_mb,
            cpu_model: Some(cpu_model),
            cpu_threads: Some(cpu_threads),
            recommended_ctx: 4096,
            backend: HardwareBackend::Cpu,
            selected_model: model_to_evaluate,
            selected_ctx: requested_ctx.unwrap_or(4096),
            recommended_kv_cache: KvCacheHint::Q4_0,
            is_kv_cache_runtime_enforced: false,
            estimated_full_offload_7b: false,
            measured_gpu_offload_verified: false,
            notes: vec![
                "No discrete GPU detected. Clamped context to 4k to maintain responsiveness on CPU."
                    .to_string(),
            ],
        }
    }

    /// Detects the host hardware profile with caching keyed by `selected_model`.
    pub fn get_profile(
        &mut self,
        active_model: Option<&str>,
        requested_ctx: Option<u64>,
    ) -> HardwareProfile {
        let has_default_35b = default_qwen_model_path().is_file();
        let model_to_evaluate =
            active_model
                .filter(|m| !m.is_empty())
                .unwrap_or(if has_default_35b {
                    DEFAULT_QWEN_MODEL_ALIAS
                } else {
                    DEFAULT_FALLBACK_MODEL
                });

        if let Some(cached) = self.cached_profile.as_mut() {
            if cached.selected_model == model_to_evaluate {
                if let Some(ctx) = requested_ctx.filter(|&c| c > 0) {
                    cached.selected_ctx = ctx;
                }
                return cached.clone();
            }
        }

        let snapshot = collect_live_snapshot(has_default_35b);
        let profile = Self::build_profile(&snapshot, Some(model_to_evaluate), requested_ctx);
        self.cached_profile = Some(profile.clone());
        profile
    }

    /// Stateless convenience probe without keeping a persistent detector instance.
    pub fn detect_profile(
        active_model: Option<&str>,
        requested_ctx: Option<u64>,
    ) -> HardwareProfile {
        let mut detector = Self::new();
        detector.get_profile(active_model, requested_ctx)
    }
}

fn collect_live_snapshot(has_default_35b_model: bool) -> SystemProbeSnapshot {
    let mem = get_system_memory(false);
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let cpu_model = detect_cpu_model();
    let platform = std::env::consts::OS.to_string();
    let nvidia_smi_stdout = run_bounded_command(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        NVIDIA_SMI_TIMEOUT,
    );
    let apple_cpu_brand_stdout = if cfg!(target_os = "macos") {
        run_bounded_command(
            "sysctl",
            &["-n", "machdep.cpu.brand_string"],
            SYSCTL_TIMEOUT,
        )
    } else {
        None
    };

    SystemProbeSnapshot {
        total_ram_mb: mem.total_physical_mb,
        free_ram_mb: mem.free_physical_mb,
        cpu_model,
        cpu_threads,
        platform,
        nvidia_smi_stdout,
        apple_cpu_brand_stdout,
        has_default_35b_model,
    }
}

fn detect_cpu_model() -> String {
    if cfg!(target_os = "macos") {
        if let Some(brand) = run_bounded_command(
            "sysctl",
            &["-n", "machdep.cpu.brand_string"],
            SYSCTL_TIMEOUT,
        ) {
            let trimmed = brand.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    if cfg!(target_os = "linux") {
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some((_, val)) = rest.split_once(':') {
                        let trimmed = val.trim();
                        if !trimmed.is_empty() {
                            return trimmed.to_string();
                        }
                    }
                }
            }
        }
    }
    if cfg!(target_os = "windows") {
        if let Ok(id) = std::env::var("PROCESSOR_IDENTIFIER") {
            let trimmed = id.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    "Generic CPU".to_string()
}

/// Runs an external program with explicit argv, zero shell interpolation, bounded
/// wall-clock timeout, and bounded stdout capture.
pub(crate) fn run_bounded_command(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().ok()?;
    let stdout_handle = child.stdout.take()?;

    let reader_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_handle
            .take(MAX_PROBE_OUTPUT_BYTES)
            .read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let bytes = reader_thread.join().ok()?;
    let status = status?;
    if !status.success() {
        return None;
    }
    String::from_utf8(bytes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_snapshot() -> SystemProbeSnapshot {
        SystemProbeSnapshot {
            total_ram_mb: 32_768,
            free_ram_mb: 24_000,
            cpu_model: "AMD Ryzen 7 7840HS".to_string(),
            cpu_threads: 16,
            platform: "win32".to_string(),
            nvidia_smi_stdout: None,
            apple_cpu_brand_stdout: None,
            has_default_35b_model: false,
        }
    }

    #[test]
    fn parses_nvidia_smi_csv_and_rejects_malformed() {
        let parsed = parse_nvidia_smi_output("NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 5620\n")
            .expect("valid nvidia-smi line");
        assert_eq!(parsed.name, "NVIDIA GeForce RTX 4050 Laptop GPU");
        assert_eq!(parsed.total_vram_mb, 6141);
        assert_eq!(parsed.free_vram_mb, 5620);

        assert!(parse_nvidia_smi_output("").is_none());
        assert!(parse_nvidia_smi_output("only,two").is_none());
        assert!(parse_nvidia_smi_output(", 6141, 5620").is_none());
    }

    #[test]
    fn builds_nvidia_6gb_qwen35b_and_7b_profiles_truthfully() {
        let mut snap = base_snapshot();
        snap.nvidia_smi_stdout = Some("RTX 4050 Laptop GPU, 6141, 5600".to_string());

        let qwen = HardwareDetector::build_profile(&snap, Some("qwen3.6:35b-a3b"), None);
        assert_eq!(qwen.kind, HardwareKind::Nvidia);
        assert_eq!(qwen.backend, HardwareBackend::Llamacpp);
        assert_eq!(qwen.recommended_ctx, 262_144);
        assert_eq!(qwen.selected_ctx, 262_144);
        assert_eq!(qwen.recommended_kv_cache, KvCacheHint::Turbo4);
        assert!(qwen.is_kv_cache_runtime_enforced);
        assert!(qwen.estimated_full_offload_7b);
        assert!(!qwen.measured_gpu_offload_verified);
        assert!(qwen.notes.iter().any(|n| n.contains("262K")));

        let dense = HardwareDetector::build_profile(&snap, Some("qwen3.5:9b"), Some(4096));
        assert_eq!(dense.backend, HardwareBackend::Ollama);
        assert_eq!(dense.recommended_ctx, 8192);
        assert_eq!(dense.selected_ctx, 4096);
        assert_eq!(dense.recommended_kv_cache, KvCacheHint::F16);
        assert!(!dense.is_kv_cache_runtime_enforced);
    }

    #[test]
    fn builds_nvidia_8gb_10gb_and_12gb_plus_tiers() {
        let mut snap = base_snapshot();
        snap.nvidia_smi_stdout = Some("RTX 4060, 8192, 7200".to_string());
        let p8 = HardwareDetector::build_profile(&snap, Some("test"), None);
        assert_eq!(p8.recommended_ctx, 16_384);

        snap.nvidia_smi_stdout = Some("RTX 3080, 10240, 9000".to_string());
        let p10 = HardwareDetector::build_profile(&snap, Some("test"), None);
        assert_eq!(p10.recommended_ctx, 16_384);

        snap.nvidia_smi_stdout = Some("RTX 4080, 16384, 15000".to_string());
        let p16 = HardwareDetector::build_profile(&snap, Some("test"), None);
        assert_eq!(p16.recommended_ctx, 32_768);

        for vram in [
            "RTX 4060, 8192, 7200",
            "RTX 3080, 10240, 9000",
            "RTX 4080, 16384, 15000",
        ] {
            snap.nvidia_smi_stdout = Some(vram.to_string());
            let qwen = HardwareDetector::build_profile(&snap, Some("qwen3.6:35b-a3b"), None);
            assert_eq!(qwen.recommended_ctx, 262_144, "unexpected ctx for {vram}");
            assert_eq!(
                qwen.recommended_kv_cache,
                KvCacheHint::Turbo4,
                "unexpected kv for {vram}"
            );
        }
    }

    #[test]
    fn builds_apple_silicon_and_cpu_fallback_profiles() {
        let mut mac = base_snapshot();
        mac.platform = "darwin".to_string();
        mac.apple_cpu_brand_stdout = Some("Apple M3 Max\n".to_string());
        mac.total_ram_mb = 36_864;
        let p_mac = HardwareDetector::build_profile(&mac, Some("qwen3.5:9b"), None);
        assert_eq!(p_mac.kind, HardwareKind::AppleSilicon);
        assert_eq!(p_mac.device_name, "Apple M3 Max");
        assert_eq!(p_mac.total_vram_mb, 36_864);
        assert_eq!(p_mac.recommended_ctx, 32_768);
        assert_eq!(p_mac.backend, HardwareBackend::Ollama);

        mac.total_ram_mb = 16_384;
        assert_eq!(
            HardwareDetector::build_profile(&mac, Some("m"), None).recommended_ctx,
            16_384
        );
        mac.total_ram_mb = 8192;
        assert_eq!(
            HardwareDetector::build_profile(&mac, Some("m"), None).recommended_ctx,
            8192
        );

        let cpu = HardwareDetector::build_profile(&base_snapshot(), Some("m"), None);
        assert_eq!(cpu.kind, HardwareKind::Cpu);
        assert_eq!(cpu.backend, HardwareBackend::Cpu);
        assert_eq!(cpu.recommended_ctx, 4096);
        assert_eq!(cpu.recommended_kv_cache, KvCacheHint::Q4_0);
        assert!(!cpu.estimated_full_offload_7b);
        assert!(!cpu.measured_gpu_offload_verified);
        assert!(cpu.device_name.contains("16 cores"));
    }

    #[test]
    fn live_get_profile_returns_truthful_fields_without_panicking() {
        let mut detector = HardwareDetector::new();
        let profile = detector.get_profile(Some("qwen3.5:9b"), Some(8192));
        assert!(profile.recommended_ctx > 0);
        assert_eq!(profile.selected_model, "qwen3.5:9b");
        assert_eq!(profile.selected_ctx, 8192);
        assert!(!profile.notes.is_empty());
        assert!(!profile.measured_gpu_offload_verified);
        let serialized = serde_json::to_value(&profile).expect("serialize profile");
        assert!(serialized.get("type").is_some());
        assert!(serialized.get("estimatedFullOffload7B").is_some());
    }
}

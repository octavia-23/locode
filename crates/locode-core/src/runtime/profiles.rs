//! Inference profiles, hardware-adaptive profile selection, and harness execution profiles.
//!
//! Faithful port of `src/runtime/profiles.ts`.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::config::home_dir;
use crate::hardware::HardwareProfile;

/// Default alias used for the managed Qwen3.6 35B-A3B model.
pub const DEFAULT_QWEN_MODEL_ALIAS: &str = "locode-qwen35b-a3b";

/// Named llama.cpp inference presets matching `InferenceProfileName` in TS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InferenceProfileName {
    UltraContext,
    Performance,
    LargeContext,
    Balanced,
    Custom,
}

/// Supported KV cache quantization types matching `KvType` in `src/runtime/profiles.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvType {
    Turbo4,
    Turbo3,
    Turbo2,
    F16,
    #[serde(rename = "q8_0")]
    Q8_0,
    #[serde(rename = "q4_0")]
    Q4_0,
    #[serde(rename = "q5_1")]
    Q5_1,
    #[serde(rename = "q5_0")]
    Q5_0,
    Bf16,
}

/// Reasoning mode for llama-server invocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningMode {
    On,
    Off,
    Auto,
}

/// `--reasoning-format` setting for llama-server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningFormat {
    None,
    Deepseek,
    Qwen,
}

/// Resolved runtime configuration for llama.cpp matching `LlamaRuntimeConfig`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LlamaRuntimeConfig {
    pub profile_name: InferenceProfileName,
    pub model_path: String,
    pub model_alias: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_path: Option<String>,
    pub host: String,
    pub port: u16,
    pub auto_port: bool,
    pub auto_start: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub managed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra_args: Option<Vec<String>>,
    pub context_size: u64,
    pub n_cpu_moe: u32,
    pub n_gpu_layers: u32,
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub flash_attention: bool,
    pub cache_type_k: KvType,
    pub cache_type_v: KvType,
    pub no_mmap: bool,
    pub mlock: bool,
    pub threads: u32,
    pub jinja: bool,
    pub cache_reuse: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_format: Option<ReasoningFormat>,
}

/// Partial overrides accepted by [`resolve_profile_config`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlamaRuntimeOverrides {
    pub profile_name: Option<InferenceProfileName>,
    pub model_path: Option<String>,
    pub model_alias: Option<String>,
    pub server_path: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub auto_port: Option<bool>,
    pub auto_start: Option<bool>,
    pub managed: Option<bool>,
    pub device: Option<String>,
    pub mmproj_path: Option<String>,
    pub reasoning: Option<ReasoningMode>,
    pub reasoning_budget: Option<i64>,
    pub extra_args: Option<Vec<String>>,
    pub context_size: Option<u64>,
    pub n_cpu_moe: Option<u32>,
    pub n_gpu_layers: Option<u32>,
    pub batch_size: Option<u32>,
    pub ubatch_size: Option<u32>,
    pub flash_attention: Option<bool>,
    pub cache_type_k: Option<KvType>,
    pub cache_type_v: Option<KvType>,
    pub no_mmap: Option<bool>,
    pub mlock: Option<bool>,
    pub threads: Option<u32>,
    pub jinja: Option<bool>,
    pub cache_reuse: Option<u32>,
    pub reasoning_format: Option<ReasoningFormat>,
}

/// Returns the default Qwen3.6 35B-A3B model path using `LOCODE_MODEL_PATH` or the
/// user's home directory (never a hardcoded personal path).
pub fn default_qwen_model_path() -> PathBuf {
    if let Some(env_path) = std::env::var_os("LOCODE_MODEL_PATH").filter(|v| !v.is_empty()) {
        return PathBuf::from(env_path);
    }
    let home = home_dir().unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache")
        .join("huggingface")
        .join("hub")
        .join("models--HauhauCS--Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf")
}

/// Returns the partial preset defaults matching `INFERENCE_PROFILES[name]` in TS.
pub fn inference_profile_defaults(name: InferenceProfileName) -> LlamaRuntimeOverrides {
    match name {
        InferenceProfileName::UltraContext => LlamaRuntimeOverrides {
            profile_name: Some(InferenceProfileName::UltraContext),
            context_size: Some(262_144),
            n_cpu_moe: Some(34),
            n_gpu_layers: Some(999),
            batch_size: Some(2048),
            ubatch_size: Some(512),
            flash_attention: Some(true),
            cache_type_k: Some(KvType::Turbo4),
            cache_type_v: Some(KvType::Turbo3),
            no_mmap: Some(true),
            mlock: Some(true),
            threads: Some(12),
            jinja: Some(true),
            cache_reuse: Some(256),
            reasoning_format: Some(ReasoningFormat::None),
            ..Default::default()
        },
        InferenceProfileName::Performance => LlamaRuntimeOverrides {
            profile_name: Some(InferenceProfileName::Performance),
            context_size: Some(32_768),
            n_cpu_moe: Some(24),
            n_gpu_layers: Some(999),
            batch_size: Some(2048),
            ubatch_size: Some(512),
            flash_attention: Some(true),
            cache_type_k: Some(KvType::Q4_0),
            cache_type_v: Some(KvType::Q4_0),
            no_mmap: Some(true),
            mlock: Some(true),
            threads: Some(12),
            jinja: Some(true),
            cache_reuse: Some(256),
            reasoning_format: Some(ReasoningFormat::None),
            ..Default::default()
        },
        InferenceProfileName::LargeContext => LlamaRuntimeOverrides {
            profile_name: Some(InferenceProfileName::LargeContext),
            context_size: Some(131_072),
            n_cpu_moe: Some(24),
            n_gpu_layers: Some(999),
            batch_size: Some(2048),
            ubatch_size: Some(512),
            flash_attention: Some(true),
            cache_type_k: Some(KvType::Turbo4),
            cache_type_v: Some(KvType::Turbo4),
            no_mmap: Some(true),
            mlock: Some(true),
            threads: Some(12),
            jinja: Some(true),
            cache_reuse: Some(256),
            reasoning_format: Some(ReasoningFormat::None),
            ..Default::default()
        },
        InferenceProfileName::Balanced => LlamaRuntimeOverrides {
            profile_name: Some(InferenceProfileName::Balanced),
            context_size: Some(65_536),
            n_cpu_moe: Some(28),
            n_gpu_layers: Some(999),
            batch_size: Some(1024),
            ubatch_size: Some(256),
            flash_attention: Some(true),
            cache_type_k: Some(KvType::Q8_0),
            cache_type_v: Some(KvType::Q8_0),
            no_mmap: Some(false),
            mlock: Some(false),
            threads: Some(8),
            jinja: Some(true),
            cache_reuse: Some(256),
            reasoning_format: Some(ReasoningFormat::None),
            ..Default::default()
        },
        InferenceProfileName::Custom => LlamaRuntimeOverrides {
            profile_name: Some(InferenceProfileName::Custom),
            ..Default::default()
        },
    }
}

/// Resolves a full runtime configuration using process environment defaults.
pub fn resolve_profile_config(
    profile_name: InferenceProfileName,
    overrides: Option<&LlamaRuntimeOverrides>,
) -> LlamaRuntimeConfig {
    resolve_profile_config_with_env(profile_name, overrides, |key| std::env::var(key).ok())
}

/// Resolves a full runtime configuration with an injectable environment lookup.
pub fn resolve_profile_config_with_env<F>(
    profile_name: InferenceProfileName,
    overrides: Option<&LlamaRuntimeOverrides>,
    env: F,
) -> LlamaRuntimeConfig
where
    F: Fn(&str) -> Option<String>,
{
    let base = inference_profile_defaults(profile_name);
    let ov = overrides.cloned().unwrap_or_default();

    let default_model_path = env("LOCODE_LOCAL_MODEL_PATH")
        .filter(|v| !v.is_empty())
        .or_else(|| env("LOCODE_MODEL_PATH").filter(|v| !v.is_empty()))
        .unwrap_or_else(|| default_qwen_model_path().to_string_lossy().into_owned());
    let default_server_path = env("LOCODE_LLAMA_SERVER_PATH").filter(|v| !v.is_empty());
    let default_port = env("LOCODE_LOCAL_MODEL_PORT")
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(8081);
    let default_auto_start = env("LOCODE_LOCAL_MODEL_AUTO_START").as_deref() != Some("false");

    LlamaRuntimeConfig {
        profile_name: ov
            .profile_name
            .or(base.profile_name)
            .unwrap_or(profile_name),
        model_path: ov
            .model_path
            .or(base.model_path)
            .unwrap_or(default_model_path),
        model_alias: ov
            .model_alias
            .or(base.model_alias)
            .unwrap_or_else(|| DEFAULT_QWEN_MODEL_ALIAS.to_string()),
        server_path: ov.server_path.or(base.server_path).or(default_server_path),
        host: ov
            .host
            .or(base.host)
            .unwrap_or_else(|| "127.0.0.1".to_string()),
        port: ov.port.or(base.port).unwrap_or(default_port),
        auto_port: ov.auto_port.or(base.auto_port).unwrap_or(true),
        auto_start: ov
            .auto_start
            .or(base.auto_start)
            .unwrap_or(default_auto_start),
        managed: ov.managed.or(base.managed),
        device: ov.device.or(base.device),
        mmproj_path: ov.mmproj_path.or(base.mmproj_path),
        reasoning: ov.reasoning.or(base.reasoning),
        reasoning_budget: ov.reasoning_budget.or(base.reasoning_budget),
        extra_args: ov.extra_args.or(base.extra_args),
        context_size: ov.context_size.or(base.context_size).unwrap_or(65_536),
        n_cpu_moe: ov.n_cpu_moe.or(base.n_cpu_moe).unwrap_or(28),
        n_gpu_layers: ov.n_gpu_layers.or(base.n_gpu_layers).unwrap_or(999),
        batch_size: ov.batch_size.or(base.batch_size).unwrap_or(1024),
        ubatch_size: ov.ubatch_size.or(base.ubatch_size).unwrap_or(256),
        flash_attention: ov.flash_attention.or(base.flash_attention).unwrap_or(true),
        cache_type_k: ov
            .cache_type_k
            .or(base.cache_type_k)
            .unwrap_or(KvType::Q8_0),
        cache_type_v: ov
            .cache_type_v
            .or(base.cache_type_v)
            .unwrap_or(KvType::Q8_0),
        no_mmap: ov.no_mmap.or(base.no_mmap).unwrap_or(false),
        mlock: ov.mlock.or(base.mlock).unwrap_or(false),
        threads: ov.threads.or(base.threads).unwrap_or(8),
        jinja: ov.jinja.or(base.jinja).unwrap_or(true),
        cache_reuse: ov.cache_reuse.or(base.cache_reuse).unwrap_or(256),
        reasoning_format: Some(
            ov.reasoning_format
                .or(base.reasoning_format)
                .unwrap_or(ReasoningFormat::None),
        ),
    }
}

/// Hardware-adaptive profile mapper matching `resolveProfileForHardware` in TS:
/// - `< 10240 MB` effective VRAM/unified RAM -> `performance` (32768, `q4_0` KV)
/// - `10240..=24576 MB` -> `balanced` (65536, `q8_0` KV)
/// - `24577..=49152 MB` -> `large-context` (131072, `turbo4` KV)
/// - `> 49152 MB` -> `ultra-context` (262144, `turbo4`/`turbo3` KV)
pub fn resolve_profile_for_hardware(
    profile: &HardwareProfile,
    overrides: Option<&LlamaRuntimeOverrides>,
) -> LlamaRuntimeConfig {
    let effective_memory_mb = if profile.total_vram_mb > 0 {
        profile.total_vram_mb
    } else {
        profile.total_ram_mb
    };

    let selected = if effective_memory_mb < 10_240 {
        InferenceProfileName::Performance
    } else if effective_memory_mb <= 24_576 {
        InferenceProfileName::Balanced
    } else if effective_memory_mb <= 49_152 {
        InferenceProfileName::LargeContext
    } else {
        InferenceProfileName::UltraContext
    };

    resolve_profile_config(selected, overrides)
}

/// Execution mode for unified local/cloud harness profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProfileMode {
    Local,
    Cloud,
    Hybrid,
}

/// Privacy controls enforced by the execution profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrivacyPolicy {
    pub allow_full_repo_context: bool,
    pub allow_web_access: bool,
    pub redact_secrets: bool,
}

/// Partial override for [`PrivacyPolicy`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrivacyPolicyOverride {
    pub allow_full_repo_context: Option<bool>,
    pub allow_web_access: Option<bool>,
    pub redact_secrets: Option<bool>,
}

/// Cost guardrails for cloud/hybrid execution profiles.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CostPolicy {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_cost_per_turn: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alert_on_cost_threshold: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub require_confirmation_above_cost: Option<f64>,
}

/// Unified local/cloud/hybrid execution profile matching `HarnessExecutionProfile`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HarnessExecutionProfile {
    pub name: String,
    pub mode: ProfileMode,
    pub safety_ceiling: u32,
    pub max_exploration_reads: u32,
    pub force_mutation_after_reads: bool,
    pub allow_parallel_tools: bool,
    pub enable_thinking: bool,
    pub privacy_policy: PrivacyPolicy,
    pub cost_policy: CostPolicy,
    pub timeout_ms: u64,
}

/// Partial overrides for [`resolve_execution_profile`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HarnessExecutionProfileOverrides {
    pub name: Option<String>,
    pub mode: Option<ProfileMode>,
    pub safety_ceiling: Option<u32>,
    pub max_exploration_reads: Option<u32>,
    pub force_mutation_after_reads: Option<bool>,
    pub allow_parallel_tools: Option<bool>,
    pub enable_thinking: Option<bool>,
    pub privacy_policy: Option<PrivacyPolicyOverride>,
    pub cost_policy: Option<CostPolicy>,
    pub timeout_ms: Option<u64>,
}

pub fn local_conservative_profile() -> HarnessExecutionProfile {
    HarnessExecutionProfile {
        name: "local-conservative".to_string(),
        mode: ProfileMode::Local,
        safety_ceiling: 60,
        max_exploration_reads: 12,
        force_mutation_after_reads: false,
        allow_parallel_tools: false,
        enable_thinking: false,
        privacy_policy: PrivacyPolicy {
            allow_full_repo_context: true,
            allow_web_access: true,
            redact_secrets: false,
        },
        cost_policy: CostPolicy::default(),
        timeout_ms: 600_000,
    }
}

pub fn local_turbo_profile() -> HarnessExecutionProfile {
    HarnessExecutionProfile {
        name: "local-turbo".to_string(),
        mode: ProfileMode::Local,
        safety_ceiling: 60,
        max_exploration_reads: 8,
        force_mutation_after_reads: true,
        allow_parallel_tools: false,
        enable_thinking: false,
        privacy_policy: PrivacyPolicy {
            allow_full_repo_context: true,
            allow_web_access: true,
            redact_secrets: false,
        },
        cost_policy: CostPolicy::default(),
        timeout_ms: 600_000,
    }
}

pub fn cloud_frontier_profile() -> HarnessExecutionProfile {
    HarnessExecutionProfile {
        name: "cloud-frontier".to_string(),
        mode: ProfileMode::Cloud,
        safety_ceiling: 100,
        max_exploration_reads: 25,
        force_mutation_after_reads: false,
        allow_parallel_tools: true,
        enable_thinking: true,
        privacy_policy: PrivacyPolicy {
            allow_full_repo_context: false,
            allow_web_access: true,
            redact_secrets: true,
        },
        cost_policy: CostPolicy {
            max_cost_per_turn: Some(2.0),
            alert_on_cost_threshold: Some(true),
            require_confirmation_above_cost: None,
        },
        timeout_ms: 600_000,
    }
}

pub fn hybrid_profile() -> HarnessExecutionProfile {
    HarnessExecutionProfile {
        name: "hybrid".to_string(),
        mode: ProfileMode::Hybrid,
        safety_ceiling: 75,
        max_exploration_reads: 6,
        force_mutation_after_reads: true,
        allow_parallel_tools: false,
        enable_thinking: false,
        privacy_policy: PrivacyPolicy {
            allow_full_repo_context: false,
            allow_web_access: true,
            redact_secrets: true,
        },
        cost_policy: CostPolicy {
            max_cost_per_turn: Some(1.0),
            alert_on_cost_threshold: Some(true),
            require_confirmation_above_cost: None,
        },
        timeout_ms: 600_000,
    }
}

/// Resolves an execution profile starting from `cloud-frontier` or `local-conservative`.
pub fn resolve_execution_profile(
    is_cloud: bool,
    custom_profile: Option<&HarnessExecutionProfileOverrides>,
    privacy_override: Option<&PrivacyPolicyOverride>,
) -> HarnessExecutionProfile {
    let base = if is_cloud {
        cloud_frontier_profile()
    } else {
        local_conservative_profile()
    };

    let Some(custom) = custom_profile else {
        let Some(po) = privacy_override else {
            return base;
        };
        return HarnessExecutionProfile {
            privacy_policy: PrivacyPolicy {
                allow_full_repo_context: po
                    .allow_full_repo_context
                    .unwrap_or(base.privacy_policy.allow_full_repo_context),
                allow_web_access: po
                    .allow_web_access
                    .unwrap_or(base.privacy_policy.allow_web_access),
                redact_secrets: po
                    .redact_secrets
                    .unwrap_or(base.privacy_policy.redact_secrets),
            },
            ..base
        };
    };

    let c_priv = custom.privacy_policy.unwrap_or_default();
    let p_ov = privacy_override.copied().unwrap_or_default();
    let c_cost = custom.cost_policy.clone().unwrap_or_default();

    HarnessExecutionProfile {
        name: custom.name.clone().unwrap_or(base.name),
        mode: custom.mode.unwrap_or(base.mode),
        safety_ceiling: custom.safety_ceiling.unwrap_or(base.safety_ceiling),
        max_exploration_reads: custom
            .max_exploration_reads
            .unwrap_or(base.max_exploration_reads),
        force_mutation_after_reads: custom
            .force_mutation_after_reads
            .unwrap_or(base.force_mutation_after_reads),
        allow_parallel_tools: custom
            .allow_parallel_tools
            .unwrap_or(base.allow_parallel_tools),
        enable_thinking: custom.enable_thinking.unwrap_or(base.enable_thinking),
        privacy_policy: PrivacyPolicy {
            allow_full_repo_context: p_ov
                .allow_full_repo_context
                .or(c_priv.allow_full_repo_context)
                .unwrap_or(base.privacy_policy.allow_full_repo_context),
            allow_web_access: p_ov
                .allow_web_access
                .or(c_priv.allow_web_access)
                .unwrap_or(base.privacy_policy.allow_web_access),
            redact_secrets: p_ov
                .redact_secrets
                .or(c_priv.redact_secrets)
                .unwrap_or(base.privacy_policy.redact_secrets),
        },
        cost_policy: CostPolicy {
            max_cost_per_turn: c_cost
                .max_cost_per_turn
                .or(base.cost_policy.max_cost_per_turn),
            alert_on_cost_threshold: c_cost
                .alert_on_cost_threshold
                .or(base.cost_policy.alert_on_cost_threshold),
            require_confirmation_above_cost: c_cost
                .require_confirmation_above_cost
                .or(base.cost_policy.require_confirmation_above_cost),
        },
        timeout_ms: custom.timeout_ms.unwrap_or(base.timeout_ms),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{HardwareBackend, HardwareKind, KvCacheHint};

    fn make_hw(kind: HardwareKind, total_vram_mb: u64, total_ram_mb: u64) -> HardwareProfile {
        HardwareProfile {
            kind,
            device_name: "test".to_string(),
            total_vram_mb,
            free_vram_mb: total_vram_mb.saturating_sub(1000),
            total_ram_mb,
            free_ram_mb: total_ram_mb.saturating_sub(4000),
            cpu_model: None,
            cpu_threads: None,
            recommended_ctx: 8192,
            backend: HardwareBackend::Llamacpp,
            selected_model: "test".to_string(),
            selected_ctx: 8192,
            recommended_kv_cache: KvCacheHint::F16,
            is_kv_cache_runtime_enforced: false,
            estimated_full_offload_7b: true,
            measured_gpu_offload_verified: false,
            notes: Vec::new(),
        }
    }

    #[test]
    fn preset_defaults_match_typescript_profiles() {
        let ultra = inference_profile_defaults(InferenceProfileName::UltraContext);
        assert_eq!(ultra.context_size, Some(262_144));
        assert_eq!(ultra.n_cpu_moe, Some(34));
        assert_eq!(ultra.cache_type_k, Some(KvType::Turbo4));
        assert_eq!(ultra.cache_type_v, Some(KvType::Turbo3));

        let perf = inference_profile_defaults(InferenceProfileName::Performance);
        assert_eq!(perf.context_size, Some(32_768));
        assert_eq!(perf.n_cpu_moe, Some(24));
        assert_eq!(perf.cache_type_k, Some(KvType::Q4_0));
        assert_eq!(perf.cache_type_v, Some(KvType::Q4_0));

        let large = inference_profile_defaults(InferenceProfileName::LargeContext);
        assert_eq!(large.context_size, Some(131_072));
        assert_eq!(large.cache_type_k, Some(KvType::Turbo4));

        let balanced = inference_profile_defaults(InferenceProfileName::Balanced);
        assert_eq!(balanced.context_size, Some(65_536));
        assert_eq!(balanced.cache_type_k, Some(KvType::Q8_0));
        assert_eq!(balanced.cache_type_v, Some(KvType::Q8_0));
    }

    #[test]
    fn resolves_hardware_memory_tiers_deterministically() {
        let p8 = resolve_profile_for_hardware(&make_hw(HardwareKind::Nvidia, 8192, 32_768), None);
        assert_eq!(p8.profile_name, InferenceProfileName::Performance);
        assert_eq!(p8.context_size, 32_768);
        assert_eq!(p8.cache_type_k, KvType::Q4_0);

        let p16 =
            resolve_profile_for_hardware(&make_hw(HardwareKind::Nvidia, 16_384, 32_768), None);
        assert_eq!(p16.profile_name, InferenceProfileName::Balanced);
        assert_eq!(p16.context_size, 65_536);
        assert_eq!(p16.cache_type_k, KvType::Q8_0);

        let p32 = resolve_profile_for_hardware(
            &make_hw(HardwareKind::AppleSilicon, 32_768, 32_768),
            None,
        );
        assert_eq!(p32.profile_name, InferenceProfileName::LargeContext);
        assert_eq!(p32.context_size, 131_072);

        let p64 = resolve_profile_for_hardware(
            &make_hw(HardwareKind::AppleSilicon, 65_536, 65_536),
            None,
        );
        assert_eq!(p64.profile_name, InferenceProfileName::UltraContext);
        assert_eq!(p64.context_size, 262_144);

        // CPU fallback uses total_ram_mb when total_vram_mb == 0.
        let p_cpu = resolve_profile_for_hardware(&make_hw(HardwareKind::Cpu, 0, 16_384), None);
        assert_eq!(p_cpu.profile_name, InferenceProfileName::Balanced);
    }

    #[test]
    fn env_lookup_and_overrides_apply_cleanly() {
        let cfg = resolve_profile_config_with_env(
            InferenceProfileName::Performance,
            Some(&LlamaRuntimeOverrides {
                context_size: Some(16_384),
                ..Default::default()
            }),
            |key| match key {
                "LOCODE_LOCAL_MODEL_PORT" => Some("9090".to_string()),
                "LOCODE_LOCAL_MODEL_AUTO_START" => Some("false".to_string()),
                "LOCODE_LOCAL_MODEL_PATH" => Some("/models/custom.gguf".to_string()),
                _ => None,
            },
        );
        assert_eq!(cfg.context_size, 16_384);
        assert_eq!(cfg.port, 9090);
        assert!(!cfg.auto_start);
        assert_eq!(cfg.model_path, "/models/custom.gguf");
        assert_eq!(cfg.model_alias, DEFAULT_QWEN_MODEL_ALIAS);
    }

    #[test]
    fn execution_profiles_match_budgets_and_privacy_overrides() {
        let lc = local_conservative_profile();
        assert_eq!(lc.safety_ceiling, 60);
        assert_eq!(lc.max_exploration_reads, 12);
        assert!(!lc.force_mutation_after_reads);
        assert!(!lc.allow_parallel_tools);

        let lt = local_turbo_profile();
        assert_eq!(lt.safety_ceiling, 60);
        assert_eq!(lt.max_exploration_reads, 8);
        assert!(lt.force_mutation_after_reads);

        let cf = cloud_frontier_profile();
        assert_eq!(cf.safety_ceiling, 100);
        assert_eq!(cf.max_exploration_reads, 25);
        assert!(!cf.force_mutation_after_reads);
        assert!(cf.allow_parallel_tools);
        assert!(!cf.privacy_policy.allow_full_repo_context);

        let hy = hybrid_profile();
        assert_eq!(hy.safety_ceiling, 75);
        assert_eq!(hy.max_exploration_reads, 6);

        let overridden = resolve_execution_profile(
            false,
            None,
            Some(&PrivacyPolicyOverride {
                allow_web_access: Some(false),
                redact_secrets: Some(true),
                allow_full_repo_context: None,
            }),
        );
        assert!(overridden.privacy_policy.allow_full_repo_context);
        assert!(!overridden.privacy_policy.allow_web_access);
        assert!(overridden.privacy_policy.redact_secrets);
    }
}

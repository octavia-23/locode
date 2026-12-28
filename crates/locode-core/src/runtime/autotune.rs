//! Faithful port of `desktop/autotune.ts` and recovery-ladder / degraded LKG
//! self-healing from `desktop/local.ts`: launch planning, dense FFN tensor-spill
//! (`-ot`) fallback, `--n-cpu-moe` placement, hybrid memory flags, KV fallback
//! ladder, candidate scoring/benchmarking, and degraded LKG deferral.

use crate::desktop_store::memory::{
    estimate_load_memory, estimate_safe_gpu_layers, preset_for_mode, resolve_optimal_threads,
    HardwareBudget, MemoryEstimate, MemoryEstimateInput, MemoryRisk, OffloadStrategy,
    OptimizationMode, TensorLayoutSummary,
};
use crate::runtime::calibration::{LazyMode, LoadMode, WorkingConfig};
use crate::runtime::catalog::{
    build_kv_fallback_plan, normalize_engine_config, resolve_flash_attn_compatibility,
    EngineConfig, KvType, NormalizedEngineConfig, SpeculativeMode,
};
use crate::runtime::recommendations::GgufArchitectureHint;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const DEFAULT_AGENT_CACHE_REUSE: usize = 256;

/// Narrow runtime-capabilities snapshot matching `desktop/local.ts::ServerCapabilities`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerCapabilities {
    pub binary_path: String,
    pub probed: bool,
    pub n_cpu_moe: bool,
    pub override_tensor: bool,
    pub flash_attn: bool,
    pub cache_type_k: bool,
    pub cache_type_v: bool,
    pub cache_reuse: bool,
    pub slot_prompt_similarity: bool,
    pub mmap: bool,
    pub mlock: bool,
    pub fit: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lazy_mode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_repack: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_ram: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_cache_fit: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ple: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_type: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_simple: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_mtp: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_draft_n_max: Option<bool>,
}

/// Narrow tensor-override planner types matching `desktop/tensors.ts`.
/// Coordinator can delegate directly to `runtime::tensors` after merge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorOverridePlanInput {
    pub weights_mb: f64,
    pub total_layers: usize,
    pub vram_budget_mb: f64,
    pub fixed_gpu_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<TensorLayoutSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feed_forward_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_head_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_head_count_kv: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_moe: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TensorOverrideSource {
    Layout,
    Estimated,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorOverridePlan {
    pub args: Vec<String>,
    pub patterns: Vec<String>,
    pub spilled_layers: Vec<usize>,
    pub spilled_mb: f64,
    pub estimated_gpu_mb: f64,
    pub kept_gpu_weights_mb: f64,
    pub fits_vram: bool,
    pub source: TensorOverrideSource,
}

/// Delegates to `runtime::tensors::format_layer_alternation`.
pub fn format_layer_alternation(layers: &[usize]) -> String {
    crate::runtime::tensors::format_layer_alternation(layers)
}

/// Delegates dense FFN `-ot` tensor-spill planning to `runtime::tensors::plan_tensor_overrides`.
pub fn plan_tensor_overrides(input: &TensorOverridePlanInput) -> Option<TensorOverridePlan> {
    let layout = input
        .layout
        .as_ref()
        .map(|l| crate::runtime::tensors::TensorLayout {
            count: l.count as u64,
            bytes: l.bytes.max(0.0) as u64,
            experts: l.experts.max(0.0) as u64,
            layers: l.layers.iter().map(|&v| v.max(0.0) as u64).collect(),
            routed: l.routed.iter().map(|&v| v.max(0.0) as u64).collect(),
            ffn: l
                .ffn
                .as_ref()
                .map(|vec| vec.iter().map(|&v| v.max(0.0) as u64).collect()),
            groups: l
                .groups
                .iter()
                .map(|(k, &v)| (k.clone(), v.max(0.0) as u64))
                .collect(),
            types: l
                .types
                .iter()
                .map(|(k, &v)| (k.clone(), v.max(0.0) as u64))
                .collect(),
        });
    let plan = crate::runtime::tensors::plan_tensor_overrides(
        &crate::runtime::tensors::TensorOverridePlanInput {
            weights_mb: input.weights_mb,
            total_layers: input.total_layers,
            vram_budget_mb: input.vram_budget_mb,
            fixed_gpu_mb: input.fixed_gpu_mb,
            layout,
            embedding_length: input.embedding_length.map(|v| v as u64),
            feed_forward_length: input.feed_forward_length.map(|v| v as u64),
            attention_head_count: input.attention_head_count.map(|v| v as u64),
            attention_head_count_kv: input.attention_head_count_kv.map(|v| v as u64),
            key_length: input.key_length.map(|v| v as u64),
            value_length: input.value_length.map(|v| v as u64),
            is_moe: input.is_moe,
        },
    )?;
    Some(TensorOverridePlan {
        args: plan.args,
        patterns: plan.patterns,
        spilled_layers: plan.spilled_layers,
        spilled_mb: plan.spilled_mb,
        estimated_gpu_mb: plan.estimated_gpu_mb,
        kept_gpu_weights_mb: plan.kept_gpu_weights_mb,
        fits_vram: plan.fits_vram,
        source: match plan.source {
            crate::runtime::tensors::TensorOverrideSource::Layout => TensorOverrideSource::Layout,
            crate::runtime::tensors::TensorOverrideSource::Estimated => {
                TensorOverrideSource::Estimated
            }
        },
    })
}

fn to_override_rules(args: &[String]) -> Vec<String> {
    let mut rules = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-ot" {
            if let Some(val) = args.get(i + 1) {
                rules.push(val.clone());
                i += 1;
            }
        }
        i += 1;
    }
    rules
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareDeviceInfo {
    pub id: String,
    pub name: String,
    pub total_mb: f64,
    pub free_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_path: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchHardwareInfo {
    pub total_ram_mb: f64,
    pub available_ram_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_free_mb: Option<f64>,
    pub total_vram_mb: f64,
    pub free_vram_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default)]
    pub is_unified_memory: bool,
    pub logical_cores: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OptimalLaunchPlanInput {
    pub hardware: LaunchHardwareInfo,
    pub model_size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch: Option<GgufArchitectureHint>,
    pub context_size: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_context: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<ServerCapabilities>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorSpillLaunchPlan {
    pub backend: String,
    pub n_gpu_layers: usize,
    pub cpu_moe_layers: usize,
    pub context_size: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<KvType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<KvType>,
    pub batch_size: usize,
    pub ubatch_size: usize,
    pub threads: usize,
    pub flash_attn: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_reuse: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lazy_mode: Option<LazyMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<LoadMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_repack: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_ram: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit_off: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_type: Option<SpeculativeMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_draft_max: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_overrides: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spilled_ffn_layers: Option<usize>,
    pub strategy: OffloadStrategy,
    pub estimate: MemoryEstimate,
    pub extra_args: Vec<String>,
    pub explanation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutotuneCandidate {
    #[serde(flatten)]
    pub plan: TensorSpillLaunchPlan,
    pub id: String,
    pub label: String,
    pub heuristic_score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured_prefill: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured_decode: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured_score: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkTiming {
    pub prefill: f64,
    pub decode: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutotuneResult {
    pub best: AutotuneCandidate,
    pub candidates: Vec<AutotuneCandidate>,
    pub benchmarked: usize,
}

#[derive(Debug, Clone, Default)]
pub struct RuntimeExtraArgOptions {
    pub batch_size: usize,
    pub ubatch_size: usize,
    pub flash_attn: bool,
    pub cpu_moe_layers: Option<usize>,
    pub cache_reuse: Option<usize>,
    pub lazy_mode: Option<LazyMode>,
    pub load_mode: Option<LoadMode>,
    pub no_repack: Option<bool>,
    pub cache_ram: Option<i64>,
    pub fit_off: Option<bool>,
    pub spec_type: Option<SpeculativeMode>,
    pub spec_draft_max: Option<usize>,
    pub tensor_overrides: Option<Vec<String>>,
}

#[derive(Debug, Clone, Default)]
pub struct RuntimeExtraArgFlags {
    pub has_extra_batch: bool,
    pub has_extra_ubatch: bool,
    pub has_extra_flash_attn: bool,
    pub has_extra_cpu_moe: bool,
    pub has_extra_cache_reuse: bool,
    pub has_extra_lazy_mode: bool,
    pub has_extra_load_mode: bool,
    pub has_extra_no_repack: bool,
    pub has_extra_cache_ram: bool,
    pub has_extra_fit: bool,
    pub has_extra_spec_type: bool,
    pub has_extra_spec_draft_max: bool,
    pub has_extra_override_tensor: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RecoverySource {
    Autotuned,
    LastGood,
    Primary,
    MoeHybrid,
    KvFallback,
    PartialOffload,
    ContextFallback,
    CpuFallback,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecoveryAttempt {
    pub backend: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_path: Option<String>,
    pub n_gpu_layers: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_moe_layers: Option<usize>,
    pub context_size: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<KvType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<KvType>,
    pub batch_size: usize,
    pub ubatch_size: usize,
    pub threads: usize,
    pub flash_attn: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_reuse: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lazy_mode: Option<LazyMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<LoadMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_repack: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_ram: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit_off: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_type: Option<SpeculativeMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_draft_max: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_overrides: Option<Vec<String>>,
    pub strategy: OffloadStrategy,
    pub auto_kv: bool,
    pub label: String,
    pub source: RecoverySource,
    pub estimate: MemoryEstimate,
}

#[derive(Debug, Clone)]
pub struct BuildRecoveryLadderInput<'a> {
    pub backends: Vec<String>,
    pub detected_device: Option<String>,
    pub detected_devices: Vec<HardwareDeviceInfo>,
    pub detected_free_vram: f64,
    pub detected_total_vram: f64,
    pub total_ram_mb: f64,
    pub available_ram_mb: f64,
    pub commit_free_mb: Option<f64>,
    pub is_unified_memory: bool,
    pub logical_cores: usize,
    pub target_context: usize,
    pub requested_context: Option<usize>,
    pub model_size_bytes: u64,
    pub mmproj_size_bytes: Option<u64>,
    pub arch: Option<GgufArchitectureHint>,
    pub engine: &'a NormalizedEngineConfig,
    pub last_known_good: Option<&'a WorkingConfig>,
    pub capabilities: Option<&'a ServerCapabilities>,
}

pub fn has_flag(args: &[String], names: &[&str]) -> bool {
    args.iter().any(|arg| {
        names
            .iter()
            .any(|name| arg == name || arg.starts_with(&format!("{name}=")))
    })
}

pub fn should_use_hybrid_memory_flags(
    streamed_table_mb: f64,
    strategy: OffloadStrategy,
    risk: MemoryRisk,
    weights_mb: f64,
    usable_vram_mb: f64,
    is_dedicated: bool,
) -> bool {
    if streamed_table_mb > 0.0 {
        return true;
    }
    if strategy == OffloadStrategy::MoeHybrid && is_dedicated {
        return true;
    }
    if is_dedicated && matches!(risk, MemoryRisk::Tight | MemoryRisk::High) {
        return true;
    }
    if is_dedicated && usable_vram_mb > 0.0 && weights_mb > usable_vram_mb {
        return true;
    }
    false
}

pub fn merge_runtime_extra_args(
    user_args: &[String],
    attempt: &RuntimeExtraArgOptions,
    flags: &RuntimeExtraArgFlags,
    capabilities: Option<&ServerCapabilities>,
) -> Vec<String> {
    let mut out = user_args.to_vec();
    if !flags.has_extra_batch {
        out.push("-b".to_string());
        out.push(attempt.batch_size.to_string());
    }
    if !flags.has_extra_ubatch {
        out.push("-ub".to_string());
        out.push(attempt.ubatch_size.to_string());
    }
    if !flags.has_extra_flash_attn && capabilities.is_none_or(|c| c.flash_attn) {
        out.push("-fa".to_string());
        out.push(if attempt.flash_attn { "on" } else { "off" }.to_string());
    }
    if !flags.has_extra_cpu_moe
        && attempt.cpu_moe_layers.is_some_and(|n| n > 0)
        && capabilities.is_some_and(|c| c.n_cpu_moe)
    {
        out.push("--n-cpu-moe".to_string());
        out.push(attempt.cpu_moe_layers.unwrap_or(0).to_string());
    }
    if !flags.has_extra_no_repack
        && attempt.no_repack == Some(true)
        && capabilities.and_then(|c| c.no_repack) == Some(true)
    {
        out.push("--no-repack".to_string());
    }
    if !flags.has_extra_load_mode && capabilities.and_then(|c| c.load_mode) == Some(true) {
        if let Some(lm) = attempt.load_mode {
            out.push("--load-mode".to_string());
            out.push(
                match lm {
                    LoadMode::Mmap => "mmap",
                    LoadMode::Auto => "auto",
                }
                .to_string(),
            );
        }
    }
    if !flags.has_extra_lazy_mode && capabilities.and_then(|c| c.lazy_mode) == Some(true) {
        if let Some(lz) = attempt.lazy_mode {
            out.push("--lazy-mode".to_string());
            out.push(
                match lz {
                    LazyMode::On => "on",
                    LazyMode::Off => "off",
                }
                .to_string(),
            );
        }
    }
    if !flags.has_extra_fit && attempt.fit_off == Some(true) && capabilities.is_some_and(|c| c.fit)
    {
        out.push("--fit".to_string());
        out.push("off".to_string());
    }
    if !flags.has_extra_cache_ram && capabilities.and_then(|c| c.cache_ram) == Some(true) {
        if let Some(cr) = attempt.cache_ram {
            out.push("--cache-ram".to_string());
            out.push(cr.to_string());
        }
    }
    if !flags.has_extra_cache_reuse
        && attempt.cache_reuse.is_some_and(|n| n > 0)
        && capabilities.is_some_and(|c| c.cache_reuse)
    {
        out.push("--cache-reuse".to_string());
        out.push(attempt.cache_reuse.unwrap_or(0).to_string());
    }
    if !flags.has_extra_spec_type {
        if let Some(spec) = attempt.spec_type {
            let supported = if spec == SpeculativeMode::DraftMtp {
                capabilities.and_then(|c| c.draft_mtp) == Some(true)
            } else {
                capabilities.and_then(|c| c.spec_type) == Some(true)
            };
            if supported {
                let spec_str = match spec {
                    SpeculativeMode::Off => "off",
                    SpeculativeMode::NgramSimple => "ngram-simple",
                    SpeculativeMode::DraftMtp => "draft-mtp",
                    SpeculativeMode::NgramMod => "ngram-mod",
                };
                out.push("--spec-type".to_string());
                out.push(spec_str.to_string());
                if !flags.has_extra_spec_draft_max
                    && spec == SpeculativeMode::DraftMtp
                    && attempt.spec_draft_max.is_some_and(|n| n >= 1)
                    && capabilities.and_then(|c| c.spec_draft_n_max) == Some(true)
                {
                    out.push("--spec-draft-n-max".to_string());
                    out.push(attempt.spec_draft_max.unwrap_or(1).to_string());
                }
            }
        }
    }
    if !flags.has_extra_override_tensor
        && !has_flag(user_args, &["-ot", "--override-tensor"])
        && capabilities.is_some_and(|c| c.override_tensor)
    {
        if let Some(ref rules) = attempt.tensor_overrides {
            let mut seen = BTreeSet::new();
            for rule in rules {
                if rule.is_empty() || !seen.insert(rule.as_str()) {
                    continue;
                }
                out.push("-ot".to_string());
                out.push(rule.clone());
            }
        }
    }
    out
}

fn resolve_dense_tensor_spill(
    full_estimate: &MemoryEstimate,
    arch: Option<&GgufArchitectureHint>,
    gpu_offload_bias: f64,
    is_dedicated: bool,
    caps: Option<&ServerCapabilities>,
    has_explicit_layers: bool,
    has_extra_override_tensor: bool,
) -> Option<TensorOverridePlan> {
    if !is_dedicated
        || !caps.is_some_and(|c| c.override_tensor)
        || has_explicit_layers
        || has_extra_override_tensor
        || full_estimate.is_moe
        || full_estimate.strategy != OffloadStrategy::PartialGpu
    {
        return None;
    }
    let block_count = arch.and_then(|a| a.block_count).filter(|&b| b > 0)?;
    let fixed_gpu_mb =
        full_estimate.kv_cache_mb + full_estimate.compute_buffer_mb + full_estimate.mmproj_mb;
    let base = TensorOverridePlanInput {
        weights_mb: full_estimate.weights_mb,
        total_layers: block_count,
        vram_budget_mb: full_estimate.usable_vram_mb * gpu_offload_bias,
        fixed_gpu_mb,
        layout: arch.and_then(|a| a.layout.clone()),
        embedding_length: arch.and_then(|a| a.embedding_length),
        feed_forward_length: arch.and_then(|a| a.feed_forward_length),
        attention_head_count: arch.and_then(|a| a.attention_head_count),
        attention_head_count_kv: arch.and_then(|a| a.attention_head_count_kv),
        key_length: arch.and_then(|a| a.key_length),
        value_length: arch.and_then(|a| a.value_length),
        is_moe: Some(false),
    };
    plan_tensor_overrides(&base).or_else(|| {
        let mut fallback = base;
        fallback.vram_budget_mb = full_estimate.usable_vram_mb;
        plan_tensor_overrides(&fallback)
    })
}

fn apply_tensor_override_estimate(
    base_full_est: &MemoryEstimate,
    spill: &TensorOverridePlan,
    available_ram_mb: f64,
    free_vram_mb: f64,
) -> MemoryEstimate {
    let gpu_weights_mb = spill.kept_gpu_weights_mb;
    let cpu_weights_mb =
        ((base_full_est.weights_mb - gpu_weights_mb).max(0.0) * 10.0).round() / 10.0;
    let gpu_required_mb = ((gpu_weights_mb
        + base_full_est.kv_cache_mb
        + base_full_est.mmproj_mb
        + base_full_est.compute_buffer_mb)
        * 10.0)
        .round()
        / 10.0;
    let cpu_required_mb = ((cpu_weights_mb + 192.0) * 10.0).round() / 10.0;
    let fits_gpu = gpu_required_mb <= base_full_est.usable_vram_mb;
    let fits_ram = cpu_required_mb <= base_full_est.usable_ram_mb;

    let mut warnings: Vec<String> = base_full_est
        .warnings
        .iter()
        .filter(|w| !(fits_gpu && w.contains("exceeds free VRAM")))
        .cloned()
        .collect();
    let mut risk = MemoryRisk::Comfortable;
    if gpu_required_mb > free_vram_mb || cpu_required_mb > available_ram_mb {
        risk = MemoryRisk::Oom;
        if cpu_required_mb > available_ram_mb
            && !warnings.iter().any(|w| w.contains("available system RAM"))
        {
            warnings.push(format!(
                "Estimated RAM usage ({} MiB) exceeds available system RAM ({} MiB).",
                cpu_required_mb.round(),
                available_ram_mb.round()
            ));
        }
    } else if !fits_gpu || !fits_ram {
        risk = MemoryRisk::High;
    } else {
        let gpu_util = if base_full_est.usable_vram_mb > 0.0 {
            gpu_required_mb / base_full_est.usable_vram_mb
        } else {
            0.0
        };
        let ram_util = if base_full_est.usable_ram_mb > 0.0 {
            cpu_required_mb / base_full_est.usable_ram_mb
        } else {
            0.0
        };
        if gpu_util.max(ram_util) >= 0.85 {
            risk = MemoryRisk::Tight;
        }
    }
    if base_full_est.commit_free_mb.is_some_and(|cf| cf < 1024.0) {
        risk = MemoryRisk::Oom;
    }
    let explanation = format!(
        "Tensor-spill offload (-ot FFN=CPU): keeps attention + 100% KV cache (~{} MiB) on GPU (~{} MiB VRAM) and spills {}/{} FFN layers (~{} MiB RAM) to CPU.",
        base_full_est.kv_cache_mb.round(),
        gpu_required_mb.round(),
        spill.spilled_layers.len(),
        base_full_est.total_layers,
        cpu_weights_mb.round()
    );

    let mut out = base_full_est.clone();
    out.effective_layers = base_full_est.total_layers;
    out.gpu_weights_mb = gpu_weights_mb;
    out.cpu_weights_mb = cpu_weights_mb;
    out.gpu_required_mb = gpu_required_mb;
    out.cpu_required_mb = cpu_required_mb;
    out.fits_gpu = fits_gpu;
    out.fits_ram = fits_ram;
    out.risk = risk;
    out.strategy = OffloadStrategy::PartialGpu;
    out.explanation = explanation;
    out.warnings = warnings;
    out
}

fn collect_extra_arg_flags(args: &[String]) -> RuntimeExtraArgFlags {
    RuntimeExtraArgFlags {
        has_extra_batch: has_flag(args, &["-b", "--batch-size"]),
        has_extra_ubatch: has_flag(args, &["-ub", "--ubatch-size"]),
        has_extra_flash_attn: has_flag(args, &["-fa", "--flash-attn"]),
        has_extra_cpu_moe: has_flag(args, &["--n-cpu-moe"]),
        has_extra_cache_reuse: has_flag(args, &["--cache-reuse"]),
        has_extra_lazy_mode: has_flag(args, &["-lzm", "--lazy-mode"]),
        has_extra_load_mode: has_flag(args, &["-lm", "--load-mode"]),
        has_extra_no_repack: has_flag(args, &["--no-repack", "-nr", "--repack"]),
        has_extra_cache_ram: has_flag(args, &["--cache-ram", "-cram"]),
        has_extra_fit: has_flag(args, &["--fit", "-fit"]),
        has_extra_spec_type: has_flag(args, &["--spec-type"]),
        has_extra_spec_draft_max: has_flag(args, &["--spec-draft-n-max"]),
        has_extra_override_tensor: has_flag(args, &["-ot", "--override-tensor"]),
    }
}

fn resolve_spec_type(
    engine: &NormalizedEngineConfig,
    caps: Option<&ServerCapabilities>,
) -> (Option<SpeculativeMode>, Option<usize>) {
    let spec_type = match engine.spec_type {
        Some(SpeculativeMode::DraftMtp) if caps.and_then(|c| c.draft_mtp) == Some(true) => {
            Some(SpeculativeMode::DraftMtp)
        }
        Some(SpeculativeMode::NgramMod) if caps.and_then(|c| c.spec_type) == Some(true) => {
            Some(SpeculativeMode::NgramMod)
        }
        Some(SpeculativeMode::NgramSimple) if caps.and_then(|c| c.spec_type) == Some(true) => {
            Some(SpeculativeMode::NgramSimple)
        }
        _ => None,
    };
    let spec_draft_max =
        (spec_type == Some(SpeculativeMode::DraftMtp)).then(|| engine.spec_draft_max.unwrap_or(1));
    (spec_type, spec_draft_max)
}

fn resolve_backend(
    explicit_backend: Option<&str>,
    engine: &NormalizedEngineConfig,
    hw: &LaunchHardwareInfo,
) -> String {
    if let Some(b) = explicit_backend.filter(|s| !s.is_empty()) {
        return b.to_string();
    }
    match engine.device.as_deref() {
        Some("cpu") => "cpu".to_string(),
        Some(d) if d != "auto" => d.to_string(),
        _ => hw
            .device
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("cpu")
            .to_string(),
    }
}

struct MemInputParams {
    context_size: usize,
    cache_type_k: Option<KvType>,
    cache_type_v: Option<KvType>,
    batch_size: usize,
    ubatch_size: usize,
    flash_attn: bool,
    n_gpu_layers: Option<usize>,
    cpu_moe_layers: Option<usize>,
    is_dedicated: bool,
    mode: OptimizationMode,
}

fn make_mem_input(input: &OptimalLaunchPlanInput, p: MemInputParams) -> MemoryEstimateInput {
    let hw = &input.hardware;
    MemoryEstimateInput {
        model_size_bytes: input.model_size_bytes as f64,
        context_size: p.context_size,
        cache_type_k: p.cache_type_k.map(|k| k.as_str().to_string()),
        cache_type_v: p.cache_type_v.map(|k| k.as_str().to_string()),
        batch_size: Some(p.batch_size),
        ubatch_size: Some(p.ubatch_size),
        flash_attn: Some(p.flash_attn),
        mmproj_size_bytes: input.mmproj_size_bytes.map(|b| b as f64),
        n_gpu_layers: p.n_gpu_layers,
        cpu_moe_layers: p.cpu_moe_layers,
        arch: input
            .arch
            .as_ref()
            .map(GgufArchitectureHint::to_architecture_info),
        hardware: HardwareBudget {
            total_ram_mb: hw.total_ram_mb,
            available_ram_mb: hw.available_ram_mb,
            commit_free_mb: hw.commit_free_mb,
            total_vram_mb: Some(if p.is_dedicated {
                hw.total_vram_mb
            } else {
                0.0
            }),
            free_vram_mb: Some(if p.is_dedicated { hw.free_vram_mb } else { 0.0 }),
            is_unified_memory: Some(hw.is_unified_memory),
        },
        optimization_mode: Some(p.mode),
    }
}

pub fn build_optimal_launch_plan(input: &OptimalLaunchPlanInput) -> TensorSpillLaunchPlan {
    let engine = normalize_engine_config(input.engine.as_ref());
    let mode = engine
        .optimization_mode
        .unwrap_or(OptimizationMode::Balanced);
    let preset = preset_for_mode(mode);
    let caps = input.capabilities.as_ref();
    let hw = &input.hardware;
    let backend = resolve_backend(input.backend.as_deref(), &engine, hw);
    let is_cpu = backend == "cpu";
    let is_dedicated = !is_cpu && !hw.is_unified_memory && hw.total_vram_mb > 0.0;
    let threads = resolve_optimal_threads(hw.logical_cores, mode, engine.threads);
    let has_large_lazy_table = input.arch.as_ref().is_some_and(|a| {
        !a.eager_table.unwrap_or(false)
            && a.layout
                .as_ref()
                .and_then(|l| l.groups.get("ngram"))
                .copied()
                .unwrap_or(0.0)
                > 4.0 * 1024.0 * 1024.0 * 1024.0
    });
    let batch_size = engine.batch_size.unwrap_or_else(|| {
        if has_large_lazy_table && !is_cpu {
            preset.batch_size.min(512)
        } else {
            preset.batch_size
        }
    });
    let ubatch_size = batch_size.min(engine.ubatch_size.unwrap_or_else(|| {
        if has_large_lazy_table && !is_cpu {
            preset.ubatch_size.min(256)
        } else {
            preset.ubatch_size
        }
    }));

    let flags = collect_extra_arg_flags(&engine.extra_args);
    let has_extra_kv = has_flag(
        &engine.extra_args,
        &["--cache-type-k", "-ctk", "--cache-type-v", "-ctv"],
    );
    let has_explicit_kv =
        engine.cache_type_k.is_some() || engine.cache_type_v.is_some() || has_extra_kv;
    let has_explicit_layers = engine.n_gpu_layers.is_some();
    let layers_total = input
        .arch
        .as_ref()
        .and_then(|a| a.block_count)
        .filter(|&b| b > 0)
        .unwrap_or(32);

    let context_size = if input.requested_context.is_none() && is_cpu {
        input.context_size.min(preset.cpu_context_cap)
    } else if input.requested_context.is_none() {
        input.context_size.min(preset.max_auto_context)
    } else {
        input.context_size
    };

    let can_use_quant_kv = caps.is_none_or(|c| c.cache_type_k && c.cache_type_v);
    let mut cache_type_k = engine.cache_type_k;
    let mut cache_type_v = engine.cache_type_v;
    if !has_explicit_kv && can_use_quant_kv {
        if preset.prefer_quantized_kv {
            if let Some(default_kv) = preset.default_kv.and_then(KvType::parse) {
                let auto_kv = if engine.strict_accuracy == Some(true) && default_kv == KvType::Q4_0
                {
                    KvType::Q8_0
                } else {
                    default_kv
                };
                cache_type_k = Some(auto_kv);
                cache_type_v = Some(auto_kv);
            }
        } else if is_dedicated
            && hw.free_vram_mb <= 8192.0
            && (context_size >= 16384 || has_large_lazy_table)
        {
            cache_type_k = Some(KvType::Q8_0);
            cache_type_v = Some(KvType::Q8_0);
        }
    }

    let fa_compat = resolve_flash_attn_compatibility(
        &backend,
        cache_type_k,
        cache_type_v,
        engine.flash_attn.or(Some(preset.flash_attn)),
    );
    let flash_attn = if caps.is_some_and(|c| !c.flash_attn) {
        false
    } else {
        fa_compat.enabled
    };

    let initial_est = estimate_load_memory(&make_mem_input(
        input,
        MemInputParams {
            context_size,
            cache_type_k,
            cache_type_v,
            batch_size,
            ubatch_size,
            flash_attn,
            n_gpu_layers: if is_cpu { Some(0) } else { engine.n_gpu_layers },
            cpu_moe_layers: None,
            is_dedicated,
            mode,
        },
    ));

    let mut n_gpu_layers = if is_cpu {
        0
    } else {
        engine.n_gpu_layers.unwrap_or(999)
    };
    let mut cpu_moe_layers = 0usize;
    let mut tensor_overrides: Option<Vec<String>> = None;
    let mut spilled_ffn_layers: Option<usize> = None;
    let mut effective_estimate = initial_est.clone();
    let mut strategy = initial_est.strategy;

    if is_cpu {
        n_gpu_layers = 0;
        strategy = OffloadStrategy::CpuOnly;
    } else if !flags.has_extra_cpu_moe
        && engine.cpu_moe_layers.is_some()
        && caps.is_some_and(|c| c.n_cpu_moe)
    {
        n_gpu_layers = engine.n_gpu_layers.unwrap_or(layers_total);
        cpu_moe_layers = engine.cpu_moe_layers.unwrap_or(0).min(layers_total);
        strategy = if cpu_moe_layers > 0 {
            OffloadStrategy::MoeHybrid
        } else {
            OffloadStrategy::FullGpu
        };
        effective_estimate = estimate_load_memory(&make_mem_input(
            input,
            MemInputParams {
                context_size,
                cache_type_k,
                cache_type_v,
                batch_size,
                ubatch_size,
                flash_attn,
                n_gpu_layers: Some(n_gpu_layers),
                cpu_moe_layers: Some(cpu_moe_layers),
                is_dedicated,
                mode,
            },
        ));
    } else if !has_explicit_layers
        && !flags.has_extra_cpu_moe
        && initial_est.strategy == OffloadStrategy::MoeHybrid
        && initial_est.recommended_cpu_moe_layers > 0
        && caps.is_some_and(|c| c.n_cpu_moe)
    {
        n_gpu_layers = layers_total;
        cpu_moe_layers = initial_est.recommended_cpu_moe_layers;
        strategy = OffloadStrategy::MoeHybrid;
        effective_estimate = estimate_load_memory(&make_mem_input(
            input,
            MemInputParams {
                context_size,
                cache_type_k,
                cache_type_v,
                batch_size,
                ubatch_size,
                flash_attn,
                n_gpu_layers: Some(n_gpu_layers),
                cpu_moe_layers: Some(cpu_moe_layers),
                is_dedicated,
                mode,
            },
        ));
    } else if !has_explicit_layers
        && (initial_est.strategy == OffloadStrategy::PartialGpu
            || (initial_est.strategy == OffloadStrategy::MoeHybrid
                && !caps.is_some_and(|c| c.n_cpu_moe))
            || (!initial_est.fits_gpu
                && initial_est.recommended_gpu_layers > 0
                && initial_est.recommended_gpu_layers < layers_total))
    {
        if let Some(spill) = resolve_dense_tensor_spill(
            &initial_est,
            input.arch.as_ref(),
            preset.gpu_offload_bias,
            is_dedicated,
            caps,
            has_explicit_layers,
            flags.has_extra_override_tensor,
        ) {
            n_gpu_layers = layers_total;
            cpu_moe_layers = 0;
            tensor_overrides = Some(to_override_rules(&spill.args));
            spilled_ffn_layers = Some(spill.spilled_layers.len());
            strategy = OffloadStrategy::PartialGpu;
            effective_estimate = apply_tensor_override_estimate(
                &initial_est,
                &spill,
                hw.available_ram_mb,
                hw.free_vram_mb,
            );
        } else {
            n_gpu_layers = initial_est.recommended_gpu_layers;
            cpu_moe_layers = 0;
            strategy = if n_gpu_layers > 0 {
                OffloadStrategy::PartialGpu
            } else {
                OffloadStrategy::CpuOnly
            };
            effective_estimate = estimate_load_memory(&make_mem_input(
                input,
                MemInputParams {
                    context_size,
                    cache_type_k,
                    cache_type_v,
                    batch_size,
                    ubatch_size,
                    flash_attn,
                    n_gpu_layers: Some(n_gpu_layers),
                    cpu_moe_layers: None,
                    is_dedicated,
                    mode,
                },
            ));
        }
    }

    let use_hybrid_flags = should_use_hybrid_memory_flags(
        effective_estimate.streamed_table_mb,
        strategy,
        effective_estimate.risk,
        effective_estimate.weights_mb,
        effective_estimate.usable_vram_mb,
        is_dedicated,
    );
    let lazy_mode = (use_hybrid_flags
        && effective_estimate.streamed_table_mb > 0.0
        && caps.and_then(|c| c.lazy_mode) == Some(true))
    .then_some(LazyMode::On);
    let load_mode = (use_hybrid_flags && caps.and_then(|c| c.load_mode) == Some(true))
        .then_some(LoadMode::Mmap);
    let no_repack =
        (use_hybrid_flags && caps.and_then(|c| c.no_repack) == Some(true)).then_some(true);
    let cache_ram = (use_hybrid_flags && caps.and_then(|c| c.cache_ram) == Some(true)).then_some(0);
    let fit_off =
        (use_hybrid_flags && strategy == OffloadStrategy::MoeHybrid && caps.is_some_and(|c| c.fit))
            .then_some(true);

    let cache_reuse = (caps.is_some_and(|c| c.cache_reuse) && !flags.has_extra_cache_reuse)
        .then_some(DEFAULT_AGENT_CACHE_REUSE);
    let (spec_type, spec_draft_max) = resolve_spec_type(&engine, caps);

    let extra_args = merge_runtime_extra_args(
        &engine.extra_args,
        &RuntimeExtraArgOptions {
            batch_size,
            ubatch_size,
            flash_attn,
            cpu_moe_layers: Some(cpu_moe_layers),
            cache_reuse,
            lazy_mode,
            load_mode,
            no_repack,
            cache_ram,
            fit_off,
            spec_type,
            spec_draft_max,
            tensor_overrides: tensor_overrides.clone(),
        },
        &flags,
        caps,
    );
    let explanation = effective_estimate.explanation.clone();

    TensorSpillLaunchPlan {
        backend,
        n_gpu_layers,
        cpu_moe_layers,
        context_size,
        cache_type_k,
        cache_type_v,
        batch_size,
        ubatch_size,
        threads,
        flash_attn,
        cache_reuse,
        lazy_mode,
        load_mode,
        no_repack,
        cache_ram,
        fit_off,
        spec_type,
        spec_draft_max,
        tensor_overrides,
        spilled_ffn_layers,
        strategy,
        estimate: effective_estimate,
        extra_args,
        explanation,
    }
}

fn score_autotune_candidate(plan: &TensorSpillLaunchPlan) -> f64 {
    let strategy_score = match plan.strategy {
        OffloadStrategy::FullGpu => 100.0,
        OffloadStrategy::MoeHybrid => 78.0,
        OffloadStrategy::PartialGpu => 55.0,
        OffloadStrategy::CpuOnly => 20.0,
    };
    let has_tensor_spill = plan.strategy == OffloadStrategy::PartialGpu
        && plan
            .tensor_overrides
            .as_ref()
            .is_some_and(|v| !v.is_empty())
        && plan.spilled_ffn_layers.is_some();
    let risk_score = match plan.estimate.risk {
        MemoryRisk::Comfortable => 30.0,
        MemoryRisk::Tight => 12.0,
        MemoryRisk::High => -10.0,
        MemoryRisk::Oom => -80.0,
    };
    let kv_score = match plan.cache_type_k {
        None | Some(KvType::F16 | KvType::Bf16) => 6.0,
        Some(KvType::Q8_0) => 4.0,
        Some(KvType::Q5_1 | KvType::Q5_0) => 2.0,
        Some(KvType::Q4_0) => 1.0,
    };
    let layer_bonus =
        if plan.strategy == OffloadStrategy::PartialGpu && plan.estimate.total_layers > 0 {
            if has_tensor_spill {
                let spilled = plan.spilled_ffn_layers.unwrap_or(0);
                ((plan.estimate.total_layers.saturating_sub(spilled)) as f64
                    / plan.estimate.total_layers as f64)
                    * 18.0
                    + 6.0
            } else {
                (plan.n_gpu_layers as f64 / plan.estimate.total_layers as f64) * 18.0
            }
        } else if plan.strategy == OffloadStrategy::MoeHybrid && plan.estimate.total_layers > 0 {
            ((plan
                .estimate
                .total_layers
                .saturating_sub(plan.cpu_moe_layers)) as f64
                / plan.estimate.total_layers as f64)
                * 14.0
        } else {
            0.0
        };
    let batch_bonus = ((plan.batch_size.max(128) as f64).log2() - 6.0).min(10.0);
    let headroom_bonus = if plan.backend == "cpu" {
        ((plan.estimate.usable_ram_mb - plan.estimate.cpu_required_mb).max(0.0) / 1024.0).min(6.0)
    } else {
        ((plan.estimate.usable_vram_mb - plan.estimate.gpu_required_mb).max(0.0) / 512.0).min(6.0)
    };
    let base = if has_tensor_spill {
        80.0
    } else {
        strategy_score
    };
    ((base + risk_score + kv_score + layer_bonus + batch_bonus + headroom_bonus) * 10.0).round()
        / 10.0
}

pub fn autotune_model_config<F>(
    input: &OptimalLaunchPlanInput,
    max_candidates: Option<usize>,
    max_benchmarks: Option<usize>,
    mut benchmark: Option<F>,
) -> AutotuneResult
where
    F: FnMut(&AutotuneCandidate) -> BenchmarkTiming,
{
    let engine = normalize_engine_config(input.engine.as_ref());
    let mode = engine
        .optimization_mode
        .unwrap_or(OptimizationMode::Balanced);
    let preset = preset_for_mode(mode);
    let caps = input.capabilities.as_ref();
    let hw = &input.hardware;
    let backend = resolve_backend(input.backend.as_deref(), &engine, hw);
    let is_cpu = backend == "cpu";
    let is_dedicated = !is_cpu && !hw.is_unified_memory && hw.total_vram_mb > 0.0;
    let base_plan = build_optimal_launch_plan(input);

    let flags = collect_extra_arg_flags(&engine.extra_args);
    let has_extra_kv = has_flag(
        &engine.extra_args,
        &["--cache-type-k", "-ctk", "--cache-type-v", "-ctv"],
    );
    let has_explicit_kv =
        engine.cache_type_k.is_some() || engine.cache_type_v.is_some() || has_extra_kv;
    let has_explicit_layers = engine.n_gpu_layers.is_some();
    let has_explicit_batch = engine.batch_size.is_some() || flags.has_extra_batch;
    let has_explicit_ubatch = engine.ubatch_size.is_some() || flags.has_extra_ubatch;
    let has_explicit_cpu_moe = engine.cpu_moe_layers.is_some() || flags.has_extra_cpu_moe;
    let (spec_type, spec_draft_max) = resolve_spec_type(&engine, caps);
    let has_streamed_table = base_plan.estimate.streamed_table_mb > 0.0;
    let max_cands = max_candidates.unwrap_or(8).max(1);
    let layers_total = input
        .arch
        .as_ref()
        .and_then(|a| a.block_count)
        .filter(|&b| b > 0)
        .unwrap_or(32);
    let threads = resolve_optimal_threads(hw.logical_cores, mode, engine.threads);
    let can_quant_kv = caps.is_none_or(|c| c.cache_type_k && c.cache_type_v);
    let cache_reuse = (caps.is_some_and(|c| c.cache_reuse) && !flags.has_extra_cache_reuse)
        .then_some(DEFAULT_AGENT_CACHE_REUSE);

    let kv_choices: Vec<Option<KvType>> = if has_explicit_kv {
        vec![engine.cache_type_k]
    } else if can_quant_kv {
        if is_cpu {
            vec![if preset.prefer_quantized_kv {
                preset.default_kv.and_then(KvType::parse)
            } else {
                None
            }]
        } else {
            vec![None, Some(KvType::Q8_0), Some(KvType::Q4_0)]
        }
    } else {
        vec![None]
    };

    let batch_pairs: Vec<(usize, usize)> = if has_explicit_batch || has_explicit_ubatch {
        vec![(base_plan.batch_size, base_plan.ubatch_size)]
    } else if is_cpu {
        vec![(512, 128), (1024, 256)]
    } else if has_streamed_table {
        vec![(512, 256), (512, 128)]
    } else {
        vec![
            (preset.batch_size, preset.ubatch_size),
            (1024, 256),
            (512, 128),
        ]
    };

    struct OffloadChoice {
        n_gpu_layers: usize,
        cpu_moe_layers: usize,
        strategy: OffloadStrategy,
        use_tensor_spill: bool,
    }
    let mut offload_choices: Vec<OffloadChoice> = Vec::new();
    if is_cpu {
        offload_choices.push(OffloadChoice {
            n_gpu_layers: 0,
            cpu_moe_layers: 0,
            strategy: OffloadStrategy::CpuOnly,
            use_tensor_spill: false,
        });
    } else if let Some(explicit_ngl) = engine.n_gpu_layers {
        let cpu_moe = engine.cpu_moe_layers.unwrap_or(0);
        offload_choices.push(OffloadChoice {
            n_gpu_layers: explicit_ngl,
            cpu_moe_layers: cpu_moe,
            strategy: if cpu_moe > 0 && base_plan.estimate.is_moe {
                OffloadStrategy::MoeHybrid
            } else {
                base_plan.strategy
            },
            use_tensor_spill: false,
        });
    } else {
        offload_choices.push(OffloadChoice {
            n_gpu_layers: base_plan.n_gpu_layers,
            cpu_moe_layers: base_plan.cpu_moe_layers,
            strategy: base_plan.strategy,
            use_tensor_spill: base_plan
                .tensor_overrides
                .as_ref()
                .is_some_and(|v| !v.is_empty()),
        });
        if !has_explicit_cpu_moe
            && base_plan.estimate.is_moe
            && caps.is_some_and(|c| c.n_cpu_moe)
            && base_plan.estimate.recommended_cpu_moe_layers > 0
        {
            let base_cpu_moe = base_plan.estimate.recommended_cpu_moe_layers;
            let deltas: &[isize] = if has_streamed_table {
                &[0, 5, 8, -4]
            } else {
                &[-4, 4, 8]
            };
            for &delta in deltas {
                let next = (base_cpu_moe as isize + delta).clamp(1, layers_total as isize) as usize;
                if next != base_cpu_moe {
                    offload_choices.push(OffloadChoice {
                        n_gpu_layers: layers_total,
                        cpu_moe_layers: next,
                        strategy: OffloadStrategy::MoeHybrid,
                        use_tensor_spill: false,
                    });
                }
            }
            if base_cpu_moe != layers_total {
                offload_choices.push(OffloadChoice {
                    n_gpu_layers: layers_total,
                    cpu_moe_layers: layers_total,
                    strategy: OffloadStrategy::MoeHybrid,
                    use_tensor_spill: false,
                });
            }
        }
        let partial = if has_explicit_cpu_moe {
            0
        } else {
            base_plan.estimate.recommended_gpu_layers
        };
        if partial > 0 && partial < layers_total {
            offload_choices.push(OffloadChoice {
                n_gpu_layers: partial,
                cpu_moe_layers: 0,
                strategy: OffloadStrategy::PartialGpu,
                use_tensor_spill: false,
            });
            let half = (partial / 2).max(1);
            if half != partial {
                offload_choices.push(OffloadChoice {
                    n_gpu_layers: half,
                    cpu_moe_layers: 0,
                    strategy: OffloadStrategy::PartialGpu,
                    use_tensor_spill: false,
                });
            }
        }
    }

    if !is_cpu
        && !has_explicit_layers
        && !has_explicit_cpu_moe
        && caps.is_some_and(|c| c.n_cpu_moe)
        && base_plan.estimate.is_moe
        && base_plan.cpu_moe_layers == 0
    {
        offload_choices.push(OffloadChoice {
            n_gpu_layers: layers_total,
            cpu_moe_layers: layers_total.div_ceil(2),
            strategy: OffloadStrategy::MoeHybrid,
            use_tensor_spill: false,
        });
    }

    let mut seen = BTreeSet::new();
    let mut all_candidates = Vec::new();
    for offload in &offload_choices {
        for &kv in &kv_choices {
            let kv_k = if has_explicit_kv {
                engine.cache_type_k
            } else {
                kv
            };
            let kv_v = if has_explicit_kv {
                engine.cache_type_v
            } else {
                kv
            };
            let fa_compat = resolve_flash_attn_compatibility(
                &backend,
                kv_k,
                kv_v,
                engine.flash_attn.or(Some(preset.flash_attn)),
            );
            let flash_attn = if caps.is_some_and(|c| !c.flash_attn) {
                false
            } else {
                fa_compat.enabled
            };
            for &(batch_size, ubatch_raw) in &batch_pairs {
                let ubatch_size = batch_size.min(ubatch_raw);
                let base_estimate = estimate_load_memory(&make_mem_input(
                    input,
                    MemInputParams {
                        context_size: base_plan.context_size,
                        cache_type_k: kv_k,
                        cache_type_v: kv_v,
                        batch_size,
                        ubatch_size,
                        flash_attn,
                        n_gpu_layers: Some(offload.n_gpu_layers),
                        cpu_moe_layers: (offload.cpu_moe_layers > 0)
                            .then_some(offload.cpu_moe_layers),
                        is_dedicated,
                        mode,
                    },
                ));
                let spill = if offload.use_tensor_spill {
                    resolve_dense_tensor_spill(
                        &base_estimate,
                        input.arch.as_ref(),
                        preset.gpu_offload_bias,
                        is_dedicated,
                        caps,
                        has_explicit_layers,
                        flags.has_extra_override_tensor,
                    )
                } else {
                    None
                };
                let tensor_overrides = spill.as_ref().map(|s| to_override_rules(&s.args));
                let spilled_ffn_layers = spill.as_ref().map(|s| s.spilled_layers.len());
                let estimate = match &spill {
                    Some(s) => apply_tensor_override_estimate(
                        &base_estimate,
                        s,
                        hw.available_ram_mb,
                        hw.free_vram_mb,
                    ),
                    None => base_estimate.clone(),
                };
                let effective_strategy = if offload.use_tensor_spill
                    && spill.is_none()
                    && base_estimate.strategy == OffloadStrategy::FullGpu
                {
                    OffloadStrategy::FullGpu
                } else {
                    offload.strategy
                };
                let mut id_parts = vec![
                    backend.clone(),
                    offload.n_gpu_layers.to_string(),
                    offload.cpu_moe_layers.to_string(),
                    base_plan.context_size.to_string(),
                    kv_k.map_or("f16", KvType::as_str).to_string(),
                    kv_v.map_or("f16", KvType::as_str).to_string(),
                    batch_size.to_string(),
                    ubatch_size.to_string(),
                    if flash_attn { "fa1" } else { "fa0" }.to_string(),
                ];
                if let Some(ref rules) = tensor_overrides {
                    if !rules.is_empty() {
                        id_parts.push(format!("ot:{}", rules.join(",")));
                    }
                }
                let id = id_parts.join("|");
                if !seen.insert(id.clone()) {
                    continue;
                }

                let use_hybrid_flags = should_use_hybrid_memory_flags(
                    estimate.streamed_table_mb,
                    effective_strategy,
                    estimate.risk,
                    estimate.weights_mb,
                    estimate.usable_vram_mb,
                    is_dedicated,
                );
                let lazy_mode = (use_hybrid_flags
                    && estimate.streamed_table_mb > 0.0
                    && caps.and_then(|c| c.lazy_mode) == Some(true))
                .then_some(LazyMode::On);
                let load_mode = (use_hybrid_flags && caps.and_then(|c| c.load_mode) == Some(true))
                    .then_some(LoadMode::Mmap);
                let no_repack = (use_hybrid_flags && caps.and_then(|c| c.no_repack) == Some(true))
                    .then_some(true);
                let cache_ram =
                    (use_hybrid_flags && caps.and_then(|c| c.cache_ram) == Some(true)).then_some(0);
                let fit_off = (use_hybrid_flags
                    && effective_strategy == OffloadStrategy::MoeHybrid
                    && caps.is_some_and(|c| c.fit))
                .then_some(true);

                let extra_args = merge_runtime_extra_args(
                    &engine.extra_args,
                    &RuntimeExtraArgOptions {
                        batch_size,
                        ubatch_size,
                        flash_attn,
                        cpu_moe_layers: Some(offload.cpu_moe_layers),
                        cache_reuse,
                        lazy_mode,
                        load_mode,
                        no_repack,
                        cache_ram,
                        fit_off,
                        spec_type,
                        spec_draft_max,
                        tensor_overrides: tensor_overrides.clone(),
                    },
                    &flags,
                    caps,
                );
                let explanation = estimate.explanation.clone();
                let plan = TensorSpillLaunchPlan {
                    backend: backend.clone(),
                    n_gpu_layers: offload.n_gpu_layers,
                    cpu_moe_layers: offload.cpu_moe_layers,
                    context_size: base_plan.context_size,
                    cache_type_k: kv_k,
                    cache_type_v: kv_v,
                    batch_size,
                    ubatch_size,
                    threads,
                    flash_attn,
                    cache_reuse,
                    lazy_mode,
                    load_mode,
                    no_repack,
                    cache_ram,
                    fit_off,
                    spec_type,
                    spec_draft_max,
                    tensor_overrides: tensor_overrides.clone(),
                    spilled_ffn_layers,
                    strategy: effective_strategy,
                    estimate,
                    extra_args,
                    explanation,
                };
                let kv_label = kv_k.map_or("f16", KvType::as_str);
                let label = if effective_strategy == OffloadStrategy::MoeHybrid {
                    format!(
                        "{backend} MoE hybrid (cpu-moe={}, {kv_label}, b{batch_size})",
                        offload.cpu_moe_layers
                    )
                } else if let Some(spilled) = spilled_ffn_layers {
                    format!("{backend} tensor-spill ({spilled}/{layers_total} FFN→CPU, {kv_label}, b{batch_size})")
                } else if effective_strategy == OffloadStrategy::PartialGpu {
                    format!(
                        "{backend} partial ({}/{layers_total} layers, {kv_label}, b{batch_size})",
                        offload.n_gpu_layers
                    )
                } else {
                    let strat = match effective_strategy {
                        OffloadStrategy::FullGpu => "full-gpu",
                        OffloadStrategy::MoeHybrid => "moe-hybrid",
                        OffloadStrategy::PartialGpu => "partial-gpu",
                        OffloadStrategy::CpuOnly => "cpu-only",
                    };
                    format!("{backend} ({strat}, {kv_label}, b{batch_size})")
                };
                let heuristic_score = score_autotune_candidate(&plan);
                all_candidates.push(AutotuneCandidate {
                    plan,
                    id,
                    label,
                    heuristic_score,
                    measured_prefill: None,
                    measured_decode: None,
                    measured_score: None,
                });
            }
        }
    }

    let safe: Vec<AutotuneCandidate> = all_candidates
        .iter()
        .filter(|c| {
            c.plan.estimate.risk != MemoryRisk::Oom
                && !(c.plan.estimate.strategy == OffloadStrategy::MoeHybrid
                    && c.plan.cpu_moe_layers == 0
                    && !c.plan.estimate.fits_gpu)
        })
        .cloned()
        .collect();
    let mut pool = if !safe.is_empty() || benchmark.is_some() {
        safe
    } else {
        all_candidates
    };
    pool.sort_by(|a, b| b.heuristic_score.total_cmp(&a.heuristic_score));

    if benchmark.is_some() && pool.len() > 1 {
        let first_cpu_moe = pool[0].plan.cpu_moe_layers;
        let first_has_ot = pool[0]
            .plan
            .tensor_overrides
            .as_ref()
            .is_some_and(|v| !v.is_empty());
        let first_kv_k = pool[0].plan.cache_type_k;
        let first_kv_v = pool[0].plan.cache_type_v;
        let first_batch = pool[0].plan.batch_size;
        let first_ubatch = pool[0].plan.ubatch_size;
        let alternative = |c: &AutotuneCandidate| {
            let has_ot = c
                .plan
                .tensor_overrides
                .as_ref()
                .is_some_and(|v| !v.is_empty());
            (c.plan.cpu_moe_layers != first_cpu_moe || has_ot != first_has_ot)
                && c.plan.estimate.risk != MemoryRisk::High
        };
        let matched = pool.iter().position(|c| {
            alternative(c)
                && c.plan.cache_type_k == first_kv_k
                && c.plan.cache_type_v == first_kv_v
                && c.plan.batch_size == first_batch
                && c.plan.ubatch_size == first_ubatch
        });
        if let Some(alt_idx) = matched.or_else(|| pool.iter().position(alternative)) {
            if alt_idx > 1 {
                let alt = pool.remove(alt_idx);
                pool.insert(1, alt);
            }
        }
    }

    pool.truncate(max_cands);
    let mut benchmarked = 0usize;
    if let Some(ref mut bench_fn) = benchmark {
        let limit = max_benchmarks.unwrap_or(3).max(1);
        let mut tried = 0usize;
        for c in &mut pool {
            if tried >= limit {
                break;
            }
            if matches!(c.plan.estimate.risk, MemoryRisk::Oom | MemoryRisk::High) {
                continue;
            }
            tried += 1;
            let timing = bench_fn(c);
            if !(timing.prefill > 0.0 && timing.decode > 0.0) {
                continue;
            }
            c.measured_prefill = Some(timing.prefill);
            c.measured_decode = Some(timing.decode);
            c.measured_score =
                Some(((timing.decode * 10.0 + timing.prefill * 0.15) * 10.0).round() / 10.0);
            benchmarked += 1;
        }
        pool.sort_by(|a, b| match (a.measured_score, b.measured_score) {
            (Some(sa), Some(sb)) => sb.total_cmp(&sa),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => b.heuristic_score.total_cmp(&a.heuristic_score),
        });
    }

    let best = pool.first().cloned().unwrap_or_else(|| {
        let heuristic_score = score_autotune_candidate(&base_plan);
        let label = format!("{} ({:?})", base_plan.backend, base_plan.strategy);
        AutotuneCandidate {
            plan: base_plan,
            id: "default".to_string(),
            label,
            heuristic_score,
            measured_prefill: None,
            measured_decode: None,
            measured_score: None,
        }
    });

    AutotuneResult {
        best,
        candidates: pool,
        benchmarked,
    }
}

fn is_dedicated_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("geforce")
        || lower.contains("radeon rx")
        || lower.contains("arc(tm) a")
        || lower.contains("arc(tm) b")
}

fn attempt_signature(a: &RecoveryAttempt) -> String {
    let ot_sig = a
        .tensor_overrides
        .as_deref()
        .map(|v| v.join(";"))
        .unwrap_or_default();
    let lazy_sig = match a.lazy_mode {
        Some(LazyMode::On) => "lazy1",
        Some(LazyMode::Off) => "lazy0",
        None => "lazy-",
    };
    let load_sig = match a.load_mode {
        Some(LoadMode::Mmap) => "mmap",
        Some(LoadMode::Auto) => "auto",
        None => "load-",
    };
    let spec_sig = a.spec_type.map(|s| format!("{s:?}")).unwrap_or_default();
    format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        a.backend,
        a.server_path.as_deref().unwrap_or(""),
        a.n_gpu_layers,
        a.cpu_moe_layers.unwrap_or(0),
        a.context_size,
        a.cache_type_k.map_or("f16", KvType::as_str),
        a.cache_type_v.map_or("f16", KvType::as_str),
        a.batch_size,
        a.ubatch_size,
        if a.flash_attn { "fa1" } else { "fa0" },
        lazy_sig,
        load_sig,
        a.no_repack.map_or("-", |v| if v { "nr1" } else { "nr0" }),
        a.cache_ram.map_or(-1, |v| v as isize),
        a.fit_off.map_or("-", |v| if v { "fo1" } else { "fo0" }),
        spec_sig,
        a.spec_draft_max.unwrap_or(0),
        a.cache_reuse.unwrap_or(0),
        ot_sig
    )
}

/// Returns true when a saved LKG config represents a degraded fallback
/// (all-CPU MoE spill, partial GPU, CPU-only, auto q4_0 KV, or reduced context)
/// that should be deferred behind fresh estimates so transient VRAM pressure
/// never permanently locks degraded performance.
pub fn is_lkg_degraded(
    lkg: &WorkingConfig,
    layers_total: usize,
    has_explicit_kv: bool,
    prefer_quantized_kv: bool,
    requested_context: Option<usize>,
    target_context: usize,
) -> bool {
    if lkg.degraded == Some(true) {
        return true;
    }
    if matches!(
        lkg.strategy,
        Some(OffloadStrategy::CpuOnly | OffloadStrategy::PartialGpu)
    ) {
        return true;
    }
    if lkg.strategy == Some(OffloadStrategy::MoeHybrid)
        && layers_total > 0
        && lkg.cpu_moe_layers.is_some_and(|n| n >= layers_total)
    {
        return true;
    }
    if lkg.auto_kv == Some(true)
        && (lkg.cache_type_k == Some(KvType::Q4_0) || lkg.cache_type_v == Some(KvType::Q4_0))
        && !has_explicit_kv
        && !prefer_quantized_kv
    {
        return true;
    }
    if requested_context.is_none() && lkg.context < target_context {
        return true;
    }
    false
}

/// Faithful port of `desktop/local.ts::buildRecoveryLadder`.
pub fn build_recovery_ladder(input: &BuildRecoveryLadderInput<'_>) -> Vec<RecoveryAttempt> {
    let engine = input.engine;
    let mode = engine
        .optimization_mode
        .unwrap_or(OptimizationMode::Balanced);
    let preset = preset_for_mode(mode);
    let threads = resolve_optimal_threads(input.logical_cores, mode, engine.threads);
    let base_batch = engine.batch_size.unwrap_or(preset.batch_size);
    let base_ubatch = base_batch.min(engine.ubatch_size.unwrap_or(preset.ubatch_size));
    let flags = collect_extra_arg_flags(&engine.extra_args);
    let has_extra_kv = has_flag(
        &engine.extra_args,
        &["--cache-type-k", "-ctk", "--cache-type-v", "-ctv"],
    );
    let has_explicit_kv =
        engine.cache_type_k.is_some() || engine.cache_type_v.is_some() || has_extra_kv;
    let has_explicit_layers = engine.n_gpu_layers.is_some();
    let requested_fa = engine.flash_attn.unwrap_or(preset.flash_attn);
    let layers_total = input
        .arch
        .as_ref()
        .and_then(|a| a.block_count)
        .filter(|&b| b > 0)
        .unwrap_or(32);
    let caps = input.capabilities;
    let cache_reuse = (caps.is_some_and(|c| c.cache_reuse) && !flags.has_extra_cache_reuse)
        .then_some(DEFAULT_AGENT_CACHE_REUSE);
    let arch_info = input
        .arch
        .as_ref()
        .map(GgufArchitectureHint::to_architecture_info);

    let mut attempts = Vec::new();
    let mut seen = BTreeSet::new();

    let mut push_attempt = |mut candidate: RecoveryAttempt| {
        let dev = input
            .detected_devices
            .iter()
            .find(|d| d.id == candidate.backend);
        let is_cpu = candidate.backend == "cpu";
        let is_dedicated = !is_cpu
            && if Some(candidate.backend.as_str()) == input.detected_device.as_deref() {
                input.detected_total_vram > 0.0
            } else {
                dev.is_some_and(|d| is_dedicated_name(&d.name))
            };
        let free_vram_mb = if is_cpu {
            0.0
        } else if Some(candidate.backend.as_str()) == input.detected_device.as_deref() {
            input.detected_free_vram
        } else {
            dev.map_or(0.0, |d| d.free_mb)
        };
        let total_vram_mb = if is_cpu {
            0.0
        } else if Some(candidate.backend.as_str()) == input.detected_device.as_deref() {
            input.detected_total_vram
        } else {
            dev.map_or(free_vram_mb, |d| d.total_mb)
        };
        let effective_fa = if caps.is_some_and(|c| !c.flash_attn) {
            false
        } else {
            candidate.flash_attn
        };
        let effective_cpu_moe = if caps.is_some_and(|c| c.n_cpu_moe) {
            candidate.cpu_moe_layers
        } else {
            None
        };
        let mut estimate = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: input.model_size_bytes as f64,
            context_size: candidate.context_size,
            cache_type_k: candidate.cache_type_k.map(|k| k.as_str().to_string()),
            cache_type_v: candidate.cache_type_v.map(|k| k.as_str().to_string()),
            batch_size: Some(candidate.batch_size),
            ubatch_size: Some(candidate.ubatch_size),
            flash_attn: Some(effective_fa),
            mmproj_size_bytes: input.mmproj_size_bytes.map(|b| b as f64),
            n_gpu_layers: Some(if is_cpu { 0 } else { candidate.n_gpu_layers }),
            cpu_moe_layers: effective_cpu_moe,
            arch: arch_info.clone(),
            hardware: HardwareBudget {
                total_ram_mb: input.total_ram_mb,
                available_ram_mb: input.available_ram_mb,
                commit_free_mb: input.commit_free_mb,
                total_vram_mb: Some(if is_dedicated { total_vram_mb } else { 0.0 }),
                free_vram_mb: Some(if is_dedicated { free_vram_mb } else { 0.0 }),
                is_unified_memory: Some(input.is_unified_memory),
            },
            optimization_mode: Some(mode),
        });
        let strat = candidate.strategy;
        let use_hybrid = should_use_hybrid_memory_flags(
            estimate.streamed_table_mb,
            strat,
            estimate.risk,
            estimate.weights_mb,
            estimate.usable_vram_mb,
            is_dedicated,
        );
        candidate.server_path = candidate
            .server_path
            .or_else(|| dev.and_then(|d| d.server_path.clone()));
        candidate.flash_attn = effective_fa;
        candidate.cpu_moe_layers = effective_cpu_moe;
        candidate.cache_reuse = candidate.cache_reuse.or(cache_reuse);
        candidate.lazy_mode = candidate.lazy_mode.or_else(|| {
            (use_hybrid
                && estimate.streamed_table_mb > 0.0
                && caps.and_then(|c| c.lazy_mode) == Some(true))
            .then_some(LazyMode::On)
        });
        candidate.load_mode = candidate.load_mode.or_else(|| {
            (use_hybrid && caps.and_then(|c| c.load_mode) == Some(true)).then_some(LoadMode::Mmap)
        });
        candidate.no_repack = candidate.no_repack.or_else(|| {
            (use_hybrid && caps.and_then(|c| c.no_repack) == Some(true)).then_some(true)
        });
        candidate.cache_ram = candidate
            .cache_ram
            .or_else(|| (use_hybrid && caps.and_then(|c| c.cache_ram) == Some(true)).then_some(0));
        candidate.fit_off = candidate.fit_off.or_else(|| {
            (use_hybrid && strat == OffloadStrategy::MoeHybrid && caps.is_some_and(|c| c.fit))
                .then_some(true)
        });
        if candidate.spec_type.is_none() {
            let (st, dm) = resolve_spec_type(engine, caps);
            candidate.spec_type = st;
            if candidate.spec_draft_max.is_none() {
                candidate.spec_draft_max = dm;
            }
        }
        if candidate.tensor_overrides.is_some()
            && candidate.estimate.strategy == OffloadStrategy::PartialGpu
            && candidate.estimate.total_layers > 0
        {
            // Keep precomputed tensor-spill estimate provided by the caller.
            estimate = candidate.estimate.clone();
        }
        candidate.estimate = estimate;

        let sig = attempt_signature(&candidate);
        if seen.insert(sig) {
            attempts.push(candidate);
        }
    };

    let empty_estimate = MemoryEstimate {
        streamed_table_mb: 0.0,
        commit_free_mb: None,
        weights_mb: 0.0,
        mmproj_mb: 0.0,
        kv_cache_mb: 0.0,
        kv_layer_count: None,
        recurrent_state_mb: None,
        compute_buffer_mb: 0.0,
        gpu_weights_mb: 0.0,
        cpu_weights_mb: 0.0,
        gpu_required_mb: 0.0,
        cpu_required_mb: 0.0,
        total_required_mb: 0.0,
        vram_headroom_mb: 0.0,
        ram_headroom_mb: 0.0,
        usable_vram_mb: 0.0,
        usable_ram_mb: 0.0,
        effective_layers: 0,
        total_layers: 0,
        recommended_gpu_layers: 0,
        is_moe: false,
        estimated_attention_mb: 0.0,
        estimated_expert_mb: 0.0,
        recommended_cpu_moe_layers: 0,
        strategy: OffloadStrategy::CpuOnly,
        explanation: String::new(),
        fits_gpu: false,
        fits_ram: false,
        risk: MemoryRisk::Comfortable,
        used_exact_metadata: false,
        warnings: Vec::new(),
    };

    let lkg_deferred = input.last_known_good.is_some_and(|lkg| {
        is_lkg_degraded(
            lkg,
            layers_total,
            has_explicit_kv,
            preset.prefer_quantized_kv,
            input.requested_context,
            input.target_context,
        )
    });

    let push_lkg = |push: &mut dyn FnMut(RecoveryAttempt)| {
        let Some(lkg) = input.last_known_good else {
            return;
        };
        let backend_allowed = input.backends.iter().any(|b| b == &lkg.backend);
        let context_allowed = input.requested_context.is_none_or(|rc| lkg.context == rc);
        let layers_allowed = !has_explicit_layers || Some(lkg.n_gpu_layers) == engine.n_gpu_layers;
        if !backend_allowed || !context_allowed || !layers_allowed {
            return;
        }
        let fa_req = lkg.flash_attn_mode.or(if lkg.flash_attn == Some(false) {
            Some(crate::desktop_store::memory::FlashAttnMode::Off)
        } else {
            Some(requested_fa)
        });
        let fa = resolve_flash_attn_compatibility(
            &lkg.backend,
            lkg.cache_type_k,
            lkg.cache_type_v,
            fa_req,
        );
        let batch = lkg.batch_size.unwrap_or(base_batch);
        push(RecoveryAttempt {
            backend: lkg.backend.clone(),
            server_path: lkg.server_path.clone(),
            n_gpu_layers: if lkg.backend == "cpu" {
                0
            } else {
                lkg.n_gpu_layers
            },
            cpu_moe_layers: lkg.cpu_moe_layers,
            context_size: lkg.context,
            cache_type_k: lkg.cache_type_k,
            cache_type_v: lkg.cache_type_v,
            batch_size: batch,
            ubatch_size: batch.min(lkg.ubatch_size.unwrap_or(base_ubatch)),
            threads: lkg.threads.unwrap_or(threads),
            flash_attn: fa.enabled,
            cache_reuse: lkg.cache_reuse.or(cache_reuse),
            lazy_mode: lkg.lazy_mode,
            load_mode: lkg.load_mode,
            no_repack: lkg.no_repack,
            cache_ram: lkg.cache_ram,
            fit_off: lkg.fit_off,
            spec_type: None,
            spec_draft_max: None,
            tensor_overrides: None,
            strategy: lkg.strategy.unwrap_or(OffloadStrategy::FullGpu),
            auto_kv: lkg.auto_kv.unwrap_or(false),
            label: format!(
                "Last working ({}, {}K, {})",
                lkg.backend,
                (lkg.context as f64 / 1024.0).round() as usize,
                lkg.cache_type_k.map_or("f16", KvType::as_str)
            ),
            source: RecoverySource::LastGood,
            estimate: empty_estimate.clone(),
        });
    };

    if !lkg_deferred {
        push_lkg(&mut push_attempt);
    }

    for backend in &input.backends {
        let is_cpu = backend == "cpu";
        let selected_dev = input.detected_devices.iter().find(|d| &d.id == backend);
        let (free_dedicated_mb, total_dedicated_mb) = if is_cpu {
            (0.0, 0.0)
        } else if Some(backend.as_str()) == input.detected_device.as_deref() {
            (input.detected_free_vram, input.detected_total_vram)
        } else {
            selected_dev
                .filter(|d| is_dedicated_name(&d.name))
                .map_or((0.0, 0.0), |d| (d.free_mb, d.total_mb))
        };
        let context_size = if input.requested_context.is_none() && is_cpu {
            input.target_context.min(preset.cpu_context_cap)
        } else if input.requested_context.is_none() {
            input.target_context.min(preset.max_auto_context)
        } else {
            input.target_context
        };

        if is_cpu {
            let default_kv = preset.default_kv.and_then(KvType::parse);
            let kv_k = if has_explicit_kv {
                engine.cache_type_k
            } else if preset.prefer_quantized_kv {
                default_kv
            } else {
                engine.cache_type_k
            };
            let kv_v = if has_explicit_kv {
                engine.cache_type_v
            } else if preset.prefer_quantized_kv {
                default_kv
            } else {
                engine.cache_type_v
            };
            let fa = resolve_flash_attn_compatibility("cpu", kv_k, kv_v, Some(requested_fa));
            push_attempt(RecoveryAttempt {
                backend: "cpu".to_string(),
                server_path: None,
                n_gpu_layers: 0,
                cpu_moe_layers: None,
                context_size,
                cache_type_k: kv_k,
                cache_type_v: kv_v,
                batch_size: base_batch.min(1024),
                ubatch_size: base_ubatch.min(256),
                threads,
                flash_attn: fa.enabled,
                cache_reuse: None,
                lazy_mode: None,
                load_mode: None,
                no_repack: None,
                cache_ram: None,
                fit_off: None,
                spec_type: None,
                spec_draft_max: None,
                tensor_overrides: None,
                strategy: OffloadStrategy::CpuOnly,
                auto_kv: !has_explicit_kv && kv_k.is_some(),
                label: format!("CPU ({}K)", (context_size as f64 / 1024.0).round() as usize),
                source: RecoverySource::CpuFallback,
                estimate: empty_estimate.clone(),
            });
            continue;
        }

        let strict = engine.strict_accuracy == Some(true);
        let kv_attempts = if has_explicit_kv {
            build_kv_fallback_plan(
                free_dedicated_mb,
                context_size as f64,
                engine.cache_type_k,
                engine.cache_type_v,
                has_extra_kv,
                strict,
            )
        } else if preset.prefer_quantized_kv {
            if let Some(dk) = preset.default_kv.and_then(KvType::parse) {
                let adj = if strict && dk == KvType::Q4_0 {
                    KvType::Q8_0
                } else {
                    dk
                };
                let mut list = vec![crate::runtime::catalog::KvAttempt {
                    cache_type_k: Some(adj),
                    cache_type_v: Some(adj),
                    auto: true,
                }];
                list.extend(build_kv_fallback_plan(
                    free_dedicated_mb,
                    context_size as f64,
                    None,
                    None,
                    false,
                    strict,
                ));
                list
            } else {
                build_kv_fallback_plan(
                    free_dedicated_mb,
                    context_size as f64,
                    None,
                    None,
                    false,
                    strict,
                )
            }
        } else {
            build_kv_fallback_plan(
                free_dedicated_mb,
                context_size as f64,
                None,
                None,
                false,
                strict,
            )
        };

        let primary_ngl = engine.n_gpu_layers.unwrap_or(999);
        if !has_explicit_layers
            && !flags.has_extra_cpu_moe
            && free_dedicated_mb > 0.0
            && caps.is_some_and(|c| c.n_cpu_moe)
        {
            let probe_kv_k = if has_explicit_kv {
                engine.cache_type_k
            } else if preset.prefer_quantized_kv {
                let dk = preset.default_kv.and_then(KvType::parse);
                if strict && dk == Some(KvType::Q4_0) {
                    Some(KvType::Q8_0)
                } else {
                    dk
                }
            } else {
                Some(KvType::Q8_0)
            };
            let probe_kv_v = if has_explicit_kv {
                engine.cache_type_v
            } else if preset.prefer_quantized_kv {
                let dk = preset.default_kv.and_then(KvType::parse);
                if strict && dk == Some(KvType::Q4_0) {
                    Some(KvType::Q8_0)
                } else {
                    dk
                }
            } else {
                Some(KvType::Q8_0)
            };
            let probe_fa = resolve_flash_attn_compatibility(
                backend,
                probe_kv_k,
                probe_kv_v,
                Some(requested_fa),
            );
            let probe_est = estimate_load_memory(&MemoryEstimateInput {
                model_size_bytes: input.model_size_bytes as f64,
                context_size,
                cache_type_k: probe_kv_k.map(|k| k.as_str().to_string()),
                cache_type_v: probe_kv_v.map(|k| k.as_str().to_string()),
                batch_size: Some(base_batch.min(512)),
                ubatch_size: Some(base_ubatch.min(256)),
                flash_attn: Some(probe_fa.enabled),
                mmproj_size_bytes: input.mmproj_size_bytes.map(|b| b as f64),
                n_gpu_layers: Some(layers_total),
                cpu_moe_layers: None,
                arch: arch_info.clone(),
                hardware: HardwareBudget {
                    total_ram_mb: input.total_ram_mb,
                    available_ram_mb: input.available_ram_mb,
                    commit_free_mb: input.commit_free_mb,
                    total_vram_mb: Some(total_dedicated_mb),
                    free_vram_mb: Some(free_dedicated_mb),
                    is_unified_memory: Some(input.is_unified_memory),
                },
                optimization_mode: Some(mode),
            });
            if probe_est.is_moe
                && probe_est.strategy == OffloadStrategy::MoeHybrid
                && probe_est.recommended_cpu_moe_layers > 0
            {
                let target_cpu_moe = engine
                    .cpu_moe_layers
                    .map(|n| n.min(layers_total))
                    .unwrap_or(probe_est.recommended_cpu_moe_layers);
                let mut steps = Vec::new();
                let raw_steps = if engine.cpu_moe_layers.is_some() {
                    vec![target_cpu_moe, layers_total]
                } else {
                    vec![
                        target_cpu_moe,
                        (target_cpu_moe + 4).min(layers_total),
                        layers_total,
                    ]
                };
                for s in raw_steps {
                    if !steps.contains(&s) {
                        steps.push(s);
                    }
                }
                for cpu_moe in steps {
                    push_attempt(RecoveryAttempt {
                        backend: backend.clone(),
                        server_path: None,
                        n_gpu_layers: layers_total,
                        cpu_moe_layers: Some(cpu_moe),
                        context_size,
                        cache_type_k: probe_kv_k,
                        cache_type_v: probe_kv_v,
                        batch_size: base_batch.min(512),
                        ubatch_size: base_ubatch.min(256),
                        threads,
                        flash_attn: probe_fa.enabled,
                        cache_reuse: None,
                        lazy_mode: None,
                        load_mode: None,
                        no_repack: None,
                        cache_ram: None,
                        fit_off: None,
                        spec_type: None,
                        spec_draft_max: None,
                        tensor_overrides: None,
                        strategy: OffloadStrategy::MoeHybrid,
                        auto_kv: !has_explicit_kv,
                        label: format!(
                            "{backend} MoE hybrid (--n-cpu-moe {cpu_moe}, {}K)",
                            (context_size as f64 / 1024.0).round() as usize
                        ),
                        source: RecoverySource::MoeHybrid,
                        estimate: empty_estimate.clone(),
                    });
                }
            }
        }

        for (i, kv) in kv_attempts.iter().enumerate() {
            let fa = resolve_flash_attn_compatibility(
                backend,
                kv.cache_type_k,
                kv.cache_type_v,
                Some(requested_fa),
            );
            push_attempt(RecoveryAttempt {
                backend: backend.clone(),
                server_path: None,
                n_gpu_layers: primary_ngl,
                cpu_moe_layers: None,
                context_size,
                cache_type_k: kv.cache_type_k,
                cache_type_v: kv.cache_type_v,
                batch_size: base_batch,
                ubatch_size: base_ubatch,
                threads,
                flash_attn: fa.enabled,
                cache_reuse: None,
                lazy_mode: None,
                load_mode: None,
                no_repack: None,
                cache_ram: None,
                fit_off: None,
                spec_type: None,
                spec_draft_max: None,
                tensor_overrides: None,
                strategy: OffloadStrategy::FullGpu,
                auto_kv: kv.auto,
                label: format!(
                    "{backend} ({}K, {})",
                    (context_size as f64 / 1024.0).round() as usize,
                    kv.cache_type_k.map_or("f16", KvType::as_str)
                ),
                source: if i == 0 {
                    RecoverySource::Primary
                } else {
                    RecoverySource::KvFallback
                },
                estimate: empty_estimate.clone(),
            });
        }

        if !has_explicit_layers && free_dedicated_mb > 0.0 {
            let safest_kv = kv_attempts.last().copied();
            let probe_kv_k = if has_explicit_kv {
                engine.cache_type_k
            } else if preset.prefer_quantized_kv {
                let dk = preset.default_kv.and_then(KvType::parse);
                if strict && dk == Some(KvType::Q4_0) {
                    Some(KvType::Q8_0)
                } else {
                    dk
                }
            } else {
                Some(KvType::Q8_0)
            };
            let probe_kv_v = if has_explicit_kv {
                engine.cache_type_v
            } else if preset.prefer_quantized_kv {
                let dk = preset.default_kv.and_then(KvType::parse);
                if strict && dk == Some(KvType::Q4_0) {
                    Some(KvType::Q8_0)
                } else {
                    dk
                }
            } else {
                Some(KvType::Q8_0)
            };
            let probe_fa = resolve_flash_attn_compatibility(
                backend,
                probe_kv_k,
                probe_kv_v,
                Some(requested_fa),
            );
            let probe_est = estimate_load_memory(&MemoryEstimateInput {
                model_size_bytes: input.model_size_bytes as f64,
                context_size,
                cache_type_k: probe_kv_k.map(|k| k.as_str().to_string()),
                cache_type_v: probe_kv_v.map(|k| k.as_str().to_string()),
                batch_size: Some(base_batch.min(512)),
                ubatch_size: Some(base_ubatch.min(128)),
                flash_attn: Some(probe_fa.enabled),
                mmproj_size_bytes: input.mmproj_size_bytes.map(|b| b as f64),
                n_gpu_layers: Some(layers_total),
                cpu_moe_layers: None,
                arch: arch_info.clone(),
                hardware: HardwareBudget {
                    total_ram_mb: input.total_ram_mb,
                    available_ram_mb: input.available_ram_mb,
                    commit_free_mb: input.commit_free_mb,
                    total_vram_mb: Some(total_dedicated_mb),
                    free_vram_mb: Some(free_dedicated_mb),
                    is_unified_memory: Some(input.is_unified_memory),
                },
                optimization_mode: Some(mode),
            });
            let safe_layers = estimate_safe_gpu_layers(&probe_est);
            if probe_est.is_moe
                && caps.is_some_and(|c| c.n_cpu_moe)
                && !flags.has_extra_cpu_moe
                && probe_est.recommended_cpu_moe_layers > 0
            {
                let kv_k = if has_explicit_kv {
                    safest_kv.and_then(|s| s.cache_type_k)
                } else {
                    probe_kv_k
                };
                let kv_v = if has_explicit_kv {
                    safest_kv.and_then(|s| s.cache_type_v)
                } else {
                    probe_kv_v
                };
                let mut moe_steps = Vec::new();
                for s in [
                    probe_est.recommended_cpu_moe_layers,
                    (probe_est.recommended_cpu_moe_layers + 5).min(layers_total),
                    layers_total,
                ] {
                    if !moe_steps.contains(&s) {
                        moe_steps.push(s);
                    }
                }
                for cpu_moe in moe_steps {
                    push_attempt(RecoveryAttempt {
                        backend: backend.clone(),
                        server_path: None,
                        n_gpu_layers: layers_total,
                        cpu_moe_layers: Some(cpu_moe),
                        context_size,
                        cache_type_k: kv_k,
                        cache_type_v: kv_v,
                        batch_size: base_batch.min(512),
                        ubatch_size: base_ubatch.min(256),
                        threads,
                        flash_attn: probe_fa.enabled,
                        cache_reuse: None,
                        lazy_mode: None,
                        load_mode: None,
                        no_repack: None,
                        cache_ram: None,
                        fit_off: None,
                        spec_type: None,
                        spec_draft_max: None,
                        tensor_overrides: None,
                        strategy: OffloadStrategy::MoeHybrid,
                        auto_kv: !has_explicit_kv,
                        label: format!(
                            "{backend} MoE hybrid (--n-cpu-moe {cpu_moe}, {}K)",
                            (context_size as f64 / 1024.0).round() as usize
                        ),
                        source: RecoverySource::MoeHybrid,
                        estimate: empty_estimate.clone(),
                    });
                }
            }

            let should_try_partial = matches!(probe_est.risk, MemoryRisk::Oom | MemoryRisk::High)
                || safe_layers < layers_total;
            if should_try_partial && safe_layers > 0 && safe_layers < layers_total {
                let kv_k = if has_explicit_kv {
                    safest_kv.and_then(|s| s.cache_type_k)
                } else {
                    probe_kv_k
                };
                let kv_v = if has_explicit_kv {
                    safest_kv.and_then(|s| s.cache_type_v)
                } else {
                    probe_kv_v
                };
                if !probe_est.is_moe {
                    let is_dedicated = if Some(backend.as_str()) == input.detected_device.as_deref()
                    {
                        input.detected_total_vram > 0.0
                    } else {
                        input
                            .detected_devices
                            .iter()
                            .find(|d| d.id == *backend)
                            .is_some_and(|d| is_dedicated_name(&d.name))
                    };
                    if let Some(spill) = resolve_dense_tensor_spill(
                        &probe_est,
                        input.arch.as_ref(),
                        preset.gpu_offload_bias,
                        is_dedicated,
                        caps,
                        has_explicit_layers,
                        flags.has_extra_override_tensor,
                    ) {
                        let spill_est = apply_tensor_override_estimate(
                            &probe_est,
                            &spill,
                            input.available_ram_mb,
                            free_dedicated_mb,
                        );
                        push_attempt(RecoveryAttempt {
                            backend: backend.clone(),
                            server_path: None,
                            n_gpu_layers: layers_total,
                            cpu_moe_layers: None,
                            context_size,
                            cache_type_k: kv_k,
                            cache_type_v: kv_v,
                            batch_size: base_batch.min(512),
                            ubatch_size: base_ubatch.min(128),
                            threads,
                            flash_attn: probe_fa.enabled,
                            cache_reuse: None,
                            lazy_mode: None,
                            load_mode: None,
                            no_repack: None,
                            cache_ram: None,
                            fit_off: None,
                            spec_type: None,
                            spec_draft_max: None,
                            tensor_overrides: Some(to_override_rules(&spill.args)),
                            strategy: OffloadStrategy::PartialGpu,
                            auto_kv: !has_explicit_kv,
                            label: format!(
                                "{backend} tensor-spill ({}/{} FFN→CPU, {}K)",
                                spill.spilled_layers.len(),
                                layers_total,
                                (context_size as f64 / 1024.0).round() as usize
                            ),
                            source: RecoverySource::PartialOffload,
                            estimate: spill_est,
                        });
                    }
                }
                push_attempt(RecoveryAttempt {
                    backend: backend.clone(),
                    server_path: None,
                    n_gpu_layers: safe_layers,
                    cpu_moe_layers: None,
                    context_size,
                    cache_type_k: kv_k,
                    cache_type_v: kv_v,
                    batch_size: base_batch.min(512),
                    ubatch_size: base_ubatch.min(128),
                    threads,
                    flash_attn: probe_fa.enabled,
                    cache_reuse: None,
                    lazy_mode: None,
                    load_mode: None,
                    no_repack: None,
                    cache_ram: None,
                    fit_off: None,
                    spec_type: None,
                    spec_draft_max: None,
                    tensor_overrides: None,
                    strategy: OffloadStrategy::PartialGpu,
                    auto_kv: !has_explicit_kv,
                    label: format!(
                        "{backend} partial ({safe_layers}/{layers_total} layers, {}K)",
                        (context_size as f64 / 1024.0).round() as usize
                    ),
                    source: RecoverySource::PartialOffload,
                    estimate: empty_estimate.clone(),
                });
                if safe_layers >= 8 {
                    let half = (safe_layers / 2).max(1);
                    push_attempt(RecoveryAttempt {
                        backend: backend.clone(),
                        server_path: None,
                        n_gpu_layers: half,
                        cpu_moe_layers: None,
                        context_size,
                        cache_type_k: kv_k,
                        cache_type_v: kv_v,
                        batch_size: base_batch.min(512),
                        ubatch_size: base_ubatch.min(128),
                        threads,
                        flash_attn: probe_fa.enabled,
                        cache_reuse: None,
                        lazy_mode: None,
                        load_mode: None,
                        no_repack: None,
                        cache_ram: None,
                        fit_off: None,
                        spec_type: None,
                        spec_draft_max: None,
                        tensor_overrides: None,
                        strategy: OffloadStrategy::PartialGpu,
                        auto_kv: !has_explicit_kv,
                        label: format!(
                            "{backend} partial ({half}/{layers_total} layers, {}K)",
                            (context_size as f64 / 1024.0).round() as usize
                        ),
                        source: RecoverySource::PartialOffload,
                        estimate: empty_estimate.clone(),
                    });
                }
            }

            if input.requested_context.is_none() && context_size > 4096 {
                let reduced_ctx = if context_size > 16384 {
                    16384
                } else if context_size > 8192 {
                    8192
                } else {
                    4096
                };
                let reduced_kv = if strict { KvType::Q8_0 } else { KvType::Q4_0 };
                let kv_k = if has_explicit_kv {
                    engine.cache_type_k
                } else {
                    Some(reduced_kv)
                };
                let kv_v = if has_explicit_kv {
                    engine.cache_type_v
                } else {
                    Some(reduced_kv)
                };
                let fa = resolve_flash_attn_compatibility(
                    backend,
                    kv_k,
                    kv_v,
                    Some(crate::desktop_store::memory::FlashAttnMode::On),
                );
                push_attempt(RecoveryAttempt {
                    backend: backend.clone(),
                    server_path: None,
                    n_gpu_layers: if safe_layers > 0 && safe_layers < layers_total {
                        safe_layers
                    } else {
                        primary_ngl
                    },
                    cpu_moe_layers: None,
                    context_size: reduced_ctx,
                    cache_type_k: kv_k,
                    cache_type_v: kv_v,
                    batch_size: base_batch.min(512),
                    ubatch_size: base_ubatch.min(128),
                    threads,
                    flash_attn: fa.enabled,
                    cache_reuse: None,
                    lazy_mode: None,
                    load_mode: None,
                    no_repack: None,
                    cache_ram: None,
                    fit_off: None,
                    spec_type: None,
                    spec_draft_max: None,
                    tensor_overrides: None,
                    strategy: OffloadStrategy::PartialGpu,
                    auto_kv: !has_explicit_kv,
                    label: format!(
                        "{backend} reduced context ({}K, {})",
                        (reduced_ctx as f64 / 1024.0).round() as usize,
                        kv_k.map_or("f16", KvType::as_str)
                    ),
                    source: RecoverySource::ContextFallback,
                    estimate: empty_estimate.clone(),
                });
            }
        }
    }

    if lkg_deferred {
        push_lkg(&mut push_attempt);
    }

    attempts
}

#[cfg(test)]
mod tests {
    use super::*;
    use regex::Regex;
    use std::collections::BTreeMap;

    const MIB: f64 = 1024.0 * 1024.0;

    fn dense_4b_arch() -> GgufArchitectureHint {
        GgufArchitectureHint {
            architecture: Some("qwen3".to_string()),
            block_count: Some(36),
            embedding_length: Some(2560),
            feed_forward_length: Some(9728),
            attention_head_count: Some(32),
            attention_head_count_kv: Some(8),
            key_length: Some(128),
            value_length: Some(128),
            is_moe: Some(false),
            ..Default::default()
        }
    }

    fn dense_14b_arch() -> GgufArchitectureHint {
        GgufArchitectureHint {
            architecture: Some("qwen3".to_string()),
            block_count: Some(40),
            embedding_length: Some(5120),
            feed_forward_length: Some(17408),
            attention_head_count: Some(40),
            attention_head_count_kv: Some(8),
            key_length: Some(128),
            value_length: Some(128),
            is_moe: Some(false),
            ..Default::default()
        }
    }

    fn moe_30b_arch() -> GgufArchitectureHint {
        GgufArchitectureHint {
            architecture: Some("qwen3moe".to_string()),
            block_count: Some(48),
            embedding_length: Some(2048),
            feed_forward_length: Some(6144),
            expert_feed_forward_length: Some(768),
            expert_count: Some(128),
            expert_used_count: Some(8),
            attention_head_count: Some(32),
            attention_head_count_kv: Some(4),
            key_length: Some(128),
            value_length: Some(128),
            is_moe: Some(true),
            ..Default::default()
        }
    }

    fn hw_6gb() -> LaunchHardwareInfo {
        LaunchHardwareInfo {
            total_ram_mb: 32768.0,
            available_ram_mb: 24000.0,
            commit_free_mb: None,
            total_vram_mb: 6144.0,
            free_vram_mb: 5600.0,
            device: Some("Vulkan0".to_string()),
            is_unified_memory: false,
            logical_cores: 12,
        }
    }

    fn full_caps() -> ServerCapabilities {
        ServerCapabilities {
            binary_path: "mock-modern".to_string(),
            probed: true,
            n_cpu_moe: true,
            override_tensor: true,
            flash_attn: true,
            cache_type_k: true,
            cache_type_v: true,
            cache_reuse: true,
            slot_prompt_similarity: true,
            mmap: true,
            mlock: true,
            fit: true,
            lazy_mode: Some(true),
            load_mode: Some(true),
            no_repack: Some(true),
            cache_ram: Some(true),
            moe_cache_fit: None,
            ple: None,
            spec_type: Some(true),
            ngram_simple: Some(true),
            draft_mtp: Some(true),
            spec_draft_n_max: Some(true),
        }
    }

    fn legacy_caps() -> ServerCapabilities {
        ServerCapabilities {
            binary_path: "mock-legacy".to_string(),
            probed: true,
            mmap: true,
            ..Default::default()
        }
    }

    #[test]
    fn format_layer_alternation_matches_exact_sets() {
        let cases: Vec<Vec<usize>> = vec![
            vec![0],
            vec![7],
            vec![0, 1, 2, 3],
            (0..12).collect(),
            vec![1, 3, 5, 6, 7, 10, 11, 19, 20, 21, 39],
            (0..40).collect(),
            vec![1, 2, 10, 11, 12, 100, 101],
        ];
        for raw in cases {
            let expected: BTreeSet<usize> = raw.iter().copied().collect();
            let alt = format_layer_alternation(&raw);
            let re = Regex::new(&format!(r"^blk\.{alt}\.ffn_(gate|up|down|gate_up)\.")).unwrap();
            for n in 0..=150 {
                let want = expected.contains(&n);
                assert_eq!(re.is_match(&format!("blk.{n}.ffn_gate.weight")), want);
                assert!(!re.is_match(&format!("blk.{n}.attn_q.weight")));
                assert!(!re.is_match(&format!("blk.{n}.ffn_up_exps.weight")));
            }
        }
        assert_eq!(format_layer_alternation(&[]), "");
    }

    #[test]
    fn plan_tensor_overrides_picks_largest_ffn_and_rejects_unsafe() {
        let layout = TensorLayoutSummary {
            count: 16,
            bytes: 6000.0 * MIB,
            experts: 0.0,
            layers: [1200.0, 1200.0, 1200.0, 2400.0]
                .iter()
                .map(|m| m * MIB)
                .collect(),
            routed: vec![],
            ffn: Some(
                [800.0, 800.0, 800.0, 2000.0]
                    .iter()
                    .map(|m| m * MIB)
                    .collect(),
            ),
            groups: BTreeMap::new(),
            types: BTreeMap::new(),
        };
        let plan = plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 6000.0,
            total_layers: 4,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 800.0,
            layout: Some(layout.clone()),
            embedding_length: None,
            feed_forward_length: None,
            attention_head_count: None,
            attention_head_count_kv: None,
            key_length: None,
            value_length: None,
            is_moe: Some(false),
        })
        .expect("plan");
        assert_eq!(plan.spilled_layers, vec![3]);
        assert_eq!(plan.source, TensorOverrideSource::Layout);
        assert!(plan.fits_vram);
        assert_eq!(plan.estimated_gpu_mb, 4800.0);

        // MoE rejected
        assert!(plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 6000.0,
            total_layers: 4,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 800.0,
            layout: Some(layout.clone()),
            embedding_length: None,
            feed_forward_length: None,
            attention_head_count: None,
            attention_head_count_kv: None,
            key_length: None,
            value_length: None,
            is_moe: Some(true),
        })
        .is_none());

        // Fixed KV > budget rejected
        assert!(plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 6000.0,
            total_layers: 4,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 5200.0,
            layout: Some(layout),
            embedding_length: None,
            feed_forward_length: None,
            attention_head_count: None,
            attention_head_count_kv: None,
            key_length: None,
            value_length: None,
            is_moe: Some(false),
        })
        .is_none());
    }

    #[test]
    fn launch_plan_gates_capabilities_and_emits_moe_hybrid_and_tensor_spill() {
        let modern_moe = build_optimal_launch_plan(&OptimalLaunchPlanInput {
            hardware: hw_6gb(),
            model_size_bytes: (17.3 * 1024.0 * MIB) as u64,
            mmproj_size_bytes: None,
            arch: Some(moe_30b_arch()),
            context_size: 16384,
            requested_context: None,
            engine: None,
            capabilities: Some(full_caps()),
            backend: None,
        });
        assert_eq!(modern_moe.strategy, OffloadStrategy::MoeHybrid);
        assert!(modern_moe.cpu_moe_layers > 0);
        assert_eq!(modern_moe.n_gpu_layers, 48);
        assert!(modern_moe.extra_args.contains(&"--n-cpu-moe".to_string()));
        assert!(modern_moe.extra_args.contains(&"--cache-reuse".to_string()));

        let legacy_moe = build_optimal_launch_plan(&OptimalLaunchPlanInput {
            hardware: hw_6gb(),
            model_size_bytes: (17.3 * 1024.0 * MIB) as u64,
            mmproj_size_bytes: None,
            arch: Some(moe_30b_arch()),
            context_size: 16384,
            requested_context: None,
            engine: None,
            capabilities: Some(legacy_caps()),
            backend: None,
        });
        assert_eq!(legacy_moe.strategy, OffloadStrategy::PartialGpu);
        assert_eq!(legacy_moe.cpu_moe_layers, 0);
        assert!(!legacy_moe.extra_args.contains(&"--n-cpu-moe".to_string()));
        assert!(!legacy_moe.extra_args.contains(&"-fa".to_string()));

        // Dense 14B overflowing 6GB emits -ot tensor spill with full -ngl.
        let dense_spill = build_optimal_launch_plan(&OptimalLaunchPlanInput {
            hardware: hw_6gb(),
            model_size_bytes: (8.2 * 1024.0 * MIB) as u64,
            mmproj_size_bytes: None,
            arch: Some(dense_14b_arch()),
            context_size: 8192,
            requested_context: None,
            engine: None,
            capabilities: Some(full_caps()),
            backend: None,
        });
        assert_eq!(dense_spill.strategy, OffloadStrategy::PartialGpu);
        assert_eq!(dense_spill.n_gpu_layers, 40);
        assert!(dense_spill.extra_args.contains(&"-ot".to_string()));
        assert!(dense_spill.estimate.fits_gpu);
        assert!(dense_spill.explanation.contains("100% KV cache"));
    }

    #[test]
    fn autotune_deduplicates_filters_oom_respects_pins_and_reranks_benchmarks() {
        let result = autotune_model_config(
            &OptimalLaunchPlanInput {
                hardware: hw_6gb(),
                model_size_bytes: (17.3 * 1024.0 * MIB) as u64,
                mmproj_size_bytes: None,
                arch: Some(moe_30b_arch()),
                context_size: 16384,
                requested_context: None,
                engine: None,
                capabilities: Some(full_caps()),
                backend: None,
            },
            Some(6),
            Some(3),
            Some(|c: &AutotuneCandidate| {
                if c.plan.batch_size == 512 {
                    BenchmarkTiming {
                        prefill: 650.0,
                        decode: 48.0,
                    }
                } else {
                    BenchmarkTiming {
                        prefill: 400.0,
                        decode: 24.0,
                    }
                }
            }),
        );
        assert!(result.candidates.len() >= 2 && result.candidates.len() <= 6);
        let ids: BTreeSet<_> = result.candidates.iter().map(|c| &c.id).collect();
        assert_eq!(ids.len(), result.candidates.len());
        assert!(result
            .candidates
            .iter()
            .all(|c| c.plan.estimate.risk != MemoryRisk::Oom));
        assert!(result.benchmarked >= 1);
        assert!(result.best.measured_score.is_some());

        // Timing failures (0, 0) cannot win.
        let mut call_idx = 0usize;
        let zero_ignored = autotune_model_config(
            &OptimalLaunchPlanInput {
                hardware: hw_6gb(),
                model_size_bytes: 1_000_000_000,
                mmproj_size_bytes: None,
                arch: Some(dense_4b_arch()),
                context_size: 4096,
                requested_context: None,
                engine: None,
                capabilities: Some(full_caps()),
                backend: None,
            },
            Some(4),
            Some(2),
            Some(|_c: &AutotuneCandidate| {
                call_idx += 1;
                if call_idx == 1 {
                    BenchmarkTiming {
                        prefill: 0.0,
                        decode: 0.0,
                    }
                } else {
                    BenchmarkTiming {
                        prefill: 950.0,
                        decode: 38.0,
                    }
                }
            }),
        );
        assert_eq!(zero_ignored.benchmarked, 1);
        assert_eq!(zero_ignored.best.measured_decode, Some(38.0));

        // Pinned layers & KV respected on every candidate.
        let pinned = autotune_model_config::<fn(&AutotuneCandidate) -> BenchmarkTiming>(
            &OptimalLaunchPlanInput {
                hardware: hw_6gb(),
                model_size_bytes: (2.6 * 1024.0 * MIB) as u64,
                mmproj_size_bytes: None,
                arch: Some(dense_4b_arch()),
                context_size: 8192,
                requested_context: None,
                engine: Some(EngineConfig {
                    n_gpu_layers: Some(20),
                    cache_type_k: Some("f16".to_string()),
                    cache_type_v: Some("f16".to_string()),
                    ..Default::default()
                }),
                capabilities: Some(full_caps()),
                backend: None,
            },
            None,
            None,
            None,
        );
        for c in &pinned.candidates {
            assert_eq!(c.plan.n_gpu_layers, 20);
            assert_eq!(c.plan.cache_type_k, Some(KvType::F16));
            assert_eq!(c.plan.cache_type_v, Some(KvType::F16));
        }
    }

    #[test]
    fn recovery_ladder_defers_degraded_lkg_and_promotes_healthy_lkg() {
        let engine = normalize_engine_config(Some(&EngineConfig {
            optimization_mode: Some(OptimizationMode::Balanced),
            ..Default::default()
        }));
        let caps = full_caps();
        let make_lkg =
            |cpu_moe: usize, auto_kv: bool, degraded: Option<bool>, kv: KvType| WorkingConfig {
                model_path: "moe.gguf".to_string(),
                model_size: 100,
                model_mtime_ms: 1,
                engine_key: "{}".to_string(),
                hardware_fingerprint: "fp".to_string(),
                backend: "CUDA0".to_string(),
                n_gpu_layers: 48,
                cpu_moe_layers: Some(cpu_moe),
                context: 16384,
                cache_type_k: Some(kv),
                cache_type_v: Some(kv),
                batch_size: None,
                ubatch_size: None,
                threads: None,
                flash_attn: None,
                flash_attn_mode: None,
                cache_reuse: None,
                lazy_mode: None,
                load_mode: None,
                no_repack: None,
                cache_ram: None,
                fit_off: None,
                server_path: None,
                strategy: Some(OffloadStrategy::MoeHybrid),
                optimization_mode: None,
                auto_kv: Some(auto_kv),
                degraded,
                verified_at: 1,
                last_load_ms: None,
                last_error: None,
            };

        let degraded_lkg = make_lkg(48, true, None, KvType::Q4_0);
        let degraded_ladder = build_recovery_ladder(&BuildRecoveryLadderInput {
            backends: vec!["CUDA0".to_string(), "cpu".to_string()],
            detected_device: Some("CUDA0".to_string()),
            detected_devices: vec![HardwareDeviceInfo {
                id: "CUDA0".to_string(),
                name: "GeForce RTX 4050".to_string(),
                total_mb: 6144.0,
                free_mb: 5800.0,
                server_path: None,
            }],
            detected_free_vram: 5800.0,
            detected_total_vram: 6144.0,
            total_ram_mb: 16384.0,
            available_ram_mb: 12000.0,
            commit_free_mb: None,
            is_unified_memory: false,
            logical_cores: 12,
            target_context: 16384,
            requested_context: None,
            model_size_bytes: (17.3 * 1024.0 * MIB) as u64,
            mmproj_size_bytes: None,
            arch: Some(moe_30b_arch()),
            engine: &engine,
            last_known_good: Some(&degraded_lkg),
            capabilities: Some(&caps),
        });
        assert_ne!(degraded_ladder[0].source, RecoverySource::LastGood);
        assert!(degraded_ladder[0].cpu_moe_layers.is_some_and(|n| n < 48));
        assert!(degraded_ladder
            .iter()
            .any(|s| s.source == RecoverySource::LastGood && s.cpu_moe_layers == Some(48)));

        let healthy_lkg = make_lkg(38, false, Some(false), KvType::Q8_0);
        let healthy_ladder = build_recovery_ladder(&BuildRecoveryLadderInput {
            backends: vec!["CUDA0".to_string(), "cpu".to_string()],
            detected_device: Some("CUDA0".to_string()),
            detected_devices: vec![HardwareDeviceInfo {
                id: "CUDA0".to_string(),
                name: "GeForce RTX 4050".to_string(),
                total_mb: 6144.0,
                free_mb: 5800.0,
                server_path: None,
            }],
            detected_free_vram: 5800.0,
            detected_total_vram: 6144.0,
            total_ram_mb: 16384.0,
            available_ram_mb: 12000.0,
            commit_free_mb: None,
            is_unified_memory: false,
            logical_cores: 12,
            target_context: 16384,
            requested_context: None,
            model_size_bytes: (17.3 * 1024.0 * MIB) as u64,
            mmproj_size_bytes: None,
            arch: Some(moe_30b_arch()),
            engine: &engine,
            last_known_good: Some(&healthy_lkg),
            capabilities: Some(&caps),
        });
        assert_eq!(healthy_ladder[0].source, RecoverySource::LastGood);
        assert_eq!(healthy_ladder[0].cpu_moe_layers, Some(38));
    }

    #[test]
    fn cuda_hybrid_plan_emits_lazy_mmap_norepack_cacheram_fit_flags() {
        let layout = TensorLayoutSummary {
            count: 10,
            bytes: 34000.0 * MIB,
            experts: 11000.0 * MIB,
            layers: vec![300.0 * MIB; 40],
            routed: vec![275.0 * MIB; 40],
            ffn: None,
            groups: BTreeMap::from([
                ("ngram".to_string(), 21760.0 * MIB),
                ("embedding".to_string(), 600.0 * MIB),
            ]),
            types: BTreeMap::new(),
        };
        let arch = GgufArchitectureHint {
            architecture: Some("qwen4exp".to_string()),
            expert_count: Some(256),
            expert_used_count: Some(8),
            block_count: Some(40),
            embedding_length: Some(2048),
            attention_head_count: Some(16),
            attention_head_count_kv: Some(2),
            layout: Some(layout),
            ..Default::default()
        };
        let plan = build_optimal_launch_plan(&OptimalLaunchPlanInput {
            hardware: LaunchHardwareInfo {
                total_ram_mb: 16384.0,
                available_ram_mb: 9000.0,
                commit_free_mb: Some(4200.0),
                total_vram_mb: 6144.0,
                free_vram_mb: 5000.0,
                device: Some("CUDA0".to_string()),
                is_unified_memory: false,
                logical_cores: 12,
            },
            model_size_bytes: (34000.0 * MIB) as u64,
            mmproj_size_bytes: None,
            arch: Some(arch),
            context_size: 8192,
            requested_context: None,
            engine: None,
            capabilities: Some(full_caps()),
            backend: None,
        });
        assert_eq!(plan.strategy, OffloadStrategy::MoeHybrid);
        assert!(plan.cpu_moe_layers > 0);
        assert!(plan.extra_args.contains(&"--no-repack".to_string()));
        assert!(plan.extra_args.contains(&"--load-mode".to_string()));
        assert!(plan.extra_args.contains(&"--lazy-mode".to_string()));
        assert!(plan.extra_args.contains(&"--cache-ram".to_string()));
        assert!(plan.extra_args.contains(&"--fit".to_string()));
        assert!(!should_use_hybrid_memory_flags(
            0.0,
            OffloadStrategy::FullGpu,
            MemoryRisk::Comfortable,
            1000.0,
            4500.0,
            true
        ));
    }

    #[test]
    fn explicit_cpu_moe_layers_and_strict_accuracy_override_auto() {
        let plan = build_optimal_launch_plan(&OptimalLaunchPlanInput {
            hardware: LaunchHardwareInfo {
                total_ram_mb: 16384.0,
                available_ram_mb: 9000.0,
                commit_free_mb: None,
                total_vram_mb: 6144.0,
                free_vram_mb: 5920.0,
                device: Some("CUDA0".to_string()),
                is_unified_memory: false,
                logical_cores: 12,
            },
            model_size_bytes: 15_000_000_000,
            mmproj_size_bytes: None,
            arch: Some(GgufArchitectureHint {
                architecture: Some("qwen4exp".to_string()),
                is_moe: Some(true),
                expert_count: Some(256),
                block_count: Some(41),
                ..Default::default()
            }),
            context_size: 8192,
            requested_context: None,
            engine: Some(EngineConfig {
                cpu_moe_layers: Some(31),
                strict_accuracy: Some(true),
                ..Default::default()
            }),
            capabilities: Some(full_caps()),
            backend: None,
        });
        assert_eq!(plan.cpu_moe_layers, 31);
        assert!(plan.extra_args.contains(&"--n-cpu-moe".to_string()));
        assert!(plan.extra_args.contains(&"31".to_string()));
    }

    #[test]
    fn merge_runtime_extra_args_deduplicates_ot_and_gates_speculative_flags() {
        let caps = full_caps();
        let emitted = merge_runtime_extra_args(
            &[],
            &RuntimeExtraArgOptions {
                batch_size: 512,
                ubatch_size: 256,
                flash_attn: true,
                spec_type: Some(SpeculativeMode::DraftMtp),
                spec_draft_max: Some(1),
                tensor_overrides: Some(vec![
                    r"^blk\.0\.ffn_gate\.=CPU".to_string(),
                    r"^blk\.0\.ffn_gate\.=CPU".to_string(),
                    String::new(),
                ]),
                ..Default::default()
            },
            &RuntimeExtraArgFlags::default(),
            Some(&caps),
        );
        assert_eq!(emitted.iter().filter(|a| a.as_str() == "-ot").count(), 1);
        assert!(emitted.contains(&"--spec-type".to_string()));
        assert!(emitted.contains(&"draft-mtp".to_string()));
        assert!(emitted.contains(&"--spec-draft-n-max".to_string()));
        assert!(emitted.contains(&"1".to_string()));

        let unprobed = legacy_caps();
        let gated = merge_runtime_extra_args(
            &[],
            &RuntimeExtraArgOptions {
                batch_size: 512,
                ubatch_size: 256,
                flash_attn: true,
                spec_type: Some(SpeculativeMode::DraftMtp),
                spec_draft_max: Some(1),
                ..Default::default()
            },
            &RuntimeExtraArgFlags::default(),
            Some(&unprobed),
        );
        assert!(!gated.contains(&"--spec-type".to_string()));
    }

    #[test]
    fn is_lkg_degraded_does_not_short_circuit_on_explicit_false() {
        let base = WorkingConfig {
            model_path: "m.gguf".to_string(),
            model_size: 100,
            model_mtime_ms: 1,
            engine_key: "{}".to_string(),
            hardware_fingerprint: "fp".to_string(),
            backend: "CUDA0".to_string(),
            n_gpu_layers: 36,
            cpu_moe_layers: None,
            context: 131_072,
            cache_type_k: Some(KvType::Q4_0),
            cache_type_v: Some(KvType::Q4_0),
            batch_size: None,
            ubatch_size: None,
            threads: None,
            flash_attn: None,
            flash_attn_mode: None,
            cache_reuse: None,
            lazy_mode: None,
            load_mode: None,
            no_repack: None,
            cache_ram: None,
            fit_off: None,
            server_path: None,
            strategy: Some(OffloadStrategy::FullGpu),
            optimization_mode: None,
            auto_kv: Some(true),
            degraded: Some(false),
            verified_at: 1,
            last_load_ms: None,
            last_error: None,
        };
        // Explicit degraded: Some(false) must still flag auto Q4_0 KV.
        assert!(is_lkg_degraded(&base, 36, false, false, None, 131_072));
        // Reduced context with degraded: Some(false) must still flag degraded.
        let reduced = WorkingConfig {
            context: 32_768,
            auto_kv: Some(false),
            cache_type_k: Some(KvType::Q8_0),
            cache_type_v: Some(KvType::Q8_0),
            ..base.clone()
        };
        assert!(is_lkg_degraded(&reduced, 36, false, false, None, 131_072));
        // PartialGpu / CpuOnly / all-CPU MoeHybrid with degraded: Some(false).
        let partial = WorkingConfig {
            strategy: Some(OffloadStrategy::PartialGpu),
            auto_kv: Some(false),
            cache_type_k: Some(KvType::Q8_0),
            cache_type_v: Some(KvType::Q8_0),
            ..base.clone()
        };
        assert!(is_lkg_degraded(&partial, 36, false, false, None, 131_072));
        // Truly healthy LKG returns false.
        let healthy = WorkingConfig {
            auto_kv: Some(false),
            cache_type_k: Some(KvType::Q8_0),
            cache_type_v: Some(KvType::Q8_0),
            ..base
        };
        assert!(!is_lkg_degraded(&healthy, 36, false, false, None, 131_072));
    }

    #[test]
    fn recovery_ladder_dense_partial_keeps_both_tensor_spill_and_layer_split_fallbacks() {
        let caps = ServerCapabilities {
            flash_attn: true,
            n_cpu_moe: true,
            override_tensor: true,
            ..Default::default()
        };
        let engine = normalize_engine_config(Some(&EngineConfig {
            optimization_mode: Some(OptimizationMode::Balanced),
            ..Default::default()
        }));
        let ladder = build_recovery_ladder(&BuildRecoveryLadderInput {
            backends: vec!["CUDA0".to_string(), "cpu".to_string()],
            detected_device: Some("CUDA0".to_string()),
            detected_devices: vec![HardwareDeviceInfo {
                id: "CUDA0".to_string(),
                name: "NVIDIA RTX 4060".to_string(),
                total_mb: 8192.0,
                free_mb: 7200.0,
                server_path: None,
            }],
            detected_free_vram: 7200.0,
            detected_total_vram: 8192.0,
            total_ram_mb: 32768.0,
            available_ram_mb: 24000.0,
            commit_free_mb: Some(24000.0),
            is_unified_memory: false,
            logical_cores: 16,
            target_context: 16384,
            requested_context: Some(16384),
            model_size_bytes: 9 * 1024 * 1024 * 1024,
            mmproj_size_bytes: None,
            arch: Some(dense_4b_arch()),
            engine: &engine,
            last_known_good: None,
            capabilities: Some(&caps),
        });
        let spill_steps: Vec<_> = ladder
            .iter()
            .filter(|a| a.backend == "CUDA0" && a.tensor_overrides.is_some())
            .collect();
        let partial_fallbacks: Vec<_> = ladder
            .iter()
            .filter(|a| {
                a.backend == "CUDA0"
                    && a.strategy == OffloadStrategy::PartialGpu
                    && a.tensor_overrides.is_none()
            })
            .collect();
        assert!(
            !spill_steps.is_empty(),
            "expected dense tensor-spill attempt: {ladder:?}"
        );
        assert!(spill_steps[0].label.contains("tensor-spill"));
        assert!(spill_steps[0].estimate.gpu_required_mb < 8192.0);
        assert!(
            partial_fallbacks.len() >= 2,
            "expected both safe_layers and half layer-split fallbacks preserved: {ladder:?}"
        );
        assert!(partial_fallbacks
            .iter()
            .all(|a| a.n_gpu_layers < 36 && a.n_gpu_layers > 0));
    }

    #[test]
    fn strict_accuracy_avoids_q4_kv_in_reduced_context_recovery() {
        let engine = normalize_engine_config(Some(&EngineConfig {
            optimization_mode: Some(OptimizationMode::LowMemory),
            strict_accuracy: Some(true),
            ..Default::default()
        }));
        let caps = full_caps();
        let ladder = build_recovery_ladder(&BuildRecoveryLadderInput {
            backends: vec!["CUDA0".to_string(), "cpu".to_string()],
            detected_device: Some("CUDA0".to_string()),
            detected_devices: vec![HardwareDeviceInfo {
                id: "CUDA0".to_string(),
                name: "NVIDIA GeForce RTX 4060".to_string(),
                total_mb: 8192.0,
                free_mb: 7200.0,
                server_path: None,
            }],
            detected_free_vram: 7200.0,
            detected_total_vram: 8192.0,
            total_ram_mb: 32768.0,
            available_ram_mb: 24000.0,
            commit_free_mb: None,
            is_unified_memory: false,
            logical_cores: 12,
            target_context: 32768,
            requested_context: None,
            model_size_bytes: 9 * 1024 * 1024 * 1024,
            mmproj_size_bytes: None,
            arch: Some(dense_4b_arch()),
            engine: &engine,
            last_known_good: None,
            capabilities: Some(&caps),
        });
        let gpu_attempts: Vec<_> = ladder.iter().filter(|a| a.backend == "CUDA0").collect();
        assert!(!gpu_attempts.is_empty());
        assert!(gpu_attempts.iter().all(|a| {
            a.cache_type_k != Some(KvType::Q4_0) && a.cache_type_v != Some(KvType::Q4_0)
        }));
    }
}

//! Faithful port of `desktop/memory.ts`: optimization presets, thread policy,
//! KV cache element sizing, MoE weight splitting, and load-memory estimation.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OptimizationMode {
    Performance,
    #[default]
    Balanced,
    LowMemory,
    BatterySaver,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FlashAttnMode {
    Auto,
    On,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryRisk {
    Comfortable,
    Tight,
    High,
    Oom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OffloadStrategy {
    FullGpu,
    MoeHybrid,
    PartialGpu,
    CpuOnly,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OptimizationPreset {
    pub id: OptimizationMode,
    pub label: &'static str,
    pub description: &'static str,
    pub batch_size: usize,
    pub ubatch_size: usize,
    pub flash_attn: FlashAttnMode,
    pub max_auto_context: usize,
    pub cpu_context_cap: usize,
    pub ram_headroom_ratio: f64,
    pub min_ram_headroom_mb: f64,
    pub vram_headroom_mb: f64,
    pub max_threads_ratio: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_threads_cap: Option<usize>,
    pub prefer_quantized_kv: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_kv: Option<&'static str>,
    pub gpu_offload_bias: f64,
}

pub const OPTIMIZATION_PRESETS: [OptimizationPreset; 4] = [
    OptimizationPreset {
        id: OptimizationMode::Performance,
        label: "Performance",
        description:
            "Maximizes token speed with full GPU offload, larger batches, and tight OS headroom.",
        batch_size: 2048,
        ubatch_size: 512,
        flash_attn: FlashAttnMode::On,
        max_auto_context: 65536,
        cpu_context_cap: 8192,
        ram_headroom_ratio: 0.12,
        min_ram_headroom_mb: 1536.0,
        vram_headroom_mb: 512.0,
        max_threads_ratio: 0.75,
        max_threads_cap: None,
        prefer_quantized_kv: false,
        default_kv: None,
        gpu_offload_bias: 0.94,
    },
    OptimizationPreset {
        id: OptimizationMode::Balanced,
        label: "Balanced",
        description: "Reliable speed and memory headroom for everyday coding.",
        batch_size: 1024,
        ubatch_size: 256,
        flash_attn: FlashAttnMode::Auto,
        max_auto_context: 65536,
        cpu_context_cap: 8192,
        ram_headroom_ratio: 0.15,
        min_ram_headroom_mb: 2048.0,
        vram_headroom_mb: 576.0,
        max_threads_ratio: 0.65,
        max_threads_cap: None,
        prefer_quantized_kv: false,
        default_kv: None,
        gpu_offload_bias: 0.92,
    },
    OptimizationPreset {
        id: OptimizationMode::LowMemory,
        label: "Low Memory",
        description:
            "Minimizes VRAM and RAM usage with quantized KV cache and smaller batch buffers.",
        batch_size: 512,
        ubatch_size: 128,
        flash_attn: FlashAttnMode::On,
        max_auto_context: 8192,
        cpu_context_cap: 4096,
        ram_headroom_ratio: 0.22,
        min_ram_headroom_mb: 3072.0,
        vram_headroom_mb: 1024.0,
        max_threads_ratio: 0.5,
        max_threads_cap: None,
        prefer_quantized_kv: true,
        default_kv: Some("q4_0"),
        gpu_offload_bias: 0.8,
    },
    OptimizationPreset {
        id: OptimizationMode::BatterySaver,
        label: "Battery Saver",
        description:
            "Reduces power draw, heat, and fan noise with gentler thread and batch limits.",
        batch_size: 512,
        ubatch_size: 128,
        flash_attn: FlashAttnMode::On,
        max_auto_context: 8192,
        cpu_context_cap: 4096,
        ram_headroom_ratio: 0.2,
        min_ram_headroom_mb: 2560.0,
        vram_headroom_mb: 1024.0,
        max_threads_ratio: 0.4,
        max_threads_cap: Some(4),
        prefer_quantized_kv: true,
        default_kv: Some("q8_0"),
        gpu_offload_bias: 0.82,
    },
];

pub fn resolve_optimization_preset(mode: Option<&str>) -> &'static OptimizationPreset {
    match mode {
        Some("performance") => &OPTIMIZATION_PRESETS[0],
        Some("low-memory") => &OPTIMIZATION_PRESETS[2],
        Some("battery-saver") => &OPTIMIZATION_PRESETS[3],
        _ => &OPTIMIZATION_PRESETS[1],
    }
}

pub fn preset_for_mode(mode: OptimizationMode) -> &'static OptimizationPreset {
    match mode {
        OptimizationMode::Performance => &OPTIMIZATION_PRESETS[0],
        OptimizationMode::Balanced => &OPTIMIZATION_PRESETS[1],
        OptimizationMode::LowMemory => &OPTIMIZATION_PRESETS[2],
        OptimizationMode::BatterySaver => &OPTIMIZATION_PRESETS[3],
    }
}

pub fn resolve_optimal_threads(
    logical_cores: usize,
    mode: OptimizationMode,
    explicit_threads: Option<usize>,
) -> usize {
    if let Some(t) = explicit_threads.filter(|&v| v > 0) {
        return t;
    }
    let cores = if logical_cores == 0 { 4 } else { logical_cores };
    let preset = preset_for_mode(mode);
    let scaled = ((cores as f64) * preset.max_threads_ratio).round().max(1.0) as usize;
    let capped = match preset.max_threads_cap {
        Some(cap) => scaled.min(cap),
        None => scaled,
    };
    capped.clamp(1, cores)
}

pub fn kv_bytes_per_element(kv: Option<&str>) -> f64 {
    match kv {
        Some("q8_0") => 34.0 / 32.0,
        Some("q5_1") => 24.0 / 32.0,
        Some("q5_0") => 22.0 / 32.0,
        Some("q4_0") => 18.0 / 32.0,
        Some("f32") => 4.0,
        _ => 2.0,
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorLayoutSummary {
    pub count: usize,
    pub bytes: f64,
    pub experts: f64,
    #[serde(default)]
    pub layers: Vec<f64>,
    #[serde(default)]
    pub routed: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffn: Option<Vec<f64>>,
    #[serde(default)]
    pub groups: BTreeMap<String, f64>,
    #[serde(default)]
    pub types: BTreeMap<String, f64>,
}

pub fn spilled_bytes(layout: &TensorLayoutSummary, layers: usize) -> f64 {
    layout.routed.iter().take(layers).copied().sum()
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArchitectureInfo {
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub block_count: Option<usize>,
    pub embedding_length: Option<usize>,
    pub feed_forward_length: Option<usize>,
    pub attention_head_count: Option<usize>,
    pub attention_head_count_kv: Option<usize>,
    pub key_length: Option<usize>,
    pub value_length: Option<usize>,
    pub attention_layer_count: Option<usize>,
    pub recurrent_layer_count: Option<usize>,
    pub sliding_window: Option<usize>,
    pub swa_layer_count: Option<usize>,
    pub full_attention_layer_count: Option<usize>,
    pub expert_count: Option<usize>,
    pub expert_used_count: Option<usize>,
    pub expert_feed_forward_length: Option<usize>,
    pub expert_shared_count: Option<usize>,
    pub expert_shared_feed_forward_length: Option<usize>,
    pub leading_dense_block_count: Option<usize>,
    pub layout: Option<TensorLayoutSummary>,
    pub eager_table: Option<bool>,
    pub is_moe: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareBudget {
    pub total_ram_mb: f64,
    pub available_ram_mb: f64,
    pub commit_free_mb: Option<f64>,
    pub total_vram_mb: Option<f64>,
    pub free_vram_mb: Option<f64>,
    pub is_unified_memory: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryEstimateInput {
    pub model_size_bytes: f64,
    pub context_size: usize,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub batch_size: Option<usize>,
    pub ubatch_size: Option<usize>,
    pub flash_attn: Option<bool>,
    pub mmproj_size_bytes: Option<f64>,
    pub n_gpu_layers: Option<usize>,
    pub cpu_moe_layers: Option<usize>,
    pub arch: Option<ArchitectureInfo>,
    pub hardware: HardwareBudget,
    pub optimization_mode: Option<OptimizationMode>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryEstimate {
    pub streamed_table_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_free_mb: Option<f64>,
    pub weights_mb: f64,
    pub mmproj_mb: f64,
    pub kv_cache_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_layer_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recurrent_state_mb: Option<f64>,
    pub compute_buffer_mb: f64,
    pub gpu_weights_mb: f64,
    pub cpu_weights_mb: f64,
    pub gpu_required_mb: f64,
    pub cpu_required_mb: f64,
    pub total_required_mb: f64,
    pub vram_headroom_mb: f64,
    pub ram_headroom_mb: f64,
    pub usable_vram_mb: f64,
    pub usable_ram_mb: f64,
    pub effective_layers: usize,
    pub total_layers: usize,
    pub recommended_gpu_layers: usize,
    pub is_moe: bool,
    pub estimated_attention_mb: f64,
    pub estimated_expert_mb: f64,
    pub recommended_cpu_moe_layers: usize,
    pub strategy: OffloadStrategy,
    pub explanation: String,
    pub fits_gpu: bool,
    pub fits_ram: bool,
    pub risk: MemoryRisk,
    pub used_exact_metadata: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WeightSplit {
    pub is_moe: bool,
    pub estimated_attention_mb: f64,
    pub estimated_expert_mb: f64,
    pub expert_ratio: f64,
}

const BYTES_PER_MIB: f64 = 1_048_576.0;
const LAZY_NGRAM_THRESHOLD: f64 = 4.0 * 1024.0 * 1024.0 * 1024.0;

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn lazy_bytes(arch: Option<&ArchitectureInfo>) -> f64 {
    let Some(a) = arch else {
        return 0.0;
    };
    let bytes = a
        .layout
        .as_ref()
        .and_then(|l| l.groups.get("ngram"))
        .copied()
        .unwrap_or(0.0);
    if !a.eager_table.unwrap_or(false)
        && a.architecture
            .as_deref()
            .is_some_and(|s| s.starts_with("qwen4"))
        && bytes > LAZY_NGRAM_THRESHOLD
    {
        bytes
    } else {
        0.0
    }
}

pub fn estimate_weight_split(weights_mb: f64, arch: Option<&ArchitectureInfo>) -> WeightSplit {
    let safe_weights = weights_mb.max(0.0);
    let expert_count = arch.and_then(|a| a.expert_count).unwrap_or(0);
    let layout = arch.and_then(|a| a.layout.as_ref());
    let is_moe = arch.and_then(|a| a.is_moe).unwrap_or(false)
        || expert_count > 1
        || layout.is_some_and(|l| l.experts > 0.0);

    if let Some(l) = layout {
        if l.experts > 0.0 && !l.routed.is_empty() {
            let denom = (l.bytes - lazy_bytes(arch)).max(1.0);
            let expert_ratio = l.experts / denom;
            return WeightSplit {
                is_moe,
                expert_ratio,
                estimated_expert_mb: safe_weights * expert_ratio,
                estimated_attention_mb: safe_weights * (1.0 - expert_ratio),
            };
        }
    }

    if !is_moe || safe_weights <= 0.0 {
        return WeightSplit {
            is_moe: false,
            estimated_attention_mb: round1(safe_weights),
            estimated_expert_mb: 0.0,
            expert_ratio: 0.0,
        };
    }

    let a = arch;
    let emb = a.and_then(|x| x.embedding_length).unwrap_or(0);
    let expert_ffn = a
        .and_then(|x| x.expert_feed_forward_length.or(x.feed_forward_length))
        .unwrap_or(0);

    let expert_ratio = if emb > 0 && expert_ffn > 0 && expert_count > 1 {
        let n_head = a.and_then(|x| x.attention_head_count).unwrap_or(32) as f64;
        let n_head_kv = a
            .and_then(|x| x.attention_head_count_kv)
            .map(|v| v as f64)
            .unwrap_or(n_head);
        let emb_f = emb as f64;
        let default_head_dim = (emb_f / n_head.max(1.0)).round().max(16.0);
        let key_dim = a
            .and_then(|x| x.key_length)
            .map(|v| v as f64)
            .unwrap_or(default_head_dim);
        let val_dim = a
            .and_then(|x| x.value_length)
            .map(|v| v as f64)
            .unwrap_or(key_dim);
        let total_blocks = a.and_then(|x| x.block_count).unwrap_or(32).max(1) as f64;
        let leading_dense = a
            .and_then(|x| x.leading_dense_block_count)
            .unwrap_or(0)
            .min((total_blocks as usize).saturating_sub(1)) as f64;
        let moe_blocks = (total_blocks - leading_dense).max(1.0);
        let exp_c = expert_count as f64;

        let attn_params_per_layer = emb_f
            * (n_head * key_dim + n_head_kv * key_dim + n_head_kv * val_dim + n_head * key_dim)
            + 2.0 * emb_f
            + emb_f * exp_c;
        let shared_count = a.and_then(|x| x.expert_shared_count).unwrap_or(0) as f64;
        let shared_ffn = a
            .and_then(|x| x.expert_shared_feed_forward_length)
            .unwrap_or(expert_ffn) as f64;
        let shared_params_per_layer = if shared_count > 0.0 {
            shared_count * 3.0 * emb_f * shared_ffn
        } else {
            0.0
        };
        let dense_ffn_params_per_layer = if leading_dense > 0.0 {
            a.and_then(|x| x.feed_forward_length)
                .map(|f| 3.0 * emb_f * (f as f64))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let routed_params_per_layer = exp_c * 3.0 * emb_f * (expert_ffn as f64);

        let embed_and_head_params = emb_f * (emb_f * 16.0).max(32_000.0) * 2.0;
        let total_attention_params = total_blocks
            * (attn_params_per_layer + shared_params_per_layer)
            + leading_dense * dense_ffn_params_per_layer
            + embed_and_head_params;
        let total_routed_params = moe_blocks * routed_params_per_layer;
        let raw_ratio =
            total_routed_params / (total_attention_params + total_routed_params).max(1.0);
        raw_ratio.clamp(0.65, 0.94)
    } else if expert_count >= 128 {
        0.85
    } else if expert_count >= 64 {
        0.83
    } else if expert_count >= 16 {
        0.8
    } else {
        0.76
    };

    let estimated_expert_mb = round1(safe_weights * expert_ratio);
    let estimated_attention_mb = round1(safe_weights - estimated_expert_mb);
    WeightSplit {
        is_moe: true,
        estimated_attention_mb,
        estimated_expert_mb,
        expert_ratio: round3(expert_ratio),
    }
}

fn estimate_fallback_layers_and_kv(
    weights_mb: f64,
    context_size: usize,
    k_bytes: f64,
    v_bytes: f64,
) -> (usize, f64, usize) {
    let approx_billions = (weights_mb / 620.0).max(0.5);
    let total_layers = if approx_billions <= 2.5 {
        24
    } else if approx_billions <= 5.5 {
        32
    } else if approx_billions <= 10.0 {
        36
    } else if approx_billions <= 16.0 {
        40
    } else if approx_billions <= 36.0 {
        48
    } else {
        64
    };
    let kv_width = if approx_billions <= 2.5 {
        512.0
    } else {
        1024.0
    };
    let kv_cache_mb =
        (context_size as f64) * (total_layers as f64) * kv_width * (k_bytes + v_bytes)
            / BYTES_PER_MIB;
    let embedding_length = (1536.0 + approx_billions * 180.0)
        .clamp(1536.0, 8192.0)
        .round() as usize;
    (total_layers, kv_cache_mb, embedding_length)
}

pub fn estimate_load_memory(input: &MemoryEstimateInput) -> MemoryEstimate {
    let preset = preset_for_mode(
        input
            .optimization_mode
            .unwrap_or(OptimizationMode::Balanced),
    );
    let arch = input.arch.as_ref();
    let layout = arch.and_then(|a| a.layout.as_ref());
    let streamed_table_mb = lazy_bytes(arch) / BYTES_PER_MIB;
    let weights_mb = layout
        .map(|l| l.bytes)
        .unwrap_or(input.model_size_bytes.max(0.0))
        / BYTES_PER_MIB
        - streamed_table_mb;
    let host_embedding_mb = if streamed_table_mb > 0.0 {
        layout
            .and_then(|l| l.groups.get("embedding"))
            .copied()
            .unwrap_or(0.0)
            / BYTES_PER_MIB
    } else {
        0.0
    };
    let mmproj_mb = match input.mmproj_size_bytes {
        Some(b) if b > 0.0 => round1(b / BYTES_PER_MIB + 192.0),
        _ => 0.0,
    };
    let context_size = input.context_size.max(512);
    let batch_size = input.batch_size.unwrap_or(preset.batch_size).max(32);
    let ubatch_size = input
        .ubatch_size
        .unwrap_or(preset.ubatch_size)
        .min(batch_size)
        .max(16);
    let flash_attn = input
        .flash_attn
        .unwrap_or(preset.flash_attn != FlashAttnMode::Off);
    let k_bytes = kv_bytes_per_element(input.cache_type_k.as_deref());
    let v_bytes = kv_bytes_per_element(input.cache_type_v.as_deref());

    let has_exact_kv = arch.is_some_and(|a| {
        a.block_count.unwrap_or(0) > 0
            && (a.attention_head_count_kv.unwrap_or(0) > 0
                || a.attention_head_count.unwrap_or(0) > 0)
            && (a.key_length.unwrap_or(0) > 0
                || a.value_length.unwrap_or(0) > 0
                || (a.embedding_length.unwrap_or(0) > 0 && a.attention_head_count.unwrap_or(0) > 0))
    });

    let total_layers: usize;
    let mut kv_cache_mb: f64;
    let mut kv_layer_count: Option<usize> = None;
    let mut recurrent_state_mb = 0.0;
    let embedding_length: usize;

    if has_exact_kv {
        let a = arch.expect("checked has_exact_kv");
        total_layers = a.block_count.unwrap_or(1);
        embedding_length = a.embedding_length.unwrap_or(4096);
        let n_head = a.attention_head_count.unwrap_or(32).max(1) as f64;
        let n_head_kv = a
            .attention_head_count_kv
            .map(|v| v as f64)
            .unwrap_or(n_head);
        let default_head_dim = a
            .embedding_length
            .map(|e| (e as f64 / n_head).round().max(16.0))
            .unwrap_or(128.0);
        let key_dim = a.key_length.map(|v| v as f64).unwrap_or(default_head_dim);
        let val_dim = a.value_length.map(|v| v as f64).unwrap_or(key_dim);
        let effective_kv_layers = match a.attention_layer_count {
            Some(c) if c > 0 => total_layers.min(c),
            _ => total_layers,
        };
        kv_layer_count = Some(effective_kv_layers);
        if let Some(rc) = a.recurrent_layer_count {
            if rc > 0 {
                recurrent_state_mb = round1((rc as f64) * 2.2).max(32.0);
            }
        }
        let per_token_per_layer = n_head_kv * (key_dim * k_bytes + val_dim * v_bytes);
        let swa_split = match (
            a.sliding_window.filter(|&w| w > 0),
            a.swa_layer_count.filter(|&c| c > 0),
            a.full_attention_layer_count,
        ) {
            (Some(sw), Some(swa_raw), Some(fc))
                if swa_raw.checked_add(fc) == Some(effective_kv_layers)
                    && match a.recurrent_layer_count.filter(|&rc| rc > 0) {
                        None => true,
                        Some(rc) => a
                            .attention_layer_count
                            .is_some_and(|ac| ac.checked_add(rc) == Some(total_layers)),
                    } =>
            {
                Some((sw, swa_raw, fc))
            }
            _ => None,
        };
        if let Some((sw, swa_layers, full_layers)) = swa_split {
            let swa_ctx = context_size.min(sw);
            kv_cache_mb = ((full_layers as f64) * (context_size as f64)
                + (swa_layers as f64) * (swa_ctx as f64))
                * per_token_per_layer
                / BYTES_PER_MIB;
        } else {
            kv_cache_mb =
                (context_size as f64) * (effective_kv_layers as f64) * per_token_per_layer
                    / BYTES_PER_MIB;
        }
    } else {
        let (fb_layers, fb_kv, fb_emb) =
            estimate_fallback_layers_and_kv(weights_mb, context_size, k_bytes, v_bytes);
        total_layers = arch
            .and_then(|a| a.block_count)
            .filter(|&c| c > 0)
            .unwrap_or(fb_layers);
        kv_cache_mb = fb_kv;
        embedding_length = arch.and_then(|a| a.embedding_length).unwrap_or(fb_emb);
    }
    kv_cache_mb = round1(kv_cache_mb + recurrent_state_mb).max(1.0);

    let base_compute = (ubatch_size as f64) * (embedding_length as f64) * 16.0 / BYTES_PER_MIB
        + (batch_size as f64) * (embedding_length as f64) * 2.0 / BYTES_PER_MIB;
    let attn_scratch = if flash_attn {
        (ubatch_size as f64) * 128.0 / 1024.0
    } else {
        (ubatch_size as f64) * (context_size.min(32768) as f64) * 2.0 / BYTES_PER_MIB * 12.0
    };
    let compute_buffer_mb = round1(base_compute + attn_scratch + 128.0).max(64.0);

    let total_ram_mb = input.hardware.total_ram_mb.max(0.0);
    let available_ram_mb = input.hardware.available_ram_mb.max(0.0);
    let commit_free_mb = input
        .hardware
        .commit_free_mb
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.0).round());
    let total_vram_mb = input.hardware.total_vram_mb.unwrap_or(0.0).max(0.0);
    let free_vram_mb = input
        .hardware
        .free_vram_mb
        .unwrap_or(total_vram_mb)
        .max(0.0);
    let is_dedicated_gpu =
        !input.hardware.is_unified_memory.unwrap_or(false) && total_vram_mb > 0.0;

    let ram_headroom_mb = if total_ram_mb > 0.0 {
        (total_ram_mb * preset.ram_headroom_ratio)
            .max(preset.min_ram_headroom_mb)
            .min(total_ram_mb * 0.4)
            .round()
    } else {
        0.0
    };
    let vram_headroom_mb = if is_dedicated_gpu {
        preset
            .vram_headroom_mb
            .min((total_vram_mb * 0.25).max(256.0))
            .round()
    } else {
        0.0
    };

    let usable_ram_mb = available_ram_mb
        .min(total_ram_mb - ram_headroom_mb)
        .max(0.0);
    let usable_vram_mb = if is_dedicated_gpu {
        (free_vram_mb - vram_headroom_mb).max(0.0)
    } else {
        0.0
    };

    let requested_layers = input.n_gpu_layers.unwrap_or(total_layers);
    let effective_layers = total_layers.min(requested_layers);
    let gpu_ratio = if total_layers > 0 {
        effective_layers as f64 / total_layers as f64
    } else {
        0.0
    };

    let split = estimate_weight_split(weights_mb, arch);
    let is_moe = split.is_moe;
    let estimated_attention_mb = split.estimated_attention_mb;
    let estimated_expert_mb = split.estimated_expert_mb;

    let explicit_cpu_moe = if is_moe && is_dedicated_gpu && effective_layers > 0 {
        input
            .cpu_moe_layers
            .map(|c| c.min(effective_layers))
            .unwrap_or(0)
    } else {
        0
    };

    let measured =
        layout.filter(|l| l.layers.len() == total_layers && (!is_moe || !l.routed.is_empty()));
    let spill = |n: usize| -> f64 {
        if let Some(m) = measured {
            spilled_bytes(m, n) / BYTES_PER_MIB
        } else if total_layers > 0 {
            estimated_expert_mb * (n as f64) / (total_layers as f64)
        } else {
            0.0
        }
    };

    let (gpu_weights_mb, cpu_weights_mb) = if !is_dedicated_gpu || effective_layers == 0 {
        (0.0, weights_mb)
    } else if let Some(m) = measured {
        let start = total_layers - effective_layers;
        let cpu_blocks: f64 = m.layers.iter().take(start).copied().sum::<f64>() / BYTES_PER_MIB;
        let cpu_w =
            host_embedding_mb + cpu_blocks + (spill(explicit_cpu_moe) - spill(start)).max(0.0);
        (weights_mb - cpu_w, cpu_w)
    } else if explicit_cpu_moe > 0 {
        let expert_per_layer = if total_layers > 0 {
            estimated_expert_mb / (total_layers as f64)
        } else {
            0.0
        };
        let cpu_expert_mb = expert_per_layer * (explicit_cpu_moe as f64);
        let scaled_attn = estimated_attention_mb * gpu_ratio;
        let scaled_expert_gpu = (estimated_expert_mb * gpu_ratio - cpu_expert_mb).max(0.0);
        let gw = round1(scaled_attn + scaled_expert_gpu);
        (gw, round1(weights_mb - gw))
    } else {
        let gw = round1(weights_mb * gpu_ratio);
        (gw, round1(weights_mb - gw))
    };

    let gpu_kv_mb = if is_dedicated_gpu && effective_layers > 0 {
        kv_cache_mb * gpu_ratio
    } else {
        0.0
    };
    let cpu_kv_mb = kv_cache_mb - gpu_kv_mb;
    let gpu_mmproj_mb = if is_dedicated_gpu && effective_layers > 0 {
        mmproj_mb
    } else {
        0.0
    };
    let cpu_mmproj_mb = mmproj_mb - gpu_mmproj_mb;

    let gpu_required_mb = if is_dedicated_gpu && effective_layers > 0 {
        round1(gpu_weights_mb + gpu_kv_mb + gpu_mmproj_mb + compute_buffer_mb)
    } else {
        0.0
    };
    let cpu_required_mb = round1(
        cpu_weights_mb
            + cpu_kv_mb
            + cpu_mmproj_mb
            + if gpu_required_mb == 0.0 {
                compute_buffer_mb
            } else {
                192.0
            },
    );
    let total_required_mb = round1(weights_mb + mmproj_mb + kv_cache_mb + compute_buffer_mb);

    let mut recommended_gpu_layers = 0usize;
    if is_dedicated_gpu && total_layers > 0 {
        let budget = usable_vram_mb * preset.gpu_offload_bias;
        let fixed_gpu_overhead = compute_buffer_mb + mmproj_mb;
        let per_layer_mb = (weights_mb + kv_cache_mb) / (total_layers as f64);
        if let Some(m) = measured {
            let mut remaining = weights_mb - host_embedding_mb + fixed_gpu_overhead + kv_cache_mb;
            for first in 0..total_layers {
                if remaining <= budget {
                    recommended_gpu_layers = total_layers - first;
                    break;
                }
                remaining -= m.layers.get(first).copied().unwrap_or(0.0) / BYTES_PER_MIB
                    + kv_cache_mb / (total_layers as f64);
            }
        } else if budget > fixed_gpu_overhead && per_layer_mb > 0.0 {
            let fit = ((budget - fixed_gpu_overhead) / per_layer_mb).floor() as isize;
            recommended_gpu_layers = fit.clamp(0, total_layers as isize) as usize;
        }
    }

    let full_gpu_required_mb = if is_dedicated_gpu {
        round1(weights_mb - host_embedding_mb + kv_cache_mb + mmproj_mb + compute_buffer_mb)
    } else {
        0.0
    };
    let full_fits_vram = !is_dedicated_gpu || full_gpu_required_mb <= usable_vram_mb;

    let mut recommended_cpu_moe_layers = 0usize;
    let mut moe_hybrid_viable = false;
    let mut moe_hybrid_gpu_mb = 0.0;
    let mut moe_hybrid_cpu_mb = 0.0;
    let is_mmap_file_backed =
        streamed_table_mb > 0.0 || (is_moe && is_dedicated_gpu && total_ram_mb >= 12288.0);

    if is_moe && is_dedicated_gpu && !full_fits_vram && total_layers > 0 {
        let fixed_keep_on_gpu = estimated_attention_mb - host_embedding_mb
            + kv_cache_mb
            + mmproj_mb
            + compute_buffer_mb;
        let target_budget = usable_vram_mb * preset.gpu_offload_bias;
        let fallback_budget = usable_vram_mb;
        let expert_per_layer = estimated_expert_mb / (total_layers as f64);

        let pick_layers = |budget: f64| -> Option<usize> {
            if fixed_keep_on_gpu > budget {
                return None;
            }
            let max_gpu_expert_mb = (budget - fixed_keep_on_gpu).max(0.0);
            if measured.is_some() {
                for n in 1..=total_layers {
                    if estimated_expert_mb - spill(n) <= max_gpu_expert_mb {
                        return Some(n);
                    }
                }
                return None;
            }
            let max_gpu_expert_layers = if expert_per_layer > 0.0 {
                (max_gpu_expert_mb / expert_per_layer).floor() as usize
            } else {
                total_layers
            };
            Some(
                total_layers
                    .saturating_sub(max_gpu_expert_layers)
                    .clamp(1, total_layers),
            )
        };

        if let Some(chosen) = pick_layers(target_budget).or_else(|| pick_layers(fallback_budget)) {
            let cpu_expert_mb = spill(chosen);
            let gpu_expert_mb = (estimated_expert_mb - cpu_expert_mb).max(0.0);
            moe_hybrid_gpu_mb = round1(
                estimated_attention_mb - host_embedding_mb
                    + gpu_expert_mb
                    + kv_cache_mb
                    + mmproj_mb
                    + compute_buffer_mb,
            );
            moe_hybrid_cpu_mb = round1(cpu_expert_mb + host_embedding_mb + 192.0);
            if (moe_hybrid_gpu_mb <= usable_vram_mb && moe_hybrid_cpu_mb <= usable_ram_mb)
                || (moe_hybrid_gpu_mb <= free_vram_mb && moe_hybrid_cpu_mb <= available_ram_mb)
                || (is_mmap_file_backed
                    && moe_hybrid_gpu_mb <= usable_vram_mb
                    && moe_hybrid_cpu_mb <= total_ram_mb * 1.15)
            {
                recommended_cpu_moe_layers = chosen;
                moe_hybrid_viable = true;
            }
        }
    }

    let (mut gpu_required_mb, mut cpu_required_mb, mut gpu_weights_mb, mut cpu_weights_mb) = (
        gpu_required_mb,
        cpu_required_mb,
        gpu_weights_mb,
        cpu_weights_mb,
    );
    let mut fits_gpu =
        !is_dedicated_gpu || effective_layers == 0 || gpu_required_mb <= usable_vram_mb;
    let mut fits_ram = cpu_required_mb <= usable_ram_mb;

    let strategy = if !is_dedicated_gpu || effective_layers == 0 {
        OffloadStrategy::CpuOnly
    } else if explicit_cpu_moe > 0 {
        OffloadStrategy::MoeHybrid
    } else if full_fits_vram && effective_layers >= total_layers {
        OffloadStrategy::FullGpu
    } else if is_moe && moe_hybrid_viable {
        OffloadStrategy::MoeHybrid
    } else if recommended_gpu_layers > 0 && effective_layers > 0 {
        OffloadStrategy::PartialGpu
    } else {
        OffloadStrategy::CpuOnly
    };

    let mut warnings = Vec::new();
    let mut risk = MemoryRisk::Comfortable;
    let explanation: String;

    if strategy == OffloadStrategy::MoeHybrid && explicit_cpu_moe == 0 && moe_hybrid_viable {
        let cpu_expert_mb = spill(recommended_cpu_moe_layers);
        let gpu_expert_mb = (estimated_expert_mb - cpu_expert_mb).max(0.0);
        gpu_weights_mb =
            round1((estimated_attention_mb - host_embedding_mb + gpu_expert_mb).max(0.0));
        cpu_weights_mb = round1((cpu_expert_mb + host_embedding_mb).max(0.0));
        gpu_required_mb = moe_hybrid_gpu_mb;
        cpu_required_mb = moe_hybrid_cpu_mb;
        fits_gpu = moe_hybrid_gpu_mb <= usable_vram_mb;
        fits_ram = moe_hybrid_cpu_mb <= usable_ram_mb;

        let gpu_util = if usable_vram_mb > 0.0 {
            moe_hybrid_gpu_mb / usable_vram_mb
        } else {
            0.0
        };
        let ram_util = if usable_ram_mb > 0.0 {
            moe_hybrid_cpu_mb / usable_ram_mb
        } else {
            0.0
        };
        let within_headroom = fits_gpu && fits_ram;
        if !within_headroom {
            if available_ram_mb < ram_headroom_mb
                || moe_hybrid_gpu_mb > free_vram_mb
                || (!is_mmap_file_backed && moe_hybrid_cpu_mb > available_ram_mb)
            {
                risk = MemoryRisk::Oom;
            } else {
                risk = MemoryRisk::High;
            }
        } else if gpu_util.max(ram_util) >= 0.85 {
            risk = MemoryRisk::Tight;
        } else {
            risk = MemoryRisk::Comfortable;
        }
        let experts_note = arch
            .and_then(|a| a.expert_count)
            .map(|c| match arch.and_then(|a| a.expert_used_count) {
                Some(u) if u > 0 => format!(" ({c} experts, {u} active)"),
                _ => format!(" ({c} experts)"),
            })
            .unwrap_or_default();
        explanation = format!(
            "MoE hybrid fits via --n-cpu-moe {recommended_cpu_moe_layers}: keeps ~{} MiB attention/routers + KV cache on GPU (~{} MiB VRAM) and spills {recommended_cpu_moe_layers}/{total_layers} expert layers (~{} MiB RAM) to system memory{experts_note}.",
            estimated_attention_mb.round(),
            moe_hybrid_gpu_mb.round(),
            moe_hybrid_cpu_mb.round(),
        );
        warnings.push(format!(
            "MoE architecture detected{experts_note}. Recommended: hybrid offload (--n-cpu-moe {recommended_cpu_moe_layers}) or partial GPU offload ({recommended_gpu_layers}/{total_layers} layers) if your runtime lacks --n-cpu-moe."
        ));
    } else if is_dedicated_gpu && effective_layers > 0 && gpu_required_mb > free_vram_mb {
        risk = MemoryRisk::Oom;
        warnings.push(format!(
            "Estimated GPU memory ({} MiB) exceeds free VRAM ({} MiB).",
            gpu_required_mb.round(),
            free_vram_mb.round()
        ));
        explanation = format!(
            "Full offload needs ~{} MiB VRAM, exceeding {} MiB free.",
            gpu_required_mb.round(),
            free_vram_mb.round()
        );
    } else if cpu_required_mb > available_ram_mb {
        if strategy == OffloadStrategy::MoeHybrid
            && is_mmap_file_backed
            && cpu_required_mb <= total_ram_mb * 1.15
            && available_ram_mb >= ram_headroom_mb
            && fits_gpu
        {
            risk = MemoryRisk::Tight;
            warnings.push(format!(
                "File-backed MoE experts (~{} MiB) exceed currently free RAM ({} MiB) and will rely on OS mmap paging (--no-repack + --cache-ram 0).",
                cpu_required_mb.round(),
                available_ram_mb.round()
            ));
            explanation = format!(
                "MoE hybrid (--n-cpu-moe {explicit_cpu_moe}): ~{} MiB VRAM, file-backed mmap experts (~{} MiB).",
                gpu_required_mb.round(),
                cpu_required_mb.round()
            );
        } else {
            risk = MemoryRisk::Oom;
            warnings.push(format!(
                "Estimated RAM usage ({} MiB) exceeds available system RAM ({} MiB).",
                cpu_required_mb.round(),
                available_ram_mb.round()
            ));
            explanation = format!(
                "Estimated RAM usage (~{} MiB) exceeds {} MiB available.",
                cpu_required_mb.round(),
                available_ram_mb.round()
            );
        }
    } else if !fits_gpu || !fits_ram {
        risk = MemoryRisk::High;
        if !fits_gpu {
            warnings.push(format!(
                "Model leaves less than {vram_headroom_mb} MiB VRAM headroom ({} MiB needed vs {} MiB usable).",
                gpu_required_mb.round(),
                usable_vram_mb.round()
            ));
        }
        if !fits_ram {
            warnings.push(format!(
                "Model leaves less than {ram_headroom_mb} MiB OS RAM headroom ({} MiB needed vs {} MiB usable).",
                cpu_required_mb.round(),
                usable_ram_mb.round()
            ));
        }
        explanation =
            "Memory headroom is below target; partial offload or quantized KV cache is recommended."
                .to_string();
    } else {
        let gpu_util = if is_dedicated_gpu && usable_vram_mb > 0.0 && effective_layers > 0 {
            gpu_required_mb / usable_vram_mb
        } else {
            0.0
        };
        let ram_util = if usable_ram_mb > 0.0 {
            cpu_required_mb / usable_ram_mb
        } else {
            0.0
        };
        if gpu_util.max(ram_util) >= 0.85 {
            risk = MemoryRisk::Tight;
            warnings.push(
                "Memory headroom is tight; closing heavy apps or quantizing KV cache will help stability."
                    .to_string(),
            );
        }
        explanation = if strategy == OffloadStrategy::MoeHybrid && explicit_cpu_moe > 0 {
            format!(
                "MoE hybrid (--n-cpu-moe {explicit_cpu_moe}): ~{} MiB VRAM and ~{} MiB RAM.",
                gpu_required_mb.round(),
                cpu_required_mb.round()
            )
        } else if strategy == OffloadStrategy::FullGpu {
            format!(
                "Full GPU offload fits with ~{} MiB VRAM headroom above reserved OS buffer.",
                (usable_vram_mb - gpu_required_mb).max(0.0).round()
            )
        } else if strategy == OffloadStrategy::PartialGpu {
            format!(
                "Partial GPU offload ({effective_layers}/{total_layers} layers): ~{} MiB VRAM and ~{} MiB RAM.",
                gpu_required_mb.round(),
                cpu_required_mb.round()
            )
        } else {
            format!(
                "CPU-only mode: ~{} MiB RAM needed vs ~{} MiB usable.",
                cpu_required_mb.round(),
                usable_ram_mb.round()
            )
        };
    }

    if is_moe
        && !fits_gpu
        && is_dedicated_gpu
        && !(strategy == OffloadStrategy::MoeHybrid && explicit_cpu_moe == 0 && moe_hybrid_viable)
    {
        warnings.push(format!(
            "MoE architecture detected ({} experts). Partial GPU offload ({recommended_gpu_layers}/{total_layers} layers) is recommended.",
            arch.and_then(|a| a.expert_count)
                .map(|c| c.to_string())
                .unwrap_or_else(|| "undefined".to_string())
        ));
    }

    if let Some(cf) = commit_free_mb {
        let reserve_mb = 1024.0;
        let commit_warn_threshold = if streamed_table_mb > 0.0 {
            ((cpu_required_mb * 0.6).min(3072.0) + reserve_mb)
                .round()
                .max(2048.0)
        } else {
            (cpu_required_mb + reserve_mb).round()
        };
        if cf < reserve_mb {
            risk = MemoryRisk::Oom;
            warnings.push(format!(
                "Windows commit memory is critically low ({cf} MiB free). Close other apps or increase pagefile size before loading."
            ));
        } else if cf < commit_warn_threshold {
            if matches!(risk, MemoryRisk::Comfortable | MemoryRisk::Tight) {
                risk = MemoryRisk::High;
            }
            warnings.push(format!(
                "Windows commit memory is tight ({cf} MiB free). Enabling mmap, --no-repack, --cache-ram 0, and lazy n-gram loading helps prevent load cutoffs."
            ));
        }
    }

    MemoryEstimate {
        streamed_table_mb,
        commit_free_mb,
        weights_mb,
        mmproj_mb,
        kv_cache_mb,
        kv_layer_count,
        recurrent_state_mb: (recurrent_state_mb > 0.0).then_some(recurrent_state_mb),
        compute_buffer_mb,
        gpu_weights_mb,
        cpu_weights_mb,
        gpu_required_mb,
        cpu_required_mb,
        total_required_mb,
        vram_headroom_mb,
        ram_headroom_mb,
        usable_vram_mb,
        usable_ram_mb,
        effective_layers,
        total_layers,
        recommended_gpu_layers,
        is_moe,
        estimated_attention_mb,
        estimated_expert_mb,
        recommended_cpu_moe_layers,
        strategy,
        explanation,
        fits_gpu,
        fits_ram,
        risk,
        used_exact_metadata: has_exact_kv,
        warnings,
    }
}

pub fn estimate_safe_gpu_layers(estimate: &MemoryEstimate) -> usize {
    estimate.recommended_gpu_layers.min(estimate.total_layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_4b_arch() -> ArchitectureInfo {
        ArchitectureInfo {
            block_count: Some(36),
            embedding_length: Some(2560),
            attention_head_count: Some(32),
            attention_head_count_kv: Some(8),
            key_length: Some(128),
            value_length: Some(128),
            ..Default::default()
        }
    }

    fn moe_30b_arch() -> ArchitectureInfo {
        ArchitectureInfo {
            block_count: Some(48),
            embedding_length: Some(2048),
            feed_forward_length: Some(6144),
            attention_head_count: Some(32),
            attention_head_count_kv: Some(4),
            key_length: Some(128),
            value_length: Some(128),
            expert_count: Some(128),
            expert_used_count: Some(8),
            expert_feed_forward_length: Some(768),
            is_moe: Some(true),
            ..Default::default()
        }
    }

    #[test]
    fn kv_cache_scales_and_headroom_is_reserved() {
        let arch = ArchitectureInfo {
            block_count: Some(32),
            embedding_length: Some(2560),
            attention_head_count: Some(32),
            attention_head_count_kv: Some(8),
            key_length: Some(128),
            value_length: Some(128),
            ..Default::default()
        };
        let hw = HardwareBudget {
            total_ram_mb: 16384.0,
            available_ram_mb: 11000.0,
            total_vram_mb: Some(6144.0),
            free_vram_mb: Some(5600.0),
            ..Default::default()
        };
        let model_bytes = 3.2 * 1024.0 * 1024.0 * 1024.0;
        let mk = |kv: &str, fa: bool| MemoryEstimateInput {
            model_size_bytes: model_bytes,
            context_size: 32768,
            cache_type_k: Some(kv.to_string()),
            cache_type_v: Some(kv.to_string()),
            batch_size: None,
            ubatch_size: None,
            flash_attn: Some(fa),
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: Some(arch.clone()),
            hardware: hw.clone(),
            optimization_mode: Some(OptimizationMode::Balanced),
        };
        let f16 = estimate_load_memory(&mk("f16", true));
        let q8 = estimate_load_memory(&mk("q8_0", true));
        let q4 = estimate_load_memory(&mk("q4_0", true));
        assert!(f16.used_exact_metadata);
        assert!(f16.kv_cache_mb > q8.kv_cache_mb && q8.kv_cache_mb > q4.kv_cache_mb);
        assert!(f16.vram_headroom_mb >= 512.0 && f16.ram_headroom_mb >= 2048.0);
        assert_eq!(f16.risk, MemoryRisk::Oom);

        let no_fa = estimate_load_memory(&mk("f16", false));
        assert!(no_fa.compute_buffer_mb > f16.compute_buffer_mb);
    }

    #[test]
    fn optimization_presets_and_threads_match_ts() {
        assert_eq!(
            OPTIMIZATION_PRESETS.map(|p| p.id),
            [
                OptimizationMode::Performance,
                OptimizationMode::Balanced,
                OptimizationMode::LowMemory,
                OptimizationMode::BatterySaver,
            ]
        );
        assert_eq!(
            resolve_optimization_preset(Some("unknown")).id,
            OptimizationMode::Balanced
        );
        assert_eq!(
            resolve_optimal_threads(16, OptimizationMode::BatterySaver, None),
            4
        );
        assert!(
            resolve_optimal_threads(16, OptimizationMode::Performance, None)
                >= resolve_optimal_threads(16, OptimizationMode::Balanced, None)
        );
        assert_eq!(
            resolve_optimal_threads(16, OptimizationMode::BatterySaver, Some(10)),
            10
        );
    }

    #[test]
    fn weight_split_and_moe_hybrid_estimation() {
        let dense = estimate_weight_split(2800.0, Some(&dense_4b_arch()));
        assert!(!dense.is_moe);
        assert_eq!(dense.estimated_attention_mb, 2800.0);
        assert_eq!(dense.estimated_expert_mb, 0.0);

        let moe = estimate_weight_split(18000.0, Some(&moe_30b_arch()));
        assert!(moe.is_moe);
        assert!((0.65..=0.94).contains(&moe.expert_ratio));
        assert!(moe.estimated_expert_mb > moe.estimated_attention_mb * 2.0);

        let fb = estimate_weight_split(
            18000.0,
            Some(&ArchitectureInfo {
                expert_count: Some(128),
                ..Default::default()
            }),
        );
        assert_eq!(fb.expert_ratio, 0.85);
        assert_eq!(fb.estimated_expert_mb, 15300.0);
        assert_eq!(fb.estimated_attention_mb, 2700.0);

        let moe_6gb = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: 17.3 * 1024.0 * 1024.0 * 1024.0,
            context_size: 16384,
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            batch_size: None,
            ubatch_size: None,
            flash_attn: Some(true),
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: Some(moe_30b_arch()),
            hardware: HardwareBudget {
                total_ram_mb: 32768.0,
                available_ram_mb: 24000.0,
                total_vram_mb: Some(6144.0),
                free_vram_mb: Some(5600.0),
                ..Default::default()
            },
            optimization_mode: None,
        });
        assert!(moe_6gb.is_moe);
        assert_eq!(moe_6gb.strategy, OffloadStrategy::MoeHybrid);
        assert!(moe_6gb.recommended_cpu_moe_layers > 0 && moe_6gb.recommended_cpu_moe_layers <= 48);
        assert_ne!(moe_6gb.risk, MemoryRisk::Oom);
    }

    #[test]
    fn qwen4_lazy_table_and_hybrid_recurrent_kv_and_commit_guard() {
        let mib = BYTES_PER_MIB;
        let mut groups = BTreeMap::new();
        groups.insert("ngram".to_string(), 21000.0 * mib);
        groups.insert("embedding".to_string(), 1000.0 * mib);
        let layout = TensorLayoutSummary {
            count: 6,
            bytes: 32000.0 * mib,
            experts: 8000.0 * mib,
            layers: vec![5000.0 * mib, 5000.0 * mib],
            routed: vec![4000.0 * mib, 4000.0 * mib],
            ffn: None,
            groups,
            types: BTreeMap::new(),
        };
        let arch = ArchitectureInfo {
            architecture: Some("qwen4exp".to_string()),
            expert_count: Some(256),
            block_count: Some(2),
            layout: Some(layout.clone()),
            ..Default::default()
        };
        let res = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: layout.bytes,
            context_size: 4096,
            cache_type_k: None,
            cache_type_v: None,
            batch_size: None,
            ubatch_size: None,
            flash_attn: None,
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: Some(1),
            arch: Some(arch.clone()),
            hardware: HardwareBudget {
                total_ram_mb: 16384.0,
                available_ram_mb: 9000.0,
                commit_free_mb: Some(512.0),
                total_vram_mb: Some(6144.0),
                free_vram_mb: Some(5000.0),
                is_unified_memory: None,
            },
            optimization_mode: None,
        });
        assert_eq!(res.streamed_table_mb, 21000.0);
        assert_eq!(res.weights_mb, 11000.0);
        assert_eq!(res.estimated_expert_mb, 8000.0);
        assert_eq!(res.cpu_weights_mb, 5000.0);
        assert_eq!(res.gpu_weights_mb, 6000.0);
        assert_eq!(res.risk, MemoryRisk::Oom);
        assert!(res.warnings.iter().any(|w| w.contains("commit memory")));

        // Recurrent hybrid KV scales only with attention layers + fixed recurrent state
        let hybrid = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: 15e9,
            context_size: 32768,
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            batch_size: None,
            ubatch_size: None,
            flash_attn: None,
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: Some(ArchitectureInfo {
                block_count: Some(40),
                embedding_length: Some(2048),
                attention_head_count: Some(16),
                attention_head_count_kv: Some(2),
                key_length: Some(256),
                value_length: Some(256),
                attention_layer_count: Some(10),
                recurrent_layer_count: Some(30),
                ..Default::default()
            }),
            hardware: HardwareBudget {
                total_ram_mb: 16384.0,
                available_ram_mb: 10000.0,
                total_vram_mb: Some(6144.0),
                free_vram_mb: Some(5080.0),
                ..Default::default()
            },
            optimization_mode: None,
        });
        assert_eq!(hybrid.kv_layer_count, Some(10));
        assert!(hybrid.recurrent_state_mb.unwrap_or(0.0) >= 66.0);
    }

    #[test]
    fn unified_memory_skips_dedicated_vram_math() {
        let apple = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: 4.0 * 1024.0 * 1024.0 * 1024.0,
            context_size: 8192,
            cache_type_k: None,
            cache_type_v: None,
            batch_size: None,
            ubatch_size: None,
            flash_attn: None,
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: None,
            hardware: HardwareBudget {
                total_ram_mb: 32768.0,
                available_ram_mb: 24000.0,
                total_vram_mb: Some(32768.0),
                free_vram_mb: Some(24000.0),
                is_unified_memory: Some(true),
                commit_free_mb: None,
            },
            optimization_mode: None,
        });
        assert_eq!(apple.vram_headroom_mb, 0.0);
        assert_eq!(apple.gpu_required_mb, 0.0);
        assert!(apple.fits_ram);
        assert_eq!(estimate_safe_gpu_layers(&apple), 0);
    }

    #[test]
    fn spark_sliding_window_pattern_kv_fits_full_gpu_at_128k() {
        let spark_est = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: 3_543_441_312.0,
            context_size: 131_072,
            cache_type_k: Some("q4_0".to_string()),
            cache_type_v: Some("q4_0".to_string()),
            batch_size: Some(1024),
            ubatch_size: Some(256),
            flash_attn: Some(true),
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: Some(ArchitectureInfo {
                architecture: Some("spark2_5".to_string()),
                block_count: Some(36),
                embedding_length: Some(2560),
                attention_head_count: Some(16),
                attention_head_count_kv: Some(4),
                key_length: Some(256),
                value_length: Some(256),
                sliding_window: Some(512),
                swa_layer_count: Some(27),
                full_attention_layer_count: Some(9),
                ..Default::default()
            }),
            hardware: HardwareBudget {
                total_ram_mb: 16025.0,
                available_ram_mb: 9000.0,
                total_vram_mb: Some(6141.0),
                free_vram_mb: Some(5920.0),
                ..Default::default()
            },
            optimization_mode: Some(OptimizationMode::Balanced),
        });
        // Real q4_0 KV: 9 full layers * 131072 + 27 SWA layers * 512 ~= 1311 MiB (not 5184 MiB!)
        assert!(
            spark_est.kv_cache_mb > 1250.0 && spark_est.kv_cache_mb < 1400.0,
            "expected ~1311 MiB KV, got {}",
            spark_est.kv_cache_mb
        );
        assert_eq!(spark_est.strategy, OffloadStrategy::FullGpu);
        assert_eq!(spark_est.recommended_gpu_layers, 36);

        // Fail-closed: sliding_window without sliding_window_pattern must NOT discount all layers.
        let no_pattern = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: 3_543_441_312.0,
            context_size: 131_072,
            cache_type_k: Some("q4_0".to_string()),
            cache_type_v: Some("q4_0".to_string()),
            batch_size: Some(1024),
            ubatch_size: Some(256),
            flash_attn: Some(true),
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: Some(ArchitectureInfo {
                architecture: Some("custom".to_string()),
                block_count: Some(36),
                embedding_length: Some(2560),
                attention_head_count: Some(16),
                attention_head_count_kv: Some(4),
                key_length: Some(256),
                value_length: Some(256),
                sliding_window: Some(512),
                swa_layer_count: None,
                full_attention_layer_count: None,
                ..Default::default()
            }),
            hardware: HardwareBudget {
                total_ram_mb: 16025.0,
                available_ram_mb: 9000.0,
                total_vram_mb: Some(6141.0),
                free_vram_mb: Some(5920.0),
                ..Default::default()
            },
            optimization_mode: Some(OptimizationMode::Balanced),
        });
        assert!(no_pattern.kv_cache_mb > 5000.0);
    }

    #[test]
    fn swa_kv_discount_fails_closed_on_mismatched_or_ambiguous_counts() {
        let base_input =
            |swa: Option<usize>, full: Option<usize>, attn: Option<usize>, rec: Option<usize>| {
                estimate_load_memory(&MemoryEstimateInput {
                    model_size_bytes: 3_543_441_312.0,
                    context_size: 131_072,
                    cache_type_k: Some("q4_0".to_string()),
                    cache_type_v: Some("q4_0".to_string()),
                    batch_size: Some(1024),
                    ubatch_size: Some(256),
                    flash_attn: Some(true),
                    mmproj_size_bytes: None,
                    n_gpu_layers: None,
                    cpu_moe_layers: None,
                    arch: Some(ArchitectureInfo {
                        architecture: Some("spark2_5".to_string()),
                        block_count: Some(36),
                        embedding_length: Some(2560),
                        attention_head_count: Some(16),
                        attention_head_count_kv: Some(4),
                        key_length: Some(256),
                        value_length: Some(256),
                        sliding_window: Some(512),
                        swa_layer_count: swa,
                        full_attention_layer_count: full,
                        attention_layer_count: attn,
                        recurrent_layer_count: rec,
                        ..Default::default()
                    }),
                    hardware: HardwareBudget {
                        total_ram_mb: 16025.0,
                        available_ram_mb: 9000.0,
                        total_vram_mb: Some(6141.0),
                        free_vram_mb: Some(5920.0),
                        ..Default::default()
                    },
                    optimization_mode: Some(OptimizationMode::Balanced),
                })
            };

        // Mismatched swa + full != effective_kv_layers must fail closed to full KV.
        let mismatch = base_input(Some(10), Some(5), None, None);
        assert!(mismatch.kv_cache_mb > 5000.0);

        // Missing full_attention_layer_count must fail closed to full KV.
        let missing_full = base_input(Some(27), None, None, None);
        assert!(missing_full.kv_cache_mb > 5000.0);

        // Ambiguous recurrent_layer_count without matching attention_layer_count fails closed.
        let ambiguous_rec = base_input(Some(20), Some(4), None, Some(12));
        assert!(ambiguous_rec.kv_cache_mb > 5000.0);

        // All-SWA (full_attention_layer_count == Some(0)) discounts all 36 layers.
        let all_swa = base_input(Some(36), Some(0), None, None);
        assert!(all_swa.kv_cache_mb < 100.0);
    }

    #[test]
    fn auto_moe_hybrid_returns_hybrid_estimates_and_flags_exhausted_ram_oom() {
        let est = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: 17.3 * 1024.0 * 1024.0 * 1024.0,
            context_size: 16384,
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            batch_size: None,
            ubatch_size: None,
            flash_attn: Some(true),
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: Some(moe_30b_arch()),
            hardware: HardwareBudget {
                total_ram_mb: 32768.0,
                available_ram_mb: 24000.0,
                total_vram_mb: Some(6144.0),
                free_vram_mb: Some(5600.0),
                ..Default::default()
            },
            optimization_mode: None,
        });
        assert_eq!(est.strategy, OffloadStrategy::MoeHybrid);
        // Must reflect hybrid GPU/CPU split, NOT stale full-GPU (>17 GB) requirement.
        assert!(est.gpu_required_mb < 6144.0);
        assert!(est.cpu_required_mb > 10000.0);
        assert!(est.fits_gpu);

        // When available RAM is genuinely exhausted below OS headroom, must report Oom
        // even though total_ram_mb * 1.15 is larger than the model.
        let exhausted = estimate_load_memory(&MemoryEstimateInput {
            model_size_bytes: 17.3 * 1024.0 * 1024.0 * 1024.0,
            context_size: 16384,
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            batch_size: None,
            ubatch_size: None,
            flash_attn: Some(true),
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: Some(moe_30b_arch()),
            hardware: HardwareBudget {
                total_ram_mb: 32768.0,
                available_ram_mb: 512.0,
                total_vram_mb: Some(6144.0),
                free_vram_mb: Some(5600.0),
                ..Default::default()
            },
            optimization_mode: None,
        });
        assert_eq!(exhausted.risk, MemoryRisk::Oom);
    }
}

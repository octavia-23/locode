//! Faithful port of `desktop/recommendations.ts`: hardware-aware fit evaluation
//! and model/quant ranking across the curated catalog.

use crate::desktop_store::memory::{
    estimate_load_memory, preset_for_mode, ArchitectureInfo, HardwareBudget, MemoryEstimate,
    MemoryEstimateInput, MemoryRisk, OffloadStrategy, OptimizationMode, TensorLayoutSummary,
};
use crate::runtime::catalog::{CatalogModel, ModelQuant, QuantFit, CATALOG};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Narrow hardware snapshot matching `desktop/discovery.ts::DiscoveryHardware`.
/// Coordinator can alias/wire directly to `runtime::discovery` after merge.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveryHardware {
    pub total_ram_mb: f64,
    pub available_ram_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_free_mb: Option<f64>,
    pub total_vram_mb: f64,
    pub free_vram_mb: f64,
    #[serde(default)]
    pub is_unified_memory: bool,
}

/// Narrow GGUF architecture hint matching `Partial<GGUFArchitectureInfo>`.
/// Coordinator can convert from `runtime::gguf::GgufArchitectureInfo` after merge.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufArchitectureHint {
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub block_count: Option<usize>,
    pub context_length: Option<usize>,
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

impl GgufArchitectureHint {
    pub fn to_architecture_info(&self) -> ArchitectureInfo {
        ArchitectureInfo {
            architecture: self.architecture.clone(),
            name: self.name.clone(),
            block_count: self.block_count,
            embedding_length: self.embedding_length,
            feed_forward_length: self.feed_forward_length,
            attention_head_count: self.attention_head_count,
            attention_head_count_kv: self.attention_head_count_kv,
            key_length: self.key_length,
            value_length: self.value_length,
            attention_layer_count: self.attention_layer_count,
            recurrent_layer_count: self.recurrent_layer_count,
            sliding_window: self.sliding_window,
            swa_layer_count: self.swa_layer_count,
            full_attention_layer_count: self.full_attention_layer_count,
            expert_count: self.expert_count,
            expert_used_count: self.expert_used_count,
            expert_feed_forward_length: self.expert_feed_forward_length,
            expert_shared_count: self.expert_shared_count,
            expert_shared_feed_forward_length: self.expert_shared_feed_forward_length,
            leading_dense_block_count: self.leading_dense_block_count,
            layout: self.layout.clone(),
            eager_table: self.eager_table,
            is_moe: self.is_moe,
        }
    }
}

pub type ArchitectureMap = BTreeMap<String, GgufArchitectureHint>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OffloadTier {
    Gpu,
    Partial,
    Cpu,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FitEvaluation {
    pub context: usize,
    pub estimate: MemoryEstimate,
    pub offload: OffloadTier,
    pub fit: QuantFit,
    pub rank: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogRecommendation {
    pub model_id: String,
    pub name: String,
    pub publisher: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    pub quant_id: String,
    pub quant_label: String,
    pub size_bytes: u64,
    pub fit: QuantFit,
    pub recommended_context: usize,
    pub risk: MemoryRisk,
    pub headroom_mb: f64,
    pub predicted_tps: u64,
    pub offload: OffloadTier,
    pub supports_tool_calling: bool,
    pub score: i64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RankedModel {
    pub best: CatalogRecommendation,
    pub variants: Vec<CatalogRecommendation>,
}

fn estimate_tokens_per_second(size_bytes: u64, offload: OffloadTier, is_moe: bool) -> u64 {
    let effective_gb = (size_bytes as f64 / 1_073_741_824.0).max(0.8);
    let active_gb = if is_moe {
        (effective_gb * 0.16).max(1.8)
    } else {
        effective_gb
    };
    match offload {
        OffloadTier::Gpu => (145.0 / active_gb).round().max(6.0) as u64,
        OffloadTier::Partial => (52.0 / active_gb).round().max(4.0) as u64,
        OffloadTier::Cpu => (22.0 / active_gb).round().max(2.0) as u64,
    }
}

fn format_gb(mb: f64) -> String {
    format!("{:.1} GB", mb.max(0.0) / 1024.0)
}

fn looks_like_moe_name(model: &CatalogModel) -> bool {
    let bytes = model.name.as_bytes();
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i].eq_ignore_ascii_case(&b'a') && bytes[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j < bytes.len() && bytes[j].eq_ignore_ascii_case(&b'b') {
                return true;
            }
        }
        i += 1;
    }
    model.id == "muse-glimmer-30b"
}

fn effective_unified_budget(hardware: &DiscoveryHardware) -> f64 {
    if hardware.free_vram_mb > 0.0 && hardware.available_ram_mb > 0.0 {
        hardware.free_vram_mb.min(hardware.available_ram_mb)
    } else if hardware.free_vram_mb > 0.0 {
        hardware.free_vram_mb
    } else {
        hardware.available_ram_mb
    }
    .max(0.0)
}

pub fn evaluate_fit(
    size: u64,
    hardware: &DiscoveryHardware,
    arch: Option<&GgufArchitectureHint>,
    mode: OptimizationMode,
) -> FitEvaluation {
    let preset = preset_for_mode(mode);
    let free = if hardware.is_unified_memory {
        effective_unified_budget(hardware)
    } else {
        hardware.free_vram_mb.max(0.0)
    };
    let total_vram = if hardware.is_unified_memory {
        if hardware.total_vram_mb > 0.0 {
            hardware.total_vram_mb
        } else {
            hardware.total_ram_mb
        }
        .max(0.0)
    } else {
        hardware.total_vram_mb.max(0.0)
    };
    let cap = arch
        .and_then(|a| a.context_length)
        .filter(|&c| c > 0)
        .unwrap_or(32768)
        .min(preset.max_auto_context)
        .min(if free > 0.0 {
            32768
        } else {
            preset.cpu_context_cap
        })
        .max(512);

    let mut contexts = Vec::new();
    for c in [cap, 16384, 8192, 4096, 2048] {
        if c <= cap && !contexts.contains(&c) {
            contexts.push(c);
        }
    }

    let arch_info = arch.map(GgufArchitectureHint::to_architecture_info);
    let mut candidates = Vec::with_capacity(contexts.len());

    for context in contexts {
        let kv = if preset.prefer_quantized_kv {
            preset.default_kv
        } else if free <= 8192.0 && context >= 16384 {
            Some("q8_0")
        } else {
            None
        };
        let kv_opt = kv.map(ToOwned::to_owned);
        let budget = HardwareBudget {
            total_ram_mb: hardware.total_ram_mb,
            available_ram_mb: hardware.available_ram_mb,
            commit_free_mb: hardware.commit_free_mb,
            total_vram_mb: Some(if free > 0.0 { total_vram } else { 0.0 }),
            free_vram_mb: Some(free),
            is_unified_memory: Some(hardware.is_unified_memory),
        };
        let mut input = MemoryEstimateInput {
            model_size_bytes: size as f64,
            context_size: context,
            cache_type_k: kv_opt.clone(),
            cache_type_v: kv_opt,
            batch_size: None,
            ubatch_size: None,
            flash_attn: None,
            mmproj_size_bytes: None,
            n_gpu_layers: None,
            cpu_moe_layers: None,
            arch: arch_info.clone(),
            hardware: budget,
            optimization_mode: Some(mode),
        };
        let mut estimate = estimate_load_memory(&input);
        if estimate.strategy == OffloadStrategy::MoeHybrid
            && estimate.recommended_cpu_moe_layers > 0
        {
            input.cpu_moe_layers = Some(estimate.recommended_cpu_moe_layers);
            estimate = estimate_load_memory(&input);
        } else if free > 0.0 && !estimate.fits_gpu {
            input.n_gpu_layers = Some(estimate.recommended_gpu_layers);
            estimate = estimate_load_memory(&input);
        }

        let offload = if hardware.is_unified_memory {
            if free > 0.0 && estimate.cpu_required_mb <= free && estimate.fits_ram {
                OffloadTier::Gpu
            } else if free > 0.0 && estimate.cpu_required_mb <= free {
                OffloadTier::Partial
            } else {
                OffloadTier::Cpu
            }
        } else {
            let gpu = free > 0.0 && estimate.effective_layers > 0;
            if !gpu {
                OffloadTier::Cpu
            } else if estimate.strategy == OffloadStrategy::FullGpu {
                OffloadTier::Gpu
            } else {
                OffloadTier::Partial
            }
        };
        let risk = estimate.risk;
        let fit = if matches!(risk, MemoryRisk::Oom | MemoryRisk::High) {
            QuantFit::Heavy
        } else if offload != OffloadTier::Gpu {
            QuantFit::Ram
        } else if risk == MemoryRisk::Tight {
            QuantFit::Tight
        } else {
            QuantFit::Gpu
        };
        let risk_score = match risk {
            MemoryRisk::Comfortable => 60.0,
            MemoryRisk::Tight => 45.0,
            MemoryRisk::High => -60.0,
            MemoryRisk::Oom => -300.0,
        };
        let offload_score = match offload {
            OffloadTier::Gpu => 35.0,
            OffloadTier::Partial => 15.0,
            OffloadTier::Cpu => 0.0,
        };
        let ctx_weight = if fit == QuantFit::Heavy { -3.0 } else { 3.0 };
        let rank = risk_score + offload_score + (context as f64 / 2048.0).log2() * ctx_weight;

        candidates.push(FitEvaluation {
            context,
            estimate,
            offload,
            fit,
            rank,
        });
    }

    candidates.sort_by(|a, b| b.rank.total_cmp(&a.rank));
    candidates.into_iter().next().expect("at least one context")
}

fn score_variant(
    model: &CatalogModel,
    quant: &ModelQuant,
    hardware: &DiscoveryHardware,
    mode: OptimizationMode,
    arch: Option<&GgufArchitectureHint>,
) -> CatalogRecommendation {
    let eval = evaluate_fit(quant.size, hardware, arch, mode);
    let predicted_tps = estimate_tokens_per_second(quant.size, eval.offload, eval.estimate.is_moe);
    let vram_headroom = if eval.offload == OffloadTier::Cpu {
        f64::INFINITY
    } else if hardware.is_unified_memory {
        effective_unified_budget(hardware) - eval.estimate.cpu_required_mb
    } else {
        hardware.free_vram_mb - eval.estimate.gpu_required_mb
    };
    let ram_headroom = hardware.available_ram_mb - eval.estimate.cpu_required_mb;
    let headroom_mb = vram_headroom.min(ram_headroom).max(0.0);

    let score = if eval.fit == QuantFit::Heavy {
        (eval.rank - quant.size as f64 / 104_857_600.0).round() as i64
    } else {
        (eval.rank
            + (predicted_tps as f64 / 3.0).min(16.0)
            + ((quant.size as f64 / 1_073_741_824.0).sqrt() * 5.0).min(16.0)
            + if quant.id == model.default_quant {
                5.0
            } else {
                0.0
            })
        .round() as i64
    };

    let device = match eval.offload {
        OffloadTier::Gpu => "GPU VRAM",
        OffloadTier::Cpu => "system RAM",
        OffloadTier::Partial if eval.estimate.strategy == OffloadStrategy::MoeHybrid => {
            "Hybrid expert offload"
        }
        OffloadTier::Partial => "Partial GPU offload",
    };
    let prefix = if eval.fit == QuantFit::Heavy {
        "Memory pressure likely. "
    } else {
        ""
    };
    let reason = format!(
        "{prefix}{device} · {} headroom · {} / {} ctx (~{predicted_tps} tok/s est.)",
        format_gb(headroom_mb),
        quant.label,
        eval.context
    );

    CatalogRecommendation {
        model_id: model.id.to_string(),
        name: model.name.to_string(),
        publisher: model.publisher.to_string(),
        tag: model.tag.map(ToOwned::to_owned),
        quant_id: quant.id.to_string(),
        quant_label: quant.label.to_string(),
        size_bytes: quant.size,
        fit: eval.fit,
        recommended_context: eval.context,
        risk: eval.estimate.risk,
        headroom_mb: headroom_mb.round(),
        predicted_tps,
        offload: eval.offload,
        supports_tool_calling: true,
        score,
        reason,
    }
}

pub fn rank_quants(
    hardware: &DiscoveryHardware,
    mode: OptimizationMode,
    metadata: Option<&ArchitectureMap>,
) -> Vec<RankedModel> {
    let mut ranked: Vec<RankedModel> = CATALOG
        .iter()
        .map(|model| {
            let known = metadata.and_then(|map| {
                model
                    .quants
                    .iter()
                    .filter_map(|q| q.parts.first().and_then(|p| map.get(p.file)))
                    .next()
            });
            let hint_is_moe = looks_like_moe_name(model);
            let mut variants: Vec<CatalogRecommendation> = model
                .quants
                .iter()
                .map(|quant| {
                    let specific =
                        metadata.and_then(|map| quant.parts.first().and_then(|p| map.get(p.file)));
                    let derived;
                    let arch = if let Some(s) = specific {
                        Some(s)
                    } else if let Some(k) = known {
                        derived = GgufArchitectureHint {
                            layout: None,
                            file_type: None,
                            ..k.clone()
                        };
                        Some(&derived)
                    } else if hint_is_moe {
                        derived = GgufArchitectureHint {
                            is_moe: Some(true),
                            ..Default::default()
                        };
                        Some(&derived)
                    } else {
                        None
                    };
                    score_variant(model, quant, hardware, mode, arch)
                })
                .collect();

            variants.sort_by(|a, b| {
                b.score
                    .cmp(&a.score)
                    .then_with(|| {
                        let a_heavy = a.fit == QuantFit::Heavy;
                        let b_heavy = b.fit == QuantFit::Heavy;
                        a_heavy.cmp(&b_heavy)
                    })
                    .then_with(|| {
                        if a.fit == QuantFit::Heavy {
                            a.size_bytes.cmp(&b.size_bytes)
                        } else {
                            b.size_bytes.cmp(&a.size_bytes)
                        }
                    })
            });

            let best = variants[0].clone();
            RankedModel { best, variants }
        })
        .collect();

    ranked.sort_by_key(|a| std::cmp::Reverse(a.best.score));
    ranked
}

pub fn recommend_catalog_models(
    hardware: &DiscoveryHardware,
    mode: OptimizationMode,
    limit: Option<usize>,
    metadata: Option<&ArchitectureMap>,
) -> Vec<CatalogRecommendation> {
    let mut recs: Vec<CatalogRecommendation> = rank_quants(hardware, mode, metadata)
        .into_iter()
        .map(|m| m.best)
        .collect();
    if let Some(n) = limit {
        recs.truncate(n);
    }
    recs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rtx_4050() -> DiscoveryHardware {
        DiscoveryHardware {
            total_ram_mb: 16384.0,
            available_ram_mb: 11000.0,
            commit_free_mb: None,
            total_vram_mb: 6144.0,
            free_vram_mb: 5000.0,
            is_unified_memory: false,
        }
    }

    #[test]
    fn catalog_and_picker_share_ranking_and_respect_zero_free_vram() {
        let mut hw = rtx_4050();
        hw.free_vram_mb = 0.0;
        let all = rank_quants(&hw, OptimizationMode::Balanced, None);
        let bests: Vec<_> = all.iter().map(|m| m.best.clone()).collect();
        assert_eq!(
            bests,
            recommend_catalog_models(&hw, OptimizationMode::Balanced, None, None)
        );
        assert!(all.iter().all(|m| m.best.offload == OffloadTier::Cpu));
        let total_variants: usize = all.iter().map(|m| m.variants.len()).sum();
        let catalog_quants: usize = CATALOG.iter().map(|m| m.quants.len()).sum();
        assert_eq!(total_variants, catalog_quants);
    }

    #[test]
    fn metadata_context_length_caps_recommended_context() {
        let hw = rtx_4050();
        let m = &CATALOG[0];
        let mut metadata = ArchitectureMap::new();
        metadata.insert(
            m.quants[0].parts[0].file.to_string(),
            GgufArchitectureHint {
                context_length: Some(4096),
                ..Default::default()
            },
        );
        let picked = rank_quants(&hw, OptimizationMode::Balanced, Some(&metadata))
            .into_iter()
            .find(|v| v.best.model_id == m.id)
            .expect("picked model");
        let eval = evaluate_fit(
            m.quants[0].size,
            &hw,
            metadata.get(m.quants[0].parts[0].file),
            OptimizationMode::Balanced,
        );
        assert_eq!(picked.best.recommended_context, eval.context);
        assert_eq!(picked.best.recommended_context, 4096);
    }

    #[test]
    fn limit_truncates_recommendations() {
        let hw = rtx_4050();
        let limited = recommend_catalog_models(&hw, OptimizationMode::Balanced, Some(3), None);
        assert_eq!(limited.len(), 3);
        assert!(limited[0].score >= limited[1].score);
        assert!(limited[1].score >= limited[2].score);
    }

    #[test]
    fn unified_memory_uses_unified_budget_and_rank_comparator_is_strict_weak_order() {
        let apple = DiscoveryHardware {
            total_ram_mb: 32768.0,
            available_ram_mb: 24000.0,
            commit_free_mb: None,
            total_vram_mb: 0.0,
            free_vram_mb: 0.0,
            is_unified_memory: true,
        };
        let eval = evaluate_fit(
            2 * 1024 * 1024 * 1024,
            &apple,
            None,
            OptimizationMode::Balanced,
        );
        assert_eq!(eval.offload, OffloadTier::Gpu);
        assert!(eval.context >= 16384);

        let ranked = rank_quants(&apple, OptimizationMode::Balanced, None);
        assert!(ranked.iter().any(|m| m.best.offload == OffloadTier::Gpu));
        // Headroom on unified memory must be bounded by available_ram_mb (never infinite for GPU tier).
        let gpu_rec = ranked
            .iter()
            .find(|m| m.best.offload == OffloadTier::Gpu)
            .expect("gpu rec");
        assert!(gpu_rec.best.headroom_mb.is_finite());
        assert!(gpu_rec.best.headroom_mb <= apple.available_ram_mb);
    }
}

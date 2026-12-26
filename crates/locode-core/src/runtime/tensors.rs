//! GGUF tensor span measurement and dense FFN `-ot` tensor-spill planner.
//!
//! Faithful port of `desktop/tensors.ts`. Measures stored byte spans between
//! consecutive aligned offsets so mixed and newly introduced quantization types
//! are accounted accurately without assuming fixed block sizes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

const DENSE_FFN_DEFAULT_RATIO: f64 = 0.62;
const BYTES_PER_MIB: f64 = 1_048_576.0;
const MAX_TENSOR_COUNT: usize = 150_000;
const MAX_ALIGNMENT: u64 = 65_536;
const MAX_LAYER_INDEX: usize = 8_192;

static DENSE_FFN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.ffn_(?:gate|up|down|gate_up)\.").expect("static regex"));
static ROUTED_FFN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.ffn_(?:up|down|gate|gate_up)_exps\.").expect("static regex"));
static LAYER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^blk\.(\d+)\.").expect("static regex"));

/// Measured tensor layout across a GGUF file or merged split shards.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorLayout {
    pub count: u64,
    pub bytes: u64,
    pub experts: u64,
    pub layers: Vec<u64>,
    pub routed: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ffn: Option<Vec<u64>>,
    pub groups: BTreeMap<String, u64>,
    pub types: BTreeMap<String, u64>,
}

/// Input parameters for [`plan_tensor_overrides`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorOverridePlanInput {
    pub weights_mb: f64,
    pub total_layers: usize,
    pub vram_budget_mb: f64,
    pub fixed_gpu_mb: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<TensorLayout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feed_forward_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_head_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_head_count_kv: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_moe: Option<bool>,
}

/// Source used to compute per-layer dense FFN weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TensorOverrideSource {
    Layout,
    Estimated,
}

/// Planned llama.cpp `-ot <regex>=CPU` dense FFN tensor-spill configuration.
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

/// Minimal binary reader contract needed by [`measure_tensors`].
pub trait TensorHeaderReader {
    type Error;

    fn position(&self) -> u64;
    fn read_string(
        &mut self,
        max_bytes: usize,
        capture: bool,
    ) -> Result<Option<String>, Self::Error>;
    fn read_u32_le(&mut self) -> Result<u32, Self::Error>;
    fn read_u64_le(&mut self) -> Result<u64, Self::Error>;
}

/// Merges multiple shard [`TensorLayout`] summaries into one aggregate layout.
pub fn merge_layouts(parts: &[TensorLayout]) -> TensorLayout {
    let mut out = TensorLayout::default();
    for p in parts {
        out.count = out.count.saturating_add(p.count);
        out.bytes = out.bytes.saturating_add(p.bytes);
        out.experts = out.experts.saturating_add(p.experts);

        for (key, &val) in &p.groups {
            *out.groups.entry(key.clone()).or_insert(0) += val;
        }
        for (key, &val) in &p.types {
            *out.types.entry(key.clone()).or_insert(0) += val;
        }

        if out.layers.len() < p.layers.len() {
            out.layers.resize(p.layers.len(), 0);
        }
        for (i, &val) in p.layers.iter().enumerate() {
            out.layers[i] = out.layers[i].saturating_add(val);
        }

        if out.routed.len() < p.routed.len() {
            out.routed.resize(p.routed.len(), 0);
        }
        for (i, &val) in p.routed.iter().enumerate() {
            out.routed[i] = out.routed[i].saturating_add(val);
        }

        if let Some(p_ffn) = p.ffn.as_ref().filter(|v| !v.is_empty()) {
            let ffn = out.ffn.get_or_insert_with(Vec::new);
            if ffn.len() < p_ffn.len() {
                ffn.resize(p_ffn.len(), 0);
            }
            for (i, &val) in p_ffn.iter().enumerate() {
                ffn[i] = ffn[i].saturating_add(val);
            }
        }
    }
    out
}

/// Reads tensor info entries and computes byte spans grouped by role, type, and layer.
///
/// Returns `Ok(None)` when the tensor header is unsupported or fails sanity bounds.
pub fn measure_tensors<R: TensorHeaderReader>(
    reader: &mut R,
    count: u64,
    file_size: u64,
    alignment: u64,
) -> Result<Option<TensorLayout>, R::Error> {
    if count == 0
        || count > MAX_TENSOR_COUNT as u64
        || !(1..=MAX_ALIGNMENT).contains(&alignment)
        || (alignment & (alignment - 1)) != 0
    {
        return Ok(None);
    }

    struct RawTensor {
        name: String,
        ggml_type: u32,
        offset: u64,
        elements: u64,
    }

    let mut entries = Vec::with_capacity((count as usize).min(4096));
    for _ in 0..count {
        let Some(name) = reader.read_string(1024, true)? else {
            return Ok(None);
        };
        if name.is_empty() {
            return Ok(None);
        }
        let dims = reader.read_u32_le()?;
        if !(1..=4).contains(&dims) {
            return Ok(None);
        }
        let mut elements: u64 = 1;
        for _ in 0..dims {
            let dim = reader.read_u64_le()?;
            match elements.checked_mul(dim) {
                Some(prod) if prod >= 1 => elements = prod,
                _ => return Ok(None),
            }
        }
        let ggml_type = reader.read_u32_le()?;
        let offset = reader.read_u64_le()?;
        if offset % alignment != 0 {
            return Ok(None);
        }
        entries.push(RawTensor {
            name,
            ggml_type,
            offset,
            elements,
        });
    }

    let pos = reader.position();
    let aligned_data_start = pos
        .checked_add(alignment - 1)
        .map(|v| (v / alignment) * alignment);
    let Some(data_start) = aligned_data_start else {
        return Ok(None);
    };
    if data_start > file_size {
        return Ok(None);
    }
    let bytes = file_size - data_start;

    entries.sort_by_key(|e| e.offset);
    if entries.first().is_none_or(|e| e.offset != 0) {
        return Ok(None);
    }

    let mut out = TensorLayout {
        count,
        bytes,
        ..Default::default()
    };

    for i in 0..entries.len() {
        let entry = &entries[i];
        let next_offset = entries.get(i + 1).map(|e| e.offset).unwrap_or(bytes);
        if next_offset < entry.offset {
            return Ok(None);
        }
        let span = next_offset - entry.offset;
        if span < entry.elements.div_ceil(8) {
            return Ok(None);
        }

        let routed = ROUTED_FFN_RE.is_match(&entry.name);
        let dense_ffn = !routed && DENSE_FFN_RE.is_match(&entry.name);
        let group = if entry.name == "per_layer_token_embd.weight" {
            "ngram"
        } else if routed {
            "experts"
        } else if entry.name.contains("_shexp") {
            "shared"
        } else if entry.name.contains("gate_inp") {
            "router"
        } else if entry.name.contains("attn") {
            "attention"
        } else if entry.name.starts_with("token_embd.") {
            "embedding"
        } else if entry.name.starts_with("output.") {
            "output"
        } else if dense_ffn {
            "ffn"
        } else {
            "other"
        };

        *out.groups.entry(group.to_string()).or_insert(0) += span;
        *out.types.entry(entry.ggml_type.to_string()).or_insert(0) += span;
        if routed {
            out.experts = out.experts.saturating_add(span);
        }

        if let Some(caps) = LAYER_RE.captures(&entry.name) {
            if let Some(layer) = caps.get(1).and_then(|m| m.as_str().parse::<usize>().ok()) {
                if layer < MAX_LAYER_INDEX {
                    if out.layers.len() <= layer {
                        out.layers.resize(layer + 1, 0);
                    }
                    out.layers[layer] = out.layers[layer].saturating_add(span);

                    if routed {
                        if out.routed.len() <= layer {
                            out.routed.resize(layer + 1, 0);
                        }
                        out.routed[layer] = out.routed[layer].saturating_add(span);
                    }
                    if dense_ffn {
                        let ffn = out.ffn.get_or_insert_with(Vec::new);
                        if ffn.len() <= layer {
                            ffn.resize(layer + 1, 0);
                        }
                        ffn[layer] = ffn[layer].saturating_add(span);
                    }
                }
            }
        }
    }

    Ok(Some(out))
}

/// Sums routed MoE expert bytes for the first `layers` layers.
pub fn spilled_bytes(layout: &TensorLayout, layers: usize) -> u64 {
    layout
        .routed
        .iter()
        .take(layers)
        .copied()
        .fold(0_u64, u64::saturating_add)
}

fn format_decade_range(lo: usize, hi: usize) -> String {
    if lo == hi {
        return lo.to_string();
    }
    let prefix = if lo >= 10 {
        (lo / 10).to_string()
    } else {
        String::new()
    };
    let d_lo = lo % 10;
    let d_hi = hi % 10;
    if d_hi == d_lo + 1 {
        format!("{prefix}[{d_lo}{d_hi}]")
    } else {
        format!("{prefix}[{d_lo}-{d_hi}]")
    }
}

/// Formats non-negative layer indices into an exact, compact ECMAScript regex
/// alternation compatible with both JS `RegExp` and llama.cpp `std::regex`.
pub fn format_layer_alternation(layers: &[usize]) -> String {
    let unique: Vec<usize> = layers
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if unique.is_empty() {
        return String::new();
    }
    if unique.len() == 1 {
        return unique[0].to_string();
    }

    let mut alts = Vec::new();
    let mut i = 0;
    while i < unique.len() {
        let start = unique[i];
        let mut end = start;
        while i + 1 < unique.len() && unique[i + 1] == end + 1 {
            i += 1;
            end = unique[i];
        }
        let mut cur = start;
        while cur <= end {
            let decade_end = end.min((cur / 10) * 10 + 9);
            alts.push(format_decade_range(cur, decade_end));
            cur = decade_end + 1;
        }
        i += 1;
    }

    if alts.len() == 1 {
        alts.into_iter().next().unwrap_or_default()
    } else {
        format!("({})", alts.join("|"))
    }
}

fn estimate_dense_ffn_ratio(input: &TensorOverridePlanInput) -> f64 {
    let (Some(emb), Some(ffn_len)) = (input.embedding_length, input.feed_forward_length) else {
        return DENSE_FFN_DEFAULT_RATIO;
    };
    if emb == 0 || ffn_len == 0 {
        return DENSE_FFN_DEFAULT_RATIO;
    }
    let emb_f = emb as f64;
    let ffn_f = ffn_len as f64;
    let n_head = input.attention_head_count.filter(|&v| v > 0).unwrap_or(32) as f64;
    let n_head_kv = input
        .attention_head_count_kv
        .filter(|&v| v > 0)
        .unwrap_or(n_head as u64) as f64;
    let default_head_dim = (emb_f / n_head).round().max(16.0);
    let key_dim = input
        .key_length
        .filter(|&v| v > 0)
        .map(|v| v as f64)
        .unwrap_or(default_head_dim);
    let val_dim = input
        .value_length
        .filter(|&v| v > 0)
        .map(|v| v as f64)
        .unwrap_or(key_dim);
    let attn_per_layer = emb_f
        * (n_head * key_dim + n_head_kv * key_dim + n_head_kv * val_dim + n_head * key_dim)
        + 2.0 * emb_f;
    let ffn_per_layer = 3.0 * emb_f * ffn_f;
    let embed_and_head = emb_f * (emb_f * 16.0).max(32_000.0) * 2.0;
    let total_layers = input.total_layers as f64;
    let total_ffn = total_layers * ffn_per_layer;
    let total_attn_and_embed = total_layers * attn_per_layer + embed_and_head;
    let raw = total_ffn / (total_attn_and_embed + total_ffn).max(1.0);
    raw.clamp(0.35, 0.75)
}

fn round_1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

/// Selects the largest dense (non-MoE) FFN/MLP tensor slices to spill to CPU via
/// llama.cpp `-ot <regex>=CPU` so attention weights and 100% of KV cache remain on GPU.
pub fn plan_tensor_overrides(input: &TensorOverridePlanInput) -> Option<TensorOverridePlan> {
    if input.is_moe == Some(true) {
        return None;
    }
    if input.layout.as_ref().is_some_and(|l| l.experts > 0) {
        return None;
    }
    if input.total_layers == 0 {
        return None;
    }
    if !input.weights_mb.is_finite() || input.weights_mb <= 0.0 {
        return None;
    }
    if !input.vram_budget_mb.is_finite() || input.vram_budget_mb <= 0.0 {
        return None;
    }
    if !input.fixed_gpu_mb.is_finite() || input.fixed_gpu_mb < 0.0 {
        return None;
    }

    let overflow_mb = input.weights_mb + input.fixed_gpu_mb - input.vram_budget_mb;
    if overflow_mb <= 0.0 || input.fixed_gpu_mb >= input.vram_budget_mb {
        return None;
    }

    let mut source = TensorOverrideSource::Estimated;
    let mut layer_entries: Vec<(usize, f64)> = Vec::new();

    if let Some(ffn) = input
        .layout
        .as_ref()
        .and_then(|l| l.ffn.as_ref())
        .filter(|v| !v.is_empty())
    {
        for layer in 0..input.total_layers {
            let bytes = ffn.get(layer).copied().unwrap_or(0);
            if bytes > 0 {
                layer_entries.push((layer, bytes as f64 / BYTES_PER_MIB));
            }
        }
        if !layer_entries.is_empty() {
            source = TensorOverrideSource::Layout;
        }
    }

    if layer_entries.is_empty() {
        let ffn_ratio = estimate_dense_ffn_ratio(input);
        let per_layer_mb = (input.weights_mb * ffn_ratio) / input.total_layers as f64;
        if !per_layer_mb.is_finite() || per_layer_mb <= 0.0 {
            return None;
        }
        layer_entries = (0..input.total_layers)
            .map(|layer| (layer, per_layer_mb))
            .collect();
    }

    // Largest FFN slices first; tie-break by lower layer index.
    layer_entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut chosen = Vec::new();
    let mut spilled_mb = 0.0;
    for (layer, mb) in layer_entries {
        chosen.push(layer);
        spilled_mb += mb;
        if spilled_mb >= overflow_mb {
            break;
        }
    }

    if chosen.is_empty() {
        return None;
    }

    let kept_gpu_weights_mb = round_1(input.weights_mb - spilled_mb).max(0.0);
    let rounded_spilled_mb = round_1(spilled_mb.min(input.weights_mb));
    let estimated_gpu_mb = round_1(kept_gpu_weights_mb + input.fixed_gpu_mb);
    let fits_vram = estimated_gpu_mb <= input.vram_budget_mb;
    if !fits_vram {
        return None;
    }

    chosen.sort_unstable();
    let layer_pattern = format_layer_alternation(&chosen);
    if layer_pattern.is_empty() {
        return None;
    }
    let pattern = format!(r"^blk\.{layer_pattern}\.ffn_(gate|up|down|gate_up)\.");
    let arg_value = format!("{pattern}=CPU");
    Some(TensorOverridePlan {
        args: vec!["-ot".to_string(), arg_value],
        patterns: vec![pattern],
        spilled_layers: chosen,
        spilled_mb: rounded_spilled_mb,
        estimated_gpu_mb,
        kept_gpu_weights_mb,
        fits_vram,
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn format_layer_alternation_matches_exact_integer_sets() {
        let cases: &[&[usize]] = &[
            &[0],
            &[7],
            &[0, 1, 2, 3],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            &[1, 3, 5, 6, 7, 10, 11, 19, 20, 21, 39],
            &[1, 2, 10, 11, 12, 100, 101],
        ];
        for raw in cases {
            let expected: BTreeSet<usize> = raw.iter().copied().collect();
            let alt = format_layer_alternation(raw);
            assert!(!alt.is_empty());
            let re = Regex::new(&format!(r"^blk\.{alt}\.ffn_(gate|up|down|gate_up)\."))
                .expect("valid generated regex");
            for n in 0..=150 {
                let should_match = expected.contains(&n);
                assert_eq!(
                    re.is_match(&format!("blk.{n}.ffn_gate.weight")),
                    should_match
                );
                assert_eq!(re.is_match(&format!("blk.{n}.ffn_up.weight")), should_match);
                assert_eq!(
                    re.is_match(&format!("blk.{n}.ffn_down.weight")),
                    should_match
                );
                assert_eq!(
                    re.is_match(&format!("blk.{n}.ffn_gate_up.weight")),
                    should_match
                );
                // Never match attention, norms, router, or MoE expert tensors.
                assert!(!re.is_match(&format!("blk.{n}.attn_q.weight")));
                assert!(!re.is_match(&format!("blk.{n}.attn_k.weight")));
                assert!(!re.is_match(&format!("blk.{n}.attn_v.weight")));
                assert!(!re.is_match(&format!("blk.{n}.attn_output.weight")));
                assert!(!re.is_match(&format!("blk.{n}.ffn_norm.weight")));
                assert!(!re.is_match(&format!("blk.{n}.ffn_sub_norm.weight")));
                assert!(!re.is_match(&format!("blk.{n}.ffn_gate_inp.weight")));
                assert!(!re.is_match(&format!("blk.{n}.ffn_up_exps.weight")));
                assert!(!re.is_match(&format!("blk.{n}.ffn_down_shexp.weight")));
            }
        }
        assert_eq!(format_layer_alternation(&[]), "");
    }

    #[test]
    fn plan_tensor_overrides_picks_largest_slices_and_rejects_unsafe_inputs() {
        let layout = TensorLayout {
            count: 16,
            bytes: 6000 * MIB,
            experts: 0,
            layers: [1200, 1200, 1200, 2400].iter().map(|m| m * MIB).collect(),
            routed: Vec::new(),
            ffn: Some([800, 800, 800, 2000].iter().map(|m| m * MIB).collect()),
            groups: BTreeMap::from([
                ("attention".to_string(), 1600 * MIB),
                ("ffn".to_string(), 4400 * MIB),
            ]),
            types: BTreeMap::new(),
        };

        let plan = plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 6000.0,
            total_layers: 4,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 800.0,
            layout: Some(layout.clone()),
            is_moe: Some(false),
            ..Default::default()
        })
        .expect("should spill layer 3");
        assert_eq!(plan.spilled_layers, vec![3]);
        assert_eq!(plan.source, TensorOverrideSource::Layout);
        assert!(plan.fits_vram);
        assert_eq!(plan.estimated_gpu_mb, 4800.0);
        assert_eq!(
            plan.args,
            vec!["-ot", r"^blk\.3\.ffn_(gate|up|down|gate_up)\.=CPU"]
        );

        let re = Regex::new(&plan.patterns[0]).expect("valid pattern");
        assert!(re.is_match("blk.3.ffn_gate.weight"));
        assert!(!re.is_match("blk.3.attn_q.weight"));
        assert!(!re.is_match("blk.0.ffn_gate.weight"));

        // No overflow.
        assert!(plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 3000.0,
            total_layers: 4,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 800.0,
            layout: Some(layout.clone()),
            ..Default::default()
        })
        .is_none());

        // MoE rejected.
        assert!(plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 6000.0,
            total_layers: 4,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 800.0,
            is_moe: Some(true),
            ..Default::default()
        })
        .is_none());
        let mut moe_layout = layout.clone();
        moe_layout.experts = 1024;
        assert!(plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 6000.0,
            total_layers: 4,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 800.0,
            layout: Some(moe_layout),
            ..Default::default()
        })
        .is_none());

        // Fixed KV/compute alone overflows VRAM.
        assert!(plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 6000.0,
            total_layers: 4,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 5200.0,
            layout: Some(layout.clone()),
            ..Default::default()
        })
        .is_none());

        // Even spilling 100% of FFN still overflows.
        assert!(plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 12000.0,
            total_layers: 4,
            vram_budget_mb: 4000.0,
            fixed_gpu_mb: 800.0,
            layout: Some(layout),
            ..Default::default()
        })
        .is_none());
    }

    #[test]
    fn estimated_ratio_handles_dense_14b_overflow() {
        let plan = plan_tensor_overrides(&TensorOverridePlanInput {
            weights_mb: 8.2 * 1024.0,
            total_layers: 40,
            vram_budget_mb: 5000.0,
            fixed_gpu_mb: 900.0,
            embedding_length: Some(5120),
            feed_forward_length: Some(17408),
            attention_head_count: Some(40),
            attention_head_count_kv: Some(8),
            key_length: Some(128),
            value_length: Some(128),
            is_moe: Some(false),
            layout: None,
        })
        .expect("dense 14B should spill via estimated ratio");
        assert_eq!(plan.source, TensorOverrideSource::Estimated);
        assert!(plan.fits_vram);
        assert!(plan.estimated_gpu_mb <= 5000.0);
        assert!(!plan.spilled_layers.is_empty());
    }
}

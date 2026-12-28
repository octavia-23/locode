//! Faithful port of `desktop/metrics.ts`: bounded ring buffer (`max = 500`),
//! atomic persistence, filtering, percentile stats, per-model summaries,
//! configuration comparison, and JSON/CSV export with formula-injection neutralization.

use crate::desktop_store::memory::OptimizationMode;
use crate::memory::{generate_uuid_v4, now_millis, truncate_chars};
use crate::util::write_file_atomic;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use thiserror::Error;

pub const DEFAULT_MAX_METRICS: usize = 500;
const METRICS_SCHEMA_VERSION: u32 = 1;
const MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0;
const MAX_METRICS_BYTES: u64 = 16 * 1024 * 1024;

static METRICS_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Error)]
pub enum MetricsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Metrics store is corrupt or unreadable: {0}")]
    Corrupt(String),
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InferenceMetricInput {
    pub model_id: String,
    pub model_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_mode: Option<OptimizationMode>,
    pub context_size: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_tps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_utilization: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_hit_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_generated: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InferenceMetric {
    pub id: String,
    pub timestamp: u64,
    pub model_id: String,
    pub model_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_mode: Option<OptimizationMode>,
    pub context_size: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_tps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_utilization: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_hit_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_generated: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetricFilter {
    pub model_id: Option<String>,
    pub optimization_mode: Option<OptimizationMode>,
    pub backend: Option<String>,
    pub hardware_fingerprint: Option<String>,
    pub since_ms: Option<u64>,
    pub until_ms: Option<u64>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StatSummary {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricAggregate {
    pub runs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tps: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_tps: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_ram_mb: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_vram_mb: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_utilization: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_hit_rate: Option<StatSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelMetricSummary {
    pub model_id: String,
    pub model_name: String,
    pub last_timestamp: u64,
    pub runs: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tps: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_tps: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_ram_mb: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_vram_mb: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_utilization: Option<StatSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_hit_rate: Option<StatSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricComparison {
    pub label_a: String,
    pub label_b: String,
    pub a: MetricAggregate,
    pub b: MetricAggregate,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen_tps_delta_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tps_delta_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_delta_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms_delta_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_vram_delta_mb: Option<f64>,
    pub summary: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Json,
    Csv,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredMetricsFile {
    schema: u32,
    entries: Vec<InferenceMetric>,
}

fn metrics_file_path(data_dir: &Path) -> PathBuf {
    data_dir.join("metrics").join("history.json")
}

fn round2(n: f64) -> f64 {
    let r = (n * 100.0).round() / 100.0;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

fn clean_number(value: Option<f64>, min: f64, max: f64) -> Option<f64> {
    let v = value?;
    if !v.is_finite() || v < min || v > max {
        return None;
    }
    Some(round2(v))
}

fn normalize_entry(input: InferenceMetricInput) -> InferenceMetric {
    let model_id_src = if input.model_id.is_empty() {
        "unknown"
    } else {
        &input.model_id
    };
    let model_name_src = if !input.model_name.is_empty() {
        &input.model_name
    } else {
        model_id_src
    };
    let ts = input
        .timestamp
        .filter(|&t| t > 0)
        .unwrap_or_else(now_millis);
    let opt_str = |s: Option<String>, max: usize| -> Option<String> {
        s.filter(|x| !x.is_empty()).map(|x| truncate_chars(&x, max))
    };

    InferenceMetric {
        id: generate_uuid_v4(),
        timestamp: ts,
        model_id: truncate_chars(model_id_src, 128),
        model_name: truncate_chars(model_name_src, 160),
        quant: opt_str(input.quant, 64),
        optimization_mode: input.optimization_mode,
        context_size: input.context_size,
        gpu_layers: clean_number(input.gpu_layers, 0.0, 10_000.0),
        kv_cache: opt_str(input.kv_cache, 32),
        backend: opt_str(input.backend, 64),
        ttft_ms: clean_number(input.ttft_ms, 0.0, MAX_SAFE_INT),
        prompt_tps: clean_number(input.prompt_tps, 0.0, MAX_SAFE_INT),
        gen_tps: clean_number(input.gen_tps, 0.0, MAX_SAFE_INT),
        load_ms: clean_number(input.load_ms, 0.0, MAX_SAFE_INT),
        peak_ram_mb: clean_number(input.peak_ram_mb, 0.0, MAX_SAFE_INT),
        peak_vram_mb: clean_number(input.peak_vram_mb, 0.0, MAX_SAFE_INT),
        context_utilization: clean_number(input.context_utilization, 0.0, 1.0),
        cache_hit_rate: clean_number(input.cache_hit_rate, 0.0, 1.0),
        tokens_generated: clean_number(input.tokens_generated, 0.0, MAX_SAFE_INT),
        prompt_tokens: clean_number(input.prompt_tokens, 0.0, MAX_SAFE_INT),
        hardware_fingerprint: opt_str(input.hardware_fingerprint, 64),
    }
}

fn read_stored(data_dir: &Path) -> Result<Vec<InferenceMetric>, MetricsError> {
    let path = metrics_file_path(data_dir);
    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(MetricsError::Io(err)),
    };
    if meta.len() > MAX_METRICS_BYTES {
        return Err(MetricsError::Corrupt(format!(
            "metrics file exceeds maximum size ({} bytes > {MAX_METRICS_BYTES})",
            meta.len()
        )));
    }
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(MetricsError::Io(err)),
    };
    let parsed = serde_json::from_str::<serde_json::Value>(&raw)?;
    let Some(obj) = parsed.as_object() else {
        return Err(MetricsError::Corrupt(
            "expected top-level JSON object".to_string(),
        ));
    };
    if obj.get("schema").and_then(|v| v.as_u64()) != Some(METRICS_SCHEMA_VERSION as u64) {
        return Err(MetricsError::Corrupt(
            "unsupported or missing metrics schema version".to_string(),
        ));
    }
    let Some(entries) = obj.get("entries").and_then(|v| v.as_array()) else {
        return Err(MetricsError::Corrupt(
            "missing entries array in metrics store".to_string(),
        ));
    };
    Ok(entries
        .iter()
        .filter_map(|item| {
            let m = item.as_object()?;
            m.get("id")?.as_str()?;
            m.get("timestamp")?.as_u64()?;
            m.get("modelId")?.as_str()?;
            serde_json::from_value::<InferenceMetric>(item.clone()).ok()
        })
        .collect())
}

fn write_stored_atomic(data_dir: &Path, entries: &[InferenceMetric]) -> Result<(), MetricsError> {
    let payload = StoredMetricsFile {
        schema: METRICS_SCHEMA_VERSION,
        entries: entries.to_vec(),
    };
    let bytes = serde_json::to_vec_pretty(&payload)?;
    write_file_atomic(&metrics_file_path(data_dir), &bytes, false)?;
    Ok(())
}

pub fn record_metric(
    data_dir: &Path,
    input: InferenceMetricInput,
    max_entries: usize,
) -> Result<InferenceMetric, MetricsError> {
    let _guard = METRICS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cap = max_entries.max(1);
    let entry = normalize_entry(input);
    let mut existing = read_stored(data_dir)?;
    existing.push(entry.clone());
    if existing.len() > cap {
        let drop_count = existing.len() - cap;
        existing.drain(0..drop_count);
    }
    write_stored_atomic(data_dir, &existing)?;
    Ok(entry)
}

pub fn filter_metrics(entries: &[InferenceMetric], filter: &MetricFilter) -> Vec<InferenceMetric> {
    let mut filtered: Vec<InferenceMetric> = entries
        .iter()
        .filter(|e| {
            if let Some(ref m) = filter.model_id {
                if &e.model_id != m {
                    return false;
                }
            }
            if let Some(mode) = filter.optimization_mode {
                if e.optimization_mode != Some(mode) {
                    return false;
                }
            }
            if let Some(ref b) = filter.backend {
                if e.backend.as_deref() != Some(b.as_str()) {
                    return false;
                }
            }
            if let Some(ref fp) = filter.hardware_fingerprint {
                if e.hardware_fingerprint.as_deref() != Some(fp.as_str()) {
                    return false;
                }
            }
            if let Some(since) = filter.since_ms {
                if e.timestamp < since {
                    return false;
                }
            }
            if let Some(until) = filter.until_ms {
                if e.timestamp > until {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();
    filtered.sort_by_key(|a| std::cmp::Reverse(a.timestamp));
    if let Some(limit) = filter.limit.filter(|&l| l > 0) {
        filtered.truncate(limit);
    }
    filtered
}

pub fn query_metrics(data_dir: &Path, filter: &MetricFilter) -> Vec<InferenceMetric> {
    let _guard = METRICS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let entries = read_stored(data_dir).unwrap_or_default();
    filter_metrics(&entries, filter)
}

pub fn clear_metrics(data_dir: &Path) -> Result<(), MetricsError> {
    let _guard = METRICS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match fs::remove_file(metrics_file_path(data_dir)) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(MetricsError::Io(err)),
    }
}

pub fn compute_percentiles(values: &[f64]) -> Option<StatSummary> {
    let mut valid: Vec<f64> = values.iter().copied().filter(|n| n.is_finite()).collect();
    if valid.is_empty() {
        return None;
    }
    valid.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = valid.iter().sum();
    let mid = valid.len() / 2;
    let median = if valid.len().is_multiple_of(2) {
        (valid[mid - 1] + valid[mid]) / 2.0
    } else {
        valid[mid]
    };
    let p95_idx = ((valid.len() as f64) * 0.95).ceil().max(1.0) as usize - 1;
    let p95_idx = p95_idx.min(valid.len() - 1);
    Some(StatSummary {
        count: valid.len(),
        mean: round2(sum / valid.len() as f64),
        median: round2(median),
        p95: round2(valid[p95_idx]),
        min: round2(valid[0]),
        max: round2(valid[valid.len() - 1]),
    })
}

pub fn aggregate_metric_stats(entries: &[InferenceMetric]) -> MetricAggregate {
    let pick = |f: fn(&InferenceMetric) -> Option<f64>| -> Vec<f64> {
        entries
            .iter()
            .filter_map(f)
            .filter(|v| v.is_finite())
            .collect()
    };
    MetricAggregate {
        runs: entries.len(),
        ttft_ms: compute_percentiles(&pick(|e| e.ttft_ms)),
        prompt_tps: compute_percentiles(&pick(|e| e.prompt_tps)),
        gen_tps: compute_percentiles(&pick(|e| e.gen_tps)),
        load_ms: compute_percentiles(&pick(|e| e.load_ms)),
        peak_ram_mb: compute_percentiles(&pick(|e| e.peak_ram_mb)),
        peak_vram_mb: compute_percentiles(&pick(|e| e.peak_vram_mb)),
        context_utilization: compute_percentiles(&pick(|e| e.context_utilization)),
        cache_hit_rate: compute_percentiles(&pick(|e| e.cache_hit_rate)),
    }
}

pub fn summarize_by_model(entries: &[InferenceMetric]) -> Vec<ModelMetricSummary> {
    let mut groups: BTreeMap<String, Vec<InferenceMetric>> = BTreeMap::new();
    for e in entries {
        groups
            .entry(e.model_id.clone())
            .or_default()
            .push(e.clone());
    }
    let mut summaries = Vec::with_capacity(groups.len());
    for (model_id, list) in groups {
        let newest = list
            .iter()
            .max_by_key(|e| e.timestamp)
            .expect("non-empty group");
        let agg = aggregate_metric_stats(&list);
        summaries.push(ModelMetricSummary {
            model_id,
            model_name: newest.model_name.clone(),
            last_timestamp: newest.timestamp,
            runs: agg.runs,
            ttft_ms: agg.ttft_ms,
            prompt_tps: agg.prompt_tps,
            gen_tps: agg.gen_tps,
            load_ms: agg.load_ms,
            peak_ram_mb: agg.peak_ram_mb,
            peak_vram_mb: agg.peak_vram_mb,
            context_utilization: agg.context_utilization,
            cache_hit_rate: agg.cache_hit_rate,
        });
    }
    summaries.sort_by_key(|a| std::cmp::Reverse(a.last_timestamp));
    summaries
}

fn delta_pct(base: Option<f64>, next: Option<f64>) -> Option<f64> {
    let (b, n) = (base?, next?);
    if b == 0.0 {
        return None;
    }
    Some((((n - b) / b) * 1000.0).round() / 10.0)
}

fn delta_abs(base: Option<f64>, next: Option<f64>) -> Option<f64> {
    let (b, n) = (base?, next?);
    Some(round2(n - b))
}

pub fn compare_configs(
    entries: &[InferenceMetric],
    label_a: &str,
    filter_a: &MetricFilter,
    label_b: &str,
    filter_b: &MetricFilter,
) -> MetricComparison {
    let a = aggregate_metric_stats(&filter_metrics(entries, filter_a));
    let b = aggregate_metric_stats(&filter_metrics(entries, filter_b));
    let gen_tps_delta_pct = delta_pct(a.gen_tps.map(|s| s.median), b.gen_tps.map(|s| s.median));
    let prompt_tps_delta_pct = delta_pct(
        a.prompt_tps.map(|s| s.median),
        b.prompt_tps.map(|s| s.median),
    );
    let ttft_delta_ms = delta_abs(a.ttft_ms.map(|s| s.median), b.ttft_ms.map(|s| s.median));
    let load_ms_delta_ms = delta_abs(a.load_ms.map(|s| s.median), b.load_ms.map(|s| s.median));
    let peak_vram_delta_mb = delta_abs(
        a.peak_vram_mb.map(|s| s.median),
        b.peak_vram_mb.map(|s| s.median),
    );

    let mut parts = Vec::new();
    if let Some(d) = gen_tps_delta_pct {
        let sign = if d >= 0.0 { "+" } else { "" };
        parts.push(format!("{label_b} decode {sign}{d}% vs {label_a}"));
    }
    if let Some(d) = ttft_delta_ms {
        let sign = if d >= 0.0 { "+" } else { "" };
        parts.push(format!("TTFT {sign}{d} ms"));
    }
    if let Some(d) = peak_vram_delta_mb {
        let sign = if d >= 0.0 { "+" } else { "" };
        parts.push(format!("VRAM {sign}{d} MiB"));
    }
    let summary = if parts.is_empty() {
        "Insufficient overlapping metrics to compare.".to_string()
    } else {
        parts.join(" · ")
    };

    MetricComparison {
        label_a: label_a.to_string(),
        label_b: label_b.to_string(),
        a,
        b,
        gen_tps_delta_pct,
        prompt_tps_delta_pct,
        ttft_delta_ms,
        load_ms_delta_ms,
        peak_vram_delta_mb,
        summary,
    }
}

fn escape_csv_cell(raw: &str) -> String {
    let neutralized = if raw
        .chars()
        .next()
        .is_some_and(|c| matches!(c, '=' | '+' | '-' | '@' | '\t' | '\r'))
    {
        format!("'{raw}")
    } else {
        raw.to_string()
    };
    if neutralized.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", neutralized.replace('"', "\"\""))
    } else {
        neutralized
    }
}

fn format_opt_num(v: Option<f64>) -> String {
    match v {
        Some(n) if n.fract() == 0.0 => format!("{}", n as i64),
        Some(n) => format!("{n}"),
        None => String::new(),
    }
}

fn format_opt_mode(m: Option<OptimizationMode>) -> &'static str {
    match m {
        Some(OptimizationMode::Performance) => "performance",
        Some(OptimizationMode::Balanced) => "balanced",
        Some(OptimizationMode::LowMemory) => "low-memory",
        Some(OptimizationMode::BatterySaver) => "battery-saver",
        None => "",
    }
}

pub fn export_metrics(
    data_dir: &Path,
    format: ExportFormat,
    filter: &MetricFilter,
) -> Result<String, MetricsError> {
    let entries = query_metrics(data_dir, filter);
    match format {
        ExportFormat::Json => {
            let payload = serde_json::json!({
                "schema": METRICS_SCHEMA_VERSION,
                "count": entries.len(),
                "entries": entries,
            });
            Ok(serde_json::to_string_pretty(&payload)?)
        }
        ExportFormat::Csv => {
            const HEADER: &str = "timestamp,modelId,modelName,quant,optimizationMode,contextSize,gpuLayers,kvCache,backend,ttftMs,promptTps,genTps,loadMs,peakRamMb,peakVramMb,contextUtilization,cacheHitRate,promptTokens,tokensGenerated,hardwareFingerprint";
            let mut lines = Vec::with_capacity(entries.len() + 1);
            lines.push(HEADER.to_string());
            for e in &entries {
                let cells = [
                    e.timestamp.to_string(),
                    e.model_id.clone(),
                    e.model_name.clone(),
                    e.quant.clone().unwrap_or_default(),
                    format_opt_mode(e.optimization_mode).to_string(),
                    e.context_size.to_string(),
                    format_opt_num(e.gpu_layers),
                    e.kv_cache.clone().unwrap_or_default(),
                    e.backend.clone().unwrap_or_default(),
                    format_opt_num(e.ttft_ms),
                    format_opt_num(e.prompt_tps),
                    format_opt_num(e.gen_tps),
                    format_opt_num(e.load_ms),
                    format_opt_num(e.peak_ram_mb),
                    format_opt_num(e.peak_vram_mb),
                    format_opt_num(e.context_utilization),
                    format_opt_num(e.cache_hit_rate),
                    format_opt_num(e.prompt_tokens),
                    format_opt_num(e.tokens_generated),
                    e.hardware_fingerprint.clone().unwrap_or_default(),
                ];
                let row = cells
                    .iter()
                    .map(|c| escape_csv_cell(c))
                    .collect::<Vec<_>>()
                    .join(",");
                lines.push(row);
            }
            Ok(lines.join("\n"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::next_entropy_bytes;
    use crate::util::hex_encode;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(prefix: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "{prefix}-{}",
                &hex_encode(&next_entropy_bytes())[..12]
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn retention_cap_stats_compare_csv_injection_and_corrupt_recovery() {
        let dir = TempDir::new("locode-metrics");
        let metrics_dir = dir.path().join("metrics");
        fs::create_dir_all(&metrics_dir).expect("mkdir");
        fs::write(metrics_dir.join("history.json"), "{broken json").expect("write corrupt");
        assert!(query_metrics(dir.path(), &MetricFilter::default()).is_empty());
        assert!(record_metric(
            dir.path(),
            InferenceMetricInput {
                model_id: "spark".to_string(),
                model_name: "Spark".to_string(),
                context_size: 4096,
                ..Default::default()
            },
            4,
        )
        .is_err());
        assert_eq!(
            fs::read_to_string(metrics_dir.join("history.json")).expect("read corrupt"),
            "{broken json"
        );
        clear_metrics(dir.path()).expect("explicit clear");

        let base_ts = 1_700_000_000_000u64;
        for i in 0..5u64 {
            let is_spark = i < 3;
            record_metric(
                dir.path(),
                InferenceMetricInput {
                    model_id: if is_spark { "spark" } else { "lfm" }.to_string(),
                    model_name: if is_spark { "=Spark Evil" } else { "LFM3 1.7B" }.to_string(),
                    optimization_mode: Some(if i % 2 == 0 {
                        OptimizationMode::Performance
                    } else {
                        OptimizationMode::LowMemory
                    }),
                    context_size: 16384,
                    ttft_ms: Some(if is_spark {
                        200.0 + (i as f64) * 50.0
                    } else {
                        120.0
                    }),
                    prompt_tps: Some(if is_spark {
                        400.0 + (i as f64) * 20.0
                    } else {
                        750.0
                    }),
                    gen_tps: Some(if is_spark {
                        28.0 + (i as f64) * 2.0
                    } else {
                        f64::NAN
                    }),
                    load_ms: Some(3000.0 + (i as f64) * 100.0),
                    peak_vram_mb: Some(if i % 2 == 0 { 5200.0 } else { 4100.0 }),
                    context_utilization: Some(0.42),
                    cache_hit_rate: Some(0.78),
                    timestamp: Some(base_ts + i * 1000),
                    ..Default::default()
                },
                4,
            )
            .expect("record");
        }

        let all = query_metrics(dir.path(), &MetricFilter::default());
        assert_eq!(all.len(), 4);
        assert_eq!(all[0].timestamp, base_ts + 4000);

        let perf_only = query_metrics(
            dir.path(),
            &MetricFilter {
                optimization_mode: Some(OptimizationMode::Performance),
                ..Default::default()
            },
        );
        assert_eq!(perf_only.len(), 2);

        let stats = compute_percentiles(&[10.0, 20.0, 30.0, 40.0, 100.0]).expect("stats");
        assert_eq!(
            stats,
            StatSummary {
                count: 5,
                mean: 40.0,
                median: 30.0,
                p95: 100.0,
                min: 10.0,
                max: 100.0,
            }
        );
        assert!(compute_percentiles(&[]).is_none());

        let agg = aggregate_metric_stats(&all);
        assert_eq!(agg.runs, 4);
        assert_eq!(agg.gen_tps.map(|s| s.count), Some(2));

        let by_model = summarize_by_model(&all);
        assert_eq!(by_model.len(), 2);
        assert_eq!(by_model[0].model_id, "lfm");

        let cmp = compare_configs(
            &all,
            "performance",
            &MetricFilter {
                optimization_mode: Some(OptimizationMode::Performance),
                ..Default::default()
            },
            "low-memory",
            &MetricFilter {
                optimization_mode: Some(OptimizationMode::LowMemory),
                ..Default::default()
            },
        );
        assert_eq!(cmp.peak_vram_delta_mb, Some(-1100.0));
        assert!(cmp.summary.contains("VRAM -1100 MiB"));

        let json_out = export_metrics(dir.path(), ExportFormat::Json, &MetricFilter::default())
            .expect("json export");
        let parsed: serde_json::Value = serde_json::from_str(&json_out).expect("parse json");
        assert_eq!(parsed["count"], 4);

        let csv_out = export_metrics(dir.path(), ExportFormat::Csv, &MetricFilter::default())
            .expect("csv export");
        assert!(csv_out.contains("'=Spark Evil"));

        clear_metrics(dir.path()).expect("clear");
        assert!(query_metrics(dir.path(), &MetricFilter::default()).is_empty());
    }

    #[test]
    fn record_metric_refuses_to_overwrite_corrupt_store() {
        let dir = TempDir::new("locode-metrics-corrupt");
        let path = metrics_file_path(dir.path());
        fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        fs::write(&path, "{not valid json").expect("write corrupt");

        let res = record_metric(
            dir.path(),
            InferenceMetricInput {
                model_id: "m".to_string(),
                model_name: "M".to_string(),
                context_size: 4096,
                ..Default::default()
            },
            DEFAULT_MAX_METRICS,
        );
        assert!(res.is_err());
        assert_eq!(fs::read_to_string(&path).expect("read"), "{not valid json");
    }
}

//! Faithful port of `desktop/diagnostics.ts`: privacy-redacted diagnostic report
//! generation and JSON + Markdown bundle export.
//!
//! Secret redaction is dependency-injected via `redact: &dyn Fn(&str) -> String`
//! so callers wire `locode_core::secret_redactor` with zero duplicated regexes.

use crate::desktop_store::memory::{MemoryEstimate, OptimizationMode};
use crate::desktop_store::metrics::{summarize_by_model, InferenceMetric, ModelMetricSummary};
use crate::memory::{home_dir, now_iso_utc, truncate_chars};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const SAFE_ENV_KEYS: [&str; 5] = ["NODE_ENV", "TERM", "LANG", "PROCESSOR_ARCHITECTURE", "OS"];
const MAX_LOG_LINES_DEFAULT: usize = 200;
const MAX_LINE_CHARS: usize = 400;
const MAX_NOTES_CHARS: usize = 2000;
const MAX_REDACT_DEPTH: usize = 8;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticHardware {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub available_ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub free_vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_unified_memory: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticActiveModel {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_gpu_layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_mode: Option<OptimizationMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restored_from_last_good: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_attempts: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_estimate: Option<MemoryEstimate>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RedactedActiveModel {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_gpu_layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_mode: Option<OptimizationMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restored_from_last_good: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_attempts: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_estimate: Option<MemoryEstimate>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticSystemInfo {
    pub platform: String,
    pub release: String,
    pub arch: String,
    pub runtime_version: String,
    pub cpu_model: String,
    pub cpu_threads: usize,
    pub total_ram_mb: u64,
    pub free_ram_mb: u64,
}

#[derive(Debug, Clone, Default)]
pub struct DiagnosticInput {
    pub app_version: Option<String>,
    pub system: Option<DiagnosticSystemInfo>,
    pub hardware: Option<DiagnosticHardware>,
    pub active_model: Option<DiagnosticActiveModel>,
    pub metrics: Vec<InferenceMetric>,
    pub logs: Vec<String>,
    pub extra_notes: Option<String>,
    pub max_log_lines: Option<usize>,
    pub home_override: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticReport {
    pub generated_at: String,
    pub redaction_applied: bool,
    pub app_version: String,
    pub system: DiagnosticSystemInfo,
    pub hardware: DiagnosticHardware,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_model: Option<RedactedActiveModel>,
    pub metrics_summary: Vec<ModelMetricSummary>,
    pub env_summary: BTreeMap<String, String>,
    pub logs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticBundle {
    pub report: DiagnosticReport,
    pub json: String,
    pub markdown: String,
}

pub fn extract_file_name(file_path: &str) -> String {
    let normalized = file_path.replace('\\', "/");
    normalized
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string()
}

fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let h_low = haystack.to_lowercase();
    let n_low = needle.to_lowercase();
    if h_low.len() != haystack.len() || n_low.len() != needle.len() {
        return haystack.replace(needle, replacement);
    }
    let mut out = String::with_capacity(haystack.len());
    let mut pos = 0;
    while let Some(rel) = h_low[pos..].find(&n_low) {
        let start = pos + rel;
        out.push_str(&haystack[pos..start]);
        out.push_str(replacement);
        pos = start + needle.len();
    }
    out.push_str(&haystack[pos..]);
    out
}

fn is_path_terminator(c: char) -> bool {
    c == '\\' || c == '/' || c.is_whitespace() || c == '\'' || c == '"'
}

fn replace_windows_user_segments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 9 <= bytes.len()
            && bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && (bytes[i + 2] == b'\\' || bytes[i + 2] == b'/')
            && input[i + 3..i + 8].eq_ignore_ascii_case("Users")
            && (bytes[i + 8] == b'\\' || bytes[i + 8] == b'/')
        {
            out.push_str(&input[i..i + 9]);
            out.push_str("<user>");
            i += 9;
            while i < bytes.len() {
                let Some(ch) = input[i..].chars().next() else {
                    break;
                };
                if is_path_terminator(ch) {
                    break;
                }
                i += ch.len_utf8();
            }
            continue;
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn replace_posix_user_segments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while !rest.is_empty() {
        let next_users = rest.find("/Users/");
        let next_home = rest.find("/home/");
        let chosen = match (next_users, next_home) {
            (Some(u), Some(h)) => {
                if u <= h {
                    Some((u, "/Users/"))
                } else {
                    Some((h, "/home/"))
                }
            }
            (Some(u), None) => Some((u, "/Users/")),
            (None, Some(h)) => Some((h, "/home/")),
            (None, None) => None,
        };
        let Some((idx, prefix)) = chosen else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..idx + prefix.len()]);
        out.push_str("<user>");
        let after = &rest[idx + prefix.len()..];
        let skip = after
            .char_indices()
            .find(|&(_, c)| c == '/' || c.is_whitespace() || c == '\'' || c == '"')
            .map(|(p, _)| p)
            .unwrap_or(after.len());
        rest = &after[skip..];
    }
    out
}

pub fn sanitize_diagnostic_path(raw: &str, home: Option<&str>) -> String {
    let mut out = raw.to_string();
    if let Some(h) = home.filter(|s| s.len() > 2) {
        let home_posix = h.replace('\\', "/");
        let home_win = h.replace('/', "\\");
        out = replace_ascii_case_insensitive(&out, &home_posix, "~");
        out = replace_ascii_case_insensitive(&out, &home_win, "~");
    }
    out = replace_windows_user_segments(&out);
    out = replace_posix_user_segments(&out);
    out
}

pub fn redact_diagnostic_text(
    raw: &str,
    home: Option<&str>,
    redact: &dyn Fn(&str) -> String,
) -> String {
    let secrets_scrubbed = redact(raw);
    sanitize_diagnostic_path(&secrets_scrubbed, home)
}

fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "api_key"
            | "api-key"
            | "apikey"
            | "access_token"
            | "access-token"
            | "accesstoken"
            | "auth_token"
            | "auth-token"
            | "authtoken"
            | "token"
            | "secret"
            | "password"
            | "authorization"
            | "cookie"
            | "credential"
    )
}

pub fn redact_diagnostic_value(
    value: &serde_json::Value,
    depth: usize,
    home: Option<&str>,
    redact: &dyn Fn(&str) -> String,
) -> serde_json::Value {
    if depth > MAX_REDACT_DEPTH {
        return value.clone();
    }
    match value {
        serde_json::Value::String(s) => {
            serde_json::Value::String(redact_diagnostic_text(s, home, redact))
        }
        serde_json::Value::Array(items) => serde_json::Value::Array(
            items
                .iter()
                .map(|item| redact_diagnostic_value(item, depth + 1, home, redact))
                .collect(),
        ),
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                if is_sensitive_key(k) {
                    out.insert(
                        k.clone(),
                        serde_json::Value::String("[REDACTED]".to_string()),
                    );
                } else {
                    out.insert(
                        k.clone(),
                        redact_diagnostic_value(v, depth + 1, home, redact),
                    );
                }
            }
            serde_json::Value::Object(out)
        }
        _ => value.clone(),
    }
}

fn redact_typed<T: Serialize + for<'de> Deserialize<'de> + Clone>(
    value: &T,
    home: Option<&str>,
    redact: &dyn Fn(&str) -> String,
) -> T {
    match serde_json::to_value(value) {
        Ok(v) => {
            let redacted = redact_diagnostic_value(&v, 0, home, redact);
            serde_json::from_value(redacted).unwrap_or_else(|_| value.clone())
        }
        Err(_) => value.clone(),
    }
}

fn safe_env_summary(
    home: Option<&str>,
    redact: &dyn Fn(&str) -> String,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for key in SAFE_ENV_KEYS {
        if let Ok(val) = std::env::var(key) {
            if !val.is_empty() {
                out.insert(key.to_string(), redact_diagnostic_text(&val, home, redact));
            }
        }
    }
    out
}

fn default_system_info() -> DiagnosticSystemInfo {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    DiagnosticSystemInfo {
        platform: std::env::consts::OS.to_string(),
        release: String::new(),
        arch: std::env::consts::ARCH.to_string(),
        runtime_version: format!("locode-core/{}", crate::LOCODE_VERSION),
        cpu_model: "unknown".to_string(),
        cpu_threads: threads,
        total_ram_mb: 0,
        free_ram_mb: 0,
    }
}

pub fn build_diagnostic_report(
    input: &DiagnosticInput,
    redact: &dyn Fn(&str) -> String,
) -> DiagnosticReport {
    let detected_home = home_dir().map(|p| p.to_string_lossy().into_owned());
    let home = input.home_override.as_deref().or(detected_home.as_deref());

    let max_log_lines = input.max_log_lines.unwrap_or(MAX_LOG_LINES_DEFAULT);
    let tail_start = input.logs.len().saturating_sub(max_log_lines);
    let logs = if max_log_lines == 0 {
        Vec::new()
    } else {
        input.logs[tail_start..]
            .iter()
            .map(|line| truncate_chars(&redact_diagnostic_text(line, home, redact), MAX_LINE_CHARS))
            .collect()
    };

    let active_model = input.active_model.as_ref().map(|m| RedactedActiveModel {
        name: m
            .name
            .as_deref()
            .map(|n| redact_diagnostic_text(n, home, redact)),
        file_name: m.path.as_deref().map(extract_file_name),
        backend: m.backend.clone(),
        context: m.context,
        kv_cache: m.kv_cache.clone(),
        n_gpu_layers: m.n_gpu_layers,
        batch_size: m.batch_size,
        ubatch_size: m.ubatch_size,
        threads: m.threads,
        flash_attn: m.flash_attn,
        optimization_mode: m.optimization_mode,
        vision: m.vision,
        restored_from_last_good: m.restored_from_last_good,
        recovery_attempts: m.recovery_attempts,
        memory_estimate: m
            .memory_estimate
            .as_ref()
            .map(|e| redact_typed(e, home, redact)),
    });

    let hardware = input
        .hardware
        .as_ref()
        .map(|h| redact_typed(h, home, redact))
        .unwrap_or_default();

    let metrics_summary = if input.metrics.is_empty() {
        Vec::new()
    } else {
        summarize_by_model(&input.metrics)
    };

    let notes = input
        .extra_notes
        .as_deref()
        .map(|n| truncate_chars(&redact_diagnostic_text(n, home, redact), MAX_NOTES_CHARS));

    DiagnosticReport {
        generated_at: now_iso_utc(),
        redaction_applied: true,
        app_version: input
            .app_version
            .clone()
            .unwrap_or_else(|| "unknown".to_string()),
        system: input.system.clone().unwrap_or_else(default_system_info),
        hardware,
        active_model,
        metrics_summary,
        env_summary: safe_env_summary(home, redact),
        logs,
        notes,
    }
}

pub fn format_diagnostic_markdown(report: &DiagnosticReport) -> String {
    let mut lines = vec![
        "## Locode Diagnostic Report".to_string(),
        String::new(),
        format!("- **Generated**: {}", report.generated_at),
        format!("- **Version**: {}", report.app_version),
        format!(
            "- **OS**: {} {} ({})",
            report.system.platform, report.system.release, report.system.arch
        ),
        format!("- **Runtime**: {}", report.system.runtime_version),
        format!(
            "- **CPU**: {} ({} threads)",
            report.system.cpu_model, report.system.cpu_threads
        ),
        format!(
            "- **RAM**: {} / {} MiB free",
            report.system.free_ram_mb, report.system.total_ram_mb
        ),
    ];

    if let Some(ref gpu) = report.hardware.gpu {
        let vram = match report.hardware.vram_mb {
            Some(total) => {
                let free = report
                    .hardware
                    .free_vram_mb
                    .map(|f| format!("{f}"))
                    .unwrap_or_else(|| "?".to_string());
                format!(" ({free} / {total} MiB free)")
            }
            None => String::new(),
        };
        lines.push(format!("- **GPU**: {gpu}{vram}"));
    }
    if let Some(ref fp) = report.hardware.fingerprint {
        lines.push(format!("- **Hardware fingerprint**: `{fp}`"));
    }

    if let Some(ref m) = report.active_model {
        lines.push(String::new());
        lines.push("### Active Model".to_string());
        lines.push(String::new());
        lines.push(format!(
            "- **Model**: {}",
            m.name
                .as_deref()
                .or(m.file_name.as_deref())
                .unwrap_or("unknown")
        ));
        let layers = m
            .n_gpu_layers
            .map(|l| l.to_string())
            .unwrap_or_else(|| "auto".to_string());
        let mode = m
            .optimization_mode
            .map(|om| match om {
                OptimizationMode::Performance => "performance",
                OptimizationMode::Balanced => "balanced",
                OptimizationMode::LowMemory => "low-memory",
                OptimizationMode::BatterySaver => "battery-saver",
            })
            .unwrap_or("balanced");
        lines.push(format!(
            "- **Backend**: {} · **Layers**: {layers} · **Mode**: {mode}",
            m.backend.as_deref().unwrap_or("unknown")
        ));
        let ctx = m
            .context
            .map(|c| c.to_string())
            .unwrap_or_else(|| "unknown".to_string());
        let fa = m
            .flash_attn
            .map(|b| if b { "true" } else { "false" })
            .unwrap_or("auto");
        lines.push(format!(
            "- **Context**: {ctx} · **KV**: {} · **Flash Attn**: {fa}",
            m.kv_cache.as_deref().unwrap_or("f16")
        ));
        if m.batch_size.is_some() || m.ubatch_size.is_some() {
            let b = m
                .batch_size
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string());
            let ub = m
                .ubatch_size
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string());
            lines.push(format!("- **Batch**: {b} / ubatch {ub}"));
        }
        if let Some(ref est) = m.memory_estimate {
            let risk = match est.risk {
                crate::desktop_store::memory::MemoryRisk::Comfortable => "comfortable",
                crate::desktop_store::memory::MemoryRisk::Tight => "tight",
                crate::desktop_store::memory::MemoryRisk::High => "high",
                crate::desktop_store::memory::MemoryRisk::Oom => "oom",
            };
            lines.push(format!(
                "- **Memory Estimate**: risk={risk}, total={} MiB, GPU={} MiB",
                est.total_required_mb.round(),
                est.gpu_required_mb.round()
            ));
        }
    }

    if !report.metrics_summary.is_empty() {
        lines.push(String::new());
        lines.push("### Recent Performance".to_string());
        lines.push(String::new());
        lines.push(
            "| Model | Runs | Gen tok/s (med) | Prompt tok/s (med) | TTFT ms (med) |".to_string(),
        );
        lines.push("|---|---:|---:|---:|---:|".to_string());
        for s in &report.metrics_summary {
            let fmt = |v: Option<f64>| v.map(|n| format!("{n}")).unwrap_or_else(|| "-".to_string());
            lines.push(format!(
                "| {} | {} | {} | {} | {} |",
                s.model_name.replace('|', "\\|"),
                s.runs,
                fmt(s.gen_tps.map(|x| x.median)),
                fmt(s.prompt_tps.map(|x| x.median)),
                fmt(s.ttft_ms.map(|x| x.median)),
            ));
        }
    }

    if let Some(ref notes) = report.notes {
        lines.push(String::new());
        lines.push("### Notes".to_string());
        lines.push(String::new());
        lines.push(notes.clone());
    }

    if !report.logs.is_empty() {
        lines.push(String::new());
        lines.push("### Redacted Logs".to_string());
        lines.push(String::new());
        lines.push("```text".to_string());
        lines.extend(report.logs.iter().cloned());
        lines.push("```".to_string());
    }

    lines.join("\n")
}

pub fn export_diagnostic_bundle(
    input: &DiagnosticInput,
    redact: &dyn Fn(&str) -> String,
) -> Result<DiagnosticBundle, serde_json::Error> {
    let report = build_diagnostic_report(input, redact);
    let json = serde_json::to_string_pretty(&report)?;
    let markdown = format_diagnostic_markdown(&report);
    Ok(DiagnosticBundle {
        report,
        json,
        markdown,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_redactor(input: &str) -> String {
        input.replace("sk-1234567890abcdefghij", "[REDACTED_KEY]")
    }

    #[test]
    fn sanitizes_paths_and_injects_redactor() {
        assert_eq!(
            sanitize_diagnostic_path("/Users/bob/project/a.ts", Some("/Users/bob")),
            "~/project/a.ts"
        );
        assert_eq!(
            sanitize_diagnostic_path(r"C:\Users\alice\models\m.gguf", Some(r"C:\Users\alice")),
            r"~\models\m.gguf"
        );
        assert_eq!(
            sanitize_diagnostic_path(r"D:\Users/carol\models\m.gguf", None),
            r"D:\Users/<user>\models\m.gguf"
        );
        assert_eq!(
            sanitize_diagnostic_path(r"D:\Users\carol\models\m.gguf", None),
            r"D:\Users\<user>\models\m.gguf"
        );
        assert_eq!(
            redact_diagnostic_text(
                "key=sk-1234567890abcdefghij path=/home/alice/repo",
                Some("/home/alice"),
                &test_redactor
            ),
            "key=[REDACTED_KEY] path=~/repo"
        );
    }

    #[test]
    fn redacts_sensitive_object_keys_recursively() {
        let obj = serde_json::json!({
            "apiKey": "raw123",
            "nested": {
                "password": "pw",
                "ok": "keep sk-1234567890abcdefghij"
            }
        });
        let redacted = redact_diagnostic_value(&obj, 0, None, &test_redactor);
        assert_eq!(
            redacted,
            serde_json::json!({
                "apiKey": "[REDACTED]",
                "nested": {
                    "password": "[REDACTED]",
                    "ok": "keep [REDACTED_KEY]"
                }
            })
        );
    }

    #[test]
    fn build_and_export_bundle_caps_logs_strips_path_and_formats_markdown() {
        let logs: Vec<String> = (0..250)
            .map(|i| format!("log line {i} sk-1234567890abcdefghij"))
            .collect();
        let input = DiagnosticInput {
            app_version: Some("0.5.0".to_string()),
            home_override: Some(r"C:\Users\alice".to_string()),
            hardware: Some(DiagnosticHardware {
                gpu: Some("RTX 4050".to_string()),
                vram_mb: Some(6144.0),
                free_vram_mb: Some(5500.0),
                fingerprint: Some("abc123".to_string()),
                ..Default::default()
            }),
            active_model: Some(DiagnosticActiveModel {
                name: Some("Spark X2.6 4B".to_string()),
                path: Some(r"C:\Users\alice\models\Spark-X2.6-4B-Q4_K_M.gguf".to_string()),
                backend: Some("Vulkan0".to_string()),
                context: Some(16384),
                kv_cache: Some("q8_0".to_string()),
                n_gpu_layers: Some(32),
                optimization_mode: Some(OptimizationMode::Balanced),
                ..Default::default()
            }),
            metrics: vec![InferenceMetric {
                id: "1".to_string(),
                timestamp: 1_700_000_000_000,
                model_id: "spark".to_string(),
                model_name: "Spark X2.6 4B".to_string(),
                quant: None,
                optimization_mode: None,
                context_size: 16384,
                gpu_layers: None,
                kv_cache: None,
                backend: None,
                ttft_ms: Some(180.0),
                prompt_tps: Some(650.0),
                gen_tps: Some(42.0),
                load_ms: None,
                peak_ram_mb: None,
                peak_vram_mb: None,
                context_utilization: None,
                cache_hit_rate: None,
                tokens_generated: None,
                prompt_tokens: None,
                hardware_fingerprint: None,
            }],
            logs,
            max_log_lines: Some(5),
            ..Default::default()
        };

        let bundle = export_diagnostic_bundle(&input, &test_redactor).expect("bundle");
        assert!(bundle.report.redaction_applied);
        assert_eq!(
            bundle
                .report
                .active_model
                .as_ref()
                .and_then(|m| m.file_name.as_deref()),
            Some("Spark-X2.6-4B-Q4_K_M.gguf")
        );
        assert!(!bundle.json.contains(r"C:\Users\alice"));
        assert!(!bundle.json.contains("sk-1234567890abcdefghij"));
        assert_eq!(bundle.report.logs.len(), 5);
        assert!(bundle.markdown.contains("## Locode Diagnostic Report"));
        assert!(bundle.markdown.contains("Spark X2.6 4B"));
        assert!(bundle.markdown.contains("[REDACTED_KEY]"));

        // Verify mixed slashes in extract_file_name
        assert_eq!(
            extract_file_name(r"D:\Users/carol\models\model.gguf"),
            "model.gguf"
        );
    }
}

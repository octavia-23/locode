//! Faithful port of `desktop/calibration.ts`: hardware fingerprinting,
//! Last-Known-Good (LKG) working-config atomic persistence, stale pruning,
//! speed-timing math, and isolated cache lookup.

use crate::desktop_store::memory::{FlashAttnMode, OffloadStrategy, OptimizationMode};
use crate::journal::sha256_hex;
use crate::memory::{now_millis, write_file_atomic};
use crate::runtime::catalog::KvType;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};
use thiserror::Error;

pub const MAX_CACHE_AGE_MS: u64 = 30 * 86_400_000;
pub const WORKING_CONFIG_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum CalibrationError {
    #[error("No usable timings reported by this engine.")]
    InvalidTimings,
    #[error("Benchmark payload invalid: {0}")]
    InvalidPayload(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareDeviceIdentity {
    pub id: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_mb: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareFingerprintInput {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_ram_mb: Option<u64>,
    #[serde(default)]
    pub devices: Vec<HardwareDeviceIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TuneResult {
    pub prefill: u64,
    pub decode: f64,
    pub fast: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Profile {
    pub prefill: u64,
    pub decode: f64,
    pub fast: bool,
    pub tested: u64,
    pub device: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LazyMode {
    On,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoadMode {
    Mmap,
    Auto,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkingConfig {
    pub model_path: String,
    pub model_size: u64,
    pub model_mtime_ms: u64,
    pub engine_key: String,
    pub hardware_fingerprint: String,
    pub backend: String,
    pub n_gpu_layers: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_moe_layers: Option<usize>,
    pub context: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<KvType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<KvType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn_mode: Option<FlashAttnMode>,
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
    pub server_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strategy: Option<OffloadStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_mode: Option<OptimizationMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_kv: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degraded: Option<bool>,
    pub verified_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_load_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedWorkingConfig {
    schema: u32,
    #[serde(flatten)]
    config: WorkingConfig,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedWorkingConfig<'a> {
    pub model_size: u64,
    pub model_mtime_ms: u64,
    pub engine_key: &'a str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrateModelInput<'a> {
    pub path: &'a Path,
    pub name: &'a str,
    pub context: usize,
    pub backend: &'a str,
    pub kv_cache: &'a str,
    pub trial_speed: Option<(f64, f64)>,
    pub n_gpu_layers: Option<usize>,
    pub cpu_moe_layers: Option<usize>,
    pub batch_size: Option<usize>,
    pub ubatch_size: Option<usize>,
    pub engine_key: &'a str,
}

/// Computes a stable 32-hex-char hardware fingerprint deliberately excluding
/// free/available memory so normal OS activity never invalidates benchmarks.
pub fn compute_hardware_fingerprint(input: &HardwareFingerprintInput) -> String {
    let cpu_model = input
        .cpu_model
        .as_deref()
        .unwrap_or("unknown")
        .trim()
        .to_string();
    let cpu_threads = input.cpu_threads.unwrap_or(1);
    let total_ram_mb = input.total_ram_mb.unwrap_or(0);
    let mut devices: Vec<serde_json::Value> = {
        let mut sorted: Vec<_> = input
            .devices
            .iter()
            .map(|d| {
                (
                    d.id.clone(),
                    d.name.trim().to_string(),
                    d.total_mb.unwrap_or(0),
                )
            })
            .collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        sorted
            .into_iter()
            .map(|(id, name, total_mb)| {
                serde_json::json!({
                    "id": id,
                    "name": name,
                    "totalMb": total_mb,
                })
            })
            .collect()
    };
    let payload = serde_json::json!([
        1,
        cpu_model,
        cpu_threads,
        total_ram_mb,
        std::mem::take(&mut devices),
        input.driver_version.as_deref().unwrap_or(""),
    ]);
    sha256_hex(payload.to_string().as_bytes())[..32].to_string()
}

fn normalize_path_key(model_path: &str) -> String {
    let sep = if model_path.contains('\\') { '\\' } else { '/' };
    let replaced = model_path.replace(['\\', '/'], &sep.to_string());
    let path = Path::new(&replaced);
    let mut parts: Vec<String> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if let Some(last) = parts.last() {
                    if last != ".." {
                        parts.pop();
                        continue;
                    }
                }
                parts.push("..".to_string());
            }
            other => parts.push(other.as_os_str().to_string_lossy().into_owned()),
        }
    }
    if parts.is_empty() {
        replaced
    } else {
        parts.join(&sep.to_string())
    }
}

pub fn working_config_key(model_path: &str) -> String {
    sha256_hex(normalize_path_key(model_path).as_bytes())[..32].to_string()
}

fn working_config_path(data_dir: &Path, model_path: &str) -> PathBuf {
    data_dir
        .join("calibration")
        .join("working")
        .join(format!("{}.json", working_config_key(model_path)))
}

pub fn save_working_config(
    data_dir: &Path,
    config: &WorkingConfig,
) -> Result<PathBuf, CalibrationError> {
    let file = working_config_path(data_dir, &config.model_path);
    if let Some(parent) = file.parent() {
        fs::create_dir_all(parent)?;
    }
    let persisted = PersistedWorkingConfig {
        schema: WORKING_CONFIG_SCHEMA_VERSION,
        config: config.clone(),
    };
    let json = serde_json::to_string_pretty(&persisted)?;
    write_file_atomic(&file, json.as_bytes(), false)?;
    Ok(file)
}

pub fn load_working_config(
    data_dir: &Path,
    model_path: &str,
    current_fingerprint: &str,
    expected: ExpectedWorkingConfig<'_>,
) -> Option<WorkingConfig> {
    load_working_config_at(
        data_dir,
        model_path,
        current_fingerprint,
        expected,
        now_millis(),
    )
}

pub fn load_working_config_at(
    data_dir: &Path,
    model_path: &str,
    current_fingerprint: &str,
    expected: ExpectedWorkingConfig<'_>,
    now_ms: u64,
) -> Option<WorkingConfig> {
    let file = working_config_path(data_dir, model_path);
    let text = fs::read_to_string(&file).ok()?;
    let parsed: PersistedWorkingConfig = serde_json::from_str(&text).ok()?;
    if parsed.schema != WORKING_CONFIG_SCHEMA_VERSION {
        return None;
    }
    let cfg = parsed.config;
    let expired = now_ms.saturating_sub(cfg.verified_at) > MAX_CACHE_AGE_MS;
    let stale = cfg.hardware_fingerprint != current_fingerprint
        || cfg.model_size != expected.model_size
        || cfg.model_mtime_ms != expected.model_mtime_ms
        || cfg.engine_key != expected.engine_key
        || expired;
    if stale {
        let _ = fs::remove_file(&file);
        return None;
    }
    Some(cfg)
}

pub fn clear_working_config(data_dir: &Path, model_path: &str) {
    let _ = fs::remove_file(working_config_path(data_dir, model_path));
}

pub fn prune_stale_calibrations(data_dir: &Path, current_fingerprint: &str) -> usize {
    prune_stale_calibrations_at(data_dir, current_fingerprint, now_millis())
}

pub fn prune_stale_calibrations_at(
    data_dir: &Path,
    current_fingerprint: &str,
    now_ms: u64,
) -> usize {
    let mut removed = 0usize;
    let cal_dir = data_dir.join("calibration");
    if let Ok(entries) = fs::read_dir(&cal_dir) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let file = entry.path();
            if file.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let parsed: Option<Profile> = fs::read_to_string(&file)
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok());
            let expired = match parsed {
                None => true,
                Some(p) => {
                    now_ms.saturating_sub(p.tested) >= MAX_CACHE_AGE_MS
                        || p.hardware_fingerprint
                            .as_deref()
                            .is_some_and(|fp| fp != current_fingerprint)
                }
            };
            if expired && fs::remove_file(&file).is_ok() {
                removed += 1;
            }
        }
    }
    let working_dir = cal_dir.join("working");
    if let Ok(entries) = fs::read_dir(&working_dir) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let file = entry.path();
            if file.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let parsed: Option<PersistedWorkingConfig> = fs::read_to_string(&file)
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok());
            let expired = match parsed {
                None => true,
                Some(p) => {
                    p.config.hardware_fingerprint != current_fingerprint
                        || now_ms.saturating_sub(p.config.verified_at) >= MAX_CACHE_AGE_MS
                }
            };
            if expired && fs::remove_file(&file).is_ok() {
                removed += 1;
            }
        }
    }
    removed
}

pub fn tune(prefill: f64, decode: f64) -> Result<TuneResult, CalibrationError> {
    if !prefill.is_finite() || prefill <= 0.0 || !decode.is_finite() || decode <= 0.0 {
        return Err(CalibrationError::InvalidTimings);
    }
    Ok(TuneResult {
        prefill: prefill.round() as u64,
        decode: (decode * 10.0).round() / 10.0,
        fast: prefill < 400.0 || decode < 18.0,
    })
}

pub fn parse_completion_timings(json_body: &str) -> Result<TuneResult, CalibrationError> {
    let val: serde_json::Value = serde_json::from_str(json_body)?;
    let timings = val
        .get("timings")
        .ok_or_else(|| CalibrationError::InvalidPayload("missing timings object".to_string()))?;
    let prefill = timings
        .get("prompt_per_second")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let decode = timings
        .get("predicted_per_second")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    tune(prefill, decode)
}

fn file_mtime_ms(path: &Path) -> Result<(u64, u64), CalibrationError> {
    let meta = fs::metadata(path)?;
    let size = meta.len();
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    Ok((size, mtime_ms))
}

pub fn calibration_cache_key(
    model: &CalibrateModelInput<'_>,
    file_size: u64,
    mtime_ms: u64,
    hw_fingerprint: &str,
    device: &str,
) -> String {
    let payload = serde_json::json!([
        4,
        model.path.to_string_lossy(),
        file_size,
        mtime_ms,
        model.engine_key,
        model.backend,
        model.kv_cache,
        model.n_gpu_layers,
        model.cpu_moe_layers,
        model.batch_size,
        model.ubatch_size,
        model.context,
        hw_fingerprint,
        device,
    ]);
    sha256_hex(payload.to_string().as_bytes())
}

/// Offline-testable equivalent of `desktop/calibration.ts::calibrate`.
/// Checks the isolated `data_dir/calibration/<key>.json` cache, falls back to
/// `model.trial_speed` (when `!force`), or invokes the caller-supplied `measure` closure.
pub fn calibrate_with_measure<F>(
    data_dir: &Path,
    model: &CalibrateModelInput<'_>,
    device: &str,
    hw_fingerprint: &str,
    force: bool,
    measure: F,
) -> Result<Profile, CalibrationError>
where
    F: FnOnce() -> Result<TuneResult, CalibrationError>,
{
    let (file_size, mtime_ms) = file_mtime_ms(model.path)?;
    let key = calibration_cache_key(model, file_size, mtime_ms, hw_fingerprint, device);
    let dir = data_dir.join("calibration");
    let file = dir.join(format!("{key}.json"));
    let now_ms = now_millis();

    if !force && model.trial_speed.is_none() {
        if let Some(cached) = fs::read_to_string(&file)
            .ok()
            .and_then(|t| serde_json::from_str::<Profile>(&t).ok())
        {
            let fresh = now_ms.saturating_sub(cached.tested) < MAX_CACHE_AGE_MS;
            let fp_ok = cached
                .hardware_fingerprint
                .as_deref()
                .is_none_or(|fp| fp == hw_fingerprint);
            if fresh && cached.prefill > 0 && cached.decode > 0.0 && fp_ok {
                return Ok(cached);
            }
        }
    }

    let measured = match (force, model.trial_speed) {
        (false, Some((prefill, decode))) => tune(prefill, decode)?,
        _ => measure()?,
    };
    let profile = Profile {
        prefill: measured.prefill,
        decode: measured.decode,
        fast: measured.fast,
        tested: now_ms,
        device: device.to_string(),
        model: model.name.to_string(),
        hardware_fingerprint: Some(hw_fingerprint.to_string()),
    };
    fs::create_dir_all(&dir)?;
    let json = serde_json::to_string_pretty(&profile)?;
    write_file_atomic(&file, json.as_bytes(), false)?;
    Ok(profile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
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
    fn tune_validates_and_computes_fast_flag() {
        assert!(tune(0.0, 20.0).is_err());
        assert!(tune(500.0, 0.0).is_err());
        assert!(tune(f64::NAN, 20.0).is_err());
        assert!(tune(f64::INFINITY, 20.0).is_err());

        let slow_prefill = tune(350.4, 30.26).expect("ok");
        assert_eq!(slow_prefill.prefill, 350);
        assert_eq!(slow_prefill.decode, 30.3);
        assert!(slow_prefill.fast);

        let fast = tune(950.0, 38.0).expect("ok");
        assert_eq!(fast.prefill, 950);
        assert_eq!(fast.decode, 38.0);
        assert!(!fast.fast);
    }

    #[test]
    fn fingerprint_is_order_independent_and_ignores_free_memory() {
        let a = compute_hardware_fingerprint(&HardwareFingerprintInput {
            cpu_model: Some("Ryzen 7".to_string()),
            cpu_threads: Some(16),
            total_ram_mb: Some(16384),
            devices: vec![
                HardwareDeviceIdentity {
                    id: "Vulkan0".to_string(),
                    name: "AMD iGPU".to_string(),
                    total_mb: Some(512),
                },
                HardwareDeviceIdentity {
                    id: "CUDA0".to_string(),
                    name: "GeForce RTX 4050".to_string(),
                    total_mb: Some(6144),
                },
            ],
            driver_version: Some("560.0".to_string()),
        });
        let b = compute_hardware_fingerprint(&HardwareFingerprintInput {
            cpu_model: Some("  Ryzen 7  ".to_string()),
            cpu_threads: Some(16),
            total_ram_mb: Some(16384),
            devices: vec![
                HardwareDeviceIdentity {
                    id: "CUDA0".to_string(),
                    name: "GeForce RTX 4050".to_string(),
                    total_mb: Some(6144),
                },
                HardwareDeviceIdentity {
                    id: "Vulkan0".to_string(),
                    name: "AMD iGPU".to_string(),
                    total_mb: Some(512),
                },
            ],
            driver_version: Some("560.0".to_string()),
        });
        assert_eq!(a.len(), 32);
        assert_eq!(a, b);
    }

    #[test]
    fn working_config_persists_moe_fields_and_invalidates_stale() {
        let dir = TempDir::new("locode-lkg-moe");
        let model_path = dir.path().join("moe.gguf");
        fs::write(&model_path, b"GGUF\x03\x00\x00\x00").expect("write");
        let (size, mtime) = file_mtime_ms(&model_path).expect("meta");
        let model_str = model_path.to_string_lossy().to_string();

        let cfg = WorkingConfig {
            model_path: model_str.clone(),
            model_size: size,
            model_mtime_ms: mtime,
            engine_key: "{}".to_string(),
            hardware_fingerprint: "fp-moe".to_string(),
            backend: "Vulkan0".to_string(),
            n_gpu_layers: 48,
            cpu_moe_layers: Some(42),
            context: 16384,
            cache_type_k: Some(KvType::Q8_0),
            cache_type_v: Some(KvType::Q8_0),
            batch_size: None,
            ubatch_size: None,
            threads: None,
            flash_attn: None,
            flash_attn_mode: None,
            cache_reuse: Some(256),
            lazy_mode: None,
            load_mode: None,
            no_repack: None,
            cache_ram: None,
            fit_off: None,
            server_path: None,
            strategy: Some(OffloadStrategy::MoeHybrid),
            optimization_mode: None,
            auto_kv: None,
            degraded: None,
            verified_at: now_millis(),
            last_load_ms: None,
            last_error: None,
        };
        save_working_config(dir.path(), &cfg).expect("save");

        let loaded = load_working_config(
            dir.path(),
            &model_str,
            "fp-moe",
            ExpectedWorkingConfig {
                model_size: size,
                model_mtime_ms: mtime,
                engine_key: "{}",
            },
        )
        .expect("loaded");
        assert_eq!(loaded.cpu_moe_layers, Some(42));
        assert_eq!(loaded.cache_reuse, Some(256));
        assert_eq!(loaded.strategy, Some(OffloadStrategy::MoeHybrid));

        // Mismatched fingerprint invalidates and deletes file.
        assert!(load_working_config(
            dir.path(),
            &model_str,
            "fp-other",
            ExpectedWorkingConfig {
                model_size: size,
                model_mtime_ms: mtime,
                engine_key: "{}",
            },
        )
        .is_none());
        assert!(!working_config_path(dir.path(), &model_str).exists());

        // Pruning removes expired entries.
        let old = WorkingConfig {
            verified_at: 1,
            ..cfg
        };
        save_working_config(dir.path(), &old).expect("save old");
        let pruned = prune_stale_calibrations_at(dir.path(), "fp-moe", 1 + MAX_CACHE_AGE_MS);
        assert_eq!(pruned, 1);
    }

    #[test]
    fn calibrate_seeds_cache_from_trial_speed_and_reuses_without_remeasuring() {
        let dir = TempDir::new("locode-speeds");
        let model_path = dir.path().join("model.gguf");
        fs::write(&model_path, b"sample").expect("write");

        let seeded = calibrate_with_measure(
            dir.path(),
            &CalibrateModelInput {
                path: &model_path,
                name: "demo",
                context: 4096,
                backend: "Vulkan1",
                kv_cache: "f16",
                trial_speed: Some((950.0, 38.0)),
                n_gpu_layers: None,
                cpu_moe_layers: None,
                batch_size: None,
                ubatch_size: None,
                engine_key: "test",
            },
            "GPU",
            "fp-1",
            false,
            || panic!("measure must not be called when trial_speed is provided"),
        )
        .expect("seed");
        assert_eq!(seeded.decode, 38.0);

        let reused = calibrate_with_measure(
            dir.path(),
            &CalibrateModelInput {
                path: &model_path,
                name: "demo",
                context: 4096,
                backend: "Vulkan1",
                kv_cache: "f16",
                trial_speed: None,
                n_gpu_layers: None,
                cpu_moe_layers: None,
                batch_size: None,
                ubatch_size: None,
                engine_key: "test",
            },
            "GPU",
            "fp-1",
            false,
            || panic!("measure must not be called when cache hits"),
        )
        .expect("reuse");
        assert_eq!(reused, seeded);
    }

    #[test]
    fn parse_completion_timings_extracts_valid_or_rejects_bad() {
        let ok = parse_completion_timings(
            r#"{"timings":{"prompt_per_second":612.4,"predicted_per_second":28.44}}"#,
        )
        .expect("ok");
        assert_eq!(ok.prefill, 612);
        assert_eq!(ok.decode, 28.4);
        assert!(!ok.fast);
        assert!(parse_completion_timings(r#"{"timings":{}}"#).is_err());
        assert!(parse_completion_timings("not json").is_err());
    }
}

//! System memory and Windows commit-charge inspection.
//!
//! Faithful port of `desktop/sysmem.ts`. Executes explicit-argv OS commands
//! with bounded timeout and stdout size, and falls back gracefully without
//! panicking or throwing.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::hardware::run_bounded_command;

const CACHE_TTL: Duration = Duration::from_secs(2);
const CIM_TIMEOUT: Duration = Duration::from_secs(10);

static MEMORY_CACHE: OnceLock<Mutex<Option<(Instant, SystemMemorySnapshot)>>> = OnceLock::new();

/// Snapshot of physical RAM and (on Windows) commit-charge headroom in MiB.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemMemorySnapshot {
    pub total_physical_mb: u64,
    pub free_physical_mb: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_limit_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_free_mb: Option<u64>,
}

/// Partial memory snapshot returned by [`parse_windows_cim_memory`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PartialSystemMemorySnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_physical_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub free_physical_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_limit_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_free_mb: Option<u64>,
}

fn json_kib_to_mb(value: Option<&Value>) -> Option<u64> {
    let number = match value? {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => s.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    if !number.is_finite() || number < 0.0 {
        return None;
    }
    Some((number / 1024.0).round() as u64)
}

/// Pure parser for PowerShell JSON output from `Win32_OperatingSystem`.
/// Values from CIM are reported in KiB and converted to rounded MiB.
pub fn parse_windows_cim_memory(raw: &str) -> PartialSystemMemorySnapshot {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return PartialSystemMemorySnapshot::default();
    }
    let Ok(parsed) = serde_json::from_str::<Value>(trimmed) else {
        return PartialSystemMemorySnapshot::default();
    };
    let Some(obj) = parsed.as_object() else {
        return PartialSystemMemorySnapshot::default();
    };

    PartialSystemMemorySnapshot {
        total_physical_mb: json_kib_to_mb(obj.get("TotalVisibleMemorySize")),
        free_physical_mb: json_kib_to_mb(obj.get("FreePhysicalMemory")),
        commit_limit_mb: json_kib_to_mb(obj.get("TotalVirtualMemorySize")),
        commit_free_mb: json_kib_to_mb(obj.get("FreeVirtualMemory")),
    }
}

/// Parses Linux `/proc/meminfo` text (values in KiB) into total/free MiB.
pub fn parse_proc_meminfo(content: &str) -> (u64, u64) {
    let mut total_kib = 0_u64;
    let mut avail_kib: Option<u64> = None;
    let mut free_kib = 0_u64;

    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let value = rest
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok());
        let Some(v) = value else {
            continue;
        };
        match key.trim() {
            "MemTotal" => total_kib = v,
            "MemAvailable" => avail_kib = Some(v),
            "MemFree" => free_kib = v,
            _ => {}
        }
    }

    let free_or_avail = avail_kib.unwrap_or(free_kib);
    let to_mb = |kib: u64| ((kib as f64) / 1024.0).round() as u64;
    (to_mb(total_kib), to_mb(free_or_avail))
}

fn read_platform_physical_fallback() -> SystemMemorySnapshot {
    if cfg!(target_os = "linux") {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            let (total_physical_mb, free_physical_mb) = parse_proc_meminfo(&meminfo);
            return SystemMemorySnapshot {
                total_physical_mb,
                free_physical_mb,
                commit_limit_mb: None,
                commit_free_mb: None,
            };
        }
    }
    if cfg!(target_os = "macos") {
        if let Some(raw) = run_bounded_command("sysctl", &["-n", "hw.memsize"], CIM_TIMEOUT) {
            if let Ok(bytes) = raw.trim().parse::<u64>() {
                let total_mb = ((bytes as f64) / 1_048_576.0).round() as u64;
                return SystemMemorySnapshot {
                    total_physical_mb: total_mb,
                    free_physical_mb: 0,
                    commit_limit_mb: None,
                    commit_free_mb: None,
                };
            }
        }
    }
    SystemMemorySnapshot::default()
}

/// Returns live physical RAM and (on Windows) commit-charge headroom with a 2-second cache.
pub fn get_system_memory(force: bool) -> SystemMemorySnapshot {
    let cache = MEMORY_CACHE.get_or_init(|| Mutex::new(None));
    let now = Instant::now();

    if !force {
        if let Ok(guard) = cache.lock() {
            if let Some((at, value)) = *guard {
                if now.saturating_duration_since(at) < CACHE_TTL {
                    return value;
                }
            }
        }
    }

    let snapshot = if cfg!(target_os = "windows") {
        let fallback = SystemMemorySnapshot::default();
        let stdout = run_bounded_command(
            "powershell.exe",
            &[
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory,TotalVirtualMemorySize,FreeVirtualMemory | ConvertTo-Json -Compress",
            ],
            CIM_TIMEOUT,
        );
        if let Some(raw) = stdout {
            let parsed = parse_windows_cim_memory(&raw);
            SystemMemorySnapshot {
                total_physical_mb: parsed
                    .total_physical_mb
                    .unwrap_or(fallback.total_physical_mb),
                free_physical_mb: parsed.free_physical_mb.unwrap_or(fallback.free_physical_mb),
                commit_limit_mb: parsed.commit_limit_mb,
                commit_free_mb: parsed.commit_free_mb,
            }
        } else {
            fallback
        }
    } else {
        read_platform_physical_fallback()
    };

    if let Ok(mut guard) = cache.lock() {
        *guard = Some((now, snapshot));
    }
    snapshot
}

/// Clears the cached [`SystemMemorySnapshot`].
pub fn clear_system_memory_cache() {
    if let Some(cache) = MEMORY_CACHE.get() {
        if let Ok(mut guard) = cache.lock() {
            *guard = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_windows_cim_memory_json_and_ignores_corrupt_payloads() {
        let ok = parse_windows_cim_memory(
            r#"{"TotalVisibleMemorySize":16777216,"FreePhysicalMemory":8388608,"TotalVirtualMemorySize":25165824,"FreeVirtualMemory":4194304}"#,
        );
        assert_eq!(
            ok,
            PartialSystemMemorySnapshot {
                total_physical_mb: Some(16_384),
                free_physical_mb: Some(8192),
                commit_limit_mb: Some(24_576),
                commit_free_mb: Some(4096),
            }
        );

        let str_nums = parse_windows_cim_memory(
            r#"{"TotalVisibleMemorySize":"8388608","FreePhysicalMemory":-1,"TotalVirtualMemorySize":"bad"}"#,
        );
        assert_eq!(str_nums.total_physical_mb, Some(8192));
        assert_eq!(str_nums.free_physical_mb, None);
        assert_eq!(str_nums.commit_limit_mb, None);

        assert_eq!(
            parse_windows_cim_memory("not json"),
            PartialSystemMemorySnapshot::default()
        );
        assert_eq!(
            parse_windows_cim_memory(""),
            PartialSystemMemorySnapshot::default()
        );
        assert_eq!(
            parse_windows_cim_memory("[1,2,3]"),
            PartialSystemMemorySnapshot::default()
        );
    }

    #[test]
    fn parses_linux_proc_meminfo() {
        let sample = "MemTotal:       16777216 kB\nMemFree:         2097152 kB\nMemAvailable:    8388608 kB\n";
        assert_eq!(parse_proc_meminfo(sample), (16_384, 8192));
    }

    #[test]
    fn live_get_system_memory_and_cache_clear_do_not_panic() {
        clear_system_memory_cache();
        let snap = get_system_memory(true);
        if cfg!(target_os = "windows") {
            assert!(snap.total_physical_mb > 0);
        }
        let cached = get_system_memory(false);
        assert_eq!(snap.total_physical_mb, cached.total_physical_mb);
        clear_system_memory_cache();
    }
}

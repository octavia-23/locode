//! `llama-server` binary discovery and `--help` flag capability probing.
//!
//! Faithful port of `src/runtime/detector.ts` (`FP-S43`). Uses explicit argv
//! execution (zero shell interpolation) and pure-Rust `PATH` scanning.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::config::home_dir;
use crate::runtime::job::assign_tokio_kill_on_close;

static TURBO4_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)(?:^|[\s,=\[])(?:turbo4|turboquant)(?:$|[\s,\]\|])").expect("static regex")
});
static CPU_MOE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)(?:^|[\s,])(?:--n-cpu-moe|-ncmoe)(?:$|[\s,=])").expect("static regex")
});
static FLASH_ATTN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)(?:^|[\s,])(?:--flash-attn|-fa)(?:$|[\s,=])").expect("static regex")
});
static NO_MMAP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?im)(?:^|[\s,])--no-mmap(?:$|[\s,=])").expect("static regex"));
static MLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?im)(?:^|[\s,])--mlock(?:$|[\s,=])").expect("static regex"));
static JINJA_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?im)(?:^|[\s,])--jinja(?:$|[\s,=])").expect("static regex"));
static CACHE_REUSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)(?:^|[\s,])--cache-reuse(?:$|[\s,=])").expect("static regex")
});
static CACHE_TYPE_K_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)(?:^|[\s,])(?:--cache-type-k|-ctk)(?:$|[\s,=])").expect("static regex")
});
static CACHE_TYPE_V_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)(?:^|[\s,])(?:--cache-type-v|-ctv)(?:$|[\s,=])").expect("static regex")
});
static FIT_OFF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)(?:^|[\s,])(?:--fit|-fit)(?:$|[\s,=])").expect("static regex")
});
static REASONING_FORMAT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)(?:^|[\s,])--reasoning-format(?:$|[\s,=])").expect("static regex")
});

const HELP_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Flags supported by a discovered `llama-server` binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BinaryFlagSupport {
    pub supports_turbo4: bool,
    #[serde(default)]
    pub supports_cache_type_k: bool,
    #[serde(default)]
    pub supports_cache_type_v: bool,
    pub supports_cpu_moe: bool,
    pub supports_flash_attn: bool,
    pub supports_no_mmap: bool,
    pub supports_mlock: bool,
    pub supports_jinja: bool,
    pub supports_cache_reuse: bool,
    pub supports_fit_off: bool,
    pub supports_reasoning_format: bool,
}

impl Default for BinaryFlagSupport {
    /// Conservative all-false defaults on probe failure so optional/custom flags
    /// are never blindly passed to incompatible binaries.
    fn default() -> Self {
        Self {
            supports_turbo4: false,
            supports_cache_type_k: false,
            supports_cache_type_v: false,
            supports_cpu_moe: false,
            supports_flash_attn: false,
            supports_no_mmap: false,
            supports_mlock: false,
            supports_jinja: false,
            supports_cache_reuse: false,
            supports_fit_off: false,
            supports_reasoning_format: false,
        }
    }
}

/// Discovery and flag-probing helpers for `llama-server`.
pub struct RuntimeDetector;

impl RuntimeDetector {
    /// Returns the platform-appropriate executable name for `llama-server`.
    pub fn executable_name() -> &'static str {
        if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        }
    }

    /// Searches configured path, `LOCODE_LLAMA_SERVER_PATH`, standard local install
    /// directories, and `PATH` for a valid `llama-server` binary.
    pub fn find_llama_server(configured_path: Option<&str>) -> Option<PathBuf> {
        let env_override = std::env::var("LOCODE_LLAMA_SERVER_PATH").ok();
        let home = home_dir();
        let cwd = std::env::current_dir().ok();
        let path_var = std::env::var_os("PATH");
        Self::find_llama_server_with_env(
            configured_path,
            env_override.as_deref(),
            home.as_deref(),
            cwd.as_deref(),
            path_var.as_deref(),
        )
    }

    /// Injectable variant of [`Self::find_llama_server`] for deterministic unit tests.
    pub fn find_llama_server_with_env(
        configured_path: Option<&str>,
        env_override: Option<&str>,
        home: Option<&Path>,
        cwd: Option<&Path>,
        path_var: Option<&OsStr>,
    ) -> Option<PathBuf> {
        if let Some(cfg) = configured_path.filter(|s| !s.trim().is_empty()) {
            let p = Path::new(cfg);
            if Self::is_executable_valid(p) {
                return Some(absolutize(p));
            }
        }

        if let Some(env_path) = env_override.filter(|s| !s.trim().is_empty()) {
            let p = Path::new(env_path);
            if Self::is_executable_valid(p) {
                return Some(absolutize(p));
            }
        }

        let exe = Self::executable_name();
        let mut candidate_dirs: Vec<PathBuf> = Vec::new();
        if let Some(h) = home {
            candidate_dirs.push(
                h.join("Downloads")
                    .join("llama-turboquant-windows-x64-cuda-12.4")
                    .join("build")
                    .join("bin"),
            );
            candidate_dirs.push(
                h.join("Downloads")
                    .join("turboquant-plus-tqp-v0.4.0-windows-x64-cuda12.4"),
            );
            candidate_dirs.push(h.join("Downloads").join("llama-server"));
            candidate_dirs.push(h.join("AppData").join("Local").join("llama.cpp"));
            candidate_dirs.push(h.join(".llama.cpp"));
        }
        if let Some(dir) = cwd {
            candidate_dirs.push(dir.join("bin"));
        }
        if let Some(h) = home {
            candidate_dirs.push(
                h.join("AppData")
                    .join("Local")
                    .join("Microsoft")
                    .join("WinGet")
                    .join("Packages")
                    .join("ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe"),
            );
        }

        for dir in candidate_dirs {
            let server_exe = dir.join(exe);
            if Self::is_executable_valid(&server_exe) {
                return Some(server_exe);
            }
        }

        if let Some(paths) = path_var {
            for dir in std::env::split_paths(paths) {
                if dir.as_os_str().is_empty() {
                    continue;
                }
                let server_exe = dir.join(exe);
                if Self::is_executable_valid(&server_exe) {
                    return Some(server_exe);
                }
            }
        }

        None
    }

    /// Returns `true` if `file_path` exists and is a regular file.
    pub fn is_executable_valid(file_path: &Path) -> bool {
        std::fs::metadata(file_path)
            .map(|m| m.is_file())
            .unwrap_or(false)
    }

    /// Parses `--help` output into [`BinaryFlagSupport`].
    pub fn parse_flag_support(help_text: &str) -> BinaryFlagSupport {
        BinaryFlagSupport {
            supports_turbo4: TURBO4_RE.is_match(help_text),
            supports_cache_type_k: CACHE_TYPE_K_RE.is_match(help_text),
            supports_cache_type_v: CACHE_TYPE_V_RE.is_match(help_text),
            supports_cpu_moe: CPU_MOE_RE.is_match(help_text),
            supports_flash_attn: FLASH_ATTN_RE.is_match(help_text),
            supports_no_mmap: NO_MMAP_RE.is_match(help_text),
            supports_mlock: MLOCK_RE.is_match(help_text),
            supports_jinja: JINJA_RE.is_match(help_text),
            supports_cache_reuse: CACHE_REUSE_RE.is_match(help_text),
            supports_fit_off: FIT_OFF_RE.is_match(help_text),
            supports_reasoning_format: REASONING_FORMAT_RE.is_match(help_text),
        }
    }

    /// Probes the binary with explicit-argv `--help` (no shell) and a 5s timeout.
    /// Returns conservative defaults if invocation fails or times out.
    pub async fn check_flag_support(server_path: &Path) -> BinaryFlagSupport {
        let mut cmd = Command::new(server_path);
        cmd.arg("--help")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

        let Ok(child) = cmd.spawn() else {
            return BinaryFlagSupport::default();
        };
        let _job = assign_tokio_kill_on_close(&child).ok();

        match tokio::time::timeout(HELP_PROBE_TIMEOUT, child.wait_with_output()).await {
            Ok(Ok(output)) => {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                let combined = format!("{stdout}\n{stderr}");
                Self::parse_flag_support(&combined)
            }
            _ => BinaryFlagSupport::default(),
        }
    }
}

fn absolutize(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-detector-test-{label}-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn find_llama_server_respects_precedence_and_skips_missing() {
        let dir = TempDir::new("precedence");
        let exe = RuntimeDetector::executable_name();
        let configured = dir.0.join("custom").join(exe);
        let env_bin = dir.0.join("env").join(exe);
        let path_dir = dir.0.join("pathbin");
        let path_bin = path_dir.join(exe);
        let home_bin_dir = dir.0.join("home").join(".llama.cpp");
        let home_bin = home_bin_dir.join(exe);

        for p in [&configured, &env_bin, &path_bin, &home_bin] {
            fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
            fs::write(p, b"bin").expect("write");
        }

        let path_var = std::env::join_paths([&path_dir]).expect("join_paths");

        // Missing configured falls through to env override.
        let missing = dir.0.join("missing").join(exe);
        let found = RuntimeDetector::find_llama_server_with_env(
            missing.to_str(),
            env_bin.to_str(),
            Some(&dir.0.join("home")),
            None,
            Some(&path_var),
        );
        assert_eq!(found, Some(env_bin.clone()));

        // Valid configured wins over env override.
        let found_cfg = RuntimeDetector::find_llama_server_with_env(
            configured.to_str(),
            env_bin.to_str(),
            Some(&dir.0.join("home")),
            None,
            Some(&path_var),
        );
        assert_eq!(found_cfg, Some(configured));

        // Home candidate dir wins over PATH when no override set.
        let found_home = RuntimeDetector::find_llama_server_with_env(
            None,
            None,
            Some(&dir.0.join("home")),
            None,
            Some(&path_var),
        );
        assert_eq!(found_home, Some(home_bin));

        // PATH lookup works when candidate dirs are absent.
        let empty_home = dir.0.join("empty-home");
        let found_path = RuntimeDetector::find_llama_server_with_env(
            None,
            None,
            Some(&empty_home),
            None,
            Some(&path_var),
        );
        assert_eq!(found_path, Some(path_bin));

        // Returns None when nothing exists.
        assert_eq!(
            RuntimeDetector::find_llama_server_with_env(None, None, Some(&empty_home), None, None),
            None
        );
    }

    #[test]
    fn parse_flag_support_detects_present_and_absent_flags() {
        let full = "\
--cache-type-k turbo4
--cache-type-v q8_0
--n-cpu-moe N
--flash-attn [on|off]
--no-mmap
--mlock
--jinja
--cache-reuse N
--fit [on|off]
--reasoning-format MODE
";
        let flags = RuntimeDetector::parse_flag_support(full);
        assert!(flags.supports_turbo4);
        assert!(flags.supports_cache_type_k);
        assert!(flags.supports_cache_type_v);
        assert!(flags.supports_cpu_moe);
        assert!(flags.supports_flash_attn);
        assert!(flags.supports_no_mmap);
        assert!(flags.supports_mlock);
        assert!(flags.supports_jinja);
        assert!(flags.supports_cache_reuse);
        assert!(flags.supports_fit_off);
        assert!(flags.supports_reasoning_format);

        let stock_kv = "-ctk, --cache-type-k TYPE\n-ctv, --cache-type-v TYPE\n";
        let stock = RuntimeDetector::parse_flag_support(stock_kv);
        assert!(!stock.supports_turbo4);
        assert!(stock.supports_cache_type_k);
        assert!(stock.supports_cache_type_v);

        let minimal = "--jinja\n--port N\n";
        let limited = RuntimeDetector::parse_flag_support(minimal);
        assert!(!limited.supports_turbo4);
        assert!(!limited.supports_cache_type_k);
        assert!(!limited.supports_cache_type_v);
        assert!(!limited.supports_cpu_moe);
        assert!(!limited.supports_flash_attn);
        assert!(!limited.supports_no_mmap);
        assert!(!limited.supports_mlock);
        assert!(limited.supports_jinja);
        assert!(!limited.supports_cache_reuse);
        assert!(!limited.supports_fit_off);
        assert!(!limited.supports_reasoning_format);

        // False-positive boundary checks:
        let decoys = "-fallback\ndefault\n--fast\n--family\n-ncmoeX\n--fit-foo\n--jinja-ext\n--cache-type-k-mode\n--reasoning-format-extra\n";
        assert_eq!(
            RuntimeDetector::parse_flag_support(decoys),
            BinaryFlagSupport::default()
        );
    }

    #[tokio::test]
    async fn check_flag_support_falls_back_on_missing_binary() {
        let missing = Path::new("C:\\nonexistent-locode-dir\\llama-server.exe");
        let flags = RuntimeDetector::check_flag_support(missing).await;
        assert_eq!(flags, BinaryFlagSupport::default());
        assert!(!flags.supports_turbo4);
        assert!(!flags.supports_cache_type_k);
        assert!(!flags.supports_flash_attn);
        assert!(!flags.supports_jinja);
    }
}

//! Deterministic, non-LLM lifecycle hooks loaded from `.locode/hooks.json`.
//!
//! Supported events:
//! - `pre_tool`: runs before tool execution; non-zero exit **blocks** the tool call.
//! - `post_edit`: runs after a mutating file tool actually changed a file; non-zero
//!   exit appends structured feedback to the tool result.
//! - `on_failure`: runs after a tool execution returns an error (non-fatal).
//!
//! Security & edge-case invariants:
//! - Hook context (`LOCODE_HOOK_EVENT`, `LOCODE_TOOL_NAME`, `LOCODE_FILE_PATH`,
//!   `LOCODE_CWD`) is passed exclusively via environment variables — never
//!   interpolated into a shell command string (zero command injection).
//! - Child environments are sanitized via [`build_sanitized_child_env`] so provider
//!   API keys and secrets are never exposed to hook commands.
//! - Every hook runs with a clamped timeout (`100 ms..=60_000 ms`) and Win32 Job
//!   Object kill-on-close so hung hooks cannot leak orphan processes.
//! - Malformed `.locode/hooks.json` fails explicitly with a structured error.

use crate::runtime::job::assign_tokio_kill_on_close;
use crate::tools::terminal::build_sanitized_child_env;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

pub const HOOKS_CONFIG_REL_PATH: &str = ".locode/hooks.json";
pub const DEFAULT_HOOK_TIMEOUT_MS: u64 = 10_000;
pub const MIN_HOOK_TIMEOUT_MS: u64 = 100;
pub const MAX_HOOK_TIMEOUT_MS: u64 = 60_000;
pub const MAX_HOOK_OUTPUT_CHARS: usize = 2_000;

/// Lifecycle point at which a deterministic hook fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    PreTool,
    PostEdit,
    OnFailure,
}

impl HookEvent {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PreTool => "pre_tool",
            Self::PostEdit => "post_edit",
            Self::OnFailure => "on_failure",
        }
    }
}

/// Single hook rule from `.locode/hooks.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HookDefinition {
    /// Human-readable hook identifier shown in block/feedback messages.
    pub name: String,
    /// Lifecycle event when this hook executes.
    pub event: HookEvent,
    /// Tool matcher: `"*"` (all), exact tool name, or trailing-`*` prefix (e.g. `"mcp_*"`).
    #[serde(default = "default_matcher")]
    pub matcher: String,
    /// Command executed in the workspace root (run via system shell).
    pub command: String,
    /// Optional timeout in milliseconds (clamped to `100..=60_000`, default `10_000`).
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Optional toggle to disable a hook without deleting it.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

fn default_matcher() -> String {
    "*".to_string()
}

fn default_enabled() -> bool {
    true
}

impl HookDefinition {
    /// Returns true if this hook matches `tool_name`.
    pub fn matches_tool(&self, tool_name: &str) -> bool {
        if !self.enabled {
            return false;
        }
        let pattern = self.matcher.trim();
        if pattern.is_empty() || pattern == "*" {
            return true;
        }
        if let Some(prefix) = pattern.strip_suffix('*') {
            return tool_name.starts_with(prefix);
        }
        tool_name == pattern
    }

    pub fn effective_timeout(&self) -> Duration {
        let ms = self
            .timeout_ms
            .unwrap_or(DEFAULT_HOOK_TIMEOUT_MS)
            .clamp(MIN_HOOK_TIMEOUT_MS, MAX_HOOK_TIMEOUT_MS);
        Duration::from_millis(ms)
    }
}

/// File schema for `.locode/hooks.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HooksConfig {
    #[serde(default)]
    pub hooks: Vec<HookDefinition>,
}

/// Outcome of executing a single hook command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookExecutionResult {
    pub name: String,
    pub event: HookEvent,
    pub passed: bool,
    pub timed_out: bool,
    pub exit_code: Option<i32>,
    pub output: String,
}

/// Loads and validates `.locode/hooks.json` from `cwd`.
///
/// Returns `Ok(None)` when the file does not exist. Returns `Err(...)` when the
/// file exists but cannot be read or contains invalid JSON / empty commands.
pub fn load_hooks_config(cwd: &Path) -> Result<Option<HooksConfig>, String> {
    let path = cwd.join(HOOKS_CONFIG_REL_PATH);
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)
        .map_err(|e| format!("Failed to read {HOOKS_CONFIG_REL_PATH}: {e}"))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{HOOKS_CONFIG_REL_PATH} is empty."));
    }
    let cfg: HooksConfig = serde_json::from_str(trimmed)
        .map_err(|e| format!("Invalid JSON in {HOOKS_CONFIG_REL_PATH}: {e}"))?;
    for (idx, h) in cfg.hooks.iter().enumerate() {
        if h.name.trim().is_empty() {
            return Err(format!(
                "Hook #{idx} in {HOOKS_CONFIG_REL_PATH} has an empty name."
            ));
        }
        if h.command.trim().is_empty() {
            return Err(format!(
                "Hook '{}' in {HOOKS_CONFIG_REL_PATH} has an empty command.",
                h.name
            ));
        }
    }
    Ok(Some(cfg))
}

fn truncate_hook_output(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= MAX_HOOK_OUTPUT_CHARS {
        return trimmed.to_string();
    }
    let kept: String = trimmed.chars().take(MAX_HOOK_OUTPUT_CHARS).collect();
    format!("{kept}\n... [truncated]")
}

/// Executes a single hook command with sanitized env, timeout, and Job Object ownership.
pub async fn run_hook(
    hook: &HookDefinition,
    cwd: &Path,
    event: HookEvent,
    tool_name: &str,
    file_path: Option<&str>,
) -> HookExecutionResult {
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("powershell.exe");
        c.args(["-NoProfile", "-NonInteractive", "-Command", &hook.command]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", &hook.command]);
        c
    };

    cmd.current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    // Strip provider API keys & secrets before exposing workspace context env vars.
    let mut env = build_sanitized_child_env(std::env::vars());
    env.insert("LOCODE_HOOK_EVENT".to_string(), event.as_str().to_string());
    env.insert("LOCODE_TOOL_NAME".to_string(), tool_name.to_string());
    env.insert("LOCODE_CWD".to_string(), cwd.to_string_lossy().into_owned());
    if let Some(fp) = file_path {
        if !fp.contains(['\0', '\r', '\n']) {
            env.insert("LOCODE_FILE_PATH".to_string(), fp.to_string());
        }
    }
    cmd.env_clear().envs(env);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return HookExecutionResult {
                name: hook.name.clone(),
                event,
                passed: false,
                timed_out: false,
                exit_code: None,
                output: format!("Failed to spawn hook command: {e}"),
            };
        }
    };
    let _job = assign_tokio_kill_on_close(&child);

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let read_stdout = async move {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe.take() {
            let _ = p.read_to_end(&mut buf).await;
        }
        buf
    };
    let read_stderr = async move {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe.take() {
            let _ = p.read_to_end(&mut buf).await;
        }
        buf
    };

    let timeout = hook.effective_timeout();
    match tokio::time::timeout(timeout, async {
        let status = child.wait().await;
        let (out, err) = tokio::join!(read_stdout, read_stderr);
        (status, out, err)
    })
    .await
    {
        Ok((status_res, out_buf, err_buf)) => {
            let mut combined = String::new();
            let stdout_str = String::from_utf8_lossy(&out_buf);
            let stderr_str = String::from_utf8_lossy(&err_buf);
            if !stdout_str.trim().is_empty() {
                combined.push_str(stdout_str.trim());
            }
            if !stderr_str.trim().is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(stderr_str.trim());
            }
            match status_res {
                Ok(status) => HookExecutionResult {
                    name: hook.name.clone(),
                    event,
                    passed: status.success(),
                    timed_out: false,
                    exit_code: status.code(),
                    output: truncate_hook_output(&combined),
                },
                Err(e) => HookExecutionResult {
                    name: hook.name.clone(),
                    event,
                    passed: false,
                    timed_out: false,
                    exit_code: None,
                    output: format!("Failed waiting for hook: {e}"),
                },
            }
        }
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            HookExecutionResult {
                name: hook.name.clone(),
                event,
                passed: false,
                timed_out: true,
                exit_code: None,
                output: format!(
                    "Hook '{}' timed out after {} ms.",
                    hook.name,
                    timeout.as_millis()
                ),
            }
        }
    }
}

/// Runs all matching hooks for `(event, tool_name)` in declaration order.
/// Stops immediately on the first failing `pre_tool` hook.
pub async fn run_matching_hooks(
    cfg: &HooksConfig,
    cwd: &Path,
    event: HookEvent,
    tool_name: &str,
    file_path: Option<&str>,
) -> Vec<HookExecutionResult> {
    let mut results = Vec::new();
    for hook in &cfg.hooks {
        if hook.event != event || !hook.matches_tool(tool_name) {
            continue;
        }
        let res = run_hook(hook, cwd, event, tool_name, file_path).await;
        let stop_early = event == HookEvent::PreTool && !res.passed;
        results.push(res);
        if stop_early {
            break;
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_temp(prefix: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("locode_hooks_{prefix}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn load_handles_missing_valid_and_invalid_configs() {
        let dir = make_temp("load");
        assert_eq!(load_hooks_config(&dir).expect("missing ok"), None);

        let locode = dir.join(".locode");
        fs::create_dir_all(&locode).expect("mkdir .locode");
        fs::write(locode.join("hooks.json"), "{bad json").expect("write bad");
        assert!(load_hooks_config(&dir).is_err());

        fs::write(locode.join("hooks.json"), "   ").expect("write empty");
        assert!(load_hooks_config(&dir).is_err());

        fs::write(
            locode.join("hooks.json"),
            r#"{"hooks":[{"name":"","event":"pre_tool","command":"echo hi"}]}"#,
        )
        .expect("write empty name");
        assert!(load_hooks_config(&dir).is_err());

        fs::write(
            locode.join("hooks.json"),
            r#"{"hooks":[{"name":"ok","event":"post_edit","matcher":"edit_*","command":"echo ok"}]}"#,
        )
        .expect("write valid");
        let cfg = load_hooks_config(&dir)
            .expect("valid")
            .expect("some config");
        assert_eq!(cfg.hooks.len(), 1);
        assert!(cfg.hooks[0].matches_tool("edit_file"));
        assert!(!cfg.hooks[0].matches_tool("view_file"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn pre_tool_blocks_on_failure_and_post_edit_passes_file_via_env_only() {
        let dir = make_temp("exec");
        let fail_cmd = if cfg!(windows) {
            "[Console]::Error.WriteLine('blocked-reason'); exit 2"
        } else {
            "echo blocked-reason >&2; exit 2"
        };
        let cfg = HooksConfig {
            hooks: vec![
                HookDefinition {
                    name: "block-shell".to_string(),
                    event: HookEvent::PreTool,
                    matcher: "run_command".to_string(),
                    command: fail_cmd.to_string(),
                    timeout_ms: Some(5_000),
                    enabled: true,
                },
                HookDefinition {
                    name: "second-never-runs".to_string(),
                    event: HookEvent::PreTool,
                    matcher: "*".to_string(),
                    command: "echo should-not-run".to_string(),
                    timeout_ms: Some(5_000),
                    enabled: true,
                },
            ],
        };
        let results = run_matching_hooks(&cfg, &dir, HookEvent::PreTool, "run_command", None).await;
        assert_eq!(
            results.len(),
            1,
            "must short-circuit on first pre_tool fail"
        );
        assert!(!results[0].passed);
        assert!(results[0].output.contains("blocked-reason"));

        // Injection safety: metacharacters in file path must stay literal inside env var.
        let print_cmd = if cfg!(windows) {
            "Write-Output $env:LOCODE_FILE_PATH"
        } else {
            "printf '%s' \"$LOCODE_FILE_PATH\""
        };
        let hook = HookDefinition {
            name: "env-safe".to_string(),
            event: HookEvent::PostEdit,
            matcher: "write_file".to_string(),
            command: print_cmd.to_string(),
            timeout_ms: Some(5_000),
            enabled: true,
        };
        let marker = dir.join("pwned.txt");
        let evil_path = format!("a.rs & echo hi > \"{}\"", marker.display());
        let res = run_hook(
            &hook,
            &dir,
            HookEvent::PostEdit,
            "write_file",
            Some(&evil_path),
        )
        .await;
        assert!(res.passed);
        assert!(
            !marker.exists(),
            "file path must never execute as shell syntax"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn hook_strips_secret_env_and_enforces_timeout() {
        let dir = make_temp("sec_timeout");
        std::env::set_var("OPENAI_API_KEY", "sk-test-secret-should-be-stripped");
        let check_env = if cfg!(windows) {
            "if ($env:OPENAI_API_KEY) { exit 9 } else { exit 0 }"
        } else {
            "test -z \"$OPENAI_API_KEY\""
        };
        let sec_hook = HookDefinition {
            name: "secret-check".to_string(),
            event: HookEvent::PreTool,
            matcher: "*".to_string(),
            command: check_env.to_string(),
            timeout_ms: Some(5_000),
            enabled: true,
        };
        let res = run_hook(&sec_hook, &dir, HookEvent::PreTool, "view_file", None).await;
        assert!(
            res.passed,
            "hook must not see OPENAI_API_KEY: {}",
            res.output
        );

        let sleep_cmd = if cfg!(windows) {
            "Start-Sleep -Seconds 10"
        } else {
            "sleep 10"
        };
        let slow_hook = HookDefinition {
            name: "slow".to_string(),
            event: HookEvent::PostEdit,
            matcher: "*".to_string(),
            command: sleep_cmd.to_string(),
            timeout_ms: Some(250),
            enabled: true,
        };
        let res_to = run_hook(
            &slow_hook,
            &dir,
            HookEvent::PostEdit,
            "edit_file",
            Some("x.rs"),
        )
        .await;
        assert!(!res_to.passed);
        assert!(res_to.timed_out);
        let _ = fs::remove_dir_all(&dir);
    }
}

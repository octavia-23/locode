//! Shell command execution tool with OS sandboxing, Job Object cleanup, and secret stripping.
//!
//! Faithful port of `src/tools/terminal.ts` (`FP-S54`).
//!
//! Security & reliability invariants:
//! - Commands classified as `CommandSecurityDecision::Deny` are unconditionally refused.
//! - Sensitive environment variables (API keys, tokens, secrets, passwords, `NODE_OPTIONS`)
//!   are stripped before spawning child processes.
//! - On Windows, child processes are attached to a Win32 kill-on-close Job Object
//!   (`crate::runtime::job::assign_tokio_kill_on_close`) so timeouts and cancellations
//!   terminate the entire process tree. Windows commands run unsandboxed at the OS level
//!   (documented) and rely on security classification + Job Object + env stripping.
//! - On Linux, `resolve_sandbox_wrapper` probes `bwrap` with `--tmpfs /tmp` and binds only `cwd`.
//! - On macOS, `resolve_sandbox_wrapper` probes `sandbox-exec` with read-only system paths.
//! - Stdout and stderr are read asynchronously with a hard byte cap (`MAX_CAPTURE_BYTES`).
//! - Secrets are redacted before returning output, and oversized error output is passed
//!   through `CodeVerifier::sanitize_error_output` so `failing tests:` / `AssertionError` /
//!   `FAILURES` blocks are preserved.

use crate::agent::verifier::CodeVerifier;
use crate::runtime::job::assign_tokio_kill_on_close;
use crate::secret_redactor::redact_secrets;
use crate::security::{classify_command_security, resolve_safe_path, CommandSecurityDecision};
use crate::types::{
    AgentContext, CommandProgress, ToolDefinitionSchema, ToolParameterProperty, ToolParameters,
    ToolResult,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::sync::{Mutex, Notify};

pub const TOOL_NAME: &str = "run_command";
pub const DEFAULT_TIMEOUT_MS: u64 = 45_000;
pub const MAX_CAPTURE_BYTES: usize = 2 * 1024 * 1024;
pub const CLOUD_MAX_CMD_CHARS: usize = 35_000;
pub const LOCAL_MAX_CMD_CHARS: usize = 4_000;
pub const HEARTBEAT_INTERVAL_MS: u64 = 1_000;

static SENSITIVE_ENV_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_KEY|ACCESS_KEY|AUTH_KEY|CLIENT_SECRET|^AUTH$|^AUTHORIZATION$|^BEARER|^AWS_SECRET|^AWS_SESSION|^GCP_|^GOOGLE_APPLICATION_CREDENTIALS$|^AZURE_CLIENT_SECRET$|^GH_TOKEN$|^GITHUB_TOKEN$|^NPM_TOKEN$|^OPENAI_|^ANTHROPIC_|^GEMINI_|^GROQ_|^OPENROUTER_|^NVIDIA_|^HF_TOKEN$|^NODE_OPTIONS$)",
    )
    .expect("static regex")
});

static WIN_WC_L_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^wc\s+-l\s+(.+)$").expect("static regex"));

static POWERSHELL_CMDLET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\s*(?:Get|Set|Select|Where|ForEach|Test|Resolve|Join|Split|Copy|Move|Remove|New|Read|Write|Out|ConvertTo|ConvertFrom|Invoke)-[A-Za-z]+\b",
    )
    .expect("static regex")
});

static GIT_CMD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^git\b").expect("static regex"));

/// Sandbox backend selected by [`resolve_sandbox_wrapper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxType {
    Bwrap,
    SandboxExec,
}

/// Resolution result returned by [`resolve_sandbox_wrapper`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxResolution {
    pub command: String,
    pub file: Option<String>,
    pub args: Option<Vec<String>>,
    pub is_sandboxed: bool,
    pub sandbox_type: Option<SandboxType>,
}

/// Arguments for `run_command`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunCommandArgs {
    pub command: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<u64>,
}

/// Cooperative cancellation handle mirroring TS `AbortSignal`.
#[derive(Clone, Default)]
pub struct CancellationToken {
    inner: Arc<CancelInner>,
}

#[derive(Default)]
struct CancelInner {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.inner.cancelled.store(true, Ordering::SeqCst);
        self.inner.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.inner.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

/// Optional runtime callbacks and cancellation token for [`run_command`].
#[derive(Default)]
pub struct RunCommandRuntime<'a> {
    pub cancel: Option<CancellationToken>,
    pub on_progress: Option<&'a (dyn Fn(CommandProgress) + Send + Sync)>,
}

/// Canonical tool definition schema matching `src/tools/terminal.ts`.
pub fn run_command_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "command".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some("The shell command to run".to_string()),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "cwd".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some(
                "Optional subpath to run command in (defaults to project root)".to_string(),
            ),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "shell".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some("Set to powershell for Windows PowerShell syntax.".to_string()),
            enum_values: Some(vec!["powershell".to_string()]),
            items: None,
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "timeout".to_string(),
        ToolParameterProperty {
            param_type: "number".to_string(),
            description: Some(
                "Optional timeout in milliseconds (defaults to 45000ms or context.commandTimeoutMs)"
                    .to_string(),
            ),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );

    ToolDefinitionSchema {
        name: TOOL_NAME.to_string(),
        description: "Execute a shell command in the project directory (e.g., git, npm, tests, linters, builds).".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["command".to_string()]),
        },
    }
}

/// Strips sensitive API keys, tokens, secrets, and dangerous injection vars from child
/// environments while preserving essential OS, PATH, and dev runtime variables.
pub fn build_sanitized_child_env<I, K, V>(source_env: I) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: Into<String>,
    V: Into<String>,
{
    let mut env = BTreeMap::new();
    let mut ci_val: Option<String> = None;

    for (k, v) in source_env {
        let key = k.into();
        let val = v.into();
        if !SENSITIVE_ENV_KEY_RE.is_match(&key) {
            if key == "CI" {
                ci_val = Some(val.clone());
            }
            env.insert(key, val);
        }
    }

    env.insert(
        "CI".to_string(),
        ci_val.unwrap_or_else(|| "true".to_string()),
    );
    env.insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
    env.insert("FORCE_COLOR".to_string(), "0".to_string());
    env
}

/// Resolves an optional lightweight OS sandbox wrapper:
/// - Linux: `bwrap --ro-bind / / --tmpfs /tmp --bind <cwd> <cwd> --dev /dev --proc /proc -- sh -c <cmd>`
/// - macOS: `sandbox-exec -p <profile> sh -c <cmd>`
/// - Windows: unsandboxed (documented); relies on Job Object kill-on-close + security classifier + env stripping.
pub async fn resolve_sandbox_wrapper(command: &str, cwd: &Path) -> SandboxResolution {
    #[cfg(target_os = "linux")]
    {
        if probe_command("which", &["bwrap"], 2000).await
            && probe_command(
                "bwrap",
                &[
                    "--ro-bind",
                    "/",
                    "/",
                    "--dev",
                    "/dev",
                    "--proc",
                    "/proc",
                    "--",
                    "true",
                ],
                2000,
            )
            .await
        {
            let cwd_str = cwd.to_string_lossy().into_owned();
            let args = vec![
                "--ro-bind".to_string(),
                "/".to_string(),
                "--tmpfs".to_string(),
                "/tmp".to_string(),
                "--bind".to_string(),
                cwd_str.clone(),
                cwd_str.clone(),
                "--dev".to_string(),
                "/dev".to_string(),
                "--proc".to_string(),
                "/proc".to_string(),
                "--".to_string(),
                "sh".to_string(),
                "-c".to_string(),
                command.to_string(),
            ];
            let quoted_cwd =
                serde_json::to_string(&cwd_str).unwrap_or_else(|_| format!("\"{cwd_str}\""));
            let quoted_cmd =
                serde_json::to_string(command).unwrap_or_else(|_| format!("\"{command}\""));
            return SandboxResolution {
                command: format!(
                    "bwrap --ro-bind / / --tmpfs /tmp --bind {quoted_cwd} {quoted_cwd} --dev /dev --proc /proc -- sh -c {quoted_cmd}"
                ),
                file: Some("bwrap".to_string()),
                args: Some(args),
                is_sandboxed: true,
                sandbox_type: Some(SandboxType::Bwrap),
            };
        }
    }

    #[cfg(target_os = "macos")]
    {
        if probe_command("which", &["sandbox-exec"], 2000).await {
            let profile = r#"(version 1)(allow default)(deny file-write* (regex #"^/(System|bin|sbin|usr|etc)"))"#;
            let args = vec![
                "-p".to_string(),
                profile.to_string(),
                "sh".to_string(),
                "-c".to_string(),
                command.to_string(),
            ];
            let quoted_cmd =
                serde_json::to_string(command).unwrap_or_else(|_| format!("\"{command}\""));
            return SandboxResolution {
                command: format!("sandbox-exec -p '{profile}' sh -c {quoted_cmd}"),
                file: Some("sandbox-exec".to_string()),
                args: Some(args),
                is_sandboxed: true,
                sandbox_type: Some(SandboxType::SandboxExec),
            };
        }
    }

    let _ = cwd;
    SandboxResolution {
        command: command.to_string(),
        file: None,
        args: None,
        is_sandboxed: false,
        sandbox_type: None,
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn probe_command(program: &str, args: &[&str], timeout_ms: u64) -> bool {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    matches!(
        tokio::time::timeout(Duration::from_millis(timeout_ms), cmd.status()).await,
        Ok(Ok(status)) if status.success()
    )
}

/// Safely and recursively terminates a process and all its child processes.
pub async fn kill_process_tree(pid: Option<u32>) {
    let Some(pid) = pid else {
        return;
    };
    if pid == 0 {
        return;
    }

    #[cfg(windows)]
    {
        let pid_str = pid.to_string();
        let mut cmd = tokio::process::Command::new("taskkill");
        cmd.args(["/F", "/T", "/PID", &pid_str])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(crate::runtime::job::CREATE_NO_WINDOW);
        let _ = tokio::time::timeout(Duration::from_secs(5), cmd.status()).await;
    }

    #[cfg(not(windows))]
    {
        let pgid = format!("-{pid}");
        let mut cmd = tokio::process::Command::new("kill");
        cmd.args(["-KILL", &pgid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let ok = matches!(
            tokio::time::timeout(Duration::from_secs(2), cmd.status()).await,
            Ok(Ok(status)) if status.success()
        );
        if !ok {
            let pid_str = pid.to_string();
            let mut single = tokio::process::Command::new("kill");
            single
                .args(["-KILL", &pid_str])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            let _ = tokio::time::timeout(Duration::from_secs(2), single.status()).await;
        }
    }
}

/// Executes an explicit `(program, argv)` command without invoking a shell,
/// with sanitized environment, bounded output, Job Object cleanup, timeout, and cancellation.
pub async fn run_command_argv(
    program: &str,
    args: &[String],
    cwd: &Path,
    timeout_ms: u64,
    cancel: Option<CancellationToken>,
    on_progress: Option<&(dyn Fn(CommandProgress) + Send + Sync)>,
) -> Result<(Option<i32>, String, bool, bool), String> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear()
        .envs(build_sanitized_child_env(std::env::vars()))
        .kill_on_drop(true);

    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd
        .spawn()
        .map_err(|err| format!("Failed to spawn command: {err}"))?;
    let pid = child.id();
    let job = assign_tokio_kill_on_close(&child).ok();

    let captured = Arc::new(Mutex::new(BoundedCapture::new(MAX_CAPTURE_BYTES)));
    let last_line = Arc::new(Mutex::new(String::new()));
    let start = Instant::now();

    let stdout_task = child.stdout.take().map(|stdout| {
        let cap = Arc::clone(&captured);
        let ll = Arc::clone(&last_line);
        tokio::spawn(async move {
            drain_stream(stdout, cap, ll).await;
        })
    });
    let stderr_task = child.stderr.take().map(|stderr| {
        let cap = Arc::clone(&captured);
        let ll = Arc::clone(&last_line);
        tokio::spawn(async move {
            drain_stream(stderr, cap, ll).await;
        })
    });

    let mut timed_out = false;
    let mut cancelled = false;
    let timeout_sleep = tokio::time::sleep(Duration::from_millis(timeout_ms));
    tokio::pin!(timeout_sleep);
    let mut heartbeat = tokio::time::interval(Duration::from_millis(HEARTBEAT_INTERVAL_MS));
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    let status = loop {
        tokio::select! {
            res = child.wait() => {
                break res.ok();
            }
            _ = &mut timeout_sleep => {
                timed_out = true;
                drop(job);
                kill_process_tree(pid).await;
                let _ = child.kill().await;
                break child.wait().await.ok();
            }
            _ = async {
                match &cancel {
                    Some(tok) => tok.cancelled().await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                cancelled = true;
                drop(job);
                kill_process_tree(pid).await;
                let _ = child.kill().await;
                break child.wait().await.ok();
            }
            _ = heartbeat.tick() => {
                if let Some(cb) = on_progress {
                    let tail = last_line.lock().await.clone();
                    cb(CommandProgress {
                        elapsed_ms: start.elapsed().as_millis() as u64,
                        last_output: (!tail.is_empty()).then_some(tail),
                    });
                }
            }
        }
    };

    if let Some(t) = stdout_task {
        let _ = tokio::time::timeout(Duration::from_secs(2), t).await;
    }
    if let Some(t) = stderr_task {
        let _ = tokio::time::timeout(Duration::from_secs(2), t).await;
    }

    if let Some(cb) = on_progress {
        let tail = last_line.lock().await.clone();
        cb(CommandProgress {
            elapsed_ms: start.elapsed().as_millis() as u64,
            last_output: (!tail.is_empty()).then_some(tail),
        });
    }

    let raw = captured.lock().await.to_string_lossy();
    let exit_code = status.and_then(|s| s.code());
    Ok((exit_code, raw, timed_out, cancelled))
}

struct BoundedCapture {
    buf: Vec<u8>,
    max_bytes: usize,
    truncated: bool,
}

impl BoundedCapture {
    fn new(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            max_bytes,
            truncated: false,
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        if self.buf.len() >= self.max_bytes {
            self.truncated = true;
            return;
        }
        let remaining = self.max_bytes - self.buf.len();
        if chunk.len() > remaining {
            self.buf.extend_from_slice(&chunk[..remaining]);
            self.truncated = true;
        } else {
            self.buf.extend_from_slice(chunk);
        }
    }

    fn to_string_lossy(&self) -> String {
        let mut s = String::from_utf8_lossy(&self.buf).into_owned();
        if self.truncated {
            s.push_str("\n... [capture buffer limit reached]");
        }
        s
    }
}

async fn drain_stream<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    captured: Arc<Mutex<BoundedCapture>>,
    last_line: Arc<Mutex<String>>,
) {
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) => break,
            Ok(n) => {
                let slice = &chunk[..n];
                captured.lock().await.push(slice);
                let text = String::from_utf8_lossy(slice);
                if let Some(line) = text.trim().lines().last() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        *last_line.lock().await = trimmed.to_string();
                    }
                }
            }
            Err(_) => break,
        }
    }
}

/// Truncates command output preserving error diagnostics on failure and head/tail on success.
pub fn truncate_command_output(raw: &str, exit_code: i32, max_chars: usize) -> String {
    let redacted = redact_secrets(raw.trim());
    if redacted.chars().count() <= max_chars {
        return redacted;
    }
    if exit_code != 0 {
        return CodeVerifier::sanitize_error_output(&redacted, max_chars);
    }
    let lines: Vec<&str> = redacted.lines().collect();
    if lines.len() > 40 {
        let head = lines[..15].join("\n");
        let tail = lines[lines.len() - 25..].join("\n");
        format!(
            "{head}\n... [{} lines collapsed to preserve context window] ...\n{tail}",
            lines.len() - 40
        )
    } else {
        let head_chars = (max_chars * 60) / 100;
        let tail_chars = (max_chars * 30) / 100;
        let head: String = redacted.chars().take(head_chars).collect();
        let total = redacted.chars().count();
        let tail: String = redacted
            .chars()
            .skip(total.saturating_sub(tail_chars))
            .collect();
        format!("{head}\n... [Output collapsed to preserve context window] ...\n{tail}")
    }
}

fn format_timeout_seconds(timeout_ms: u64) -> String {
    let secs = timeout_ms as f64 / 1000.0;
    if (secs - secs.trunc()).abs() < f64::EPSILON {
        format!("{}", secs as u64)
    } else {
        let formatted = format!("{secs:.3}");
        formatted
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

/// Executes `run_command` matching `src/tools/terminal.ts` semantics.
pub async fn run_command(
    args: &RunCommandArgs,
    context: &AgentContext,
    runtime: &RunCommandRuntime<'_>,
) -> ToolResult {
    let root = Path::new(&context.cwd);
    let working_dir = match args.cwd.as_deref() {
        Some(sub) if !sub.trim().is_empty() => match resolve_safe_path(sub, root, false) {
            Ok(p) => p,
            Err(err) => {
                return ToolResult {
                    result: format!("Failed to execute command: {err}"),
                    is_error: Some(true),
                };
            }
        },
        _ => root.to_path_buf(),
    };

    let check = classify_command_security(&args.command);
    if check.decision == CommandSecurityDecision::Deny {
        let reason = check
            .reason
            .unwrap_or_else(|| "blocked by security policy".to_string());
        return ToolResult {
            result: format!(
                "Command execution denied: Command is unconditionally prohibited: {reason}"
            ),
            is_error: Some(true),
        };
    }

    let cmd_str = args.command.trim();

    // Windows compatibility shim: intercept `wc -l <file>`
    if cfg!(windows) {
        if let Some(caps) = WIN_WC_L_RE.captures(cmd_str) {
            if let Some(m) = caps.get(1) {
                let target_rel = m.as_str().trim().trim_matches(|c| c == '"' || c == '\'');
                match resolve_safe_path(target_rel, &working_dir, false) {
                    Ok(full) => match tokio::fs::read_to_string(&full).await {
                        Ok(content) => {
                            let line_count = content.bytes().filter(|&b| b == b'\n').count();
                            return ToolResult {
                                result: format!("{line_count} {target_rel}"),
                                is_error: None,
                            };
                        }
                        Err(_) => {
                            return ToolResult {
                                result: format!("wc: {target_rel}: No such file or directory"),
                                is_error: Some(true),
                            };
                        }
                    },
                    Err(_) => {
                        return ToolResult {
                            result: format!("wc: {target_rel}: No such file or directory"),
                            is_error: Some(true),
                        };
                    }
                }
            }
        }
    }

    // Git cwd fallback if working_dir is not inside a git work tree
    let mut effective_cwd = working_dir;
    if GIT_CMD_RE.is_match(cmd_str) && effective_cwd != root {
        let git_ok = matches!(
            run_command_argv(
                "git",
                &[
                    "rev-parse".to_string(),
                    "--is-inside-work-tree".to_string()
                ],
                &effective_cwd,
                2000,
                None,
                None,
            )
            .await,
            Ok((Some(0), out, false, false)) if out.trim() == "true"
        );
        if !git_ok {
            effective_cwd = root.to_path_buf();
        }
    }

    if runtime
        .cancel
        .as_ref()
        .is_some_and(CancellationToken::is_cancelled)
    {
        return ToolResult {
            result: "Command was cancelled before execution began.".to_string(),
            is_error: Some(true),
        };
    }

    let timeout_ms = args
        .timeout
        .filter(|&t| t > 0)
        .or_else(|| context.command_timeout_ms.filter(|&t| t > 0))
        .unwrap_or(DEFAULT_TIMEOUT_MS);

    let (program, argv) =
        select_command_invocation(&args.command, args.shell.as_deref(), &effective_cwd).await;

    let (exit_code_opt, raw_output, timed_out, cancelled) = match run_command_argv(
        &program,
        &argv,
        &effective_cwd,
        timeout_ms,
        runtime.cancel.clone(),
        runtime.on_progress,
    )
    .await
    {
        Ok(res) => res,
        Err(err) => {
            return ToolResult {
                result: err,
                is_error: Some(true),
            };
        }
    };

    let exit_code = exit_code_opt.unwrap_or(1);
    let is_cloud = context.provider.is_some_and(|p| p.is_cloud());
    let max_chars = if is_cloud || context.num_ctx.is_some_and(|n| n >= 65_536) {
        CLOUD_MAX_CMD_CHARS
    } else {
        LOCAL_MAX_CMD_CHARS
    };

    let trimmed = truncate_command_output(&raw_output, exit_code, max_chars);

    if timed_out {
        let body = if trimmed.is_empty() {
            "(no output produced before timeout)"
        } else {
            &trimmed
        };
        return ToolResult {
            result: format!(
                "Command timed out after {} seconds:\n{body}",
                format_timeout_seconds(timeout_ms)
            ),
            is_error: Some(true),
        };
    }

    if cancelled {
        let body = if trimmed.is_empty() {
            "(no output produced before cancellation)"
        } else {
            &trimmed
        };
        return ToolResult {
            result: format!("Command was cancelled:\n{body}"),
            is_error: Some(true),
        };
    }

    if exit_code != 0 {
        let body = if trimmed.is_empty() {
            "(no output)"
        } else {
            &trimmed
        };
        return ToolResult {
            result: format!("Command exited with status code {exit_code}:\n{body}"),
            is_error: Some(true),
        };
    }

    ToolResult {
        result: if trimmed.is_empty() {
            "Command executed successfully with no output.".to_string()
        } else {
            trimmed
        },
        is_error: None,
    }
}

async fn select_command_invocation(
    command: &str,
    shell_override: Option<&str>,
    effective_cwd: &Path,
) -> (String, Vec<String>) {
    #[cfg(windows)]
    {
        let _ = effective_cwd;
        let use_ps = shell_override == Some("powershell") || POWERSHELL_CMDLET_RE.is_match(command);
        if use_ps {
            let script = format!(
                "{command}\nif (!$?) {{ if ($LASTEXITCODE) {{ exit $LASTEXITCODE }}; exit 1 }}"
            );
            return (
                "powershell.exe".to_string(),
                vec![
                    "-NoProfile".to_string(),
                    "-NonInteractive".to_string(),
                    "-Command".to_string(),
                    script,
                ],
            );
        }

        let git_bash = Path::new("C:/Program Files/Git/bin/bash.exe");
        if git_bash.is_file() {
            return (
                git_bash.to_string_lossy().into_owned(),
                vec!["-c".to_string(), command.to_string()],
            );
        }

        (
            "cmd.exe".to_string(),
            vec!["/C".to_string(), command.to_string()],
        )
    }

    #[cfg(not(windows))]
    {
        let _ = shell_override;
        let sandbox = resolve_sandbox_wrapper(command, effective_cwd).await;
        if sandbox.is_sandboxed {
            if let (Some(file), Some(args)) = (sandbox.file, sandbox.args) {
                return (file, args);
            }
        }
        (
            "sh".to_string(),
            vec!["-c".to_string(), command.to_string()],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn test_ctx(cwd: &Path) -> AgentContext {
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: cwd.to_string_lossy().into_owned(),
            auto_approve: true,
            allow_test_edits: None,
            model: "mock".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: None,
            api_base: None,
            api_key: None,
            num_ctx: None,
            interactive: None,
            trust_project_mcp: None,
            hardware_profile: None,
            architect_model: None,
            mode: None,
            llama_config: None,
            stagnation_thresholds: None,
            max_output_tokens: None,
            reasoning_budget: None,
            command_timeout_ms: None,
        }
    }

    #[test]
    fn build_sanitized_child_env_strips_secrets_and_sets_defaults() {
        let env = build_sanitized_child_env([
            ("PATH", "/usr/bin"),
            ("HOME", "/home/dev"),
            ("OPENAI_API_KEY", "sk-secret"),
            ("ANTHROPIC_API_KEY", "sk-ant-secret"),
            ("GITHUB_TOKEN", "ghp_secret"),
            ("NODE_OPTIONS", "--require evil.js"),
            ("AWS_SECRET_ACCESS_KEY", "aws-secret"),
            ("DB_PASSWORD", "pw"),
            ("AUTH", "basic"),
            ("HF_TOKEN", "hf_secret"),
            ("NODE_ENV", "development"),
        ]);

        assert_eq!(env.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert_eq!(env.get("HOME").map(String::as_str), Some("/home/dev"));
        assert_eq!(env.get("NODE_ENV").map(String::as_str), Some("development"));
        assert_eq!(env.get("CI").map(String::as_str), Some("true"));
        assert_eq!(env.get("PYTHONUNBUFFERED").map(String::as_str), Some("1"));
        assert_eq!(env.get("FORCE_COLOR").map(String::as_str), Some("0"));

        for forbidden in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GITHUB_TOKEN",
            "NODE_OPTIONS",
            "AWS_SECRET_ACCESS_KEY",
            "DB_PASSWORD",
            "AUTH",
            "HF_TOKEN",
        ] {
            assert!(!env.contains_key(forbidden), "must strip {forbidden}");
        }
    }

    #[tokio::test]
    async fn run_command_denies_prohibited_command() {
        let ctx = test_ctx(&std::env::current_dir().expect("cwd"));
        let res = run_command(
            &RunCommandArgs {
                command: "mkfs.ext4 /dev/sda1".to_string(),
                ..Default::default()
            },
            &ctx,
            &RunCommandRuntime::default(),
        )
        .await;
        assert_eq!(res.is_error, Some(true));
        assert!(res.result.contains("unconditionally prohibited"));
    }

    #[tokio::test]
    async fn run_command_returns_nonzero_exit_with_output() {
        let ctx = test_ctx(&std::env::current_dir().expect("cwd"));
        let res = run_command(
            &RunCommandArgs {
                command: r#"node -e "console.error('syntax error trace'); process.exit(42);""#
                    .to_string(),
                ..Default::default()
            },
            &ctx,
            &RunCommandRuntime::default(),
        )
        .await;
        assert_eq!(res.is_error, Some(true));
        assert!(res.result.contains("status code 42"));
        assert!(res.result.contains("syntax error trace"));
    }

    #[tokio::test]
    async fn run_command_reports_progress_and_captures_interleaved_streams() {
        let ctx = test_ctx(&std::env::current_dir().expect("cwd"));
        let progress_calls = Arc::new(AtomicUsize::new(0));
        let pc = Arc::clone(&progress_calls);
        let cb = move |_p: CommandProgress| {
            pc.fetch_add(1, Ordering::Relaxed);
        };
        let rt = RunCommandRuntime {
            cancel: None,
            on_progress: Some(&cb),
        };

        let res = run_command(
            &RunCommandArgs {
                command: r#"node -e "console.log('stdout-line-1'); console.error('stderr-line-1'); console.log('stdout-line-2');""#.to_string(),
                ..Default::default()
            },
            &ctx,
            &rt,
        )
        .await;
        assert_eq!(res.is_error, None, "unexpected error: {}", res.result);
        assert!(res.result.contains("stdout-line-1"));
        assert!(res.result.contains("stderr-line-1"));
        assert!(res.result.contains("stdout-line-2"));
        assert!(progress_calls.load(Ordering::Relaxed) > 0);
    }

    #[tokio::test]
    async fn run_command_times_out_and_terminates_cleanly() {
        let ctx = test_ctx(&std::env::current_dir().expect("cwd"));
        let start = Instant::now();
        let res = run_command(
            &RunCommandArgs {
                command: r#"node -e "setInterval(() => {}, 100);""#.to_string(),
                timeout: Some(350),
                ..Default::default()
            },
            &ctx,
            &RunCommandRuntime::default(),
        )
        .await;
        let elapsed = start.elapsed();
        assert_eq!(res.is_error, Some(true));
        assert!(
            res.result.contains("timed out after 0.35 seconds"),
            "unexpected timeout message: {}",
            res.result
        );
        assert!(elapsed >= Duration::from_millis(250));
        assert!(elapsed < Duration::from_secs(6));
    }

    #[tokio::test]
    async fn run_command_respects_cancellation_token() {
        let ctx = test_ctx(&std::env::current_dir().expect("cwd"));
        let token = CancellationToken::new();
        let trigger = token.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            trigger.cancel();
        });

        let start = Instant::now();
        let res = run_command(
            &RunCommandArgs {
                command: r#"node -e "setInterval(() => {}, 100);""#.to_string(),
                timeout: Some(30_000),
                ..Default::default()
            },
            &ctx,
            &RunCommandRuntime {
                cancel: Some(token),
                on_progress: None,
            },
        )
        .await;
        assert_eq!(res.is_error, Some(true));
        assert!(
            res.result.to_ascii_lowercase().contains("cancelled"),
            "unexpected cancel message: {}",
            res.result
        );
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn run_command_stdin_receives_immediate_eof() {
        let ctx = test_ctx(&std::env::current_dir().expect("cwd"));
        let start = Instant::now();
        let res = run_command(
            &RunCommandArgs {
                command: r#"node -e "process.stdin.resume(); process.stdin.on('end', () => { console.log('eof-received'); process.exit(0); });""#.to_string(),
                ..Default::default()
            },
            &ctx,
            &RunCommandRuntime::default(),
        )
        .await;
        assert_eq!(res.is_error, None, "unexpected error: {}", res.result);
        assert!(res.result.contains("eof-received"));
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn run_command_executes_git_and_windows_wc_shim() {
        let cwd = std::env::current_dir().expect("cwd");
        let ctx = test_ctx(&cwd);
        let git_res = run_command(
            &RunCommandArgs {
                command: "git status --short".to_string(),
                ..Default::default()
            },
            &ctx,
            &RunCommandRuntime::default(),
        )
        .await;
        assert_eq!(
            git_res.is_error, None,
            "git status failed: {}",
            git_res.result
        );

        #[cfg(windows)]
        {
            let wc_res = run_command(
                &RunCommandArgs {
                    command: "wc -l Cargo.toml".to_string(),
                    ..Default::default()
                },
                &ctx,
                &RunCommandRuntime::default(),
            )
            .await;
            assert_eq!(wc_res.is_error, None, "wc shim failed: {}", wc_res.result);
            assert!(wc_res.result.ends_with(" Cargo.toml"));
        }
    }

    #[test]
    fn truncate_command_output_preserves_failure_blocks() {
        let mut lines: Vec<String> = (0..120)
            .map(|i| format!("ok test number {i} passed quickly"))
            .collect();
        lines.push("✖ failing tests:".to_string());
        lines.push("  AssertionError: expected 1 to equal 2".to_string());
        let raw = lines.join("\n");

        let truncated = truncate_command_output(&raw, 1, 1500);
        assert!(truncated.contains("failing tests:"));
        assert!(truncated.contains("AssertionError: expected 1 to equal 2"));
    }

    #[test]
    fn truncate_command_output_collapses_long_success_output() {
        let lines: Vec<String> = (0..120)
            .map(|i| format!("line {i} {}", "x".repeat(40)))
            .collect();
        let raw = lines.join("\n");
        let truncated = truncate_command_output(&raw, 0, 1000);
        assert!(truncated.contains("lines collapsed to preserve context window"));
        assert!(truncated.contains("line 0 "));
        assert!(truncated.contains("line 119 "));
    }

    #[tokio::test]
    async fn resolve_sandbox_wrapper_windows_documents_unsandboxed() {
        #[cfg(windows)]
        {
            let res = resolve_sandbox_wrapper("echo hi", Path::new(".")).await;
            assert!(!res.is_sandboxed);
            assert_eq!(res.sandbox_type, None);
        }
        #[cfg(not(windows))]
        {
            let res = resolve_sandbox_wrapper("echo hi", Path::new(".")).await;
            if res.is_sandboxed {
                assert!(res.file.is_some());
                assert!(res.args.is_some());
            }
        }
    }

    #[test]
    fn schema_matches_ts_contract() {
        let schema = run_command_schema();
        assert_eq!(schema.name, "run_command");
        assert_eq!(
            schema.parameters.required.as_deref(),
            Some(&["command".to_string()][..])
        );
        assert!(schema.parameters.properties.contains_key("command"));
        assert!(schema.parameters.properties.contains_key("cwd"));
        assert!(schema.parameters.properties.contains_key("shell"));
        assert!(schema.parameters.properties.contains_key("timeout"));
    }

    #[tokio::test]
    async fn cancellation_token_wakes_without_toctou_race() {
        let token = CancellationToken::new();
        let token_clone = token.clone();
        let waiter = tokio::spawn(async move {
            token_clone.cancelled().await;
        });
        tokio::task::yield_now().await;
        token.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(2), waiter)
            .await
            .expect("waiter must wake")
            .expect("join ok");
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_wc_l_matches_posix_newline_count() {
        let tmp = std::env::temp_dir().join(format!("locode-wcl-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let f = tmp.join("sample.txt");
        std::fs::write(&f, "a\nb\nc\n").expect("write");
        let ctx = test_ctx(&tmp);
        let res = run_command(
            &RunCommandArgs {
                command: "wc -l sample.txt".to_string(),
                cwd: None,
                shell: None,
                timeout: None,
            },
            &ctx,
            &RunCommandRuntime::default(),
        )
        .await;
        assert_eq!(res.is_error, None);
        assert_eq!(res.result, "3 sample.txt");

        std::fs::write(&f, "").expect("write empty");
        let empty = run_command(
            &RunCommandArgs {
                command: "wc -l sample.txt".to_string(),
                cwd: None,
                shell: None,
                timeout: None,
            },
            &ctx,
            &RunCommandRuntime::default(),
        )
        .await;
        assert_eq!(empty.is_error, None);
        assert_eq!(empty.result, "0 sample.txt");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

//! Interactive multi-shell PTY manager and safe listening-port detector.
//!
//! Faithful port of `desktop/terminal.ts` (`FP-D22`), backed by `portable-pty`
//! (ConPTY on Windows, POSIX PTY on macOS/Linux) with:
//! - Auto-detection for `powershell`, `pwsh`, `cmd`, `git-bash`, `wsl`, `bash`, `zsh`, `sh`.
//! - Stripped sensitive environment variables.
//! - Total (16) and per-project (8) session limits.
//! - Bounded output buffering (256 KB per session).
//! - Race-safe pending-start cancellation and clean shutdown on `Drop`.
//! - Listening dev-server port detection via explicit-argv OS calls (zero shell interpolation).

use crate::runtime::job::JobObject;
use portable_pty::{native_pty_system, Child, CommandBuilder, MasterPty, PtySize};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub const MAX_SESSIONS_TOTAL: usize = 16;
pub const MAX_SESSIONS_PER_PROJECT: usize = 8;
pub const MAX_OUTPUT_BUFFER_BYTES: usize = 256 * 1024;
pub const MAX_SESSION_ID_LEN: usize = 128;
pub const PROFILE_CACHE_TTL_SECS: u64 = 30;

const COMMON_DEV_PORTS: &[u16] = &[
    1420, 3000, 3001, 3002, 3333, 4000, 4173, 4200, 4321, 5000, 5001, 5173, 5174, 5500, 6006, 8000,
    8008, 8080, 8081, 8443, 8787, 8888, 9000, 9229,
];

static SENSITIVE_PTY_ENV_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(API_?KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|PRIVATE_KEY|^NODE_OPTIONS$)")
        .expect("static regex")
});

static DEV_PROCESS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(node|deno|bun|python|python3|vite|next|nuxt|uvicorn|ruby|go|cargo|java)(\.exe)?$",
    )
    .expect("static regex")
});

/// Errors emitted by terminal session operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TerminalError {
    #[error("Terminal session ID is required.")]
    InvalidSessionId,
    #[error("Terminal session already exists.")]
    SessionAlreadyExists,
    #[error("Close an existing terminal first.")]
    TooManySessions,
    #[error("Too many terminals open for this project (max {MAX_SESSIONS_PER_PROJECT}).")]
    TooManyProjectSessions,
    #[error("Open a project first.")]
    InvalidWorkingDirectory,
    #[error("Shell profile \"{0}\" is not available on this machine.")]
    ShellUnavailable(String),
    #[error("No supported shell was found on this machine.")]
    NoSupportedShell,
    #[error("PTY error: {0}")]
    Pty(String),
}

/// Supported interactive shell profile identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShellProfileId {
    Powershell,
    Pwsh,
    Cmd,
    GitBash,
    Wsl,
    Bash,
    Zsh,
    Sh,
}

impl ShellProfileId {
    pub const fn as_str(self) -> &'static str {
        match self {
            ShellProfileId::Powershell => "powershell",
            ShellProfileId::Pwsh => "pwsh",
            ShellProfileId::Cmd => "cmd",
            ShellProfileId::GitBash => "git-bash",
            ShellProfileId::Wsl => "wsl",
            ShellProfileId::Bash => "bash",
            ShellProfileId::Zsh => "zsh",
            ShellProfileId::Sh => "sh",
        }
    }
}

/// Auto-detected shell profile descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShellProfile {
    pub id: ShellProfileId,
    pub label: String,
    pub command: String,
    pub args: Vec<String>,
    pub available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_default: Option<bool>,
}

/// Public snapshot describing an active PTY session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerminalSessionInfo {
    pub session: String,
    pub cwd: String,
    pub shell: ShellProfileId,
    pub shell_label: String,
    pub label: String,
    pub pid: Option<u32>,
    pub created_at: u64,
    pub last_activity_at: u64,
}

/// Detected listening TCP port entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListeningPort {
    pub port: u16,
    pub address: String,
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_name: Option<String>,
    pub protocol: String,
    pub is_likely_dev_server: bool,
    pub url: String,
}

/// Parameters to start a new PTY session.
#[derive(Debug, Clone)]
pub struct StartSessionRequest {
    pub session: String,
    pub cwd: PathBuf,
    pub shell: Option<String>,
    pub label: Option<String>,
    pub cols: Option<u16>,
    pub rows: Option<u16>,
}

/// Events emitted by a running PTY session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalEvent {
    Output {
        session: String,
        text: String,
    },
    Exit {
        session: String,
        exit_code: Option<i32>,
    },
}

/// Bounded FIFO byte buffer retaining the most recent `max_bytes`.
#[derive(Debug)]
struct BoundedOutputBuffer {
    data: VecDeque<u8>,
    max_bytes: usize,
}

impl BoundedOutputBuffer {
    fn new(max_bytes: usize) -> Self {
        Self {
            data: VecDeque::new(),
            max_bytes,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        if self.max_bytes == 0 {
            return;
        }
        if bytes.len() >= self.max_bytes {
            self.data.clear();
            let start = bytes.len() - self.max_bytes;
            self.data.extend(&bytes[start..]);
            return;
        }
        let overflow = (self.data.len() + bytes.len()).saturating_sub(self.max_bytes);
        if overflow > 0 {
            self.data.drain(..overflow);
        }
        self.data.extend(bytes);
    }

    fn snapshot(&self) -> String {
        let collected: Vec<u8> = self.data.iter().copied().collect();
        String::from_utf8_lossy(&collected).into_owned()
    }
}

struct CachedProfiles {
    at: Instant,
    platform: String,
    profiles: Vec<ShellProfile>,
}

static PROFILE_CACHE: LazyLock<Mutex<Option<CachedProfiles>>> = LazyLock::new(|| Mutex::new(None));

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn clamp_size(value: Option<u16>, fallback: u16) -> u16 {
    value.filter(|&v| v > 0).unwrap_or(fallback).clamp(2, 1000)
}

fn normalize_cwd_key(cwd: &Path) -> String {
    let abs = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let s = abs.to_string_lossy().into_owned();
    if cfg!(windows) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

fn find_first_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| is_executable_file(p)).cloned()
}

/// Strips sensitive environment keys before spawning an interactive PTY shell.
pub fn build_sanitized_pty_env<I, K, V>(source_env: I) -> HashMap<String, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: Into<String>,
    V: Into<String>,
{
    let mut env = HashMap::new();
    for (k, v) in source_env {
        let key = k.into();
        let val = v.into();
        if !val.is_empty() && !SENSITIVE_PTY_ENV_RE.is_match(&key) {
            env.insert(key, val);
        }
    }
    env
}

/// Auto-detects available shell profiles on the host platform without invoking a shell.
pub fn detect_shell_profiles(force_refresh: bool) -> Vec<ShellProfile> {
    let platform = if cfg!(windows) { "win32" } else { "unix" };
    if !force_refresh {
        if let Ok(guard) = PROFILE_CACHE.lock() {
            if let Some(cached) = guard.as_ref() {
                if cached.platform == platform
                    && cached.at.elapsed() < Duration::from_secs(PROFILE_CACHE_TTL_SECS)
                {
                    return cached.profiles.clone();
                }
            }
        }
    }

    let mut profiles = Vec::new();

    #[cfg(windows)]
    {
        let sys_root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".to_string());
        let program_files =
            std::env::var("ProgramFiles").unwrap_or_else(|_| r"C:\Program Files".to_string());
        let program_files_x86 = std::env::var("ProgramFiles(x86)")
            .unwrap_or_else(|_| r"C:\Program Files (x86)".to_string());
        let local_app_data = std::env::var("LOCALAPPDATA").unwrap_or_default();

        let ps5 = PathBuf::from(&sys_root)
            .join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe");
        let ps5_avail = is_executable_file(&ps5);
        profiles.push(ShellProfile {
            id: ShellProfileId::Powershell,
            label: "PowerShell".to_string(),
            command: ps5.to_string_lossy().into_owned(),
            args: vec!["-NoLogo".to_string(), "-NoProfile".to_string()],
            available: ps5_avail,
            is_default: None,
        });

        let mut pwsh_candidates = vec![
            PathBuf::from(&program_files)
                .join("PowerShell")
                .join("7")
                .join("pwsh.exe"),
            PathBuf::from(&program_files)
                .join("PowerShell")
                .join("7-preview")
                .join("pwsh.exe"),
        ];
        if !local_app_data.is_empty() {
            pwsh_candidates.push(
                PathBuf::from(&local_app_data)
                    .join("Microsoft")
                    .join("WindowsApps")
                    .join("pwsh.exe"),
            );
        }
        let pwsh = find_first_existing(&pwsh_candidates);
        profiles.push(ShellProfile {
            id: ShellProfileId::Pwsh,
            label: "PowerShell 7".to_string(),
            command: pwsh
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "pwsh.exe".to_string()),
            args: vec!["-NoLogo".to_string(), "-NoProfile".to_string()],
            available: pwsh.is_some(),
            is_default: None,
        });

        let cmd = std::env::var("ComSpec")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(&sys_root).join("System32").join("cmd.exe"));
        let cmd_avail = is_executable_file(&cmd);
        profiles.push(ShellProfile {
            id: ShellProfileId::Cmd,
            label: "Command Prompt".to_string(),
            command: cmd.to_string_lossy().into_owned(),
            args: Vec::new(),
            available: cmd_avail,
            is_default: None,
        });

        let mut git_bash_candidates = vec![
            PathBuf::from(&program_files)
                .join("Git")
                .join("bin")
                .join("bash.exe"),
            PathBuf::from(&program_files)
                .join("Git")
                .join("usr")
                .join("bin")
                .join("bash.exe"),
            PathBuf::from(&program_files_x86)
                .join("Git")
                .join("bin")
                .join("bash.exe"),
        ];
        if !local_app_data.is_empty() {
            git_bash_candidates.push(
                PathBuf::from(&local_app_data)
                    .join("Programs")
                    .join("Git")
                    .join("bin")
                    .join("bash.exe"),
            );
        }
        let git_bash = find_first_existing(&git_bash_candidates);
        profiles.push(ShellProfile {
            id: ShellProfileId::GitBash,
            label: "Git Bash".to_string(),
            command: git_bash
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "bash.exe".to_string()),
            args: vec!["--login".to_string(), "-i".to_string()],
            available: git_bash.is_some(),
            is_default: None,
        });

        let wsl_path = PathBuf::from(&sys_root).join("System32").join("wsl.exe");
        let wsl_avail = is_executable_file(&wsl_path);
        profiles.push(ShellProfile {
            id: ShellProfileId::Wsl,
            label: "WSL".to_string(),
            command: if wsl_avail {
                wsl_path.to_string_lossy().into_owned()
            } else {
                "wsl.exe".to_string()
            },
            args: Vec::new(),
            available: wsl_avail,
            is_default: None,
        });

        let default_idx = profiles
            .iter()
            .position(|p| p.id == ShellProfileId::Powershell && p.available)
            .or_else(|| {
                profiles
                    .iter()
                    .position(|p| p.id == ShellProfileId::Pwsh && p.available)
            })
            .or_else(|| profiles.iter().position(|p| p.available));
        if let Some(idx) = default_idx {
            profiles[idx].is_default = Some(true);
        }
    }

    #[cfg(not(windows))]
    {
        let zsh = find_first_existing(&[
            PathBuf::from("/bin/zsh"),
            PathBuf::from("/usr/bin/zsh"),
            PathBuf::from("/usr/local/bin/zsh"),
        ]);
        let bash = find_first_existing(&[
            PathBuf::from("/bin/bash"),
            PathBuf::from("/usr/bin/bash"),
            PathBuf::from("/usr/local/bin/bash"),
        ]);
        let sh = find_first_existing(&[PathBuf::from("/bin/sh"), PathBuf::from("/usr/bin/sh")]);
        let user_shell = std::env::var("SHELL").unwrap_or_default();

        let zsh_default = zsh.is_some() && user_shell.ends_with("zsh");
        profiles.push(ShellProfile {
            id: ShellProfileId::Zsh,
            label: "Zsh".to_string(),
            command: zsh
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "/bin/zsh".to_string()),
            args: vec!["-l".to_string()],
            available: zsh.is_some(),
            is_default: zsh_default.then_some(true),
        });

        let bash_default = bash.is_some() && (!zsh_default || user_shell.ends_with("bash"));
        profiles.push(ShellProfile {
            id: ShellProfileId::Bash,
            label: "Bash".to_string(),
            command: bash
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "/bin/bash".to_string()),
            args: vec!["-l".to_string()],
            available: bash.is_some(),
            is_default: bash_default.then_some(true),
        });

        let sh_default = !zsh_default && !bash_default && sh.is_some();
        profiles.push(ShellProfile {
            id: ShellProfileId::Sh,
            label: "Shell".to_string(),
            command: sh
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "/bin/sh".to_string()),
            args: Vec::new(),
            available: sh.is_some(),
            is_default: sh_default.then_some(true),
        });
    }

    if let Ok(mut guard) = PROFILE_CACHE.lock() {
        *guard = Some(CachedProfiles {
            at: Instant::now(),
            platform: platform.to_string(),
            profiles: profiles.clone(),
        });
    }

    profiles
}

/// Resolves a shell profile by ID, falling back to the platform default unless `strict` is true.
pub fn resolve_shell_profile(
    profile_id: Option<&str>,
    strict: bool,
) -> Result<ShellProfile, TerminalError> {
    let profiles = detect_shell_profiles(false);
    if let Some(id) = profile_id {
        if let Some(found) = profiles.iter().find(|p| p.id.as_str() == id && p.available) {
            return Ok(found.clone());
        }
        if strict {
            return Err(TerminalError::ShellUnavailable(id.to_string()));
        }
    }
    profiles
        .iter()
        .find(|p| p.is_default == Some(true) && p.available)
        .or_else(|| profiles.iter().find(|p| p.available))
        .cloned()
        .ok_or(TerminalError::NoSupportedShell)
}

#[cfg(windows)]
fn assign_pid_kill_on_close(pid: u32) -> Option<JobObject> {
    use std::ffi::c_void;
    const PROCESS_TERMINATE: u32 = 0x0001;
    const PROCESS_SET_QUOTA: u32 = 0x0100;

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    let job = JobObject::new_kill_on_close().ok()?;
    let handle = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid) };
    if handle.is_null() {
        return None;
    }
    let assigned = unsafe { job.assign_raw_handle(handle) };
    unsafe {
        let _ = CloseHandle(handle);
    }
    assigned.ok().map(|()| job)
}

#[cfg(not(windows))]
fn assign_pid_kill_on_close(_pid: u32) -> Option<JobObject> {
    None
}

struct SessionEntry {
    master: Box<dyn MasterPty + Send>,
    writer: Box<dyn Write + Send>,
    child: Box<dyn Child + Send + Sync>,
    _job: Option<JobObject>,
    info: TerminalSessionInfo,
    output: Arc<Mutex<BoundedOutputBuffer>>,
}

impl Drop for SessionEntry {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        // `_job` drops right after, terminating any descendants on Windows.
    }
}

struct PendingStart {
    cwd: PathBuf,
    cancelled: bool,
}

#[derive(Default)]
struct ManagerState {
    sessions: HashMap<String, SessionEntry>,
    pending_starts: HashMap<String, PendingStart>,
    shutdown_epoch: u64,
}

/// Thread-safe multi-shell interactive PTY session manager backed by `portable-pty`.
pub struct TerminalManager {
    state: Arc<Mutex<ManagerState>>,
    on_event: Option<Arc<dyn Fn(TerminalEvent) + Send + Sync>>,
}

impl Default for TerminalManager {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TerminalManager {
    fn drop(&mut self) {
        self.close_all();
    }
}

impl TerminalManager {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(ManagerState::default())),
            on_event: None,
        }
    }

    pub fn with_event_callback<F>(cb: F) -> Self
    where
        F: Fn(TerminalEvent) + Send + Sync + 'static,
    {
        Self {
            state: Arc::new(Mutex::new(ManagerState::default())),
            on_event: Some(Arc::new(cb)),
        }
    }

    /// Starts a new interactive PTY session. Returns the OS PID when available.
    pub fn start_session(&self, req: StartSessionRequest) -> Result<Option<u32>, TerminalError> {
        if req.session.is_empty() || req.session.len() > MAX_SESSION_ID_LEN {
            return Err(TerminalError::InvalidSessionId);
        }
        if !req.cwd.is_absolute() || !req.cwd.is_dir() {
            return Err(TerminalError::InvalidWorkingDirectory);
        }

        let my_epoch;
        let project_count;
        {
            let mut st = self
                .state
                .lock()
                .map_err(|_| TerminalError::Pty("state lock poisoned".to_string()))?;
            if st.sessions.contains_key(&req.session)
                || st.pending_starts.contains_key(&req.session)
            {
                return Err(TerminalError::SessionAlreadyExists);
            }
            if st.sessions.len() + st.pending_starts.len() >= MAX_SESSIONS_TOTAL {
                return Err(TerminalError::TooManySessions);
            }
            let key = normalize_cwd_key(&req.cwd);
            project_count = st
                .sessions
                .values()
                .filter(|e| normalize_cwd_key(Path::new(&e.info.cwd)) == key)
                .count();
            if project_count >= MAX_SESSIONS_PER_PROJECT {
                return Err(TerminalError::TooManyProjectSessions);
            }
            my_epoch = st.shutdown_epoch;
            st.pending_starts.insert(
                req.session.clone(),
                PendingStart {
                    cwd: req.cwd.clone(),
                    cancelled: false,
                },
            );
        }

        let spawn_result = self.spawn_pty_inner(&req, project_count, my_epoch);
        if let Ok(mut st) = self.state.lock() {
            st.pending_starts.remove(&req.session);
        }
        spawn_result
    }

    fn spawn_pty_inner(
        &self,
        req: &StartSessionRequest,
        project_count: usize,
        my_epoch: u64,
    ) -> Result<Option<u32>, TerminalError> {
        let profile = resolve_shell_profile(req.shell.as_deref(), false)?;
        let cols = clamp_size(req.cols, 80);
        let rows = clamp_size(req.rows, 24);

        let pty_system = native_pty_system();
        let pair = pty_system
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|err| TerminalError::Pty(err.to_string()))?;

        let mut cmd = CommandBuilder::new(&profile.command);
        for arg in &profile.args {
            cmd.arg(arg);
        }
        cmd.cwd(&req.cwd);
        cmd.env_clear();
        for (k, v) in build_sanitized_pty_env(std::env::vars()) {
            cmd.env(k, v);
        }
        cmd.env("TERM", "xterm-256color");

        let mut child = pair
            .slave
            .spawn_command(cmd)
            .map_err(|err| TerminalError::Pty(err.to_string()))?;
        drop(pair.slave);

        let pid = child.process_id();
        let job = pid.and_then(assign_pid_kill_on_close);
        let reader = match pair.master.try_clone_reader() {
            Ok(r) => r,
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                drop(job);
                return Err(TerminalError::Pty(err.to_string()));
            }
        };
        let writer = match pair.master.take_writer() {
            Ok(w) => w,
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                drop(job);
                return Err(TerminalError::Pty(err.to_string()));
            }
        };

        let now = now_millis();
        let label = req
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| format!("{} {}", profile.label, project_count + 1));

        let output_buf = Arc::new(Mutex::new(BoundedOutputBuffer::new(
            MAX_OUTPUT_BUFFER_BYTES,
        )));

        {
            let mut st = match self.state.lock() {
                Ok(g) => g,
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    drop(job);
                    return Err(TerminalError::Pty("state lock poisoned".to_string()));
                }
            };
            let cancelled = st
                .pending_starts
                .get(&req.session)
                .is_some_and(|p| p.cancelled)
                || st.shutdown_epoch != my_epoch;
            if cancelled {
                let _ = child.kill();
                let _ = child.wait();
                drop(job);
                return Ok(None);
            }
            st.sessions.insert(
                req.session.clone(),
                SessionEntry {
                    master: pair.master,
                    writer,
                    child,
                    _job: job,
                    info: TerminalSessionInfo {
                        session: req.session.clone(),
                        cwd: req.cwd.to_string_lossy().into_owned(),
                        shell: profile.id,
                        shell_label: profile.label.clone(),
                        label,
                        pid,
                        created_at: now,
                        last_activity_at: now,
                    },
                    output: Arc::clone(&output_buf),
                },
            );
        }

        // Background reader thread drains PTY output into the bounded buffer.
        let session_id = req.session.clone();
        let state_ref = Arc::clone(&self.state);
        let cb_opt = self.on_event.clone();
        std::thread::Builder::new()
            .name(format!("locode-pty-{session_id}"))
            .spawn(move || {
                let mut reader = reader;
                let mut buf = [0u8; 4096];
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            let bytes = &buf[..n];
                            if let Ok(mut out) = output_buf.lock() {
                                out.push(bytes);
                            }
                            if let Ok(mut st) = state_ref.lock() {
                                if let Some(entry) = st.sessions.get_mut(&session_id) {
                                    entry.info.last_activity_at = now_millis();
                                }
                            }
                            if let Some(cb) = &cb_opt {
                                cb(TerminalEvent::Output {
                                    session: session_id.clone(),
                                    text: String::from_utf8_lossy(bytes).into_owned(),
                                });
                            }
                        }
                        Err(_) => break,
                    }
                }

                let exit_code = state_ref
                    .lock()
                    .ok()
                    .and_then(|mut st| st.sessions.remove(&session_id))
                    .and_then(|mut entry| {
                        entry
                            .child
                            .try_wait()
                            .ok()
                            .flatten()
                            .map(|s| s.exit_code() as i32)
                    });

                if let Some(cb) = &cb_opt {
                    cb(TerminalEvent::Exit {
                        session: session_id,
                        exit_code,
                    });
                }
            })
            .map_err(|err| {
                // Remove under the lock and drop outside it so `child.wait()` never runs locked.
                let removed = self
                    .state
                    .lock()
                    .ok()
                    .and_then(|mut st| st.sessions.remove(&req.session));
                drop(removed);
                TerminalError::Pty(format!("failed to spawn PTY reader: {err}"))
            })?;

        Ok(pid)
    }

    pub fn write(&self, session_id: &str, data: &str) -> Result<(), TerminalError> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| TerminalError::Pty("state lock poisoned".to_string()))?;
        let Some(entry) = st.sessions.get_mut(session_id) else {
            return Ok(());
        };
        entry.info.last_activity_at = now_millis();
        entry
            .writer
            .write_all(data.as_bytes())
            .map_err(|err| TerminalError::Pty(err.to_string()))?;
        let _ = entry.writer.flush();
        Ok(())
    }

    pub fn resize(&self, session_id: &str, cols: u16, rows: u16) -> Result<(), TerminalError> {
        let st = self
            .state
            .lock()
            .map_err(|_| TerminalError::Pty("state lock poisoned".to_string()))?;
        let Some(entry) = st.sessions.get(session_id) else {
            return Ok(());
        };
        entry
            .master
            .resize(PtySize {
                rows: clamp_size(Some(rows), 24),
                cols: clamp_size(Some(cols), 80),
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|err| TerminalError::Pty(err.to_string()))?;
        Ok(())
    }

    pub fn read_output(&self, session_id: &str) -> Option<String> {
        let output_arc = self
            .state
            .lock()
            .ok()?
            .sessions
            .get(session_id)
            .map(|e| Arc::clone(&e.output))?;
        let snap = output_arc.lock().ok()?.snapshot();
        Some(snap)
    }

    pub fn list_sessions(&self, cwd: Option<&Path>) -> Vec<TerminalSessionInfo> {
        let filter_key = cwd.map(normalize_cwd_key);
        let Ok(st) = self.state.lock() else {
            return Vec::new();
        };
        let mut list: Vec<TerminalSessionInfo> = st
            .sessions
            .values()
            .filter(|entry| {
                filter_key
                    .as_deref()
                    .is_none_or(|k| normalize_cwd_key(Path::new(&entry.info.cwd)) == k)
            })
            .map(|entry| entry.info.clone())
            .collect();
        list.sort_by_key(|info| info.created_at);
        list
    }

    pub fn kill_session(&self, session_id: &str) -> bool {
        let mut killed_pending = false;
        let removed = {
            let Ok(mut st) = self.state.lock() else {
                return false;
            };
            if let Some(pending) = st.pending_starts.get_mut(session_id) {
                pending.cancelled = true;
                killed_pending = true;
            }
            st.sessions.remove(session_id)
        };
        if let Some(mut entry) = removed {
            let _ = entry.child.kill();
            let _ = entry.child.wait();
            return true;
        }
        killed_pending
    }

    pub fn kill_project_terminals(&self, cwd: &Path) -> usize {
        let key = normalize_cwd_key(cwd);
        let mut killed = 0usize;
        let to_kill: Vec<SessionEntry> = {
            let Ok(mut st) = self.state.lock() else {
                return 0;
            };
            for pending in st.pending_starts.values_mut() {
                if normalize_cwd_key(&pending.cwd) == key {
                    pending.cancelled = true;
                    killed += 1;
                }
            }
            let ids: Vec<String> = st
                .sessions
                .iter()
                .filter(|(_, e)| normalize_cwd_key(Path::new(&e.info.cwd)) == key)
                .map(|(id, _)| id.clone())
                .collect();
            ids.into_iter()
                .filter_map(|id| st.sessions.remove(&id))
                .collect()
        };
        for mut entry in to_kill {
            let _ = entry.child.kill();
            let _ = entry.child.wait();
            killed += 1;
        }
        killed
    }

    pub fn close_all(&self) -> usize {
        let (pending_count, entries): (usize, Vec<SessionEntry>) = {
            let Ok(mut st) = self.state.lock() else {
                return 0;
            };
            st.shutdown_epoch += 1;
            let p_count = st.pending_starts.len();
            for pending in st.pending_starts.values_mut() {
                pending.cancelled = true;
            }
            st.pending_starts.clear();
            let drained = st.sessions.drain().map(|(_, v)| v).collect();
            (p_count, drained)
        };
        let count = pending_count + entries.len();
        for mut entry in entries {
            let _ = entry.child.kill();
            let _ = entry.child.wait();
        }
        count
    }
}

// --- Safe listening dev-server port detection (explicit argv, no shell interpolation) ---

pub fn is_likely_dev_port(port: u16, process_name: Option<&str>) -> bool {
    if COMMON_DEV_PORTS.contains(&port) {
        return true;
    }
    if let Some(name) = process_name {
        if DEV_PROCESS_RE.is_match(name) && port >= 1024 {
            return true;
        }
    }
    false
}

pub fn format_port_url(address: &str, port: u16) -> String {
    let host = if matches!(address, "0.0.0.0" | "[::]" | "::" | "*") {
        "localhost".to_string()
    } else if address.contains(':') && !address.starts_with('[') {
        format!("[{address}]")
    } else {
        address.to_string()
    };
    format!("http://{host}:{port}")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawListeningSocket {
    pub address: String,
    pub port: u16,
    pub pid: u32,
    pub process_name: Option<String>,
}

pub fn parse_windows_netstat(output: &str) -> Vec<RawListeningSocket> {
    let mut seen = HashSet::new();
    let mut results = Vec::new();
    for raw_line in output.lines() {
        let line = raw_line.trim();
        if !line.starts_with("TCP") {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 5 {
            continue;
        }
        let local_addr = parts[1];
        let state = parts[3];
        let Ok(pid) = parts[4].parse::<u32>() else {
            continue;
        };
        if state != "LISTENING" || pid == 0 {
            continue;
        }
        let Some(colon_idx) = local_addr.rfind(':') else {
            continue;
        };
        let address = &local_addr[..colon_idx];
        let Ok(port) = local_addr[colon_idx + 1..].parse::<u16>() else {
            continue;
        };
        if port == 0 {
            continue;
        }
        let key = format!("{address}:{port}:{pid}");
        if seen.insert(key) {
            results.push(RawListeningSocket {
                address: address.to_string(),
                port,
                pid,
                process_name: None,
            });
        }
    }
    results
}

pub fn parse_tasklist_csv(output: &str) -> HashMap<u32, String> {
    let mut map = HashMap::new();
    for raw_line in output.lines() {
        let line = raw_line.trim();
        if !line.starts_with('"') {
            continue;
        }
        let cols: Vec<&str> = line.split("\",\"").map(|c| c.trim_matches('"')).collect();
        if cols.len() >= 2 {
            let name = cols[0];
            if let Ok(pid) = cols[1].parse::<u32>() {
                if !name.is_empty() && pid > 0 {
                    map.insert(pid, name.to_string());
                }
            }
        }
    }
    map
}

pub fn parse_lsof_output(output: &str) -> Vec<RawListeningSocket> {
    let mut seen = HashSet::new();
    let mut results = Vec::new();
    for line in output.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 9 {
            continue;
        }
        let process_name = parts[0];
        let Ok(pid) = parts[1].parse::<u32>() else {
            continue;
        };
        let name_col = parts[8];
        let Some(colon_idx) = name_col.rfind(':') else {
            continue;
        };
        let address = &name_col[..colon_idx];
        let Ok(port) = name_col[colon_idx + 1..].parse::<u16>() else {
            continue;
        };
        if pid == 0 || port == 0 {
            continue;
        }
        let key = format!("{address}:{port}:{pid}");
        if seen.insert(key) {
            results.push(RawListeningSocket {
                address: address.to_string(),
                port,
                pid,
                process_name: Some(process_name.to_string()),
            });
        }
    }
    results
}

async fn run_exec_file(program: &str, args: &[&str], timeout_ms: u64) -> Option<String> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    let output = tokio::time::timeout(Duration::from_millis(timeout_ms), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Detects listening TCP ports via explicit-argv OS commands without invoking a shell.
pub async fn detect_listening_ports(pids: Option<&[u32]>, timeout_ms: u64) -> Vec<ListeningPort> {
    let pid_filter: Option<HashSet<u32>> = pids
        .filter(|p| !p.is_empty())
        .map(|p| p.iter().copied().collect());
    let mut ports = Vec::new();

    #[cfg(windows)]
    {
        let Some(raw_netstat) =
            run_exec_file("netstat.exe", &["-ano", "-p", "TCP"], timeout_ms).await
        else {
            return ports;
        };
        let entries = parse_windows_netstat(&raw_netstat);
        let proc_names = if entries.is_empty() {
            HashMap::new()
        } else {
            run_exec_file("tasklist.exe", &["/FO", "CSV", "/NH"], timeout_ms)
                .await
                .map(|raw| parse_tasklist_csv(&raw))
                .unwrap_or_default()
        };

        for e in entries {
            if pid_filter.as_ref().is_some_and(|set| !set.contains(&e.pid)) {
                continue;
            }
            let process_name = proc_names.get(&e.pid).cloned();
            let is_likely = is_likely_dev_port(e.port, process_name.as_deref());
            let url = format_port_url(&e.address, e.port);
            ports.push(ListeningPort {
                port: e.port,
                address: e.address,
                pid: e.pid,
                process_name,
                protocol: "tcp".to_string(),
                is_likely_dev_server: is_likely,
                url,
            });
        }
    }

    #[cfg(not(windows))]
    {
        let Some(raw) =
            run_exec_file("lsof", &["-iTCP", "-sTCP:LISTEN", "-n", "-P"], timeout_ms).await
        else {
            return ports;
        };
        for e in parse_lsof_output(&raw) {
            if pid_filter.as_ref().is_some_and(|set| !set.contains(&e.pid)) {
                continue;
            }
            let is_likely = is_likely_dev_port(e.port, e.process_name.as_deref());
            let url = format_port_url(&e.address, e.port);
            ports.push(ListeningPort {
                port: e.port,
                address: e.address,
                pid: e.pid,
                process_name: e.process_name,
                protocol: "tcp".to_string(),
                is_likely_dev_server: is_likely,
                url,
            });
        }
    }

    ports.sort_by_key(|p| (!p.is_likely_dev_server, p.port));
    ports
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_shell_profiles_and_resolve_fallback_and_strict() {
        let profiles = detect_shell_profiles(true);
        assert!(profiles.len() >= 2);
        assert!(profiles
            .iter()
            .any(|p| p.available && p.is_default == Some(true)));

        #[cfg(windows)]
        {
            let ids: Vec<ShellProfileId> = profiles.iter().map(|p| p.id).collect();
            assert!(ids.contains(&ShellProfileId::Powershell));
            assert!(ids.contains(&ShellProfileId::Cmd));
            assert!(ids.contains(&ShellProfileId::GitBash));
            assert!(ids.contains(&ShellProfileId::Wsl));
        }

        let fallback =
            resolve_shell_profile(Some("nonexistent-shell"), false).expect("fallback profile");
        assert!(fallback.available);

        let err = resolve_shell_profile(Some("nonexistent-shell"), true)
            .expect_err("strict must reject unavailable profile");
        assert!(matches!(err, TerminalError::ShellUnavailable(_)));
    }

    #[test]
    fn parse_windows_netstat_tasklist_and_lsof_outputs() {
        let netstat_sample = [
            "Active Connections",
            "  Proto  Local Address          Foreign Address        State           PID",
            "  TCP    127.0.0.1:5173         0.0.0.0:0              LISTENING       1234",
            "  TCP    [::]:3000              [::]:0                 LISTENING       5678",
            "  TCP    127.0.0.1:5173         127.0.0.1:54321        ESTABLISHED     1234",
        ]
        .join("\r\n");
        let parsed = parse_windows_netstat(&netstat_sample);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].address, "127.0.0.1");
        assert_eq!(parsed[0].port, 5173);
        assert_eq!(parsed[0].pid, 1234);
        assert_eq!(parsed[1].address, "[::]");
        assert_eq!(parsed[1].port, 3000);
        assert_eq!(parsed[1].pid, 5678);

        let tasks = parse_tasklist_csv(
            "\"node.exe\",\"1234\",\"Console\",\"1\",\"45,120 K\"\r\n\"vite.exe\",\"5678\",\"Console\",\"1\",\"12,000 K\"",
        );
        assert_eq!(tasks.get(&1234).map(String::as_str), Some("node.exe"));
        assert_eq!(tasks.get(&5678).map(String::as_str), Some("vite.exe"));

        let lsof_sample = [
            "COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME",
            "node     4321 dev    21u  IPv4 12345      0t0  TCP 127.0.0.1:3000 (LISTEN)",
        ]
        .join("\n");
        let lsof = parse_lsof_output(&lsof_sample);
        assert_eq!(lsof.len(), 1);
        assert_eq!(lsof[0].address, "127.0.0.1");
        assert_eq!(lsof[0].port, 3000);
        assert_eq!(lsof[0].pid, 4321);
        assert_eq!(lsof[0].process_name.as_deref(), Some("node"));

        assert_eq!(format_port_url("[::]", 3000), "http://localhost:3000");
        assert_eq!(format_port_url("0.0.0.0", 5173), "http://localhost:5173");
        assert_eq!(format_port_url("::1", 8080), "http://[::1]:8080");
        assert!(is_likely_dev_port(5173, None));
        assert!(is_likely_dev_port(9999, Some("node.exe")));
        assert!(!is_likely_dev_port(80, Some("svchost.exe")));
    }

    #[test]
    fn bounded_output_buffer_retains_tail_within_limit() {
        let mut buf = BoundedOutputBuffer::new(10);
        buf.push(b"01234567");
        assert_eq!(buf.snapshot(), "01234567");
        buf.push(b"89AB");
        assert_eq!(buf.snapshot(), "23456789AB");
        buf.push(b"XYZ0123456789");
        assert_eq!(buf.snapshot(), "0123456789");
    }

    #[test]
    fn manager_rejects_invalid_session_ids_and_handles_missing_kills() {
        let mgr = TerminalManager::new();
        let err = mgr
            .start_session(StartSessionRequest {
                session: String::new(),
                cwd: std::env::temp_dir(),
                shell: None,
                label: None,
                cols: None,
                rows: None,
            })
            .expect_err("empty session id must fail");
        assert_eq!(err, TerminalError::InvalidSessionId);
        assert!(mgr.list_sessions(None).is_empty());
        assert!(!mgr.kill_session("missing"));
        assert_eq!(mgr.kill_project_terminals(&std::env::temp_dir()), 0);
        assert_eq!(mgr.close_all(), 0);
    }

    #[test]
    fn sanitized_pty_env_strips_secrets() {
        let env = build_sanitized_pty_env([
            ("PATH", "C:\\Windows"),
            ("OPENAI_API_KEY", "sk-secret"),
            ("GITHUB_TOKEN", "ghp-secret"),
            ("NODE_OPTIONS", "--inspect"),
        ]);
        assert_eq!(env.get("PATH").map(String::as_str), Some("C:\\Windows"));
        assert!(!env.contains_key("OPENAI_API_KEY"));
        assert!(!env.contains_key("GITHUB_TOKEN"));
        assert!(!env.contains_key("NODE_OPTIONS"));
    }

    #[test]
    fn pty_spawn_write_resize_read_and_kill_roundtrip() {
        let mgr = TerminalManager::new();
        let cwd = std::env::temp_dir();
        let session_id = format!("test-pty-{}", now_millis());
        let shell = if cfg!(windows) {
            Some("cmd")
        } else {
            Some("sh")
        };

        let pid = mgr
            .start_session(StartSessionRequest {
                session: session_id.clone(),
                cwd,
                shell: shell.map(String::from),
                label: Some("Unit Test Shell".to_string()),
                cols: Some(100),
                rows: Some(30),
            })
            .expect("spawn PTY session");
        assert!(pid.is_some());

        let sessions = mgr.list_sessions(None);
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].label, "Unit Test Shell");

        // Duplicate session ID must be rejected cleanly
        let dup = mgr.start_session(StartSessionRequest {
            session: session_id.clone(),
            cwd: std::env::temp_dir(),
            shell: shell.map(String::from),
            label: None,
            cols: None,
            rows: None,
        });
        assert_eq!(dup, Err(TerminalError::SessionAlreadyExists));

        mgr.resize(&session_id, 120, 40).expect("resize PTY");
        let cmd = if cfg!(windows) {
            "echo PTY_OK_TOKEN\r\n"
        } else {
            "echo PTY_OK_TOKEN\n"
        };
        mgr.write(&session_id, cmd).expect("write to PTY");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut saw_token = false;
        let mut answered_dsr = false;
        let mut resent_cmd = false;
        let mut last_output = String::new();
        while Instant::now() < deadline {
            if let Some(output) = mgr.read_output(&session_id) {
                last_output = output;
                // Windows ConPTY emits DSR (`ESC[6n`) waiting for cursor position report before flushing output.
                if !answered_dsr && last_output.contains("\u{1b}[6n") {
                    answered_dsr = true;
                    let _ = mgr.write(&session_id, "\u{1b}[1;1R");
                }
                if answered_dsr && !resent_cmd && last_output.len() > 8 {
                    resent_cmd = true;
                    let _ = mgr.write(&session_id, cmd);
                }
                if last_output.contains("PTY_OK_TOKEN") {
                    saw_token = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }

        let killed = mgr.kill_session(&session_id);
        assert!(killed, "session should be killed cleanly");
        assert!(mgr.list_sessions(None).is_empty());
        assert!(
            saw_token,
            "expected echoed PTY_OK_TOKEN from PTY output; last_output={last_output:?}"
        );
    }
}

//! Safe explicit-argv Git operations (zero shell interpolation).
//!
//! Faithful port of `desktop/git.ts` (`FP-D11`).

use crate::desktop_store::changes::{
    changes, parse_unified_hunks_diff, parse_unified_hunks_pair, DiffHunk,
};
use crate::desktop_store::workspace::{is_inside_lexical, strip_verbatim_prefix};
use crate::security::{resolve_safe_path, SecurityError};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::thread;
use std::time::{Duration, Instant};
use thiserror::Error;

const MAX_GIT_BUFFER: usize = 16 * 1024 * 1024;
const DEFAULT_GIT_TIMEOUT_MS: u64 = 15_000;
const MAX_DIFF_BYTES: usize = 1_500_000;

static STASH_REF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^stash@\{\d+\}$").expect("static regex"));
static UNBORN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^No commits yet on (.+)$").expect("static regex"));
static BRACKET_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[([^\]]+)\]\s*$").expect("static regex"));
static AHEAD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"ahead (\d+)").expect("static regex"));
static BEHIND_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"behind (\d+)").expect("static regex"));
static BINARY_DIFF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)Binary files .+ differ").expect("static regex"));
static DOC_PATH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\.(md|mdx|txt|rst)$|^docs/").expect("static regex"));
static TEST_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(^|/)(\_\_tests\_\_|tests?)/|\.(test|spec)\.[^/]+$").expect("static regex")
});
static CONFIG_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(^|/)(package(-lock)?\.json|tsconfig.*\.json|\.github/|Cargo\.(toml|lock)|tauri\.conf\.json|\.gitignore)$",
    )
    .expect("static regex")
});
static FIX_WORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(fix|bug|error|crash|guard|prevent|patch|race|leak)\b")
        .expect("static regex")
});

/// Errors emitted by Git operations.
#[derive(Debug, Error)]
pub enum GitError {
    #[error("{0}")]
    Security(#[from] SecurityError),
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    NotARepo(String),
    #[error("{0}")]
    Command(String),
    #[error("{0}")]
    Io(#[from] std::io::Error),
}

/// High-level state of a single file in `git status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GitFileState {
    Staged,
    Modified,
    Added,
    Deleted,
    Renamed,
    Copied,
    Untracked,
    Conflicted,
}

/// Single entry parsed from `git status --porcelain=v1 -z`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitStatusEntry {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orig_path: Option<String>,
    pub index_status: String,
    pub worktree_status: String,
    pub state: GitFileState,
    pub staged: bool,
    pub unstaged: bool,
}

/// Parsed branch header from `git status --branch --porcelain=v1 -z`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BranchHeader {
    pub branch: Option<String>,
    pub upstream: Option<String>,
    pub ahead: usize,
    pub behind: usize,
    pub detached: bool,
}

/// Result of [`parse_porcelain_z`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParsedPorcelain {
    pub header: BranchHeader,
    pub entries: Vec<GitStatusEntry>,
}

/// Aggregate entry counts in [`GitStatus`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitStatusCounts {
    pub staged: usize,
    pub unstaged: usize,
    pub untracked: usize,
    pub conflicted: usize,
    pub total: usize,
}

/// Summary metadata for a repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitRepoInfo {
    pub is_repo: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    pub detached: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
    pub ahead: usize,
    pub behind: usize,
    pub has_commits: bool,
    pub is_clean: bool,
}

/// Full working tree and index status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitStatus {
    pub is_repo: bool,
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
    pub ahead: usize,
    pub behind: usize,
    pub detached: bool,
    pub has_commits: bool,
    pub entries: Vec<GitStatusEntry>,
    pub staged: Vec<GitStatusEntry>,
    pub unstaged: Vec<GitStatusEntry>,
    pub untracked: Vec<GitStatusEntry>,
    pub conflicted: Vec<GitStatusEntry>,
    pub counts: GitStatusCounts,
}

/// Branch record returned by [`branches`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitBranch {
    pub name: String,
    pub current: bool,
    pub remote: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
}

/// Listing of local and remote branches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitBranches {
    pub is_repo: bool,
    pub current: Option<String>,
    pub local: Vec<GitBranch>,
    pub remote: Vec<GitBranch>,
}

/// Options for [`diff`].
#[derive(Debug, Clone, Default)]
pub struct DiffOptions {
    pub staged: bool,
    pub context: Option<usize>,
    pub max_bytes: Option<usize>,
}

/// Parsed diff output returned by [`diff`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitDiffResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub staged: bool,
    pub raw: String,
    pub added: usize,
    pub removed: usize,
    pub hunks: Vec<DiffHunk>,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary: Option<bool>,
}

/// Options for [`log`].
#[derive(Debug, Clone, Default)]
pub struct LogOptions {
    pub limit: Option<usize>,
    pub path: Option<String>,
    pub git_ref: Option<String>,
}

/// Single commit record returned by [`log`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitCommit {
    pub hash: String,
    pub short_hash: String,
    pub author: String,
    pub email: String,
    pub date: String,
    pub subject: String,
    pub parents: Vec<String>,
}

/// Result of [`commit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CommitResult {
    pub hash: String,
    pub short_hash: String,
    pub summary: String,
}

/// Result of [`checkout`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckoutResult {
    pub branch: String,
    pub created: bool,
}

/// Stash entry returned by [`stashes`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GitStash {
    pub r#ref: String,
    pub hash: String,
    pub message: String,
    pub date: String,
}

/// Result of [`stash_save`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StashSaveResult {
    pub created: bool,
    pub stashes: Vec<GitStash>,
    pub message: String,
}

/// Result of [`stash_pop`], [`stash_apply`], and [`stash_drop`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StashActionResult {
    pub stashes: Vec<GitStash>,
    pub message: String,
}

/// Result of [`init`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitResult {
    pub initialized: bool,
    pub path: String,
}

struct ExecResult {
    stdout: String,
    stderr: String,
    exit_code: i32,
}

fn assert_directory(root: &Path) -> Result<PathBuf, GitError> {
    let s = root.to_string_lossy();
    if !root.is_absolute() || s.contains('\0') {
        return Err(GitError::InvalidInput(
            "Open a valid project folder.".into(),
        ));
    }
    let meta = fs::metadata(root)?;
    if !meta.is_dir() {
        return Err(GitError::InvalidInput(
            "Open a valid project folder.".into(),
        ));
    }
    Ok(strip_verbatim_prefix(&fs::canonicalize(root)?))
}

fn validate_branch_name(name: &str) -> Result<String, GitError> {
    let trimmed = name.trim();
    let bad_char = trimmed.chars().any(|c| {
        let code = c as u32;
        code <= 0x20 || code == 0x7f || matches!(c, '~' | '^' | ':' | '?' | '*' | '[' | '\\')
    });
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.ends_with('/')
        || trimmed.ends_with('.')
        || trimmed.ends_with(".lock")
        || trimmed.contains("..")
        || trimmed.contains("@{")
        || bad_char
    {
        return Err(GitError::InvalidInput(format!(
            "Invalid git branch name: \"{name}\""
        )));
    }
    Ok(trimmed.to_string())
}

fn validate_revspec(name: &str) -> Result<String, GitError> {
    let trimmed = name.trim();
    let bad_char = trimmed.chars().any(|c| {
        let code = c as u32;
        code <= 0x20 || code == 0x7f || matches!(c, ':' | '?' | '*' | '[' | '\\')
    });
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.contains("..")
        || trimmed.contains("@{")
        || bad_char
    {
        return Err(GitError::InvalidInput(format!(
            "Invalid git revision: \"{name}\""
        )));
    }
    Ok(trimmed.to_string())
}

fn validate_stash_ref(stash_ref: &str) -> Result<String, GitError> {
    let trimmed = stash_ref.trim();
    if !STASH_REF_RE.is_match(trimmed) {
        return Err(GitError::InvalidInput(format!(
            "Invalid stash reference: \"{stash_ref}\""
        )));
    }
    Ok(trimmed.to_string())
}

fn normalize_git_path(root_real: &Path, rel_or_abs: &str) -> Result<String, GitError> {
    if rel_or_abs.is_empty() || rel_or_abs.contains('\0') {
        return Err(GitError::InvalidInput("Invalid file path.".into()));
    }
    if Path::new(rel_or_abs).is_absolute() || rel_or_abs.contains(':') {
        return Err(GitError::InvalidInput(
            "File path must be relative to the project.".into(),
        ));
    }
    let full = strip_verbatim_prefix(&resolve_safe_path(rel_or_abs, root_real, false)?);
    if !is_inside_lexical(&full, root_real) {
        return Err(GitError::InvalidInput(
            "File path escapes the project workspace.".into(),
        ));
    }
    let rel = full
        .strip_prefix(root_real)
        .map_err(|_| GitError::InvalidInput("File path escapes the project workspace.".into()))?
        .to_string_lossy()
        .replace('\\', "/");
    if rel.is_empty() || rel == "." {
        return Err(GitError::InvalidInput("Invalid file path.".into()));
    }
    Ok(rel)
}

fn read_bounded<R: Read>(mut reader: R, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < cap {
                    let take = (cap - out.len()).min(n);
                    out.extend_from_slice(&buf[..take]);
                }
            }
            Err(_) => break,
        }
    }
    out
}

fn run_git_raw(
    cwd: &Path,
    args: &[String],
    stdin_data: Option<&str>,
    timeout_ms: Option<u64>,
    allow_failure: bool,
) -> Result<ExecResult, GitError> {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .current_dir(cwd)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("LC_ALL", "C")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|err| GitError::Command(format!("Failed to execute git: {err}")))?;

    if let Some(data) = stdin_data {
        if let Some(mut stdin_pipe) = child.stdin.take() {
            let owned = data.as_bytes().to_vec();
            thread::spawn(move || {
                let _ = stdin_pipe.write_all(&owned);
            });
        }
    }

    let stdout_handle = child
        .stdout
        .take()
        .map(|s| thread::spawn(move || read_bounded(s, MAX_GIT_BUFFER)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|s| thread::spawn(move || read_bounded(s, MAX_GIT_BUFFER)));

    let deadline =
        Instant::now() + Duration::from_millis(timeout_ms.unwrap_or(DEFAULT_GIT_TIMEOUT_MS));
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(GitError::Command("Git command timed out.".into()));
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(err) => {
                let _ = child.kill();
                return Err(GitError::Command(format!("Git wait error: {err}")));
            }
        }
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
    let exit_code = status.code().unwrap_or(1);

    if status.success() || allow_failure {
        return Ok(ExecResult {
            stdout,
            stderr,
            exit_code,
        });
    }

    let detail = if !stderr.trim().is_empty() {
        stderr.trim().to_string()
    } else if !stdout.trim().is_empty() {
        stdout.trim().to_string()
    } else {
        "Git command failed.".to_string()
    };
    Err(GitError::Command(detail))
}

fn resolve_repo_root(root: &Path) -> Option<PathBuf> {
    let root_real = assert_directory(root).ok()?;
    let args = vec!["rev-parse".to_string(), "--show-toplevel".to_string()];
    let res = run_git_raw(&root_real, &args, None, None, true).ok()?;
    if res.exit_code != 0 {
        return None;
    }
    let top = res.stdout.trim();
    if top.is_empty() {
        return None;
    }
    let top_path = PathBuf::from(top);
    Some(
        fs::canonicalize(&top_path)
            .map(|p| strip_verbatim_prefix(&p))
            .unwrap_or_else(|_| strip_verbatim_prefix(&top_path)),
    )
}

fn require_repo_root(root: &Path) -> Result<PathBuf, GitError> {
    resolve_repo_root(root)
        .ok_or_else(|| GitError::NotARepo("Current folder is not a Git repository.".into()))
}

fn has_any_commit(repo_root: &Path) -> bool {
    let args = vec![
        "rev-parse".to_string(),
        "--verify".to_string(),
        "HEAD".to_string(),
    ];
    run_git_raw(repo_root, &args, None, None, true)
        .map(|r| r.exit_code == 0)
        .unwrap_or(false)
}

fn classify_status_entry(x: char, y: char) -> GitFileState {
    if x == '?' && y == '?' {
        return GitFileState::Untracked;
    }
    if x == 'U' || y == 'U' || (x == 'A' && y == 'A') || (x == 'D' && y == 'D') {
        return GitFileState::Conflicted;
    }
    if x == 'R' || y == 'R' {
        return GitFileState::Renamed;
    }
    if x == 'C' || y == 'C' {
        return GitFileState::Copied;
    }
    if x == 'D' || y == 'D' {
        return GitFileState::Deleted;
    }
    if x == 'A' {
        return GitFileState::Added;
    }
    if x != ' ' && y == ' ' {
        return GitFileState::Staged;
    }
    GitFileState::Modified
}

/// Parses the `## ...` branch header line from `git status --branch --porcelain=v1 -z`.
pub fn parse_branch_header(header: &str) -> BranchHeader {
    let text = header.strip_prefix("##").unwrap_or(header).trim();
    if text.is_empty() {
        return BranchHeader::default();
    }
    if text.starts_with("HEAD (no branch)") {
        return BranchHeader {
            detached: true,
            ..Default::default()
        };
    }
    if let Some(caps) = UNBORN_RE.captures(text) {
        return BranchHeader {
            branch: caps.get(1).map(|m| m.as_str().trim().to_string()),
            ..Default::default()
        };
    }
    let mut ahead = 0usize;
    let mut behind = 0usize;
    let core = if let Some(m) = BRACKET_RE.find(text) {
        let bracket = BRACKET_RE
            .captures(text)
            .and_then(|c| c.get(1))
            .map(|c| c.as_str())
            .unwrap_or("");
        if let Some(a) = AHEAD_RE.captures(bracket).and_then(|c| c.get(1)) {
            ahead = a.as_str().parse().unwrap_or(0);
        }
        if let Some(b) = BEHIND_RE.captures(bracket).and_then(|c| c.get(1)) {
            behind = b.as_str().parse().unwrap_or(0);
        }
        text[..m.start()].trim()
    } else {
        text
    };
    let mut parts = core.splitn(2, "...");
    let branch = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let upstream = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    BranchHeader {
        branch,
        upstream,
        ahead,
        behind,
        detached: false,
    }
}

/// Parses NUL-delimited output from `git status --porcelain=v1 -z --branch`.
pub fn parse_porcelain_z(stdout: &str) -> ParsedPorcelain {
    let tokens: Vec<&str> = stdout.split('\0').collect();
    let mut header = BranchHeader::default();
    let mut entries = Vec::new();
    let mut i = 0usize;

    if let Some(first) = tokens.first() {
        if first.starts_with("## ") {
            header = parse_branch_header(first);
            i = 1;
        }
    }

    while i < tokens.len() {
        let rec = tokens[i];
        i += 1;
        if rec.len() < 4 {
            continue;
        }
        let mut chars = rec.chars();
        let x = chars.next().unwrap_or(' ');
        let y = chars.next().unwrap_or(' ');
        let _sep = chars.next();
        let path = chars.as_str().replace('\\', "/");

        let mut orig_path = None;
        if x == 'R' || x == 'C' || y == 'R' || y == 'C' {
            if let Some(orig) = tokens.get(i) {
                i += 1;
                if !orig.is_empty() {
                    orig_path = Some(orig.replace('\\', "/"));
                }
            }
        }

        let state = classify_status_entry(x, y);
        let staged = x != ' ' && x != '?';
        let unstaged = y != ' ' && y != '?';
        entries.push(GitStatusEntry {
            path,
            orig_path,
            index_status: x.to_string(),
            worktree_status: y.to_string(),
            state,
            staged,
            unstaged,
        });
    }

    ParsedPorcelain { header, entries }
}

// ============================================================================
// Public Git API (explicit-argv, zero shell interpolation)
// ============================================================================

/// Returns high-level repository metadata (gracefully handles non-git folders).
pub fn info(root: &Path) -> Result<GitRepoInfo, GitError> {
    let Some(repo_root) = resolve_repo_root(root) else {
        return Ok(GitRepoInfo {
            is_repo: false,
            root: None,
            branch: None,
            head: None,
            detached: false,
            upstream: None,
            ahead: 0,
            behind: 0,
            has_commits: false,
            is_clean: true,
        });
    };
    let st = status(&repo_root)?;
    let commits = has_any_commit(&repo_root);
    let head_args = vec![
        "rev-parse".to_string(),
        "--short".to_string(),
        "HEAD".to_string(),
    ];
    let head = run_git_raw(&repo_root, &head_args, None, None, true)
        .ok()
        .filter(|r| r.exit_code == 0)
        .map(|r| r.stdout.trim().to_string());
    Ok(GitRepoInfo {
        is_repo: true,
        root: Some(repo_root.to_string_lossy().to_string()),
        branch: st.branch,
        head,
        detached: st.detached,
        upstream: st.upstream,
        ahead: st.ahead,
        behind: st.behind,
        has_commits: commits,
        is_clean: st.counts.total == 0,
    })
}

/// Returns working tree and index status (gracefully handles non-git folders).
pub fn status(root: &Path) -> Result<GitStatus, GitError> {
    let Some(repo_root) = resolve_repo_root(root) else {
        return Ok(GitStatus {
            is_repo: false,
            branch: None,
            upstream: None,
            ahead: 0,
            behind: 0,
            detached: false,
            has_commits: false,
            entries: Vec::new(),
            staged: Vec::new(),
            unstaged: Vec::new(),
            untracked: Vec::new(),
            conflicted: Vec::new(),
            counts: GitStatusCounts::default(),
        });
    };
    let args = vec![
        "status".to_string(),
        "--porcelain=v1".to_string(),
        "-z".to_string(),
        "-uall".to_string(),
        "--branch".to_string(),
    ];
    let res = run_git_raw(&repo_root, &args, None, None, false)?;
    let commits = has_any_commit(&repo_root);
    let parsed = parse_porcelain_z(&res.stdout);

    let staged: Vec<GitStatusEntry> = parsed
        .entries
        .iter()
        .filter(|e| e.staged && e.state != GitFileState::Conflicted)
        .cloned()
        .collect();
    let unstaged: Vec<GitStatusEntry> = parsed
        .entries
        .iter()
        .filter(|e| e.unstaged && e.state != GitFileState::Conflicted)
        .cloned()
        .collect();
    let untracked: Vec<GitStatusEntry> = parsed
        .entries
        .iter()
        .filter(|e| e.state == GitFileState::Untracked)
        .cloned()
        .collect();
    let conflicted: Vec<GitStatusEntry> = parsed
        .entries
        .iter()
        .filter(|e| e.state == GitFileState::Conflicted)
        .cloned()
        .collect();
    let counts = GitStatusCounts {
        staged: staged.len(),
        unstaged: unstaged.len(),
        untracked: untracked.len(),
        conflicted: conflicted.len(),
        total: parsed.entries.len(),
    };

    Ok(GitStatus {
        is_repo: true,
        branch: parsed.header.branch,
        upstream: parsed.header.upstream,
        ahead: parsed.header.ahead,
        behind: parsed.header.behind,
        detached: parsed.header.detached,
        has_commits: commits,
        entries: parsed.entries,
        staged,
        unstaged,
        untracked,
        conflicted,
        counts,
    })
}

/// Lists local and remote branches (including unborn HEAD branch).
pub fn branches(root: &Path) -> Result<GitBranches, GitError> {
    let Some(repo_root) = resolve_repo_root(root) else {
        return Ok(GitBranches {
            is_repo: false,
            current: None,
            local: Vec::new(),
            remote: Vec::new(),
        });
    };
    let args = vec![
        "for-each-ref".to_string(),
        "--format=%(HEAD)%00%(refname)%00%(refname:short)%00%(upstream:short)%00%(objectname:short)%00%(contents:subject)".to_string(),
        "refs/heads".to_string(),
        "refs/remotes".to_string(),
    ];
    let res = run_git_raw(&repo_root, &args, None, None, true)?;
    let mut local = Vec::new();
    let mut remote = Vec::new();
    let mut current: Option<String> = None;

    if res.exit_code == 0 {
        for raw_line in res.stdout.split('\n') {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\0').collect();
            if parts.len() < 3 {
                continue;
            }
            let head_mark = parts[0];
            let refname = parts[1];
            let short_name = parts[2];
            if refname.is_empty() || short_name.is_empty() || refname.ends_with("/HEAD") {
                continue;
            }
            let is_current = head_mark == "*";
            if is_current {
                current = Some(short_name.to_string());
            }
            let entry = GitBranch {
                name: short_name.to_string(),
                current: is_current,
                remote: refname.starts_with("refs/remotes/"),
                upstream: parts
                    .get(3)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
                commit: parts
                    .get(4)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
                subject: parts
                    .get(5)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
            };
            if entry.remote {
                remote.push(entry);
            } else {
                local.push(entry);
            }
        }
    }

    if current.is_none() {
        let sym_args = vec![
            "symbolic-ref".to_string(),
            "--short".to_string(),
            "HEAD".to_string(),
        ];
        if let Ok(sym) = run_git_raw(&repo_root, &sym_args, None, None, true) {
            if sym.exit_code == 0 && !sym.stdout.trim().is_empty() {
                let name = sym.stdout.trim().to_string();
                if !local.iter().any(|b| b.name == name) {
                    local.insert(
                        0,
                        GitBranch {
                            name: name.clone(),
                            current: true,
                            remote: false,
                            upstream: None,
                            commit: None,
                            subject: None,
                        },
                    );
                }
                current = Some(name);
            }
        }
    }

    Ok(GitBranches {
        is_repo: true,
        current,
        local,
        remote,
    })
}

/// Switches branches or creates a new branch with strict ref validation.
pub fn checkout(
    root: &Path,
    name: &str,
    create: bool,
    start_point: Option<&str>,
) -> Result<CheckoutResult, GitError> {
    let repo_root = require_repo_root(root)?;
    let branch = validate_branch_name(name)?;
    let mut args = if create {
        vec!["checkout".to_string(), "-b".to_string(), branch.clone()]
    } else {
        vec!["checkout".to_string(), branch.clone()]
    };
    if create {
        if let Some(sp) = start_point {
            args.push(validate_revspec(sp)?);
        }
    }
    run_git_raw(&repo_root, &args, None, None, false)?;
    Ok(CheckoutResult {
        branch,
        created: create,
    })
}

/// Computes a parsed unified diff (including synthesized diff for single untracked files).
pub fn diff(
    root: &Path,
    path: Option<&str>,
    options: &DiffOptions,
) -> Result<GitDiffResult, GitError> {
    let repo_root = require_repo_root(root)?;
    let context = options.context.unwrap_or(3).min(20);
    let max_bytes = options
        .max_bytes
        .unwrap_or(MAX_DIFF_BYTES)
        .clamp(1024, MAX_GIT_BUFFER);
    let safe_path = match path {
        Some(p) => Some(normalize_git_path(&repo_root, p)?),
        None => None,
    };

    let mut args = vec![
        "diff".to_string(),
        "--no-color".to_string(),
        "--no-ext-diff".to_string(),
        format!("-U{context}"),
    ];
    if options.staged {
        args.push("--cached".to_string());
    }
    if let Some(ref sp) = safe_path {
        args.push("--".to_string());
        args.push(sp.clone());
    }

    let res = run_git_raw(&repo_root, &args, None, None, true)?;
    let mut raw = res.stdout;

    if raw.trim().is_empty() && !options.staged {
        if let Some(ref sp) = safe_path {
            let st = status(&repo_root)?;
            if st
                .entries
                .iter()
                .any(|e| e.path == *sp && e.state == GitFileState::Untracked)
            {
                let full = strip_verbatim_prefix(&resolve_safe_path(sp, &repo_root, false)?);
                let info = fs::symlink_metadata(&full)?;
                if info.is_file()
                    && !info.file_type().is_symlink()
                    && (info.len() as usize) <= max_bytes
                {
                    let bytes = fs::read(&full)?;
                    if bytes.contains(&0) {
                        return Ok(GitDiffResult {
                            path: Some(sp.clone()),
                            staged: options.staged,
                            raw: String::new(),
                            added: 0,
                            removed: 0,
                            hunks: Vec::new(),
                            truncated: false,
                            binary: Some(true),
                        });
                    }
                    let text = String::from_utf8_lossy(&bytes).replace("\r\n", "\n");
                    let patch = changes("", &text);
                    let hunks = parse_unified_hunks_pair("", &text);
                    let mut raw_lines = vec![
                        format!("diff --git a/{sp} b/{sp}"),
                        "new file mode 100644".to_string(),
                        "--- /dev/null".to_string(),
                        format!("+++ b/{sp}"),
                    ];
                    for h in &hunks {
                        raw_lines.push(h.header.clone());
                        raw_lines.extend(h.lines.iter().cloned());
                    }
                    return Ok(GitDiffResult {
                        path: Some(sp.clone()),
                        staged: options.staged,
                        raw: raw_lines.join("\n"),
                        added: patch.as_ref().map(|p| p.added).unwrap_or(0),
                        removed: 0,
                        hunks,
                        truncated: patch.as_ref().is_some_and(|p| p.truncated),
                        binary: None,
                    });
                }
            }
        }
    }

    let mut truncated = false;
    if raw.len() > max_bytes {
        let mut end = max_bytes;
        while end > 0 && !raw.is_char_boundary(end) {
            end -= 1;
        }
        raw.truncate(end);
        truncated = true;
    }

    let hunks = parse_unified_hunks_diff(&raw);
    let added = hunks.iter().map(|h| h.added).sum();
    let removed = hunks.iter().map(|h| h.removed).sum();
    let binary = BINARY_DIFF_RE.is_match(&raw);

    Ok(GitDiffResult {
        path: safe_path,
        staged: options.staged,
        raw,
        added,
        removed,
        hunks,
        truncated,
        binary: binary.then_some(true),
    })
}

/// Returns recent commits (empty vector for non-git folders or unborn repos).
pub fn log(root: &Path, options: &LogOptions) -> Result<Vec<GitCommit>, GitError> {
    let Some(repo_root) = resolve_repo_root(root) else {
        return Ok(Vec::new());
    };
    let limit = options.limit.unwrap_or(50).clamp(1, 500);
    let mut args = vec![
        "log".to_string(),
        "-n".to_string(),
        limit.to_string(),
        "--format=%H%x00%h%x00%an%x00%ae%x00%aI%x00%s%x00%P%x1e".to_string(),
    ];
    if let Some(ref r) = options.git_ref {
        args.push(validate_revspec(r)?);
    }
    if let Some(ref p) = options.path {
        args.push("--".to_string());
        args.push(normalize_git_path(&repo_root, p)?);
    }
    let res = run_git_raw(&repo_root, &args, None, None, true)?;
    if res.exit_code != 0 || res.stdout.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut commits = Vec::new();
    for record in res.stdout.split('\x1e') {
        let trimmed = record.trim_start_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\0').collect();
        let hash = parts.first().copied().unwrap_or("");
        if hash.is_empty() {
            continue;
        }
        let short_hash = parts
            .get(1)
            .copied()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| hash.chars().take(7).collect());
        let parents = parts
            .get(6)
            .copied()
            .map(|p| p.split_whitespace().map(str::to_string).collect())
            .unwrap_or_default();
        commits.push(GitCommit {
            hash: hash.to_string(),
            short_hash,
            author: parts.get(2).copied().unwrap_or("").to_string(),
            email: parts.get(3).copied().unwrap_or("").to_string(),
            date: parts.get(4).copied().unwrap_or("").to_string(),
            subject: parts.get(5).copied().unwrap_or("").to_string(),
            parents,
        });
    }
    Ok(commits)
}

/// Stages specified workspace-relative paths.
pub fn stage(root: &Path, paths: &[&str]) -> Result<GitStatus, GitError> {
    let repo_root = require_repo_root(root)?;
    if paths.is_empty() {
        return status(&repo_root);
    }
    let mut args = vec!["add".to_string(), "--".to_string()];
    for p in paths {
        args.push(normalize_git_path(&repo_root, p)?);
    }
    run_git_raw(&repo_root, &args, None, None, false)?;
    status(&repo_root)
}

/// Unstages specified workspace-relative paths (handles unborn HEAD cleanly).
pub fn unstage(root: &Path, paths: &[&str]) -> Result<GitStatus, GitError> {
    let repo_root = require_repo_root(root)?;
    if paths.is_empty() {
        return status(&repo_root);
    }
    let mut args = if has_any_commit(&repo_root) {
        vec!["reset".to_string(), "HEAD".to_string(), "--".to_string()]
    } else {
        vec!["rm".to_string(), "--cached".to_string(), "--".to_string()]
    };
    for p in paths {
        args.push(normalize_git_path(&repo_root, p)?);
    }
    run_git_raw(&repo_root, &args, None, None, false)?;
    status(&repo_root)
}

/// Stages all working-tree changes (`git add -A`).
pub fn stage_all(root: &Path) -> Result<GitStatus, GitError> {
    let repo_root = require_repo_root(root)?;
    let args = vec!["add".to_string(), "-A".to_string()];
    run_git_raw(&repo_root, &args, None, None, false)?;
    status(&repo_root)
}

/// Unstages all staged changes (handles unborn HEAD cleanly).
pub fn unstage_all(root: &Path) -> Result<GitStatus, GitError> {
    let repo_root = require_repo_root(root)?;
    if has_any_commit(&repo_root) {
        let args = vec![
            "reset".to_string(),
            "HEAD".to_string(),
            "--".to_string(),
            ".".to_string(),
        ];
        run_git_raw(&repo_root, &args, None, None, false)?;
    } else {
        let args = vec![
            "rm".to_string(),
            "-r".to_string(),
            "--cached".to_string(),
            "--".to_string(),
            ".".to_string(),
        ];
        let _ = run_git_raw(&repo_root, &args, None, None, true)?;
    }
    status(&repo_root)
}

/// Creates a commit by passing the message through stdin (`-F -`).
pub fn commit(
    root: &Path,
    message: &str,
    amend: bool,
    allow_empty: bool,
) -> Result<CommitResult, GitError> {
    let repo_root = require_repo_root(root)?;
    let trimmed = message.trim();
    if trimmed.is_empty() && !amend {
        return Err(GitError::InvalidInput("Enter a commit message.".into()));
    }
    let mut args = vec!["commit".to_string()];
    if amend {
        args.push("--amend".to_string());
    }
    if allow_empty {
        args.push("--allow-empty".to_string());
    }
    let stdin_data = if !trimmed.is_empty() {
        args.push("-F".to_string());
        args.push("-".to_string());
        Some(trimmed)
    } else {
        args.push("--no-edit".to_string());
        None
    };

    let res = run_git_raw(&repo_root, &args, stdin_data, None, false)?;
    let head = run_git_raw(
        &repo_root,
        &["rev-parse".to_string(), "HEAD".to_string()],
        None,
        None,
        false,
    )?;
    let hash = head.stdout.trim().to_string();
    let short_hash: String = hash.chars().take(7).collect();
    let summary = res
        .stdout
        .trim()
        .lines()
        .next()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Committed {short_hash}"));
    Ok(CommitResult {
        hash,
        short_hash,
        summary,
    })
}

/// Discards unstaged working-tree changes for the specified paths (`git checkout -- ...`).
pub fn discard(root: &Path, paths: &[&str]) -> Result<GitStatus, GitError> {
    let repo_root = require_repo_root(root)?;
    if paths.is_empty() {
        return status(&repo_root);
    }
    let mut args = vec!["checkout".to_string(), "--".to_string()];
    for p in paths {
        args.push(normalize_git_path(&repo_root, p)?);
    }
    run_git_raw(&repo_root, &args, None, None, false)?;
    status(&repo_root)
}

/// Lists all stashes (empty vector for non-git folders).
pub fn stashes(root: &Path) -> Result<Vec<GitStash>, GitError> {
    let Some(repo_root) = resolve_repo_root(root) else {
        return Ok(Vec::new());
    };
    let args = vec![
        "stash".to_string(),
        "list".to_string(),
        "--format=%gd%x00%H%x00%gs%x00%aI%x1e".to_string(),
    ];
    let res = run_git_raw(&repo_root, &args, None, None, true)?;
    if res.exit_code != 0 || res.stdout.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for record in res.stdout.split('\x1e') {
        let trimmed = record.trim_start_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\0').collect();
        let stash_ref = parts.first().copied().unwrap_or("");
        if stash_ref.is_empty() {
            continue;
        }
        out.push(GitStash {
            r#ref: stash_ref.to_string(),
            hash: parts.get(1).copied().unwrap_or("").to_string(),
            message: parts.get(2).copied().unwrap_or("").to_string(),
            date: parts.get(3).copied().unwrap_or("").to_string(),
        });
    }
    Ok(out)
}

/// Saves working tree changes to the stash stack.
pub fn stash_save(
    root: &Path,
    message: Option<&str>,
    include_untracked: bool,
) -> Result<StashSaveResult, GitError> {
    let repo_root = require_repo_root(root)?;
    let mut args = vec!["stash".to_string(), "push".to_string()];
    if include_untracked {
        args.push("-u".to_string());
    }
    if let Some(msg) = message.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("-m".to_string());
        args.push(msg.to_string());
    }
    let res = run_git_raw(&repo_root, &args, None, None, false)?;
    let combined = format!("{}\n{}", res.stdout, res.stderr);
    let created = !combined
        .to_ascii_lowercase()
        .contains("no local changes to save");
    let list = stashes(&repo_root)?;
    let out_msg = if created {
        combined
            .trim()
            .lines()
            .next()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| "Saved stash.".to_string())
    } else {
        "No local changes to save.".to_string()
    };
    Ok(StashSaveResult {
        created,
        stashes: list,
        message: out_msg,
    })
}

/// Pops a stash entry (validates `stash@{N}` reference when provided).
pub fn stash_pop(root: &Path, stash_ref: Option<&str>) -> Result<StashActionResult, GitError> {
    let repo_root = require_repo_root(root)?;
    let mut args = vec!["stash".to_string(), "pop".to_string()];
    if let Some(r) = stash_ref {
        args.push(validate_stash_ref(r)?);
    }
    let res = run_git_raw(&repo_root, &args, None, None, false)?;
    let list = stashes(&repo_root)?;
    let message = res
        .stdout
        .trim()
        .lines()
        .next()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| "Popped stash.".to_string());
    Ok(StashActionResult {
        stashes: list,
        message,
    })
}

/// Applies a stash entry without dropping it (validates `stash@{N}` reference when provided).
pub fn stash_apply(root: &Path, stash_ref: Option<&str>) -> Result<StashActionResult, GitError> {
    let repo_root = require_repo_root(root)?;
    let mut args = vec!["stash".to_string(), "apply".to_string()];
    if let Some(r) = stash_ref {
        args.push(validate_stash_ref(r)?);
    }
    let res = run_git_raw(&repo_root, &args, None, None, false)?;
    let list = stashes(&repo_root)?;
    let message = res
        .stdout
        .trim()
        .lines()
        .next()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| "Applied stash.".to_string());
    Ok(StashActionResult {
        stashes: list,
        message,
    })
}

/// Drops a specific stash entry after validating `stash@{N}`.
pub fn stash_drop(root: &Path, stash_ref: &str) -> Result<StashActionResult, GitError> {
    let repo_root = require_repo_root(root)?;
    let safe_ref = validate_stash_ref(stash_ref)?;
    let args = vec!["stash".to_string(), "drop".to_string(), safe_ref.clone()];
    let res = run_git_raw(&repo_root, &args, None, None, false)?;
    let list = stashes(&repo_root)?;
    let message = res
        .stdout
        .trim()
        .lines()
        .next()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Dropped {safe_ref}."));
    Ok(StashActionResult {
        stashes: list,
        message,
    })
}

/// Initializes a new Git repository at `root` (idempotent if already a repo root).
pub fn init(root: &Path) -> Result<InitResult, GitError> {
    let root_real = assert_directory(root)?;
    if let Some(existing) = resolve_repo_root(&root_real) {
        let same = if cfg!(windows) {
            existing
                .to_string_lossy()
                .eq_ignore_ascii_case(&root_real.to_string_lossy())
        } else {
            existing == root_real
        };
        if same {
            return Ok(InitResult {
                initialized: false,
                path: root_real.to_string_lossy().to_string(),
            });
        }
    }
    run_git_raw(&root_real, &["init".to_string()], None, None, false)?;
    Ok(InitResult {
        initialized: true,
        path: root_real.to_string_lossy().to_string(),
    })
}

/// Deterministic conventional-commit message derived from staged git status.
/// Safe offline fallback when no local model is loaded or generation fails.
pub fn summarize_staged_diff_for_commit(root: &Path) -> Result<String, GitError> {
    let st = status(root)?;
    if !st.is_repo {
        return Err(GitError::NotARepo(
            "Current folder is not a Git repository.".into(),
        ));
    }
    let staged = &st.staged;
    if staged.is_empty() {
        return Ok("chore: update workspace files".to_string());
    }

    let paths: Vec<&str> = staged.iter().map(|e| e.path.as_str()).collect();
    let all_added = staged.iter().all(|e| e.state == GitFileState::Added);
    let all_deleted = staged.iter().all(|e| e.state == GitFileState::Deleted);
    let all_docs = paths.iter().all(|p| DOC_PATH_RE.is_match(p));
    let all_tests = paths.iter().all(|p| TEST_PATH_RE.is_match(p));
    let all_config = paths.iter().all(|p| CONFIG_PATH_RE.is_match(p));

    let mut prefix = "chore";
    if all_docs {
        prefix = "docs";
    } else if all_tests {
        prefix = "test";
    } else if all_config {
        prefix = "chore";
    } else if all_added {
        prefix = "feat";
    } else if all_deleted {
        prefix = "chore";
    } else if let Ok(d) = diff(
        root,
        None,
        &DiffOptions {
            staged: true,
            context: Some(0),
            max_bytes: Some(64_000),
        },
    ) {
        if !d.raw.is_empty() && FIX_WORD_RE.is_match(&d.raw) {
            prefix = "fix";
        } else if d.added > d.removed * 2 && d.added >= 10 {
            prefix = "feat";
        }
    }

    fn label(p: &str) -> &str {
        p.rsplit('/').next().unwrap_or(p)
    }
    let msg = if staged.len() == 1 {
        let entry = &staged[0];
        let verb = match entry.state {
            GitFileState::Added => "add",
            GitFileState::Deleted => "remove",
            GitFileState::Renamed => "rename",
            _ => "update",
        };
        format!("{prefix}: {verb} {}", label(&entry.path))
    } else {
        let shown: Vec<&str> = paths.iter().take(3).map(|p| label(p)).collect();
        let extra = if paths.len() > 3 {
            format!(" +{} more", paths.len() - 3)
        } else {
            String::new()
        };
        let action = if all_added {
            "add"
        } else if all_deleted {
            "remove"
        } else {
            "update"
        };
        format!("{prefix}: {action} {}{extra}", shown.join(", "))
    };

    Ok(msg.chars().take(72).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static GIT_TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let seq = GIT_TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "locode-git-test-{label}-{}-{nonce}-{seq}",
                std::process::id()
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

    fn git_cfg(cwd: &Path, args: &[&str]) {
        let status = Command::new("git")
            .args(args)
            .current_dir(cwd)
            .status()
            .expect("spawn git");
        assert!(status.success(), "git {args:?} failed");
    }

    #[test]
    fn parses_porcelain_z_renames_spaces_and_branch_divergence() {
        let sample = concat!(
            "## main...origin/main [ahead 2, behind 1]\0",
            "R  new name.ts\0old name.ts\0",
            "MM both edited.ts\0",
            "?? untracked file.ts\0"
        );
        let parsed = parse_porcelain_z(sample);
        assert_eq!(parsed.header.branch.as_deref(), Some("main"));
        assert_eq!(parsed.header.upstream.as_deref(), Some("origin/main"));
        assert_eq!(parsed.header.ahead, 2);
        assert_eq!(parsed.header.behind, 1);
        assert_eq!(parsed.entries.len(), 3);
        assert_eq!(parsed.entries[0].state, GitFileState::Renamed);
        assert_eq!(parsed.entries[0].orig_path.as_deref(), Some("old name.ts"));
        assert!(parsed.entries[1].staged);
        assert!(parsed.entries[1].unstaged);
        assert_eq!(parsed.entries[2].state, GitFileState::Untracked);

        let unborn = parse_branch_header("## No commits yet on main");
        assert_eq!(unborn.branch.as_deref(), Some("main"));
        assert!(!unborn.detached);

        let detached = parse_branch_header("## HEAD (no branch)");
        assert!(detached.detached);
        assert!(detached.branch.is_none());
    }

    #[test]
    fn handles_non_git_and_runs_safe_full_lifecycle_in_temp_repo() {
        let non_git_dir = TempDir::new("nongit");
        let non_git = non_git_dir.path();
        assert!(!info(non_git).expect("info").is_repo);
        assert!(!status(non_git).expect("status").is_repo);
        assert_eq!(
            branches(non_git).expect("branches"),
            GitBranches {
                is_repo: false,
                current: None,
                local: vec![],
                remote: vec![]
            }
        );
        assert!(log(non_git, &LogOptions::default())
            .expect("log")
            .is_empty());
        assert!(stashes(non_git).expect("stashes").is_empty());

        let repo_dir = TempDir::new("repo");
        let repo = repo_dir.path();
        git_cfg(repo, &["init", "-b", "main"]);
        git_cfg(repo, &["config", "user.email", "test@locode.local"]);
        git_cfg(repo, &["config", "user.name", "Locode Test"]);

        let info0 = info(repo).expect("info0");
        assert!(info0.is_repo);
        assert_eq!(info0.branch.as_deref(), Some("main"));
        assert!(!info0.has_commits);

        // Filenames with spaces round-trip cleanly via porcelain -z
        fs::write(repo.join("hello world.txt"), "line 1\nline 2\n").expect("write");
        let st0 = status(repo).expect("st0");
        assert_eq!(st0.counts.untracked, 1);
        assert_eq!(st0.untracked[0].path, "hello world.txt");

        // Untracked diff synthesis
        let untracked_diff =
            diff(repo, Some("hello world.txt"), &DiffOptions::default()).expect("untracked diff");
        assert_eq!(untracked_diff.added, 2);
        assert!(!untracked_diff.hunks.is_empty());

        // Stage & unstage with unborn HEAD
        let st_staged = stage(repo, &["hello world.txt"]).expect("stage");
        assert_eq!(st_staged.counts.staged, 1);
        let st_unstaged = unstage(repo, &["hello world.txt"]).expect("unstage");
        assert_eq!(st_unstaged.counts.staged, 0);
        assert_eq!(st_unstaged.counts.untracked, 1);

        stage_all(repo).expect("stage_all");
        let c1 = commit(repo, "Initial commit\n\nDetailed body", false, false).expect("commit1");
        assert!(c1.hash.len() >= 40);

        // Modify file & inspect diff
        fs::write(
            repo.join("hello world.txt"),
            "line 1\nline 2 modified\nline 3\n",
        )
        .expect("modify");
        let mod_status = status(repo).expect("mod_status");
        assert_eq!(mod_status.counts.unstaged, 1);
        let mod_diff =
            diff(repo, Some("hello world.txt"), &DiffOptions::default()).expect("mod_diff");
        assert_eq!(mod_diff.added, 2);
        assert_eq!(mod_diff.removed, 1);

        // Stash save / list / apply / pop
        let saved = stash_save(repo, Some("wip edits"), true).expect("stash_save");
        assert!(saved.created);
        assert_eq!(saved.stashes.len(), 1);
        assert_eq!(status(repo).expect("clean").counts.total, 0);

        let applied = stash_apply(repo, Some("stash@{0}")).expect("stash_apply");
        assert_eq!(applied.stashes.len(), 1);
        discard(repo, &["hello world.txt"]).expect("discard");
        assert_eq!(status(repo).expect("after discard").counts.total, 0);

        let popped = stash_pop(repo, Some("stash@{0}")).expect("stash_pop");
        assert!(popped.stashes.is_empty());
        assert_eq!(status(repo).expect("restored").counts.unstaged, 1);

        // Branch create / list / switch
        let created_branch = checkout(repo, "feat/demo", true, None).expect("checkout -b");
        assert!(created_branch.created);
        let br = branches(repo).expect("branches");
        assert_eq!(br.current.as_deref(), Some("feat/demo"));
        assert!(br.local.iter().any(|b| b.name == "main"));

        stage_all(repo).expect("stage_all 2");
        unstage_all(repo).expect("unstage_all");
        assert_eq!(status(repo).expect("unstaged all").counts.staged, 0);
        stage_all(repo).expect("stage_all 3");
        commit(repo, "Feature change", false, false).expect("commit2");

        let commits = log(
            repo,
            &LogOptions {
                limit: Some(5),
                ..Default::default()
            },
        )
        .expect("log");
        assert_eq!(commits.len(), 2);
        assert_eq!(commits[0].subject, "Feature change");

        // Argument injection & path traversal guards
        assert!(checkout(repo, "--exec=calc", false, None)
            .expect_err("flag injection")
            .to_string()
            .contains("Invalid git branch name"));
        assert!(checkout(repo, "a..b", false, None)
            .expect_err("dotdot")
            .to_string()
            .contains("Invalid git branch name"));
        assert!(stash_drop(repo, "stash@{0};whoami")
            .expect_err("stash injection")
            .to_string()
            .contains("Invalid stash reference"));
        assert!(stage(repo, &["../outside.txt"]).is_err());
        assert!(diff(repo, Some("../outside.txt"), &DiffOptions::default()).is_err());

        // init is idempotent
        let init1 = init(non_git).expect("init1");
        assert!(init1.initialized);
        let init2 = init(non_git).expect("init2");
        assert!(!init2.initialized);
        assert!(info(non_git).expect("info non_git").is_repo);

        // Deterministic conventional commit fallback message
        fs::write(non_git.join("README.md"), "# hello\n").expect("readme");
        stage(non_git, &["README.md"]).expect("stage readme");
        let doc_msg = summarize_staged_diff_for_commit(non_git).expect("summary");
        assert_eq!(doc_msg, "docs: add README.md");
    }
}

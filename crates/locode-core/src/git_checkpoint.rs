//! Git and file-snapshot checkpoint manager for safe `/undo` rollback.
//!
//! Faithful port of `src/git/checkpoint.ts`, hardened with:
//! - Explicit argv `std::process::Command` invocations (zero shell interpolation).
//! - Exact raw-byte file snapshots (preserving Windows CRLF, UTF-8 BOM, and binary bytes).
//! - Strict workspace-root containment checks rejecting path traversal on record/restore.
//! - Monotonic checkpoint IDs preventing stash-name collisions across rapid turns.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::journal::iso8601_now_utc;

static CHECKPOINT_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors returned by [`CheckpointManager`] file-snapshot operations.
#[derive(Debug, Error)]
pub enum CheckpointError {
    #[error("path escapes workspace root: {0}")]
    PathOutsideWorkspace(String),

    #[error("checkpoint I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// Raw-byte pre-edit snapshot of a single workspace file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSnapshot {
    pub rel_path: String,
    pub exists: bool,
    pub content: Option<Vec<u8>>,
}

impl FileSnapshot {
    /// Returns the snapshotted bytes as UTF-8 text if the file existed and is valid UTF-8.
    pub fn content_utf8(&self) -> Option<&str> {
        self.content
            .as_deref()
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
    }
}

/// Recorded workspace checkpoint created before an agent turn.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub id: String,
    pub timestamp: String,
    pub stash_created: bool,
    pub files_only: bool,
    pub stash_message: Option<String>,
    pub snapshots: Vec<FileSnapshot>,
    pub pre_status: String,
}

/// Result returned by [`CheckpointManager::undo`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoResult {
    pub success: bool,
    pub message: String,
}

/// Manages pre-edit file snapshots and Git stash checkpoints for `/undo` rollback.
pub struct CheckpointManager {
    cwd: PathBuf,
    checkpoints: Vec<Checkpoint>,
}

impl CheckpointManager {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            checkpoints: Vec::new(),
        }
    }

    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Checks whether `cwd` resides inside a Git working tree.
    pub fn is_git_repo(&self) -> bool {
        match run_git(&self.cwd, &["rev-parse", "--is-inside-work-tree"]) {
            Ok(output) => {
                output.status.success() && String::from_utf8_lossy(&output.stdout).trim() == "true"
            }
            Err(_) => false,
        }
    }

    pub fn checkpoints_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// Captures a raw-byte snapshot of `rel_path` before it is edited by the agent.
    ///
    /// Matches `src/git/checkpoint.ts`: no-op if no checkpoint exists on the stack
    /// or if the file was already snapshotted during the current turn.
    pub fn record_pre_edit_file(&mut self, rel_path: &str) -> Result<(), CheckpointError> {
        let Some(top) = self.checkpoints.last_mut() else {
            return Ok(());
        };

        let normalized_key = normalize_rel_key(rel_path);
        if top
            .snapshots
            .iter()
            .any(|snap| normalize_rel_key(&snap.rel_path) == normalized_key)
        {
            return Ok(());
        }

        let full_path = resolve_within_cwd(&self.cwd, rel_path)?;
        match fs::read(&full_path) {
            Ok(bytes) => {
                top.snapshots.push(FileSnapshot {
                    rel_path: rel_path.to_owned(),
                    exists: true,
                    content: Some(bytes),
                });
                Ok(())
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                top.snapshots.push(FileSnapshot {
                    rel_path: rel_path.to_owned(),
                    exists: false,
                    content: None,
                });
                Ok(())
            }
            Err(source) => Err(CheckpointError::Io {
                path: full_path,
                source,
            }),
        }
    }

    /// Creates a checkpoint before the agent begins editing.
    ///
    /// When `files_only` is `false` and `cwd` is a Git repository with uncommitted
    /// changes, safely pushes a marked stash (`git stash push -u -m <id>`) and
    /// immediately re-applies `stash@{0}` so the user's working tree stays intact.
    pub fn create_checkpoint(&mut self, files_only: bool) -> Checkpoint {
        let is_git = !files_only && self.is_git_repo();
        let timestamp = iso8601_now_utc();
        let seq = CHECKPOINT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let millis = epoch_millis();
        let id = format!("locode-checkpoint-{millis}-{seq}");

        if !is_git {
            let cp = Checkpoint {
                id,
                timestamp,
                stash_created: false,
                files_only,
                stash_message: None,
                snapshots: Vec::new(),
                pre_status: String::new(),
            };
            self.checkpoints.push(cp.clone());
            return cp;
        }

        let status_out = match run_git(&self.cwd, &["status", "--porcelain"]) {
            Ok(out) if out.status.success() => out,
            _ => {
                let cp = Checkpoint {
                    id,
                    timestamp,
                    stash_created: false,
                    files_only: false,
                    stash_message: None,
                    snapshots: Vec::new(),
                    pre_status: String::new(),
                };
                self.checkpoints.push(cp.clone());
                return cp;
            }
        };

        let pre_status = String::from_utf8_lossy(&status_out.stdout)
            .trim()
            .to_owned();
        if pre_status.is_empty() {
            let cp = Checkpoint {
                id: format!("clean-{millis}-{seq}"),
                timestamp,
                stash_created: false,
                files_only: false,
                stash_message: None,
                snapshots: Vec::new(),
                pre_status,
            };
            self.checkpoints.push(cp.clone());
            return cp;
        }

        let stash_message = id.clone();
        let pushed = run_git(&self.cwd, &["stash", "push", "-u", "-m", &stash_message])
            .is_ok_and(|out| out.status.success());

        if !pushed {
            let cp = Checkpoint {
                id,
                timestamp,
                stash_created: false,
                files_only: true,
                stash_message: None,
                snapshots: Vec::new(),
                pre_status,
            };
            self.checkpoints.push(cp.clone());
            return cp;
        }

        // Immediately re-apply stash@{0} to preserve the user's working copy.
        let reapply_res = run_git_checked(&self.cwd, &["stash", "apply", "stash@{0}"]);
        if let Err(apply_err) = reapply_res {
            eprintln!(
                "[locode checkpoint] Failed to re-apply stash '{stash_message}': {apply_err}"
            );
            // Attempt fallback pop; git keeps the stash entry intact if pop fails.
            match run_git_checked(&self.cwd, &["stash", "pop", "stash@{0}"]) {
                Ok(_) => {
                    let cp = Checkpoint {
                        id,
                        timestamp,
                        stash_created: false,
                        files_only: true,
                        stash_message: None,
                        snapshots: Vec::new(),
                        pre_status,
                    };
                    self.checkpoints.push(cp.clone());
                    return cp;
                }
                Err(pop_err) => {
                    eprintln!(
                        "[locode checkpoint] Fallback stash pop also failed for '{stash_message}': {pop_err}. Stash preserved for manual recovery or undo."
                    );
                    let cp = Checkpoint {
                        id: stash_message.clone(),
                        timestamp,
                        stash_created: true,
                        files_only: false,
                        stash_message: Some(stash_message),
                        snapshots: Vec::new(),
                        pre_status,
                    };
                    self.checkpoints.push(cp.clone());
                    return cp;
                }
            }
        }

        let cp = Checkpoint {
            id: stash_message.clone(),
            timestamp,
            stash_created: true,
            files_only: false,
            stash_message: Some(stash_message),
            snapshots: Vec::new(),
            pre_status,
        };
        self.checkpoints.push(cp.clone());
        cp
    }

    /// Rolls back the workspace to the state prior to the last checkpoint.
    ///
    /// Restores surgical file-level snapshots when present; otherwise performs a
    /// Git rollback (`reset --hard HEAD`, `clean -fd`, and restores any pre-turn stash).
    pub fn undo(&mut self) -> UndoResult {
        let Some(last) = self.checkpoints.pop() else {
            return UndoResult {
                success: false,
                message: "No checkpoints found to undo.".to_owned(),
            };
        };

        // 1. Surgical file-level snapshot restore (preserves exact bytes & CRLF)
        if !last.snapshots.is_empty() {
            for snap in &last.snapshots {
                let full_path = match resolve_within_cwd(&self.cwd, &snap.rel_path) {
                    Ok(path) => path,
                    Err(err) => {
                        return UndoResult {
                            success: false,
                            message: format!("Failed to restore file snapshot: {err}"),
                        };
                    }
                };

                if snap.exists {
                    if let Some(bytes) = snap.content.as_deref() {
                        if let Some(parent) = full_path.parent() {
                            if let Err(err) = fs::create_dir_all(parent) {
                                return UndoResult {
                                    success: false,
                                    message: format!("Failed to restore file snapshot: {err}"),
                                };
                            }
                        }
                        if let Err(err) = fs::write(&full_path, bytes) {
                            return UndoResult {
                                success: false,
                                message: format!("Failed to restore file snapshot: {err}"),
                            };
                        }
                    }
                } else if let Err(err) = fs::remove_file(&full_path) {
                    if err.kind() != io::ErrorKind::NotFound {
                        return UndoResult {
                            success: false,
                            message: format!("Failed to restore file snapshot: {err}"),
                        };
                    }
                }
            }

            let mut stash_note = String::new();
            if last.stash_created {
                if let Some(stash_message) = last.stash_message.as_deref() {
                    if let Ok(stash_list) = run_git_checked(&self.cwd, &["stash", "list"]) {
                        if let Some(stash_ref) = find_stash_ref(&stash_list, stash_message) {
                            if let Err(err) =
                                run_git_checked(&self.cwd, &["stash", "drop", &stash_ref])
                            {
                                stash_note =
                                    format!(" (warning: failed to drop stash {stash_ref}: {err})");
                            }
                        }
                    }
                }
            }

            return UndoResult {
                success: true,
                message: format!(
                    "Successfully rolled back {} file(s) to turn checkpoint ({}).{stash_note}",
                    last.snapshots.len(),
                    last.timestamp
                ),
            };
        }

        // 2. Git-based rollback (reset tracked changes + remove untracked files + restore stash)
        if self.is_git_repo() && !last.files_only {
            if let Err(err) = run_git_checked(&self.cwd, &["reset", "--hard", "HEAD"]) {
                return UndoResult {
                    success: false,
                    message: format!("Git undo failed: {err}"),
                };
            }
            if let Err(err) = run_git_checked(&self.cwd, &["clean", "-fd"]) {
                return UndoResult {
                    success: false,
                    message: format!("Git undo failed: {err}"),
                };
            }

            if last.stash_created {
                if let Some(stash_message) = last.stash_message.as_deref() {
                    let stash_list = match run_git_checked(&self.cwd, &["stash", "list"]) {
                        Ok(out) => out,
                        Err(err) => {
                            return UndoResult {
                                success: false,
                                message: format!("Git undo failed: {err}"),
                            };
                        }
                    };

                    if let Some(stash_ref) = find_stash_ref(&stash_list, stash_message) {
                        if let Err(err) =
                            run_git_checked(&self.cwd, &["stash", "apply", &stash_ref])
                        {
                            return UndoResult {
                                success: false,
                                message: format!("Git undo failed: {err}"),
                            };
                        }
                        if let Err(err) = run_git_checked(&self.cwd, &["stash", "drop", &stash_ref])
                        {
                            return UndoResult {
                                success: false,
                                message: format!("Git undo failed: {err}"),
                            };
                        }
                    }
                }
            }

            return UndoResult {
                success: true,
                message: format!(
                    "Successfully rolled back workspace to checkpoint from {}.",
                    last.timestamp
                ),
            };
        }

        UndoResult {
            success: true,
            message: format!("Checkpoint from {} cleared.", last.timestamp),
        }
    }
}

fn find_stash_ref(stash_list_stdout: &str, marker: &str) -> Option<String> {
    for (idx, line) in stash_list_stdout.lines().enumerate() {
        if line.contains(marker) {
            if let Some((stash_ref, _)) = line.split_once(':') {
                let trimmed = stash_ref.trim();
                if trimmed.starts_with("stash@{") && trimmed.ends_with('}') {
                    return Some(trimmed.to_owned());
                }
            }
            return Some(format!("stash@{{{idx}}}"));
        }
    }
    None
}

fn run_git(cwd: &Path, args: &[&str]) -> io::Result<Output> {
    Command::new("git")
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
}

fn run_git_checked(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let output = run_git(cwd, args).map_err(|err| format!("failed to spawn git: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if !stderr.trim().is_empty() {
            stderr.trim().to_owned()
        } else {
            stdout.trim().to_owned()
        };
        return Err(format!(
            "git {} exited with {}: {}",
            args.join(" "),
            output.status,
            detail
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn normalize_rel_key(rel_path: &str) -> String {
    let normalized = rel_path.replace('\\', "/");
    let stripped = normalized.strip_prefix("./").unwrap_or(&normalized);
    #[cfg(windows)]
    {
        stripped.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        stripped.to_owned()
    }
}

fn resolve_within_cwd(cwd: &Path, rel_path: &str) -> Result<PathBuf, CheckpointError> {
    let base = fs::canonicalize(cwd)
        .map(|p| crate::security::strip_verbatim_prefix(&p))
        .unwrap_or_else(|_| normalize_lexical(&crate::security::strip_verbatim_prefix(cwd)));
    let normalized_rel = rel_path.replace('\\', "/");
    let candidate = Path::new(&normalized_rel);
    let joined = if candidate.is_absolute() {
        normalize_lexical(&crate::security::strip_verbatim_prefix(candidate))
    } else {
        normalize_lexical(&base.join(candidate))
    };

    if !path_starts_with_ci(&joined, &base) {
        return Err(CheckpointError::PathOutsideWorkspace(rel_path.to_owned()));
    }

    // Walk up to the nearest existing ancestor to reject symlink escapes even for nested new files.
    let mut ancestor = joined.as_path();
    loop {
        if let Ok(resolved) = fs::canonicalize(ancestor) {
            let resolved = crate::security::strip_verbatim_prefix(&resolved);
            if !path_starts_with_ci(&resolved, &base) {
                return Err(CheckpointError::PathOutsideWorkspace(rel_path.to_owned()));
            }
            break;
        }
        match ancestor.parent() {
            Some(parent) if parent != ancestor => ancestor = parent,
            _ => break,
        }
    }

    Ok(joined)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn path_starts_with_ci(path: &Path, base: &Path) -> bool {
    #[cfg(windows)]
    {
        let p = path.to_string_lossy().to_lowercase();
        let b = base.to_string_lossy().to_lowercase();
        let p = p.trim_end_matches(['\\', '/']);
        let b = b.trim_end_matches(['\\', '/']);
        p == b
            || p.strip_prefix(b)
                .is_some_and(|rest| rest.starts_with('\\') || rest.starts_with('/'))
    }
    #[cfg(not(windows))]
    {
        path.starts_with(base)
    }
}

fn epoch_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static TEST_DIR_COUNTER: AtomicUsize = AtomicUsize::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let n = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "{prefix}-{}-{}-{n}",
                std::process::id(),
                epoch_millis()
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

    fn init_git_repo(dir: &Path) {
        run_git_checked(dir, &["init"]).expect("git init");
        run_git_checked(dir, &["config", "user.name", "LocodeTester"]).expect("user.name");
        run_git_checked(dir, &["config", "user.email", "test@locode.dev"]).expect("user.email");
        // Keep exact bytes in tests across platforms (avoid CRLF rewriting during commit/reset)
        run_git_checked(dir, &["config", "core.autocrlf", "false"]).expect("autocrlf");
    }

    #[test]
    fn undo_without_checkpoints_fails_cleanly() {
        let tmp = TempDir::new("locode-cp-empty");
        let mut manager = CheckpointManager::new(tmp.path());
        assert_eq!(manager.checkpoints_count(), 0);
        let res = manager.undo();
        assert!(!res.success);
        assert_eq!(res.message, "No checkpoints found to undo.");
    }

    #[test]
    fn checkpoint_and_undo_handles_tracked_modifications_untracked_and_deletions() {
        let tmp = TempDir::new("locode-cp-test");
        init_git_repo(tmp.path());

        fs::write(tmp.path().join("tracked.txt"), "Initial tracked content\n")
            .expect("write tracked");
        fs::write(tmp.path().join("to-delete.txt"), "File to be deleted\n")
            .expect("write to-delete");
        run_git_checked(tmp.path(), &["add", "."]).expect("git add");
        run_git_checked(tmp.path(), &["commit", "-m", "Initial commit"]).expect("git commit");

        let mut manager = CheckpointManager::new(tmp.path());
        assert!(manager.is_git_repo());
        manager.create_checkpoint(false);
        assert_eq!(manager.checkpoints_count(), 1);

        manager
            .record_pre_edit_file("tracked.txt")
            .expect("record tracked");
        fs::write(tmp.path().join("tracked.txt"), "Modified by agent\n").expect("modify tracked");

        manager
            .record_pre_edit_file("to-delete.txt")
            .expect("record to-delete");
        fs::remove_file(tmp.path().join("to-delete.txt")).expect("delete file");

        manager
            .record_pre_edit_file("untracked.txt")
            .expect("record untracked");
        fs::write(tmp.path().join("untracked.txt"), "New untracked file\n")
            .expect("create untracked");

        assert_eq!(
            fs::read_to_string(tmp.path().join("tracked.txt")).expect("read"),
            "Modified by agent\n"
        );
        assert!(!tmp.path().join("to-delete.txt").exists());
        assert!(tmp.path().join("untracked.txt").exists());

        let undo_res = manager.undo();
        assert!(undo_res.success, "{}", undo_res.message);
        assert_eq!(manager.checkpoints_count(), 0);
        assert_eq!(
            fs::read_to_string(tmp.path().join("tracked.txt")).expect("read"),
            "Initial tracked content\n"
        );
        assert_eq!(
            fs::read_to_string(tmp.path().join("to-delete.txt")).expect("read"),
            "File to be deleted\n"
        );
        assert!(!tmp.path().join("untracked.txt").exists());
    }

    #[test]
    fn multiple_turns_preserve_user_pre_existing_dirty_changes() {
        let tmp = TempDir::new("locode-cp-multi");
        init_git_repo(tmp.path());

        fs::write(tmp.path().join("base.txt"), "Base content\n").expect("write base");
        run_git_checked(tmp.path(), &["add", "."]).expect("git add");
        run_git_checked(tmp.path(), &["commit", "-m", "Initial commit"]).expect("git commit");

        fs::write(
            tmp.path().join("user-work.txt"),
            "User manual uncommitted draft\n",
        )
        .expect("write user-work");

        let mut manager = CheckpointManager::new(tmp.path());
        manager.create_checkpoint(false);

        manager.record_pre_edit_file("base.txt").expect("record t1");
        fs::write(tmp.path().join("base.txt"), "Agent turn 1 edit\n").expect("write t1");

        manager.create_checkpoint(false);
        manager.record_pre_edit_file("base.txt").expect("record t2");
        fs::write(tmp.path().join("base.txt"), "Agent turn 2 edit\n").expect("write t2");

        let undo2 = manager.undo();
        assert!(undo2.success, "{}", undo2.message);
        assert_eq!(
            fs::read_to_string(tmp.path().join("base.txt"))
                .expect("read")
                .replace("\r\n", "\n"),
            "Agent turn 1 edit\n"
        );

        let undo1 = manager.undo();
        assert!(undo1.success, "{}", undo1.message);
        assert_eq!(
            fs::read_to_string(tmp.path().join("base.txt"))
                .expect("read")
                .replace("\r\n", "\n"),
            "Base content\n"
        );
        assert_eq!(
            fs::read_to_string(tmp.path().join("user-work.txt"))
                .expect("read")
                .replace("\r\n", "\n"),
            "User manual uncommitted draft\n"
        );
    }

    #[test]
    fn git_rollback_without_file_snapshots_cleans_untracked_and_restores_stash() {
        let tmp = TempDir::new("locode-cp-git-stash");
        init_git_repo(tmp.path());

        fs::write(tmp.path().join("base.txt"), "Committed\n").expect("write base");
        run_git_checked(tmp.path(), &["add", "."]).expect("git add");
        run_git_checked(tmp.path(), &["commit", "-m", "Initial commit"]).expect("git commit");

        // Pre-existing user uncommitted tracked + untracked work
        fs::write(tmp.path().join("base.txt"), "User dirty edit\n").expect("dirty base");
        fs::write(tmp.path().join("user-draft.txt"), "User draft\n").expect("user draft");

        let mut manager = CheckpointManager::new(tmp.path());
        let cp = manager.create_checkpoint(false);
        assert!(cp.stash_created);
        assert!(cp.stash_message.is_some());

        // Agent modifies base.txt and creates nested untracked file WITHOUT calling record_pre_edit_file
        fs::write(tmp.path().join("base.txt"), "Agent broke it\n").expect("agent break");
        fs::create_dir_all(tmp.path().join("generated")).expect("mkdir generated");
        fs::write(tmp.path().join("generated/noise.txt"), "agent noise\n").expect("write noise");

        let undo = manager.undo();
        assert!(undo.success, "{}", undo.message);
        assert_eq!(
            fs::read_to_string(tmp.path().join("base.txt")).expect("read base"),
            "User dirty edit\n"
        );
        assert_eq!(
            fs::read_to_string(tmp.path().join("user-draft.txt")).expect("read user draft"),
            "User draft\n"
        );
        assert!(!tmp.path().join("generated/noise.txt").exists());
    }

    #[test]
    fn preserves_windows_crlf_and_nested_paths_and_prevents_overwrite_of_first_snapshot() {
        let tmp = TempDir::new("locode-cp-crlf");
        let mut manager = CheckpointManager::new(tmp.path());
        assert!(!manager.is_git_repo());

        let rel = "sub\\dir\\file with spaces.txt";
        let full = tmp.path().join("sub").join("dir");
        fs::create_dir_all(&full).expect("mkdir");
        let crlf_bytes = b"line1\r\nline2\r\nline3\r\n";
        fs::write(full.join("file with spaces.txt"), crlf_bytes).expect("write crlf");

        manager.create_checkpoint(true);
        manager.record_pre_edit_file(rel).expect("first record");

        // Edit file, then call record_pre_edit_file again using forward slashes — must NOT overwrite original snapshot.
        fs::write(full.join("file with spaces.txt"), b"edited\n").expect("overwrite");
        manager
            .record_pre_edit_file("sub/dir/file with spaces.txt")
            .expect("second record ignored");

        let undo = manager.undo();
        assert!(undo.success, "{}", undo.message);
        let restored = fs::read(full.join("file with spaces.txt")).expect("read restored");
        assert_eq!(restored.as_slice(), crlf_bytes);
    }

    #[test]
    fn rejects_path_traversal_outside_workspace() {
        let tmp = TempDir::new("locode-cp-traversal");
        let mut manager = CheckpointManager::new(tmp.path());
        manager.create_checkpoint(true);

        let err = manager
            .record_pre_edit_file("../outside.txt")
            .expect_err("must reject parent traversal");
        assert!(matches!(err, CheckpointError::PathOutsideWorkspace(_)));
    }

    #[test]
    fn record_pre_edit_handles_shell_metacharacter_filenames_safely() {
        let tmp = TempDir::new("locode-cp-meta");
        init_git_repo(tmp.path());
        fs::write(tmp.path().join("seed.txt"), "seed\n").expect("write seed");
        run_git_checked(tmp.path(), &["add", "."]).expect("git add");
        run_git_checked(tmp.path(), &["commit", "-m", "Seed"]).expect("git commit");

        let meta_name = "a$(echo pwned)'b'.txt";
        let mut manager = CheckpointManager::new(tmp.path());
        manager.create_checkpoint(false);
        manager
            .record_pre_edit_file(meta_name)
            .expect("record meta file");
        fs::write(tmp.path().join(meta_name), "temp\n").expect("write meta file");

        let undo = manager.undo();
        assert!(undo.success, "{}", undo.message);
        assert!(!tmp.path().join(meta_name).exists());
    }

    #[test]
    fn finds_stash_ref_accurately_from_stash_list() {
        let list = "stash@{0}: On main: other-work\nstash@{1}: On main: locode-checkpoint-123-2\n";
        assert_eq!(
            find_stash_ref(list, "locode-checkpoint-123-2").as_deref(),
            Some("stash@{1}")
        );
        assert_eq!(find_stash_ref(list, "missing"), None);
    }

    #[test]
    fn combined_stash_and_snapshot_undo_drops_checkpoint_stash() {
        let tmp = TempDir::new("locode-cp-combined-drop");
        init_git_repo(tmp.path());

        fs::write(tmp.path().join("base.txt"), "Committed\n").expect("write base");
        run_git_checked(tmp.path(), &["add", "."]).expect("git add");
        run_git_checked(tmp.path(), &["commit", "-m", "Initial"]).expect("git commit");
        fs::write(tmp.path().join("base.txt"), "User dirty\n").expect("dirty base");

        let mut manager = CheckpointManager::new(tmp.path());
        let cp = manager.create_checkpoint(false);
        assert!(cp.stash_created);
        let marker = cp.stash_message.expect("stash marker");

        manager.record_pre_edit_file("base.txt").expect("record");
        fs::write(tmp.path().join("base.txt"), "Agent edit\n").expect("edit");

        let undo = manager.undo();
        assert!(undo.success, "{}", undo.message);
        assert_eq!(
            fs::read_to_string(tmp.path().join("base.txt")).expect("read"),
            "User dirty\n"
        );
        let stash_list = run_git_checked(tmp.path(), &["stash", "list"]).expect("stash list");
        assert!(
            !stash_list.contains(&marker),
            "expected stash '{marker}' to be dropped after snapshot rollback, got:\n{stash_list}"
        );
    }

    #[test]
    fn files_only_checkpoint_without_stash_does_not_wipe_dirty_work_on_undo() {
        let tmp = TempDir::new("locode-cp-files-only-safe");
        init_git_repo(tmp.path());

        fs::write(tmp.path().join("base.txt"), "Committed\n").expect("write base");
        run_git_checked(tmp.path(), &["add", "."]).expect("git add");
        run_git_checked(tmp.path(), &["commit", "-m", "Initial"]).expect("git commit");
        fs::write(tmp.path().join("base.txt"), "User dirty\n").expect("dirty base");
        fs::write(tmp.path().join("untracked.txt"), "Keep me\n").expect("untracked");

        let mut manager = CheckpointManager::new(tmp.path());
        manager.checkpoints.push(Checkpoint {
            id: "no-stash".to_owned(),
            timestamp: "now".to_owned(),
            stash_created: false,
            files_only: true,
            stash_message: None,
            snapshots: Vec::new(),
            pre_status: "M base.txt\n?? untracked.txt".to_owned(),
        });

        let undo = manager.undo();
        assert!(undo.success, "{}", undo.message);
        assert_eq!(
            fs::read_to_string(tmp.path().join("base.txt")).expect("read base"),
            "User dirty\n"
        );
        assert_eq!(
            fs::read_to_string(tmp.path().join("untracked.txt")).expect("read untracked"),
            "Keep me\n"
        );
    }
}

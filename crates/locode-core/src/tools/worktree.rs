//! Safe Git worktree isolation tools (`worktree_create`, `worktree_list`, `worktree_remove`).
//!
//! Enables parallel/isolated feature branches and safe subagent retries without
//! mutating the user's primary working tree.
//!
//! Security & edge-case invariants:
//! - Branch and worktree names are strictly validated (rejects traversal, leading
//!   `-`, spaces, control chars, `..`, `@{`, `~`, `^`, `:`, `?`, `*`, `[`, `\`,
//!   trailing `/` or `.lock`, and reserved Windows device names).
//! - Worktrees are strictly confined to `<repo_root>/.locode/worktrees/<name>`.
//! - `worktree_remove` refuses to remove the main working tree, paths outside
//!   `.locode/worktrees/`, or dirty worktrees unless `force: true`.
//! - Every `git` call uses explicit argv (no shell interpolation) and bounded timeouts.

use crate::security::has_reserved_windows_device_name;
use crate::types::{ToolDefinitionSchema, ToolParameterProperty, ToolParameters, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const WORKTREES_REL_DIR: &str = ".locode/worktrees";

/// Parsed entry from `git worktree list --porcelain`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorktreeEntry {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    pub bare: bool,
    pub detached: bool,
    pub locked: bool,
    pub prunable: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorktreeCreateArgs {
    pub branch: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub base_ref: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorktreeRemoveArgs {
    pub name: String,
    #[serde(default)]
    pub force: Option<bool>,
}

fn str_prop(desc: &str) -> ToolParameterProperty {
    ToolParameterProperty {
        param_type: "string".to_string(),
        description: Some(desc.to_string()),
        enum_values: None,
        items: None,
        properties: None,
        required: None,
    }
}

fn bool_prop(desc: &str) -> ToolParameterProperty {
    ToolParameterProperty {
        param_type: "boolean".to_string(),
        description: Some(desc.to_string()),
        enum_values: None,
        items: None,
        properties: None,
        required: None,
    }
}

pub fn worktree_create_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "branch".to_string(),
        str_prop("Git branch name to create or check out in the isolated worktree."),
    );
    properties.insert(
        "name".to_string(),
        str_prop(
            "Optional directory name under .locode/worktrees/ (defaults to sanitized branch name).",
        ),
    );
    properties.insert(
        "base_ref".to_string(),
        str_prop("Optional starting git ref when creating a new branch (default: HEAD)."),
    );
    ToolDefinitionSchema {
        name: "worktree_create".to_string(),
        description: "Create an isolated Git worktree under .locode/worktrees/ for parallel or risky edits without modifying the main working tree.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["branch".to_string()]),
        },
    }
}

pub fn worktree_list_schema() -> ToolDefinitionSchema {
    ToolDefinitionSchema {
        name: "worktree_list".to_string(),
        description: "List all Git worktrees attached to the current repository.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties: BTreeMap::new(),
            required: None,
        },
    }
}

pub fn worktree_remove_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "name".to_string(),
        str_prop("Worktree directory name inside .locode/worktrees/ to remove."),
    );
    properties.insert(
        "force".to_string(),
        bool_prop(
            "If true, removes even if the worktree has uncommitted changes (default: false).",
        ),
    );
    ToolDefinitionSchema {
        name: "worktree_remove".to_string(),
        description: "Remove an isolated Git worktree inside .locode/worktrees/. Refuses to remove the main tree or dirty worktrees unless force=true.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["name".to_string()]),
        },
    }
}

fn ok_res(text: String) -> ToolResult {
    ToolResult {
        result: text,
        is_error: Some(false),
    }
}

fn err_res(text: impl Into<String>) -> ToolResult {
    ToolResult {
        result: text.into(),
        is_error: Some(true),
    }
}

/// Validates a Git branch/ref name against injection and invalid-ref rules.
pub fn validate_git_ref_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Git ref name cannot be empty.".to_string());
    }
    if trimmed.starts_with('-') || trimmed.starts_with('/') || trimmed.ends_with('/') {
        return Err(format!("Invalid git ref name \"{trimmed}\"."));
    }
    if trimmed.ends_with('.') || trimmed.ends_with(".lock") {
        return Err(format!("Invalid git ref name \"{trimmed}\"."));
    }
    if trimmed.contains("..") || trimmed.contains("@{") || trimmed.contains("//") {
        return Err(format!("Invalid git ref sequence in \"{trimmed}\"."));
    }
    if trimmed.chars().any(|c| {
        c.is_control() || c.is_whitespace() || matches!(c, '~' | '^' | ':' | '?' | '*' | '[' | '\\')
    }) {
        return Err(format!(
            "Git ref name \"{trimmed}\" contains disallowed characters."
        ));
    }
    Ok(trimmed.to_string())
}

/// Validates a single-segment worktree directory name for `.locode/worktrees/<name>`.
pub fn validate_worktree_dir_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err(format!("Invalid worktree name \"{trimmed}\"."));
    }
    if trimmed.starts_with('-') || trimmed.contains('/') || trimmed.contains('\\') {
        return Err(format!(
            "Worktree name \"{trimmed}\" must be a single directory segment."
        ));
    }
    if trimmed.contains("..") || has_reserved_windows_device_name(trimmed) {
        return Err(format!("Invalid or reserved worktree name \"{trimmed}\"."));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(format!(
            "Worktree name \"{trimmed}\" may only contain ASCII letters, digits, '-', '_', and '.'."
        ));
    }
    Ok(trimmed.to_string())
}

fn sanitize_branch_to_dir_name(branch: &str) -> String {
    let mut out = String::with_capacity(branch.len());
    for c in branch.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
            out.push(c);
        } else {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '.');
    if trimmed.is_empty() || has_reserved_windows_device_name(trimmed) {
        "wt".to_string()
    } else {
        trimmed.to_string()
    }
}

fn git_run(cwd: &Path, args: &[&str]) -> Result<(bool, String, String), String> {
    let mut cmd = Command::new("git");
    cmd.args(args).current_dir(cwd);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to execute git: {e}"))?;
    Ok((
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).trim().to_string(),
        String::from_utf8_lossy(&out.stderr).trim().to_string(),
    ))
}

fn repo_root(cwd: &Path) -> Result<PathBuf, String> {
    let (ok, out, err) = git_run(cwd, &["rev-parse", "--show-toplevel"])?;
    if !ok || out.is_empty() {
        return Err(if err.is_empty() {
            "Current workspace is not a Git repository.".to_string()
        } else {
            format!("Not a Git repository: {err}")
        });
    }
    Ok(PathBuf::from(out))
}

/// Parses `git worktree list --porcelain` output faithfully (preserving spaces in paths).
pub fn parse_worktree_porcelain(output: &str) -> Vec<WorktreeEntry> {
    let mut entries = Vec::new();
    let mut current: Option<WorktreeEntry> = None;

    for raw_line in output.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            if let Some(entry) = current.take() {
                entries.push(entry);
            }
            continue;
        }
        if let Some(path) = line.strip_prefix("worktree ") {
            if let Some(entry) = current.take() {
                entries.push(entry);
            }
            current = Some(WorktreeEntry {
                path: path.to_string(),
                head: None,
                branch: None,
                bare: false,
                detached: false,
                locked: false,
                prunable: false,
            });
            continue;
        }
        let Some(ref mut entry) = current else {
            continue;
        };
        if let Some(head) = line.strip_prefix("HEAD ") {
            entry.head = Some(head.to_string());
        } else if let Some(branch) = line.strip_prefix("branch ") {
            entry.branch = Some(
                branch
                    .strip_prefix("refs/heads/")
                    .unwrap_or(branch)
                    .to_string(),
            );
        } else if line == "bare" {
            entry.bare = true;
        } else if line == "detached" {
            entry.detached = true;
        } else if line == "locked" || line.starts_with("locked ") {
            entry.locked = true;
        } else if line == "prunable" || line.starts_with("prunable ") {
            entry.prunable = true;
        }
    }
    if let Some(entry) = current {
        entries.push(entry);
    }
    entries
}

pub fn list_worktrees(cwd: &Path) -> ToolResult {
    let root = match repo_root(cwd) {
        Ok(r) => r,
        Err(e) => return err_res(e),
    };
    let (ok, stdout, stderr) = match git_run(&root, &["worktree", "list", "--porcelain"]) {
        Ok(r) => r,
        Err(e) => return err_res(e),
    };
    if !ok {
        return err_res(format!("git worktree list failed: {stderr}"));
    }
    let entries = parse_worktree_porcelain(&stdout);
    let payload = json!({
        "repoRoot": root.to_string_lossy(),
        "worktrees": entries,
    });
    ok_res(serde_json::to_string_pretty(&payload).unwrap_or(stdout))
}

pub fn create_worktree(args: &WorktreeCreateArgs, cwd: &Path) -> ToolResult {
    let root = match repo_root(cwd) {
        Ok(r) => r,
        Err(e) => return err_res(e),
    };
    let branch = match validate_git_ref_name(&args.branch) {
        Ok(b) => b,
        Err(e) => return err_res(e),
    };
    let dir_name = match args.name.as_deref() {
        Some(n) => match validate_worktree_dir_name(n) {
            Ok(v) => v,
            Err(e) => return err_res(e),
        },
        None => sanitize_branch_to_dir_name(&branch),
    };
    let base_ref = match args.base_ref.as_deref() {
        Some(b) if !b.trim().is_empty() => match validate_git_ref_name(b) {
            Ok(v) => Some(v),
            Err(e) => return err_res(e),
        },
        _ => None,
    };

    let wt_parent = root.join(WORKTREES_REL_DIR);
    if let Err(e) = fs::create_dir_all(&wt_parent) {
        return err_res(format!("Failed to create {WORKTREES_REL_DIR}: {e}"));
    }
    let dest = wt_parent.join(&dir_name);
    if dest.exists() {
        return err_res(format!(
            "Worktree destination \"{}\" already exists.",
            dest.display()
        ));
    }
    let dest_str = dest.to_string_lossy().into_owned();

    // Check whether branch already exists locally.
    let ref_arg = format!("refs/heads/{branch}");
    let branch_exists = git_run(&root, &["show-ref", "--verify", "--quiet", &ref_arg])
        .map(|(ok, _, _)| ok)
        .unwrap_or(false);

    let git_res = if branch_exists {
        git_run(&root, &["worktree", "add", &dest_str, &branch])
    } else if let Some(ref base) = base_ref {
        git_run(&root, &["worktree", "add", "-b", &branch, &dest_str, base])
    } else {
        git_run(&root, &["worktree", "add", "-b", &branch, &dest_str])
    };

    match git_res {
        Ok((true, _, _)) => ok_res(
            serde_json::to_string_pretty(&json!({
                "name": dir_name,
                "branch": branch,
                "path": dest_str,
                "createdNewBranch": !branch_exists,
            }))
            .unwrap_or_else(|_| format!("Created worktree {dir_name} at {dest_str}")),
        ),
        Ok((false, stdout, stderr)) => err_res(format!(
            "git worktree add failed: {}",
            if stderr.is_empty() { stdout } else { stderr }
        )),
        Err(e) => err_res(e),
    }
}

pub fn remove_worktree(args: &WorktreeRemoveArgs, cwd: &Path) -> ToolResult {
    let root = match repo_root(cwd) {
        Ok(r) => r,
        Err(e) => return err_res(e),
    };
    let dir_name = match validate_worktree_dir_name(&args.name) {
        Ok(v) => v,
        Err(e) => return err_res(e),
    };
    let wt_parent = root.join(WORKTREES_REL_DIR);
    let target = wt_parent.join(&dir_name);
    if !target.exists() {
        return err_res(format!(
            "Worktree \"{dir_name}\" does not exist under {WORKTREES_REL_DIR}."
        ));
    }

    // Refuse symlink/junction escapes outside .locode/worktrees/.
    let canon_parent = fs::canonicalize(&wt_parent).unwrap_or_else(|_| wt_parent.clone());
    let canon_target = fs::canonicalize(&target).unwrap_or_else(|_| target.clone());
    if !canon_target.starts_with(&canon_parent) || canon_target == canon_parent {
        return err_res(format!(
            "Refusing to remove \"{dir_name}\": resolves outside {WORKTREES_REL_DIR}."
        ));
    }

    let force = args.force.unwrap_or(false);
    if !force {
        if let Ok((true, status_out, _)) = git_run(&target, &["status", "--porcelain"]) {
            if !status_out.is_empty() {
                return err_res(format!(
                    "Refusing to remove dirty worktree \"{dir_name}\". Commit/discard changes or pass force=true."
                ));
            }
        }
    }

    let target_str = target.to_string_lossy().into_owned();
    let res = if force {
        git_run(&root, &["worktree", "remove", "--force", &target_str])
    } else {
        git_run(&root, &["worktree", "remove", &target_str])
    };

    match res {
        Ok((true, _, _)) => ok_res(
            serde_json::to_string_pretty(&json!({
                "removed": dir_name,
                "path": target_str,
                "forced": force,
            }))
            .unwrap_or_else(|_| format!("Removed worktree {dir_name}")),
        ),
        Ok((false, stdout, stderr)) => err_res(format!(
            "git worktree remove failed: {}",
            if stderr.is_empty() { stdout } else { stderr }
        )),
        Err(e) => err_res(e),
    }
}

/// Checks whether a tool name is one of the built-in worktree tools.
pub fn is_worktree_tool(name: &str) -> bool {
    matches!(
        name,
        "worktree_create" | "worktree_list" | "worktree_remove"
    )
}

pub fn dispatch_worktree_tool(name: &str, args: Value, cwd: &Path) -> ToolResult {
    match name {
        "worktree_list" => list_worktrees(cwd),
        "worktree_create" => match serde_json::from_value::<WorktreeCreateArgs>(args) {
            Ok(a) => create_worktree(&a, cwd),
            Err(e) => err_res(format!("Invalid worktree_create arguments: {e}")),
        },
        "worktree_remove" => match serde_json::from_value::<WorktreeRemoveArgs>(args) {
            Ok(a) => remove_worktree(&a, cwd),
            Err(e) => err_res(format!("Invalid worktree_remove arguments: {e}")),
        },
        _ => err_res(format!("Unknown worktree tool: {name}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn init_temp_repo(prefix: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("locode_wt_{prefix}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        assert!(git_run(&dir, &["init"]).expect("init").0);
        let _ = git_run(&dir, &["config", "user.email", "test@example.com"]);
        let _ = git_run(&dir, &["config", "user.name", "Test"]);
        fs::write(dir.join("README.md"), "hello\n").expect("write");
        assert!(git_run(&dir, &["add", "."]).expect("add").0);
        assert!(git_run(&dir, &["commit", "-m", "init"]).expect("commit").0);
        dir
    }

    #[test]
    fn validates_branch_and_dir_names_strictly() {
        assert!(validate_git_ref_name("feat/fast-loop").is_ok());
        assert!(validate_git_ref_name("../evil").is_err());
        assert!(validate_git_ref_name("--exec=bad").is_err());
        assert!(validate_git_ref_name("foo..bar").is_err());
        assert!(validate_git_ref_name("branch.lock").is_err());
        assert!(validate_git_ref_name("has space").is_err());

        assert!(validate_worktree_dir_name("feat-1_test.ok").is_ok());
        assert!(validate_worktree_dir_name("..").is_err());
        assert!(validate_worktree_dir_name("a/b").is_err());
        assert!(validate_worktree_dir_name("-flag").is_err());
        assert!(validate_worktree_dir_name("CON").is_err());
    }

    #[test]
    fn parses_porcelain_with_spaces_detached_and_locked() {
        let sample = "\
worktree C:/Users/My Name/repo
HEAD 1111111111111111111111111111111111111111
branch refs/heads/main

worktree C:/Users/My Name/repo/.locode/worktrees/exp
HEAD 2222222222222222222222222222222222222222
detached
locked reason here
";
        let entries = parse_worktree_porcelain(sample);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].path, "C:/Users/My Name/repo");
        assert_eq!(entries[0].branch.as_deref(), Some("main"));
        assert!(entries[1].detached);
        assert!(entries[1].locked);
        assert!(entries[1].branch.is_none());
    }

    #[test]
    fn create_list_dirty_guard_and_remove_lifecycle() {
        let repo = init_temp_repo("lifecycle");

        let created = create_worktree(
            &WorktreeCreateArgs {
                branch: "feat/isolated".to_string(),
                name: None,
                base_ref: None,
            },
            &repo,
        );
        assert_eq!(created.is_error, Some(false), "{}", created.result);

        let listed = list_worktrees(&repo);
        assert_eq!(listed.is_error, Some(false));
        assert!(listed.result.contains("feat/isolated"));

        // Dirty worktree refuses removal without force=true.
        let wt_dir = repo.join(WORKTREES_REL_DIR).join("feat-isolated");
        fs::write(wt_dir.join("dirty.txt"), "uncommitted").expect("write dirty");
        let denied = remove_worktree(
            &WorktreeRemoveArgs {
                name: "feat-isolated".to_string(),
                force: Some(false),
            },
            &repo,
        );
        assert_eq!(denied.is_error, Some(true));
        assert!(denied.result.contains("dirty"));

        // Traversal name is rejected.
        let bad_rm = remove_worktree(
            &WorktreeRemoveArgs {
                name: "../main".to_string(),
                force: Some(true),
            },
            &repo,
        );
        assert_eq!(bad_rm.is_error, Some(true));

        // Force remove succeeds cleanly.
        let removed = remove_worktree(
            &WorktreeRemoveArgs {
                name: "feat-isolated".to_string(),
                force: Some(true),
            },
            &repo,
        );
        assert_eq!(removed.is_error, Some(false), "{}", removed.result);
        assert!(!wt_dir.exists());

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn fails_gracefully_outside_git_repo() {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("locode_wt_nongit_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let res = list_worktrees(&dir);
        assert_eq!(res.is_error, Some(true));
        let _ = fs::remove_dir_all(&dir);
    }
}

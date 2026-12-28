//! `.gitignore`-aware workspace file operations, optimistic-concurrency saving,
//! search/replace, pins, OS file-manager reveal, and snapshot undo/redo/pruning.
//!
//! Faithful port of `desktop/workspace.ts` (`FP-D23`).

use crate::desktop_store::image_formats::image_mime_from_path;
use crate::secret_redactor::is_sensitive_file;
use crate::security::{has_reserved_windows_device_name, resolve_safe_path, SecurityError};
use crate::tools::search::IgnoreFilter;
use crate::util::{sha256_hex, write_file_atomic};
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use regex::{Captures, Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub const MAX_TEXT_BYTES: u64 = 2_000_000;
pub const MAX_IMAGE_BYTES: u64 = 8 * 1024 * 1024;
pub const HARD_MAX_IMAGE_BYTES: u64 = 12 * 1024 * 1024;
pub const MAX_GITIGNORE_BYTES: u64 = 512 * 1024;
pub const MAX_SEARCH_FILE_BYTES: u64 = 1_000_000;
pub const DEFAULT_MAX_SEARCH_RESULTS: usize = 500;
pub const DEFAULT_MAX_SEARCH_FILES: usize = 2_000;

const DEFAULT_IGNORED_DIRS: &[&str] = &[
    ".git",
    ".locode",
    "node_modules",
    ".venv",
    "__pycache__",
    "target",
    "dist",
    ".next",
];

static SNAPSHOT_COUNTER: AtomicU64 = AtomicU64::new(1);
static FILE_LOCKS: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(|| Mutex::new(HashSet::new()));
static RESTORE_LOCKS: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));
static UUID_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
        .expect("static regex")
});
static REPLACEMENT_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\$(\$|&|\d{1,2})").expect("static regex"));

/// Errors emitted by workspace operations.
#[derive(Debug, Error)]
pub enum WorkspaceError {
    #[error("{message}")]
    Conflict {
        message: String,
        path: String,
        current_mtime_ms: Option<f64>,
        current_hash: Option<String>,
    },
    #[error("{0}")]
    Security(#[from] SecurityError),
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    BinaryFile(String),
    #[error("{0}")]
    FileTooLarge(String),
    #[error("{0}")]
    UnsupportedImage(String),
    #[error("{0}")]
    ReservedName(String),
    #[error("{0}")]
    InvalidPattern(String),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Json(String),
    #[error("{0}")]
    Command(String),
}

impl WorkspaceError {
    /// Returns the structured error code (`"CONFLICT"` for optimistic concurrency failures).
    pub fn code(&self) -> Option<&'static str> {
        match self {
            WorkspaceError::Conflict { .. } => Some("CONFLICT"),
            _ => None,
        }
    }
}

/// Directory or file entry returned by [`list_files`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceEntry {
    pub name: String,
    pub path: String,
    pub dir: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignored: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtime_ms: Option<f64>,
}

/// Options for [`list_files`].
#[derive(Debug, Clone, Default)]
pub struct ListFilesOptions {
    pub include_ignored: bool,
    pub max_entries: Option<usize>,
    pub max_scanned: Option<usize>,
}

/// Result of [`list_files`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ListFilesResult {
    pub entries: Vec<WorkspaceEntry>,
    pub limited: bool,
}

/// File classification kind returned by [`inspect_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileKind {
    Text,
    Image,
    Binary,
    Large,
}

/// Metadata summary returned by [`inspect_file`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileInspection {
    pub path: String,
    pub name: String,
    pub kind: FileKind,
    pub size: u64,
    pub mtime_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
    pub sensitive: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Result of [`read_code`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodeFile {
    pub text: String,
    pub size: u64,
    pub sensitive: bool,
    pub mtime_ms: f64,
    pub hash: String,
    pub line_count: usize,
    pub eol: String,
}

/// Result of [`read_image_preview`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImagePreview {
    pub name: String,
    pub path: String,
    pub mime: String,
    pub size: u64,
    pub mtime_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    pub url: String,
    pub sensitive: bool,
}

/// Options for [`save_file`].
#[derive(Debug, Clone, Default)]
pub struct SaveFileOptions {
    pub expected_mtime_ms: Option<f64>,
    pub expected_hash: Option<String>,
    pub create_if_missing: Option<bool>,
}

/// Result of [`save_file`] and [`create_file`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SaveFileResult {
    pub path: String,
    pub size: u64,
    pub mtime_ms: f64,
    pub hash: String,
    pub created: bool,
}

/// Result of [`rename_entry`] and [`move_entry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MoveResult {
    pub from: String,
    pub to: String,
}

/// Type of deleted workspace entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeletedEntryType {
    File,
    Directory,
    Symlink,
}

/// Result of [`delete_entry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeleteResult {
    pub path: String,
    #[serde(rename = "type")]
    pub entry_type: DeletedEntryType,
}

/// Options for [`search_workspace`].
#[derive(Debug, Clone, Default)]
pub struct SearchOptions {
    pub regex: bool,
    pub case_sensitive: bool,
    pub whole_word: bool,
    pub include_ignored: bool,
    pub max_results: Option<usize>,
    pub max_files: Option<usize>,
    pub max_file_bytes: Option<u64>,
    pub max_matches_per_file: Option<usize>,
    pub skip_sensitive: bool,
}

/// Single search hit returned by [`search_workspace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchMatch {
    pub path: String,
    pub line: usize,
    pub column: usize,
    pub length: usize,
    pub line_text: String,
    pub match_text: String,
}

/// Per-file error recorded during workspace search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchFileError {
    pub path: String,
    pub error: String,
}

/// Result of [`search_workspace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchResult {
    pub matches: Vec<SearchMatch>,
    pub file_count: usize,
    pub scanned_files: usize,
    pub total_matches: usize,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub errors: Option<Vec<SearchFileError>>,
}

/// Options for [`replace_in_workspace`].
#[derive(Debug, Clone, Default)]
pub struct ReplaceOptions {
    pub search: SearchOptions,
    pub paths: Option<Vec<String>>,
    pub apply: bool,
    pub expected_hashes: Option<BTreeMap<String, String>>,
}

/// Sample replacement line shown in a replace preview.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplaceSample {
    pub line: usize,
    pub before: String,
    pub after: String,
}

/// Per-file summary returned by [`replace_in_workspace`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplaceFilePreview {
    pub path: String,
    pub replacements: usize,
    pub before_hash: String,
    pub before_mtime_ms: f64,
    pub after_size: usize,
    pub sensitive: bool,
    pub sample: Vec<ReplaceSample>,
}

/// Conflict encountered during [`replace_in_workspace`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplaceConflict {
    pub path: String,
    pub reason: String,
}

/// Result of [`replace_in_workspace`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplaceResult {
    pub applied: bool,
    pub files: Vec<ReplaceFilePreview>,
    pub total_replacements: usize,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conflicts: Option<Vec<ReplaceConflict>>,
}

/// Explicit-argv command descriptor returned by [`build_reveal_command`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RevealCommand {
    pub command: String,
    pub args: Vec<String>,
    pub target: PathBuf,
}

/// Undo/redo snapshot stored under `<data>/snapshots/<uuid>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub root: String,
    pub name: String,
    pub before: Option<String>,
    pub after: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<f64>,
}

/// Snapshot entry enriched with its ID and serialized size.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotRecord {
    pub id: String,
    pub root: String,
    pub name: String,
    pub before: Option<String>,
    pub after: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<f64>,
    pub size_bytes: u64,
}

/// Retention policy for [`prune_snapshots`].
#[derive(Debug, Clone, Default)]
pub struct PrunePolicy {
    pub max_age_ms: Option<f64>,
    pub max_count: Option<usize>,
    pub max_total_bytes: Option<u64>,
    pub keep_task_ids: Vec<String>,
}

/// Summary returned by [`prune_snapshots`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PruneResult {
    pub deleted_ids: Vec<String>,
    pub remaining_count: usize,
    pub remaining_bytes: u64,
}

// ============================================================================
// Hashing, paths, locking, and low-level helpers
// ============================================================================

/// Returns lowercase hex SHA-256 of raw bytes.
pub fn hash_bytes(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

/// Returns lowercase hex SHA-256 of UTF-8 text.
pub fn hash_text(text: &str) -> String {
    sha256_hex(text.as_bytes())
}

/// Strips Windows `\\?\` or `\\?\UNC\` verbatim prefixes emitted by `fs::canonicalize`.
pub(crate) fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path.to_path_buf()
    }
}

fn normalize_lexical_abs(path: &Path) -> PathBuf {
    let mut prefix: Option<PathBuf> = None;
    let mut has_root = false;
    let mut stack: Vec<std::ffi::OsString> = Vec::new();
    for component in path.components() {
        match component {
            Component::Prefix(p) => prefix = Some(PathBuf::from(p.as_os_str())),
            Component::RootDir => has_root = true,
            Component::CurDir => {}
            Component::ParentDir => {
                if let Some(last) = stack.last() {
                    if last != ".." {
                        stack.pop();
                        continue;
                    }
                }
                if !has_root {
                    stack.push(component.as_os_str().to_os_string());
                }
            }
            Component::Normal(name) => stack.push(name.to_os_string()),
        }
    }
    let mut out = PathBuf::new();
    if let Some(p) = prefix {
        out.push(p);
    }
    if has_root {
        out.push(std::path::MAIN_SEPARATOR.to_string());
    }
    for seg in stack {
        out.push(seg);
    }
    strip_verbatim_prefix(&out)
}

/// Compares two workspace root paths (case-insensitive on Windows, exact on POSIX).
pub fn roots_match(a: &Path, b: &Path) -> bool {
    let norm_a = normalize_lexical_abs(a)
        .to_string_lossy()
        .trim_end_matches(['/', '\\'])
        .to_string();
    let norm_b = normalize_lexical_abs(b)
        .to_string_lossy()
        .trim_end_matches(['/', '\\'])
        .to_string();
    if cfg!(windows) {
        norm_a.eq_ignore_ascii_case(&norm_b)
    } else {
        norm_a == norm_b
    }
}

fn normalize_rel(p: &str) -> String {
    let replaced = p.replace('\\', "/");
    let stripped = replaced.strip_prefix("./").unwrap_or(&replaced);
    stripped.trim_end_matches('/').to_string()
}

pub(crate) fn is_inside_lexical(target: &Path, base: &Path) -> bool {
    let t_raw = strip_verbatim_prefix(target)
        .to_string_lossy()
        .replace('/', std::path::MAIN_SEPARATOR_STR);
    let b_raw = strip_verbatim_prefix(base)
        .to_string_lossy()
        .replace('/', std::path::MAIN_SEPARATOR_STR);
    let (t, b) = if cfg!(windows) {
        (t_raw.to_ascii_lowercase(), b_raw.to_ascii_lowercase())
    } else {
        (t_raw, b_raw)
    };
    if t == b {
        return true;
    }
    let sep = std::path::MAIN_SEPARATOR;
    let prefix = if b.ends_with(sep) {
        b
    } else {
        format!("{b}{sep}")
    };
    t.starts_with(&prefix)
}

fn is_default_ignored_dir(name: &str) -> bool {
    DEFAULT_IGNORED_DIRS.contains(&name)
}

fn is_git_internal_rel(rel: &str) -> bool {
    rel == ".git" || rel.starts_with(".git/")
}

fn validate_relative_segments(
    raw_path: &str,
    allow_empty_or_dot: bool,
) -> Result<String, WorkspaceError> {
    if raw_path.contains('\0') || raw_path.contains(':') {
        return Err(WorkspaceError::InvalidInput(
            "Choose a project file.".into(),
        ));
    }
    if Path::new(raw_path).is_absolute() || raw_path.starts_with('/') || raw_path.starts_with('\\')
    {
        return Err(WorkspaceError::InvalidInput(
            "Choose a project file.".into(),
        ));
    }
    let trimmed = raw_path.replace('\\', "/");
    if trimmed.is_empty() || trimmed == "." {
        return if allow_empty_or_dot {
            Ok(".".into())
        } else {
            Err(WorkspaceError::InvalidInput(
                "Choose a project file.".into(),
            ))
        };
    }
    let mut segments = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(WorkspaceError::InvalidInput(
                "Path escapes the project workspace.".into(),
            ));
        }
        if cfg!(windows) && has_reserved_windows_device_name(seg) {
            return Err(WorkspaceError::ReservedName(format!(
                "Reserved filename is not allowed: {seg}"
            )));
        }
        segments.push(seg);
    }
    if segments.is_empty() {
        return if allow_empty_or_dot {
            Ok(".".into())
        } else {
            Err(WorkspaceError::InvalidInput(
                "Choose a project file.".into(),
            ))
        };
    }
    Ok(segments.join("/"))
}

struct SafeTarget {
    root_real: PathBuf,
    full: PathBuf,
    rel: String,
}

fn resolve_safe_target(
    root: &Path,
    rel_path: &str,
    allow_root: bool,
    forbid_symlink: bool,
    must_exist: bool,
) -> Result<SafeTarget, WorkspaceError> {
    let root_str = root.to_string_lossy();
    if !root.is_absolute() || root_str.contains('\0') {
        return Err(WorkspaceError::InvalidInput(
            "Open a valid project folder.".into(),
        ));
    }
    let root_meta = fs::metadata(root)?;
    if !root_meta.is_dir() {
        return Err(WorkspaceError::InvalidInput(
            "Open a valid project folder.".into(),
        ));
    }
    let root_real = strip_verbatim_prefix(&fs::canonicalize(root)?);
    let rel = validate_relative_segments(rel_path, allow_root)?;
    let full = strip_verbatim_prefix(&resolve_safe_path(&rel, &root_real, false)?);
    if !is_inside_lexical(&full, &root_real) {
        return Err(WorkspaceError::InvalidInput(
            "Path escapes the project workspace.".into(),
        ));
    }
    if !allow_root && roots_match(&full, &root_real) {
        return Err(WorkspaceError::InvalidInput(
            "Operation cannot target the project root.".into(),
        ));
    }

    match fs::symlink_metadata(&full) {
        Ok(info) => {
            if info.file_type().is_symlink() && forbid_symlink {
                return Err(WorkspaceError::InvalidInput(
                    "Symbolic links are not allowed for this operation.".into(),
                ));
            }
            if !info.file_type().is_symlink() {
                let target_real = strip_verbatim_prefix(&fs::canonicalize(&full)?);
                if !is_inside_lexical(&target_real, &root_real) {
                    return Err(WorkspaceError::InvalidInput(
                        "Path resolves outside the project workspace.".into(),
                    ));
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if must_exist {
                return Err(WorkspaceError::Io(err));
            }
            let mut cursor_opt = full.parent();
            while let Some(cursor) = cursor_opt {
                match fs::symlink_metadata(cursor) {
                    Ok(a_info) => {
                        if a_info.file_type().is_symlink() && forbid_symlink {
                            return Err(WorkspaceError::InvalidInput(
                                "Parent directory is a symbolic link.".into(),
                            ));
                        }
                        let a_real = strip_verbatim_prefix(&fs::canonicalize(cursor)?);
                        if !is_inside_lexical(&a_real, &root_real) {
                            return Err(WorkspaceError::InvalidInput(
                                "Path resolves outside the project workspace.".into(),
                            ));
                        }
                        break;
                    }
                    Err(a_err) if a_err.kind() == std::io::ErrorKind::NotFound => {
                        if roots_match(cursor, &root_real) {
                            break;
                        }
                        cursor_opt = cursor.parent();
                    }
                    Err(a_err) => return Err(WorkspaceError::Io(a_err)),
                }
            }
        }
        Err(err) => return Err(WorkspaceError::Io(err)),
    }

    Ok(SafeTarget {
        root_real,
        full,
        rel,
    })
}

fn file_at(root: &Path, path: &str, allow_root: bool) -> Result<PathBuf, WorkspaceError> {
    if !root.is_absolute() || path.is_empty() || path.contains(':') || path.contains('\0') {
        return Err(WorkspaceError::InvalidInput(
            "Choose a project file.".into(),
        ));
    }
    if Path::new(path).is_absolute() {
        return Err(WorkspaceError::InvalidInput(
            "Choose a project file.".into(),
        ));
    }
    if !allow_root {
        validate_relative_segments(path, false)?;
    } else if path != "." {
        validate_relative_segments(path, true)?;
    }
    Ok(strip_verbatim_prefix(&resolve_safe_path(
        path, root, false,
    )?))
}

fn create_ignore_matcher(root_real: &Path) -> IgnoreFilter {
    let mut filter = IgnoreFilter::new();
    // Neutralize `tools::search`'s built-in noise exclusions so only `.gitignore`
    // rules apply, matching `desktop/workspace.ts` `createIgnoreMatcher`.
    filter.add_rule("", "!**");
    let gitignore_path = root_real.join(".gitignore");
    if let Ok(meta) = fs::symlink_metadata(&gitignore_path) {
        if meta.is_file() && !meta.file_type().is_symlink() && meta.len() <= MAX_GITIGNORE_BYTES {
            if let Ok(content) = fs::read_to_string(&gitignore_path) {
                filter.add_gitignore_content("", &content);
            }
        }
    }
    filter
}

fn load_nested_gitignore(filter: &mut IgnoreFilter, root_real: &Path, rel_dir: &str) {
    if rel_dir.is_empty() || rel_dir == "." {
        return;
    }
    let nested_path = root_real.join(rel_dir).join(".gitignore");
    if let Ok(meta) = fs::symlink_metadata(&nested_path) {
        if meta.is_file() && !meta.file_type().is_symlink() && meta.len() <= MAX_GITIGNORE_BYTES {
            if let Ok(content) = fs::read_to_string(&nested_path) {
                filter.add_gitignore_content(&normalize_rel(rel_dir), &content);
            }
        }
    }
}

pub(crate) fn metadata_mtime_ms(meta: &fs::Metadata) -> f64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

pub(crate) fn is_hard_linked(meta: &fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.nlink() > 1
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        false
    }
}

fn file_mode(meta: &fs::Metadata) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        Some(meta.permissions().mode())
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        None
    }
}

fn write_atomic_with_mode(target: &Path, bytes: &[u8], mode: Option<u32>) -> std::io::Result<()> {
    write_file_atomic(target, bytes, false)?;
    #[cfg(unix)]
    if let Some(m) = mode {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(target, fs::Permissions::from_mode(m));
    }
    #[cfg(not(unix))]
    let _ = mode;
    Ok(())
}

fn write_exclusive_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

pub(crate) fn is_binary_buffer(bytes: &[u8]) -> bool {
    let check_len = bytes.len().min(8192);
    bytes[..check_len].contains(&0)
}

fn detect_eol(text: &str) -> &'static str {
    if text.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

fn is_valid_uuid(id: &str) -> bool {
    UUID_RE.is_match(id)
}

fn generate_uuid_v4() -> String {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = SNAPSHOT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let seed = format!("{pid}:{nonce}:{seq}");
    let digest = crate::util::sha256(seed.as_bytes());
    let mut b = [0u8; 16];
    b.copy_from_slice(&digest[..16]);
    // Set RFC 4122 version 4 and variant bits.
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

fn lock_key(path: &Path) -> String {
    let s = path.to_string_lossy().to_string();
    if cfg!(windows) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

struct LockGuard {
    table: &'static LazyLock<Mutex<HashSet<String>>>,
    key: String,
}

impl LockGuard {
    fn acquire(
        table: &'static LazyLock<Mutex<HashSet<String>>>,
        key: String,
        busy_msg: &str,
    ) -> Result<Self, WorkspaceError> {
        let mut set = table
            .lock()
            .map_err(|_| WorkspaceError::InvalidInput("Lock poisoned.".into()))?;
        if set.contains(&key) {
            return Err(WorkspaceError::InvalidInput(busy_msg.into()));
        }
        set.insert(key.clone());
        Ok(Self { table, key })
    }
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        if let Ok(mut set) = self.table.lock() {
            set.remove(&self.key);
        }
    }
}

fn compare_natural_ci(a: &str, b: &str) -> CmpOrdering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let (mut i, mut j) = (0, 0);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let start_i = i;
            let start_j = j;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let num_a = a[start_i..i].trim_start_matches('0');
            let num_b = b[start_j..j].trim_start_matches('0');
            match num_a.len().cmp(&num_b.len()).then_with(|| num_a.cmp(num_b)) {
                CmpOrdering::Equal => continue,
                ord => return ord,
            }
        }
        let ca = ab[i].to_ascii_lowercase();
        let cb = bb[j].to_ascii_lowercase();
        if ca != cb {
            return ca.cmp(&cb);
        }
        i += 1;
        j += 1;
    }
    ab.len().cmp(&bb.len()).then_with(|| a.cmp(b))
}

fn parse_image_dimensions(bytes: &[u8], mime: &str) -> (Option<u32>, Option<u32>) {
    match mime {
        "image/png" if bytes.len() >= 24 => {
            let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
            let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
            if w > 0 && h > 0 {
                (Some(w), Some(h))
            } else {
                (None, None)
            }
        }
        "image/gif" if bytes.len() >= 10 => {
            let w = u16::from_le_bytes([bytes[6], bytes[7]]) as u32;
            let h = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
            if w > 0 && h > 0 {
                (Some(w), Some(h))
            } else {
                (None, None)
            }
        }
        "image/bmp" if bytes.len() >= 26 => {
            let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs();
            let h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]).unsigned_abs();
            if w > 0 && h > 0 {
                (Some(w), Some(h))
            } else {
                (None, None)
            }
        }
        "image/jpeg" if bytes.len() >= 4 => {
            let mut offset = 2usize;
            while offset + 9 < bytes.len() {
                if bytes[offset] != 0xff {
                    break;
                }
                let marker = bytes[offset + 1];
                if matches!(marker, 0xc0..=0xc2) {
                    let h = u16::from_be_bytes([bytes[offset + 5], bytes[offset + 6]]) as u32;
                    let w = u16::from_be_bytes([bytes[offset + 7], bytes[offset + 8]]) as u32;
                    return if w > 0 && h > 0 {
                        (Some(w), Some(h))
                    } else {
                        (None, None)
                    };
                }
                let seg_len = u16::from_be_bytes([bytes[offset + 2], bytes[offset + 3]]) as usize;
                if seg_len < 2 {
                    break;
                }
                offset += 2 + seg_len;
            }
            (None, None)
        }
        "image/webp" if bytes.len() >= 30 => match &bytes[12..16] {
            b"VP8X" => {
                let w = 1 + u32::from_le_bytes([bytes[24], bytes[25], bytes[26], 0]);
                let h = 1 + u32::from_le_bytes([bytes[27], bytes[28], bytes[29], 0]);
                (Some(w), Some(h))
            }
            b"VP8 " => {
                let w = (u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3fff) as u32;
                let h = (u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3fff) as u32;
                if w > 0 && h > 0 {
                    (Some(w), Some(h))
                } else {
                    (None, None)
                }
            }
            b"VP8L" => {
                let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
                let w = (bits & 0x3fff) + 1;
                let h = ((bits >> 14) & 0x3fff) + 1;
                (Some(w), Some(h))
            }
            _ => (None, None),
        },
        _ => (None, None),
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let collected: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        collected
    } else {
        text.to_string()
    }
}

// ============================================================================
// Directory listing, inspection, reading, image preview
// ============================================================================

/// Lists workspace entries respecting `.gitignore` and optional substring query.
pub fn list_files(
    root: &Path,
    folder: &str,
    query: &str,
    options: &ListFilesOptions,
) -> Result<ListFilesResult, WorkspaceError> {
    let max_entries = options.max_entries.unwrap_or(500).clamp(1, 5000);
    let max_scanned = options.max_scanned.unwrap_or(500).clamp(1, 5000);
    let start_folder = if folder.is_empty() { "." } else { folder };

    let target = resolve_safe_target(root, start_folder, true, true, true)?;
    let mut ig = if options.include_ignored {
        None
    } else {
        Some(create_ignore_matcher(&target.root_real))
    };

    let mut results = Vec::new();
    let mut pending = std::collections::VecDeque::new();
    pending.push_back(target.rel);
    let mut scanned = 0usize;
    let needle = query.trim().to_ascii_lowercase();

    while let Some(at) = pending.pop_front() {
        if scanned >= max_scanned || results.len() >= max_entries {
            pending.push_front(at);
            break;
        }
        let at_full = file_at(&target.root_real, &at, true)?;
        let read_dir = match fs::read_dir(&at_full) {
            Ok(rd) => rd,
            Err(err) if scanned == 0 => return Err(WorkspaceError::Io(err)),
            Err(_) => {
                scanned += 1;
                continue;
            }
        };
        if let Some(ref mut filter) = ig {
            if at != "." {
                load_nested_gitignore(filter, &target.root_real, &at);
            }
        }
        scanned += 1;

        for entry_res in read_dir {
            let Ok(entry) = entry_res else {
                continue;
            };
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if ft.is_symlink() || !(ft.is_dir() || ft.is_file()) || name == ".git" {
                continue;
            }
            let rel_path = if at == "." {
                name.to_string()
            } else {
                format!("{at}/{name}")
            };
            let is_dir = ft.is_dir();
            let is_default_ignored = is_default_ignored_dir(name);
            let is_git_ignored = ig
                .as_ref()
                .is_some_and(|filter| filter.is_ignored(&rel_path, is_dir));
            let is_ignored = is_default_ignored || is_git_ignored;

            if !options.include_ignored && is_git_ignored {
                continue;
            }

            if !needle.is_empty()
                && is_dir
                && (options.include_ignored || (!is_default_ignored && !is_git_ignored))
            {
                pending.push_back(rel_path.clone());
            }

            if needle.is_empty() || rel_path.to_ascii_lowercase().contains(&needle) {
                results.push(WorkspaceEntry {
                    name: name.to_string(),
                    path: rel_path,
                    dir: is_dir,
                    ignored: is_ignored.then_some(true),
                    size: None,
                    mtime_ms: None,
                });
            }

            if !needle.is_empty() && results.len() >= max_entries {
                break;
            }
        }
    }

    results.sort_by(|a, b| {
        b.dir
            .cmp(&a.dir)
            .then_with(|| compare_natural_ci(&a.path, &b.path))
    });

    let limited = !pending.is_empty() || (!needle.is_empty() && results.len() >= max_entries);
    Ok(ListFilesResult {
        entries: results,
        limited,
    })
}

/// Inspects a workspace file without returning its contents.
pub fn inspect_file(root: &Path, path: &str) -> Result<FileInspection, WorkspaceError> {
    let target = resolve_safe_target(root, path, false, true, true)?;
    let info = fs::symlink_metadata(&target.full)?;
    if !info.is_file() {
        return Err(WorkspaceError::InvalidInput(
            "Selected path is not a file.".into(),
        ));
    }
    let name = Path::new(&target.rel)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&target.rel)
        .to_string();
    let sensitive = is_sensitive_file(&target.rel);
    let mtime_ms = metadata_mtime_ms(&info);
    let ext = Path::new(&target.rel)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_ascii_lowercase()));
    let mime = if ext.as_deref() == Some(".svg") {
        None
    } else {
        image_mime_from_path(&target.rel)
    };

    if let Some(mime_str) = mime {
        if info.len() > HARD_MAX_IMAGE_BYTES {
            return Ok(FileInspection {
                path: target.rel,
                name,
                kind: FileKind::Large,
                size: info.len(),
                mtime_ms,
                hash: None,
                sensitive,
                mime: Some(mime_str.to_string()),
                warning: Some(format!(
                    "Image file is {:.1} MB (exceeds preview limit).",
                    info.len() as f64 / (1024.0 * 1024.0)
                )),
            });
        }
        return Ok(FileInspection {
            path: target.rel,
            name,
            kind: FileKind::Image,
            size: info.len(),
            mtime_ms,
            hash: None,
            sensitive,
            mime: Some(mime_str.to_string()),
            warning: None,
        });
    }

    if info.len() > MAX_TEXT_BYTES {
        return Ok(FileInspection {
            path: target.rel,
            name,
            kind: FileKind::Large,
            size: info.len(),
            mtime_ms,
            hash: None,
            sensitive,
            mime: None,
            warning: Some(format!(
                "File is {:.1} MB. Preview supports text files up to 2 MB.",
                info.len() as f64 / (1024.0 * 1024.0)
            )),
        });
    }

    let bytes = fs::read(&target.full)?;
    let hash = hash_bytes(&bytes);
    if is_binary_buffer(&bytes) {
        return Ok(FileInspection {
            path: target.rel,
            name,
            kind: FileKind::Binary,
            size: info.len(),
            mtime_ms,
            hash: Some(hash),
            sensitive,
            mime: None,
            warning: Some("Binary file. Text preview unavailable.".into()),
        });
    }

    if std::str::from_utf8(&bytes).is_err() {
        return Ok(FileInspection {
            path: target.rel,
            name,
            kind: FileKind::Binary,
            size: info.len(),
            mtime_ms,
            hash: Some(hash),
            sensitive,
            mime: None,
            warning: Some("File is not valid UTF-8 text.".into()),
        });
    }

    Ok(FileInspection {
        path: target.rel,
        name,
        kind: FileKind::Text,
        size: info.len(),
        mtime_ms,
        hash: Some(hash),
        sensitive,
        mime: None,
        warning: None,
    })
}

/// Reads a UTF-8 text file from the workspace with hash, mtime, line count, and EOL metadata.
pub fn read_code(root: &Path, path: &str) -> Result<CodeFile, WorkspaceError> {
    let target = resolve_safe_target(root, path, false, true, true)?;
    let info = fs::symlink_metadata(&target.full)?;
    if !info.is_file() || info.len() > MAX_TEXT_BYTES {
        return Err(WorkspaceError::FileTooLarge(
            "Preview supports text files up to 2 MB.".into(),
        ));
    }
    let bytes = fs::read(&target.full)?;
    if bytes.contains(&0) {
        return Err(WorkspaceError::BinaryFile(
            "Binary file. Text preview unavailable.".into(),
        ));
    }
    let text = String::from_utf8(bytes.clone())
        .map_err(|_| WorkspaceError::BinaryFile("File is not valid UTF-8 text.".into()))?;
    let line_count = if text.is_empty() {
        0
    } else {
        text.split('\n').count()
    };
    let eol = detect_eol(&text).to_string();
    Ok(CodeFile {
        text,
        size: info.len(),
        sensitive: is_sensitive_file(&target.rel),
        mtime_ms: metadata_mtime_ms(&info),
        hash: hash_bytes(&bytes),
        line_count,
        eol,
    })
}

/// Reads an image file (including SVG) and returns dimensions plus base64 data URL.
pub fn read_image_preview(
    root: &Path,
    path: &str,
    max_bytes: Option<u64>,
) -> Result<ImagePreview, WorkspaceError> {
    let limit = max_bytes
        .unwrap_or(MAX_IMAGE_BYTES)
        .clamp(1024, HARD_MAX_IMAGE_BYTES);
    let target = resolve_safe_target(root, path, false, true, true)?;
    let mime = image_mime_from_path(&target.rel)
        .ok_or_else(|| WorkspaceError::UnsupportedImage("Unsupported image format.".into()))?;
    let info = fs::symlink_metadata(&target.full)?;
    if !info.is_file() {
        return Err(WorkspaceError::InvalidInput(
            "Image path is not a file.".into(),
        ));
    }
    if info.len() > limit {
        return Err(WorkspaceError::FileTooLarge(format!(
            "Image exceeds preview limit ({} MB).",
            (limit as f64 / (1024.0 * 1024.0)).round() as u64
        )));
    }
    let bytes = fs::read(&target.full)?;
    let (width, height) = parse_image_dimensions(&bytes, mime);
    let encoded = BASE64_STANDARD.encode(&bytes);
    let name = Path::new(&target.rel)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&target.rel)
        .to_string();
    Ok(ImagePreview {
        name,
        path: target.rel.clone(),
        mime: mime.to_string(),
        size: info.len(),
        mtime_ms: metadata_mtime_ms(&info),
        width,
        height,
        url: format!("data:{mime};base64,{encoded}"),
        sensitive: is_sensitive_file(&target.rel),
    })
}

// ============================================================================
// Save & CRUD operations
// ============================================================================

/// Saves a text file atomically with optimistic concurrency checks on hash and mtime.
pub fn save_file(
    root: &Path,
    path: &str,
    content: &str,
    options: &SaveFileOptions,
) -> Result<SaveFileResult, WorkspaceError> {
    let buf = content.as_bytes();
    if buf.len() as u64 > MAX_TEXT_BYTES {
        return Err(WorkspaceError::FileTooLarge(
            "Editor supports saving text files up to 2 MB.".into(),
        ));
    }
    let target = resolve_safe_target(root, path, false, true, false)?;
    let _guard = LockGuard::acquire(
        &FILE_LOCKS,
        lock_key(&target.full),
        "Another file operation is in progress.",
    )?;

    let existing_meta = match fs::symlink_metadata(&target.full) {
        Ok(m) => Some(m),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(WorkspaceError::Io(err)),
    };

    let Some(existing_info) = existing_meta else {
        if options.create_if_missing == Some(false) {
            return Err(WorkspaceError::Conflict {
                message: "File was deleted externally.".into(),
                path: target.rel,
                current_mtime_ms: None,
                current_hash: None,
            });
        }
        if options.expected_hash.is_some() || options.expected_mtime_ms.is_some() {
            return Err(WorkspaceError::Conflict {
                message: "File was deleted externally since you opened it.".into(),
                path: target.rel,
                current_mtime_ms: None,
                current_hash: None,
            });
        }
        if let Some(parent) = target.full.parent() {
            fs::create_dir_all(parent)?;
        }
        write_exclusive_bytes(&target.full, buf)?;
        let created_info = fs::symlink_metadata(&target.full)?;
        return Ok(SaveFileResult {
            path: target.rel,
            size: created_info.len(),
            mtime_ms: metadata_mtime_ms(&created_info),
            hash: hash_bytes(buf),
            created: true,
        });
    };

    if existing_info.file_type().is_symlink() || !existing_info.is_file() {
        return Err(WorkspaceError::InvalidInput(
            "Cannot overwrite a non-regular file or symbolic link.".into(),
        ));
    }
    if is_hard_linked(&existing_info) {
        return Err(WorkspaceError::InvalidInput(
            "Refusing to overwrite a hard-linked file.".into(),
        ));
    }

    let current_bytes = fs::read(&target.full)?;
    let current_hash = hash_bytes(&current_bytes);
    let current_mtime = metadata_mtime_ms(&existing_info);

    if let Some(ref expected_hash) = options.expected_hash {
        if &current_hash != expected_hash {
            return Err(WorkspaceError::Conflict {
                message: "File changed on disk since you opened it. Reload or resolve the conflict before saving.".into(),
                path: target.rel,
                current_mtime_ms: Some(current_mtime),
                current_hash: Some(current_hash),
            });
        }
    }

    if let Some(expected_mtime) = options.expected_mtime_ms {
        if (current_mtime - expected_mtime).abs() > 1.0 {
            return Err(WorkspaceError::Conflict {
                message: "File was modified externally since you opened it. Reload or resolve the conflict before saving.".into(),
                path: target.rel,
                current_mtime_ms: Some(current_mtime),
                current_hash: Some(current_hash),
            });
        }
    }

    write_atomic_with_mode(&target.full, buf, file_mode(&existing_info))?;
    let after_info = fs::symlink_metadata(&target.full)?;
    Ok(SaveFileResult {
        path: target.rel,
        size: after_info.len(),
        mtime_ms: metadata_mtime_ms(&after_info),
        hash: hash_bytes(buf),
        created: false,
    })
}

/// Creates a new file (or overwrites when `overwrite` is `true`). Blocks `.git` internals.
pub fn create_file(
    root: &Path,
    path: &str,
    content: &str,
    overwrite: bool,
) -> Result<SaveFileResult, WorkspaceError> {
    let buf = content.as_bytes();
    if buf.len() as u64 > MAX_TEXT_BYTES {
        return Err(WorkspaceError::FileTooLarge(
            "File exceeds 2 MB limit.".into(),
        ));
    }
    let target = resolve_safe_target(root, path, false, true, false)?;
    if is_git_internal_rel(&target.rel) {
        return Err(WorkspaceError::InvalidInput(
            "Cannot modify .git internals.".into(),
        ));
    }
    if let Some(parent) = target.full.parent() {
        fs::create_dir_all(parent)?;
        let parent_real = strip_verbatim_prefix(&fs::canonicalize(parent)?);
        if !is_inside_lexical(&parent_real, &target.root_real) {
            return Err(WorkspaceError::InvalidInput(
                "Target directory resolves outside the project workspace.".into(),
            ));
        }
    }

    let _guard = LockGuard::acquire(
        &FILE_LOCKS,
        lock_key(&target.full),
        "Another file operation is in progress.",
    )?;

    let mut created = true;
    if overwrite {
        match fs::symlink_metadata(&target.full) {
            Ok(existing) => {
                if existing.is_dir() {
                    return Err(WorkspaceError::InvalidInput(
                        "A folder already exists at this path.".into(),
                    ));
                }
                if existing.file_type().is_symlink() {
                    return Err(WorkspaceError::InvalidInput(
                        "Cannot overwrite a symbolic link.".into(),
                    ));
                }
                if is_hard_linked(&existing) {
                    return Err(WorkspaceError::InvalidInput(
                        "Refusing to overwrite a hard-linked file.".into(),
                    ));
                }
                created = false;
                write_atomic_with_mode(&target.full, buf, file_mode(&existing))?;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                write_exclusive_bytes(&target.full, buf)?;
            }
            Err(err) => return Err(WorkspaceError::Io(err)),
        }
    } else {
        match write_exclusive_bytes(&target.full, buf) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(WorkspaceError::InvalidInput(format!(
                    "File already exists: {}",
                    target.rel
                )));
            }
            Err(err) => return Err(WorkspaceError::Io(err)),
        }
    }

    let info = fs::symlink_metadata(&target.full)?;
    Ok(SaveFileResult {
        path: target.rel,
        size: info.len(),
        mtime_ms: metadata_mtime_ms(&info),
        hash: hash_bytes(buf),
        created,
    })
}

/// Creates a nested directory inside the workspace. Blocks `.git` internals.
pub fn create_directory(root: &Path, path: &str) -> Result<String, WorkspaceError> {
    let target = resolve_safe_target(root, path, false, true, false)?;
    if is_git_internal_rel(&target.rel) {
        return Err(WorkspaceError::InvalidInput(
            "Cannot modify .git internals.".into(),
        ));
    }
    match fs::symlink_metadata(&target.full) {
        Ok(existing) => {
            if !existing.is_dir() {
                return Err(WorkspaceError::InvalidInput(format!(
                    "A file already exists at: {}",
                    target.rel
                )));
            }
            return Ok(target.rel);
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(WorkspaceError::Io(err)),
    }
    fs::create_dir_all(&target.full)?;
    let created_real = strip_verbatim_prefix(&fs::canonicalize(&target.full)?);
    if !is_inside_lexical(&created_real, &target.root_real) {
        return Err(WorkspaceError::InvalidInput(
            "Created directory resolves outside the project workspace.".into(),
        ));
    }
    Ok(target.rel)
}

/// Renames a file or folder within its parent directory.
pub fn rename_entry(
    root: &Path,
    from_path: &str,
    new_name: &str,
) -> Result<MoveResult, WorkspaceError> {
    if new_name.trim().is_empty()
        || new_name.contains('/')
        || new_name.contains('\\')
        || new_name.contains('\0')
        || new_name.contains(':')
        || new_name == "."
        || new_name == ".."
    {
        return Err(WorkspaceError::InvalidInput(
            "Enter a valid file or folder name.".into(),
        ));
    }
    if cfg!(windows) && has_reserved_windows_device_name(new_name) {
        return Err(WorkspaceError::ReservedName(format!(
            "Reserved filename is not allowed: {new_name}"
        )));
    }
    let src = resolve_safe_target(root, from_path, false, true, true)?;
    let parent = Path::new(&src.rel)
        .parent()
        .and_then(|p| p.to_str())
        .unwrap_or("");
    let target_rel = if parent.is_empty() || parent == "." {
        new_name.to_string()
    } else {
        normalize_rel(&format!("{parent}/{new_name}"))
    };
    move_entry(root, &src.rel, &target_rel, false)
}

/// Moves a file or folder to a new workspace-relative destination.
pub fn move_entry(
    root: &Path,
    from_path: &str,
    to_path: &str,
    overwrite: bool,
) -> Result<MoveResult, WorkspaceError> {
    let src = resolve_safe_target(root, from_path, false, true, true)?;
    if is_git_internal_rel(&src.rel) {
        return Err(WorkspaceError::InvalidInput(
            "Cannot modify .git internals.".into(),
        ));
    }
    let dst = resolve_safe_target(root, to_path, false, true, false)?;
    if is_git_internal_rel(&dst.rel) {
        return Err(WorkspaceError::InvalidInput(
            "Cannot modify .git internals.".into(),
        ));
    }
    if src.full == dst.full {
        return Ok(MoveResult {
            from: src.rel,
            to: dst.rel,
        });
    }

    let src_info = fs::symlink_metadata(&src.full)?;
    if src_info.is_dir() && is_inside_lexical(&dst.full, &src.full) {
        return Err(WorkspaceError::InvalidInput(
            "Cannot move a folder into itself.".into(),
        ));
    }

    match fs::symlink_metadata(&dst.full) {
        Ok(dst_info) => {
            if !overwrite {
                return Err(WorkspaceError::InvalidInput(format!(
                    "Destination already exists: {}",
                    dst.rel
                )));
            }
            if dst_info.is_dir() != src_info.is_dir() {
                return Err(WorkspaceError::InvalidInput(
                    "Cannot replace a file with a folder or a folder with a file.".into(),
                ));
            }
            if dst_info.file_type().is_symlink() {
                return Err(WorkspaceError::InvalidInput(
                    "Cannot overwrite a symbolic link.".into(),
                ));
            }
            let same_ci = cfg!(windows) && roots_match(&src.full, &dst.full);
            if !same_ci {
                if dst_info.is_dir() {
                    fs::remove_dir_all(&dst.full)?;
                } else {
                    fs::remove_file(&dst.full)?;
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(WorkspaceError::Io(err)),
    }

    if let Some(dst_parent) = dst.full.parent() {
        fs::create_dir_all(dst_parent)?;
        let dst_parent_real = strip_verbatim_prefix(&fs::canonicalize(dst_parent)?);
        if !is_inside_lexical(&dst_parent_real, &dst.root_real) {
            return Err(WorkspaceError::InvalidInput(
                "Destination resolves outside the project workspace.".into(),
            ));
        }
    }
    fs::rename(&src.full, &dst.full)?;
    Ok(MoveResult {
        from: src.rel,
        to: dst.rel,
    })
}

/// Deletes a file, symlink, or directory. Refuses non-empty directories unless `recursive` is set.
pub fn delete_entry(
    root: &Path,
    path: &str,
    recursive: bool,
) -> Result<DeleteResult, WorkspaceError> {
    let target = resolve_safe_target(root, path, false, false, true)?;
    if is_git_internal_rel(&target.rel) {
        return Err(WorkspaceError::InvalidInput(
            "Cannot delete .git internals.".into(),
        ));
    }
    let info = fs::symlink_metadata(&target.full)?;
    if info.file_type().is_symlink() {
        // On Windows, directory symlinks require remove_dir; file symlinks require remove_file.
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileTypeExt;
            if info.file_type().is_symlink_dir() {
                fs::remove_dir(&target.full)?;
            } else {
                fs::remove_file(&target.full)?;
            }
        }
        #[cfg(not(windows))]
        {
            fs::remove_file(&target.full)?;
        }
        return Ok(DeleteResult {
            path: target.rel,
            entry_type: DeletedEntryType::Symlink,
        });
    }
    if info.is_dir() {
        if !recursive {
            let has_children = fs::read_dir(&target.full)?.next().is_some();
            if has_children {
                return Err(WorkspaceError::InvalidInput(
                    "Folder is not empty. Confirm recursive deletion.".into(),
                ));
            }
            fs::remove_dir(&target.full)?;
        } else {
            fs::remove_dir_all(&target.full)?;
        }
        return Ok(DeleteResult {
            path: target.rel,
            entry_type: DeletedEntryType::Directory,
        });
    }
    fs::remove_file(&target.full)?;
    Ok(DeleteResult {
        path: target.rel,
        entry_type: DeletedEntryType::File,
    })
}

// ============================================================================
// Search & Replace
// ============================================================================

fn build_search_regex(query: &str, options: &SearchOptions) -> Result<Regex, WorkspaceError> {
    if query.is_empty() {
        return Err(WorkspaceError::InvalidInput("Enter a search query.".into()));
    }
    let mut pattern = if options.regex {
        query.to_string()
    } else {
        regex::escape(query)
    };
    if options.whole_word {
        pattern = format!(r"\b(?:{pattern})\b");
    }
    RegexBuilder::new(&pattern)
        .case_insensitive(!options.case_sensitive)
        .build()
        .map_err(|err| WorkspaceError::InvalidPattern(format!("Invalid search pattern: {err}")))
}

fn collect_searchable_files(root_real: &Path, options: &SearchOptions) -> (Vec<String>, bool) {
    let max_files = options
        .max_files
        .unwrap_or(DEFAULT_MAX_SEARCH_FILES)
        .clamp(1, 20_000);
    let mut ig = if options.include_ignored {
        None
    } else {
        Some(create_ignore_matcher(root_real))
    };
    let mut files = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(".".to_string());
    let mut truncated = false;

    while let Some(rel_dir) = queue.pop_front() {
        if files.len() >= max_files {
            truncated = true;
            break;
        }
        let abs_dir = if rel_dir == "." {
            root_real.to_path_buf()
        } else {
            match file_at(root_real, &rel_dir, true) {
                Ok(p) => p,
                Err(_) => continue,
            }
        };
        let Ok(read_dir) = fs::read_dir(&abs_dir) else {
            continue;
        };
        if let Some(ref mut filter) = ig {
            if rel_dir != "." {
                load_nested_gitignore(filter, root_real, &rel_dir);
            }
        }
        for entry_res in read_dir {
            let Ok(entry) = entry_res else {
                continue;
            };
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if ft.is_symlink() || name == ".git" {
                continue;
            }
            let rel_path = if rel_dir == "." {
                name.to_string()
            } else {
                format!("{rel_dir}/{name}")
            };
            if ft.is_dir() {
                if !options.include_ignored && is_default_ignored_dir(name) {
                    continue;
                }
                if ig.as_ref().is_some_and(|f| f.is_ignored(&rel_path, true)) {
                    continue;
                }
                queue.push_back(rel_path);
            } else if ft.is_file() {
                if ig.as_ref().is_some_and(|f| f.is_ignored(&rel_path, false)) {
                    continue;
                }
                if options.skip_sensitive && is_sensitive_file(&rel_path) {
                    continue;
                }
                files.push(rel_path);
                if files.len() >= max_files {
                    truncated = true;
                    break;
                }
            }
        }
    }
    (files, truncated)
}

/// Searches UTF-8 text files across the workspace while honoring `.gitignore` and bounds.
pub fn search_workspace(
    root: &Path,
    query: &str,
    options: &SearchOptions,
) -> Result<SearchResult, WorkspaceError> {
    let re = build_search_regex(query, options)?;
    let max_results = options
        .max_results
        .unwrap_or(DEFAULT_MAX_SEARCH_RESULTS)
        .clamp(1, 5000);
    let max_file_bytes = options
        .max_file_bytes
        .unwrap_or(MAX_SEARCH_FILE_BYTES)
        .clamp(1024, MAX_TEXT_BYTES);
    let max_matches_per_file = options
        .max_matches_per_file
        .unwrap_or(100)
        .clamp(1, max_results);

    let target = resolve_safe_target(root, ".", true, true, true)?;
    let (files, files_truncated) = collect_searchable_files(&target.root_real, options);

    let mut matches = Vec::new();
    let mut errors = Vec::new();
    let mut file_count = 0usize;
    let mut scanned_files = 0usize;
    let mut truncated = files_truncated;

    for rel_path in files {
        if matches.len() >= max_results {
            truncated = true;
            break;
        }
        let abs_path = file_at(&target.root_real, &rel_path, false)?;
        let Ok(info) = fs::symlink_metadata(&abs_path) else {
            continue;
        };
        if !info.is_file() || info.file_type().is_symlink() || info.len() > max_file_bytes {
            continue;
        }
        let bytes = match fs::read(&abs_path) {
            Ok(b) => b,
            Err(err) => {
                errors.push(SearchFileError {
                    path: rel_path,
                    error: err.to_string(),
                });
                continue;
            }
        };
        if is_binary_buffer(&bytes) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        scanned_files += 1;

        let mut file_matches = 0usize;
        for (line_idx, raw_line) in text.split('\n').enumerate() {
            let line_text = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            for m in re.find_iter(line_text) {
                if m.as_str().is_empty() {
                    continue;
                }
                let column = line_text[..m.start()].chars().count() + 1;
                let length = m.as_str().chars().count();
                let display_line = if line_text.chars().count() > 500 {
                    format!("{}…", truncate_chars(line_text, 500))
                } else {
                    line_text.to_string()
                };
                matches.push(SearchMatch {
                    path: rel_path.clone(),
                    line: line_idx + 1,
                    column,
                    length,
                    line_text: display_line,
                    match_text: m.as_str().to_string(),
                });
                file_matches += 1;
                if file_matches >= max_matches_per_file || matches.len() >= max_results {
                    truncated = true;
                    break;
                }
            }
            if file_matches >= max_matches_per_file || matches.len() >= max_results {
                break;
            }
        }
        if file_matches > 0 {
            file_count += 1;
        }
    }

    let total_matches = matches.len();
    Ok(SearchResult {
        matches,
        file_count,
        scanned_files,
        total_matches,
        truncated,
        errors: (!errors.is_empty()).then_some(errors),
    })
}

fn expand_regex_replacement(template: &str, caps: &Captures<'_>) -> String {
    let full = caps.get(0).map(|m| m.as_str()).unwrap_or("");
    REPLACEMENT_TOKEN_RE
        .replace_all(template, |t: &Captures<'_>| {
            let token = t.get(1).map(|m| m.as_str()).unwrap_or("");
            match token {
                "$" => "$".to_string(),
                "&" => full.to_string(),
                digits => {
                    let idx: usize = digits.parse().unwrap_or(0);
                    if idx >= 1 && idx < caps.len() {
                        caps.get(idx).map(|m| m.as_str()).unwrap_or("").to_string()
                    } else {
                        String::new()
                    }
                }
            }
        })
        .into_owned()
}

/// Previews or atomically applies workspace-wide search-and-replace.
pub fn replace_in_workspace(
    root: &Path,
    query: &str,
    replacement: &str,
    options: &ReplaceOptions,
) -> Result<ReplaceResult, WorkspaceError> {
    let re = build_search_regex(query, &options.search)?;
    let max_file_bytes = options
        .search
        .max_file_bytes
        .unwrap_or(MAX_SEARCH_FILE_BYTES)
        .clamp(1024, MAX_TEXT_BYTES);
    let target = resolve_safe_target(root, ".", true, true, true)?;

    let (target_paths, truncated) = if let Some(ref explicit) = options.paths {
        if explicit.is_empty() {
            collect_searchable_files(&target.root_real, &options.search)
        } else {
            let mut checked = Vec::with_capacity(explicit.len());
            for p in explicit {
                let c = resolve_safe_target(&target.root_real, p, false, true, true)?;
                checked.push(c.rel);
            }
            (checked, false)
        }
    } else {
        collect_searchable_files(&target.root_real, &options.search)
    };

    struct StagedReplace {
        rel: String,
        full: PathBuf,
        mode: Option<u32>,
        before_hash: String,
        after_buf: Vec<u8>,
        preview: ReplaceFilePreview,
    }

    let mut staged: Vec<StagedReplace> = Vec::new();
    let mut conflicts: Vec<ReplaceConflict> = Vec::new();
    let mut total_replacements = 0usize;

    for rel_path in target_paths {
        let abs_path = file_at(&target.root_real, &rel_path, false)?;
        let info = match fs::symlink_metadata(&abs_path) {
            Ok(m) => m,
            Err(_) => {
                if options
                    .expected_hashes
                    .as_ref()
                    .is_some_and(|m| m.contains_key(&rel_path))
                {
                    conflicts.push(ReplaceConflict {
                        path: rel_path,
                        reason: "File was deleted externally.".into(),
                    });
                }
                continue;
            }
        };
        if !info.is_file() || info.file_type().is_symlink() || info.len() > max_file_bytes {
            continue;
        }
        if options.search.skip_sensitive && is_sensitive_file(&rel_path) {
            continue;
        }

        let bytes = fs::read(&abs_path)?;
        if is_binary_buffer(&bytes) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };

        let before_hash = hash_bytes(&bytes);
        if let Some(expected_hash) = options
            .expected_hashes
            .as_ref()
            .and_then(|m| m.get(&rel_path))
        {
            if expected_hash != &before_hash {
                conflicts.push(ReplaceConflict {
                    path: rel_path,
                    reason: "File changed on disk since preview.".into(),
                });
                continue;
            }
        }

        let mut replacements = 0usize;
        let mut sample = Vec::new();
        let eol = detect_eol(text);
        let mut updated_lines = Vec::new();

        for (idx, raw_line) in text.split('\n').enumerate() {
            let line_text = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            let mut line_count = 0usize;
            let next_line = re
                .replace_all(line_text, |caps: &Captures<'_>| {
                    let full = caps.get(0).map(|m| m.as_str()).unwrap_or("");
                    if full.is_empty() {
                        return String::new();
                    }
                    line_count += 1;
                    if !options.search.regex {
                        replacement.to_string()
                    } else {
                        expand_regex_replacement(replacement, caps)
                    }
                })
                .into_owned();
            if line_count > 0 {
                replacements += line_count;
                if sample.len() < 5 {
                    sample.push(ReplaceSample {
                        line: idx + 1,
                        before: truncate_chars(line_text, 300),
                        after: truncate_chars(&next_line, 300),
                    });
                }
            }
            updated_lines.push(next_line);
        }

        if replacements == 0 {
            continue;
        }

        let after_text = updated_lines.join(eol);
        let after_buf = after_text.into_bytes();
        if after_buf.len() as u64 > MAX_TEXT_BYTES {
            conflicts.push(ReplaceConflict {
                path: rel_path,
                reason: "Result exceeds 2 MB limit.".into(),
            });
            continue;
        }
        let before_mtime_ms = metadata_mtime_ms(&info);
        total_replacements += replacements;
        staged.push(StagedReplace {
            rel: rel_path.clone(),
            full: abs_path,
            mode: file_mode(&info),
            before_hash: before_hash.clone(),
            preview: ReplaceFilePreview {
                path: rel_path.clone(),
                replacements,
                before_hash,
                before_mtime_ms,
                after_size: after_buf.len(),
                sensitive: is_sensitive_file(&rel_path),
                sample,
            },
            after_buf,
        });
    }

    if options.apply && !conflicts.is_empty() {
        return Ok(ReplaceResult {
            applied: false,
            files: staged.into_iter().map(|s| s.preview).collect(),
            total_replacements,
            truncated,
            conflicts: Some(conflicts),
        });
    }

    if options.apply {
        let mut lock_keys: Vec<String> = staged.iter().map(|s| lock_key(&s.full)).collect();
        lock_keys.sort();
        lock_keys.dedup();
        let mut guards = Vec::with_capacity(lock_keys.len());
        for key in lock_keys {
            guards.push(LockGuard::acquire(
                &FILE_LOCKS,
                key,
                "Another file operation is in progress.",
            )?);
        }
        // Validate every file before writing so concurrent changes never leave partial edits.
        for item in &staged {
            let current_bytes = fs::read(&item.full)?;
            if hash_bytes(&current_bytes) != item.before_hash {
                conflicts.push(ReplaceConflict {
                    path: item.rel.clone(),
                    reason: "File changed during replace.".into(),
                });
            }
        }
        if conflicts.is_empty() {
            for item in &staged {
                write_atomic_with_mode(&item.full, &item.after_buf, item.mode)?;
            }
        }
        drop(guards);
    }

    Ok(ReplaceResult {
        applied: options.apply && conflicts.is_empty(),
        files: staged.into_iter().map(|s| s.preview).collect(),
        total_replacements,
        truncated,
        conflicts: (!conflicts.is_empty()).then_some(conflicts),
    })
}

// ============================================================================
// Pinned files persistence
// ============================================================================

type PinsStore = BTreeMap<String, Vec<String>>;

static PINS_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

fn pins_store_path(data_dir: &Path) -> PathBuf {
    data_dir.join("workspace-pins.json")
}

fn project_key(root: &Path) -> String {
    let normalized = normalize_lexical_abs(root)
        .to_string_lossy()
        .trim_end_matches(['/', '\\'])
        .to_string();
    let key_src = if cfg!(windows) {
        normalized.to_ascii_lowercase()
    } else {
        normalized
    };
    sha256_hex(key_src.as_bytes())[..24].to_string()
}

fn read_pins_store(data_dir: &Path) -> PinsStore {
    let Ok(raw) = fs::read_to_string(pins_store_path(data_dir)) else {
        return BTreeMap::new();
    };
    serde_json::from_str::<PinsStore>(&raw).unwrap_or_default()
}

fn write_pins_store(data_dir: &Path, store: &PinsStore) -> Result<(), WorkspaceError> {
    let json = serde_json::to_vec_pretty(store)
        .map_err(|err| WorkspaceError::Json(format!("Failed to serialize pins: {err}")))?;
    write_file_atomic(&pins_store_path(data_dir), &json, true)?;
    Ok(())
}

/// Lists pinned file paths for a project workspace.
pub fn list_pinned_files(data_dir: &Path, root: &Path) -> Vec<String> {
    let _guard = PINS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let store = read_pins_store(data_dir);
    store
        .get(&project_key(root))
        .map(|items| items.iter().filter(|s| !s.is_empty()).cloned().collect())
        .unwrap_or_default()
}

/// Pins a workspace-relative file path for a project.
pub fn pin_file(data_dir: &Path, root: &Path, path: &str) -> Result<Vec<String>, WorkspaceError> {
    let target = resolve_safe_target(root, path, false, true, false)?;
    let _guard = PINS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut store = read_pins_store(data_dir);
    let key = project_key(root);
    let entry = store.entry(key).or_default();
    if !entry.contains(&target.rel) {
        entry.push(target.rel);
        let result = entry.clone();
        write_pins_store(data_dir, &store)?;
        return Ok(result);
    }
    Ok(entry.clone())
}

/// Removes a file path from the project's pinned list.
pub fn unpin_file(data_dir: &Path, root: &Path, path: &str) -> Result<Vec<String>, WorkspaceError> {
    let rel = validate_relative_segments(path, false)?;
    let _guard = PINS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut store = read_pins_store(data_dir);
    let key = project_key(root);
    let updated: Vec<String> = store
        .get(&key)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p != &rel)
        .collect();
    store.insert(key, updated.clone());
    write_pins_store(data_dir, &store)?;
    Ok(updated)
}

/// Replaces the project's pinned list after validating and deduplicating every entry.
pub fn set_pinned_files(
    data_dir: &Path,
    root: &Path,
    paths: &[String],
) -> Result<Vec<String>, WorkspaceError> {
    let mut cleaned = Vec::new();
    let mut seen = HashSet::new();
    for p in paths {
        let target = resolve_safe_target(root, p, false, true, false)?;
        if seen.insert(target.rel.clone()) {
            cleaned.push(target.rel);
        }
    }
    let _guard = PINS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut store = read_pins_store(data_dir);
    store.insert(project_key(root), cleaned.clone());
    write_pins_store(data_dir, &store)?;
    Ok(cleaned)
}

// ============================================================================
// Reveal in OS file explorer (explicit argv, zero shell interpolation)
// ============================================================================

/// Builds the platform-specific explicit-argv command to reveal a workspace entry.
pub fn build_reveal_command(
    root: &Path,
    path: &str,
    platform: &str,
) -> Result<RevealCommand, WorkspaceError> {
    let target = resolve_safe_target(root, path, true, true, true)?;
    let info = fs::symlink_metadata(&target.full)?;
    let full_str = target.full.to_string_lossy().to_string();

    if platform == "win32" || platform == "windows" {
        let args = if info.is_dir() {
            vec![full_str]
        } else {
            vec![format!("/select,{full_str}")]
        };
        return Ok(RevealCommand {
            command: "explorer.exe".into(),
            args,
            target: target.full,
        });
    }
    if platform == "darwin" || platform == "macos" {
        let args = if info.is_dir() {
            vec![full_str]
        } else {
            vec!["-R".into(), full_str]
        };
        return Ok(RevealCommand {
            command: "open".into(),
            args,
            target: target.full,
        });
    }
    let dir_target = if info.is_dir() {
        full_str
    } else {
        target
            .full
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or(full_str)
    };
    Ok(RevealCommand {
        command: "xdg-open".into(),
        args: vec![dir_target],
        target: target.full,
    })
}

/// Reveals a workspace file or directory in the OS file manager using explicit argv.
pub fn reveal_in_explorer(root: &Path, path: &str) -> Result<PathBuf, WorkspaceError> {
    let platform = if cfg!(windows) {
        "win32"
    } else if cfg!(target_os = "macos") {
        "darwin"
    } else {
        "linux"
    };
    let cmd = build_reveal_command(root, path, platform)?;
    let status = Command::new(&cmd.command)
        .args(&cmd.args)
        .status()
        .map_err(|err| WorkspaceError::Command(format!("Could not open file manager: {err}")))?;
    // On Windows explorer.exe frequently exits with code 1 even when opening succeeds.
    if !status.success() && !cfg!(windows) {
        return Err(WorkspaceError::Command(format!(
            "Could not open file manager (exit status: {status})."
        )));
    }
    Ok(cmd.target)
}

// ============================================================================
// Snapshots (undo/redo, listing, deletion, retention pruning)
// ============================================================================

fn snapshot_file(data_dir: &Path, id: &str) -> Result<PathBuf, WorkspaceError> {
    if !is_valid_uuid(id) {
        return Err(WorkspaceError::InvalidInput("Invalid snapshot ID.".into()));
    }
    Ok(data_dir.join("snapshots").join(format!("{id}.json")))
}

/// Saves a snapshot if the file is non-sensitive, within size bounds, and currently matches `after`.
pub fn save_snapshot(
    data_dir: &Path,
    snapshot: &Snapshot,
) -> Result<Option<String>, WorkspaceError> {
    if is_sensitive_file(&snapshot.name) || snapshot.after.len() as u64 > MAX_TEXT_BYTES {
        return Ok(None);
    }
    let root = Path::new(&snapshot.root);
    let full = file_at(root, &snapshot.name, false)?;
    let meta = fs::symlink_metadata(&full)?;
    if !meta.is_file() {
        return Ok(None);
    }
    let disk_bytes = fs::read(&full)?;
    if disk_bytes != snapshot.after.as_bytes() {
        return Ok(None);
    }
    let id = generate_uuid_v4();
    let record = Snapshot {
        root: snapshot.root.clone(),
        name: snapshot.name.clone(),
        before: snapshot.before.clone(),
        after: snapshot.after.clone(),
        task_id: snapshot.task_id.clone(),
        chat_id: snapshot.chat_id.clone(),
        created_at: Some(snapshot.created_at.unwrap_or_else(now_ms)),
    };
    let json = serde_json::to_vec(&record)
        .map_err(|err| WorkspaceError::Json(format!("Failed to serialize snapshot: {err}")))?;
    let path = snapshot_file(data_dir, &id)?;
    write_file_atomic(&path, &json, true)?;
    Ok(Some(id))
}

/// Restores a snapshot in undo (`redo = false`) or redo (`redo = true`) direction without clobbering newer edits.
pub fn restore_snapshot(
    data_dir: &Path,
    root: &Path,
    id: &str,
    redo: bool,
) -> Result<String, WorkspaceError> {
    let raw = fs::read_to_string(snapshot_file(data_dir, id)?)?;
    let snapshot: Snapshot = serde_json::from_str(&raw)
        .map_err(|err| WorkspaceError::Json(format!("Malformed snapshot: {err}")))?;
    if !roots_match(Path::new(&snapshot.root), root) || is_sensitive_file(&snapshot.name) {
        return Err(WorkspaceError::InvalidInput(
            "Snapshot belongs to a different project.".into(),
        ));
    }
    let file = file_at(root, &snapshot.name, false)?;
    let _guard = LockGuard::acquire(
        &RESTORE_LOCKS,
        lock_key(&file),
        "Another restore is in progress.",
    )?;

    let (expected, target) = if redo {
        (&snapshot.before, &snapshot.after_opt())
    } else {
        (&Some(snapshot.after.clone()), &snapshot.before)
    };
    let conflict_msg = "File changed since this edit. Your newer work has been kept.";

    match expected {
        None => {
            if let Some(parent) = file.parent() {
                fs::create_dir_all(parent)?;
            }
            let target_str = target.as_deref().ok_or_else(|| {
                WorkspaceError::InvalidInput("Snapshot missing target text.".into())
            })?;
            match write_exclusive_bytes(&file, target_str.as_bytes()) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    return Err(WorkspaceError::Conflict {
                        message: conflict_msg.into(),
                        path: snapshot.name,
                        current_mtime_ms: None,
                        current_hash: None,
                    });
                }
                Err(err) => return Err(WorkspaceError::Io(err)),
            }
        }
        Some(expected_str) => {
            let info = fs::symlink_metadata(&file)?;
            if !info.is_file() || is_hard_linked(&info) || info.len() != expected_str.len() as u64 {
                return Err(WorkspaceError::Conflict {
                    message: conflict_msg.into(),
                    path: snapshot.name,
                    current_mtime_ms: Some(metadata_mtime_ms(&info)),
                    current_hash: None,
                });
            }
            let current = fs::read(&file)?;
            if current != expected_str.as_bytes() {
                return Err(WorkspaceError::Conflict {
                    message: conflict_msg.into(),
                    path: snapshot.name,
                    current_mtime_ms: Some(metadata_mtime_ms(&info)),
                    current_hash: Some(hash_bytes(&current)),
                });
            }
            match target {
                None => {
                    fs::remove_file(&file)?;
                }
                Some(target_str) => {
                    // Stage atomic temp write, re-verify disk bytes immediately before rename.
                    let parent = file.parent().unwrap_or_else(|| Path::new("."));
                    let nonce = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    let seq = SNAPSHOT_COUNTER.fetch_add(1, Ordering::Relaxed);
                    let tmp_path = parent.join(format!(
                        ".{}.locode-{}-{}-{}.tmp",
                        file.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
                        std::process::id(),
                        nonce,
                        seq
                    ));
                    let res = (|| -> Result<(), WorkspaceError> {
                        let mut tmp = OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(&tmp_path)?;
                        tmp.write_all(target_str.as_bytes())?;
                        tmp.sync_all()?;
                        drop(tmp);
                        #[cfg(unix)]
                        if let Some(m) = file_mode(&info) {
                            use std::os::unix::fs::PermissionsExt;
                            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(m));
                        }
                        let recheck = fs::read(&file)?;
                        if recheck != expected_str.as_bytes() {
                            return Err(WorkspaceError::Conflict {
                                message: conflict_msg.into(),
                                path: snapshot.name.clone(),
                                current_mtime_ms: None,
                                current_hash: Some(hash_bytes(&recheck)),
                            });
                        }
                        fs::rename(&tmp_path, &file)?;
                        Ok(())
                    })();
                    if res.is_err() {
                        let _ = fs::remove_file(&tmp_path);
                    }
                    res?;
                }
            }
        }
    }

    Ok(snapshot.name)
}

impl Snapshot {
    fn after_opt(&self) -> Option<String> {
        Some(self.after.clone())
    }
}

/// Lists saved snapshots (optionally filtered to a single project root), newest first.
pub fn list_snapshots(data_dir: &Path, root: Option<&Path>) -> Vec<SnapshotRecord> {
    let dir = data_dir.join("snapshots");
    let Ok(read_dir) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut records = Vec::new();
    for entry_res in read_dir {
        let Ok(entry) = entry_res else {
            continue;
        };
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let Some(id) = name.strip_suffix(".json") else {
            continue;
        };
        if !is_valid_uuid(id) {
            continue;
        }
        let full = dir.join(name);
        let Ok(info) = fs::symlink_metadata(&full) else {
            continue;
        };
        if !info.is_file() || info.file_type().is_symlink() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&full) else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<Snapshot>(&raw) else {
            continue;
        };
        if let Some(filter_root) = root {
            if !roots_match(Path::new(&parsed.root), filter_root) {
                continue;
            }
        }
        records.push(SnapshotRecord {
            id: id.to_string(),
            root: parsed.root,
            name: parsed.name,
            before: parsed.before,
            after: parsed.after,
            task_id: parsed.task_id,
            chat_id: parsed.chat_id,
            created_at: Some(
                parsed
                    .created_at
                    .unwrap_or_else(|| metadata_mtime_ms(&info)),
            ),
            size_bytes: info.len(),
        });
    }
    records.sort_by(|a, b| {
        b.created_at
            .unwrap_or(0.0)
            .partial_cmp(&a.created_at.unwrap_or(0.0))
            .unwrap_or(CmpOrdering::Equal)
    });
    records
}

/// Deletes a snapshot by UUID, returning `false` if it did not exist.
pub fn delete_snapshot(data_dir: &Path, id: &str) -> Result<bool, WorkspaceError> {
    let path = snapshot_file(data_dir, id)?;
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(WorkspaceError::Io(err)),
    }
}

/// Applies snapshot retention policy while preserving snapshots belonging to `keep_task_ids`.
pub fn prune_snapshots(
    data_dir: &Path,
    policy: &PrunePolicy,
) -> Result<PruneResult, WorkspaceError> {
    let all = list_snapshots(data_dir, None);
    let keep_tasks: HashSet<&str> = policy.keep_task_ids.iter().map(|s| s.as_str()).collect();
    let now = now_ms();
    let mut deleted_ids = Vec::new();
    let mut remaining_count = 0usize;
    let mut remaining_bytes = 0u64;

    for rec in all {
        let protected = rec
            .task_id
            .as_deref()
            .is_some_and(|tid| keep_tasks.contains(tid));
        let expired_by_age = policy
            .max_age_ms
            .is_some_and(|max_age| now - rec.created_at.unwrap_or(0.0) > max_age);
        let exceeds_count = policy
            .max_count
            .is_some_and(|max_count| remaining_count >= max_count);
        let exceeds_bytes = policy
            .max_total_bytes
            .is_some_and(|max_bytes| remaining_bytes + rec.size_bytes > max_bytes);

        if !protected && (expired_by_age || exceeds_count || exceeds_bytes) {
            if delete_snapshot(data_dir, &rec.id)? {
                deleted_ids.push(rec.id);
            }
            continue;
        }
        remaining_count += 1;
        remaining_bytes += rec.size_bytes;
    }

    Ok(PruneResult {
        deleted_ids,
        remaining_count,
        remaining_bytes,
    })
}

// Keep unused-import-free even if tests don't touch File directly.
#[allow(dead_code)]
fn _ensure_file_type(_: &File) {}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let seq = SNAPSHOT_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "locode-ws-test-{label}-{}-{nonce}-{seq}",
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

    #[test]
    fn reads_nested_text_and_refuses_traversal_and_binary() {
        let dir = TempDir::new("read");
        fs::create_dir_all(dir.path().join("src")).expect("mkdir");
        fs::write(dir.path().join("src/hello.ts"), "hello").expect("write");
        fs::write(dir.path().join("data.bin"), [0u8, 1u8]).expect("write bin");

        let found =
            list_files(dir.path(), ".", "HELLO", &ListFilesOptions::default()).expect("list_files");
        let paths: Vec<_> = found.entries.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(paths, vec!["src/hello.ts"]);

        let code = read_code(dir.path(), "src/hello.ts").expect("read_code");
        assert_eq!(code.text, "hello");

        let bin_err = read_code(dir.path(), "data.bin").expect_err("binary should fail");
        assert!(matches!(bin_err, WorkspaceError::BinaryFile(_)));

        assert!(list_files(dir.path(), "..", "", &ListFilesOptions::default()).is_err());
    }

    #[test]
    fn undo_and_redo_protect_newer_edits_for_created_and_changed_files() {
        for before in [None, Some("original\r\n".to_string())] {
            let dir = TempDir::new("history");
            let name = "hello.ts";
            let file = dir.path().join(name);
            fs::write(&file, "after").expect("write");
            let id = save_snapshot(
                dir.path(),
                &Snapshot {
                    root: dir.path().to_string_lossy().to_string(),
                    name: name.to_string(),
                    before: before.clone(),
                    after: "after".to_string(),
                    task_id: None,
                    chat_id: None,
                    created_at: None,
                },
            )
            .expect("save_snapshot")
            .expect("snapshot id");

            let wrong_root = std::env::temp_dir();
            let err = restore_snapshot(dir.path(), &wrong_root, &id, false)
                .expect_err("wrong root must fail");
            assert!(err.to_string().contains("different project"));

            restore_snapshot(dir.path(), dir.path(), &id, false).expect("undo");
            if let Some(ref b) = before {
                assert_eq!(fs::read_to_string(&file).expect("read"), *b);
            } else {
                assert!(!file.exists());
            }

            restore_snapshot(dir.path(), dir.path(), &id, true).expect("redo");
            assert_eq!(fs::read_to_string(&file).expect("read after"), "after");

            fs::write(&file, "other").expect("overwrite");
            let conflict = restore_snapshot(dir.path(), dir.path(), &id, false)
                .expect_err("conflict must reject");
            assert_eq!(conflict.code(), Some("CONFLICT"));
            assert_eq!(fs::read_to_string(&file).expect("kept"), "other");
        }
    }

    #[test]
    fn crud_operations_and_security_rejections() {
        let dir = TempDir::new("crud");
        let root = dir.path();

        let created = create_file(root, "src/a.ts", "export const a = 1\n", false).expect("create");
        assert_eq!(created.path, "src/a.ts");
        assert!(created.created);
        assert!(create_file(root, "src/a.ts", "dup", false)
            .expect_err("dup")
            .to_string()
            .contains("already exists"));

        let overwritten =
            create_file(root, "src/a.ts", "export const a = 2\n", true).expect("overwrite");
        assert!(!overwritten.created);
        assert_eq!(
            fs::read_to_string(root.join("src/a.ts")).expect("read"),
            "export const a = 2\n"
        );

        create_directory(root, "src/nested/sub").expect("mkdir");
        let renamed = rename_entry(root, "src/a.ts", "b.ts").expect("rename");
        assert_eq!(
            renamed,
            MoveResult {
                from: "src/a.ts".into(),
                to: "src/b.ts".into()
            }
        );

        let moved = move_entry(root, "src/b.ts", "src/nested/sub/b.ts", false).expect("move");
        assert_eq!(moved.to, "src/nested/sub/b.ts");
        assert_eq!(
            fs::read_to_string(root.join("src/nested/sub/b.ts")).expect("read moved"),
            "export const a = 2\n"
        );

        assert!(
            move_entry(root, "src/nested", "src/nested/sub/child", false)
                .expect_err("into itself")
                .to_string()
                .contains("into itself")
        );

        assert!(delete_entry(root, "src/nested", false)
            .expect_err("non-empty")
            .to_string()
            .contains("not empty"));
        delete_entry(root, "src/nested", true).expect("recursive delete");
        assert!(!root.join("src/nested").exists());

        // Security rejections
        assert!(create_file(root, "../escape.txt", "bad", false).is_err());
        assert!(create_directory(root, "../escape-dir").is_err());
        assert!(delete_entry(root, ".", false).is_err());
        assert!(delete_entry(root, "", false).is_err());
        assert!(delete_entry(root, ".git", false).is_err());
        assert!(rename_entry(root, "src", "../evil").is_err());
        assert!(rename_entry(root, "src", "a/b").is_err());
        assert!(create_file(root, "foo:stream", "ads", false).is_err());
        assert!(create_file(root, "foo\0bar", "nul", false).is_err());
        if cfg!(windows) {
            let err = create_file(root, "CON.txt", "reserved", false).expect_err("reserved");
            assert!(err.to_string().contains("Reserved"));
        }
    }

    #[test]
    fn list_files_and_search_honor_gitignore_and_include_ignored() {
        let dir = TempDir::new("ignore");
        let root = dir.path();
        fs::write(root.join(".gitignore"), "*.log\nbuild/\n!important.log\n").expect("gitignore");
        fs::create_dir_all(root.join("src")).expect("src");
        fs::create_dir_all(root.join("build")).expect("build");
        fs::write(root.join("src/index.ts"), "const needle = \"hello\"\n").expect("index");
        fs::write(root.join("debug.log"), "const needle = \"ignored-log\"\n").expect("debug");
        fs::write(root.join("important.log"), "const needle = \"kept-log\"\n").expect("important");
        fs::write(
            root.join("build/out.js"),
            "const needle = \"ignored-build\"\n",
        )
        .expect("build");

        let filtered = list_files(root, ".", "log", &ListFilesOptions::default()).expect("list");
        let filtered_paths: Vec<_> = filtered.entries.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(filtered_paths, vec!["important.log"]);

        let included = list_files(
            root,
            ".",
            "",
            &ListFilesOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .expect("list all");
        let inc_paths: Vec<_> = included.entries.iter().map(|e| e.path.as_str()).collect();
        assert!(inc_paths.contains(&"debug.log"));
        assert!(inc_paths.contains(&"build"));

        let s_filtered = search_workspace(root, "needle", &SearchOptions::default()).expect("s1");
        let mut s_paths: Vec<_> = s_filtered.matches.iter().map(|m| m.path.as_str()).collect();
        s_paths.sort();
        assert_eq!(s_paths, vec!["important.log", "src/index.ts"]);

        let s_all = search_workspace(
            root,
            "needle",
            &SearchOptions {
                include_ignored: true,
                ..Default::default()
            },
        )
        .expect("s2");
        let mut all_paths: Vec<_> = s_all
            .matches
            .iter()
            .map(|m| m.path.as_str())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        all_paths.sort();
        assert_eq!(
            all_paths,
            vec!["build/out.js", "debug.log", "important.log", "src/index.ts"]
        );
    }

    #[test]
    fn search_skips_binaries_bounds_results_and_handles_zero_length_regex() {
        let dir = TempDir::new("search");
        let root = dir.path();
        fs::write(
            root.join("app.ts"),
            "const foo = 1\nconst foobar = 2\nconst FOO = 3\n",
        )
        .expect("app");
        fs::write(root.join("bin.dat"), [0x66u8, 0x6f, 0x6f, 0x00, 0x01]).expect("bin");
        fs::write(root.join("huge.txt"), "foo ".repeat(2000)).expect("huge");

        let whole = search_workspace(
            root,
            "foo",
            &SearchOptions {
                whole_word: true,
                case_sensitive: true,
                max_file_bytes: Some(2048),
                ..Default::default()
            },
        )
        .expect("whole");
        assert_eq!(whole.matches.len(), 1);
        assert_eq!(whole.matches[0].path, "app.ts");
        assert_eq!(whole.matches[0].line, 1);

        let bounded = search_workspace(
            root,
            "foo",
            &SearchOptions {
                max_results: Some(2),
                max_file_bytes: Some(2048),
                ..Default::default()
            },
        )
        .expect("bounded");
        assert_eq!(bounded.matches.len(), 2);
        assert!(bounded.truncated);

        let zero = search_workspace(
            root,
            "^",
            &SearchOptions {
                regex: true,
                max_results: Some(5),
                max_file_bytes: Some(2048),
                ..Default::default()
            },
        )
        .expect("zero");
        assert_eq!(zero.matches.len(), 0);

        let err = search_workspace(
            root,
            "[invalid",
            &SearchOptions {
                regex: true,
                ..Default::default()
            },
        )
        .expect_err("invalid regex");
        assert!(err.to_string().contains("Invalid search pattern"));
    }

    #[test]
    fn replace_previews_rejects_stale_hashes_and_preserves_crlf() {
        let dir = TempDir::new("replace");
        let root = dir.path();
        let file = root.join("sample.ts");
        fs::write(&file, "const old_a = 1\r\nconst old_b = 2\r\n").expect("write");

        let preview = replace_in_workspace(
            root,
            "old_([a-z])",
            "new_$1",
            &ReplaceOptions {
                search: SearchOptions {
                    regex: true,
                    ..Default::default()
                },
                apply: false,
                ..Default::default()
            },
        )
        .expect("preview");
        assert!(!preview.applied);
        assert_eq!(preview.total_replacements, 2);
        assert_eq!(
            fs::read_to_string(&file).expect("untouched"),
            "const old_a = 1\r\nconst old_b = 2\r\n"
        );

        let mut stale = BTreeMap::new();
        stale.insert(
            "sample.ts".to_string(),
            preview.files[0].before_hash.clone(),
        );
        fs::write(&file, "const old_a = 99\r\nconst old_b = 2\r\n").expect("external");

        let blocked = replace_in_workspace(
            root,
            "old_([a-z])",
            "new_$1",
            &ReplaceOptions {
                search: SearchOptions {
                    regex: true,
                    ..Default::default()
                },
                apply: true,
                expected_hashes: Some(stale),
                ..Default::default()
            },
        )
        .expect("blocked");
        assert!(!blocked.applied);
        assert_eq!(blocked.conflicts.as_ref().map(|c| c.len()), Some(1));
        assert_eq!(
            fs::read_to_string(&file).expect("kept"),
            "const old_a = 99\r\nconst old_b = 2\r\n"
        );

        let fresh = replace_in_workspace(
            root,
            "old_([a-z])",
            "new_$1",
            &ReplaceOptions {
                search: SearchOptions {
                    regex: true,
                    ..Default::default()
                },
                apply: false,
                ..Default::default()
            },
        )
        .expect("fresh");
        let mut fresh_hashes = BTreeMap::new();
        fresh_hashes.insert("sample.ts".to_string(), fresh.files[0].before_hash.clone());
        let applied = replace_in_workspace(
            root,
            "old_([a-z])",
            "new_$1",
            &ReplaceOptions {
                search: SearchOptions {
                    regex: true,
                    ..Default::default()
                },
                apply: true,
                expected_hashes: Some(fresh_hashes),
                ..Default::default()
            },
        )
        .expect("applied");
        assert!(applied.applied);
        assert_eq!(
            fs::read_to_string(&file).expect("replaced"),
            "const new_a = 99\r\nconst new_b = 2\r\n"
        );
    }

    #[test]
    fn save_file_enforces_optimistic_concurrency() {
        let dir = TempDir::new("save");
        let root = dir.path();
        fs::write(root.join("doc.txt"), "v1\n").expect("write");
        let initial = read_code(root, "doc.txt").expect("read");
        assert_eq!(initial.hash, hash_text("v1\n"));
        assert_eq!(initial.line_count, 2);
        assert_eq!(initial.eol, "\n");

        let saved = save_file(
            root,
            "doc.txt",
            "v2\n",
            &SaveFileOptions {
                expected_hash: Some(initial.hash),
                expected_mtime_ms: Some(initial.mtime_ms),
                create_if_missing: None,
            },
        )
        .expect("save");
        assert_eq!(saved.hash, hash_text("v2\n"));

        fs::write(root.join("doc.txt"), "external\n").expect("external");
        let err = save_file(
            root,
            "doc.txt",
            "stale\n",
            &SaveFileOptions {
                expected_hash: Some(saved.hash),
                ..Default::default()
            },
        )
        .expect_err("hash conflict");
        assert_eq!(err.code(), Some("CONFLICT"));
        assert_eq!(
            fs::read_to_string(root.join("doc.txt")).expect("kept"),
            "external\n"
        );

        let ext = read_code(root, "doc.txt").expect("read ext");
        let err_mtime = save_file(
            root,
            "doc.txt",
            "overwrite\n",
            &SaveFileOptions {
                expected_mtime_ms: Some(ext.mtime_ms + 60_000.0),
                ..Default::default()
            },
        )
        .expect_err("mtime conflict");
        assert_eq!(err_mtime.code(), Some("CONFLICT"));

        fs::remove_file(root.join("doc.txt")).expect("rm");
        let err_del = save_file(
            root,
            "doc.txt",
            "resurrect\n",
            &SaveFileOptions {
                expected_hash: Some(ext.hash),
                ..Default::default()
            },
        )
        .expect_err("deleted conflict");
        assert_eq!(err_del.code(), Some("CONFLICT"));
    }

    #[test]
    fn inspect_and_image_preview_handle_png_svg_binary_and_large() {
        let dir = TempDir::new("inspect");
        let root = dir.path();

        let mut png = vec![0u8; 32];
        png[..8].copy_from_slice(&[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
        png[8..12].copy_from_slice(&13u32.to_be_bytes());
        png[12..16].copy_from_slice(b"IHDR");
        png[16..20].copy_from_slice(&42u32.to_be_bytes());
        png[20..24].copy_from_slice(&24u32.to_be_bytes());

        fs::write(root.join("pic.png"), &png).expect("png");
        fs::write(root.join("notes.md"), "# hi\n").expect("md");
        fs::write(root.join("raw.bin"), [1u8, 0, 2]).expect("bin");
        fs::write(root.join("big.txt"), vec![b'a'; 2_100_000]).expect("big");
        let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 500\"/>";
        fs::write(root.join("diagram.SVG"), svg).expect("svg");

        assert_eq!(
            inspect_file(root, "notes.md").expect("md").kind,
            FileKind::Text
        );
        assert_eq!(
            inspect_file(root, "raw.bin").expect("bin").kind,
            FileKind::Binary
        );
        assert_eq!(
            inspect_file(root, "big.txt").expect("big").kind,
            FileKind::Large
        );
        assert_eq!(
            inspect_file(root, "pic.png").expect("png").kind,
            FileKind::Image
        );
        assert_eq!(
            inspect_file(root, "diagram.SVG").expect("svg").kind,
            FileKind::Text
        );

        let preview = read_image_preview(root, "pic.png", None).expect("png preview");
        assert_eq!(preview.width, Some(42));
        assert_eq!(preview.height, Some(24));
        assert_eq!(preview.mime, "image/png");
        assert!(preview.url.starts_with("data:image/png;base64,"));

        let svg_preview = read_image_preview(root, "diagram.SVG", None).expect("svg preview");
        assert_eq!(svg_preview.mime, "image/svg+xml");
        assert_eq!(
            svg_preview.url,
            format!(
                "data:image/svg+xml;base64,{}",
                BASE64_STANDARD.encode(svg.as_bytes())
            )
        );

        assert!(read_image_preview(root, "notes.md", None).is_err());
    }

    #[test]
    fn pins_persist_per_project_and_reveal_command_uses_safe_argv() {
        let data = TempDir::new("pins-data");
        let root_a = TempDir::new("pins-a");
        let root_b = TempDir::new("pins-b");
        let weird = "a & b; $(echo hi).txt";
        fs::write(root_a.path().join(weird), "ok").expect("a");
        fs::write(root_b.path().join("other.txt"), "ok").expect("b");

        pin_file(data.path(), root_a.path(), weird).expect("pin a");
        pin_file(data.path(), root_b.path(), "other.txt").expect("pin b");
        assert_eq!(list_pinned_files(data.path(), root_a.path()), vec![weird]);
        assert_eq!(
            list_pinned_files(data.path(), root_b.path()),
            vec!["other.txt"]
        );

        set_pinned_files(
            data.path(),
            root_a.path(),
            &[weird.to_string(), weird.to_string()],
        )
        .expect("set");
        assert_eq!(list_pinned_files(data.path(), root_a.path()), vec![weird]);
        unpin_file(data.path(), root_a.path(), weird).expect("unpin");
        assert!(list_pinned_files(data.path(), root_a.path()).is_empty());
        assert!(pin_file(data.path(), root_a.path(), "../escape.txt").is_err());

        let real_root = strip_verbatim_prefix(&fs::canonicalize(root_a.path()).expect("canon"));
        let real_target = real_root.join(weird);

        let win = build_reveal_command(root_a.path(), weird, "win32").expect("win");
        assert_eq!(win.command, "explorer.exe");
        assert_eq!(win.args, vec![format!("/select,{}", real_target.display())]);

        let mac = build_reveal_command(root_a.path(), weird, "darwin").expect("mac");
        assert_eq!(mac.command, "open");
        assert_eq!(
            mac.args,
            vec!["-R".to_string(), real_target.to_string_lossy().to_string()]
        );

        let linux = build_reveal_command(root_a.path(), weird, "linux").expect("linux");
        assert_eq!(linux.command, "xdg-open");
        assert_eq!(linux.args, vec![real_root.to_string_lossy().to_string()]);
    }

    #[test]
    fn prune_snapshots_respects_keep_task_ids_and_max_count() {
        let data = TempDir::new("prune-data");
        let root = TempDir::new("prune-root");
        fs::write(root.path().join("f.ts"), "v").expect("write");

        let mk = |task: &str, ts: f64| Snapshot {
            root: root.path().to_string_lossy().to_string(),
            name: "f.ts".into(),
            before: Some("old".into()),
            after: "v".into(),
            task_id: Some(task.into()),
            chat_id: None,
            created_at: Some(ts),
        };
        save_snapshot(data.path(), &mk("protected", 1.0)).expect("p");
        save_snapshot(data.path(), &mk("ephemeral-1", 2.0)).expect("e1");
        save_snapshot(data.path(), &mk("ephemeral-2", 3.0)).expect("e2");
        save_snapshot(data.path(), &mk("ephemeral-3", 4.0)).expect("e3");

        let pruned = prune_snapshots(
            data.path(),
            &PrunePolicy {
                max_count: Some(1),
                keep_task_ids: vec!["protected".into()],
                ..Default::default()
            },
        )
        .expect("prune");
        assert!(!pruned.deleted_ids.is_empty());
        let after = list_snapshots(data.path(), Some(root.path()));
        assert!(after
            .iter()
            .any(|s| s.task_id.as_deref() == Some("protected")));
        assert_eq!(after.len(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escape_outside_root() {
        let root = TempDir::new("sym-root");
        let outside = TempDir::new("sym-out");
        let secret = outside.path().join("secret.txt");
        fs::write(&secret, "top-secret").expect("secret");
        std::os::unix::fs::symlink(&secret, root.path().join("escape.txt")).expect("symlink");
        assert!(read_code(root.path(), "escape.txt").is_err());
        assert!(save_file(
            root.path(),
            "escape.txt",
            "pwned",
            &SaveFileOptions::default()
        )
        .is_err());
        assert!(rename_entry(root.path(), "escape.txt", "moved.txt").is_err());
    }
}

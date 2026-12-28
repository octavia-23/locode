//! Safe filesystem operations with containment, redaction, concurrency guards, and checkpoints.
//!
//! Faithful port of `src/tools/file-ops.ts` (`FP-S48`), extended with:
//! - Path containment via `crate::security::resolve_safe_path*`.
//! - Sensitive and unredactable file blocking.
//! - Secret redaction via `crate::secret_redactor`.
//! - Line-boundary byte truncation.
//! - Optimistic concurrency / external modification guard via [`FileFingerprint`] & [`FileVersionGuard`].
//! - Pre-edit snapshot hook via `crate::git_checkpoint::CheckpointManager`.
//! - `create_file` (exclusive `create_new`) and `delete_file` (file-only, checkpointed).

use crate::git_checkpoint::{CheckpointError, CheckpointManager};
use crate::secret_redactor::{
    is_sensitive_file, is_unredactable_sensitive_file, redact_sensitive_file_content,
};
use crate::security::{
    resolve_safe_path_for_write, resolve_safe_path_strict, PathCheckOptions, SecurityError,
};
use crate::tools::edit_engine::MultiStrategyEditEngine;
use crate::types::ToolResult;
use crate::util::{sha256_hex, write_file_atomic};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::UNIX_EPOCH;
use thiserror::Error;

pub use crate::tools::search::{list_dir, ListDirArgs};

pub const DEFAULT_MAX_FILE_READ_BYTES: u64 = 10 * 1024 * 1024;
pub const MAX_BATCH_READ_FILES: usize = 10;

static OUTLINE_DECL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:export\s+)?(?:function|class|interface|type|const|let|var|def|pub\s+(?:async\s+)?fn|pub\s+(?:struct|enum|trait)|async\s+function)\b",
    )
    .expect("static regex")
});
static OUTLINE_METHOD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:public|private|protected|static|async)?\s*([a-zA-Z0-9_$]+)\s*\([^)]*\)\s*[:{]",
    )
    .expect("static regex")
});
static OUTLINE_LABEL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9_#.-]+:").expect("static regex"));

/// Errors returned by typed file operations.
#[derive(Debug, Error)]
pub enum FileOpsError {
    #[error("Invalid file path {0:?}. Use exact paths returned by list_dir or search_code.")]
    InvalidPath(String),
    #[error("{0}")]
    Security(#[from] SecurityError),
    #[error("Blocked access to unredactable sensitive file {path:?}.")]
    UnredactableSensitiveFile { path: String },
    #[error("File {path:?} exceeds maximum read size ({size} > {limit} bytes).")]
    FileTooLarge { path: String, size: u64, limit: u64 },
    #[error("File already exists: {path:?}")]
    AlreadyExists { path: String },
    #[error("Refusing to delete directory {path:?}; delete_file only removes regular files.")]
    IsDirectory { path: String },
    #[error(
        "External modification detected for {path:?}: file changed on disk since last read. Re-read with view_file before editing."
    )]
    ExternalModification { path: String },
    #[error("{0}")]
    EditFailed(String),
    #[error("{0}")]
    InvalidInput(String),
    #[error("Checkpoint error: {0}")]
    Checkpoint(#[from] CheckpointError),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// Content + metadata fingerprint used for optimistic concurrency checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileFingerprint {
    pub size: u64,
    pub modified_nanos: Option<u128>,
    pub sha256: String,
}

impl FileFingerprint {
    pub fn from_bytes(bytes: &[u8], modified_nanos: Option<u128>) -> Self {
        Self {
            size: bytes.len() as u64,
            modified_nanos,
            sha256: sha256_hex(bytes),
        }
    }

    pub fn matches_content(&self, other: &FileFingerprint) -> bool {
        self.size == other.size && self.sha256 == other.sha256
    }
}

/// Tracks fingerprints of files read during a session to detect external modifications.
#[derive(Debug, Clone, Default)]
pub struct FileVersionGuard {
    versions: HashMap<String, FileFingerprint>,
}

impl FileVersionGuard {
    pub fn new() -> Self {
        Self::default()
    }

    fn key(path: &Path) -> String {
        let s = path.to_string_lossy().replace('\\', "/");
        if cfg!(windows) {
            s.to_ascii_lowercase()
        } else {
            s
        }
    }

    pub fn record(&mut self, resolved_path: &Path, fp: FileFingerprint) {
        self.versions.insert(Self::key(resolved_path), fp);
    }

    pub fn get(&self, resolved_path: &Path) -> Option<&FileFingerprint> {
        self.versions.get(&Self::key(resolved_path))
    }

    pub fn remove(&mut self, resolved_path: &Path) {
        self.versions.remove(&Self::key(resolved_path));
    }
}

/// Policy and runtime context for file operations.
#[derive(Debug, Clone)]
pub struct FileOpsContext {
    pub cwd: PathBuf,
    pub is_cloud: bool,
    pub block_sensitive_files: bool,
    pub block_unredactable_sensitive_files: bool,
    pub max_file_read_bytes: u64,
    pub max_output_bytes: Option<usize>,
    pub version_guard: Option<FileVersionGuard>,
}

impl FileOpsContext {
    /// Creates a local-mode context that redacts sensitive files on read and guards `.git` writes.
    pub fn local(cwd: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            is_cloud: false,
            block_sensitive_files: false,
            block_unredactable_sensitive_files: false,
            max_file_read_bytes: DEFAULT_MAX_FILE_READ_BYTES,
            max_output_bytes: None,
            version_guard: Some(FileVersionGuard::new()),
        }
    }

    /// Creates a cloud-mode context with expanded read windows and unredactable file blocks.
    pub fn cloud(cwd: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            is_cloud: true,
            block_sensitive_files: false,
            block_unredactable_sensitive_files: true,
            max_file_read_bytes: DEFAULT_MAX_FILE_READ_BYTES,
            max_output_bytes: None,
            version_guard: Some(FileVersionGuard::new()),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ViewFileArgs {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchReadFilesArgs {
    pub paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_lines_per_file: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WriteFileArgs {
    pub path: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_fingerprint: Option<FileFingerprint>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateFileArgs {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeleteFileArgs {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_fingerprint: Option<FileFingerprint>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EditFileArgs {
    pub path: String,
    pub target_content: String,
    pub replacement_content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_fingerprint: Option<FileFingerprint>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EditHunk {
    pub target_content: String,
    pub replacement_content: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FileEditBatch {
    pub path: String,
    pub edits: Vec<EditHunk>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FlatEditHunk {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub target_content: String,
    pub replacement_content: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MultiEditFileArgs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<Vec<FileEditBatch>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edits: Option<Vec<FlatEditHunk>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validate_syntax: Option<bool>,
}

fn validate_raw_path(raw: &str) -> Result<(), FileOpsError> {
    if raw.trim().is_empty() || raw.bytes().any(|b| b <= 0x1f) {
        return Err(FileOpsError::InvalidPath(raw.to_string()));
    }
    Ok(())
}

fn resolve_for_read(raw: &str, ctx: &FileOpsContext) -> Result<PathBuf, FileOpsError> {
    validate_raw_path(raw)?;
    let resolved = resolve_safe_path_strict(
        raw,
        &ctx.cwd,
        PathCheckOptions {
            allow_outside: false,
            block_git_internals: false,
            block_sensitive_files: ctx.block_sensitive_files,
            block_unredactable_sensitive_files: ctx.block_unredactable_sensitive_files,
        },
    )?;
    if ctx.block_unredactable_sensitive_files && is_unredactable_sensitive_file(raw) {
        return Err(FileOpsError::UnredactableSensitiveFile {
            path: raw.to_string(),
        });
    }
    Ok(resolved)
}

fn resolve_for_write(raw: &str, ctx: &FileOpsContext) -> Result<PathBuf, FileOpsError> {
    validate_raw_path(raw)?;
    let resolved = resolve_safe_path_for_write(raw, &ctx.cwd)?;
    let resolved_str = resolved.to_string_lossy();
    if ctx.block_sensitive_files && (is_sensitive_file(raw) || is_sensitive_file(&resolved_str)) {
        return Err(FileOpsError::Security(SecurityError::SensitiveFile {
            path: raw.to_string(),
        }));
    }
    if ctx.block_unredactable_sensitive_files
        && (is_unredactable_sensitive_file(raw) || is_unredactable_sensitive_file(&resolved_str))
    {
        return Err(FileOpsError::UnredactableSensitiveFile {
            path: raw.to_string(),
        });
    }
    Ok(resolved)
}

fn read_fingerprint(path: &Path) -> Result<(Vec<u8>, FileFingerprint), FileOpsError> {
    let meta = fs::metadata(path).map_err(|source| FileOpsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let modified_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos());
    let bytes = fs::read(path).map_err(|source| FileOpsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let fp = FileFingerprint::from_bytes(&bytes, modified_nanos);
    Ok((bytes, fp))
}

fn check_concurrency(
    raw_path: &str,
    resolved: &Path,
    expected: Option<&FileFingerprint>,
    guard: Option<&FileVersionGuard>,
) -> Result<(), FileOpsError> {
    let required = expected.or_else(|| guard.and_then(|g| g.get(resolved)));
    let Some(expected_fp) = required else {
        return Ok(());
    };
    if !resolved.exists() {
        return Err(FileOpsError::ExternalModification {
            path: raw_path.to_string(),
        });
    }
    let (_, actual_fp) = read_fingerprint(resolved)?;
    if !expected_fp.matches_content(&actual_fp) {
        return Err(FileOpsError::ExternalModification {
            path: raw_path.to_string(),
        });
    }
    Ok(())
}

/// Truncates UTF-8 text cleanly on a line boundary so no line or codepoint is split mid-way.
///
/// Returns `(truncated_slice, was_truncated)`.
pub fn truncate_at_line_boundary(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut safe_end = max_bytes;
    while safe_end > 0 && !text.is_char_boundary(safe_end) {
        safe_end -= 1;
    }
    if let Some(last_nl) = text[..safe_end].rfind('\n') {
        (&text[..last_nl], true)
    } else {
        // Single line exceeds budget: truncate on UTF-8 char boundary rather than panicking.
        (&text[..safe_end], true)
    }
}

fn apply_output_truncation(formatted: String, max_bytes: Option<usize>) -> String {
    let Some(limit) = max_bytes else {
        return formatted;
    };
    let (slice, truncated) = truncate_at_line_boundary(&formatted, limit);
    if truncated {
        format!("{slice}\n[Truncated at line boundary ({limit} bytes limit)]")
    } else {
        formatted
    }
}

fn record_checkpoint_hook(
    checkpoint: &mut Option<&mut CheckpointManager>,
    rel_path: &str,
) -> Result<(), FileOpsError> {
    if let Some(cp) = checkpoint.as_deref_mut() {
        cp.record_pre_edit_file(rel_path)?;
    }
    Ok(())
}

fn format_numbered_lines(lines: &[&str], start_line: usize) -> String {
    lines
        .iter()
        .enumerate()
        .map(|(idx, line)| format!("{:>4}: {line}", start_line + idx))
        .collect::<Vec<_>>()
        .join("\n")
}

fn read_text_checked(
    raw_path: &str,
    resolved: &Path,
    ctx: &mut FileOpsContext,
) -> Result<String, FileOpsError> {
    let meta = fs::metadata(resolved).map_err(|source| FileOpsError::Io {
        path: resolved.to_path_buf(),
        source,
    })?;
    if meta.len() > ctx.max_file_read_bytes {
        return Err(FileOpsError::FileTooLarge {
            path: raw_path.to_string(),
            size: meta.len(),
            limit: ctx.max_file_read_bytes,
        });
    }
    let (bytes, fp) = read_fingerprint(resolved)?;
    let content = String::from_utf8(bytes).map_err(|e| FileOpsError::Io {
        path: resolved.to_path_buf(),
        source: io::Error::new(io::ErrorKind::InvalidData, e),
    })?;
    if let Some(guard) = ctx.version_guard.as_mut() {
        guard.record(resolved, fp);
    }
    if is_sensitive_file(raw_path) || is_sensitive_file(&resolved.to_string_lossy()) {
        Ok(redact_sensitive_file_content(raw_path, &content))
    } else {
        Ok(content)
    }
}

/// Views a file (or line range / structural outline) with containment and secret redaction.
pub fn view_file(args: &ViewFileArgs, ctx: &mut FileOpsContext) -> ToolResult {
    match view_file_inner(args, ctx) {
        Ok(output) => ToolResult {
            result: output,
            is_error: None,
        },
        Err(err) => ToolResult {
            result: format!("Failed to read file \"{}\": {err}", args.path),
            is_error: Some(true),
        },
    }
}

fn view_file_inner(args: &ViewFileArgs, ctx: &mut FileOpsContext) -> Result<String, FileOpsError> {
    let resolved = resolve_for_read(&args.path, ctx)?;
    let content = read_text_checked(&args.path, &resolved, ctx)?;
    let lines: Vec<&str> = content.split('\n').collect();

    if args.outline.unwrap_or(false) {
        let mut outline_lines = Vec::new();
        for (idx, line) in lines.iter().enumerate() {
            if OUTLINE_DECL_RE.is_match(line)
                || OUTLINE_METHOD_RE.is_match(line)
                || OUTLINE_LABEL_RE.is_match(line)
            {
                outline_lines.push(format!("{:>4}: {}", idx + 1, line.trim_end()));
            }
        }
        let body = if outline_lines.is_empty() {
            "(No top-level declarations detected)".to_string()
        } else {
            outline_lines.join("\n")
        };
        let out = format!(
            "Outline for {} ({} symbols in {} lines):\n{body}\n\nUse search_code to locate specific methods, or view_file with start_line/end_line around the target symbol.",
            args.path,
            outline_lines.len(),
            lines.len()
        );
        return Ok(apply_output_truncation(out, ctx.max_output_bytes));
    }

    let total = lines.len();
    let start = args
        .start_line
        .map(|s| s.max(1).min(total.max(1)))
        .unwrap_or(1);
    let default_window = if ctx.is_cloud { 2500 } else { 600 };
    let max_window = if ctx.is_cloud { 3000 } else { 700 };
    let default_end = total.min(start + default_window);
    let mut end = args
        .end_line
        .map(|e| total.min(e.max(start)))
        .unwrap_or(default_end);
    let mut was_window_capped = false;
    if end >= start && end - start + 1 > max_window {
        end = start + max_window - 1;
        was_window_capped = true;
    }

    let sliced = &lines[start.saturating_sub(1)..end];
    let formatted = format_numbered_lines(sliced, start);

    let mut header = format!("File: {} (lines {start}-{end} of {total})\n", args.path);
    if ctx.is_cloud {
        if was_window_capped || end < total {
            header.push_str(&format!(
                "[Lines {start}-{end} of {total} shown. Use start_line/end_line to view other sections if needed]\n"
            ));
        }
    } else {
        if total > 800 {
            header.push_str(&format!(
                "[NOTICE: Large file ({total} lines). Do NOT paginate the entire file with view_file! Use 'search_code' to find the relevant function/variable, or 'view_file' with outline=true to see declarations, then proceed directly to 'edit_file']\n"
            ));
        }
        if was_window_capped {
            header.push_str(&format!(
                "[Window capped at {max_window} lines. Do NOT page through the file. Use 'search_code' to locate specific functions or proceed directly to 'edit_file']\n"
            ));
        } else if end < total && args.end_line.is_none() {
            header.push_str(&format!(
                "[Context limit: output truncated at line {end} of {total}. Use 'search_code' to locate specific functions or proceed directly to 'edit_file']\n"
            ));
        }
    }

    Ok(apply_output_truncation(
        format!("{header}{formatted}"),
        ctx.max_output_bytes,
    ))
}

/// Reads up to 10 files in one call, returning `is_error: Some(true)` if every file fails.
pub fn batch_read_files(args: &BatchReadFilesArgs, ctx: &mut FileOpsContext) -> ToolResult {
    if args.paths.is_empty() {
        return ToolResult {
            result: "No file paths provided.".to_string(),
            is_error: Some(true),
        };
    }

    let default_batch_max = if ctx.is_cloud { 500 } else { 200 };
    let max_lines = args.max_lines_per_file.unwrap_or(default_batch_max).max(1);
    let target_paths: Vec<&String> = args.paths.iter().take(MAX_BATCH_READ_FILES).collect();
    let mut results = Vec::with_capacity(target_paths.len());
    let mut error_count = 0usize;

    for p in &target_paths {
        match resolve_for_read(p, ctx).and_then(|resolved| read_text_checked(p, &resolved, ctx)) {
            Ok(content) => {
                let lines: Vec<&str> = content.split('\n').collect();
                let shown = lines.len().min(max_lines);
                let formatted = format_numbered_lines(&lines[..shown], 1);
                let mut header = format!("--- File: {p} ({shown} of {} lines) ---\n", lines.len());
                if lines.len() > max_lines {
                    header.push_str(&format!(
                        "[Truncated at line {max_lines}. Use 'view_file' with start_line/end_line or 'search_code' for specific symbols]\n"
                    ));
                }
                results.push(apply_output_truncation(
                    format!("{header}{formatted}"),
                    ctx.max_output_bytes,
                ));
            }
            Err(err) => {
                error_count += 1;
                results.push(format!(
                    "--- File: {p} ---\n[Error reading file: {err}. Use exact paths returned by list_dir or search_code.]"
                ));
            }
        }
    }

    ToolResult {
        result: results.join("\n\n"),
        is_error: if error_count == target_paths.len() {
            Some(true)
        } else {
            None
        },
    }
}

/// Atomically writes a file (creating parent directories if needed).
pub fn write_file(
    args: &WriteFileArgs,
    ctx: &mut FileOpsContext,
    mut checkpoint: Option<&mut CheckpointManager>,
) -> ToolResult {
    match write_file_inner(args, ctx, &mut checkpoint) {
        Ok(msg) => ToolResult {
            result: msg,
            is_error: None,
        },
        Err(err) => ToolResult {
            result: format!("Failed to write file \"{}\": {err}", args.path),
            is_error: Some(true),
        },
    }
}

fn write_file_inner(
    args: &WriteFileArgs,
    ctx: &mut FileOpsContext,
    checkpoint: &mut Option<&mut CheckpointManager>,
) -> Result<String, FileOpsError> {
    let resolved = resolve_for_write(&args.path, ctx)?;
    check_concurrency(
        &args.path,
        &resolved,
        args.expected_fingerprint.as_ref(),
        ctx.version_guard.as_ref(),
    )?;
    record_checkpoint_hook(checkpoint, &args.path)?;

    let bytes = args.content.as_bytes();
    write_file_atomic(&resolved, bytes, false).map_err(|source| FileOpsError::Io {
        path: resolved.clone(),
        source,
    })?;
    if let Some(guard) = ctx.version_guard.as_mut() {
        let (_, fp) = read_fingerprint(&resolved)?;
        guard.record(&resolved, fp);
    }
    Ok(format!(
        "Successfully wrote {} characters to {}",
        args.content.chars().count(),
        args.path
    ))
}

/// Exclusively creates a new file, failing if the target already exists (zero TOCTOU overwrite).
pub fn create_file(
    args: &CreateFileArgs,
    ctx: &mut FileOpsContext,
    mut checkpoint: Option<&mut CheckpointManager>,
) -> ToolResult {
    match create_file_inner(args, ctx, &mut checkpoint) {
        Ok(msg) => ToolResult {
            result: msg,
            is_error: None,
        },
        Err(err) => ToolResult {
            result: format!("Failed to create file \"{}\": {err}", args.path),
            is_error: Some(true),
        },
    }
}

fn create_file_inner(
    args: &CreateFileArgs,
    ctx: &mut FileOpsContext,
    checkpoint: &mut Option<&mut CheckpointManager>,
) -> Result<String, FileOpsError> {
    let resolved = resolve_for_write(&args.path, ctx)?;
    if let Some(parent) = resolved.parent() {
        fs::create_dir_all(parent).map_err(|source| FileOpsError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    record_checkpoint_hook(checkpoint, &args.path)?;

    let mut file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&resolved)
    {
        Ok(f) => f,
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            return Err(FileOpsError::AlreadyExists {
                path: args.path.clone(),
            });
        }
        Err(source) => {
            return Err(FileOpsError::Io {
                path: resolved.clone(),
                source,
            });
        }
    };

    if let Err(source) = file
        .write_all(args.content.as_bytes())
        .and_then(|()| file.sync_all())
    {
        let _ = fs::remove_file(&resolved);
        return Err(FileOpsError::Io {
            path: resolved,
            source,
        });
    }

    if let Some(guard) = ctx.version_guard.as_mut() {
        let (_, fp) = read_fingerprint(&resolved)?;
        guard.record(&resolved, fp);
    }
    Ok(format!(
        "Successfully created {} ({} characters)",
        args.path,
        args.content.chars().count()
    ))
}

/// Deletes a regular file inside the workspace with containment, concurrency, and snapshot guards.
pub fn delete_file(
    args: &DeleteFileArgs,
    ctx: &mut FileOpsContext,
    mut checkpoint: Option<&mut CheckpointManager>,
) -> ToolResult {
    match delete_file_inner(args, ctx, &mut checkpoint) {
        Ok(msg) => ToolResult {
            result: msg,
            is_error: None,
        },
        Err(err) => ToolResult {
            result: format!("Failed to delete file \"{}\": {err}", args.path),
            is_error: Some(true),
        },
    }
}

fn delete_file_inner(
    args: &DeleteFileArgs,
    ctx: &mut FileOpsContext,
    checkpoint: &mut Option<&mut CheckpointManager>,
) -> Result<String, FileOpsError> {
    let resolved = resolve_for_write(&args.path, ctx)?;
    let meta = fs::symlink_metadata(&resolved).map_err(|source| FileOpsError::Io {
        path: resolved.clone(),
        source,
    })?;
    if meta.is_dir() {
        return Err(FileOpsError::IsDirectory {
            path: args.path.clone(),
        });
    }
    check_concurrency(
        &args.path,
        &resolved,
        args.expected_fingerprint.as_ref(),
        ctx.version_guard.as_ref(),
    )?;
    record_checkpoint_hook(checkpoint, &args.path)?;

    fs::remove_file(&resolved).map_err(|source| FileOpsError::Io {
        path: resolved.clone(),
        source,
    })?;
    if let Some(guard) = ctx.version_guard.as_mut() {
        guard.remove(&resolved);
    }
    Ok(format!("Successfully deleted {}", args.path))
}

/// Applies a single multi-strategy edit atomically with BOM/CRLF preservation and snapshot hook.
pub fn edit_file(
    args: &EditFileArgs,
    ctx: &mut FileOpsContext,
    mut checkpoint: Option<&mut CheckpointManager>,
) -> ToolResult {
    match edit_file_inner(args, ctx, &mut checkpoint) {
        Ok(msg) => ToolResult {
            result: msg,
            is_error: None,
        },
        Err(FileOpsError::EditFailed(msg)) => ToolResult {
            result: msg,
            is_error: Some(true),
        },
        Err(err) => ToolResult {
            result: format!("Failed to edit file \"{}\": {err}", args.path),
            is_error: Some(true),
        },
    }
}

fn edit_file_inner(
    args: &EditFileArgs,
    ctx: &mut FileOpsContext,
    checkpoint: &mut Option<&mut CheckpointManager>,
) -> Result<String, FileOpsError> {
    let resolved = resolve_for_write(&args.path, ctx)?;
    check_concurrency(
        &args.path,
        &resolved,
        args.expected_fingerprint.as_ref(),
        ctx.version_guard.as_ref(),
    )?;

    let (bytes, _) = read_fingerprint(&resolved)?;
    let existing = String::from_utf8(bytes).map_err(|e| FileOpsError::Io {
        path: resolved.clone(),
        source: io::Error::new(io::ErrorKind::InvalidData, e),
    })?;

    let edit_result = MultiStrategyEditEngine::apply(
        &existing,
        &args.target_content,
        &args.replacement_content,
        &args.path,
    );
    if !edit_result.success {
        return Err(FileOpsError::EditFailed(edit_result.error.unwrap_or_else(
            || format!("Target content not found in {}.", args.path),
        )));
    }

    record_checkpoint_hook(checkpoint, &args.path)?;
    write_file_atomic(&resolved, edit_result.content.as_bytes(), false).map_err(|source| {
        FileOpsError::Io {
            path: resolved.clone(),
            source,
        }
    })?;
    if let Some(guard) = ctx.version_guard.as_mut() {
        let (_, fp) = read_fingerprint(&resolved)?;
        guard.record(&resolved, fp);
    }

    let fallback_notice = match edit_result.strategy_used {
        Some(s) if s != crate::tools::edit_engine::EditStrategy::Exact => {
            format!(" (applied via {} fallback)", s.as_str())
        }
        _ => String::new(),
    };
    Ok(format!(
        "Successfully updated {}{fallback_notice}",
        args.path
    ))
}

/// Applies multi-hunk / multi-file edits atomically (all-or-nothing in-memory validation).
pub fn multi_edit_file(
    args: &MultiEditFileArgs,
    ctx: &mut FileOpsContext,
    mut checkpoint: Option<&mut CheckpointManager>,
) -> ToolResult {
    match multi_edit_file_inner(args, ctx, &mut checkpoint) {
        Ok(msg) => ToolResult {
            result: msg,
            is_error: None,
        },
        Err(err) => ToolResult {
            result: err,
            is_error: Some(true),
        },
    }
}

struct PendingWrite {
    resolved: PathBuf,
    original_bytes: Vec<u8>,
    new_content: String,
    strategies: Vec<String>,
}

fn multi_edit_file_inner(
    args: &MultiEditFileArgs,
    ctx: &mut FileOpsContext,
    checkpoint: &mut Option<&mut CheckpointManager>,
) -> Result<String, String> {
    let mut file_edits: BTreeMap<String, Vec<EditHunk>> = BTreeMap::new();

    if let Some(ref files) = args.files {
        for (idx, item) in files.iter().enumerate() {
            if item.path.trim().is_empty() {
                return Err(format!(
                    "Transaction aborted: File entry #{} in multi_edit_file is missing a non-empty \"path\". ATOMIC ROLLBACK: 0 files modified on disk.",
                    idx + 1
                ));
            }
            if !item.edits.is_empty() {
                file_edits
                    .entry(item.path.clone())
                    .or_default()
                    .extend(item.edits.iter().cloned());
            }
        }
    }

    if let Some(ref edits) = args.edits {
        for (idx, e) in edits.iter().enumerate() {
            let target_path = e
                .path
                .as_deref()
                .or(args.path.as_deref())
                .map(str::trim)
                .filter(|p| !p.is_empty());
            let Some(p) = target_path else {
                return Err(format!(
                    "Transaction aborted: Edit hunk #{} in multi_edit_file is missing a target \"path\". ATOMIC ROLLBACK: 0 files modified on disk.",
                    idx + 1
                ));
            };
            file_edits.entry(p.to_string()).or_default().push(EditHunk {
                target_content: e.target_content.clone(),
                replacement_content: e.replacement_content.clone(),
            });
        }
    }

    if file_edits.is_empty() {
        return Err(
            "No valid edits provided to multi_edit_file. Provide either \"files: [{ path, edits }]\" or \"edits: [{ path, target_content, replacement_content }]\" or \"path\" with \"edits\"."
                .to_string(),
        );
    }

    // Phase 1: In-memory validation and edit computation across all target files.
    let mut pending_writes: BTreeMap<String, PendingWrite> = BTreeMap::new();

    for (file_path, hunks) in &file_edits {
        let resolved = resolve_for_write(file_path, ctx).map_err(|err| {
            format!(
                "Transaction aborted: Unable to access file \"{file_path}\": {err}. ATOMIC ROLLBACK: 0 files modified on disk."
            )
        })?;
        check_concurrency(file_path, &resolved, None, ctx.version_guard.as_ref()).map_err(
            |err| format!("Transaction aborted: {err} ATOMIC ROLLBACK: 0 files modified on disk."),
        )?;
        let (bytes, _) = read_fingerprint(&resolved).map_err(|err| {
            format!(
                "Transaction aborted: Unable to read file \"{file_path}\": {err}. ATOMIC ROLLBACK: 0 files modified on disk."
            )
        })?;
        let mut current_content = String::from_utf8(bytes.clone()).map_err(|err| {
            format!(
                "Transaction aborted: File \"{file_path}\" is not valid UTF-8: {err}. ATOMIC ROLLBACK: 0 files modified on disk."
            )
        })?;

        let mut strategies = Vec::with_capacity(hunks.len());
        for (idx, hunk) in hunks.iter().enumerate() {
            let edit_res = MultiStrategyEditEngine::apply(
                &current_content,
                &hunk.target_content,
                &hunk.replacement_content,
                file_path,
            );
            if !edit_res.success {
                let detail = edit_res
                    .error
                    .unwrap_or_else(|| "Target content not found.".to_string());
                return Err(format!(
                    "Transaction aborted: Hunk #{} of {} failed for \"{file_path}\".\n{detail}\n\nATOMIC ROLLBACK: 0 files modified on disk. All changes have been reverted.",
                    idx + 1,
                    hunks.len()
                ));
            }
            current_content = edit_res.content;
            strategies.push(
                edit_res
                    .strategy_used
                    .map_or("exact", |s| s.as_str())
                    .to_string(),
            );
        }

        pending_writes.insert(
            file_path.clone(),
            PendingWrite {
                resolved,
                original_bytes: bytes,
                new_content: current_content,
                strategies,
            },
        );
    }

    // Phase 2: Optional fast syntax verification before writing a single byte.
    if args.validate_syntax.unwrap_or(false) {
        for (file_path, pending) in &pending_writes {
            if let Some((line, msg)) = verify_syntax_fast(file_path, &pending.new_content) {
                return Err(format!(
                    "Transaction aborted: Syntax error detected in \"{file_path}\" (line {line}): {msg}.\n\nATOMIC ROLLBACK: 0 files modified on disk. All changes have been reverted."
                ));
            }
        }
    }

    // Phase 3: Snapshot all files then commit atomically.
    for file_path in pending_writes.keys() {
        record_checkpoint_hook(checkpoint, file_path).map_err(|err| {
            format!(
                "Transaction aborted: Failed to snapshot \"{file_path}\": {err}. ATOMIC ROLLBACK: 0 files modified on disk."
            )
        })?;
    }

    let mut applied_summaries = Vec::with_capacity(pending_writes.len());
    let mut committed: Vec<(&str, &PendingWrite)> = Vec::with_capacity(pending_writes.len());
    let mut total_hunks = 0usize;

    for (file_path, pending) in &pending_writes {
        if let Err(err) =
            write_file_atomic(&pending.resolved, pending.new_content.as_bytes(), false)
        {
            let mut rollback_failures = Vec::new();
            for (prev_path, prev_pending) in committed.iter().rev() {
                if let Err(rb_err) =
                    write_file_atomic(&prev_pending.resolved, &prev_pending.original_bytes, false)
                {
                    rollback_failures.push(format!("{prev_path}: {rb_err}"));
                } else if let Some(guard) = ctx.version_guard.as_mut() {
                    if let Ok((_, fp)) = read_fingerprint(&prev_pending.resolved) {
                        guard.record(&prev_pending.resolved, fp);
                    }
                }
            }
            if rollback_failures.is_empty() {
                return Err(format!(
                    "Failed to commit \"{file_path}\": {err}. ATOMIC ROLLBACK: {} previously written file(s) restored cleanly.",
                    committed.len()
                ));
            }
            return Err(format!(
                "Failed to commit \"{file_path}\": {err}. Rollback encountered errors on: {}. Manual /undo may be required.",
                rollback_failures.join("; ")
            ));
        }
        committed.push((file_path.as_str(), pending));
        if let Some(guard) = ctx.version_guard.as_mut() {
            let (_, fp) = read_fingerprint(&pending.resolved).map_err(|err| {
                format!(
                    "Committed \"{file_path}\" but failed to refresh version fingerprint: {err}"
                )
            })?;
            guard.record(&pending.resolved, fp);
        }

        total_hunks += pending.strategies.len();
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for s in &pending.strategies {
            *counts.entry(s.as_str()).or_insert(0) += 1;
        }
        let summary = counts
            .into_iter()
            .map(|(strat, count)| format!("{count} {strat}"))
            .collect::<Vec<_>>()
            .join(", ");
        applied_summaries.push(format!(
            "- {file_path}: {} edit(s) applied ({summary})",
            pending.strategies.len()
        ));
    }

    Ok(format!(
        "Successfully applied {total_hunks} edit(s) across {} file(s) atomically:\n{}",
        pending_writes.len(),
        applied_summaries.join("\n")
    ))
}

fn verify_syntax_fast(file_path: &str, content: &str) -> Option<(usize, String)> {
    let lower = file_path.to_ascii_lowercase();
    if lower.ends_with(".json")
        || lower.ends_with(".ts")
        || lower.ends_with(".tsx")
        || lower.ends_with(".mts")
        || lower.ends_with(".cts")
        || lower.ends_with(".js")
        || lower.ends_with(".jsx")
        || lower.ends_with(".mjs")
        || lower.ends_with(".cjs")
    {
        return crate::agent::verifier::CodeVerifier::verify_content_fast(file_path, content)
            .into_iter()
            .next()
            .map(|diag| (diag.line, diag.message));
    }

    let is_rust = lower.ends_with(".rs");
    let is_go = lower.ends_with(".go");
    if is_rust || is_go {
        return check_balanced_delimiters_lang(content, is_rust, is_go);
    }

    None
}

fn check_balanced_delimiters_lang(
    content: &str,
    is_rust: bool,
    is_go: bool,
) -> Option<(usize, String)> {
    let mut stack: Vec<(char, usize)> = Vec::new();
    let chars: Vec<char> = content.chars().collect();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < chars.len() {
        let ch = chars[i];
        if ch == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        // Skip line comments
        if ch == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        // Skip block comments
        if ch == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                if chars[i] == '\n' {
                    line += 1;
                }
                i += 1;
            }
            i = (i + 2).min(chars.len());
            continue;
        }
        // Rust raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
        if is_rust && ch == 'r' {
            let preceded_by_ident = i > 0 && {
                let prev = chars[i - 1];
                let is_prefix = (prev == 'b' || prev == 'c')
                    && (i < 2 || !(chars[i - 2].is_alphanumeric() || chars[i - 2] == '_'));
                !is_prefix && (prev.is_alphanumeric() || prev == '_')
            };
            if !preceded_by_ident {
                let mut j = i + 1;
                let mut hashes = 0usize;
                while j < chars.len() && chars[j] == '#' {
                    hashes += 1;
                    j += 1;
                }
                if j < chars.len() && chars[j] == '"' {
                    j += 1;
                    let mut closed = false;
                    while j < chars.len() {
                        if chars[j] == '\n' {
                            line += 1;
                        }
                        if chars[j] == '"' {
                            let mut h = 0usize;
                            while h < hashes && j + 1 + h < chars.len() && chars[j + 1 + h] == '#' {
                                h += 1;
                            }
                            if h == hashes {
                                j += 1 + hashes;
                                closed = true;
                                break;
                            }
                        }
                        j += 1;
                    }
                    if !closed {
                        return Some((line, "Unclosed Rust raw string literal".to_string()));
                    }
                    i = j;
                    continue;
                }
            }
        }
        // Go raw backtick strings (no backslash escaping)
        if is_go && ch == '`' {
            i += 1;
            while i < chars.len() {
                if chars[i] == '\n' {
                    line += 1;
                }
                if chars[i] == '`' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        // Rust single quote: distinguish char literals from lifetimes ('a, 'static, '_)
        if is_rust && ch == '\'' {
            if i + 1 < chars.len() {
                if chars[i + 1] == '\\' {
                    // Escaped char literal: '\n', '\'', '\x41', '\u{...}'
                    let mut j = i + 3;
                    while j < chars.len() && chars[j] != '\'' && chars[j] != '\n' {
                        j += 1;
                    }
                    if j < chars.len() && chars[j] == '\'' {
                        i = j + 1;
                        continue;
                    }
                } else if i + 2 < chars.len() && chars[i + 2] == '\'' {
                    // Simple char literal like 'a', '(', ')'
                    i += 3;
                    continue;
                }
            }
            // Otherwise treat as a Rust lifetime or label start
            i += 1;
            continue;
        }
        // Skip quoted strings
        if ch == '"' || ch == '\'' || ch == '`' {
            let quote = ch;
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' {
                    i += 2;
                    continue;
                }
                if chars[i] == '\n' {
                    line += 1;
                }
                if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }

        match ch {
            '(' | '{' | '[' => stack.push((ch, line)),
            ')' | '}' | ']' => {
                let expected = match ch {
                    ')' => '(',
                    '}' => '{',
                    ']' => '[',
                    _ => unreachable!(),
                };
                match stack.pop() {
                    Some((open, _)) if open == expected => {}
                    _ => return Some((line, format!("Unmatched closing delimiter '{ch}'"))),
                }
            }
            _ => {}
        }
        i += 1;
    }

    stack
        .last()
        .map(|(open, open_line)| (*open_line, format!("Unclosed delimiter '{open}'")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::SystemTime;

    static DIR_SEQ: AtomicUsize = AtomicUsize::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-fileops-{label}-{}-{ts}-{seq}",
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

    #[cfg(unix)]
    fn create_dir_link(link: &Path, target: &Path) -> bool {
        std::os::unix::fs::symlink(target, link).is_ok()
    }

    #[cfg(windows)]
    fn create_dir_link(link: &Path, target: &Path) -> bool {
        // Directory junctions require no administrator privileges on Windows.
        std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link.to_string_lossy(),
                &target.to_string_lossy(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    #[test]
    fn write_view_edit_create_delete_with_checkpoint_undo() {
        let tmp = TempDir::new("crud");
        let mut ctx = FileOpsContext::local(tmp.path());
        let mut cp = CheckpointManager::new(tmp.path());
        cp.create_checkpoint(true);

        let w = write_file(
            &WriteFileArgs {
                path: "sample.txt".to_string(),
                content: "Line 1\nHello World\nLine 3\n".to_string(),
                expected_fingerprint: None,
            },
            &mut ctx,
            Some(&mut cp),
        );
        assert_eq!(w.is_error, None);

        // create_file must fail on existing file
        let dup = create_file(
            &CreateFileArgs {
                path: "sample.txt".to_string(),
                content: "overwrite".to_string(),
            },
            &mut ctx,
            Some(&mut cp),
        );
        assert_eq!(dup.is_error, Some(true));
        assert!(dup.result.contains("already exists"));

        // view_file slice
        let v = view_file(
            &ViewFileArgs {
                path: "sample.txt".to_string(),
                start_line: Some(1),
                end_line: Some(2),
                outline: None,
            },
            &mut ctx,
        );
        assert_eq!(v.is_error, None);
        assert!(v.result.contains("Hello World"));

        // edit_file
        let e = edit_file(
            &EditFileArgs {
                path: "sample.txt".to_string(),
                target_content: "Hello World".to_string(),
                replacement_content: "Hello Rust".to_string(),
                expected_fingerprint: None,
            },
            &mut ctx,
            Some(&mut cp),
        );
        assert_eq!(e.is_error, None);
        assert!(fs::read_to_string(tmp.path().join("sample.txt"))
            .expect("read")
            .contains("Hello Rust"));

        // delete_file
        let d = delete_file(
            &DeleteFileArgs {
                path: "sample.txt".to_string(),
                expected_fingerprint: None,
            },
            &mut ctx,
            Some(&mut cp),
        );
        assert_eq!(d.is_error, None);
        assert!(!tmp.path().join("sample.txt").exists());

        // Checkpoint undo removes the file because its initial snapshot recorded exists=false
        let undo = cp.undo();
        assert!(undo.success, "{}", undo.message);
        assert!(!tmp.path().join("sample.txt").exists());

        // Verify delete refuses directories
        fs::create_dir_all(tmp.path().join("subdir")).expect("mkdir");
        let del_dir = delete_file(
            &DeleteFileArgs {
                path: "subdir".to_string(),
                expected_fingerprint: None,
            },
            &mut ctx,
            None,
        );
        assert_eq!(del_dir.is_error, Some(true));
        assert!(del_dir.result.contains("directory"));
    }

    #[test]
    fn optimistic_concurrency_blocks_external_modification() {
        let tmp = TempDir::new("concurrency");
        let file = tmp.path().join("state.txt");
        fs::write(&file, "v1\n").expect("write v1");

        let mut ctx = FileOpsContext::local(tmp.path());
        let read_res = view_file(
            &ViewFileArgs {
                path: "state.txt".to_string(),
                ..ViewFileArgs::default()
            },
            &mut ctx,
        );
        assert_eq!(read_res.is_error, None);

        // Simulate an external writer changing the file behind the agent's back
        fs::write(&file, "v2-external\n").expect("external write");

        let edit_res = edit_file(
            &EditFileArgs {
                path: "state.txt".to_string(),
                target_content: "v1".to_string(),
                replacement_content: "v3".to_string(),
                expected_fingerprint: None,
            },
            &mut ctx,
            None,
        );
        assert_eq!(edit_res.is_error, Some(true));
        assert!(edit_res.result.contains("External modification detected"));
        assert_eq!(fs::read_to_string(&file).expect("read"), "v2-external\n");
    }

    #[test]
    fn cloud_vs_local_windows_and_line_boundary_truncation() {
        let tmp = TempDir::new("windows");
        let lines = (1..=1500)
            .map(|i| format!("Line {i}: const x = {i};"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(tmp.path().join("large.txt"), &lines).expect("write large");

        let mut local_ctx = FileOpsContext::local(tmp.path());
        let local_res = view_file(
            &ViewFileArgs {
                path: "large.txt".to_string(),
                ..ViewFileArgs::default()
            },
            &mut local_ctx,
        );
        assert!(local_res.result.contains("NOTICE: Large file (1500 lines)"));
        assert!(local_res.result.contains("lines 1-601 of 1500"));

        let local_capped = view_file(
            &ViewFileArgs {
                path: "large.txt".to_string(),
                start_line: None,
                end_line: Some(1200),
                outline: None,
            },
            &mut local_ctx,
        );
        assert!(local_capped.result.contains("Window capped at 700 lines"));
        assert!(local_capped.result.contains("lines 1-700 of 1500"));

        let mut cloud_ctx = FileOpsContext::cloud(tmp.path());
        let cloud_res = view_file(
            &ViewFileArgs {
                path: "large.txt".to_string(),
                ..ViewFileArgs::default()
            },
            &mut cloud_ctx,
        );
        assert!(cloud_res.result.contains("lines 1-1500 of 1500"));
        assert!(!cloud_res.result.contains("NOTICE: Large file"));

        let b_local = batch_read_files(
            &BatchReadFilesArgs {
                paths: vec!["large.txt".to_string()],
                max_lines_per_file: None,
            },
            &mut local_ctx,
        );
        assert!(b_local.result.contains("200 of 1500 lines"));

        let b_cloud = batch_read_files(
            &BatchReadFilesArgs {
                paths: vec!["large.txt".to_string()],
                max_lines_per_file: None,
            },
            &mut cloud_ctx,
        );
        assert!(b_cloud.result.contains("500 of 1500 lines"));

        // Line-boundary truncation never cuts mid-line
        let sample = "alpha line\nbeta line\ngamma line";
        let (cut, was_cut) = truncate_at_line_boundary(sample, 15);
        assert!(was_cut);
        assert_eq!(cut, "alpha line");
    }

    #[test]
    fn sensitive_redaction_unredactable_blocks_and_symlink_escape() {
        let workspace = TempDir::new("ws");
        let outside = TempDir::new("outside");
        let secret_key = ["sk", "ant", "supersecretvalue1234567890"].join("-");

        fs::write(
            workspace.path().join(".env"),
            format!("ANTHROPIC_API_KEY={secret_key}\nAPP_NAME=Locode\n"),
        )
        .expect("write env");
        fs::write(outside.path().join("secret.txt"), "top secret\n").expect("write outside");

        // Local mode reads .env redacted
        let mut local_ctx = FileOpsContext::local(workspace.path());
        let local_env = view_file(
            &ViewFileArgs {
                path: ".env".to_string(),
                ..ViewFileArgs::default()
            },
            &mut local_ctx,
        );
        assert_eq!(local_env.is_error, None);
        assert!(!local_env.result.contains(&secret_key));
        assert!(local_env.result.contains("[REDACTED_SECRET]"));
        assert!(local_env.result.contains("APP_NAME=Locode"));

        // Cloud mode strictly blocks unredactable files (.env)
        let mut cloud_ctx = FileOpsContext::cloud(workspace.path());
        let cloud_env = view_file(
            &ViewFileArgs {
                path: ".env".to_string(),
                ..ViewFileArgs::default()
            },
            &mut cloud_ctx,
        );
        assert_eq!(cloud_env.is_error, Some(true));
        assert!(
            cloud_env.result.contains("Security Violation")
                || cloud_env.result.contains("unredactable sensitive file")
        );

        // .git internals blocked for write
        let git_write = write_file(
            &WriteFileArgs {
                path: ".git/config".to_string(),
                content: "evil".to_string(),
                expected_fingerprint: None,
            },
            &mut local_ctx,
            None,
        );
        assert_eq!(git_write.is_error, Some(true));
        assert!(git_write.result.contains("Security Violation"));

        // Traversal blocked
        let trav = view_file(
            &ViewFileArgs {
                path: "../outside/secret.txt".to_string(),
                ..ViewFileArgs::default()
            },
            &mut local_ctx,
        );
        assert_eq!(trav.is_error, Some(true));
        assert!(trav.result.contains("Security Violation"));

        // Symlink / junction escape blocked
        let link_path = workspace.path().join("escape_link");
        if create_dir_link(&link_path, outside.path()) {
            let sym_read = view_file(
                &ViewFileArgs {
                    path: "escape_link/secret.txt".to_string(),
                    ..ViewFileArgs::default()
                },
                &mut local_ctx,
            );
            assert_eq!(sym_read.is_error, Some(true));
            assert!(sym_read.result.contains("Security Violation"));

            let sym_write = write_file(
                &WriteFileArgs {
                    path: "escape_link/pwned.txt".to_string(),
                    content: "bad".to_string(),
                    expected_fingerprint: None,
                },
                &mut local_ctx,
                None,
            );
            assert_eq!(sym_write.is_error, Some(true));
            assert!(sym_write.result.contains("Security Violation"));
            assert!(!outside.path().join("pwned.txt").exists());
        }
    }

    #[test]
    fn batch_read_marks_error_when_all_fail_and_multi_edit_rolls_back_atomically() {
        let tmp = TempDir::new("batch-multi");
        let mut ctx = FileOpsContext::local(tmp.path());

        let missing = batch_read_files(
            &BatchReadFilesArgs {
                paths: vec!["nope1.ts".to_string(), "nope2.ts".to_string()],
                max_lines_per_file: None,
            },
            &mut ctx,
        );
        assert_eq!(missing.is_error, Some(true));
        assert!(missing.result.contains("list_dir or search_code"));

        let f1 = tmp.path().join("clean.ts");
        let f2 = tmp.path().join("strict.ts");
        let orig1 = "export const safeValue = 42;\n";
        let orig2 = "export const invariant = \"immutable\";\n";
        fs::write(&f1, orig1).expect("write f1");
        fs::write(&f2, orig2).expect("write f2");

        let rollback = multi_edit_file(
            &MultiEditFileArgs {
                files: Some(vec![
                    FileEditBatch {
                        path: "clean.ts".to_string(),
                        edits: vec![EditHunk {
                            target_content: "safeValue = 42;".to_string(),
                            replacement_content: "safeValue = 999;".to_string(),
                        }],
                    },
                    FileEditBatch {
                        path: "strict.ts".to_string(),
                        edits: vec![EditHunk {
                            target_content: "non_existent_target_123".to_string(),
                            replacement_content: "boom".to_string(),
                        }],
                    },
                ]),
                ..MultiEditFileArgs::default()
            },
            &mut ctx,
            None,
        );
        assert_eq!(rollback.is_error, Some(true));
        assert!(rollback
            .result
            .contains("ATOMIC ROLLBACK: 0 files modified on disk"));
        assert_eq!(fs::read_to_string(&f1).expect("read f1"), orig1);
        assert_eq!(fs::read_to_string(&f2).expect("read f2"), orig2);

        // Syntax validation rollback
        let syntax_fail = multi_edit_file(
            &MultiEditFileArgs {
                files: Some(vec![FileEditBatch {
                    path: "clean.ts".to_string(),
                    edits: vec![EditHunk {
                        target_content: "safeValue = 42;".to_string(),
                        replacement_content: "safeValue = (42;".to_string(),
                    }],
                }]),
                validate_syntax: Some(true),
                ..MultiEditFileArgs::default()
            },
            &mut ctx,
            None,
        );
        assert_eq!(syntax_fail.is_error, Some(true));
        assert!(syntax_fail.result.contains("Syntax error detected"));
        assert_eq!(fs::read_to_string(&f1).expect("read f1"), orig1);

        // Successful multi-file commit with checkpoint undo
        let mut cp = CheckpointManager::new(tmp.path());
        cp.create_checkpoint(true);
        let ok = multi_edit_file(
            &MultiEditFileArgs {
                edits: Some(vec![
                    FlatEditHunk {
                        path: Some("clean.ts".to_string()),
                        target_content: "safeValue = 42;".to_string(),
                        replacement_content: "safeValue = 100;".to_string(),
                    },
                    FlatEditHunk {
                        path: Some("strict.ts".to_string()),
                        target_content: "\"immutable\"".to_string(),
                        replacement_content: "\"mutable\"".to_string(),
                    },
                ]),
                validate_syntax: Some(true),
                ..MultiEditFileArgs::default()
            },
            &mut ctx,
            Some(&mut cp),
        );
        assert_eq!(ok.is_error, None);
        assert!(ok
            .result
            .contains("Successfully applied 2 edit(s) across 2 file(s) atomically"));
        assert!(fs::read_to_string(&f1).expect("read").contains("100"));
        assert!(fs::read_to_string(&f2).expect("read").contains("mutable"));

        assert!(cp.undo().success);
        assert_eq!(fs::read_to_string(&f1).expect("read f1"), orig1);
        assert_eq!(fs::read_to_string(&f2).expect("read f2"), orig2);
    }

    #[test]
    fn preserves_crlf_and_bom_through_edit_file() {
        let tmp = TempDir::new("bom-crlf");
        let target = tmp.path().join("win.js");
        let initial = "\u{feff}export function add(a, b) {\r\n  return a - b;\r\n}\r\n";
        fs::write(&target, initial).expect("write");

        let mut ctx = FileOpsContext::local(tmp.path());
        let res = edit_file(
            &EditFileArgs {
                path: "win.js".to_string(),
                target_content: "return a - b;".to_string(),
                replacement_content: "return a + b;".to_string(),
                expected_fingerprint: None,
            },
            &mut ctx,
            None,
        );
        assert_eq!(res.is_error, None);
        let updated = fs::read_to_string(&target).expect("read");
        assert_eq!(
            updated,
            "\u{feff}export function add(a, b) {\r\n  return a + b;\r\n}\r\n"
        );
    }

    #[test]
    fn multi_edit_file_validate_syntax_uses_oxc_parser_for_balanced_invalid_js() {
        let tmp = TempDir::new("oxc-balanced-invalid");
        let calc = tmp.path().join("calc.js");
        let orig = "export function calc(a, b) {\n  return a + b;\n}\n";
        fs::write(&calc, orig).expect("write calc.js");

        let mut ctx = FileOpsContext::local(tmp.path());
        // Balanced delimiters, but invalid JavaScript syntax.
        let res = multi_edit_file(
            &MultiEditFileArgs {
                path: Some("calc.js".to_string()),
                edits: Some(vec![FlatEditHunk {
                    path: None,
                    target_content: "return a + b;".to_string(),
                    replacement_content: "return a + ;;;".to_string(),
                }]),
                validate_syntax: Some(true),
                ..MultiEditFileArgs::default()
            },
            &mut ctx,
            None,
        );
        assert_eq!(
            res.is_error,
            Some(true),
            "expected oxc_parser syntax rejection, got: {}",
            res.result
        );
        assert!(
            res.result.contains("Syntax error detected"),
            "unexpected error text: {}",
            res.result
        );
        assert!(
            res.result
                .contains("ATOMIC ROLLBACK: 0 files modified on disk"),
            "missing rollback guarantee: {}",
            res.result
        );
        assert_eq!(
            fs::read_to_string(&calc).expect("read calc.js"),
            orig,
            "calc.js must remain untouched on disk after syntax rejection"
        );
    }

    #[test]
    fn multi_edit_file_rejects_pathless_hunk() {
        let tmp = TempDir::new("pathless-hunk");
        let a = tmp.path().join("a.txt");
        fs::write(&a, "hello\n").expect("write");
        let mut ctx = FileOpsContext::local(tmp.path());
        let res = multi_edit_file(
            &MultiEditFileArgs {
                path: None,
                edits: Some(vec![
                    FlatEditHunk {
                        path: Some("a.txt".to_string()),
                        target_content: "hello".to_string(),
                        replacement_content: "world".to_string(),
                    },
                    FlatEditHunk {
                        path: None,
                        target_content: "x".to_string(),
                        replacement_content: "y".to_string(),
                    },
                ]),
                ..MultiEditFileArgs::default()
            },
            &mut ctx,
            None,
        );
        assert_eq!(res.is_error, Some(true));
        assert!(res.result.contains("missing a target \"path\""));
        assert_eq!(fs::read_to_string(&a).expect("read"), "hello\n");
    }

    #[test]
    fn check_balanced_delimiters_handles_rust_lifetimes_raw_strings_and_go_backticks() {
        let rust_code = r##"
fn foo<'a>(s: &'a str) -> &'static str {
    let raw = r#"unbalanced { [ ("#;
    let bytes = br#"also { unbalanced"#;
    let _ = (s, raw, bytes, 'a');
    "ok"
}
"##;
        assert_eq!(check_balanced_delimiters_lang(rust_code, true, false), None);

        let go_code = "package main\nvar s = `\\unbalanced { [ (`\nfunc main() {}\n";
        assert_eq!(check_balanced_delimiters_lang(go_code, false, true), None);

        let escaped_quote_rs =
            r#"fn f() { let _ = ('\'', '('); let _ = ')'; let _ = ['\'','{']; }"#;
        assert_eq!(
            check_balanced_delimiters_lang(escaped_quote_rs, true, false),
            None
        );

        assert!(check_balanced_delimiters_lang("fn broken() { ( }", true, false).is_some());
    }
}

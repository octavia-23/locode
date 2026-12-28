//! Unified diff hunk parsing, selective accept/reject application, external edit
//! detection, task grouping, checkpoints, and edit previews.
//!
//! Faithful port of `desktop/changes.ts` (`FP-D05`).

use crate::desktop_store::workspace::{
    hash_bytes, is_hard_linked, is_inside_lexical, metadata_mtime_ms, prune_snapshots,
    restore_snapshot, roots_match, save_snapshot, strip_verbatim_prefix, PrunePolicy, PruneResult,
    Snapshot,
};
use crate::secret_redactor::is_sensitive_file;
use crate::security::{resolve_safe_path, SecurityError};
use crate::tools::edit_engine::MultiStrategyEditEngine;
use crate::util::{sha256_hex, write_file_atomic};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

const DEFAULT_CONTEXT: usize = 3;
const MAX_EDIT_LENGTH: usize = 4000;
const MAX_PATCH_ROWS: usize = 500;
const MAX_PATCH_CHARS: usize = 48_000;
const MAX_PREVIEW_BYTES: u64 = 2_000_000;

static CHECKPOINT_COUNTER: AtomicU64 = AtomicU64::new(1);
static UUID_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
        .expect("static regex")
});
static HUNK_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@").expect("static regex")
});

/// Errors emitted by diff/hunk/checkpoint operations.
#[derive(Debug, Error)]
pub enum ChangesError {
    #[error("{0}")]
    Security(#[from] SecurityError),
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    Conflict(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Json(String),
    #[error("{0}")]
    Workspace(String),
}

/// Single rendered row inside a unified diff hunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchRow {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<usize>,
    pub kind: String,
    pub text: String,
}

/// Parsed unified diff hunk with stable content-addressed identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiffHunk {
    pub id: String,
    pub index: usize,
    pub header: String,
    pub old_start: usize,
    pub old_lines: usize,
    pub new_start: usize,
    pub new_lines: usize,
    pub lines: Vec<String>,
    pub added: usize,
    pub removed: usize,
    pub rows: Vec<PatchRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
}

/// Summary diff payload stored alongside change records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchData {
    pub added: usize,
    pub removed: usize,
    pub rows: Vec<PatchRow>,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hunks: Option<Vec<DiffHunk>>,
}

/// Per-hunk review decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HunkDecision {
    Accept,
    Reject,
}

/// Selection input for [`apply_hunk_selection`].
#[derive(Debug, Clone)]
pub enum HunkDecisions {
    Map(BTreeMap<String, HunkDecision>),
    Sets {
        accepted_ids: Vec<String>,
        rejected_ids: Vec<String>,
    },
}

impl Default for HunkDecisions {
    fn default() -> Self {
        Self::Map(BTreeMap::new())
    }
}

/// Result of [`apply_hunk_selection`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HunkSelectionResult {
    pub content: String,
    pub hunks: Vec<DiffHunk>,
    pub applied_count: usize,
    pub rejected_count: usize,
}

/// Expected file content state for [`detect_external_modification`].
#[derive(Debug, Clone, Default)]
pub enum ExpectedContent {
    #[default]
    Unset,
    Deleted,
    Text(String),
}

/// Expected file snapshot passed to [`detect_external_modification`].
#[derive(Debug, Clone, Default)]
pub struct ExpectedFileState {
    pub content: ExpectedContent,
    pub hash: Option<String>,
    pub mtime_ms: Option<f64>,
}

/// External modification status classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExternalStatusKind {
    Unchanged,
    Modified,
    Deleted,
    Created,
    Conflict,
}

/// Result of [`detect_external_modification`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalModificationStatus {
    pub status: ExternalStatusKind,
    pub current_exists: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_mtime_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Context passed to [`accept_or_reject_hunk`].
#[derive(Debug, Clone)]
pub struct HunkApplyContext {
    pub before: Option<String>,
    pub after: Option<String>,
    pub expected_current_hash: Option<String>,
}

/// Result of [`accept_or_reject_hunk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HunkActionResult {
    pub path: String,
    pub decision: HunkDecision,
    pub hunk_id: String,
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
}

/// Kind of recorded workspace change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChangeKind {
    Edit,
    Create,
    Delete,
    Rename,
}

/// Recorded change entry grouped by [`group_changes_by_task`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChangeRecord {
    pub change_id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undone: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<ChangeKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orig_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<PatchData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<Snapshot>,
}

/// Aggregated change records belonging to a single task/chat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskChangeGroup {
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_id: Option<String>,
    pub changes: Vec<ChangeRecord>,
    pub file_count: usize,
    pub added: usize,
    pub removed: usize,
    pub created: usize,
    pub deleted: usize,
    pub renamed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<f64>,
}

/// Persisted checkpoint linking a task to its saved snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskCheckpoint {
    pub id: String,
    pub root: String,
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub created_at: f64,
    pub snapshot_ids: Vec<String>,
    pub files: Vec<String>,
}

/// Conflict encountered while restoring a checkpoint snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RestoreConflict {
    pub path: String,
    pub reason: String,
}

/// Result of [`restore_task_checkpoint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckpointRestoreResult {
    pub checkpoint_id: String,
    pub task_id: String,
    pub restored: Vec<String>,
    pub skipped: Vec<String>,
    pub conflicts: Vec<RestoreConflict>,
}

/// Edit specification used by [`preview_files`].
#[derive(Debug, Clone, Default)]
pub struct FileEditSpec {
    pub path: Option<String>,
    pub target_content: String,
    pub replacement_content: String,
}

/// Multi-file edit entry used by [`preview_files`].
#[derive(Debug, Clone, Default)]
pub struct MultiFileEdits {
    pub path: String,
    pub edits: Vec<FileEditSpec>,
}

/// Input arguments for [`preview_files`].
#[derive(Debug, Clone, Default)]
pub struct PreviewArgs {
    pub path: Option<String>,
    pub target_content: Option<String>,
    pub replacement_content: Option<String>,
    pub content: Option<String>,
    pub edits: Vec<FileEditSpec>,
    pub files: Vec<MultiFileEdits>,
}

/// Preview patch and snapshot produced by [`preview_files`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewFileChange {
    pub name: String,
    pub patch: PatchData,
    pub snapshot: Snapshot,
}

// ============================================================================
// Pure-Rust Myers diff & unified hunk builder
// ============================================================================

#[derive(Debug, Clone)]
struct RawHunk {
    old_start: usize,
    old_lines: usize,
    new_start: usize,
    new_lines: usize,
    lines: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

fn split_lines_exact(text: &str) -> (Vec<&str>, bool) {
    if text.is_empty() {
        return (Vec::new(), false);
    }
    let has_trailing = text.ends_with('\n');
    let trimmed = if has_trailing {
        &text[..text.len() - 1]
    } else {
        text
    };
    (trimmed.split('\n').collect(), has_trailing)
}

fn join_lines_exact(lines: &[String], has_trailing: bool) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut out = lines.join("\n");
    if has_trailing {
        out.push('\n');
    }
    out
}

fn tokenize_for_diff(text: &str) -> (Vec<String>, bool) {
    if text.is_empty() {
        return (Vec::new(), false);
    }
    let has_trailing = text.ends_with('\n');
    let trimmed = if has_trailing {
        &text[..text.len() - 1]
    } else {
        text
    };
    let lines: Vec<String> = trimmed.split('\n').map(|s| s.to_string()).collect();
    (lines, has_trailing)
}

/// Myers O((N+M)*D) shortest edit script with `max_edit_length` guard.
fn myers_diff(old: &[String], new: &[String], max_edit_length: usize) -> Option<Vec<EditOp>> {
    let n = old.len();
    let m = new.len();

    // Trim common prefix and suffix to shrink the Myers grid dramatically.
    let mut prefix = 0usize;
    while prefix < n && prefix < m && old[prefix] == new[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (n - prefix)
        && suffix < (m - prefix)
        && old[n - 1 - suffix] == new[m - 1 - suffix]
    {
        suffix += 1;
    }

    let mid_old = &old[prefix..n - suffix];
    let mid_new = &new[prefix..m - suffix];
    let mn = mid_old.len();
    let mm = mid_new.len();

    let mut ops = Vec::with_capacity(n + m);
    for i in 0..prefix {
        ops.push(EditOp::Equal(i, i));
    }

    if mn == 0 {
        for j in 0..mm {
            ops.push(EditOp::Insert(prefix + j));
        }
    } else if mm == 0 {
        for i in 0..mn {
            ops.push(EditOp::Delete(prefix + i));
        }
    } else {
        let max_d = (mn + mm).min(max_edit_length);
        let offset = max_d as isize;
        let width = 2 * max_d + 1;
        let mut v = vec![0isize; width];
        let mut trace: Vec<Vec<isize>> = Vec::new();
        let mut found = false;

        'outer: for d in 0..=max_d {
            let d_i = d as isize;
            trace.push(v.clone());
            let mut k = -d_i;
            while k <= d_i {
                let k_idx = (k + offset) as usize;
                let mut x = if k == -d_i
                    || (k != d_i && v[(k - 1 + offset) as usize] < v[(k + 1 + offset) as usize])
                {
                    v[(k + 1 + offset) as usize]
                } else {
                    v[(k - 1 + offset) as usize] + 1
                };
                let mut y = x - k;
                while (x as usize) < mn
                    && (y as usize) < mm
                    && mid_old[x as usize] == mid_new[y as usize]
                {
                    x += 1;
                    y += 1;
                }
                v[k_idx] = x;
                if x as usize >= mn && y as usize >= mm {
                    found = true;
                    break 'outer;
                }
                k += 2;
            }
        }

        if !found {
            return None;
        }

        let mut mid_ops = Vec::new();
        let mut x = mn as isize;
        let mut y = mm as isize;
        for d in (0..trace.len()).rev() {
            let prev_v = &trace[d];
            let d_i = d as isize;
            let k = x - y;
            let prev_k = if d == 0 {
                0
            } else if k == -d_i
                || (k != d_i
                    && prev_v[(k - 1 + offset) as usize] < prev_v[(k + 1 + offset) as usize])
            {
                k + 1
            } else {
                k - 1
            };
            let prev_x = if d == 0 {
                0
            } else {
                prev_v[(prev_k + offset) as usize]
            };
            let prev_y = prev_x - prev_k;

            while x > prev_x && y > prev_y {
                x -= 1;
                y -= 1;
                mid_ops.push(EditOp::Equal(prefix + x as usize, prefix + y as usize));
            }
            if d > 0 {
                if x == prev_x {
                    y -= 1;
                    mid_ops.push(EditOp::Insert(prefix + y as usize));
                } else {
                    x -= 1;
                    mid_ops.push(EditOp::Delete(prefix + x as usize));
                }
            }
        }
        mid_ops.reverse();
        ops.extend(mid_ops);
    }

    for s in 0..suffix {
        ops.push(EditOp::Equal(n - suffix + s, m - suffix + s));
    }

    Some(ops)
}

fn structured_diff(before: &str, after: &str, context: usize) -> Option<Vec<RawHunk>> {
    if before == after {
        return Some(Vec::new());
    }
    let (old_lines, old_has_nl) = tokenize_for_diff(before);
    let (new_lines, new_has_nl) = tokenize_for_diff(after);

    let ops = myers_diff(&old_lines, &new_lines, MAX_EDIT_LENGTH)?;
    let has_line_change = ops.iter().any(|op| !matches!(op, EditOp::Equal(_, _)));
    if !has_line_change && old_has_nl == new_has_nl {
        return Some(Vec::new());
    }

    // Collect indices of change operations (or last line if only trailing newline differs).
    let mut change_indices: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (!matches!(op, EditOp::Equal(_, _))).then_some(i))
        .collect();

    let trailing_nl_only = change_indices.is_empty() && old_has_nl != new_has_nl;
    if trailing_nl_only && !ops.is_empty() {
        change_indices.push(ops.len() - 1);
    }

    // Group adjacent changes whose context windows overlap or touch.
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for &idx in &change_indices {
        let start = idx.saturating_sub(context);
        let end = (idx + context + 1).min(ops.len());
        if let Some(last) = ranges.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        ranges.push((start, end));
    }

    let mut hunks = Vec::with_capacity(ranges.len());
    for (range_start, range_end) in ranges {
        let slice = &ops[range_start..range_end];
        let mut lines = Vec::new();
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        let mut first_old: Option<usize> = None;
        let mut first_new: Option<usize> = None;

        // Track current 0-based position at the start of the slice.
        let mut old_cursor = 0usize;
        let mut new_cursor = 0usize;
        for op in &ops[..range_start] {
            match *op {
                EditOp::Equal(_, _) => {
                    old_cursor += 1;
                    new_cursor += 1;
                }
                EditOp::Delete(_) => old_cursor += 1,
                EditOp::Insert(_) => new_cursor += 1,
            }
        }

        if trailing_nl_only {
            for op in slice {
                if let EditOp::Equal(oi, ni) = *op {
                    let is_last = oi + 1 == old_lines.len() && ni + 1 == new_lines.len();
                    if is_last {
                        if first_old.is_none() {
                            first_old = Some(oi);
                        }
                        if first_new.is_none() {
                            first_new = Some(ni);
                        }
                        lines.push(format!("-{}", old_lines[oi]));
                        old_count += 1;
                        if !old_has_nl {
                            lines.push("\\ No newline at end of file".to_string());
                        }
                        lines.push(format!("+{}", new_lines[ni]));
                        new_count += 1;
                        if !new_has_nl {
                            lines.push("\\ No newline at end of file".to_string());
                        }
                    } else {
                        if first_old.is_none() {
                            first_old = Some(oi);
                        }
                        if first_new.is_none() {
                            first_new = Some(ni);
                        }
                        lines.push(format!(" {}", old_lines[oi]));
                        old_count += 1;
                        new_count += 1;
                    }
                }
            }
        } else {
            // Reorder contiguous delete/insert runs so deletions appear before insertions.
            let mut idx = 0usize;
            while idx < slice.len() {
                if let EditOp::Equal(oi, ni) = slice[idx] {
                    if first_old.is_none() {
                        first_old = Some(oi);
                    }
                    if first_new.is_none() {
                        first_new = Some(ni);
                    }
                    lines.push(format!(" {}", old_lines[oi]));
                    old_count += 1;
                    new_count += 1;
                    let is_last_old = oi + 1 == old_lines.len();
                    let is_last_new = ni + 1 == new_lines.len();
                    if is_last_old && is_last_new && !old_has_nl && !new_has_nl {
                        lines.push("\\ No newline at end of file".to_string());
                    }
                    idx += 1;
                    continue;
                }

                let mut dels = Vec::new();
                let mut ins = Vec::new();
                while idx < slice.len() && !matches!(slice[idx], EditOp::Equal(_, _)) {
                    match slice[idx] {
                        EditOp::Delete(oi) => dels.push(oi),
                        EditOp::Insert(ni) => ins.push(ni),
                        EditOp::Equal(_, _) => break,
                    }
                    idx += 1;
                }
                for oi in dels {
                    if first_old.is_none() {
                        first_old = Some(oi);
                    }
                    lines.push(format!("-{}", old_lines[oi]));
                    old_count += 1;
                    if oi + 1 == old_lines.len() && !old_has_nl {
                        lines.push("\\ No newline at end of file".to_string());
                    }
                }
                for ni in ins {
                    if first_new.is_none() {
                        first_new = Some(ni);
                    }
                    lines.push(format!("+{}", new_lines[ni]));
                    new_count += 1;
                    if ni + 1 == new_lines.len() && !new_has_nl {
                        lines.push("\\ No newline at end of file".to_string());
                    }
                }
            }
        }

        let old_start = if old_count == 0 {
            old_cursor
        } else {
            first_old.unwrap_or(old_cursor) + 1
        };
        let new_start = if new_count == 0 {
            new_cursor
        } else {
            first_new.unwrap_or(new_cursor) + 1
        };

        hunks.push(RawHunk {
            old_start,
            old_lines: old_count,
            new_start,
            new_lines: new_count,
            lines,
        });
    }

    Some(hunks)
}

fn hunk_id_for(
    index: usize,
    old_start: usize,
    old_lines: usize,
    new_start: usize,
    new_lines: usize,
    lines: &[String],
    file_path: Option<&str>,
) -> String {
    let prefix = file_path.unwrap_or("");
    let input = format!(
        "{prefix}:{index}:{old_start},{old_lines}:{new_start},{new_lines}\n{}",
        lines.join("\n")
    );
    let digest = sha256_hex(input.as_bytes());
    format!("h{index}-{}", &digest[..10])
}

fn build_rows_for_hunk(
    old_start: usize,
    new_start: usize,
    lines: &[String],
    max_rows: usize,
) -> (Vec<PatchRow>, usize, usize, bool) {
    let mut old = old_start;
    let mut next = new_start;
    let mut added = 0usize;
    let mut removed = 0usize;
    let mut truncated = false;
    let mut rows = Vec::new();

    for line in lines {
        let mut chars = line.chars();
        let kind_char = chars.next().unwrap_or(' ');
        let text = chars.as_str().to_string();
        if kind_char == '+' {
            added += 1;
        }
        if kind_char == '-' {
            removed += 1;
        }
        if rows.len() >= max_rows {
            truncated = true;
            continue;
        }
        let old_num = if kind_char == '+' || kind_char == '\\' {
            None
        } else {
            let v = old;
            old += 1;
            Some(v)
        };
        let next_num = if kind_char == '-' || kind_char == '\\' {
            None
        } else {
            let v = next;
            next += 1;
            Some(v)
        };
        rows.push(PatchRow {
            old: old_num,
            next: next_num,
            kind: kind_char.to_string(),
            text,
        });
    }

    (rows, added, removed, truncated)
}

fn strip_diff_file_prefix(raw: &str) -> String {
    let trimmed = raw.trim().split('\t').next().unwrap_or("").trim();
    if trimmed == "/dev/null" {
        return String::new();
    }
    if let Some(rest) = trimmed
        .strip_prefix("a/")
        .or_else(|| trimmed.strip_prefix("b/"))
    {
        rest.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Parses unified diff hunks from a `(before, after)` text pair.
pub fn parse_unified_hunks_pair(before: &str, after: &str) -> Vec<DiffHunk> {
    let norm_before = before.replace("\r\n", "\n");
    let norm_after = after.replace("\r\n", "\n");
    let Some(raw_hunks) = structured_diff(&norm_before, &norm_after, DEFAULT_CONTEXT) else {
        return Vec::new();
    };
    raw_hunks
        .into_iter()
        .enumerate()
        .map(|(index, h)| {
            let header = format!(
                "@@ -{},{} +{},{} @@",
                h.old_start, h.old_lines, h.new_start, h.new_lines
            );
            let (rows, added, removed, _) =
                build_rows_for_hunk(h.old_start, h.new_start, &h.lines, 1000);
            let id = hunk_id_for(
                index,
                h.old_start,
                h.old_lines,
                h.new_start,
                h.new_lines,
                &h.lines,
                None,
            );
            DiffHunk {
                id,
                index,
                header,
                old_start: h.old_start,
                old_lines: h.old_lines,
                new_start: h.new_start,
                new_lines: h.new_lines,
                lines: h.lines,
                added,
                removed,
                rows,
                file_path: None,
            }
        })
        .collect()
}

/// Parses unified diff hunks from a raw unified diff string.
pub fn parse_unified_hunks_diff(unified_diff: &str) -> Vec<DiffHunk> {
    if unified_diff.trim().is_empty() {
        return Vec::new();
    }

    let mut hunks = Vec::new();
    let mut old_file = String::new();
    let mut new_file = String::new();
    let mut global_index = 0usize;

    let lines: Vec<&str> = unified_diff.split('\n').collect();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i].strip_suffix('\r').unwrap_or(lines[i]);
        if line.starts_with("diff --git ") {
            old_file.clear();
            new_file.clear();
            i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("--- ") {
            old_file = strip_diff_file_prefix(rest);
            i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            new_file = strip_diff_file_prefix(rest);
            i += 1;
            continue;
        }
        if let Some(caps) = HUNK_HEADER_RE.captures(line) {
            let old_start: usize = caps
                .get(1)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(0);
            let old_lines: usize = caps
                .get(2)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(1);
            let new_start: usize = caps
                .get(3)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(0);
            let new_lines: usize = caps
                .get(4)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(1);
            let header = format!("@@ -{old_start},{old_lines} +{new_start},{new_lines} @@");

            let mut body = Vec::new();
            let mut old_seen = 0usize;
            let mut new_seen = 0usize;
            i += 1;
            while i < lines.len() {
                let b_line = lines[i].strip_suffix('\r').unwrap_or(lines[i]);
                if b_line.starts_with("@@ ")
                    || b_line.starts_with("diff --git ")
                    || b_line.starts_with("--- ")
                    || b_line.starts_with("+++ ")
                {
                    break;
                }
                if b_line.is_empty() && old_seen >= old_lines && new_seen >= new_lines {
                    i += 1;
                    break;
                }
                if let Some(first) = b_line.chars().next() {
                    match first {
                        ' ' => {
                            body.push(b_line.to_string());
                            old_seen += 1;
                            new_seen += 1;
                        }
                        '-' => {
                            body.push(b_line.to_string());
                            old_seen += 1;
                        }
                        '+' => {
                            body.push(b_line.to_string());
                            new_seen += 1;
                        }
                        '\\' => {
                            body.push(b_line.to_string());
                        }
                        _ => {
                            if old_seen >= old_lines && new_seen >= new_lines {
                                break;
                            }
                            break;
                        }
                    }
                } else {
                    break;
                }
                i += 1;
            }

            let file_path = if !new_file.is_empty() {
                Some(new_file.clone())
            } else if !old_file.is_empty() {
                Some(old_file.clone())
            } else {
                None
            };
            let (rows, added, removed, _) = build_rows_for_hunk(old_start, new_start, &body, 1000);
            let id = hunk_id_for(
                global_index,
                old_start,
                old_lines,
                new_start,
                new_lines,
                &body,
                file_path.as_deref(),
            );
            hunks.push(DiffHunk {
                id,
                index: global_index,
                header,
                old_start,
                old_lines,
                new_start,
                new_lines,
                lines: body,
                added,
                removed,
                rows,
                file_path,
            });
            global_index += 1;
            continue;
        }
        i += 1;
    }

    hunks
}

/// Computes a bounded [`PatchData`] summary between `before` and `after`.
pub fn changes(before: &str, after: &str) -> Option<PatchData> {
    let raw_hunks = structured_diff(before, after, DEFAULT_CONTEXT)?;
    let mut added = 0usize;
    let mut removed = 0usize;
    let mut rows = Vec::new();
    let mut hunks = Vec::new();
    let mut truncated = false;
    let mut remaining = MAX_PATCH_CHARS;

    for (index, hunk) in raw_hunks.into_iter().enumerate() {
        let mut old = hunk.old_start;
        let mut next = hunk.new_start;
        let mut h_added = 0usize;
        let mut h_removed = 0usize;
        let mut h_rows = Vec::new();

        for line in &hunk.lines {
            let mut chars = line.chars();
            let kind_char = chars.next().unwrap_or(' ');
            let raw_text = chars.as_str();
            if kind_char == '+' {
                added += 1;
                h_added += 1;
            }
            if kind_char == '-' {
                removed += 1;
                h_removed += 1;
            }
            if rows.len() >= MAX_PATCH_ROWS || remaining == 0 {
                truncated = true;
                continue;
            }
            let text: String = raw_text.chars().take(remaining).collect();
            if text.len() < raw_text.len() {
                truncated = true;
            }
            remaining = remaining.saturating_sub(text.chars().count());
            let old_num = if kind_char == '+' || kind_char == '\\' {
                None
            } else {
                let v = old;
                old += 1;
                Some(v)
            };
            let next_num = if kind_char == '-' || kind_char == '\\' {
                None
            } else {
                let v = next;
                next += 1;
                Some(v)
            };
            let row = PatchRow {
                old: old_num,
                next: next_num,
                kind: kind_char.to_string(),
                text,
            };
            rows.push(row.clone());
            h_rows.push(row);
        }

        let header = format!(
            "@@ -{},{} +{},{} @@",
            hunk.old_start, hunk.old_lines, hunk.new_start, hunk.new_lines
        );
        let id = hunk_id_for(
            index,
            hunk.old_start,
            hunk.old_lines,
            hunk.new_start,
            hunk.new_lines,
            &hunk.lines,
            None,
        );
        hunks.push(DiffHunk {
            id,
            index,
            header,
            old_start: hunk.old_start,
            old_lines: hunk.old_lines,
            new_start: hunk.new_start,
            new_lines: hunk.new_lines,
            lines: hunk.lines,
            added: h_added,
            removed: h_removed,
            rows: h_rows,
            file_path: None,
        });
    }

    Some(PatchData {
        added,
        removed,
        rows,
        truncated,
        hunks: Some(hunks),
    })
}

/// Applies a per-hunk accept/reject selection between `before` and `after`.
///
/// Guarantees:
/// - Accepting all hunks returns exact `after`.
/// - Rejecting all hunks returns exact `before`.
/// - CRLF line endings are preserved when `before` uses CRLF.
pub fn apply_hunk_selection(
    before: &str,
    after: &str,
    decisions: &HunkDecisions,
    default_decision: HunkDecision,
) -> HunkSelectionResult {
    let preserve_crlf = before.contains("\r\n");
    let norm_before = before.replace("\r\n", "\n");
    let norm_after = after.replace("\r\n", "\n");
    let hunks = parse_unified_hunks_pair(&norm_before, &norm_after);

    if hunks.is_empty() {
        return HunkSelectionResult {
            content: if default_decision == HunkDecision::Accept {
                after.to_string()
            } else {
                before.to_string()
            },
            hunks: Vec::new(),
            applied_count: 0,
            rejected_count: 0,
        };
    }

    let mut decision_map: HashMap<String, HunkDecision> = HashMap::new();
    match decisions {
        HunkDecisions::Map(map) => {
            for (k, v) in map {
                decision_map.insert(k.clone(), *v);
            }
        }
        HunkDecisions::Sets {
            accepted_ids,
            rejected_ids,
        } => {
            for id in accepted_ids {
                decision_map.insert(id.clone(), HunkDecision::Accept);
            }
            for id in rejected_ids {
                decision_map.insert(id.clone(), HunkDecision::Reject);
            }
        }
    }

    let (before_lines, before_has_nl) = split_lines_exact(&norm_before);
    let (_, after_has_nl) = split_lines_exact(&norm_after);
    let mut out_lines: Vec<String> = Vec::new();
    let mut cursor = 0usize;
    let mut applied_count = 0usize;
    let mut rejected_count = 0usize;
    let mut touched_final_line = false;
    let mut final_line_decision = default_decision;

    for hunk in &hunks {
        let decision = decision_map
            .get(&hunk.id)
            .or_else(|| decision_map.get(&hunk.index.to_string()))
            .copied()
            .unwrap_or(default_decision);

        match decision {
            HunkDecision::Accept => applied_count += 1,
            HunkDecision::Reject => rejected_count += 1,
        }

        let start_idx = if hunk.old_lines == 0 {
            hunk.old_start
        } else {
            hunk.old_start.saturating_sub(1)
        };

        while cursor < start_idx && cursor < before_lines.len() {
            out_lines.push(before_lines[cursor].to_string());
            cursor += 1;
        }

        if start_idx + hunk.old_lines >= before_lines.len() {
            touched_final_line = true;
            final_line_decision = decision;
        }

        for line in &hunk.lines {
            let Some(first) = line.chars().next() else {
                continue;
            };
            let body = &line[first.len_utf8()..];
            match decision {
                HunkDecision::Reject => {
                    if first == ' ' || first == '-' {
                        out_lines.push(body.to_string());
                    }
                }
                HunkDecision::Accept => {
                    if first == ' ' || first == '+' {
                        out_lines.push(body.to_string());
                    }
                }
            }
        }

        cursor = start_idx + hunk.old_lines;
    }

    while cursor < before_lines.len() {
        out_lines.push(before_lines[cursor].to_string());
        cursor += 1;
    }

    if applied_count == hunks.len() && rejected_count == 0 {
        return HunkSelectionResult {
            content: after.to_string(),
            hunks,
            applied_count,
            rejected_count,
        };
    }
    if rejected_count == hunks.len() && applied_count == 0 {
        return HunkSelectionResult {
            content: before.to_string(),
            hunks,
            applied_count,
            rejected_count,
        };
    }

    let trailing_nl = if touched_final_line {
        if final_line_decision == HunkDecision::Accept {
            after_has_nl
        } else {
            before_has_nl
        }
    } else {
        before_has_nl
    };

    let mut result = join_lines_exact(&out_lines, trailing_nl);
    if preserve_crlf {
        result = result.replace('\n', "\r\n");
    }

    HunkSelectionResult {
        content: result,
        hunks,
        applied_count,
        rejected_count,
    }
}

// ============================================================================
// External modification detection & safe single-hunk apply/reject
// ============================================================================

/// Detects whether a workspace file was modified, deleted, or created externally.
pub fn detect_external_modification(
    root: &Path,
    path: &str,
    expected: &ExpectedFileState,
) -> Result<ExternalModificationStatus, ChangesError> {
    if !root.is_absolute() {
        return Err(ChangesError::InvalidInput(
            "Open a valid project folder.".into(),
        ));
    }
    let full = strip_verbatim_prefix(&resolve_safe_path(path, root, false)?);
    let abs_root = strip_verbatim_prefix(root);
    if !is_inside_lexical(&full, &abs_root) {
        return Err(ChangesError::InvalidInput(
            "Path escapes the project workspace.".into(),
        ));
    }

    let meta = match fs::symlink_metadata(&full) {
        Ok(m) => Some(m),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(ChangesError::Io(err)),
    };

    let Some(info) = meta else {
        return if matches!(expected.content, ExpectedContent::Deleted) {
            Ok(ExternalModificationStatus {
                status: ExternalStatusKind::Unchanged,
                current_exists: false,
                current_hash: None,
                current_mtime_ms: None,
                message: None,
            })
        } else {
            Ok(ExternalModificationStatus {
                status: ExternalStatusKind::Deleted,
                current_exists: false,
                current_hash: None,
                current_mtime_ms: None,
                message: Some("File was deleted externally.".into()),
            })
        };
    };

    let mtime_ms = metadata_mtime_ms(&info);
    if info.file_type().is_symlink() || !info.is_file() {
        return Ok(ExternalModificationStatus {
            status: ExternalStatusKind::Conflict,
            current_exists: true,
            current_hash: None,
            current_mtime_ms: Some(mtime_ms),
            message: Some("Path is no longer a regular file.".into()),
        });
    }

    if matches!(expected.content, ExpectedContent::Deleted) {
        return Ok(ExternalModificationStatus {
            status: ExternalStatusKind::Created,
            current_exists: true,
            current_hash: None,
            current_mtime_ms: Some(mtime_ms),
            message: Some("File was created externally.".into()),
        });
    }

    let bytes = fs::read(&full)?;
    let current_hash = hash_bytes(&bytes);
    let expected_hash = expected.hash.clone().or_else(|| match &expected.content {
        ExpectedContent::Text(s) => Some(hash_bytes(s.as_bytes())),
        _ => None,
    });

    if let Some(exp) = expected_hash {
        if current_hash != exp {
            return Ok(ExternalModificationStatus {
                status: ExternalStatusKind::Modified,
                current_exists: true,
                current_hash: Some(current_hash),
                current_mtime_ms: Some(mtime_ms),
                message: Some("File was modified externally.".into()),
            });
        }
    }

    if let Some(exp_mtime) = expected.mtime_ms {
        if (mtime_ms - exp_mtime).abs() > 1.0 {
            return Ok(ExternalModificationStatus {
                status: ExternalStatusKind::Modified,
                current_exists: true,
                current_hash: Some(current_hash),
                current_mtime_ms: Some(mtime_ms),
                message: Some("File timestamp changed externally.".into()),
            });
        }
    }

    Ok(ExternalModificationStatus {
        status: ExternalStatusKind::Unchanged,
        current_exists: true,
        current_hash: Some(current_hash),
        current_mtime_ms: Some(mtime_ms),
        message: None,
    })
}

fn write_atomic_checked(
    full: &Path,
    bytes: &[u8],
    expected_hash: Option<&str>,
    mode: Option<u32>,
) -> Result<(), ChangesError> {
    let parent = full.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = CHECKPOINT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".{}.locode-{}-{}-{}.tmp",
        full.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id(),
        nonce,
        seq
    ));

    let res = (|| -> Result<(), ChangesError> {
        let mut tmp = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        tmp.write_all(bytes)?;
        tmp.sync_all()?;
        drop(tmp);
        #[cfg(unix)]
        if let Some(m) = mode {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(m));
        }
        #[cfg(not(unix))]
        let _ = mode;
        if let Some(expected) = expected_hash {
            let latest_hash = hash_bytes(&fs::read(full)?);
            if latest_hash != expected {
                return Err(ChangesError::Conflict(
                    "File changed externally during hunk update.".into(),
                ));
            }
        }
        fs::rename(&tmp_path, full)?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

/// Accepts or rejects a single hunk on disk safely, refusing to clobber external edits.
pub fn accept_or_reject_hunk(
    root: &Path,
    path: &str,
    hunk_id: &str,
    decision: HunkDecision,
    context: &HunkApplyContext,
) -> Result<HunkActionResult, ChangesError> {
    if !root.is_absolute() {
        return Err(ChangesError::InvalidInput(
            "Open a valid project folder.".into(),
        ));
    }
    if is_sensitive_file(path) {
        return Err(ChangesError::InvalidInput(
            "Cannot modify sensitive files via hunk controls.".into(),
        ));
    }
    let full = strip_verbatim_prefix(&resolve_safe_path(path, root, false)?);
    let abs_root = strip_verbatim_prefix(root);
    if !is_inside_lexical(&full, &abs_root) {
        return Err(ChangesError::InvalidInput(
            "Path escapes the project workspace.".into(),
        ));
    }

    // Pure creation (before is None) or deletion (after is None)
    if context.before.is_none() || context.after.is_none() {
        let target = if decision == HunkDecision::Accept {
            context.after.as_deref()
        } else {
            context.before.as_deref()
        };
        let expected_content = match if decision == HunkDecision::Reject {
            context.after.as_ref()
        } else {
            context.before.as_ref()
        } {
            None => ExpectedContent::Deleted,
            Some(s) => ExpectedContent::Text(s.clone()),
        };
        let current_check = detect_external_modification(
            root,
            path,
            &ExpectedFileState {
                content: expected_content,
                hash: context.expected_current_hash.clone(),
                mtime_ms: None,
            },
        )?;
        if current_check.status != ExternalStatusKind::Unchanged {
            return Err(ChangesError::Conflict(
                "File changed externally. Newer work has been kept.".into(),
            ));
        }
        let Some(target_text) = target else {
            match fs::remove_file(&full) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(ChangesError::Io(err)),
            }
            return Ok(HunkActionResult {
                path: path.to_string(),
                decision,
                hunk_id: hunk_id.to_string(),
                content: None,
                hash: None,
            });
        };
        write_atomic_checked(&full, target_text.as_bytes(), None, None)?;
        return Ok(HunkActionResult {
            path: path.to_string(),
            decision,
            hunk_id: hunk_id.to_string(),
            content: Some(target_text.to_string()),
            hash: Some(hash_bytes(target_text.as_bytes())),
        });
    }

    let before = context.before.as_deref().unwrap_or("");
    let after = context.after.as_deref().unwrap_or("");

    let expected_state = context.expected_current_hash.clone().unwrap_or_else(|| {
        let base = if decision == HunkDecision::Reject {
            after
        } else {
            before
        };
        hash_bytes(base.as_bytes())
    });

    let ext_check = detect_external_modification(
        root,
        path,
        &ExpectedFileState {
            content: ExpectedContent::Unset,
            hash: Some(expected_state.clone()),
            mtime_ms: None,
        },
    )?;
    if ext_check.status != ExternalStatusKind::Unchanged {
        return Err(ChangesError::Conflict(
            "File changed externally. Your newer work has been kept.".into(),
        ));
    }

    let mut map = BTreeMap::new();
    map.insert(hunk_id.to_string(), decision);
    let default_dec = if decision == HunkDecision::Reject {
        HunkDecision::Accept
    } else {
        HunkDecision::Reject
    };
    let selection = apply_hunk_selection(before, after, &HunkDecisions::Map(map), default_dec);
    let found = selection
        .hunks
        .iter()
        .any(|h| h.id == hunk_id || h.index.to_string() == hunk_id);
    if !found {
        return Err(ChangesError::NotFound(format!(
            "Hunk \"{hunk_id}\" was not found in this diff."
        )));
    }

    let info = fs::symlink_metadata(&full)?;
    if !info.is_file() || info.file_type().is_symlink() || is_hard_linked(&info) {
        return Err(ChangesError::InvalidInput(
            "Refusing to overwrite a symlink or hard-linked file.".into(),
        ));
    }
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt;
        Some(info.permissions().mode())
    };
    #[cfg(not(unix))]
    let mode: Option<u32> = None;

    let buf = selection.content.as_bytes();
    write_atomic_checked(&full, buf, Some(&expected_state), mode)?;

    Ok(HunkActionResult {
        path: path.to_string(),
        decision,
        hunk_id: hunk_id.to_string(),
        content: Some(selection.content.clone()),
        hash: Some(hash_bytes(buf)),
    })
}

// ============================================================================
// Task grouping & checkpoints
// ============================================================================

/// Groups change records by conversation/task ID with aggregate diff stats, newest first.
pub fn group_changes_by_task(records: &[ChangeRecord]) -> Vec<TaskChangeGroup> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, TaskChangeGroup> = HashMap::new();

    for rec in records {
        let key = rec
            .task_id
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| rec.chat_id.clone().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "ungrouped".to_string());

        if !groups.contains_key(&key) {
            order.push(key.clone());
            groups.insert(
                key.clone(),
                TaskChangeGroup {
                    task_id: key.clone(),
                    chat_id: rec.chat_id.clone(),
                    changes: Vec::new(),
                    file_count: 0,
                    added: 0,
                    removed: 0,
                    created: 0,
                    deleted: 0,
                    renamed: 0,
                    started_at: rec.created_at,
                    updated_at: rec.created_at,
                },
            );
        }

        if let Some(group) = groups.get_mut(&key) {
            group.changes.push(rec.clone());
            if let Some(ref patch) = rec.patch {
                group.added += patch.added;
                group.removed += patch.removed;
            }
            let is_create = rec.kind == Some(ChangeKind::Create)
                || rec.snapshot.as_ref().is_some_and(|s| s.before.is_none());
            if is_create {
                group.created += 1;
            }
            if rec.kind == Some(ChangeKind::Delete) {
                group.deleted += 1;
            }
            if rec.kind == Some(ChangeKind::Rename) {
                group.renamed += 1;
            }
            if let Some(ts) = rec.created_at {
                group.started_at = Some(group.started_at.map_or(ts, |cur| cur.min(ts)));
                group.updated_at = Some(group.updated_at.map_or(ts, |cur| cur.max(ts)));
            }
        }
    }

    let mut result: Vec<TaskChangeGroup> = order
        .into_iter()
        .filter_map(|k| groups.remove(&k))
        .collect();
    for g in &mut result {
        let unique: HashSet<String> = g
            .changes
            .iter()
            .map(|c| c.name.replace('\\', "/"))
            .collect();
        g.file_count = unique.len();
    }
    result.sort_by(|a, b| {
        b.updated_at
            .unwrap_or(0.0)
            .partial_cmp(&a.updated_at.unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    result
}

fn is_valid_uuid(id: &str) -> bool {
    UUID_RE.is_match(id)
}

fn generate_uuid_v4() -> String {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = CHECKPOINT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let seed = format!("cp:{pid}:{nonce}:{seq}");
    let digest = crate::util::sha256(seed.as_bytes());
    let mut b = [0u8; 16];
    b.copy_from_slice(&digest[..16]);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

fn checkpoint_file(data_dir: &Path, id: &str) -> Result<PathBuf, ChangesError> {
    if !is_valid_uuid(id) {
        return Err(ChangesError::InvalidInput("Invalid checkpoint ID.".into()));
    }
    Ok(data_dir.join("checkpoints").join(format!("{id}.json")))
}

/// Saves a task checkpoint referencing snapshots for all matching workspace files.
pub fn save_task_checkpoint(
    data_dir: &Path,
    root: &Path,
    task_id: &str,
    snapshots: &[Snapshot],
    chat_id: Option<&str>,
    label: Option<&str>,
) -> Result<TaskCheckpoint, ChangesError> {
    if task_id.is_empty() {
        return Err(ChangesError::InvalidInput("Task ID is required.".into()));
    }
    let mut snapshot_ids = Vec::new();
    let mut files = Vec::new();
    let mut seen_files = HashSet::new();

    for snap in snapshots {
        if !roots_match(Path::new(&snap.root), root) {
            continue;
        }
        let enriched = Snapshot {
            root: snap.root.clone(),
            name: snap.name.clone(),
            before: snap.before.clone(),
            after: snap.after.clone(),
            task_id: Some(task_id.to_string()),
            chat_id: chat_id
                .map(|s| s.to_string())
                .or_else(|| snap.chat_id.clone()),
            created_at: Some(snap.created_at.unwrap_or_else(now_ms)),
        };
        if let Some(id) = save_snapshot(data_dir, &enriched)
            .map_err(|e| ChangesError::Workspace(e.to_string()))?
        {
            snapshot_ids.push(id);
            let norm = snap.name.replace('\\', "/");
            if seen_files.insert(norm.clone()) {
                files.push(norm);
            }
        }
    }

    let checkpoint = TaskCheckpoint {
        id: generate_uuid_v4(),
        root: strip_verbatim_prefix(root).to_string_lossy().to_string(),
        task_id: task_id.to_string(),
        chat_id: chat_id.map(|s| s.to_string()),
        label: label.map(|s| s.to_string()),
        created_at: now_ms(),
        snapshot_ids,
        files,
    };

    let json = serde_json::to_vec_pretty(&checkpoint)
        .map_err(|err| ChangesError::Json(format!("Failed to serialize checkpoint: {err}")))?;
    write_file_atomic(&checkpoint_file(data_dir, &checkpoint.id)?, &json, true)?;
    Ok(checkpoint)
}

/// Lists persisted task checkpoints filtered by optional `root` and `task_id`, newest first.
pub fn list_task_checkpoints(
    data_dir: &Path,
    root: Option<&Path>,
    task_id: Option<&str>,
) -> Vec<TaskCheckpoint> {
    let dir = data_dir.join("checkpoints");
    let Ok(read_dir) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut results = Vec::new();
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
        let Ok(raw) = fs::read_to_string(dir.join(name)) else {
            continue;
        };
        let Ok(cp) = serde_json::from_str::<TaskCheckpoint>(&raw) else {
            continue;
        };
        if let Some(r) = root {
            if !roots_match(Path::new(&cp.root), r) {
                continue;
            }
        }
        if let Some(tid) = task_id {
            if cp.task_id != tid {
                continue;
            }
        }
        results.push(cp);
    }
    results.sort_by(|a, b| {
        b.created_at
            .partial_cmp(&a.created_at)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    results
}

/// Restores all snapshots in a checkpoint in undo (`redo = false`) or redo (`redo = true`) order.
pub fn restore_task_checkpoint(
    data_dir: &Path,
    root: &Path,
    checkpoint_id: &str,
    redo: bool,
    skip_conflicts: bool,
) -> Result<CheckpointRestoreResult, ChangesError> {
    let raw = fs::read_to_string(checkpoint_file(data_dir, checkpoint_id)?)?;
    let cp: TaskCheckpoint = serde_json::from_str(&raw)
        .map_err(|err| ChangesError::Json(format!("Malformed checkpoint: {err}")))?;
    if !roots_match(Path::new(&cp.root), root) {
        return Err(ChangesError::InvalidInput(
            "Checkpoint belongs to a different project.".into(),
        ));
    }

    let ordered: Vec<&String> = if redo {
        cp.snapshot_ids.iter().collect()
    } else {
        cp.snapshot_ids.iter().rev().collect()
    };

    let mut restored = Vec::new();
    let mut skipped = Vec::new();
    let mut conflicts = Vec::new();

    for snapshot_id in ordered {
        match restore_snapshot(data_dir, root, snapshot_id, redo) {
            Ok(file) => restored.push(file.replace('\\', "/")),
            Err(err) => {
                let reason = err.to_string();
                if reason.to_ascii_lowercase().contains("changed") {
                    conflicts.push(RestoreConflict {
                        path: snapshot_id.clone(),
                        reason,
                    });
                    if !skip_conflicts {
                        break;
                    }
                } else {
                    skipped.push(snapshot_id.clone());
                }
            }
        }
    }

    Ok(CheckpointRestoreResult {
        checkpoint_id: cp.id,
        task_id: cp.task_id,
        restored,
        skipped,
        conflicts,
    })
}

/// Delegates to [`crate::desktop_store::workspace::prune_snapshots`] for retention policy parity.
pub fn prune_snapshots_policy(
    data_dir: &Path,
    policy: &PrunePolicy,
) -> Result<PruneResult, ChangesError> {
    prune_snapshots(data_dir, policy).map_err(|e| ChangesError::Workspace(e.to_string()))
}

/// Computes preview patches for `write_file`, `edit_file`, and `multi_edit_file` arguments.
pub fn preview_files(
    cwd: &Path,
    tool: &str,
    args: &PreviewArgs,
) -> Result<Vec<PreviewFileChange>, ChangesError> {
    let mut order: Vec<String> = Vec::new();
    let mut grouped: HashMap<String, Vec<FileEditSpec>> = HashMap::new();

    let mut add = |path: Option<&str>, edits: Vec<FileEditSpec>| {
        let Some(p) = path.filter(|s| !s.is_empty()) else {
            return;
        };
        if !grouped.contains_key(p) {
            order.push(p.to_string());
        }
        grouped.entry(p.to_string()).or_default().extend(edits);
    };

    if tool == "multi_edit_file" {
        for file in &args.files {
            add(Some(&file.path), file.edits.clone());
        }
        for edit in &args.edits {
            add(
                edit.path.as_deref().or(args.path.as_deref()),
                vec![edit.clone()],
            );
        }
    } else if tool == "edit_file" || tool == "write_file" {
        add(
            args.path.as_deref(),
            vec![FileEditSpec {
                path: args.path.clone(),
                target_content: args.target_content.clone().unwrap_or_default(),
                replacement_content: args.replacement_content.clone().unwrap_or_default(),
            }],
        );
    }

    let mut result = Vec::new();
    let abs_cwd = strip_verbatim_prefix(cwd);
    for path in order {
        let edits = grouped.remove(&path).unwrap_or_default();
        let full = strip_verbatim_prefix(&resolve_safe_path(&path, cwd, false)?);
        let name = full
            .strip_prefix(&abs_cwd)
            .ok()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|| path.replace('\\', "/"));
        if is_sensitive_file(&name) {
            continue;
        }

        let mut before = String::new();
        let mut created = false;
        match fs::metadata(&full) {
            Ok(meta) => {
                if meta.len() > MAX_PREVIEW_BYTES {
                    continue;
                }
                let Ok(bytes) = fs::read(&full) else {
                    continue;
                };
                if bytes.contains(&0) {
                    continue;
                }
                let Ok(text) = String::from_utf8(bytes) else {
                    continue;
                };
                before = text;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound && tool == "write_file" => {
                created = true;
            }
            Err(_) => continue,
        }

        let after = if tool == "write_file" {
            let Some(ref content) = args.content else {
                continue;
            };
            content.clone()
        } else {
            let mut cur = before.clone();
            let mut failed = false;
            for edit in &edits {
                let change = MultiStrategyEditEngine::apply(
                    &cur,
                    &edit.target_content,
                    &edit.replacement_content,
                    &path,
                );
                if !change.success {
                    failed = true;
                    break;
                }
                cur = change.content;
            }
            if failed {
                before.clone()
            } else {
                cur
            }
        };

        if after == before {
            continue;
        }

        let patch = changes(&before.replace("\r\n", "\n"), &after.replace("\r\n", "\n"));
        if let Some(p) = patch {
            if !p.rows.is_empty() {
                let final_text = if tool != "write_file" && before.contains("\r\n") {
                    after.replace("\r\n", "\n").replace('\n', "\r\n")
                } else {
                    after
                };
                result.push(PreviewFileChange {
                    name: name.clone(),
                    patch: p,
                    snapshot: Snapshot {
                        root: cwd.to_string_lossy().to_string(),
                        name,
                        before: if created { None } else { Some(before) },
                        after: final_text,
                        task_id: None,
                        chat_id: None,
                        created_at: None,
                    },
                });
            }
        }
    }

    Ok(result)
}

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
            let seq = CHECKPOINT_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "locode-changes-test-{label}-{}-{nonce}-{seq}",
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
    fn parse_unified_hunks_and_apply_selection_satisfy_exact_invariants() {
        let before_lines: Vec<String> = (1..=40).map(|i| format!("line {i}")).collect();
        let mut after_lines = before_lines.clone();
        after_lines[1] = "line 2 UPDATED".into();
        after_lines[35] = "line 36 UPDATED".into();
        let before = format!("{}\n", before_lines.join("\n"));
        let after = format!("{}\n", after_lines.join("\n"));

        let hunks = parse_unified_hunks_pair(&before, &after);
        assert_eq!(hunks.len(), 2);

        assert_eq!(
            apply_hunk_selection(
                &before,
                &after,
                &HunkDecisions::default(),
                HunkDecision::Accept
            )
            .content,
            after
        );
        assert_eq!(
            apply_hunk_selection(
                &before,
                &after,
                &HunkDecisions::default(),
                HunkDecision::Reject
            )
            .content,
            before
        );

        let mut partial_map = BTreeMap::new();
        partial_map.insert(hunks[0].id.clone(), HunkDecision::Accept);
        partial_map.insert(hunks[1].id.clone(), HunkDecision::Reject);
        let partial = apply_hunk_selection(
            &before,
            &after,
            &HunkDecisions::Map(partial_map),
            HunkDecision::Accept,
        );
        assert!(partial.content.contains("line 2 UPDATED"));
        assert!(partial.content.contains("line 36\n"));
        assert!(!partial.content.contains("line 36 UPDATED"));

        // Parsing raw unified diff string
        let mut raw_lines = vec![
            "diff --git a/x.ts b/x.ts".to_string(),
            "--- a/x.ts".to_string(),
            "+++ b/x.ts".to_string(),
            hunks[0].header.clone(),
        ];
        raw_lines.extend(hunks[0].lines.iter().cloned());
        let from_raw = parse_unified_hunks_diff(&raw_lines.join("\n"));
        assert_eq!(from_raw.len(), 1);
        assert_eq!(from_raw[0].file_path.as_deref(), Some("x.ts"));
    }

    #[test]
    fn accept_or_reject_hunk_external_detection_grouping_and_checkpoints() {
        let root_dir = TempDir::new("hunk-root");
        let data_dir = TempDir::new("hunk-data");
        let root = root_dir.path();
        let data = data_dir.path();

        let before_lines: Vec<String> = (1..=30).map(|i| format!("row {i}")).collect();
        let mut after_lines = before_lines.clone();
        after_lines[0] = "row 1 NEW".into();
        after_lines[28] = "row 29 NEW".into();
        let before = format!("{}\r\n", before_lines.join("\r\n"));
        let after = format!("{}\r\n", after_lines.join("\r\n"));
        let target = root.join("multi.txt");
        fs::write(&target, &after).expect("write");

        let hunks = parse_unified_hunks_pair(&before, &after);
        assert_eq!(hunks.len(), 2);

        let rejected = accept_or_reject_hunk(
            root,
            "multi.txt",
            &hunks[1].id,
            HunkDecision::Reject,
            &HunkApplyContext {
                before: Some(before.clone()),
                after: Some(after.clone()),
                expected_current_hash: None,
            },
        )
        .expect("reject hunk");
        let disk = fs::read_to_string(&target).expect("read disk");
        assert_eq!(Some(disk.clone()), rejected.content);
        assert!(disk.contains("row 1 NEW\r\n"));
        assert!(disk.contains("row 29\r\n"));
        assert!(!disk.contains("row 29 NEW"));

        // External modification detection
        assert_eq!(
            detect_external_modification(
                root,
                "multi.txt",
                &ExpectedFileState {
                    content: ExpectedContent::Text(disk.clone()),
                    ..Default::default()
                }
            )
            .expect("ext1")
            .status,
            ExternalStatusKind::Unchanged
        );
        assert_eq!(
            detect_external_modification(
                root,
                "multi.txt",
                &ExpectedFileState {
                    content: ExpectedContent::Text(after.clone()),
                    ..Default::default()
                }
            )
            .expect("ext2")
            .status,
            ExternalStatusKind::Modified
        );
        assert_eq!(
            detect_external_modification(
                root,
                "missing.txt",
                &ExpectedFileState {
                    content: ExpectedContent::Text("x".into()),
                    ..Default::default()
                }
            )
            .expect("ext3")
            .status,
            ExternalStatusKind::Deleted
        );
        assert_eq!(
            detect_external_modification(
                root,
                "multi.txt",
                &ExpectedFileState {
                    content: ExpectedContent::Deleted,
                    ..Default::default()
                }
            )
            .expect("ext4")
            .status,
            ExternalStatusKind::Created
        );

        // Rejecting with stale expected state fails
        let stale = accept_or_reject_hunk(
            root,
            "multi.txt",
            &hunks[0].id,
            HunkDecision::Reject,
            &HunkApplyContext {
                before: Some(before),
                after: Some(after),
                expected_current_hash: None,
            },
        )
        .expect_err("stale must fail");
        assert!(stale.to_string().contains("changed externally"));

        // Task grouping
        let empty_patch = PatchData {
            added: 3,
            removed: 1,
            rows: vec![],
            truncated: false,
            hunks: None,
        };
        let groups = group_changes_by_task(&[
            ChangeRecord {
                change_id: "1".into(),
                name: "a.ts".into(),
                task_id: Some("task-1".into()),
                chat_id: None,
                status: None,
                undone: None,
                created_at: Some(100.0),
                kind: None,
                orig_name: None,
                patch: Some(empty_patch),
                snapshot_id: None,
                snapshot: None,
            },
            ChangeRecord {
                change_id: "2".into(),
                name: "b.ts".into(),
                task_id: Some("task-1".into()),
                chat_id: None,
                status: None,
                undone: None,
                created_at: Some(200.0),
                kind: Some(ChangeKind::Create),
                orig_name: None,
                patch: Some(PatchData {
                    added: 5,
                    removed: 0,
                    rows: vec![],
                    truncated: false,
                    hunks: None,
                }),
                snapshot_id: None,
                snapshot: None,
            },
            ChangeRecord {
                change_id: "3".into(),
                name: "c.ts".into(),
                task_id: None,
                chat_id: Some("chat-9".into()),
                status: None,
                undone: None,
                created_at: Some(300.0),
                kind: None,
                orig_name: None,
                patch: Some(PatchData {
                    added: 1,
                    removed: 1,
                    rows: vec![],
                    truncated: false,
                    hunks: None,
                }),
                snapshot_id: None,
                snapshot: None,
            },
        ]);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].task_id, "chat-9");
        assert_eq!(groups[1].task_id, "task-1");
        assert_eq!(groups[1].file_count, 2);
        assert_eq!(groups[1].added, 8);
        assert_eq!(groups[1].created, 1);

        // Task checkpoints undo & redo
        fs::write(root.join("f1.ts"), "after-1").expect("f1");
        fs::write(root.join("f2.ts"), "after-2").expect("f2");
        let cp = save_task_checkpoint(
            data,
            root,
            "task-cp",
            &[
                Snapshot {
                    root: root.to_string_lossy().to_string(),
                    name: "f1.ts".into(),
                    before: Some("before-1".into()),
                    after: "after-1".into(),
                    task_id: None,
                    chat_id: None,
                    created_at: None,
                },
                Snapshot {
                    root: root.to_string_lossy().to_string(),
                    name: "f2.ts".into(),
                    before: None,
                    after: "after-2".into(),
                    task_id: None,
                    chat_id: None,
                    created_at: None,
                },
            ],
            None,
            Some("step 1"),
        )
        .expect("save cp");
        assert_eq!(
            list_task_checkpoints(data, Some(root), Some("task-cp")).len(),
            1
        );

        let undone = restore_task_checkpoint(data, root, &cp.id, false, false).expect("undo");
        assert!(undone.conflicts.is_empty());
        assert_eq!(undone.restored.len(), 2);
        assert_eq!(
            fs::read_to_string(root.join("f1.ts")).expect("r1"),
            "before-1"
        );
        assert!(!root.join("f2.ts").exists());

        let redone = restore_task_checkpoint(data, root, &cp.id, true, false).expect("redo");
        assert_eq!(redone.restored.len(), 2);
        assert_eq!(
            fs::read_to_string(root.join("f1.ts")).expect("r1b"),
            "after-1"
        );
        assert_eq!(
            fs::read_to_string(root.join("f2.ts")).expect("r2b"),
            "after-2"
        );
    }

    #[test]
    fn preview_files_computes_patch_and_preserves_crlf() {
        let dir = TempDir::new("preview");
        let root = dir.path();
        fs::write(root.join("a.ts"), "const x = 1;\r\nconst y = 2;\r\n").expect("write");

        let previews = preview_files(
            root,
            "edit_file",
            &PreviewArgs {
                path: Some("a.ts".into()),
                target_content: Some("const x = 1;".into()),
                replacement_content: Some("const x = 42;".into()),
                ..Default::default()
            },
        )
        .expect("preview");
        assert_eq!(previews.len(), 1);
        assert_eq!(previews[0].patch.added, 1);
        assert_eq!(previews[0].patch.removed, 1);
        assert!(previews[0].snapshot.after.contains("const x = 42;\r\n"));
    }

    #[test]
    fn pure_creation_and_deletion_hunks_and_sensitive_file_guard() {
        let dir = TempDir::new("create-delete");
        let root = dir.path();

        let created = accept_or_reject_hunk(
            root,
            "new.txt",
            "h0-create",
            HunkDecision::Accept,
            &HunkApplyContext {
                before: None,
                after: Some("hello\n".into()),
                expected_current_hash: None,
            },
        )
        .expect("create hunk");
        assert_eq!(created.content.as_deref(), Some("hello\n"));
        assert_eq!(
            fs::read_to_string(root.join("new.txt")).expect("read"),
            "hello\n"
        );

        let deleted = accept_or_reject_hunk(
            root,
            "new.txt",
            "h0-delete",
            HunkDecision::Accept,
            &HunkApplyContext {
                before: Some("hello\n".into()),
                after: None,
                expected_current_hash: None,
            },
        )
        .expect("delete hunk");
        assert!(deleted.content.is_none());
        assert!(!root.join("new.txt").exists());

        assert!(accept_or_reject_hunk(
            root,
            ".env",
            "h0-env",
            HunkDecision::Accept,
            &HunkApplyContext {
                before: Some("A=1".into()),
                after: Some("A=2".into()),
                expected_current_hash: None,
            },
        )
        .is_err());

        // Pure create must reject when target file already exists externally,
        // even if expected_current_hash is None.
        fs::write(root.join("extern.txt"), "user work\n").expect("write extern");
        assert!(matches!(
            accept_or_reject_hunk(
                root,
                "extern.txt",
                "h0-create-conflict",
                HunkDecision::Accept,
                &HunkApplyContext {
                    before: None,
                    after: Some("agent content\n".into()),
                    expected_current_hash: None,
                },
            ),
            Err(ChangesError::Conflict(_))
        ));
        assert_eq!(
            fs::read_to_string(root.join("extern.txt")).expect("read extern"),
            "user work\n"
        );

        // Pure delete must reject when file was modified externally,
        // even if expected_current_hash is None.
        assert!(matches!(
            accept_or_reject_hunk(
                root,
                "extern.txt",
                "h0-delete-conflict",
                HunkDecision::Accept,
                &HunkApplyContext {
                    before: Some("stale content\n".into()),
                    after: None,
                    expected_current_hash: None,
                },
            ),
            Err(ChangesError::Conflict(_))
        ));
        assert!(root.join("extern.txt").exists());
    }
}

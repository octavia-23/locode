//! Unified diff rendering, colored hunks, and approval prompt formatting (`FP-S57`).
//!
//! Port of `src/ui/diff-viewer.ts`. Executes `git` with explicit argument vectors (no shell interpolation).

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::renderer::{DiffLineKind, InlineDiffLine};
use crate::theme::Theme;

/// Git change status for a file in the workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileDiffStatus {
    Modified,
    Added,
    Deleted,
    Untracked,
    Renamed,
    Copied,
}

/// Per-file diff statistics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileDiffStat {
    pub file: String,
    pub status: FileDiffStatus,
    pub status_raw: String,
    pub insertions: usize,
    pub deletions: usize,
    pub staged: bool,
}

/// Aggregate summary of pending workspace changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceDiffSummary {
    pub files: Vec<FileDiffStat>,
    pub total_insertions: usize,
    pub total_deletions: usize,
    pub is_clean: bool,
}

/// User decision at a file/command approval prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    Approve,
    Deny,
    ApproveAll,
}

/// Parses `git diff --numstat` output into a map of `path -> (insertions, deletions)`.
pub fn parse_numstat(output: &str) -> BTreeMap<String, (usize, usize)> {
    let mut map: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(ins_str) = parts.next() else {
            continue;
        };
        let Some(del_str) = parts.next() else {
            continue;
        };
        let file_name = parts.collect::<Vec<_>>().join(" ");
        if file_name.is_empty() {
            continue;
        }
        let ins = if ins_str == "-" {
            0
        } else {
            ins_str.parse::<usize>().unwrap_or(0)
        };
        let del = if del_str == "-" {
            0
        } else {
            del_str.parse::<usize>().unwrap_or(0)
        };
        let entry = map.entry(file_name).or_insert((0, 0));
        entry.0 += ins;
        entry.1 += del;
    }
    map
}

/// Parses `git status --porcelain` output together with numstat counts into a [`WorkspaceDiffSummary`].
pub fn parse_porcelain_status(
    status_output: &str,
    numstat: &BTreeMap<String, (usize, usize)>,
    untracked_line_count: impl Fn(&str) -> usize,
) -> WorkspaceDiffSummary {
    if status_output.trim().is_empty() {
        return WorkspaceDiffSummary {
            files: Vec::new(),
            total_insertions: 0,
            total_deletions: 0,
            is_clean: true,
        };
    }

    let mut files = Vec::new();
    let mut total_insertions = 0usize;
    let mut total_deletions = 0usize;

    for raw_line in status_output.lines() {
        let line = raw_line.trim_end();
        if line.len() < 4 {
            continue;
        }
        let status_x = line.chars().next().unwrap_or(' ');
        let status_y = line.chars().nth(1).unwrap_or(' ');
        let status_raw = format!("{status_x}{status_y}").trim().to_string();
        let rest = line[3..].trim();
        let file_path = rest
            .split(" -> ")
            .nth(1)
            .unwrap_or(rest)
            .trim_matches('"')
            .to_string();

        let staged = status_x != ' ' && status_x != '?' && status_x != '!';
        let status = if status_raw == "??" {
            FileDiffStatus::Untracked
        } else if status_x == 'A' || status_y == 'A' {
            FileDiffStatus::Added
        } else if status_x == 'D' || status_y == 'D' {
            FileDiffStatus::Deleted
        } else if status_x == 'R' || status_y == 'R' {
            FileDiffStatus::Renamed
        } else if status_x == 'C' || status_y == 'C' {
            FileDiffStatus::Copied
        } else {
            FileDiffStatus::Modified
        };

        let (mut ins, del) = numstat.get(&file_path).copied().unwrap_or((0, 0));
        if status == FileDiffStatus::Untracked {
            ins = untracked_line_count(&file_path);
        }

        total_insertions += ins;
        total_deletions += del;

        files.push(FileDiffStat {
            file: file_path,
            status,
            status_raw,
            insertions: ins,
            deletions: del,
            staged,
        });
    }

    WorkspaceDiffSummary {
        is_clean: files.is_empty(),
        files,
        total_insertions,
        total_deletions,
    }
}

/// Inspects pending workspace modifications via `git status --porcelain` and `git diff --numstat`.
pub fn get_workspace_diff_stats(cwd: &Path) -> WorkspaceDiffSummary {
    let status_out = run_git(cwd, &["status", "--porcelain"]).unwrap_or_default();
    if status_out.trim().is_empty() {
        return WorkspaceDiffSummary {
            files: Vec::new(),
            total_insertions: 0,
            total_deletions: 0,
            is_clean: true,
        };
    }

    let mut numstat = parse_numstat(&run_git(cwd, &["diff", "--numstat"]).unwrap_or_default());
    let staged_stat =
        parse_numstat(&run_git(cwd, &["diff", "--cached", "--numstat"]).unwrap_or_default());
    for (k, (ins, del)) in staged_stat {
        let entry = numstat.entry(k).or_insert((0, 0));
        entry.0 += ins;
        entry.1 += del;
    }

    parse_porcelain_status(&status_out, &numstat, |rel| {
        std::fs::read_to_string(cwd.join(rel))
            .map(|content| content.lines().count())
            .unwrap_or(0)
    })
}

/// Renders a compact visual summary of modified workspace files.
pub fn render_diff_summary(summary: &WorkspaceDiffSummary, theme: &Theme) -> String {
    if summary.is_clean || summary.files.is_empty() {
        return format!(
            "  {}\n",
            theme.muted("workspace is clean (0 pending modifications)")
        );
    }

    let mut lines = Vec::new();
    lines.push(format!(
        "\n  {} {} {}\n",
        theme.diamond(),
        theme.strong("Pending Workspace Changes"),
        theme.dim(&format!("({} files)", summary.files.len()))
    ));

    let max_file_len = summary
        .files
        .iter()
        .map(|f| f.file.chars().count())
        .max()
        .unwrap_or(1)
        .min(50);

    for f in &summary.files {
        let badge = match f.status {
            FileDiffStatus::Added => theme.green("+  "),
            FileDiffStatus::Deleted => theme.red("-  "),
            FileDiffStatus::Untracked => theme.magenta("?  "),
            FileDiffStatus::Renamed => theme.blue("R  "),
            FileDiffStatus::Copied => theme.cyan("C  "),
            FileDiffStatus::Modified => theme.yellow("M  "),
        };

        let char_len = f.file.chars().count();
        let display_file = if char_len > max_file_len {
            let tail: String = f
                .file
                .chars()
                .skip(char_len.saturating_sub(max_file_len.saturating_sub(3)))
                .collect();
            format!("...{tail}")
        } else {
            format!("{:<max_file_len$}", f.file)
        };

        let ins_str = if f.insertions > 0 {
            theme.green(&format!("{:>6}", format!("+{}", f.insertions)))
        } else {
            theme.gray(&format!("{:>6}", "0"))
        };
        let del_str = if f.deletions > 0 {
            theme.red(&format!("{:>6}", format!("-{}", f.deletions)))
        } else {
            theme.gray(&format!("{:>6}", "0"))
        };
        let staged_str = if f.staged {
            theme.cyan(" [staged]")
        } else {
            String::new()
        };

        lines.push(format!(
            "    {badge} {}  {ins_str} {del_str}{staged_str}",
            theme.secondary(&display_file)
        ));
    }

    lines.push(format!(
        "\n    {} {} {}{}{}{}{}\n",
        theme.muted("total:"),
        theme.accent(&format!("{} changed", summary.files.len())),
        theme.dim("("),
        theme.green(&format!("+{}", summary.total_insertions)),
        theme.dim(", "),
        theme.red(&format!("-{}", summary.total_deletions)),
        theme.dim(")")
    ));

    lines.join("\n")
}

/// Retrieves the raw unified diff for an optional target file or the entire workspace.
pub fn get_file_diff(cwd: &Path, target_file: Option<&str>) -> Result<String, String> {
    if let Some(file) = target_file.map(str::trim).filter(|s| !s.is_empty()) {
        let status = run_git(cwd, &["status", "--porcelain", "--", file]).unwrap_or_default();
        if status.trim_start().starts_with("??") {
            let content = std::fs::read_to_string(cwd.join(file))
                .map_err(|e| format!("Error reading untracked file {file}: {e}"))?;
            let content_lines: Vec<&str> = content.lines().collect();
            let mut out = vec![
                format!("diff --git a/{file} b/{file}"),
                "new file mode 100644".to_string(),
                "--- /dev/null".to_string(),
                format!("+++ b/{file}"),
                format!("@@ -0,0 +1,{} @@", content_lines.len()),
            ];
            for l in content_lines {
                out.push(format!("+{l}"));
            }
            return Ok(out.join("\n"));
        }

        let staged = run_git(cwd, &["diff", "--cached", "--", file]).unwrap_or_default();
        let unstaged = run_git(cwd, &["diff", "--", file]).unwrap_or_default();
        let parts: Vec<&str> = [staged.trim(), unstaged.trim()]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        return Ok(parts.join("\n\n"));
    }

    let staged = run_git(cwd, &["diff", "--cached"]).unwrap_or_default();
    let unstaged = run_git(cwd, &["diff"]).unwrap_or_default();
    let parts: Vec<&str> = [staged.trim(), unstaged.trim()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    Ok(parts.join("\n\n"))
}

/// Colorizes a raw unified diff with truncation notice when exceeding `max_lines`.
pub fn colorize_diff(raw_diff: &str, max_lines: usize, theme: &Theme) -> String {
    if raw_diff.trim().is_empty() {
        return theme.muted("  (no diff content)");
    }

    let lines: Vec<&str> = raw_diff.lines().collect();
    let mut rendered = Vec::new();

    for line in lines.iter().take(max_lines) {
        if line.starts_with("diff --git") {
            rendered.push(format!("\n{}", theme.bold_white(&format!("  {line}"))));
        } else if line.starts_with("index ")
            || line.starts_with("new file ")
            || line.starts_with("deleted file ")
        {
            rendered.push(theme.dim_sgr(&format!("  {line}")));
        } else if line.starts_with("--- ") || line.starts_with("+++ ") {
            rendered.push(theme.dim_cyan(&format!("  {line}")));
        } else if line.starts_with("@@") {
            rendered.push(theme.cyan(&format!("  {line}")));
        } else if line.starts_with('+') {
            rendered.push(theme.green(&format!("  {line}")));
        } else if line.starts_with('-') {
            rendered.push(theme.red(&format!("  {line}")));
        } else {
            rendered.push(theme.gray(&format!("  {line}")));
        }
    }

    if lines.len() > max_lines {
        rendered.push(format!(
            "\n{}\n",
            theme.yellow(&format!(
                "  ... [{} diff lines omitted. Use /diff <file> to view full file diff] ...",
                lines.len() - max_lines
            ))
        ));
    }

    rendered.join("\n")
}

/// Formats a non-interactive diff view for the `/diff` slash command.
pub fn show_diff_tui(
    cwd: &Path,
    target_file: Option<&str>,
    theme: &Theme,
) -> Result<String, String> {
    if let Some(file) = target_file.map(str::trim).filter(|s| !s.is_empty()) {
        let raw_diff = get_file_diff(cwd, Some(file))?;
        return Ok(format!(
            "\n  {} {}\n\n{}\n",
            theme.diamond(),
            theme.strong(&format!("Diff: {file}")),
            colorize_diff(&raw_diff, 300, theme)
        ));
    }

    let summary = get_workspace_diff_stats(cwd);
    let mut out = render_diff_summary(&summary, theme);
    if !summary.is_clean {
        let full_diff = get_file_diff(cwd, None)?;
        if !full_diff.trim().is_empty() {
            out.push('\n');
            out.push_str(&colorize_diff(&full_diff, 300, theme));
            out.push('\n');
        }
    }
    Ok(out)
}

/// Builds a unified diff string between `old_content` and `new_content`.
pub fn render_unified_diff(
    file_path: &str,
    old_content: &str,
    new_content: &str,
    context_lines: usize,
) -> String {
    let diff_lines = compute_simple_diff_lines(old_content, new_content);
    let changed_indices: Vec<usize> = diff_lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.kind != DiffLineKind::Context)
        .map(|(i, _)| i)
        .collect();
    if changed_indices.is_empty() {
        return String::new();
    }

    let first = changed_indices[0].saturating_sub(context_lines);
    let last =
        (changed_indices[changed_indices.len() - 1] + context_lines + 1).min(diff_lines.len());
    let slice = &diff_lines[first..last];

    let old_count = slice.iter().filter(|l| l.kind != DiffLineKind::Add).count();
    let new_count = slice.iter().filter(|l| l.kind != DiffLineKind::Del).count();
    let old_start = first + 1;
    let new_start = first + 1;

    let mut out = vec![
        format!("--- a/{file_path}"),
        format!("+++ b/{file_path}"),
        format!("@@ -{old_start},{old_count} +{new_start},{new_count} @@"),
    ];

    for l in slice {
        match l.kind {
            DiffLineKind::Context => out.push(format!(" {}", l.text)),
            DiffLineKind::Del => out.push(format!("-{}", l.text)),
            DiffLineKind::Add => out.push(format!("+{}", l.text)),
        }
    }
    out.join("\n")
}

/// Computes a prefix/suffix-trimmed line diff with LCS fallback for small windows.
pub fn compute_simple_diff_lines(old_content: &str, new_content: &str) -> Vec<InlineDiffLine> {
    let old_lines: Vec<&str> = old_content.lines().collect();
    let new_lines: Vec<&str> = new_content.lines().collect();

    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < old_lines.len().saturating_sub(prefix)
        && suffix < new_lines.len().saturating_sub(prefix)
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mut out = Vec::new();
    for (i, line) in old_lines.iter().take(prefix).enumerate() {
        out.push(InlineDiffLine {
            line_no: i + 1,
            kind: DiffLineKind::Context,
            text: (*line).to_string(),
        });
    }

    let old_mid_end = old_lines.len().saturating_sub(suffix);
    let new_mid_end = new_lines.len().saturating_sub(suffix);
    let old_mid = &old_lines[prefix..old_mid_end];
    let new_mid = &new_lines[prefix..new_mid_end];

    if old_mid.len().saturating_mul(new_mid.len()) <= 40_000 {
        let m = old_mid.len();
        let n = new_mid.len();
        let mut dp = vec![vec![0usize; n + 1]; m + 1];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i][j] = if old_mid[i] == new_mid[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let (mut i, mut j) = (0usize, 0usize);
        while i < m && j < n {
            if old_mid[i] == new_mid[j] {
                out.push(InlineDiffLine {
                    line_no: prefix + j + 1,
                    kind: DiffLineKind::Context,
                    text: new_mid[j].to_string(),
                });
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                out.push(InlineDiffLine {
                    line_no: prefix + i + 1,
                    kind: DiffLineKind::Del,
                    text: old_mid[i].to_string(),
                });
                i += 1;
            } else {
                out.push(InlineDiffLine {
                    line_no: prefix + j + 1,
                    kind: DiffLineKind::Add,
                    text: new_mid[j].to_string(),
                });
                j += 1;
            }
        }
        while i < m {
            out.push(InlineDiffLine {
                line_no: prefix + i + 1,
                kind: DiffLineKind::Del,
                text: old_mid[i].to_string(),
            });
            i += 1;
        }
        while j < n {
            out.push(InlineDiffLine {
                line_no: prefix + j + 1,
                kind: DiffLineKind::Add,
                text: new_mid[j].to_string(),
            });
            j += 1;
        }
    } else {
        for (i, line) in old_mid.iter().enumerate() {
            out.push(InlineDiffLine {
                line_no: prefix + i + 1,
                kind: DiffLineKind::Del,
                text: (*line).to_string(),
            });
        }
        for (j, line) in new_mid.iter().enumerate() {
            out.push(InlineDiffLine {
                line_no: prefix + j + 1,
                kind: DiffLineKind::Add,
                text: (*line).to_string(),
            });
        }
    }

    for (k, line) in new_lines[new_mid_end..].iter().enumerate() {
        out.push(InlineDiffLine {
            line_no: new_mid_end + k + 1,
            kind: DiffLineKind::Context,
            text: (*line).to_string(),
        });
    }

    out
}

/// Formats an approval prompt with an optional colorized diff preview.
pub fn format_approval_prompt(
    action: &str,
    target: &str,
    preview_diff: Option<&str>,
    theme: &Theme,
) -> String {
    let mut lines = vec![format!(
        "\n  {} {} {}",
        theme.alert(),
        theme.strong(&format!("Approve {action}?")),
        theme.path(target)
    )];
    if let Some(diff) = preview_diff.filter(|d| !d.trim().is_empty()) {
        lines.push(colorize_diff(diff, 40, theme));
    }
    lines.push(format!(
        "  {} {}",
        theme.prompt_glyph(),
        theme.muted("[y]es / [n]o / [a]llows all this session: ")
    ));
    lines.join("\n")
}

/// Parses a user's approval prompt response.
pub fn parse_approval_response(input: &str) -> Option<ApprovalDecision> {
    match input.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => Some(ApprovalDecision::Approve),
        "n" | "no" => Some(ApprovalDecision::Deny),
        "a" | "all" | "always" => Some(ApprovalDecision::ApproveAll),
        _ => None,
    }
}

fn run_git(cwd: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{strip_ansi, PALETTES};

    #[test]
    fn colorize_diff_formats_headers_and_hunks() {
        let sample = [
            "diff --git a/src/agent.ts b/src/agent.ts",
            "index 1234567..89abcdef 100644",
            "--- a/src/agent.ts",
            "+++ b/src/agent.ts",
            "@@ -10,3 +10,4 @@",
            " const a = 1;",
            "-const b = 2;",
            "+const b = 3;",
            "+const c = 4;",
        ]
        .join("\n");

        let theme = Theme::with_options(&PALETTES[0], true);
        let colored = colorize_diff(&sample, 300, &theme);
        assert!(colored.contains("\x1b[32m")); // green add
        assert!(colored.contains("\x1b[31m")); // red del
        assert!(colored.contains("\x1b[36m")); // cyan hunk
        let plain = strip_ansi(&colored);
        assert!(plain.contains("diff --git"));
        assert!(plain.contains("const b = 3;"));
        assert!(plain.contains("const b = 2;"));
    }

    #[test]
    fn colorize_diff_truncates_large_diffs() {
        let mut lines = vec!["diff --git a/big.txt b/big.txt".to_string()];
        for i in 0..500 {
            lines.push(format!("+line {i}"));
        }
        let rendered = colorize_diff(&lines.join("\n"), 50, &Theme::plain());
        assert!(rendered.contains("diff lines omitted"));
    }

    #[test]
    fn render_diff_summary_handles_changes_and_clean() {
        let summary = WorkspaceDiffSummary {
            files: vec![
                FileDiffStat {
                    file: "src/agent/loop.ts".to_string(),
                    status: FileDiffStatus::Modified,
                    status_raw: "M".to_string(),
                    insertions: 15,
                    deletions: 3,
                    staged: false,
                },
                FileDiffStat {
                    file: "src/ui/diff.ts".to_string(),
                    status: FileDiffStatus::Added,
                    status_raw: "A".to_string(),
                    insertions: 120,
                    deletions: 0,
                    staged: true,
                },
                FileDiffStat {
                    file: "temp.txt".to_string(),
                    status: FileDiffStatus::Untracked,
                    status_raw: "??".to_string(),
                    insertions: 5,
                    deletions: 0,
                    staged: false,
                },
            ],
            total_insertions: 140,
            total_deletions: 3,
            is_clean: false,
        };

        let out = render_diff_summary(&summary, &Theme::plain());
        assert!(out.contains("Pending Workspace Changes"));
        assert!(out.contains("src/agent/loop.ts"));
        assert!(out.contains("[staged]"));
        assert!(out.contains("3 changed"));
        assert!(out.contains("+140"));
        assert!(out.contains("-3"));
        assert!(out.contains("(+140, -3)"));

        let clean = WorkspaceDiffSummary {
            files: Vec::new(),
            total_insertions: 0,
            total_deletions: 0,
            is_clean: true,
        };
        assert!(render_diff_summary(&clean, &Theme::plain()).contains("clean"));
    }

    #[test]
    fn parses_numstat_and_porcelain_status() {
        let numstat = parse_numstat("12\t3\tsrc/main.rs\n-\t-\tassets/logo.png\n");
        assert_eq!(numstat.get("src/main.rs"), Some(&(12, 3)));
        assert_eq!(numstat.get("assets/logo.png"), Some(&(0, 0)));

        let status = " M src/main.rs\nA  src/new.rs\n?? notes.txt\nR  old.rs -> renamed.rs\n";
        let summary = parse_porcelain_status(status, &numstat, |_| 7);
        assert_eq!(summary.files.len(), 4);
        assert_eq!(summary.files[0].status, FileDiffStatus::Modified);
        assert_eq!(summary.files[1].status, FileDiffStatus::Added);
        assert!(summary.files[1].staged);
        assert_eq!(summary.files[2].status, FileDiffStatus::Untracked);
        assert_eq!(summary.files[2].insertions, 7);
        assert_eq!(summary.files[3].file, "renamed.rs");
    }

    #[test]
    fn unified_diff_and_approval_prompt_work() {
        let old = "line1\nline2\nline3\n";
        let new = "line1\nline2_changed\nline3\nline4\n";
        let diff = render_unified_diff("demo.rs", old, new, 1);
        assert!(diff.contains("--- a/demo.rs"));
        assert!(diff.contains("+++ b/demo.rs"));
        assert!(diff.contains("-line2"));
        assert!(diff.contains("+line2_changed"));
        assert!(diff.contains("+line4"));

        let prompt = format_approval_prompt("edit_file", "demo.rs", Some(&diff), &Theme::plain());
        assert!(prompt.contains("Approve edit_file?"));
        assert!(prompt.contains("demo.rs"));
        assert!(prompt.contains("[y]es"));

        assert_eq!(
            parse_approval_response("y"),
            Some(ApprovalDecision::Approve)
        );
        assert_eq!(
            parse_approval_response("YES"),
            Some(ApprovalDecision::Approve)
        );
        assert_eq!(parse_approval_response("n"), Some(ApprovalDecision::Deny));
        assert_eq!(
            parse_approval_response("a"),
            Some(ApprovalDecision::ApproveAll)
        );
        assert_eq!(parse_approval_response("maybe"), None);
    }
}

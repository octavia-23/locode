//! Multi-strategy code edit engine with CRLF/BOM preservation and ambiguity refusal.
//!
//! Faithful port of `src/tools/edit-engine.ts` (`FP-S47`).
//!
//! Fallback pipeline:
//! 1. Exact substring search-and-replace (fast path, rejects ambiguous matches).
//! 2. Strip copied line numbers (`   12: `, `45 | `).
//! 3. Whitespace & indentation normalized line-by-line matching with re-indentation.
//! 4. Top/bottom context anchor matching (rejects ambiguous candidate ranges).
//! 5. Pure-Rust unified diff hunk application (`@@ -a,b +c,d @@`).
//! 6. Fuzzy hunk matching (requires high confidence and clear margin; refuses ties).
//! 7. Actionable closest-match diagnostic when all strategies fail.

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::LazyLock;

const UTF8_BOM: char = '\u{feff}';

static LINE_NUMBER_FULL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*\d+\s*[:|]\s*").expect("static regex"));
static LINE_NUMBER_STRIP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*\d+\s*[:|]\s?").expect("static regex"));
static IDENT_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[a-zA-Z0-9_$]+\b").expect("static regex"));
static DIAG_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[a-zA-Z0-9_$]{2,}\b").expect("static regex"));
static HUNK_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@").expect("static regex")
});

/// Strategy that produced a successful edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EditStrategy {
    Exact,
    CleanLineNumbers,
    WhitespaceTrimmed,
    AnchorContext,
    UnifiedDiff,
    FuzzyHunk,
}

impl EditStrategy {
    pub const fn as_str(self) -> &'static str {
        match self {
            EditStrategy::Exact => "exact",
            EditStrategy::CleanLineNumbers => "clean-line-numbers",
            EditStrategy::WhitespaceTrimmed => "whitespace-trimmed",
            EditStrategy::AnchorContext => "anchor-context",
            EditStrategy::UnifiedDiff => "unified-diff",
            EditStrategy::FuzzyHunk => "fuzzy-hunk",
        }
    }
}

/// Best matching line window returned when an edit fails to locate its target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClosestMatch {
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
}

/// Result of attempting to apply an edit to file text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EditResult {
    pub success: bool,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy_used: Option<EditStrategy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closest_match: Option<ClosestMatch>,
}

enum StrategyOutcome {
    NotHandled,
    Applied(String),
    Rejected(String),
}

#[derive(Debug, Clone)]
struct DiffHunk {
    old_start: usize,
    old_lines: Vec<String>,
    new_lines: Vec<String>,
    old_ends_without_newline: bool,
    new_ends_without_newline: bool,
}

/// Multi-strategy edit engine inspired by Aider's fallback pipeline.
pub struct MultiStrategyEditEngine;

impl MultiStrategyEditEngine {
    /// Applies `target_content -> replacement_content` to `file_content`.
    ///
    /// Preserves leading UTF-8 BOM and CRLF line endings when present in `file_content`.
    /// Never silently applies an ambiguous match.
    pub fn apply(
        file_content: &str,
        target_content: &str,
        replacement_content: &str,
        file_path: &str,
    ) -> EditResult {
        if target_content.is_empty() {
            return EditResult {
                success: false,
                content: file_content.to_string(),
                strategy_used: None,
                error: Some(format!(
                    "Target content cannot be empty when editing {file_path}."
                )),
                closest_match: None,
            };
        }

        let has_bom = file_content.starts_with(UTF8_BOM);
        let file_no_bom = file_content.strip_prefix(UTF8_BOM).unwrap_or(file_content);
        let has_crlf = file_no_bom.contains("\r\n");

        let norm_file = normalize_eol(file_no_bom);
        let mut norm_target = normalize_eol(
            target_content
                .strip_prefix(UTF8_BOM)
                .unwrap_or(target_content),
        );
        let mut norm_replacement = normalize_eol(
            replacement_content
                .strip_prefix(UTF8_BOM)
                .unwrap_or(replacement_content),
        );

        let finalize = |edited: String, strategy: EditStrategy| -> EditResult {
            let mut restored = if has_crlf {
                edited.replace('\n', "\r\n")
            } else {
                edited
            };
            if has_bom {
                restored.insert(0, UTF8_BOM);
            }
            EditResult {
                success: true,
                content: restored,
                strategy_used: Some(strategy),
                error: None,
                closest_match: None,
            }
        };

        let reject = |error: String| -> EditResult {
            EditResult {
                success: false,
                content: file_content.to_string(),
                strategy_used: None,
                error: Some(error),
                closest_match: None,
            }
        };

        // Strategy 1: Exact substring replacement
        match Self::try_exact_replace(&norm_file, &norm_target, &norm_replacement, file_path) {
            StrategyOutcome::Applied(content) => return finalize(content, EditStrategy::Exact),
            StrategyOutcome::Rejected(err) => return reject(err),
            StrategyOutcome::NotHandled => {}
        }

        // Strategy 2: Strip copied view_file line numbers ("   12: ", "45 | ")
        let clean_target = Self::strip_line_numbers(&norm_target);
        let clean_replacement = Self::strip_line_numbers(&norm_replacement);
        if clean_target != norm_target || clean_replacement != norm_replacement {
            match Self::try_exact_replace(&norm_file, &clean_target, &clean_replacement, file_path)
            {
                StrategyOutcome::Applied(content) => {
                    return finalize(content, EditStrategy::CleanLineNumbers);
                }
                StrategyOutcome::Rejected(err) => return reject(err),
                StrategyOutcome::NotHandled => {
                    norm_target = clean_target;
                    norm_replacement = clean_replacement;
                }
            }
        }

        // Strategy 3: Whitespace & indentation normalized matching
        match Self::try_whitespace_trimmed_match(
            &norm_file,
            &norm_target,
            &norm_replacement,
            file_path,
        ) {
            StrategyOutcome::Applied(content) => {
                return finalize(content, EditStrategy::WhitespaceTrimmed);
            }
            StrategyOutcome::Rejected(err) => return reject(err),
            StrategyOutcome::NotHandled => {}
        }

        // Strategy 4: Context anchor matching (top/bottom anchors)
        match Self::try_anchor_matching(&norm_file, &norm_target, &norm_replacement, file_path) {
            StrategyOutcome::Applied(content) => {
                return finalize(content, EditStrategy::AnchorContext);
            }
            StrategyOutcome::Rejected(err) => return reject(err),
            StrategyOutcome::NotHandled => {}
        }

        // Strategy 5: Unified diff hunk application
        match Self::try_unified_diff_patch(&norm_file, &norm_target, &norm_replacement, file_path) {
            StrategyOutcome::Applied(content) => {
                return finalize(content, EditStrategy::UnifiedDiff);
            }
            StrategyOutcome::Rejected(err) => return reject(err),
            StrategyOutcome::NotHandled => {}
        }

        // Strategy 6: Fuzzy hunk matching (tolerant to minor local hallucinations)
        match Self::try_fuzzy_hunk_match(&norm_file, &norm_target, &norm_replacement, file_path) {
            StrategyOutcome::Applied(content) => {
                return finalize(content, EditStrategy::FuzzyHunk);
            }
            StrategyOutcome::Rejected(err) => return reject(err),
            StrategyOutcome::NotHandled => {}
        }

        // Strategy 7: Actionable closest-match diagnostic
        let closest = Self::find_closest_match(&norm_file, &norm_target);
        let mut error_msg = format!("Target content not found in {file_path}.");
        if let Some(ref c) = closest {
            error_msg.push_str(&format!(
                "\nClosest matching section in file (lines {}–{}):\n```\n{}\n```\nPlease align your target_content with the exact code snippet shown above.",
                c.start_line, c.end_line, c.content
            ));
        } else {
            error_msg.push_str(
                " Make sure the target text exists in the file (use view_file first to see current contents).",
            );
        }

        EditResult {
            success: false,
            content: file_content.to_string(),
            strategy_used: None,
            error: Some(error_msg),
            closest_match: closest,
        }
    }

    fn try_exact_replace(
        file: &str,
        target: &str,
        replacement: &str,
        file_path: &str,
    ) -> StrategyOutcome {
        if target.is_empty() {
            return StrategyOutcome::NotHandled;
        }
        let Some(first_idx) = file.find(target) else {
            return StrategyOutcome::NotHandled;
        };

        // Check for a second occurrence (including overlapping matches like "aa" in "aaa").
        let next_char_step = file[first_idx..].chars().next().map_or(1, char::len_utf8);
        let search_after = first_idx + next_char_step;
        if search_after <= file.len() && file[search_after..].contains(target) {
            return StrategyOutcome::Rejected(format!(
                "Target content appears multiple times in {file_path}. Please provide a larger, unique block of context to replace."
            ));
        }

        let mut out = String::with_capacity(file.len() - target.len() + replacement.len());
        out.push_str(&file[..first_idx]);
        out.push_str(replacement);
        out.push_str(&file[first_idx + target.len()..]);
        StrategyOutcome::Applied(out)
    }

    fn strip_line_numbers(text: &str) -> String {
        let lines: Vec<&str> = text.split('\n').collect();
        let has_line_numbers = !lines.is_empty()
            && lines.iter().any(|l| !l.trim().is_empty())
            && lines
                .iter()
                .all(|l| l.trim().is_empty() || LINE_NUMBER_FULL_RE.is_match(l));
        if has_line_numbers {
            lines
                .into_iter()
                .map(|l| LINE_NUMBER_STRIP_RE.replace(l, "").into_owned())
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            text.to_string()
        }
    }

    fn try_whitespace_trimmed_match(
        file: &str,
        target: &str,
        replacement: &str,
        file_path: &str,
    ) -> StrategyOutcome {
        let file_lines: Vec<&str> = file.split('\n').collect();
        let raw_target_lines: Vec<&str> = target.split('\n').collect();
        let target_len_untrimmed = raw_target_lines.len();
        let target_lines: Vec<&str> = raw_target_lines
            .into_iter()
            .enumerate()
            .filter(|(idx, line)| *idx + 1 < target_len_untrimmed || !line.trim().is_empty())
            .map(|(_, line)| line)
            .collect();

        if target_lines.is_empty() || file_lines.len() < target_lines.len() {
            return StrategyOutcome::NotHandled;
        }

        let trimmed_target: Vec<&str> = target_lines.iter().map(|l| l.trim()).collect();
        let mut matches = Vec::new();

        for i in 0..=file_lines.len() - target_lines.len() {
            let matched = trimmed_target
                .iter()
                .enumerate()
                .all(|(j, t)| file_lines[i + j].trim() == *t);
            if matched {
                matches.push(i);
            }
        }

        if matches.len() > 1 {
            return StrategyOutcome::Rejected(format!(
                "Target content matched at {} different locations in {file_path}. Please include more surrounding context to disambiguate.",
                matches.len()
            ));
        }

        if matches.len() == 1 {
            let idx = matches[0];
            let file_indent = leading_ws(file_lines[idx]);
            let target_indent = leading_ws(target_lines[0]);

            let formatted_replacement = if file_indent != target_indent {
                let rep_lines: Vec<&str> = replacement.split('\n').collect();
                let needs_reindent = rep_lines
                    .iter()
                    .any(|l| !l.trim().is_empty() && !l.starts_with(file_indent));
                if needs_reindent {
                    let target_indent_len = target_indent.len();
                    let file_indent_len = file_indent.len();
                    let indent_char = if file_indent.starts_with('\t') {
                        '\t'
                    } else {
                        ' '
                    };

                    if target_indent_len > 0 && file_indent_len > 0 {
                        let ratio = file_indent_len as f64 / target_indent_len as f64;
                        rep_lines
                            .into_iter()
                            .map(|l| {
                                if l.trim().is_empty() {
                                    l.to_string()
                                } else {
                                    let cur_len = leading_ws(l).len();
                                    let new_len = (cur_len as f64 * ratio).round() as usize;
                                    let mut line_out = String::with_capacity(new_len + l.len());
                                    for _ in 0..new_len {
                                        line_out.push(indent_char);
                                    }
                                    line_out.push_str(l.trim_start());
                                    line_out
                                }
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    } else if file_indent_len > 0 {
                        rep_lines
                            .into_iter()
                            .map(|l| {
                                if l.trim().is_empty() {
                                    l.to_string()
                                } else {
                                    format!("{file_indent}{l}")
                                }
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    } else {
                        replacement.to_string()
                    }
                } else {
                    replacement.to_string()
                }
            } else {
                replacement.to_string()
            };

            let normalized_replacement = if target_lines.len() < target_len_untrimmed {
                formatted_replacement
                    .strip_suffix('\n')
                    .unwrap_or(&formatted_replacement)
            } else {
                &formatted_replacement
            };
            let mut out_lines: Vec<&str> = Vec::with_capacity(file_lines.len() + 4);
            out_lines.extend_from_slice(&file_lines[..idx]);
            out_lines.push(normalized_replacement);
            out_lines.extend_from_slice(&file_lines[idx + target_lines.len()..]);
            return StrategyOutcome::Applied(out_lines.join("\n"));
        }

        StrategyOutcome::NotHandled
    }

    fn try_anchor_matching(
        file: &str,
        target: &str,
        replacement: &str,
        file_path: &str,
    ) -> StrategyOutcome {
        let file_lines: Vec<&str> = file.split('\n').collect();
        let target_lines: Vec<&str> = target
            .split('\n')
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();

        if target_lines.len() < 3 {
            return StrategyOutcome::NotHandled;
        }

        let head_anchor = target_lines[0];
        let tail_anchor = target_lines[target_lines.len() - 1];
        let middle_target = &target_lines[1..target_lines.len() - 1];

        let mut candidates = Vec::new();
        for i in 0..file_lines.len() {
            if file_lines[i].trim() == head_anchor {
                let max_window = file_lines.len().min(i + target_lines.len() + 6);
                for (j, file_line) in file_lines.iter().enumerate().take(max_window).skip(i + 2) {
                    if file_line.trim() == tail_anchor {
                        candidates.push((i, j));
                    }
                }
            }
        }

        if candidates.len() > 1 {
            return StrategyOutcome::Rejected(format!(
                "Anchor context matched multiple sections in {file_path}. Please provide more surrounding lines."
            ));
        }

        if let Some(&(start, end)) = candidates.first() {
            let middle_file: Vec<&str> = file_lines[start + 1..end]
                .iter()
                .map(|l| l.trim())
                .filter(|l| !l.is_empty())
                .collect();
            if middle_file.len() != middle_target.len() {
                return StrategyOutcome::NotHandled;
            }
            let avg_sim: f64 = middle_target
                .iter()
                .zip(middle_file.iter())
                .map(|(t, f)| line_similarity(f, t))
                .sum::<f64>()
                / middle_target.len() as f64;
            if avg_sim < 0.65 {
                return StrategyOutcome::NotHandled;
            }
            let mut out_lines: Vec<&str> = Vec::with_capacity(file_lines.len());
            out_lines.extend_from_slice(&file_lines[..start]);
            out_lines.push(replacement);
            out_lines.extend_from_slice(&file_lines[end + 1..]);
            return StrategyOutcome::Applied(out_lines.join("\n"));
        }

        StrategyOutcome::NotHandled
    }

    fn try_unified_diff_patch(
        file: &str,
        target: &str,
        replacement: &str,
        file_path: &str,
    ) -> StrategyOutcome {
        let patch_candidate = if target.contains("@@") {
            target
        } else if replacement.contains("@@") {
            replacement
        } else {
            return StrategyOutcome::NotHandled;
        };

        let Some(hunks) = parse_unified_diff_hunks(patch_candidate) else {
            return StrategyOutcome::NotHandled;
        };
        if hunks.is_empty() {
            return StrategyOutcome::NotHandled;
        }

        let orig_has_trailing_nl = file.ends_with('\n');
        let mut lines: Vec<String> = if file.is_empty() {
            Vec::new()
        } else {
            let stripped = file.strip_suffix('\n').unwrap_or(file);
            stripped.split('\n').map(str::to_string).collect()
        };
        let mut has_trailing_nl = orig_has_trailing_nl;
        let mut line_offset: isize = 0;

        for hunk in &hunks {
            let expected_len = hunk.old_lines.len();
            if expected_len == 0 {
                // Pure insertion hunk at old_start
                let raw_pos = (hunk.old_start as isize + line_offset).max(0) as usize;
                let insert_at = raw_pos.min(lines.len());
                lines.splice(insert_at..insert_at, hunk.new_lines.iter().cloned());
                line_offset += hunk.new_lines.len() as isize;
                if hunk.new_ends_without_newline {
                    has_trailing_nl = false;
                }
                continue;
            }

            if lines.len() < expected_len {
                return StrategyOutcome::NotHandled;
            }

            let expected_idx =
                (hunk.old_start.saturating_sub(1) as isize + line_offset).max(0) as usize;

            let matches_at = |start: usize| -> bool {
                if start + expected_len > lines.len() {
                    return false;
                }
                hunk.old_lines
                    .iter()
                    .enumerate()
                    .all(|(k, old)| lines[start + k] == *old)
            };

            let matched_start = if matches_at(expected_idx) {
                if hunk.old_ends_without_newline
                    && expected_idx + expected_len == lines.len()
                    && has_trailing_nl
                {
                    // Tolerate trailing-newline mismatch only if EOF matches literally; still fall through cleanly if not
                }
                Some(expected_idx)
            } else {
                // Search whole file for a unique matching hunk location (handles drifted line numbers).
                let hits: Vec<usize> = (0..=lines.len() - expected_len)
                    .filter(|&start| matches_at(start))
                    .collect();
                if hits.len() > 1 {
                    return StrategyOutcome::Rejected(format!(
                        "Unified diff hunk matched {} different locations in {file_path}. Please provide more surrounding context.",
                        hits.len()
                    ));
                }
                hits.first().copied()
            };

            let Some(start) = matched_start else {
                return StrategyOutcome::NotHandled;
            };

            let end = start + expected_len;
            let at_eof = end == lines.len();
            lines.splice(start..end, hunk.new_lines.iter().cloned());
            line_offset += hunk.new_lines.len() as isize - expected_len as isize;

            if at_eof {
                if hunk.new_ends_without_newline {
                    has_trailing_nl = false;
                } else if hunk.old_ends_without_newline && !hunk.new_lines.is_empty() {
                    has_trailing_nl = true;
                }
            }
        }

        let mut out = lines.join("\n");
        if has_trailing_nl && !lines.is_empty() {
            out.push('\n');
        }
        StrategyOutcome::Applied(out)
    }

    fn try_fuzzy_hunk_match(
        file: &str,
        target: &str,
        replacement: &str,
        file_path: &str,
    ) -> StrategyOutcome {
        let file_lines: Vec<&str> = file.split('\n').collect();
        let target_lines: Vec<&str> = target
            .split('\n')
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();

        let non_empty_file: Vec<(usize, &str)> = file_lines
            .iter()
            .enumerate()
            .map(|(idx, line)| (idx, line.trim()))
            .filter(|(_, line)| !line.is_empty())
            .collect();

        if target_lines.len() < 2 || non_empty_file.len() < target_lines.len() {
            return StrategyOutcome::NotHandled;
        }

        let window_size = target_lines.len();
        let mut best_score = 0.0_f64;
        let mut second_best_score = 0.0_f64;
        let mut best_span: Option<(usize, usize)> = None;

        for w in 0..=non_empty_file.len() - window_size {
            let score_sum: f64 = (0..window_size)
                .map(|j| line_similarity(non_empty_file[w + j].1, target_lines[j]))
                .sum();
            let avg_score = score_sum / window_size as f64;
            if avg_score > best_score {
                second_best_score = best_score;
                best_score = avg_score;
                best_span = Some((
                    non_empty_file[w].0,
                    non_empty_file[w + window_size - 1].0 + 1,
                ));
            } else if avg_score > second_best_score {
                second_best_score = avg_score;
            }
        }

        if best_score >= 0.65 {
            if best_score - second_best_score >= 0.20 || second_best_score < 0.40 {
                if let Some((start, end)) = best_span {
                    let mut out_lines: Vec<&str> = Vec::with_capacity(file_lines.len());
                    out_lines.extend_from_slice(&file_lines[..start]);
                    out_lines.push(replacement);
                    out_lines.extend_from_slice(&file_lines[end..]);
                    return StrategyOutcome::Applied(out_lines.join("\n"));
                }
            } else if second_best_score >= 0.65 {
                return StrategyOutcome::Rejected(format!(
                    "Fuzzy target content matched multiple similar sections in {file_path} (best={best_score:.2}, runner_up={second_best_score:.2}). Please provide a larger, unique block of context."
                ));
            }
        }

        StrategyOutcome::NotHandled
    }

    /// Finds the closest matching line window in `file` for actionable error diagnostics.
    pub fn find_closest_match(file: &str, target: &str) -> Option<ClosestMatch> {
        let file_lines: Vec<&str> = file.split('\n').collect();
        let target_lines: Vec<&str> = target
            .split('\n')
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();

        if target_lines.is_empty() || file_lines.is_empty() {
            return None;
        }

        let target_lower = target.to_ascii_lowercase();
        let target_words: HashSet<&str> = DIAG_WORD_RE
            .find_iter(&target_lower)
            .map(|m| m.as_str())
            .collect();
        if target_words.is_empty() {
            return None;
        }

        let window_size = target_lines.len().max(1);
        let effective_window = window_size.min(file_lines.len()).max(1);
        let mut best_score = -1.0_f64;
        let mut best_start = 0usize;
        let mut best_end = effective_window;

        for i in 0..=file_lines.len() - effective_window {
            let window_text = file_lines[i..i + effective_window]
                .join(" ")
                .to_ascii_lowercase();
            let matches = target_words
                .iter()
                .filter(|w| window_text.contains(*w))
                .count();
            let score = matches as f64 / target_words.len() as f64;
            if score > best_score {
                best_score = score;
                best_start = i;
                best_end = i + effective_window;
            }
        }

        if best_score >= 0.35 {
            Some(ClosestMatch {
                start_line: best_start + 1,
                end_line: best_end,
                content: file_lines[best_start..best_end].join("\n"),
            })
        } else {
            None
        }
    }
}

fn normalize_eol(text: &str) -> String {
    text.replace("\r\n", "\n")
}

fn leading_ws(line: &str) -> &str {
    let end = line
        .char_indices()
        .find(|(_, ch)| !ch.is_whitespace())
        .map_or(line.len(), |(idx, _)| idx);
    &line[..end]
}

fn line_similarity(a: &str, b: &str) -> f64 {
    let a_trim = a.trim();
    let b_trim = b.trim();
    if a_trim == b_trim {
        return 1.0;
    }
    if a_trim.is_empty() || b_trim.is_empty() {
        return 0.0;
    }

    let a_lower = a_trim.to_ascii_lowercase();
    let b_lower = b_trim.to_ascii_lowercase();
    let a_tokens: HashSet<&str> = IDENT_TOKEN_RE
        .find_iter(&a_lower)
        .map(|m| m.as_str())
        .collect();
    let b_tokens: HashSet<&str> = IDENT_TOKEN_RE
        .find_iter(&b_lower)
        .map(|m| m.as_str())
        .collect();
    if a_tokens.is_empty() || b_tokens.is_empty() {
        return 0.0;
    }

    let mut matches = 0usize;
    for t in &a_tokens {
        if b_tokens.iter().any(|bt| {
            bt == t || (bt.len() >= 4 && t.contains(bt)) || (t.len() >= 4 && bt.contains(t))
        }) {
            matches += 1;
        }
    }

    let union = a_tokens.union(&b_tokens).count();
    if union == 0 {
        0.0
    } else {
        matches as f64 / union as f64
    }
}

fn parse_unified_diff_hunks(patch: &str) -> Option<Vec<DiffHunk>> {
    let at_idx = patch.find("@@")?;
    let relevant = &patch[at_idx..];
    let raw_lines: Vec<&str> = relevant.split('\n').collect();

    let mut hunks = Vec::new();
    let mut i = 0;

    while i < raw_lines.len() {
        let line = raw_lines[i];
        let Some(caps) = HUNK_HEADER_RE.captures(line) else {
            if line.trim().is_empty() || line.starts_with("--- ") || line.starts_with("+++ ") {
                i += 1;
                continue;
            }
            if hunks.is_empty() {
                return None;
            }
            break;
        };

        let old_start: usize = caps.get(1)?.as_str().parse().ok()?;
        let old_expected: Option<usize> = caps.get(2).and_then(|m| m.as_str().parse().ok());
        let new_expected: Option<usize> = caps.get(4).and_then(|m| m.as_str().parse().ok());

        i += 1;
        let mut old_lines = Vec::new();
        let mut new_lines = Vec::new();
        let mut old_ends_without_newline = false;
        let mut new_ends_without_newline = false;
        let mut last_tag: Option<char> = None;

        while i < raw_lines.len() {
            let hunk_line = raw_lines[i];
            if HUNK_HEADER_RE.is_match(hunk_line) {
                break;
            }
            if hunk_line.starts_with("\\ No newline at end of file") {
                match last_tag {
                    Some('-') => old_ends_without_newline = true,
                    Some('+') => new_ends_without_newline = true,
                    Some(' ') => {
                        old_ends_without_newline = true;
                        new_ends_without_newline = true;
                    }
                    _ => {}
                }
                i += 1;
                continue;
            }
            if let Some(rest) = hunk_line.strip_prefix(' ') {
                old_lines.push(rest.to_string());
                new_lines.push(rest.to_string());
                last_tag = Some(' ');
                i += 1;
            } else if let Some(rest) = hunk_line.strip_prefix('-') {
                old_lines.push(rest.to_string());
                last_tag = Some('-');
                i += 1;
            } else if let Some(rest) = hunk_line.strip_prefix('+') {
                new_lines.push(rest.to_string());
                last_tag = Some('+');
                i += 1;
            } else if hunk_line.is_empty() && i + 1 == raw_lines.len() {
                // Trailing empty split segment from final newline of patch text.
                i += 1;
            } else if hunk_line.is_empty() {
                // Unprefixed blank context line emitted by some local models.
                let old_done = old_expected.is_some_and(|n| old_lines.len() >= n);
                let new_done = new_expected.is_some_and(|n| new_lines.len() >= n);
                if old_done && new_done {
                    i += 1;
                    break;
                }
                old_lines.push(String::new());
                new_lines.push(String::new());
                last_tag = Some(' ');
                i += 1;
            } else {
                // Unrecognized line inside hunk — reject malformed patch.
                return None;
            }
        }

        if let Some(expected) = old_expected {
            if old_lines.len() != expected {
                return None;
            }
        }
        if let Some(expected) = new_expected {
            if new_lines.len() != expected {
                return None;
            }
        }

        hunks.push(DiffHunk {
            old_start,
            old_lines,
            new_lines,
            old_ends_without_newline,
            new_ends_without_newline,
        });
    }

    Some(hunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_replacement() {
        let file = "function greet() {\n  return \"hello\";\n}";
        let res = MultiStrategyEditEngine::apply(
            file,
            "return \"hello\";",
            "return \"world\";",
            "greet.ts",
        );
        assert!(res.success);
        assert_eq!(res.strategy_used, Some(EditStrategy::Exact));
        assert_eq!(res.content, "function greet() {\n  return \"world\";\n}");
    }

    #[test]
    fn refuses_empty_target_and_duplicate_exact_matches() {
        let empty_res = MultiStrategyEditEngine::apply("const a = 1;\n", "", "x", "a.ts");
        assert!(!empty_res.success);
        assert!(empty_res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("cannot be empty"));

        let dup_file = "const x = 1;\nconst y = 2;\nconst x = 1;\n";
        let dup_res =
            MultiStrategyEditEngine::apply(dup_file, "const x = 1;", "const x = 9;", "dup.ts");
        assert!(!dup_res.success);
        assert_eq!(dup_res.content, dup_file);
        assert!(dup_res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("multiple times"));

        // Overlapping duplicate match ("aa" in "aaa")
        let overlap_res = MultiStrategyEditEngine::apply("aaa", "aa", "X", "o.txt");
        assert!(!overlap_res.success);
        assert_eq!(overlap_res.content, "aaa");
        assert!(overlap_res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("multiple times"));
    }

    #[test]
    fn strips_view_file_line_numbers_fallback() {
        let file = "const a = 1;\nconst b = 2;\nconst c = 3;";
        let target = "  2: const b = 2;\n  3: const c = 3;";
        let replacement = "const b = 20;\nconst c = 30;";
        let res = MultiStrategyEditEngine::apply(file, target, replacement, "nums.ts");
        assert!(res.success);
        assert_eq!(res.strategy_used, Some(EditStrategy::CleanLineNumbers));
        assert_eq!(res.content, "const a = 1;\nconst b = 20;\nconst c = 30;");

        // Pipe-delimited line numbers
        let pipe_res = MultiStrategyEditEngine::apply(
            "body {\n  margin: 0;\n  padding: 0;\n}\n",
            "   2 |   margin: 0;\n   3 |   padding: 0;",
            "   2 |   margin: 10px;\n   3 |   padding: 10px;",
            "test.css",
        );
        assert!(pipe_res.success);
        assert_eq!(pipe_res.strategy_used, Some(EditStrategy::CleanLineNumbers));
        assert!(pipe_res.content.contains("margin: 10px;"));
        assert!(pipe_res.content.contains("padding: 10px;"));
    }

    #[test]
    fn whitespace_trimmed_matching_and_reindentation() {
        let file = "class MyService {\n    // Target file has 4 spaces\n    run() {\n        return true;\n    }\n}";
        let target = "  run() {\n    return true;\n  }";
        let replacement = "  run() {\n    const active = true;\n    return active;\n  }";

        let res = MultiStrategyEditEngine::apply(file, target, replacement, "service.ts");
        assert!(res.success);
        assert_eq!(res.strategy_used, Some(EditStrategy::WhitespaceTrimmed));
        assert!(res.content.contains("    run() {"));
        assert!(res.content.contains("        const active = true;"));
        assert!(res.content.contains("        return active;"));

        // Ambiguous whitespace-trimmed match must be refused
        let amb = "fn a() {\n  let x = 1;\n  let y = 2;\n}\nfn b() {\n    let x = 1;\n    let y = 2;\n}\n";
        let amb_res =
            MultiStrategyEditEngine::apply(amb, "let x = 1;\nlet y = 2;", "let z = 3;", "amb.rs");
        assert!(!amb_res.success);
        assert_eq!(amb_res.content, amb);
        assert!(amb_res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("2 different locations"));
    }

    #[test]
    fn anchor_context_matching_and_ambiguity_refusal() {
        let file = "export function processData(input: string) {\n  const sanitized = input.trim();\n  const tokens = sanitized.split(' ');\n  const count = tokens.length;\n  return { sanitized, count };\n}";
        let target = "export function processData(input: string) {\n  const sanitized = input.trim();\n  const tokens = input.split(' ');\n  const count = tokens.length;\n  return { sanitized, count };";
        let replacement = "export function processData(input: string) {\n  return { count: 0 };\n}";

        let res = MultiStrategyEditEngine::apply(file, target, replacement, "proc.ts");
        assert!(res.success);
        assert_eq!(res.strategy_used, Some(EditStrategy::AnchorContext));
        assert!(res.content.contains("return { count: 0 };"));

        // Two matching head..tail anchor regions must be rejected
        let dup_anchor = "function a() {\n  const x = 1;\n  return x;\n}\nfunction a() {\n  const y = 2;\n  return x;\n}\n";
        let dup_res = MultiStrategyEditEngine::apply(
            dup_anchor,
            "function a() {\n  const z = 9;\n  return x;",
            "function a() {\n  return 0;",
            "dup.ts",
        );
        assert!(!dup_res.success);
        assert_eq!(dup_res.content, dup_anchor);
        assert!(dup_res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("multiple sections"));
    }

    #[test]
    fn unified_diff_patch_application_and_ambiguity_refusal() {
        let file = "line 1\nline 2\nline 3\nline 4\n";
        let patch = "@@ -2,2 +2,2 @@\n-line 2\n+line two\n line 3\n";

        let res = MultiStrategyEditEngine::apply(file, patch, "", "lines.txt");
        assert!(res.success);
        assert_eq!(res.strategy_used, Some(EditStrategy::UnifiedDiff));
        assert_eq!(res.content, "line 1\nline two\nline 3\nline 4\n");

        // Multi-hunk patch with git preamble
        let multi_file = "a\nb\nc\nd\ne\nf\n";
        let multi_patch = "diff --git a/f b/f\nindex 111..222 100644\n--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n+A\n b\n@@ -5,2 +5,3 @@\n e\n+E_NEW\n f\n";
        let multi_res = MultiStrategyEditEngine::apply(multi_file, multi_patch, "", "f");
        assert!(multi_res.success);
        assert_eq!(multi_res.strategy_used, Some(EditStrategy::UnifiedDiff));
        assert_eq!(multi_res.content, "A\nb\nc\nd\ne\nE_NEW\nf\n");

        // Drifted line numbers with ambiguous duplicate context must be rejected
        let amb_file = "ctx\ntarget\nsep\nctx\ntarget\n";
        let amb_patch = "@@ -99,2 +99,2 @@\n ctx\n-target\n+changed\n";
        let amb_res = MultiStrategyEditEngine::apply(amb_file, amb_patch, "", "amb.txt");
        assert!(!amb_res.success);
        assert_eq!(amb_res.content, amb_file);
        assert!(amb_res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("2 different locations"));
    }

    #[test]
    fn fuzzy_hunk_matching_and_tie_refusal() {
        let file = [
            "export class DatabaseClient {",
            "  private connectionPool: Pool;",
            "  private maxRetryAttempts: number = 3;",
            "  private queryTimeoutMs: number = 5000;",
            "  connect() {",
            "    return this.connectionPool.connect();",
            "  }",
            "}",
        ]
        .join("\n");

        let target = [
            "  private connectionPool: Pool;",
            "  private retries: number = 3;",
            "  private timeout: number = 5000;",
        ]
        .join("\n");

        let replacement = [
            "  private connectionPool: Pool;",
            "  private maxRetryAttempts: number = 10;",
            "  private queryTimeoutMs: number = 10000;",
        ]
        .join("\n");

        let res = MultiStrategyEditEngine::apply(&file, &target, &replacement, "db.ts");
        assert!(res.success);
        assert_eq!(res.strategy_used, Some(EditStrategy::FuzzyHunk));
        assert!(res.content.contains("maxRetryAttempts: number = 10;"));
        assert!(res.content.contains("queryTimeoutMs: number = 10000;"));

        // Two nearly identical fuzzy blocks must be refused (never silently applied)
        let tied = [
            "class First {",
            "  private poolA: Pool;",
            "  private maxRetries: number = 3;",
            "  private timeoutMs: number = 5000;",
            "}",
            "class Second {",
            "  private poolB: Pool;",
            "  private maxRetries: number = 3;",
            "  private timeoutMs: number = 5000;",
            "}",
        ]
        .join("\n");
        let tied_target = [
            "  private poolX: Pool;",
            "  private retries: number = 3;",
            "  private timeout: number = 5000;",
        ]
        .join("\n");
        let tied_res = MultiStrategyEditEngine::apply(&tied, &tied_target, "replaced", "tied.ts");
        assert!(!tied_res.success);
        assert_eq!(tied_res.content, tied);
        assert!(tied_res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("multiple similar sections"));
    }

    #[test]
    fn preserves_utf8_bom_and_crlf_line_endings() {
        let bom_crlf = "\u{feff}export function add(a, b) {\r\n  return a - b;\r\n}\r\n";
        let res = MultiStrategyEditEngine::apply(
            bom_crlf,
            "export function add(a, b) {\n  return a - b;\n}",
            "export function add(a, b) {\n  return a + b;\n}",
            "math.js",
        );
        assert!(res.success);
        assert!(
            res.content.starts_with(UTF8_BOM),
            "UTF-8 BOM must be preserved"
        );
        assert_eq!(
            res.content,
            "\u{feff}export function add(a, b) {\r\n  return a + b;\r\n}\r\n"
        );

        // LF file stays LF
        let lf = "line1\nline2\n";
        let lf_res = MultiStrategyEditEngine::apply(lf, "line2", "LINE2", "lf.txt");
        assert!(lf_res.success);
        assert!(!lf_res.content.contains("\r\n"));
        assert!(!lf_res.content.starts_with(UTF8_BOM));
        assert_eq!(lf_res.content, "line1\nLINE2\n");
    }

    #[test]
    fn closest_match_diagnostic_including_longer_target_than_file() {
        let file = "export function authenticateUser(username: string, token: string) {\n  if (!token) throw new Error(\"Unauthorized\");\n  return true;\n}";
        let target = "export function authenticateUser(username: string, secretToken: string) {\n  if (!secretToken) throw new Error(\"Invalid\");\n}";

        let res = MultiStrategyEditEngine::apply(file, target, "...", "auth.ts");
        assert!(!res.success);
        assert!(res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("Target content not found in auth.ts"));
        assert!(res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("Closest matching section in file"));
        assert_eq!(res.closest_match.as_ref().map(|c| c.start_line), Some(1));

        // Target longer than file
        let short_file =
            "function computeScore(user: User, score: number): number {\n  return score * 1.5;\n}";
        let long_target = "function computeScore(user: AppUser, initialScore: number): number {\n  const bonus = 1.5;\n  const adjusted = initialScore * bonus;\n  return adjusted;\n  // end calculation\n}";
        let long_res =
            MultiStrategyEditEngine::apply(short_file, long_target, "replacement", "math.ts");
        assert!(!long_res.success);
        let closest = long_res.closest_match.expect("closest match expected");
        assert_eq!(closest.start_line, 1);
        assert!(closest.content.contains("computeScore"));
    }

    #[test]
    fn local_edit_eval_scenarios() {
        // Task 1: single-file-bugfix
        let r1 = MultiStrategyEditEngine::apply(
            "export function add(a, b) { return a - b; }\nexport const version = 1;\n",
            "return a - b;",
            "return a + b;",
            "math.js",
        );
        assert!(r1.success);
        assert_eq!(
            r1.content,
            "export function add(a, b) { return a + b; }\nexport const version = 1;\n"
        );

        // Task 2: multi-file-edit (tax.js + invoice.js)
        let r2a = MultiStrategyEditEngine::apply(
            "export function computeTax(amount, rate) { return amount * rate; }\n",
            "export function computeTax(",
            "export function calculateTax(",
            "src/tax.js",
        );
        let r2b = MultiStrategyEditEngine::apply(
            "import { computeTax } from './tax.js';\nexport const total = (a, r) => a + computeTax(a, r);\n",
            "import { computeTax } from './tax.js';\nexport const total = (a, r) => a + computeTax(a, r);",
            "import { calculateTax } from './tax.js';\nexport const total = (a, r) => a + calculateTax(a, r);",
            "src/invoice.js",
        );
        assert!(
            r2a.success
                && r2a.content.contains("calculateTax(")
                && !r2a.content.contains("computeTax")
        );
        assert!(
            r2b.success
                && r2b.content.contains("calculateTax(a, r)")
                && !r2b.content.contains("computeTax")
        );

        // Task 4: refactor-and-test (extract isValidPort)
        let r4 = MultiStrategyEditEngine::apply(
            "export function parsePort(raw) {\n  const n = Number(raw);\n  if (!Number.isInteger(n) || n < 1 || n > 65535) throw new Error(\"Invalid port\");\n  return n;\n}\n",
            "export function parsePort(raw) {\n  const n = Number(raw);\n  if (!Number.isInteger(n) || n < 1 || n > 65535) throw new Error(\"Invalid port\");\n  return n;\n}",
            "export function isValidPort(port) {\n  return Number.isInteger(port) && port >= 1 && port <= 65535;\n}\n\nexport function parsePort(raw) {\n  const n = Number(raw);\n  if (!isValidPort(n)) throw new Error(\"Invalid port\");\n  return n;\n}",
            "src/port.js",
        );
        assert!(r4.success);
        assert!(r4.content.contains("export function isValidPort(port)"));
        assert!(r4.content.contains("if (!isValidPort(n))"));
    }

    #[test]
    fn whitespace_trimmed_does_not_double_trailing_newline() {
        let file = "fn demo() {\n  let x = 1;\n  let y = 2;\n}\n";
        let res = MultiStrategyEditEngine::apply(file, "let x = 1;\n", "let x = 42;\n", "demo.rs");
        assert!(res.success);
        assert_eq!(res.content, "fn demo() {\n  let x = 42;\n  let y = 2;\n}\n");
    }

    #[test]
    fn anchor_matching_rejects_unrelated_middle_lines() {
        let file = "fn a() {\n  completely_different_one();\n  completely_different_two();\n  return 0;\n}\n";
        let res = MultiStrategyEditEngine::apply(
            file,
            "fn a() {\n  expected_alpha();\n  expected_beta();\n  return 0;\n}",
            "fn a() {\n  replaced();\n}",
            "a.rs",
        );
        assert!(
            !res.success || res.strategy_used != Some(EditStrategy::AnchorContext),
            "anchor strategy must not match completely different middle lines: {:?}",
            res
        );
    }

    #[test]
    fn fuzzy_hunk_match_aligns_across_blank_lines_in_file() {
        let file = "fn calc() {\n  let alpha = compute_value(1);\n\n  let beta = combine_vals(alpha, 2);\n\n  return beta + 1;\n}\n";
        let res = MultiStrategyEditEngine::apply(
            file,
            "let alpha = compute_val(1);\nlet beta = combine_vals(alpha, 2);\nreturn beta + 1;",
            "let alpha = compute_value(1);\nreturn alpha * 2;",
            "calc.rs",
        );
        assert!(
            res.success,
            "expected fuzzy match across blank lines: {:?}",
            res
        );
        assert!(res.content.contains("return alpha * 2;"));
    }
}

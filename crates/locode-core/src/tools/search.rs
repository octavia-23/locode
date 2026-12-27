//! `.gitignore`-aware workspace search, file discovery, and directory listing.
//!
//! Faithful port of `src/tools/search.ts` (`FP-S49`).
//!
//! Pure Rust implementation with:
//! - `.gitignore` and nested ignore-file awareness.
//! - Glob file finding (`find_files`) and directory listing (`list_dir`).
//! - Single-file `search_code` target support (bypasses `.gitignore` for explicit files).
//! - Binary (early & late NUL byte) and large-file skipping.
//! - Full-file redaction for sensitive files (prevents oracle probing) plus per-line secret redaction.
//! - Bounded result counts and UTF-8-safe display line truncation.

use crate::secret_redactor::{is_sensitive_file, redact_secrets, redact_sensitive_file_content};
use crate::security::{resolve_safe_path, SecurityError};
use crate::types::ToolResult;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use thiserror::Error;

pub const DEFAULT_MAX_MATCHES: usize = 100;
pub const DEFAULT_MAX_LIST_ENTRIES: usize = 100;
pub const DEFAULT_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
pub const DEFAULT_MAX_LINE_DISPLAY_CHARS: usize = 250;
pub const DEFAULT_LIST_DEPTH: usize = 2;

const DEFAULT_IGNORED_PATTERNS: &[&str] = &[
    "node_modules",
    ".git",
    ".gemini",
    "dist",
    "build",
    ".next",
    ".turbo",
    ".nuxt",
    "coverage",
    "*.log",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.ico",
    "*.pdf",
    "*.lock",
    "package-lock.json",
];

static FILE_GLOB_AS_PATTERN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\*\.[a-zA-Z0-9_-]+$").expect("static regex"));

/// Errors returned by search and directory traversal helpers.
#[derive(Debug, Error)]
pub enum SearchError {
    #[error("{0}")]
    Security(#[from] SecurityError),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// Configuration knobs for [`search_code_with_options`] and [`search_code_fallback_with_options`].
#[derive(Debug, Clone, Copy)]
pub struct SearchOptions {
    pub max_matches: usize,
    pub max_file_bytes: u64,
    pub max_line_display_chars: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            max_matches: DEFAULT_MAX_MATCHES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_line_display_chars: DEFAULT_MAX_LINE_DISPLAY_CHARS,
        }
    }
}

/// Arguments for [`list_dir`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDirArgs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<usize>,
}

/// Arguments for [`search_code`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchCodeArgs {
    pub pattern: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Checks whether the first 1024 bytes of a buffer contain a NUL byte.
pub fn is_binary_buffer(bytes: &[u8]) -> bool {
    let check_len = bytes.len().min(1024);
    bytes[..check_len].contains(&0)
}

fn has_nul_byte(bytes: &[u8]) -> bool {
    bytes.contains(&0)
}

/// A compiled `.gitignore`-compatible rule.
#[derive(Debug, Clone)]
struct IgnoreRule {
    base_prefix: String,
    negated: bool,
    dir_only: bool,
    anchored: bool,
    regex: Regex,
}

/// Pure-Rust `.gitignore` matcher with default workspace noise exclusions.
#[derive(Debug, Clone)]
pub struct IgnoreFilter {
    rules: Vec<IgnoreRule>,
}

impl Default for IgnoreFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl IgnoreFilter {
    /// Creates a filter populated with the default workspace ignore rules.
    pub fn new() -> Self {
        let mut filter = Self { rules: Vec::new() };
        for pat in DEFAULT_IGNORED_PATTERNS {
            filter.add_rule("", pat);
        }
        filter
    }

    /// Loads default ignore rules plus `<cwd>/.gitignore` if present.
    pub fn from_workspace(cwd: &Path) -> Self {
        let mut filter = Self::new();
        let gitignore_path = cwd.join(".gitignore");
        if let Ok(content) = fs::read_to_string(gitignore_path) {
            filter.add_gitignore_content("", &content);
        }
        filter
    }

    /// Parses lines from a `.gitignore` file scoped to `base_prefix` (forward-slash relative path).
    pub fn add_gitignore_content(&mut self, base_prefix: &str, content: &str) {
        let clean_base = base_prefix.trim_matches('/');
        for raw_line in content.lines() {
            let line = raw_line.trim_end_matches('\r');
            self.add_rule(clean_base, line);
        }
    }

    /// Adds a single `.gitignore` pattern scoped to `base_prefix`.
    pub fn add_rule(&mut self, base_prefix: &str, raw_pattern: &str) {
        let mut pat = raw_pattern;
        // Strip unescaped trailing spaces per gitignore spec.
        while pat.ends_with(' ') && !pat.ends_with("\\ ") {
            pat = &pat[..pat.len() - 1];
        }
        if pat.is_empty() || pat.starts_with('#') {
            return;
        }

        let (negated, rest) = if let Some(stripped) = pat.strip_prefix('!') {
            (true, stripped)
        } else if let Some(stripped) = pat.strip_prefix(r"\!") {
            (
                false,
                &raw_pattern[1..raw_pattern.len().min(stripped.len() + 2)],
            )
        } else if let Some(stripped) = pat.strip_prefix(r"\#") {
            (
                false,
                &raw_pattern[1..raw_pattern.len().min(stripped.len() + 2)],
            )
        } else {
            (false, pat)
        };
        if rest.is_empty() {
            return;
        }

        let (dir_only, rest) = match rest.strip_suffix('/') {
            Some(stripped) => (true, stripped),
            None => (false, rest),
        };
        if rest.is_empty() {
            return;
        }

        let anchored = rest.starts_with('/') || rest.contains('/');
        let pattern_body = rest.strip_prefix('/').unwrap_or(rest);

        let Ok(regex) = compile_gitignore_pattern(pattern_body) else {
            return;
        };

        self.rules.push(IgnoreRule {
            base_prefix: base_prefix.to_string(),
            negated,
            dir_only,
            anchored,
            regex,
        });
    }

    /// Returns a cloned filter extended with `<dir>/.gitignore` if that file exists.
    pub fn with_dir_gitignore(&self, dir: &Path, rel_dir: &str) -> Self {
        let gitignore_path = dir.join(".gitignore");
        let Ok(content) = fs::read_to_string(gitignore_path) else {
            return self.clone();
        };
        let mut next = self.clone();
        next.add_gitignore_content(rel_dir, &content);
        next
    }

    /// Returns `true` if `rel_path` (forward-slash relative path) is ignored.
    pub fn is_ignored(&self, rel_path: &str, is_dir: bool) -> bool {
        let trimmed = rel_path.replace('\\', "/");
        let trimmed = trimmed
            .strip_prefix("./")
            .unwrap_or(&trimmed)
            .trim_matches('/');
        if trimmed.is_empty() {
            return false;
        }

        let mut ignored = false;
        for rule in &self.rules {
            let scoped = if rule.base_prefix.is_empty() {
                trimmed
            } else if let Some(rest) = trimmed
                .strip_prefix(&rule.base_prefix)
                .and_then(|s| s.strip_prefix('/'))
            {
                rest
            } else {
                continue;
            };

            if scoped.is_empty() {
                continue;
            }

            if rule.dir_only {
                let dir_match = (is_dir && rule.regex.is_match(scoped))
                    || ancestor_prefixes(scoped).any(|anc| rule.regex.is_match(anc));
                if dir_match {
                    ignored = !rule.negated;
                }
            } else if rule.anchored {
                let matched = rule.regex.is_match(scoped)
                    || ancestor_prefixes(scoped).any(|anc| rule.regex.is_match(anc));
                if matched {
                    ignored = !rule.negated;
                }
            } else {
                let matched = scoped.split('/').any(|seg| rule.regex.is_match(seg))
                    || rule.regex.is_match(scoped);
                if matched {
                    ignored = !rule.negated;
                }
            }
        }
        ignored
    }
}

fn ancestor_prefixes(path: &str) -> impl Iterator<Item = &str> {
    path.match_indices('/').map(move |(idx, _)| &path[..idx])
}

fn compile_gitignore_pattern(pattern: &str) -> Result<Regex, regex::Error> {
    let body = glob_to_regex_body(pattern, true);
    Regex::new(&format!("^{body}$"))
}

/// Compiles a general glob pattern (`**`, `*`, `?`, `{a,b}`, `[...]`) into a regex.
pub fn compile_glob_regex(pattern: &str, case_insensitive: bool) -> Result<Regex, regex::Error> {
    let normalized = pattern.replace('\\', "/");
    let body = glob_to_regex_body(&normalized, false);
    let prefix = if case_insensitive { "(?i)^" } else { "^" };
    Regex::new(&format!("{prefix}{body}$"))
}

fn glob_to_regex_body(pattern: &str, gitignore_mode: bool) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len() * 2);
    let mut i = 0;

    while i < chars.len() {
        match chars[i] {
            '\\' if i + 1 < chars.len() => {
                out.push_str(&regex::escape(&chars[i + 1].to_string()));
                i += 2;
            }
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    // "**/" matches zero or more directories; trailing "**" matches everything.
                    if i + 2 < chars.len() && chars[i + 2] == '/' {
                        out.push_str("(?:.*/)?");
                        i += 3;
                    } else {
                        out.push_str(".*");
                        i += 2;
                    }
                } else {
                    out.push_str("[^/]*");
                    i += 1;
                }
            }
            '?' => {
                out.push_str("[^/]");
                i += 1;
            }
            '[' => {
                if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == ']') {
                    let end = i + 1 + rel_end;
                    out.push('[');
                    let mut inner_start = i + 1;
                    if inner_start < end && chars[inner_start] == '!' {
                        out.push('^');
                        inner_start += 1;
                    }
                    for &c in &chars[inner_start..end] {
                        out.push(c);
                    }
                    out.push(']');
                    i = end + 1;
                } else {
                    out.push_str(r"\[");
                    i += 1;
                }
            }
            '{' if !gitignore_mode => {
                if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '}') {
                    let end = i + 1 + rel_end;
                    let group: String = chars[i + 1..end].iter().collect();
                    let alts: Vec<String> = group
                        .split(',')
                        .map(|part| glob_to_regex_body(part, false))
                        .collect();
                    out.push_str("(?:");
                    out.push_str(&alts.join("|"));
                    out.push(')');
                    i = end + 1;
                } else {
                    out.push_str(r"\{");
                    i += 1;
                }
            }
            c if ".+^$()|{}".contains(c) => {
                out.push('\\');
                out.push(c);
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }

    out
}

fn matches_simple_glob(file_name: &str, glob_pattern: &str) -> bool {
    compile_glob_regex(glob_pattern, true).is_ok_and(|re| re.is_match(file_name))
}

fn format_no_matches(pattern_str: &str, raw_path: &str) -> String {
    let path_notice = if raw_path.is_empty() {
        String::new()
    } else {
        format!(" in path \"{raw_path}\"")
    };
    format!(
        "[Search completed: 0 matches found for pattern \"{pattern_str}\"{path_notice}. The query executed properly, but no matching text exists in the workspace.]"
    )
}

fn relative_slash_path(cwd: &Path, full_path: &Path) -> String {
    let cwd_canon = fs::canonicalize(cwd).ok();
    let full_canon = fs::canonicalize(full_path).ok();

    let rel = if let (Some(c_base), Some(c_full)) = (cwd_canon.as_deref(), full_canon.as_deref()) {
        c_full.strip_prefix(c_base).ok()
    } else {
        None
    }
    .or_else(|| full_path.strip_prefix(cwd).ok())
    .unwrap_or(full_path);

    rel.to_string_lossy().replace('\\', "/")
}

fn truncate_display_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.char_indices();
    if let Some((byte_idx, _)) = chars.nth(max_chars) {
        let mut out = String::with_capacity(byte_idx + 3);
        out.push_str(&s[..byte_idx]);
        out.push_str("...");
        out
    } else {
        s.to_string()
    }
}

fn compile_search_regex(pattern_str: &str, match_any_line: bool) -> Regex {
    if match_any_line {
        return Regex::new(".").expect("static regex");
    }
    let ci = format!("(?i){pattern_str}");
    Regex::new(&ci).unwrap_or_else(|_| {
        let escaped = format!("(?i){}", regex::escape(pattern_str));
        Regex::new(&escaped).expect("escaped literal regex")
    })
}

/// Lists files and directories in the workspace respecting `.gitignore` and `depth`.
pub fn list_dir(args: &ListDirArgs, cwd: &Path) -> ToolResult {
    let rel_path = args.path.as_deref().unwrap_or(".");
    let target_dir = match resolve_safe_path(rel_path, cwd, false) {
        Ok(p) => p,
        Err(err) => {
            return ToolResult {
                result: format!("Failed to list directory: {err}"),
                is_error: Some(true),
            };
        }
    };

    let meta = match fs::metadata(&target_dir) {
        Ok(m) => m,
        Err(err) => {
            return ToolResult {
                result: format!("Failed to list directory: {err}"),
                is_error: Some(true),
            };
        }
    };
    if !meta.is_dir() {
        return ToolResult {
            result: format!("Failed to list directory: \"{rel_path}\" is not a directory."),
            is_error: Some(true),
        };
    }

    let max_depth = args.depth.unwrap_or(DEFAULT_LIST_DEPTH);
    let root_filter = IgnoreFilter::from_workspace(cwd);
    let mut entries = Vec::new();
    let max_collect = DEFAULT_MAX_LIST_ENTRIES + 1;

    walk_list_dir(
        cwd,
        &target_dir,
        0,
        max_depth,
        &root_filter,
        &mut entries,
        max_collect,
    );

    if entries.is_empty() {
        return ToolResult {
            result: format!("No visible files found in \"{rel_path}\"."),
            is_error: None,
        };
    }

    let mut lines = Vec::with_capacity(entries.len().min(DEFAULT_MAX_LIST_ENTRIES) + 2);
    lines.push(format!(
        "Directory listing for \"{rel_path}\" (depth: {max_depth}):"
    ));
    for item in entries.iter().take(DEFAULT_MAX_LIST_ENTRIES) {
        lines.push(format!("  {item}"));
    }
    if entries.len() > DEFAULT_MAX_LIST_ENTRIES {
        lines.push(format!(
            "  ... and more files (showing first {DEFAULT_MAX_LIST_ENTRIES}; use search_code or narrower path)"
        ));
    }

    ToolResult {
        result: lines.join("\n"),
        is_error: None,
    }
}

fn walk_list_dir(
    cwd: &Path,
    dir: &Path,
    current_depth: usize,
    max_depth: usize,
    parent_filter: &IgnoreFilter,
    out: &mut Vec<String>,
    max_collect: usize,
) {
    if out.len() >= max_collect {
        return;
    }

    let rel_dir = relative_slash_path(cwd, dir);
    let filter = if rel_dir.is_empty() || rel_dir == "." {
        parent_filter.clone()
    } else {
        parent_filter.with_dir_gitignore(dir, &rel_dir)
    };

    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };

    let mut children: Vec<(String, PathBuf, fs::FileType)> = Vec::new();
    for entry in read_dir.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        children.push((name, entry.path(), file_type));
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));

    for (_name, path, file_type) in children {
        if out.len() >= max_collect {
            return;
        }
        let is_dir = file_type.is_dir();
        let rel = relative_slash_path(cwd, &path);
        if filter.is_ignored(&rel, is_dir) {
            continue;
        }
        if is_dir {
            out.push(format!("{rel}/"));
            if current_depth + 1 < max_depth {
                walk_list_dir(
                    cwd,
                    &path,
                    current_depth + 1,
                    max_depth,
                    &filter,
                    out,
                    max_collect,
                );
            }
        } else if file_type.is_file() {
            out.push(rel);
        }
    }
}

/// Finds workspace-relative files matching a glob pattern while respecting `.gitignore`.
pub fn find_files(
    glob_pattern: &str,
    search_root: &Path,
    cwd: &Path,
    max_results: usize,
) -> Result<Vec<String>, SearchError> {
    let meta = fs::metadata(search_root).map_err(|source| SearchError::Io {
        path: search_root.to_path_buf(),
        source,
    })?;
    if !meta.is_dir() {
        return Ok(Vec::new());
    }

    let trimmed = glob_pattern.trim();
    let effective = if trimmed.is_empty() { "**/*" } else { trimmed };
    let re = if effective.contains('/') || effective.contains('\\') || effective.contains("**") {
        compile_glob_regex(effective, true)
    } else {
        compile_glob_regex(&format!("**/{effective}"), true)
    }
    .unwrap_or_else(|_| Regex::new(".").expect("static regex"));

    let root_filter = IgnoreFilter::from_workspace(cwd);
    let mut matches = Vec::new();
    walk_collect_files(
        cwd,
        search_root,
        search_root,
        false,
        &root_filter,
        Some(&re),
        max_results,
        &mut matches,
    );
    Ok(matches)
}

#[allow(clippy::too_many_arguments)]
fn walk_collect_files(
    cwd: &Path,
    search_root: &Path,
    dir: &Path,
    include_dotfiles: bool,
    parent_filter: &IgnoreFilter,
    glob_re: Option<&Regex>,
    max_files: usize,
    out: &mut Vec<String>,
) {
    if out.len() >= max_files {
        return;
    }

    let rel_dir = relative_slash_path(cwd, dir);
    let filter = if rel_dir.is_empty() || rel_dir == "." {
        parent_filter.clone()
    } else {
        parent_filter.with_dir_gitignore(dir, &rel_dir)
    };

    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };

    let mut children: Vec<(String, PathBuf, fs::FileType)> = Vec::new();
    for entry in read_dir.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if !include_dotfiles && name.starts_with('.') {
            continue;
        }
        children.push((name, entry.path(), file_type));
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));

    for (_name, path, file_type) in children {
        if out.len() >= max_files {
            return;
        }
        let is_dir = file_type.is_dir();
        let rel_to_cwd = relative_slash_path(cwd, &path);
        if filter.is_ignored(&rel_to_cwd, is_dir) {
            continue;
        }
        if is_dir {
            walk_collect_files(
                cwd,
                search_root,
                &path,
                include_dotfiles,
                &filter,
                glob_re,
                max_files,
                out,
            );
        } else if file_type.is_file() {
            let rel_to_root = path
                .strip_prefix(search_root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| rel_to_cwd.clone());
            if glob_re.is_none_or(|re| re.is_match(&rel_to_root)) {
                out.push(rel_to_cwd);
            }
        }
    }
}

/// Searches code across a file or directory using default [`SearchOptions`].
pub fn search_code_fallback(
    pattern_str: &str,
    search_root: &Path,
    cwd: &Path,
    max_matches: usize,
    file_glob: Option<&str>,
) -> Result<Vec<String>, SearchError> {
    search_code_fallback_with_options(
        pattern_str,
        search_root,
        cwd,
        file_glob,
        SearchOptions {
            max_matches,
            ..SearchOptions::default()
        },
    )
}

/// Searches code across a single file or directory with explicit options.
pub fn search_code_fallback_with_options(
    pattern_str: &str,
    search_root: &Path,
    cwd: &Path,
    file_glob: Option<&str>,
    options: SearchOptions,
) -> Result<Vec<String>, SearchError> {
    let root_meta = fs::metadata(search_root).map_err(|source| SearchError::Io {
        path: search_root.to_path_buf(),
        source,
    })?;
    let is_single_file = root_meta.is_file();
    if !is_single_file && !root_meta.is_dir() {
        return Ok(Vec::new());
    }

    if is_single_file {
        if let Some(glob) = file_glob {
            let base = search_root
                .file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default();
            if !matches_simple_glob(&base, glob) {
                return Ok(Vec::new());
            }
        }
    }

    let regex = compile_search_regex(pattern_str, file_glob.is_some());
    let mut results = Vec::new();

    if is_single_file {
        search_single_file(search_root, cwd, &regex, options, &mut results);
    } else {
        let root_filter = IgnoreFilter::from_workspace(cwd);
        let glob_re = file_glob.and_then(|g| compile_glob_regex(&format!("**/{g}"), true).ok());
        let mut rel_files = Vec::new();
        walk_collect_files(
            cwd,
            search_root,
            search_root,
            false,
            &root_filter,
            glob_re.as_ref(),
            10_000,
            &mut rel_files,
        );

        for rel in rel_files {
            if results.len() >= options.max_matches {
                break;
            }
            let full_path = cwd.join(&rel);
            search_single_file(&full_path, cwd, &regex, options, &mut results);
            if results.len() > options.max_matches {
                break;
            }
        }
    }

    Ok(results)
}

fn search_single_file(
    full_path: &Path,
    cwd: &Path,
    regex: &Regex,
    options: SearchOptions,
    results: &mut Vec<String>,
) {
    if results.len() >= options.max_matches {
        return;
    }

    let Ok(meta) = fs::metadata(full_path) else {
        return;
    };
    if !meta.is_file() || meta.len() > options.max_file_bytes {
        return;
    }

    let Ok(bytes) = fs::read(full_path) else {
        return;
    };
    if is_binary_buffer(&bytes) || has_nul_byte(&bytes) {
        return;
    }

    let raw_content = String::from_utf8_lossy(&bytes);
    let path_str = full_path.to_string_lossy();
    let content = if is_sensitive_file(&path_str) {
        // Redact sensitive files BEFORE matching to prevent oracle probing.
        redact_sensitive_file_content(&path_str, &raw_content)
    } else {
        raw_content.into_owned()
    };

    let rel_to_cwd = relative_slash_path(cwd, full_path);

    for (idx, line) in content.split('\n').enumerate() {
        let clean_line = line.strip_suffix('\r').unwrap_or(line);
        if regex.is_match(clean_line) {
            let redacted = redact_secrets(clean_line.trim());
            let display = truncate_display_chars(&redacted, options.max_line_display_chars);
            results.push(format!("{rel_to_cwd}:{}: {display}", idx + 1));
            if results.len() >= options.max_matches {
                results.push(format!(
                    "... [Truncated at {} matches]",
                    options.max_matches
                ));
                return;
            }
        }
    }
}

/// Executes `search_code` using default [`SearchOptions`].
pub fn search_code(args: &SearchCodeArgs, cwd: &Path) -> ToolResult {
    search_code_with_options(args, cwd, SearchOptions::default())
}

/// Executes `search_code` with explicit [`SearchOptions`].
pub fn search_code_with_options(
    args: &SearchCodeArgs,
    cwd: &Path,
    options: SearchOptions,
) -> ToolResult {
    let pattern_str = args.pattern.trim();
    if pattern_str.is_empty() {
        return ToolResult {
            result: "Search failed to execute: pattern must be a non-empty string.".to_string(),
            is_error: Some(true),
        };
    }

    let raw_path = args.path.as_deref().unwrap_or("").trim();
    let file_glob_filter = if FILE_GLOB_AS_PATTERN_RE.is_match(pattern_str) {
        Some(pattern_str)
    } else {
        None
    };

    let sanitized_path = raw_path
        .strip_prefix("~/")
        .or_else(|| raw_path.strip_prefix(r"~\"))
        .unwrap_or(raw_path);

    let search_root = if sanitized_path.is_empty() {
        cwd.to_path_buf()
    } else {
        match resolve_safe_path(sanitized_path, cwd, false) {
            Ok(p) => p,
            Err(err) => {
                return ToolResult {
                    result: format!("Search failed to execute: {err}"),
                    is_error: Some(true),
                };
            }
        }
    };

    let results = match search_code_fallback_with_options(
        file_glob_filter.unwrap_or(pattern_str),
        &search_root,
        cwd,
        file_glob_filter,
        options,
    ) {
        Ok(r) => r,
        Err(err) => {
            return ToolResult {
                result: format!("Search failed to execute: {err}"),
                is_error: Some(true),
            };
        }
    };

    if results.is_empty() {
        return ToolResult {
            result: format_no_matches(pattern_str, raw_path),
            is_error: None,
        };
    }

    ToolResult {
        result: format!("Matches for \"{pattern_str}\":\n{}", results.join("\n")),
        is_error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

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
                "locode-search-{label}-{}-{ts}-{seq}",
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
    fn fallback_matches_tokens_and_line_numbers() {
        let tmp = TempDir::new("basic");
        fs::create_dir_all(tmp.path().join("src")).expect("mkdir");
        fs::write(
            tmp.path().join("src/calc.ts"),
            "export function add(a: number, b: number): number {\n  // Target function\n  return a + b;\n}\n",
        )
        .expect("write calc");
        fs::write(
            tmp.path().join("src/other.ts"),
            "export const PI = 3.14159;\n",
        )
        .expect("write other");

        let matches = search_code_fallback("add", tmp.path(), tmp.path(), 100, None)
            .expect("search should succeed");
        assert!(matches
            .iter()
            .any(|m| m.contains("src/calc.ts:1: export function add")));

        let none =
            search_code_fallback("NON_EXISTENT_SYMBOL_XYZ", tmp.path(), tmp.path(), 100, None)
                .expect("search should succeed");
        assert!(none.is_empty());
    }

    #[test]
    fn skips_binary_and_large_files_and_handles_glob_and_zero_matches() {
        let tmp = TempDir::new("bin-large");
        let bin = [0x00, 0x01, 0x02, b'H', b'e', b'l', b'l', b'o'];
        assert!(is_binary_buffer(&bin));

        fs::write(tmp.path().join("binary.dat"), bin).expect("write bin");
        let mut late_bin = b"Hello before nul\n".to_vec();
        late_bin.extend(std::iter::repeat_n(b'A', 1200));
        late_bin.push(0x00);
        late_bin.extend_from_slice(b"Hello after nul\n");
        fs::write(tmp.path().join("late-nul.bin"), late_bin).expect("write late bin");
        fs::write(tmp.path().join("text.txt"), "Hello world in text\n").expect("write txt");
        fs::write(tmp.path().join("huge.txt"), "Hello huge\n".repeat(100)).expect("write huge");

        let res = search_code_with_options(
            &SearchCodeArgs {
                pattern: "Hello".to_string(),
                path: None,
            },
            tmp.path(),
            SearchOptions {
                max_file_bytes: 512,
                ..SearchOptions::default()
            },
        );
        assert_eq!(res.is_error, None);
        assert!(res.result.contains("text.txt:1: Hello world in text"));
        assert!(!res.result.contains("binary.dat"));
        assert!(!res.result.contains("late-nul.bin"));
        assert!(!res.result.contains("huge.txt"));

        let glob_res = search_code_with_options(
            &SearchCodeArgs {
                pattern: "*.txt".to_string(),
                path: None,
            },
            tmp.path(),
            SearchOptions {
                max_file_bytes: 512,
                ..SearchOptions::default()
            },
        );
        assert_eq!(glob_res.is_error, None);
        assert!(glob_res.result.contains("text.txt"));

        let zero_res = search_code(
            &SearchCodeArgs {
                pattern: "NonExistentWord123".to_string(),
                path: None,
            },
            tmp.path(),
        );
        assert_eq!(zero_res.is_error, None);
        assert!(zero_res.result.contains("0 matches found for pattern"));
        assert!(zero_res.result.contains("The query executed properly"));
    }

    #[test]
    fn single_file_search_regex_literal_fallback_ignore_bypass_and_cap() {
        let tmp = TempDir::new("single-file");
        let rel_file = "windows/src/core/protocol.cpp";
        let full_file = tmp.path().join(rel_file);
        fs::create_dir_all(full_file.parent().expect("parent")).expect("mkdir");
        fs::write(
            &full_file,
            [
                "void Protocol::init() {",
                "  // packet header v1",
                "  handlePacket(42);",
                "  parse(foo(bar[baz);",
                "  return;",
                "}",
                "",
            ]
            .join("\n"),
        )
        .expect("write protocol");
        fs::write(
            tmp.path().join("windows/src/core/other.cpp"),
            "void handlePacket(0); // should not appear\n",
        )
        .expect("write other");

        let fb = search_code_fallback("handlePacket", &full_file, tmp.path(), 100, None)
            .expect("single file fallback");
        assert_eq!(
            fb,
            vec!["windows/src/core/protocol.cpp:3: handlePacket(42);"]
        );

        let tool_res = search_code(
            &SearchCodeArgs {
                pattern: "Protocol".to_string(),
                path: Some(rel_file.to_string()),
            },
            tmp.path(),
        );
        assert_eq!(tool_res.is_error, None);
        assert!(tool_res
            .result
            .contains("windows/src/core/protocol.cpp:1: void Protocol::init() {"));
        assert!(!tool_res.result.contains("other.cpp"));

        // Case-insensitive regex
        let rx_res = search_code(
            &SearchCodeArgs {
                pattern: r"PACKET.*\(\d+\)".to_string(),
                path: Some(rel_file.to_string()),
            },
            tmp.path(),
        );
        assert!(rx_res
            .result
            .contains("windows/src/core/protocol.cpp:3: handlePacket(42);"));

        // Invalid regex falls back to literal match
        let lit_res = search_code(
            &SearchCodeArgs {
                pattern: "foo(bar[baz".to_string(),
                path: Some(rel_file.to_string()),
            },
            tmp.path(),
        );
        assert!(lit_res
            .result
            .contains("windows/src/core/protocol.cpp:4: parse(foo(bar[baz);"));

        // Zero matches includes path notice
        let zero = search_code(
            &SearchCodeArgs {
                pattern: "DOES_NOT_EXIST_999".to_string(),
                path: Some(rel_file.to_string()),
            },
            tmp.path(),
        );
        assert!(zero
            .result
            .contains("0 matches found for pattern \"DOES_NOT_EXIST_999\""));
        assert!(zero.result.contains(&format!("in path \"{rel_file}\"")));

        // Gitignored file explicitly targeted is still searched
        fs::write(tmp.path().join(".gitignore"), "ignored.txt\n").expect("write gitignore");
        let ignored = tmp.path().join("ignored.txt");
        fs::write(&ignored, "secret needle line\n").expect("write ignored");
        let ign_res = search_code(
            &SearchCodeArgs {
                pattern: "needle".to_string(),
                path: Some("ignored.txt".to_string()),
            },
            tmp.path(),
        );
        assert!(ign_res.result.contains("ignored.txt:1: secret needle line"));

        // Directory search MUST skip ignored.txt
        let dir_ign = search_code(
            &SearchCodeArgs {
                pattern: "needle".to_string(),
                path: None,
            },
            tmp.path(),
        );
        assert!(!dir_ign.result.contains("ignored.txt"));

        // Glob mismatch vs match on single file
        let mismatch = search_code(
            &SearchCodeArgs {
                pattern: "*.ts".to_string(),
                path: Some("ignored.txt".to_string()),
            },
            tmp.path(),
        );
        assert!(mismatch.result.contains("0 matches found"));
        let glob_ok = search_code(
            &SearchCodeArgs {
                pattern: "*.txt".to_string(),
                path: Some("ignored.txt".to_string()),
            },
            tmp.path(),
        );
        assert!(glob_ok.result.contains("ignored.txt:1: secret needle line"));

        // 100-match cap
        let many = (1..=130)
            .map(|i| format!("match_token line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let many_path = tmp.path().join("many.txt");
        fs::write(&many_path, many).expect("write many");
        let cap_res = search_code(
            &SearchCodeArgs {
                pattern: "match_token".to_string(),
                path: Some("many.txt".to_string()),
            },
            tmp.path(),
        );
        let out_lines: Vec<&str> = cap_res.result.split('\n').collect();
        assert_eq!(out_lines.len(), 102);
        assert!(out_lines[1].contains("many.txt:1: match_token line 1"));
        assert!(out_lines[101].contains("Truncated at 100 matches"));
    }

    #[test]
    fn redacts_secrets_in_sensitive_and_regular_files_and_prevents_oracle_probing() {
        let tmp = TempDir::new("redact");
        let secret_val = ["sk", "ant", "supersecretvalue1234567890"].join("-");
        let db_pass = "TopSecretDbPass99";
        let env_path = tmp.path().join(".env");
        fs::write(
            &env_path,
            format!(
                "ANTHROPIC_API_KEY={secret_val}\nDATABASE_PASSWORD={db_pass}\nAPP_NAME=LocodeApp\n"
            ),
        )
        .expect("write env");
        fs::write(
            tmp.path().join("app.ts"),
            format!("export const token = \"{secret_val}\";\n"),
        )
        .expect("write app");

        // Single-file search in .env redacts values
        let env_res = search_code(
            &SearchCodeArgs {
                pattern: "DATABASE_PASSWORD".to_string(),
                path: Some(".env".to_string()),
            },
            tmp.path(),
        );
        assert_eq!(env_res.is_error, None);
        assert!(!env_res.result.contains(db_pass));
        assert!(env_res.result.contains("[REDACTED_SECRET]"));

        // Oracle probing inside .env must NOT match raw secret
        let oracle = search_code(
            &SearchCodeArgs {
                pattern: db_pass.to_string(),
                path: Some(".env".to_string()),
            },
            tmp.path(),
        );
        assert!(!oracle.result.contains(".env:"));
        assert!(oracle.result.contains("0 matches found"));

        // Regular source file match lines are also scrubbed
        let src_res = search_code(
            &SearchCodeArgs {
                pattern: "token".to_string(),
                path: None,
            },
            tmp.path(),
        );
        assert!(!src_res.result.contains(&secret_val));
        assert!(src_res.result.contains("[REDACTED_SECRET]"));
    }

    #[test]
    fn list_dir_and_find_files_respect_gitignore_and_workspace_bounds() {
        let tmp = TempDir::new("list-find");
        fs::create_dir_all(tmp.path().join("src/nested")).expect("mkdir");
        fs::create_dir_all(tmp.path().join("node_modules/pkg")).expect("mkdir");
        fs::write(
            tmp.path().join("src/nested/item.ts"),
            "export const x = 1;\n",
        )
        .expect("write item");
        fs::write(tmp.path().join("node_modules/pkg/index.js"), "ignored").expect("write nm");
        fs::write(tmp.path().join(".gitignore"), "*.tmp\n").expect("write gitignore");
        fs::write(tmp.path().join("scratch.tmp"), "ignored").expect("write tmp");

        let list_res = list_dir(
            &ListDirArgs {
                path: Some("src/nested".to_string()),
                depth: Some(2),
            },
            tmp.path(),
        );
        assert_eq!(list_res.is_error, None);
        assert!(list_res.result.contains("src/nested/item.ts"));

        let root_list = list_dir(&ListDirArgs::default(), tmp.path());
        assert!(!root_list.result.contains("node_modules"));
        assert!(!root_list.result.contains("scratch.tmp"));

        let found = find_files("*.ts", tmp.path(), tmp.path(), 50).expect("find_files");
        assert_eq!(found, vec!["src/nested/item.ts"]);

        let escape = list_dir(
            &ListDirArgs {
                path: Some("../..".to_string()),
                depth: Some(1),
            },
            tmp.path(),
        );
        assert_eq!(escape.is_error, Some(true));
        assert!(escape.result.contains("Security Violation"));
    }

    #[test]
    fn gitignore_supports_negation_and_anchored_rules() {
        let mut filter = IgnoreFilter::new();
        filter.add_gitignore_content("", "*.out\n!keep.out\n/root-only.txt\n");
        assert!(filter.is_ignored("foo.out", false));
        assert!(!filter.is_ignored("keep.out", false));
        assert!(filter.is_ignored("root-only.txt", false));
        assert!(!filter.is_ignored("sub/root-only.txt", false));
    }
}

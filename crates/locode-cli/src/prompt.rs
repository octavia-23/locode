//! Interactive terminal prompt reader, EOF/Ctrl-C handling, and `@file`/`/` hints (`FP-S58`).
//!
//! Port of `src/ui/prompt.ts`.

#![allow(dead_code)]

use std::io::{self, BufRead, Write};
use std::path::Path;

use crate::commands::SLASH_COMMANDS;
use crate::theme::Theme;

pub const BRACKETED_PASTE_ENABLE: &str = "\x1b[?2004h";
pub const BRACKETED_PASTE_DISABLE: &str = "\x1b[?2004l";
const PASTE_START: &str = "\x1b[200~";
const PASTE_END: &str = "\x1b[201~";

/// Outcome returned from reading a prompt line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptOutcome {
    Line(String),
    Interrupted,
    Eof,
}

/// Active completion trigger detected at the end of a partial prompt buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActiveHint {
    SlashCommand(String),
    FileMention(String),
}

/// Single autocomplete hint suggestion displayed under or beside the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptHint {
    pub trigger: String,
    pub label: String,
    pub description: String,
}

/// Normalizes CRLF/CR line endings to LF.
pub fn normalize_line_endings(input: &str) -> String {
    input.replace("\r\n", "\n").replace('\r', "\n")
}

/// Strips bracketed paste control markers (`\x1b[200~` / `\x1b[201~`).
pub fn strip_bracketed_paste_markers(input: &str) -> String {
    input.replace(PASTE_START, "").replace(PASTE_END, "")
}

/// Reads a single prompt from an arbitrary buffered reader and writer.
///
/// Handles EOF, Ctrl-C (`\x03`), Ctrl-D (`\x04` on empty buffer), and bracketed paste markers.
pub fn read_prompt_from_reader<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    prompt_prefix: &str,
) -> io::Result<PromptOutcome> {
    writer.write_all(prompt_prefix.as_bytes())?;
    writer.flush()?;

    let mut line = String::new();
    let bytes = reader.read_line(&mut line)?;
    if bytes == 0 {
        return Ok(PromptOutcome::Eof);
    }
    if line.contains('\x03') {
        return Ok(PromptOutcome::Interrupted);
    }

    let cleaned = normalize_line_endings(&strip_bracketed_paste_markers(&line));
    let trimmed_end = cleaned.trim_end_matches('\n');
    if trimmed_end == "\x04" || (trimmed_end.is_empty() && cleaned.contains('\x04')) {
        return Ok(PromptOutcome::Eof);
    }
    Ok(PromptOutcome::Line(trimmed_end.to_string()))
}

/// Reads an interactive prompt line from stdin while displaying `prompt_prefix` on stdout.
pub fn read_interactive_prompt(prompt_prefix: &str) -> io::Result<PromptOutcome> {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let stdout = io::stdout();
    let mut writer = stdout.lock();
    read_prompt_from_reader(&mut reader, &mut writer, prompt_prefix)
}

/// Detects whether the user is currently typing a `/` slash command or `@file`/`@folder` mention.
pub fn extract_active_hint_token(input: &str) -> Option<ActiveHint> {
    let trimmed_start = input.trim_start();
    if trimmed_start.starts_with('/') && !trimmed_start.contains(char::is_whitespace) {
        return Some(ActiveHint::SlashCommand(trimmed_start.to_string()));
    }

    let last_token = input.split_whitespace().last()?;
    if let Some(rest) = last_token.strip_prefix('@') {
        return Some(ActiveHint::FileMention(rest.to_string()));
    }
    None
}

/// Returns slash command hints matching the given `/` prefix.
pub fn suggest_slash_hints(prefix: &str) -> Vec<PromptHint> {
    let p = prefix.trim().to_ascii_lowercase();
    let needle = p.strip_prefix('/').unwrap_or(&p);
    SLASH_COMMANDS
        .iter()
        .filter(|spec| {
            let cmd = spec.name.trim_start_matches('/');
            cmd.starts_with(needle)
                || spec
                    .aliases
                    .iter()
                    .any(|a| a.trim_start_matches('/').starts_with(needle))
        })
        .map(|spec| PromptHint {
            trigger: spec.usage.to_string(),
            label: spec.name.to_string(),
            description: spec.description.to_string(),
        })
        .collect()
}

/// Returns workspace `@file` and `@folder/` hints matching `prefix`.
pub fn suggest_file_hints(cwd: &Path, prefix: &str, max_results: usize) -> Vec<PromptHint> {
    if max_results == 0 {
        return Vec::new();
    }

    let normalized = prefix.replace('\\', "/");
    let (dir_rel, name_prefix) = match normalized.rsplit_once('/') {
        Some((dir, rest)) => (dir, rest),
        None => ("", normalized.as_str()),
    };

    let search_dir = if dir_rel.is_empty() {
        cwd.to_path_buf()
    } else {
        cwd.join(dir_rel)
    };

    let Ok(entries) = std::fs::read_dir(&search_dir) else {
        return Vec::new();
    };

    let needle = name_prefix.to_ascii_lowercase();
    let mut results = Vec::new();

    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if matches!(name.as_str(), ".git" | "node_modules" | "target") {
            continue;
        }
        if !needle.is_empty() && !name.to_ascii_lowercase().starts_with(&needle) {
            continue;
        }

        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let rel = if dir_rel.is_empty() {
            name.clone()
        } else {
            format!("{dir_rel}/{name}")
        };
        let suffix = if is_dir { "/" } else { "" };
        results.push(PromptHint {
            trigger: format!("@{rel}{suffix}"),
            label: format!("{name}{suffix}"),
            description: if is_dir { "folder" } else { "file" }.to_string(),
        });
    }

    results.sort_by(|a, b| a.trigger.cmp(&b.trigger));
    results.truncate(max_results);
    results
}

/// Formats autocomplete hints for display below the prompt.
pub fn format_hints(hints: &[PromptHint], theme: &Theme) -> String {
    if hints.is_empty() {
        return String::new();
    }
    let width = hints
        .iter()
        .map(|h| h.trigger.chars().count())
        .max()
        .unwrap_or(10)
        .min(28);
    let mut lines = Vec::new();
    for h in hints {
        lines.push(format!(
            "    {} {}",
            theme.accent(&format!("{:<width$}", h.trigger)),
            theme.muted(&h.description)
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn reads_line_handles_eof_ctrl_c_and_ctrl_d() {
        let mut out = Vec::new();
        let mut r = Cursor::new("hello world\r\n");
        assert_eq!(
            read_prompt_from_reader(&mut r, &mut out, "> ").expect("read ok"),
            PromptOutcome::Line("hello world".to_string())
        );
        assert_eq!(String::from_utf8_lossy(&out), "> ");

        let mut out = Vec::new();
        let mut r = Cursor::new("");
        assert_eq!(
            read_prompt_from_reader(&mut r, &mut out, "> ").expect("eof ok"),
            PromptOutcome::Eof
        );

        let mut out = Vec::new();
        let mut r = Cursor::new("\x03");
        assert_eq!(
            read_prompt_from_reader(&mut r, &mut out, "> ").expect("ctrl-c ok"),
            PromptOutcome::Interrupted
        );

        let mut out = Vec::new();
        let mut r = Cursor::new("\x04");
        assert_eq!(
            read_prompt_from_reader(&mut r, &mut out, "> ").expect("ctrl-d ok"),
            PromptOutcome::Eof
        );
    }

    #[test]
    fn strips_bracketed_paste_markers() {
        let raw = "\x1b[200~line 1\r\nline 2\x1b[201~\n";
        let mut out = Vec::new();
        let mut r = Cursor::new(raw);
        assert_eq!(
            read_prompt_from_reader(&mut r, &mut out, "> ").expect("paste ok"),
            PromptOutcome::Line("line 1".to_string())
        );
        assert_eq!(
            normalize_line_endings(&strip_bracketed_paste_markers(raw)),
            "line 1\nline 2\n"
        );
    }

    #[test]
    fn detects_slash_and_file_hint_tokens() {
        assert_eq!(
            extract_active_hint_token("/mo"),
            Some(ActiveHint::SlashCommand("/mo".to_string()))
        );
        assert_eq!(
            extract_active_hint_token("inspect @src/ma"),
            Some(ActiveHint::FileMention("src/ma".to_string()))
        );
        assert_eq!(extract_active_hint_token("plain prompt"), None);
        assert_eq!(extract_active_hint_token("/model qwen"), None);
    }

    #[test]
    fn suggests_slash_and_file_hints() {
        let slash = suggest_slash_hints("/pr");
        let names: Vec<&str> = slash.iter().map(|h| h.label.as_str()).collect();
        assert!(names.contains(&"/provider"));
        assert!(names.contains(&"/profile"));

        let tmp = std::env::temp_dir().join(format!(
            "locode-prompt-hints-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(tmp.join("src")).expect("create tmp dir");
        std::fs::write(tmp.join("README.md"), "# demo").expect("write file");
        std::fs::write(tmp.join("src/main.rs"), "fn main() {}").expect("write main");

        let root_hints = suggest_file_hints(&tmp, "", 10);
        assert!(root_hints
            .iter()
            .any(|h| h.trigger == "@README.md" && h.description == "file"));
        assert!(root_hints
            .iter()
            .any(|h| h.trigger == "@src/" && h.description == "folder"));

        let nested = suggest_file_hints(&tmp, "src/m", 10);
        assert_eq!(nested.len(), 1);
        assert_eq!(nested[0].trigger, "@src/main.rs");

        let formatted = format_hints(&nested, &Theme::plain());
        assert!(formatted.contains("@src/main.rs"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

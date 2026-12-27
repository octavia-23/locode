//! `@file`, `@folder`, and `/command` mention extraction and resolution.
//!
//! Faithful port of `src/agent/mentions.ts` with workspace path containment
//! via [`crate::security::resolve_safe_path`] and secret redaction via
//! [`crate::secret_redactor`].

use crate::secret_redactor::{is_sensitive_file, redact_sensitive_file_content};
use crate::security::resolve_safe_path;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

const MAX_FILE_MENTION_LINES: usize = 600;
const MAX_FOLDER_ENTRIES: usize = 100;

static FILE_MENTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"@(?:"([^"]+)"|([a-zA-Z0-9_\-./\\]+\.[a-zA-Z0-9]+))"#).expect("static regex")
});
static GENERAL_MENTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:^|[\s(\[])@(?:"([^"]+)"|([a-zA-Z0-9_\-./\\]+))"#).expect("static regex")
});
static SLASH_COMMAND_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^/([a-zA-Z][a-zA-Z0-9_-]*)(?:\s+(.*))?$").expect("static regex"));

/// Output of resolving `@file` (and optionally `@folder`) mentions in a prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MentionResolution {
    pub processed_prompt: String,
    pub injected_files: Vec<String>,
    pub context_block: String,
}

/// Parsed leading `/command [args]` invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlashCommandMention {
    pub command: String,
    pub args: String,
}

/// All structured mentions extracted from a raw user prompt.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExtractedMentions {
    pub files_or_folders: Vec<String>,
    pub slash_command: Option<SlashCommandMention>,
}

/// Extracts a leading `/command [args]` mention if present.
pub fn extract_slash_command(prompt: &str) -> Option<SlashCommandMention> {
    let trimmed = prompt.trim();
    let caps = SLASH_COMMAND_RE.captures(trimmed)?;
    let command = caps.get(1)?.as_str().to_ascii_lowercase();
    let args = caps
        .get(2)
        .map(|m| m.as_str().trim().to_string())
        .unwrap_or_default();
    Some(SlashCommandMention { command, args })
}

/// Extracts unique `@file`, `@folder`, and optional leading `/command` mentions from `prompt`.
pub fn extract_mentions(prompt: &str) -> ExtractedMentions {
    let mut seen = HashSet::new();
    let mut files_or_folders = Vec::new();
    for caps in GENERAL_MENTION_RE.captures_iter(prompt) {
        let Some(raw) = caps.get(1).or_else(|| caps.get(2)).map(|m| m.as_str()) else {
            continue;
        };
        if !raw.is_empty() && seen.insert(raw.to_string()) {
            files_or_folders.push(raw.to_string());
        }
    }
    ExtractedMentions {
        files_or_folders,
        slash_command: extract_slash_command(prompt),
    }
}

fn is_binary_secret_ext(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some("pkcs12" | "p12" | "pfx" | "jks" | "keystore" | "kdbx" | "der" | "ovpn")
    )
}

fn format_file_block(rel_path: &str, full_path: &Path) -> Option<String> {
    if is_binary_secret_ext(rel_path) || is_binary_secret_ext(&full_path.to_string_lossy()) {
        return None;
    }
    let meta = fs::metadata(full_path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mut content = fs::read_to_string(full_path).ok()?;
    if is_sensitive_file(rel_path) || is_sensitive_file(&full_path.to_string_lossy()) {
        content = redact_sensitive_file_content(rel_path, &content);
    }

    let lines: Vec<&str> = content.split('\n').collect();
    let truncated = lines
        .iter()
        .take(MAX_FILE_MENTION_LINES)
        .copied()
        .collect::<Vec<_>>()
        .join("\n");
    let note = if lines.len() > MAX_FILE_MENTION_LINES {
        format!(
            "\n... [truncated {} lines]",
            lines.len() - MAX_FILE_MENTION_LINES
        )
    } else {
        String::new()
    };

    Some(format!("### File: {rel_path}\n```\n{truncated}{note}\n```"))
}

fn format_folder_block(rel_path: &str, full_path: &Path) -> Option<String> {
    let meta = fs::metadata(full_path).ok()?;
    if !meta.is_dir() {
        return None;
    }
    let read = fs::read_dir(full_path).ok()?;
    let mut entries = Vec::new();
    let mut total = 0usize;
    for entry in read.filter_map(Result::ok) {
        total += 1;
        if entries.len() >= MAX_FOLDER_ENTRIES {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let suffix = entry
            .file_type()
            .ok()
            .filter(|ft| ft.is_dir())
            .map(|_| "/")
            .unwrap_or("");
        entries.push(format!("{name}{suffix}"));
    }
    entries.sort();
    let note = if total > MAX_FOLDER_ENTRIES {
        format!("\n... [truncated {} entries]", total - MAX_FOLDER_ENTRIES)
    } else {
        String::new()
    };
    Some(format!(
        "### Folder: {rel_path}\n```\n{}{note}\n```",
        entries.join("\n")
    ))
}

/// Resolves `@file` mentions within `cwd`, capping each file at 600 lines and redacting secrets.
/// Paths escaping `cwd` (traversal or symlinks) and unredactable binary secrets are ignored.
///
/// Matches `resolveFileMentions` in `src/agent/mentions.ts`.
pub fn resolve_file_mentions(prompt: &str, cwd: &Path) -> MentionResolution {
    let mut seen = HashSet::new();
    let mut matches = Vec::new();

    for caps in FILE_MENTION_RE.captures_iter(prompt) {
        let Some(raw) = caps.get(1).or_else(|| caps.get(2)).map(|m| m.as_str()) else {
            continue;
        };
        if !raw.is_empty() && seen.insert(raw.to_string()) {
            matches.push(raw.to_string());
        }
    }

    if matches.is_empty() {
        return MentionResolution {
            processed_prompt: prompt.to_string(),
            injected_files: Vec::new(),
            context_block: String::new(),
        };
    }

    let mut injected_files = Vec::new();
    let mut blocks = Vec::new();

    for rel_path in matches {
        let Ok(full_path) = resolve_safe_path(&rel_path, cwd, false) else {
            continue;
        };
        if let Some(block) = format_file_block(&rel_path, &full_path) {
            blocks.push(block);
            injected_files.push(rel_path);
        }
    }

    let context_block = if blocks.is_empty() {
        String::new()
    } else {
        format!("\n\n[Referenced Files Context]:\n{}\n", blocks.join("\n\n"))
    };

    MentionResolution {
        processed_prompt: format!("{prompt}{context_block}"),
        injected_files,
        context_block,
    }
}

/// Resolves both `@file` and `@folder` mentions within `cwd`.
pub fn resolve_mentions(prompt: &str, cwd: &Path) -> MentionResolution {
    let extracted = extract_mentions(prompt);
    if extracted.files_or_folders.is_empty() {
        return MentionResolution {
            processed_prompt: prompt.to_string(),
            injected_files: Vec::new(),
            context_block: String::new(),
        };
    }

    let mut injected = Vec::new();
    let mut blocks = Vec::new();

    for rel_path in extracted.files_or_folders {
        let Ok(full_path) = resolve_safe_path(&rel_path, cwd, false) else {
            continue;
        };
        if let Some(block) = format_file_block(&rel_path, &full_path) {
            blocks.push(block);
            injected.push(rel_path);
        } else if let Some(block) = format_folder_block(&rel_path, &full_path) {
            blocks.push(block);
            injected.push(rel_path);
        }
    }

    let context_block = if blocks.is_empty() {
        String::new()
    } else {
        format!("\n\n[Referenced Files Context]:\n{}\n", blocks.join("\n\n"))
    };

    MentionResolution {
        processed_prompt: format!("{prompt}{context_block}"),
        injected_files: injected,
        context_block,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secret_redactor::REDACTED_SECRET;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-mentions-test-{label}-{}-{nonce}",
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
    fn resolves_file_mention_correctly() {
        let tmp = TempDir::new("file");
        fs::write(
            tmp.path().join("sample.txt"),
            "const value = 42;\nexport default value;",
        )
        .expect("write sample");

        let prompt = "Can you review @sample.txt and improve it?";
        let res = resolve_file_mentions(prompt, tmp.path());

        assert_eq!(res.injected_files, vec!["sample.txt"]);
        assert!(res.processed_prompt.contains("### File: sample.txt"));
        assert!(res.processed_prompt.contains("const value = 42;"));
    }

    #[test]
    fn ignores_non_existent_and_traversal_mentions() {
        let tmp = TempDir::new("escape");
        let outside = TempDir::new("outside");
        fs::write(outside.path().join("secret.txt"), "top secret").expect("write outside");

        let res = resolve_file_mentions("Check @nonexistent.js", tmp.path());
        assert!(res.injected_files.is_empty());
        assert_eq!(res.context_block, "");

        let traversal = resolve_file_mentions(
            &format!(
                "Read @../{}/secret.txt",
                outside.path().file_name().expect("name").to_string_lossy()
            ),
            tmp.path(),
        );
        assert!(traversal.injected_files.is_empty());
        assert!(!traversal.processed_prompt.contains("top secret"));
    }

    #[test]
    fn redacts_sensitive_files_and_truncates_long_files() {
        let tmp = TempDir::new("redact");
        fs::write(
            tmp.path().join(".env"),
            "API_KEY=sk-proj-1234567890abcdefghijklmnop\nDEBUG=true\n",
        )
        .expect("write env");
        fs::write(tmp.path().join("key.p12"), [0u8, 1, 2, 3]).expect("write p12");

        let long_content = (1..=650)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(tmp.path().join("long.txt"), long_content).expect("write long");

        let res = resolve_file_mentions("Inspect @\".env\" @key.p12 @long.txt", tmp.path());
        assert!(res.injected_files.contains(&".env".to_string()));
        assert!(res.injected_files.contains(&"long.txt".to_string()));
        assert!(!res.injected_files.contains(&"key.p12".to_string()));
        assert!(!res.context_block.contains("sk-proj-1234567890"));
        assert!(res.context_block.contains(REDACTED_SECRET));
        assert!(res.context_block.contains("... [truncated 50 lines]"));
    }

    #[test]
    fn resolves_folder_and_slash_command_mentions() {
        let tmp = TempDir::new("folder");
        let sub = tmp.path().join("src");
        fs::create_dir_all(&sub).expect("mkdir src");
        fs::write(sub.join("lib.rs"), "pub fn ok() {}").expect("write lib");
        fs::write(sub.join("main.rs"), "fn main() {}").expect("write main");

        let extracted = extract_mentions("/review look at @src and @src/lib.rs");
        assert_eq!(
            extracted.slash_command,
            Some(SlashCommandMention {
                command: "review".to_string(),
                args: "look at @src and @src/lib.rs".to_string(),
            })
        );
        assert_eq!(extracted.files_or_folders, vec!["src", "src/lib.rs"]);

        let resolved = resolve_mentions("Inspect @src", tmp.path());
        assert_eq!(resolved.injected_files, vec!["src"]);
        assert!(resolved.context_block.contains("### Folder: src"));
        assert!(resolved.context_block.contains("lib.rs"));
        assert!(resolved.context_block.contains("main.rs"));
    }
}

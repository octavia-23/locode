//! Faithful port of `desktop/prompts.ts`: 6 built-in prompt templates,
//! custom CRUD with strict validation & caps (200 / 4 MiB), atomic writes,
//! built-in pin overrides, duplication, and safe single-pass `{{var}}` rendering.

use crate::memory::{generate_uuid_v4, now_millis};
use crate::util::write_file_atomic;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use thiserror::Error;

pub const PROMPT_CATEGORIES: [&str; 7] = [
    "Review",
    "Refactor",
    "Debug",
    "Test",
    "Architecture",
    "Explain",
    "Custom",
];
pub const PROMPT_VARIABLES: [&str; 4] = ["file", "selection", "diff", "cwd"];

const MAX_USER_TEMPLATES: usize = 200;
const MAX_TITLE_LEN: usize = 120;
const MAX_DESCRIPTION_LEN: usize = 300;
const MAX_CONTENT_LEN: usize = 32_000;
const MAX_STORE_BYTES: usize = 4 * 1024 * 1024;

static PROMPTS_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Error)]
pub enum PromptError {
    #[error("{label} is required.")]
    Required { label: &'static str },
    #[error("{label} exceeds maximum length ({max_len} chars).")]
    TooLong { label: &'static str, max_len: usize },
    #[error("Built-in templates are read-only. Duplicate it to customize.")]
    BuiltInReadOnly,
    #[error("Built-in templates cannot be deleted.")]
    BuiltInCannotDelete,
    #[error("Template not found.")]
    NotFound,
    #[error("Maximum number of custom templates reached ({MAX_USER_TEMPLATES}).")]
    MaxTemplatesReached,
    #[error("Prompt templates storage limit exceeded.")]
    StorageLimitExceeded,
    #[error("Prompt templates store is corrupt or unreadable: {0}")]
    Corrupt(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PromptCategory {
    Review,
    Refactor,
    Debug,
    Test,
    Architecture,
    Explain,
    #[default]
    Custom,
}

impl PromptCategory {
    pub fn from_opt_str(value: Option<&str>) -> Self {
        match value {
            Some("Review") => Self::Review,
            Some("Refactor") => Self::Refactor,
            Some("Debug") => Self::Debug,
            Some("Test") => Self::Test,
            Some("Architecture") => Self::Architecture,
            Some("Explain") => Self::Explain,
            _ => Self::Custom,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptTemplate {
    pub id: String,
    pub title: String,
    pub category: PromptCategory,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub content: String,
    pub pinned: bool,
    pub built_in: bool,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Default)]
pub struct SavePromptTemplateInput {
    pub id: Option<String>,
    pub title: String,
    pub category: Option<PromptCategory>,
    pub description: Option<String>,
    pub content: String,
    pub pinned: Option<bool>,
}

#[derive(Debug, Clone, Default)]
pub struct RenderPromptVars {
    pub file: Option<String>,
    pub selection: Option<String>,
    pub diff: Option<String>,
    pub cwd: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedStore {
    version: u32,
    templates: Vec<PromptTemplate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pinned_built_ins: Option<Vec<String>>,
}

impl Default for PersistedStore {
    fn default() -> Self {
        Self {
            version: 1,
            templates: Vec::new(),
            pinned_built_ins: None,
        }
    }
}

fn built_in_templates() -> Vec<PromptTemplate> {
    vec![
        PromptTemplate {
            id: "builtin-explain-code".to_string(),
            title: "Explain code".to_string(),
            category: PromptCategory::Explain,
            description: Some(
                "Walk through how the active file or selection works and highlight edge cases."
                    .to_string(),
            ),
            content: "Explain clearly how {{file}} works. Focus on data flow, invariants, and any subtle edge cases.\n\n{{selection}}".to_string(),
            pinned: true,
            built_in: true,
            created_at: 0,
            updated_at: 0,
        },
        PromptTemplate {
            id: "builtin-review-bugs".to_string(),
            title: "Review for bugs".to_string(),
            category: PromptCategory::Review,
            description: Some(
                "Check the selection or diff for correctness, security, and regression risks."
                    .to_string(),
            ),
            content: "Review {{file}} for concrete bugs, race conditions, security flaws, and missing edge-case checks. Cite exact lines and propose minimal root-cause fixes.\n\n{{diff}}\n{{selection}}".to_string(),
            pinned: true,
            built_in: true,
            created_at: 0,
            updated_at: 0,
        },
        PromptTemplate {
            id: "builtin-write-tests".to_string(),
            title: "Write tests".to_string(),
            category: PromptCategory::Test,
            description: Some(
                "Add focused invariant and edge-case tests matching repository conventions."
                    .to_string(),
            ),
            content: "Write thorough tests for {{file}} covering happy paths, error handling, boundary cases, and regressions. Match the test runner and conventions in {{cwd}}.\n\n{{selection}}".to_string(),
            pinned: false,
            built_in: true,
            created_at: 0,
            updated_at: 0,
        },
        PromptTemplate {
            id: "builtin-refactor-cleanly".to_string(),
            title: "Refactor cleanly".to_string(),
            category: PromptCategory::Refactor,
            description: Some(
                "Improve readability and modularity without changing external behavior.".to_string(),
            ),
            content: "Refactor {{file}} to simplify structure and remove duplication while preserving public behavior and types. Run relevant checks after editing.\n\n{{selection}}".to_string(),
            pinned: false,
            built_in: true,
            created_at: 0,
            updated_at: 0,
        },
        PromptTemplate {
            id: "builtin-debug-failure".to_string(),
            title: "Debug failure".to_string(),
            category: PromptCategory::Debug,
            description: Some(
                "Diagnose root cause of a crash, test failure, or wrong output before editing."
                    .to_string(),
            ),
            content: "Diagnose the root cause of the failure involving {{file}}. Trace state transitions from first principles, propose the fix, and verify with tests.\n\n{{selection}}".to_string(),
            pinned: false,
            built_in: true,
            created_at: 0,
            updated_at: 0,
        },
        PromptTemplate {
            id: "builtin-summarize-diff".to_string(),
            title: "Summarize diff".to_string(),
            category: PromptCategory::Architecture,
            description: Some(
                "Produce a crisp summary of the current changes, risks, and follow-up checks."
                    .to_string(),
            ),
            content: "Summarize the current diff in {{cwd}} grouped by behavior change, risk level, and recommended verification steps.\n\n{{diff}}".to_string(),
            pinned: false,
            built_in: true,
            created_at: 0,
            updated_at: 0,
        },
    ]
}

fn store_file(data_dir: &Path) -> PathBuf {
    data_dir.join("prompts").join("templates.json")
}

fn validate_text(
    raw: &str,
    label: &'static str,
    max_len: usize,
    allow_empty: bool,
) -> Result<String, PromptError> {
    let trimmed = raw.trim();
    if !allow_empty && trimmed.is_empty() {
        return Err(PromptError::Required { label });
    }
    if raw.chars().count() > max_len {
        return Err(PromptError::TooLong { label, max_len });
    }
    Ok(trimmed.to_string())
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].to_string(),
        None => s.to_string(),
    }
}

fn sanitize_stored_template(raw: &serde_json::Value) -> Option<PromptTemplate> {
    let obj = raw.as_object()?;
    let id = obj.get("id")?.as_str()?.trim();
    if id.is_empty() || id.starts_with("builtin-") {
        return None;
    }
    let title = obj.get("title")?.as_str()?.trim();
    if title.is_empty() || title.chars().count() > MAX_TITLE_LEN {
        return None;
    }
    let content = obj.get("content")?.as_str()?;
    if content.trim().is_empty() || content.chars().count() > MAX_CONTENT_LEN {
        return None;
    }
    let description = obj
        .get("description")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(s, MAX_DESCRIPTION_LEN));
    let category = PromptCategory::from_opt_str(obj.get("category").and_then(|v| v.as_str()));
    let pinned = obj.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false);
    let now = now_millis();
    let created_at = obj.get("createdAt").and_then(|v| v.as_u64()).unwrap_or(now);
    let updated_at = obj.get("updatedAt").and_then(|v| v.as_u64()).unwrap_or(now);

    Some(PromptTemplate {
        id: truncate_chars(id, 80),
        title: title.to_string(),
        category,
        description,
        content: content.to_string(),
        pinned,
        built_in: false,
        created_at,
        updated_at,
    })
}

fn read_store(data_dir: &Path) -> Result<PersistedStore, PromptError> {
    let path = store_file(data_dir);
    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(PersistedStore::default());
        }
        Err(err) => return Err(PromptError::Io(err)),
    };
    if meta.len() > MAX_STORE_BYTES as u64 {
        return Err(PromptError::StorageLimitExceeded);
    }
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(PersistedStore::default());
        }
        Err(err) => return Err(PromptError::Io(err)),
    };
    if raw.len() > MAX_STORE_BYTES {
        return Err(PromptError::StorageLimitExceeded);
    }
    let parsed = serde_json::from_str::<serde_json::Value>(&raw)?;
    let Some(obj) = parsed.as_object() else {
        return Err(PromptError::Corrupt(
            "expected top-level JSON object".to_string(),
        ));
    };
    let Some(arr) = obj.get("templates").and_then(|v| v.as_array()) else {
        return Err(PromptError::Corrupt(
            "missing templates array in prompt store".to_string(),
        ));
    };

    let mut templates = Vec::new();
    let mut seen = HashSet::new();
    for item in arr {
        let Some(clean) = sanitize_stored_template(item) else {
            continue;
        };
        if !seen.insert(clean.id.clone()) {
            continue;
        }
        templates.push(clean);
        if templates.len() >= MAX_USER_TEMPLATES {
            break;
        }
    }

    let pinned_built_ins = obj
        .get("pinnedBuiltIns")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect()
        });

    Ok(PersistedStore {
        version: 1,
        templates,
        pinned_built_ins,
    })
}

fn write_store(data_dir: &Path, store: &PersistedStore) -> Result<(), PromptError> {
    let bytes = serde_json::to_vec_pretty(store)?;
    if bytes.len() > MAX_STORE_BYTES {
        return Err(PromptError::StorageLimitExceeded);
    }
    let path = store_file(data_dir);
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        use std::os::unix::fs::PermissionsExt;
        fs::create_dir_all(parent)?;
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }
    write_file_atomic(&path, &bytes, true)?;
    Ok(())
}

fn build_effective_list(store: &PersistedStore) -> Vec<PromptTemplate> {
    let pinned_override: Option<HashSet<&str>> = store
        .pinned_built_ins
        .as_ref()
        .map(|list| list.iter().map(String::as_str).collect());

    let mut combined: Vec<PromptTemplate> = built_in_templates()
        .into_iter()
        .map(|mut tpl| {
            if let Some(ref set) = pinned_override {
                tpl.pinned = set.contains(tpl.id.as_str());
            }
            tpl
        })
        .collect();
    combined.extend(store.templates.iter().cloned());

    combined.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| b.built_in.cmp(&a.built_in))
            .then_with(|| b.updated_at.cmp(&a.updated_at))
            .then_with(|| a.title.to_lowercase().cmp(&b.title.to_lowercase()))
    });
    combined
}

fn is_valid_custom_id(id: &str) -> bool {
    (4..=80).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn list_prompt_templates(data_dir: &Path) -> Vec<PromptTemplate> {
    let _guard = PROMPTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let store = read_store(data_dir).unwrap_or_default();
    build_effective_list(&store)
}

fn save_prompt_template_locked(
    data_dir: &Path,
    input: SavePromptTemplateInput,
) -> Result<PromptTemplate, PromptError> {
    let title = validate_text(&input.title, "Template title", MAX_TITLE_LEN, false)?;
    let content = validate_text(&input.content, "Template content", MAX_CONTENT_LEN, false)?;
    let description = match &input.description {
        Some(raw) => {
            let clean = validate_text(raw, "Template description", MAX_DESCRIPTION_LEN, true)?;
            (!clean.is_empty()).then_some(clean)
        }
        None => None,
    };

    if input
        .id
        .as_deref()
        .is_some_and(|id| id.starts_with("builtin-"))
    {
        return Err(PromptError::BuiltInReadOnly);
    }

    let mut store = read_store(data_dir)?;
    let now = now_millis();

    if let Some(ref raw_id) = input.id {
        let trimmed_id = raw_id.trim();
        if !trimmed_id.is_empty() {
            if let Some(current) = store.templates.iter_mut().find(|t| t.id == trimmed_id) {
                current.title = title;
                if let Some(cat) = input.category {
                    current.category = cat;
                }
                if input.description.is_some() {
                    current.description = description;
                }
                current.content = content;
                if let Some(p) = input.pinned {
                    current.pinned = p;
                }
                current.built_in = false;
                current.updated_at = now;
                let updated = current.clone();
                write_store(data_dir, &store)?;
                return Ok(updated);
            }
        }
    }

    if store.templates.len() >= MAX_USER_TEMPLATES {
        return Err(PromptError::MaxTemplatesReached);
    }

    let id = match input.id.as_deref().map(str::trim) {
        Some(cand) if is_valid_custom_id(cand) => cand.to_string(),
        _ => format!("tpl-{}", generate_uuid_v4()),
    };

    let created = PromptTemplate {
        id,
        title,
        category: input.category.unwrap_or_default(),
        description,
        content,
        pinned: input.pinned.unwrap_or(false),
        built_in: false,
        created_at: now,
        updated_at: now,
    };
    store.templates.push(created.clone());
    write_store(data_dir, &store)?;
    Ok(created)
}

pub fn save_prompt_template(
    data_dir: &Path,
    input: SavePromptTemplateInput,
) -> Result<PromptTemplate, PromptError> {
    let _guard = PROMPTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    save_prompt_template_locked(data_dir, input)
}

pub fn delete_prompt_template(data_dir: &Path, id: &str) -> Result<bool, PromptError> {
    let _guard = PROMPTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err(PromptError::Required {
            label: "Template ID",
        });
    }
    if trimmed.starts_with("builtin-") {
        return Err(PromptError::BuiltInCannotDelete);
    }
    let mut store = read_store(data_dir)?;
    let before = store.templates.len();
    store.templates.retain(|t| t.id != trimmed);
    if store.templates.len() == before {
        return Ok(false);
    }
    write_store(data_dir, &store)?;
    Ok(true)
}

pub fn duplicate_prompt_template(data_dir: &Path, id: &str) -> Result<PromptTemplate, PromptError> {
    let _guard = PROMPTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err(PromptError::Required {
            label: "Template ID",
        });
    }
    let store = read_store(data_dir)?;
    let source = build_effective_list(&store)
        .into_iter()
        .find(|t| t.id == trimmed)
        .ok_or(PromptError::NotFound)?;

    save_prompt_template_locked(
        data_dir,
        SavePromptTemplateInput {
            id: None,
            title: truncate_chars(&format!("{} (Copy)", source.title), MAX_TITLE_LEN),
            category: Some(source.category),
            description: source.description,
            content: source.content,
            pinned: Some(false),
        },
    )
}

pub fn toggle_pin_prompt_template(
    data_dir: &Path,
    id: &str,
    pinned: Option<bool>,
) -> Result<PromptTemplate, PromptError> {
    let _guard = PROMPTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let target_id = id.trim();
    if target_id.is_empty() {
        return Err(PromptError::Required {
            label: "Template ID",
        });
    }
    let mut store = read_store(data_dir)?;
    let built_ins = built_in_templates();

    if let Some(mut bi) = built_ins.into_iter().find(|t| t.id == target_id) {
        let mut current_set: HashSet<String> = match store.pinned_built_ins {
            Some(ref list) => list.iter().cloned().collect(),
            None => built_in_templates()
                .into_iter()
                .filter(|t| t.pinned)
                .map(|t| t.id)
                .collect(),
        };
        let next_pinned = pinned.unwrap_or(!current_set.contains(target_id));
        if next_pinned {
            current_set.insert(target_id.to_string());
        } else {
            current_set.remove(target_id);
        }
        let mut sorted: Vec<String> = current_set.into_iter().collect();
        sorted.sort();
        store.pinned_built_ins = Some(sorted);
        write_store(data_dir, &store)?;
        bi.pinned = next_pinned;
        return Ok(bi);
    }

    let current = store
        .templates
        .iter_mut()
        .find(|t| t.id == target_id)
        .ok_or(PromptError::NotFound)?;
    current.pinned = pinned.unwrap_or(!current.pinned);
    current.updated_at = now_millis();
    let updated = current.clone();
    write_store(data_dir, &store)?;
    Ok(updated)
}

/// Safely substitutes `{{file}}`, `{{selection}}`, `{{diff}}`, and `{{cwd}}`
/// placeholders in a single pass without executing code or recursively expanding values.
pub fn render_prompt_template(content: &str, vars: &RenderPromptVars) -> String {
    let mut out = String::with_capacity(content.len());
    let mut rest = content;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("}}") else {
            out.push_str(&rest[open..]);
            return out;
        };
        let inner = &after_open[..close];
        let key = inner.trim();
        let replacement = match key {
            "file" => Some(vars.file.as_deref().unwrap_or("")),
            "selection" => Some(vars.selection.as_deref().unwrap_or("")),
            "diff" => Some(vars.diff.as_deref().unwrap_or("")),
            "cwd" => Some(vars.cwd.as_deref().unwrap_or("")),
            _ => None,
        };
        if let Some(val) = replacement {
            out.push_str(val);
            rest = &after_open[close + 2..];
        } else {
            out.push_str("{{");
            rest = after_open;
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::next_entropy_bytes;
    use crate::util::hex_encode;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(prefix: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "{prefix}-{}",
                &hex_encode(&next_entropy_bytes())[..12]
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
    fn builtins_protection_pin_override_and_duplicate() {
        let data = TempDir::new("locode-prompts");
        let initial = list_prompt_templates(data.path());
        assert!(initial.len() >= 6);
        assert!(initial.iter().all(|p| p.built_in));
        assert!(initial.iter().any(|p| p.id == "builtin-explain-code"));

        assert!(matches!(
            delete_prompt_template(data.path(), "builtin-explain-code"),
            Err(PromptError::BuiltInCannotDelete)
        ));
        assert!(matches!(
            save_prompt_template(
                data.path(),
                SavePromptTemplateInput {
                    id: Some("builtin-explain-code".to_string()),
                    title: "Hack".to_string(),
                    content: "Nope".to_string(),
                    ..Default::default()
                }
            ),
            Err(PromptError::BuiltInReadOnly)
        ));

        let unpinned = toggle_pin_prompt_template(data.path(), "builtin-explain-code", Some(false))
            .expect("unpin");
        assert!(!unpinned.pinned);
        let after = list_prompt_templates(data.path());
        assert_eq!(
            after
                .iter()
                .find(|p| p.id == "builtin-explain-code")
                .map(|p| p.pinned),
            Some(false)
        );

        let copy =
            duplicate_prompt_template(data.path(), "builtin-review-bugs").expect("duplicate");
        assert!(!copy.built_in);
        assert!(copy.title.contains("(Copy)"));
        assert_eq!(copy.category, PromptCategory::Review);
        assert!(delete_prompt_template(data.path(), &copy.id).expect("del"));
        assert!(!delete_prompt_template(data.path(), &copy.id).expect("del2"));
    }

    #[test]
    fn crud_validation_and_corrupt_file_recovery() {
        let data = TempDir::new("locode-prompts-crud");
        let prompts_dir = data.path().join("prompts");
        fs::create_dir_all(&prompts_dir).expect("mkdir");
        fs::write(prompts_dir.join("templates.json"), "{broken json").expect("write corrupt");

        let recovered = list_prompt_templates(data.path());
        assert!(recovered.len() >= 6);
        assert!(save_prompt_template(
            data.path(),
            SavePromptTemplateInput {
                title: "Blocked".to_string(),
                content: "Body".to_string(),
                ..Default::default()
            }
        )
        .is_err());
        assert_eq!(
            fs::read_to_string(prompts_dir.join("templates.json")).expect("read corrupt"),
            "{broken json"
        );
        fs::remove_file(prompts_dir.join("templates.json")).expect("explicit remove");

        assert!(matches!(
            save_prompt_template(
                data.path(),
                SavePromptTemplateInput {
                    title: String::new(),
                    content: "ok".to_string(),
                    ..Default::default()
                }
            ),
            Err(PromptError::Required { .. })
        ));
        assert!(matches!(
            save_prompt_template(
                data.path(),
                SavePromptTemplateInput {
                    title: "ok".to_string(),
                    content: "   ".to_string(),
                    ..Default::default()
                }
            ),
            Err(PromptError::Required { .. })
        ));
        assert!(matches!(
            save_prompt_template(
                data.path(),
                SavePromptTemplateInput {
                    title: "x".repeat(130),
                    content: "ok".to_string(),
                    ..Default::default()
                }
            ),
            Err(PromptError::TooLong { .. })
        ));
        assert!(matches!(
            save_prompt_template(
                data.path(),
                SavePromptTemplateInput {
                    title: "big".to_string(),
                    content: "x".repeat(33_000),
                    ..Default::default()
                }
            ),
            Err(PromptError::TooLong { .. })
        ));

        let created = save_prompt_template(
            data.path(),
            SavePromptTemplateInput {
                title: "Perf audit".to_string(),
                category: Some(PromptCategory::Architecture),
                description: Some("Check memory and hot paths".to_string()),
                content: "Audit {{file}} in {{cwd}}:\n{{selection}}".to_string(),
                pinned: Some(false),
                id: None,
            },
        )
        .expect("create");
        assert!(!created.built_in);
        assert_eq!(created.category, PromptCategory::Architecture);

        let updated = save_prompt_template(
            data.path(),
            SavePromptTemplateInput {
                id: Some(created.id.clone()),
                title: "Perf & memory audit".to_string(),
                category: Some(PromptCategory::Debug),
                description: None,
                content: "Check {{file}}".to_string(),
                pinned: None,
            },
        )
        .expect("update");
        assert_eq!(updated.id, created.id);
        assert_eq!(updated.title, "Perf & memory audit");
        assert_eq!(updated.category, PromptCategory::Debug);
        assert_eq!(
            updated.description.as_deref(),
            Some("Check memory and hot paths")
        );

        let pinned = toggle_pin_prompt_template(data.path(), &created.id, None).expect("pin");
        assert!(pinned.pinned);
        assert!(list_prompt_templates(data.path())
            .iter()
            .any(|p| p.id == created.id && p.pinned));
    }

    #[test]
    fn render_substitutes_known_vars_without_recursive_expansion() {
        let rendered = render_prompt_template(
            "File: {{file}} | CWD: {{ cwd }}\nSel:\n{{selection}}\nDiff:\n{{diff}}\nUnknown: {{env}}",
            &RenderPromptVars {
                file: Some("src/app.ts".to_string()),
                cwd: Some("C:\\repo".to_string()),
                selection: Some("{{diff}} literal".to_string()),
                diff: Some("+const x = 1".to_string()),
            },
        );
        assert_eq!(
            rendered,
            "File: src/app.ts | CWD: C:\\repo\nSel:\n{{diff}} literal\nDiff:\n+const x = 1\nUnknown: {{env}}"
        );
    }

    #[test]
    fn corrupt_store_is_not_wiped_and_edit_with_none_category_preserves_existing() {
        let corrupt = TempDir::new("locode-prompts-preserve-corrupt");
        let path = store_file(corrupt.path());
        fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        fs::write(&path, "{corrupt json").expect("write corrupt");
        assert!(save_prompt_template(
            corrupt.path(),
            SavePromptTemplateInput {
                title: "Test".to_string(),
                content: "Body".to_string(),
                ..Default::default()
            }
        )
        .is_err());
        assert_eq!(fs::read_to_string(&path).expect("read"), "{corrupt json");

        let valid = TempDir::new("locode-prompts-keep-category");
        let created = save_prompt_template(
            valid.path(),
            SavePromptTemplateInput {
                title: "Arch".to_string(),
                category: Some(PromptCategory::Architecture),
                content: "Review design".to_string(),
                ..Default::default()
            },
        )
        .expect("create");
        let edited = save_prompt_template(
            valid.path(),
            SavePromptTemplateInput {
                id: Some(created.id.clone()),
                title: "Arch v2".to_string(),
                category: None,
                content: "Review design v2".to_string(),
                ..Default::default()
            },
        )
        .expect("edit");
        assert_eq!(edited.category, PromptCategory::Architecture);
    }
}

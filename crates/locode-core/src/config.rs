//! Configuration, `.env` loading, API key helpers, and OpenCode compatibility.
//!
//! Faithful port of `src/utils/config.ts`.

use crate::types::ProviderType;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Known API key environment variables whose empty/whitespace-only entries are discarded.
pub const KNOWN_API_KEY_ENV_VARS: &[&str] = &[
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
    "NVIDIA_API_KEY",
    "NVAPI_KEY",
    "APINEX_API_KEY",
    "APINEX_KEY",
];

/// Errors produced while reading or persisting configuration files.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("could not determine user home directory")]
    HomeDirUnavailable,
    #[error("invalid environment variable name: {0:?}")]
    InvalidEnvKeyName(String),
    #[error("environment value for {0} must not contain CR or LF characters")]
    InvalidEnvValue(String),
    #[error("I/O error for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid JSON in {path}: {source}")]
    InvalidJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
}

/// Custom provider/model definition loaded from `opencode.json` or `~/.locode/config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalModelConfig {
    pub provider_name: String,
    pub model_id: String,
    pub display_name: Option<String>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub context_limit: Option<u64>,
    pub output_limit: Option<u64>,
}

/// Resolves the current user's home directory from standard environment variables.
pub fn home_dir() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(home));
    }
    if let Some(profile) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(profile));
    }
    match (
        std::env::var_os("HOMEDRIVE").filter(|v| !v.is_empty()),
        std::env::var_os("HOMEPATH").filter(|v| !v.is_empty()),
    ) {
        (Some(drive), Some(path)) => {
            let mut combined = drive;
            combined.push(path);
            Some(PathBuf::from(combined))
        }
        _ => None,
    }
}

/// Returns `<home>/.locode`.
pub fn get_global_config_dir(home: &Path) -> PathBuf {
    home.join(".locode")
}

/// Returns `<home>/.locode/.env`.
pub fn get_global_env_path(home: &Path) -> PathBuf {
    get_global_config_dir(home).join(".env")
}

/// Returns `~/.locode` using the current environment's home directory.
pub fn default_global_config_dir() -> Option<PathBuf> {
    home_dir().map(|h| get_global_config_dir(&h))
}

/// Returns `~/.locode/.env` using the current environment's home directory.
pub fn default_global_env_path() -> Option<PathBuf> {
    home_dir().map(|h| get_global_env_path(&h))
}

/// Validates an environment variable key name (`^[A-Za-z_][A-Za-z0-9_]*$`).
pub fn is_valid_env_key_name(key: &str) -> bool {
    let mut chars = key.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parses `.env` content into ordered `(key, value)` pairs.
///
/// Handles comments, blank lines, optional `export ` prefix, single/double quotes,
/// basic escape sequences inside double quotes, and inline `#` comments on unquoted values.
pub fn parse_dotenv(content: &str) -> Vec<(String, String)> {
    let mut entries = Vec::new();
    let stripped = content.strip_prefix('\u{feff}').unwrap_or(content);

    for raw_line in stripped.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("export ") {
            line = rest.trim_start();
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        if !is_valid_env_key_name(key) {
            continue;
        }
        let val = parse_dotenv_value(raw_val.trim_start());
        entries.push((key.to_string(), val));
    }

    entries
}

fn parse_dotenv_value(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(ch) = chars.next() {
            if ch == '"' {
                break;
            }
            if ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        return out;
    }

    if let Some(rest) = raw.strip_prefix('\'') {
        return match rest.split_once('\'') {
            Some((inner, _)) => inner.to_string(),
            None => rest.to_string(),
        };
    }

    // Unquoted value: strip inline comment preceded by whitespace (matching dotenv / Node behavior)
    let mut prev_ws = false;
    let mut end = raw.len();
    for (idx, ch) in raw.char_indices() {
        if ch == '#' && prev_ws {
            end = idx;
            break;
        }
        prev_ws = ch.is_whitespace();
    }
    raw[..end].trim_end().to_string()
}

/// Loads `.env` variables into a merged map without mutating the process environment.
///
/// Precedence (lowest to highest):
/// 1. `<cwd>/.env.local`
/// 2. `<cwd>/.env`
/// 3. `<home>/.locode/.env`
/// 4. `process_env`
///
/// Empty or whitespace-only entries for known API key variables are removed.
pub fn load_dotenv_map(
    cwd: &Path,
    home: Option<&Path>,
    process_env: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, ConfigError> {
    let mut merged = BTreeMap::new();
    let mut candidates = vec![cwd.join(".env.local"), cwd.join(".env")];
    if let Some(h) = home {
        candidates.push(get_global_env_path(h));
    }

    for env_path in candidates {
        match fs::read_to_string(&env_path) {
            Ok(content) => {
                for (key, value) in parse_dotenv(&content) {
                    merged.insert(key, value);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(ConfigError::Io {
                    path: env_path,
                    source,
                });
            }
        }
    }

    for (key, value) in process_env {
        merged.insert(key.clone(), value.clone());
    }

    for &key in KNOWN_API_KEY_ENV_VARS {
        if merged.get(key).is_some_and(|v| v.trim().is_empty()) {
            merged.remove(key);
        }
    }

    Ok(merged)
}

/// Loads environment variables from workspace `.env.local`, workspace `.env`, and `~/.locode/.env`
/// into the process environment without overwriting variables already set in the process environment.
/// Empty values for known API key variables are removed.
pub fn load_environment_variables(cwd: &Path) -> Result<(), ConfigError> {
    let process_env: BTreeMap<String, String> = std::env::vars().collect();
    let merged = load_dotenv_map(cwd, home_dir().as_deref(), &process_env)?;

    for (key, value) in merged {
        if !process_env.contains_key(&key) {
            std::env::set_var(&key, value);
        }
    }

    for &key in KNOWN_API_KEY_ENV_VARS {
        if let Ok(val) = std::env::var(key) {
            if val.trim().is_empty() {
                std::env::remove_var(key);
            }
        }
    }

    Ok(())
}

/// Returns the primary environment variable name storing the API key for a provider.
pub fn get_env_key_name_for_provider(provider: &str) -> &'static str {
    match provider.to_ascii_lowercase().as_str() {
        "gemini" => "GEMINI_API_KEY",
        "anthropic" => "ANTHROPIC_API_KEY",
        "apinex" => "APINEX_API_KEY",
        "openrouter" => "OPENROUTER_API_KEY",
        "groq" => "GROQ_API_KEY",
        "nim" | "nvidia" => "NVIDIA_API_KEY",
        _ => "OPENAI_API_KEY",
    }
}

/// Resolves an API key using a caller-supplied environment lookup function.
pub fn get_api_key_for_provider_from<F>(
    provider: &str,
    explicit_key: Option<&str>,
    lookup: F,
) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(raw) = explicit_key {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && trimmed != "not-needed" {
            return Some(trimmed.to_string());
        }
    }

    let first_non_empty = |names: &[&str]| -> Option<String> {
        for name in names {
            if let Some(val) = lookup(name) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        None
    };

    match provider.to_ascii_lowercase().as_str() {
        "gemini" => first_non_empty(&["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
        "anthropic" => first_non_empty(&["ANTHROPIC_API_KEY"]),
        "apinex" => first_non_empty(&["APINEX_API_KEY", "APINEX_KEY"]),
        "openrouter" => first_non_empty(&["OPENROUTER_API_KEY"]),
        "groq" => first_non_empty(&["GROQ_API_KEY"]),
        "nim" | "nvidia" => first_non_empty(&["NVIDIA_API_KEY", "NVAPI_KEY"]),
        "openai" => first_non_empty(&["OPENAI_API_KEY"]),
        _ => None,
    }
}

/// Resolves an API key from explicit input or the current process environment.
pub fn get_api_key_for_provider(provider: &str, explicit_key: Option<&str>) -> Option<String> {
    get_api_key_for_provider_from(provider, explicit_key, |name| std::env::var(name).ok())
}

fn strip_outer_quotes(s: &str) -> &str {
    let bytes = s.as_bytes();
    if bytes.len() >= 2
        && ((bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\''))
    {
        return &s[1..s.len() - 1];
    }
    s
}

/// Identifies the LLM provider from API key structure and prefix conventions.
pub fn identify_provider_from_api_key(api_key: Option<&str>) -> Option<ProviderType> {
    let raw = api_key?;
    let key = strip_outer_quotes(raw.trim());
    if key.is_empty() {
        return None;
    }

    if key.starts_with("AIza") {
        return Some(ProviderType::Gemini);
    }
    if key.starts_with("sk-ant-") {
        return Some(ProviderType::Anthropic);
    }
    if key.starts_with("sk-apx") || key.starts_with("apx-") {
        return Some(ProviderType::Apinex);
    }
    if key.starts_with("gsk_") || key.starts_with("gsk-") {
        return Some(ProviderType::Groq);
    }
    if key.starts_with("sk-or-") || key.starts_with("or-") {
        return Some(ProviderType::Openrouter);
    }
    if key.starts_with("nvapi-") || key.starts_with("nvapi_") {
        return Some(ProviderType::Nim);
    }
    if key.starts_with("sk-proj-")
        || key.starts_with("sk-svcacct-")
        || key.starts_with("sk-admin-")
        || (key.starts_with("sk-")
            && !key.starts_with("sk-ant-")
            && !key.starts_with("sk-or-")
            && !key.starts_with("sk-apx"))
    {
        return Some(ProviderType::Openai);
    }

    None
}

/// Safely masks an API key for display (e.g. `"AIzaSy...9XYZ"`).
pub fn mask_api_key(api_key: Option<&str>) -> String {
    let Some(raw) = api_key else {
        return String::new();
    };
    let trimmed = strip_outer_quotes(raw.trim());
    if trimmed.is_empty() {
        return String::new();
    }
    let char_count = trimmed.chars().count();
    if char_count <= 8 {
        return "****".to_string();
    }
    let prefix: String = trimmed.chars().take(6).collect();
    let suffix: String = trimmed.chars().skip(char_count - 4).collect();
    format!("{prefix}...{suffix}")
}

fn escape_dotenv_double_quoted(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out
}

/// Atomically writes or updates a single `KEY="VALUE"` entry in the specified `.env` file.
///
/// Validates the key name, rejects CR/LF in values to prevent line injection,
/// sets `0o600` permissions on Unix, and replaces the target via temp-file rename.
pub fn save_api_key_to_env_file(
    file_path: &Path,
    key_name: &str,
    key_value: &str,
) -> Result<(), ConfigError> {
    if !is_valid_env_key_name(key_name) {
        return Err(ConfigError::InvalidEnvKeyName(key_name.to_string()));
    }
    let trimmed_value = key_value.trim();
    if trimmed_value.contains('\n') || trimmed_value.contains('\r') {
        return Err(ConfigError::InvalidEnvValue(key_name.to_string()));
    }

    if let Some(parent) = file_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|source| ConfigError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let existing = match fs::read_to_string(file_path) {
        Ok(content) => content,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(source) => {
            return Err(ConfigError::Io {
                path: file_path.to_path_buf(),
                source,
            });
        }
    };

    let new_line = format!(
        "{key_name}=\"{}\"",
        escape_dotenv_double_quoted(trimmed_value)
    );
    let updated = upsert_env_line(&existing, key_name, &new_line);

    write_file_atomic_private(file_path, updated.as_bytes())
}

fn upsert_env_line(content: &str, key_name: &str, new_line: &str) -> String {
    let mut replaced = false;
    let mut lines: Vec<String> = content
        .lines()
        .map(|line| {
            if !replaced && matches_env_assignment(line, key_name) {
                replaced = true;
                new_line.to_string()
            } else {
                line.to_string()
            }
        })
        .collect();

    if !replaced {
        while lines.last().is_some_and(|l| l.is_empty()) {
            lines.pop();
        }
        lines.push(new_line.to_string());
    }

    let mut out = lines.join("\n");
    out.push('\n');
    out
}

fn matches_env_assignment(line: &str, key_name: &str) -> bool {
    let trimmed = line.trim_start();
    let without_comment = trimmed.strip_prefix('#').unwrap_or(trimmed).trim_start();
    let without_export = without_comment
        .strip_prefix("export ")
        .unwrap_or(without_comment)
        .trim_start();
    let Some(rest) = without_export.strip_prefix(key_name) else {
        return false;
    };
    rest.trim_start().starts_with('=')
}

fn write_file_atomic_private(target: &Path, bytes: &[u8]) -> Result<(), ConfigError> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let file_name = target.file_name().and_then(|n| n.to_str()).unwrap_or("env");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_path = parent.join(format!(".{file_name}.{pid}.{nonce}.tmp"));

    let mut file = create_private_temp_file(&tmp_path)?;
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ConfigError::Io {
            path: tmp_path,
            source,
        });
    }

    // On Windows, `rename` fails if the destination exists unless removed or replaced;
    // try rename directly first, and fall back to removing existing on AlreadyExists/PermissionDenied.
    if let Err(err) = fs::rename(&tmp_path, target) {
        #[cfg(windows)]
        {
            if target.exists() {
                let _ = fs::remove_file(target);
                if let Err(source) = fs::rename(&tmp_path, target) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(ConfigError::Io {
                        path: target.to_path_buf(),
                        source,
                    });
                }
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(ConfigError::Io {
            path: target.to_path_buf(),
            source: err,
        });
    }

    Ok(())
}

fn create_private_temp_file(path: &Path) -> Result<fs::File, ConfigError> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Saves an API key into `~/.locode/.env` and sets it in the current process environment.
pub fn save_api_key_to_global_env(key_name: &str, key_value: &str) -> Result<PathBuf, ConfigError> {
    let file_path = default_global_env_path().ok_or(ConfigError::HomeDirUnavailable)?;
    save_api_key_to_env_file(&file_path, key_name, key_value)?;
    std::env::set_var(key_name, key_value.trim());
    Ok(file_path)
}

/// Loads custom provider & model definitions from `<home>/.config/opencode/opencode.json`
/// and `<home>/.locode/config.json`.
pub fn load_opencode_config(home_dir: &Path) -> Result<Vec<ExternalModelConfig>, ConfigError> {
    let candidates = [
        home_dir
            .join(".config")
            .join("opencode")
            .join("opencode.json"),
        home_dir.join(".locode").join("config.json"),
    ];

    let mut configs = Vec::new();
    for path in candidates {
        let raw = match fs::read_to_string(&path) {
            Ok(content) => content,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => return Err(ConfigError::Io { path, source }),
        };
        let json: Value =
            serde_json::from_str(&raw).map_err(|source| ConfigError::InvalidJson {
                path: path.clone(),
                source,
            })?;
        let Some(providers) = json.get("provider").and_then(Value::as_object) else {
            continue;
        };

        for (provider_key, p_val) in providers {
            let base_url = p_val
                .get("options")
                .and_then(|o| o.get("baseURL"))
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let api_key = p_val
                .get("options")
                .and_then(|o| o.get("apiKey"))
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let Some(models) = p_val.get("models").and_then(Value::as_object) else {
                continue;
            };
            for (model_key, m_val) in models {
                configs.push(ExternalModelConfig {
                    provider_name: provider_key.clone(),
                    model_id: model_key.clone(),
                    display_name: m_val
                        .get("name")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    base_url: base_url.clone(),
                    api_key: api_key.clone(),
                    context_limit: m_val
                        .get("limit")
                        .and_then(|l| l.get("context"))
                        .and_then(Value::as_u64),
                    output_limit: m_val
                        .get("limit")
                        .and_then(|l| l.get("output"))
                        .and_then(Value::as_u64),
                });
            }
        }
    }

    Ok(configs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_dir(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "locode-config-test-{label}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn dotenv_precedence_workspace_then_global_then_process_env() {
        let root = make_temp_dir("precedence");
        let workspace = root.join("workspace");
        let home = root.join("home");
        let global_dir = home.join(".locode");
        fs::create_dir_all(&workspace).expect("create workspace");
        fs::create_dir_all(&global_dir).expect("create global dir");

        fs::write(
            workspace.join(".env.local"),
            "ONLY_LOCAL=local\nSHARED_WS=from_local\n",
        )
        .expect("write .env.local");
        fs::write(
            workspace.join(".env"),
            "SHARED_WS=from_ws\nSHARED_GLOBAL=from_ws\nEMPTY_KEY=\n",
        )
        .expect("write workspace .env");
        fs::write(
            global_dir.join(".env"),
            "SHARED_GLOBAL=from_global\nSHARED_PROC=from_global\nOPENAI_API_KEY=\"   \"\n",
        )
        .expect("write global .env");

        let mut proc_env = BTreeMap::new();
        proc_env.insert("SHARED_PROC".to_string(), "from_proc".to_string());
        proc_env.insert("GEMINI_API_KEY".to_string(), "".to_string());

        let merged = load_dotenv_map(&workspace, Some(&home), &proc_env).expect("load dotenv");
        assert_eq!(merged.get("ONLY_LOCAL").map(String::as_str), Some("local"));
        assert_eq!(merged.get("SHARED_WS").map(String::as_str), Some("from_ws"));
        assert_eq!(
            merged.get("SHARED_GLOBAL").map(String::as_str),
            Some("from_global")
        );
        assert_eq!(
            merged.get("SHARED_PROC").map(String::as_str),
            Some("from_proc")
        );
        // Empty known API key env vars are dropped
        assert!(!merged.contains_key("OPENAI_API_KEY"));
        assert!(!merged.contains_key("GEMINI_API_KEY"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn api_key_lookup_supports_all_providers_and_aliases() {
        let mut env = BTreeMap::new();
        let get = |env: &BTreeMap<String, String>, p: &str, explicit: Option<&str>| {
            get_api_key_for_provider_from(p, explicit, |k| env.get(k).cloned())
        };

        assert_eq!(get_env_key_name_for_provider("gemini"), "GEMINI_API_KEY");
        assert_eq!(
            get_env_key_name_for_provider("anthropic"),
            "ANTHROPIC_API_KEY"
        );
        assert_eq!(get_env_key_name_for_provider("apinex"), "APINEX_API_KEY");
        assert_eq!(
            get_env_key_name_for_provider("openrouter"),
            "OPENROUTER_API_KEY"
        );
        assert_eq!(get_env_key_name_for_provider("groq"), "GROQ_API_KEY");
        assert_eq!(get_env_key_name_for_provider("nim"), "NVIDIA_API_KEY");
        assert_eq!(get_env_key_name_for_provider("nvidia"), "NVIDIA_API_KEY");
        assert_eq!(get_env_key_name_for_provider("openai"), "OPENAI_API_KEY");

        // Explicit key overrides env, except "not-needed"
        env.insert("OPENAI_API_KEY".to_string(), "sk-env-key".to_string());
        assert_eq!(
            get(&env, "openai", Some("  sk-explicit  ")).as_deref(),
            Some("sk-explicit")
        );
        assert_eq!(
            get(&env, "openai", Some("not-needed")).as_deref(),
            Some("sk-env-key")
        );

        // NVIDIA aliases
        assert_eq!(get(&env, "nim", None), None);
        env.insert("NVIDIA_API_KEY".to_string(), "nvapi-key-123".to_string());
        assert_eq!(get(&env, "nim", None).as_deref(), Some("nvapi-key-123"));
        assert_eq!(get(&env, "nvidia", None).as_deref(), Some("nvapi-key-123"));
        env.remove("NVIDIA_API_KEY");
        env.insert("NVAPI_KEY".to_string(), "nvapi-alt-456".to_string());
        assert_eq!(get(&env, "nim", None).as_deref(), Some("nvapi-alt-456"));

        // Gemini alias
        env.insert("GOOGLE_API_KEY".to_string(), "AIza-google".to_string());
        assert_eq!(get(&env, "gemini", None).as_deref(), Some("AIza-google"));
        env.insert("GEMINI_API_KEY".to_string(), "AIza-gemini".to_string());
        assert_eq!(get(&env, "gemini", None).as_deref(), Some("AIza-gemini"));

        // APINex alias
        env.insert("APINEX_KEY".to_string(), "sk-apx-alt".to_string());
        assert_eq!(get(&env, "apinex", None).as_deref(), Some("sk-apx-alt"));
        env.insert("APINEX_API_KEY".to_string(), "sk-apx-main".to_string());
        assert_eq!(get(&env, "apinex", None).as_deref(), Some("sk-apx-main"));

        // Local providers return None
        assert_eq!(get(&env, "ollama", None), None);
        assert_eq!(get(&env, "llamacpp", None), None);
    }

    #[test]
    fn identify_provider_from_api_key_matches_all_prefixes() {
        assert_eq!(
            identify_provider_from_api_key(Some("AIzaSyAbc123_456-789XYZ")),
            Some(ProviderType::Gemini)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("\"AIzaSyAbc123_456-789XYZ\"")),
            Some(ProviderType::Gemini)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("sk-ant-api03-abcdef123456")),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("  sk-ant-api03-abcdef123456  ")),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("sk-apx-1234567890abcdef")),
            Some(ProviderType::Apinex)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("apx-live-token-xyz")),
            Some(ProviderType::Apinex)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("gsk_1234567890abcdef")),
            Some(ProviderType::Groq)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("gsk-dummy-test-key")),
            Some(ProviderType::Groq)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("sk-or-v1-abcdef123456")),
            Some(ProviderType::Openrouter)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("or-custom-key-12345")),
            Some(ProviderType::Openrouter)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("nvapi-abcdef123456")),
            Some(ProviderType::Nim)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("nvapi_abcdef123456")),
            Some(ProviderType::Nim)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("sk-proj-abcdef123456")),
            Some(ProviderType::Openai)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("sk-admin-abcdef123456")),
            Some(ProviderType::Openai)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("sk-svcacct-abcdef123456")),
            Some(ProviderType::Openai)
        );
        assert_eq!(
            identify_provider_from_api_key(Some("sk-1234567890abcdef1234567890")),
            Some(ProviderType::Openai)
        );
        assert_eq!(identify_provider_from_api_key(None), None);
        assert_eq!(identify_provider_from_api_key(Some("")), None);
        assert_eq!(identify_provider_from_api_key(Some("   ")), None);
        assert_eq!(
            identify_provider_from_api_key(Some("random_unknown_token_value")),
            None
        );
    }

    #[test]
    fn mask_api_key_handles_short_empty_and_quoted() {
        assert_eq!(
            mask_api_key(Some("AIzaSyAbc123_456-789XYZ")),
            "AIzaSy...9XYZ"
        );
        assert_eq!(mask_api_key(Some("sk-ant-api03-12345678")), "sk-ant...5678");
        assert_eq!(mask_api_key(Some("short")), "****");
        assert_eq!(mask_api_key(Some("12345678")), "****");
        assert_eq!(mask_api_key(Some("")), "");
        assert_eq!(mask_api_key(None), "");
    }

    #[test]
    fn save_api_key_to_env_file_atomic_update_and_injection_guards() {
        let root = make_temp_dir("save-env");
        let env_path = root.join(".locode").join(".env");

        save_api_key_to_env_file(&env_path, "OPENAI_API_KEY", "sk-first-key")
            .expect("initial save");
        let content1 = fs::read_to_string(&env_path).expect("read first");
        assert_eq!(content1, "OPENAI_API_KEY=\"sk-first-key\"\n");

        // Uncomment and replace existing line + append second key
        fs::write(&env_path, "# ANTHROPIC_API_KEY=\"old\"\nFOO=bar\n").expect("seed env");
        save_api_key_to_env_file(&env_path, "ANTHROPIC_API_KEY", "sk-ant-new")
            .expect("replace commented");
        save_api_key_to_env_file(&env_path, "GROQ_API_KEY", "gsk_added").expect("append key");
        let content2 = fs::read_to_string(&env_path).expect("read second");
        assert_eq!(
            content2,
            "ANTHROPIC_API_KEY=\"sk-ant-new\"\nFOO=bar\nGROQ_API_KEY=\"gsk_added\"\n"
        );

        // Reject invalid key names and newline injection
        assert!(save_api_key_to_env_file(&env_path, "BAD-KEY", "val").is_err());
        assert!(save_api_key_to_env_file(&env_path, "OK_KEY", "a\nEVIL=1").is_err());
        assert!(save_api_key_to_env_file(&env_path, "OK_KEY", "a\rEVIL=1").is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn load_opencode_config_parses_providers_and_models() {
        let tmp_home = make_temp_dir("opencode");
        let cfg_dir = tmp_home.join(".config").join("opencode");
        fs::create_dir_all(&cfg_dir).expect("create config dir");
        fs::write(
            cfg_dir.join("opencode.json"),
            serde_json::json!({
                "provider": {
                    "llama.cpp": {
                        "options": { "baseURL": "http://127.0.0.1:8081/v1" },
                        "models": {
                            "spark-4b": {
                                "name": "Spark 4B",
                                "limit": { "context": 32768, "output": 4096 }
                            }
                        }
                    }
                }
            })
            .to_string(),
        )
        .expect("write opencode.json");

        let configs = load_opencode_config(&tmp_home).expect("load opencode config");
        let llama = configs
            .iter()
            .find(|c| c.provider_name == "llama.cpp")
            .expect("llama.cpp provider");
        assert_eq!(llama.model_id, "spark-4b");
        assert_eq!(llama.display_name.as_deref(), Some("Spark 4B"));
        assert_eq!(llama.base_url.as_deref(), Some("http://127.0.0.1:8081/v1"));
        assert_eq!(llama.context_limit, Some(32768));
        assert_eq!(llama.output_limit, Some(4096));

        // Corrupt JSON must return an error (never silently swallowed)
        let locode_dir = tmp_home.join(".locode");
        fs::create_dir_all(&locode_dir).expect("create locode dir");
        fs::write(locode_dir.join("config.json"), "{invalid json").expect("write corrupt");
        assert!(load_opencode_config(&tmp_home).is_err());

        let _ = fs::remove_dir_all(&tmp_home);
    }

    #[test]
    fn parse_dotenv_handles_quotes_escapes_export_and_comments() {
        let parsed = parse_dotenv(
            "\u{feff}# comment\nexport FOO=\"hello \\\"world\\\"\\nline2\"\nBAR='single # literal'\nBAZ=unquoted # trailing comment\nEMPTY=\n",
        );
        assert_eq!(
            parsed,
            vec![
                ("FOO".to_string(), "hello \"world\"\nline2".to_string()),
                ("BAR".to_string(), "single # literal".to_string()),
                ("BAZ".to_string(), "unquoted".to_string()),
                ("EMPTY".to_string(), "".to_string()),
            ]
        );
    }
}

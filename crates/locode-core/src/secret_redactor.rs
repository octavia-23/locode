//! Secret redaction and sensitive file detection utilities.
//!
//! Faithful port of `src/utils/secret-redactor.ts`.

use crate::types::{ChatMessage, ToolCallArguments};
use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

/// Replacement token emitted in place of redacted secret values.
pub const REDACTED_SECRET: &str = "[REDACTED_SECRET]";

const SENSITIVE_BASENAMES: &[&str] = &[
    "credentials.json",
    "client_secret.json",
    "secrets.json",
    "auth.json",
    "token.json",
    "secrets.yaml",
    "secrets.yml",
    "secret.yaml",
    "secret.yml",
    ".npmrc",
    ".netrc",
    ".dockercfg",
];

const SENSITIVE_KEY_EXACT_TOKENS: &[&str] = &[
    "token",
    "auth",
    "secret",
    "password",
    "passwd",
    "passphrase",
    "credential",
    "credentials",
    "apikey",
    "salt",
    "bearer",
    "jwt",
];

static SENSITIVE_EXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\.(pem|key|pkcs12|p12|pfx|jks|keystore|kdbx|ovpn|der)$").expect("static regex")
});
static UNREDACTABLE_BIN_EXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\.(pkcs12|p12|pfx|jks|keystore|kdbx|der|ovpn)$").expect("static regex")
});
static SSH_KEY_BASE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^id_(rsa|dsa|ecdsa|ed25519)$").expect("static regex"));
static ENV_TEMPLATE_EXT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\.(example|sample|template|dist)$").expect("static regex"));
static AWS_CREDS_PATH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|/)\.aws/credentials$").expect("static regex"));
static DOCKER_CONFIG_PATH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|/)\.docker/config\.json$").expect("static regex"));
static SSH_DIR_PATH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|/)\.ssh/").expect("static regex"));
static GNUPG_DIR_PATH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|/)\.gnupg/").expect("static regex"));

static SENSITIVE_KEY_COMPOUND_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:secret|password|passwd|passphrase|apikey|api[_-]?key|access[_-]?key|private[_-]?key|signing[_-]?key|encryption[_-]?key|master[_-]?key|secret[_-]?key|client[_-]?secret|auth[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|id[_-]?token|session[_-]?token|session[_-]?id|bearer[_-]?token|credential|credentials|jwt[_-]?secret|db[_-]?pass)")
        .expect("static regex")
});
static SENSITIVE_KEY_SEGMENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|[_.-])(?:token|auth|salt|bearer|jwt|pwd)(?:$|[_.-])")
        .expect("static regex")
});
static CAMEL_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([a-z0-9])([A-Z])").expect("static regex"));

static URL_QUERY_SECRET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)([?&](?:token|api_key|apikey|secret|password|access_token|auth)=)[^& \r\n\x22']+",
    )
    .expect("static regex")
});

static PRIVATE_KEY_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
    )
    .expect("static regex")
});

static API_KEY_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        Regex::new(r"\b(?:sk|rk)_(?:live|test)_[0-9a-zA-Z]{16,}\b").expect("static regex"),
        Regex::new(r"\bsk-ant-[a-zA-Z0-9_\-]{20,}\b").expect("static regex"),
        Regex::new(r"\bsk-or-v1-[a-zA-Z0-9]{20,}\b").expect("static regex"),
        Regex::new(r"\bsk-(?:proj-)?[a-zA-Z0-9_\-]{20,}\b").expect("static regex"),
        Regex::new(r"\bAIza[0-9A-Za-z\-_]{35}\b").expect("static regex"),
        Regex::new(r"\bgsk_[a-zA-Z0-9]{20,}\b").expect("static regex"),
        Regex::new(r"\bnvapi-[a-zA-Z0-9_\-]{20,}\b").expect("static regex"),
        Regex::new(r"\bhf_[a-zA-Z0-9]{20,}\b").expect("static regex"),
        Regex::new(r"\bglpat-[a-zA-Z0-9_\-]{20,}\b").expect("static regex"),
        Regex::new(r"\bnpm_[a-zA-Z0-9]{20,}\b").expect("static regex"),
        Regex::new(r"\bpypi-[a-zA-Z0-9_\-]{20,}\b").expect("static regex"),
        Regex::new(r"\b(?:ghp|gho|ghu|ghs|ghr)_[a-zA-Z0-9]{36,}\b").expect("static regex"),
        Regex::new(r"\bgithub_pat_[a-zA-Z0-9_]{50,}\b").expect("static regex"),
        Regex::new(r"\bxox[baprs]-[0-9a-zA-Z]{10,48}\b").expect("static regex"),
        Regex::new(r"\b(?:AKIA|ABIA|ACCA|ASIA)[0-9A-Z]{16}\b").expect("static regex"),
    ]
});

// Matches credentialed URLs including passwords containing '@' (e.g. postgresql://user:p@ss@host/db).
static CREDENTIALED_URL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|mssql|https?)://[^\s:@/'"]+:)([^\s/'"]+)(@)"#,
    )
    .expect("static regex")
});

static BEARER_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bBearer\s+[a-zA-Z0-9_\-\.]{15,}\b").expect("static regex"));

static GENERIC_ASSIGNMENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd)(?:\s*[:=]\s*(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd))?\s*[:=]\s*(?:"([^"\r\n,;]{6,})"|'([^'\r\n,;]{6,})'|([^"'\s\r\n,;]{6,}))"#,
    )
    .expect("static regex")
});

fn cross_platform_basename(file_path: &str) -> &str {
    file_path.rsplit(['/', '\\']).next().unwrap_or(file_path)
}

/// Checks whether a file path points to an inherently sensitive configuration or secret store.
pub fn is_sensitive_file(file_path: &str) -> bool {
    if file_path.is_empty() {
        return false;
    }
    let base = cross_platform_basename(file_path).to_ascii_lowercase();

    if base == ".env" || base.starts_with(".env.") {
        return true;
    }
    if SENSITIVE_EXT_RE.is_match(&base) || SSH_KEY_BASE_RE.is_match(&base) {
        return true;
    }
    if SENSITIVE_BASENAMES.contains(&base.as_str())
        || base.starts_with("service-account")
        || base.starts_with("service_account")
    {
        return true;
    }

    let normalized = file_path.replace('\\', "/").to_ascii_lowercase();
    AWS_CREDS_PATH_RE.is_match(&normalized)
        || DOCKER_CONFIG_PATH_RE.is_match(&normalized)
        || SSH_DIR_PATH_RE.is_match(&normalized)
        || GNUPG_DIR_PATH_RE.is_match(&normalized)
}

/// Checks whether a file is an unredactable cryptographic secret or credential store
/// that requires explicit user authorization before cloud transmission.
pub fn is_unredactable_sensitive_file(file_path: &str) -> bool {
    if file_path.is_empty() {
        return false;
    }
    let base = cross_platform_basename(file_path).to_ascii_lowercase();
    let normalized = file_path.replace('\\', "/").to_ascii_lowercase();

    if UNREDACTABLE_BIN_EXT_RE.is_match(&base) {
        return true;
    }
    if base.ends_with(".key") {
        return true;
    }
    if base.ends_with(".pem")
        && (base.contains("private")
            || base.contains("secret")
            || base.contains("key")
            || base.starts_with("id_"))
    {
        return true;
    }
    if SSH_KEY_BASE_RE.is_match(&base) {
        return true;
    }
    if base == ".env" || (base.starts_with(".env.") && !ENV_TEMPLATE_EXT_RE.is_match(&base)) {
        return true;
    }
    if matches!(
        base.as_str(),
        ".npmrc" | ".netrc" | ".dockercfg" | "credentials.json" | "secrets.json"
    ) || base.starts_with("service-account")
        || base.starts_with("service_account")
        || base.starts_with("client_secret")
    {
        return true;
    }

    AWS_CREDS_PATH_RE.is_match(&normalized)
        || DOCKER_CONFIG_PATH_RE.is_match(&normalized)
        || GNUPG_DIR_PATH_RE.is_match(&normalized)
        || (SSH_DIR_PATH_RE.is_match(&normalized) && !base.ends_with(".pub"))
}

/// Checks whether a structured property or key name indicates sensitive secret data.
/// Avoids false positives on ordinary words like `author`, `keyboard`, `tokens`, `tokenizer`, `hotkey`.
pub fn is_sensitive_key_name(key: &str) -> bool {
    let k = key.trim();
    if k.is_empty() {
        return false;
    }
    if SENSITIVE_KEY_COMPOUND_RE.is_match(k) {
        return true;
    }
    if SENSITIVE_KEY_SEGMENT_RE.is_match(k) {
        return true;
    }
    let camel = CAMEL_SPLIT_RE
        .replace_all(k, "${1}_${2}")
        .to_ascii_lowercase();
    camel
        .split(['_', '.', '-'])
        .any(|tok| SENSITIVE_KEY_EXACT_TOKENS.contains(&tok))
}

fn redact_json_node(node: &Value) -> Value {
    match node {
        Value::Array(items) => Value::Array(items.iter().map(redact_json_node).collect()),
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                if is_sensitive_key_name(k) && v.is_string() {
                    out.insert(k.clone(), Value::String(REDACTED_SECRET.to_string()));
                } else {
                    out.insert(k.clone(), redact_json_node(v));
                }
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn is_kv_key_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

/// Redacts a single `KEY=value` / `export KEY: "value"` line safely without crossing line boundaries.
fn redact_kv_line(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    let after_indent = i;
    if line[after_indent..].len() >= 7
        && line[after_indent..after_indent + 6].eq_ignore_ascii_case("export")
        && (bytes[after_indent + 6] == b' ' || bytes[after_indent + 6] == b'\t')
    {
        i = after_indent + 6;
        while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
            i += 1;
        }
    }
    let key_start = i;
    while i < bytes.len() && is_kv_key_char(bytes[i]) {
        i += 1;
    }
    let key_end = i;
    if key_end == key_start {
        return line.to_string();
    }
    let key = &line[key_start..key_end];
    if !is_sensitive_key_name(key) {
        return line.to_string();
    }

    let sep_start = i;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    if i >= bytes.len() || (bytes[i] != b':' && bytes[i] != b'=') {
        return line.to_string();
    }
    i += 1;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    if i >= bytes.len() {
        return line.to_string();
    }
    let sep_end = i;

    // Determine end of value on this single line (never swallows subsequent lines).
    let val_end = if bytes[i] == b'"' || bytes[i] == b'\'' {
        let quote = bytes[i];
        match bytes[i + 1..].iter().position(|&b| b == quote) {
            Some(rel_close) => i + 1 + rel_close + 1,
            None => bytes.len(),
        }
    } else {
        match bytes[i..].iter().position(|&b| b == b'#') {
            Some(rel_hash) => {
                if rel_hash == 0 {
                    return line.to_string();
                }
                i + rel_hash
            }
            None => bytes.len(),
        }
    };

    let prefix = &line[..key_start];
    let separator = &line[sep_start..sep_end];
    let suffix = &line[val_end..];
    format!("{prefix}{key}{separator}\"{REDACTED_SECRET}\"{suffix}")
}

/// Redacts values for sensitive keys in structured JSON, `.env`/KV lines, and URL query strings.
pub fn redact_structured_content(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }

    let trimmed = text.trim();
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(text) {
            let clean = redact_json_node(&parsed);
            if let Ok(pretty) = serde_json::to_string_pretty(&clean) {
                return pretty;
            }
        }
    }

    let mut out = String::with_capacity(text.len());
    for segment in text.split_inclusive('\n') {
        let (body, nl) = match segment.strip_suffix('\n') {
            Some(b) => (b, "\n"),
            None => (segment, ""),
        };
        let (content, cr) = match body.strip_suffix('\r') {
            Some(c) => (c, "\r"),
            None => (body, ""),
        };
        out.push_str(&redact_kv_line(content));
        out.push_str(cr);
        out.push_str(nl);
    }

    URL_QUERY_SECRET_RE
        .replace_all(&out, format!("${{1}}{REDACTED_SECRET}"))
        .into_owned()
}

/// Redacts content from a sensitive file (structured first, then general patterns).
pub fn redact_sensitive_file_content(_file_path: &str, content: &str) -> String {
    if content.is_empty() {
        return String::new();
    }
    redact_secrets(content)
}

/// Applies all structured and pattern-based secret redactors to arbitrary text.
pub fn redact_secrets(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }

    let mut redacted = redact_structured_content(text);

    // 1. PEM & PGP private key blocks
    redacted = PRIVATE_KEY_BLOCK_RE
        .replace_all(&redacted, REDACTED_SECRET)
        .into_owned();

    // 2. Provider / service API key prefixes
    for pattern in API_KEY_PATTERNS.iter() {
        redacted = pattern.replace_all(&redacted, REDACTED_SECRET).into_owned();
    }

    // 3. Credentialed URLs (postgres://, redis://, mongodb+srv://, http://, etc.)
    redacted = CREDENTIALED_URL_RE
        .replace_all(&redacted, format!("${{1}}{REDACTED_SECRET}${{3}}"))
        .into_owned();

    // 4. Authorization Bearer tokens
    redacted = BEARER_TOKEN_RE
        .replace_all(&redacted, format!("Bearer {REDACTED_SECRET}"))
        .into_owned();

    // 5. Generic key/token/password assignments
    redacted = GENERIC_ASSIGNMENT_RE
        .replace_all(&redacted, |caps: &regex::Captures<'_>| {
            format!("{} = \"{REDACTED_SECRET}\"", &caps[1])
        })
        .into_owned();

    redacted
}

/// Recursively redacts secrets from a JSON value, honoring sensitive property names.
pub fn redact_value(val: &Value, key_name: Option<&str>) -> Value {
    match val {
        Value::String(s) => {
            if key_name.is_some_and(is_sensitive_key_name) && !s.is_empty() && s != REDACTED_SECRET
            {
                Value::String(REDACTED_SECRET.to_string())
            } else {
                Value::String(redact_secrets(s))
            }
        }
        Value::Array(items) => Value::Array(items.iter().map(|i| redact_value(i, None)).collect()),
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), redact_value(v, Some(k)));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Redacts secrets from message contents and `tool_calls[].function.arguments`.
pub fn redact_secrets_from_messages(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    messages
        .iter()
        .map(|msg| {
            let mut clean = msg.clone();
            clean.content = redact_secrets(&msg.content);
            if let Some(ref tool_calls) = msg.tool_calls {
                clean.tool_calls = Some(
                    tool_calls
                        .iter()
                        .map(|tc| {
                            let mut tc_clean = tc.clone();
                            tc_clean.function.arguments = match &tc.function.arguments {
                                ToolCallArguments::String(raw) => {
                                    if let Ok(parsed) = serde_json::from_str::<Value>(raw) {
                                        let redacted = redact_value(&parsed, None);
                                        match serde_json::to_string(&redacted) {
                                            Ok(s) => ToolCallArguments::String(s),
                                            Err(_) => {
                                                ToolCallArguments::String(redact_secrets(raw))
                                            }
                                        }
                                    } else {
                                        ToolCallArguments::String(redact_secrets(raw))
                                    }
                                }
                                ToolCallArguments::Value(val) => {
                                    ToolCallArguments::Value(redact_value(val, None))
                                }
                            };
                            tc_clean
                        })
                        .collect(),
                );
            }
            clean
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{MessageRole, ToolCall, ToolCallFunction};

    #[test]
    fn sensitive_and_unredactable_file_detection() {
        let must_be_unredactable = [
            "server.key",
            "certs/tls.key",
            "client.ovpn",
            ".env",
            ".env.production",
            ".aws/credentials",
            r"C:\Users\alice\.aws\credentials",
            ".npmrc",
            ".netrc",
            "service-account.json",
            "service-account-prod.json",
            "credentials.json",
            "private.pem",
            "id_rsa",
            "id_ed25519",
            ".ssh/id_ecdsa",
        ];
        for f in must_be_unredactable {
            assert!(is_sensitive_file(f), "must flag {f} as sensitive");
            assert!(
                is_unredactable_sensitive_file(f),
                "must flag {f} as unredactable"
            );
        }

        // Inert templates & public keys are NOT unredactable
        assert!(!is_unredactable_sensitive_file(".env.example"));
        assert!(!is_unredactable_sensitive_file(".env.sample"));
        assert!(!is_unredactable_sensitive_file(".env.template"));
        assert!(!is_unredactable_sensitive_file(".env.dist"));
        assert!(!is_unredactable_sensitive_file(".ssh/id_ed25519.pub"));
        assert!(!is_unredactable_sensitive_file("src/index.ts"));
        assert!(!is_unredactable_sensitive_file("README.md"));
        assert!(is_sensitive_file(".env.example"));
        assert!(is_sensitive_file(".ssh/id_ed25519.pub"));
        assert!(!is_sensitive_file("src/index.ts"));
    }

    #[test]
    fn sensitive_key_name_avoids_false_positives() {
        for safe in [
            "author",
            "keyboard",
            "tokens",
            "tokenizer",
            "hotkey",
            "max_tokens",
        ] {
            assert!(!is_sensitive_key_name(safe), "{safe} must not be sensitive");
        }
        for secret in [
            "apiKey",
            "apiToken",
            "userAuth",
            "OPENAI_API_KEY",
            "DATABASE_PASSWORD",
            "db_pass",
            "jwt_secret",
            "clientSecret",
            "pwd",
        ] {
            assert!(is_sensitive_key_name(secret), "{secret} must be sensitive");
        }
    }

    #[test]
    fn redacts_api_keys_stripe_pgp_pem_bearer_and_db_urls() {
        let fake_stripe_live = format!("{}{}{}", "sk_", "live_", "51N9xAbCdEfGhIjKlMnOpQrStUvWxYz");
        let fake_stripe_test = format!("{}{}{}", "rk_", "test_", "51N9xAbCdEfGhIjKlMnOpQrStUvWxYz");
        let dummy_keys = [
            fake_stripe_live.clone(),
            fake_stripe_test.clone(),
            ["nvapi", "abcdefghijklmnopqrstuvwxyz123456"].join("-"),
            ["sk", "or", "v1", "abcdefghijklmnopqrstuvwxyz123456"].join("-"),
            ["sk", "ant", "abcdefghijklmnopqrstuvwxyz123456"].join("-"),
            ["hf", "abcdefghijklmnopqrstuvwxyz123456"].join("_"),
            ["glpat", "abcdefghijklmnopqrstuvwxyz123456"].join("-"),
            ["npm", "abcdefghijklmnopqrstuvwxyz123456"].join("_"),
            ["pypi", "abcdefghijklmnopqrstuvwxyz123456"].join("-"),
            format!("{}12345678901234567890123456789012345", "AIza"),
            format!("{}123456789012345678901234567890123456", "ghp_"),
            format!("{}1234567890ABCDEF", "AKIA"),
        ];
        let pgp_block = [
            "-----BEGIN PGP PRIVATE KEY BLOCK-----",
            "lQOYBGXyz1234567890supersecretpgpbody",
            "-----END PGP PRIVATE KEY BLOCK-----",
        ]
        .join("\n");
        let pem_block = [
            "-----BEGIN RSA PRIVATE KEY-----",
            "MIIEowIBAAKCAQEAsecretpembody",
            "-----END RSA PRIVATE KEY-----",
        ]
        .join("\n");

        let sample = format!(
            "{}\n{}\n{}\nAuthorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abcdef\nDATABASE_URL=postgres://admin:superSecretPass123@db.example.com:5432/prod\npostgresql://appuser:p@ssword@localhost/app\nredis://default:redisSecret99@cache.internal:6379/0\nhttps://example.com/hook?token=urlTokSecret&ok=1\n",
            dummy_keys.join("\n"),
            pgp_block,
            pem_block,
        );

        let out = redact_secrets(&sample);
        for k in &dummy_keys {
            assert!(!out.contains(k), "must redact key {}", &k[..8.min(k.len())]);
        }
        assert!(!out.contains("supersecretpgpbody"));
        assert!(!out.contains("secretpembody"));
        assert!(!out.contains("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"));
        assert!(out.contains("Bearer [REDACTED_SECRET]"));
        assert!(!out.contains("superSecretPass123"));
        assert!(!out.contains("p@ssword"));
        assert!(!out.contains("redisSecret99"));
        assert!(out.contains("cache.internal:6379/0"));
        assert!(!out.contains("urlTokSecret"));
        assert!(out.contains("ok=1"));
    }

    #[test]
    fn structured_kv_avoids_false_positives_and_multiline_swallowing() {
        let sample = [
            r#"author = "Jane Doe""#,
            r#"keyboard = "US-ANSI""#,
            "tokens = 128",
            r#"API_KEY="unclosed-secret"#,
            "SAFE_LINE=keep_this_visible",
            "export AUTH_TOKEN=rawtokenval # inline comment",
        ]
        .join("\n");

        let cleaned = redact_structured_content(&sample);
        assert!(cleaned.contains(r#"author = "Jane Doe""#));
        assert!(cleaned.contains(r#"keyboard = "US-ANSI""#));
        assert!(cleaned.contains("tokens = 128"));
        assert!(!cleaned.contains("unclosed-secret"));
        assert!(cleaned.contains("SAFE_LINE=keep_this_visible"));
        assert!(!cleaned.contains("rawtokenval"));
        assert!(cleaned.contains("# inline comment"));
    }

    #[test]
    fn redact_value_and_messages_scrub_nested_objects_and_tool_calls() {
        let val = serde_json::json!({
            "apiKey": "short",
            "password": "pw",
            "author": "Alice",
            "keyboard": "mechanical",
            "tokens": "normal text",
            "max_tokens": 4096,
            "nested": { "clientSecret": "abc" }
        });
        let rv = redact_value(&val, None);
        assert_eq!(rv["apiKey"], REDACTED_SECRET);
        assert_eq!(rv["password"], REDACTED_SECRET);
        assert_eq!(rv["nested"]["clientSecret"], REDACTED_SECRET);
        assert_eq!(rv["author"], "Alice");
        assert_eq!(rv["keyboard"], "mechanical");
        assert_eq!(rv["tokens"], "normal text");
        assert_eq!(rv["max_tokens"], 4096);

        let msgs = vec![ChatMessage {
            role: MessageRole::Assistant,
            content: "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: Some(vec![
                ToolCall {
                    id: Some("1".to_string()),
                    call_type: Some("function".to_string()),
                    function: ToolCallFunction {
                        name: "cfg".to_string(),
                        arguments: ToolCallArguments::String(
                            r#"{"apiKey":"tiny1","password":"p1","author":"Bob"}"#.to_string(),
                        ),
                    },
                },
                ToolCall {
                    id: Some("2".to_string()),
                    call_type: Some("function".to_string()),
                    function: ToolCallFunction {
                        name: "cfg2".to_string(),
                        arguments: ToolCallArguments::Value(
                            serde_json::json!({"apiKey": "tiny2", "password": "p2", "keyboard": "qwerty"}),
                        ),
                    },
                },
            ]),
        }];

        let scrubbed = redact_secrets_from_messages(&msgs);
        assert_eq!(scrubbed[0].content, "Bearer [REDACTED_SECRET]");
        let tcs = scrubbed[0].tool_calls.as_ref().expect("tool calls");
        let ToolCallArguments::String(ref s) = tcs[0].function.arguments else {
            panic!("expected string arguments");
        };
        let parsed: Value = serde_json::from_str(s).expect("parse redacted JSON");
        assert_eq!(parsed["apiKey"], REDACTED_SECRET);
        assert_eq!(parsed["password"], REDACTED_SECRET);
        assert_eq!(parsed["author"], "Bob");

        let ToolCallArguments::Value(ref v) = tcs[1].function.arguments else {
            panic!("expected value arguments");
        };
        assert_eq!(v["apiKey"], REDACTED_SECRET);
        assert_eq!(v["password"], REDACTED_SECRET);
        assert_eq!(v["keyboard"], "qwerty");
    }
}

//! Safe, non-inventive tool-argument parsing, glued JSON splitting, and
//! fail-closed truncation guards.
//!
//! Faithful port of `src/providers/tool-arguments.ts` plus the glued-payload
//! and `finish_reason=length` guards from `src/providers/llama-cpp.ts`.

use crate::tool_parser::{extract_tool_calls, NormalizedToolCall, NormalizedToolCallFunction};
use crate::types::{ToolDefinitionSchema, ToolParameterProperty};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

/// Standard error message emitted when generation hits `finish_reason=length` mid-tool-call.
pub const TRUNCATED_TOOL_CALL_MESSAGE: &str =
    "Tool call generation was truncated by the output token limit (finish_reason=length).";

static GLUED_CALL_SEQ: AtomicU64 = AtomicU64::new(0);

static FULL_FENCE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)^```(?:json)?\s*([\s\S]*?)\s*```$").expect("static regex"));
static EMBEDDED_FENCE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)```(?:json)?\s*([\s\S]*?)\s*```").expect("static regex"));
static UNSAFE_KEY_RAW_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#""(?:__proto__|constructor|prototype)"\s*:"#).expect("static regex")
});
static GLUED_OPEN_BRACE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\}\s*\{").expect("static regex"));
static GLUED_NAME_FIELD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"\{\s*"name"\s*:"#).expect("static regex"));

/// Error returned when tool arguments cannot be safely parsed or validated.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct InvalidToolArguments {
    pub message: String,
    pub reason: String,
}

impl InvalidToolArguments {
    pub fn new(message: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            reason: reason.into(),
        }
    }
}

/// Structured outcome from [`recover_tool_arguments`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArgumentRecoveryResult {
    pub ok: bool,
    pub args: Option<Map<String, Value>>,
    pub recovered: bool,
    pub repairs: Vec<String>,
    pub reason: Option<String>,
    pub error_message: Option<String>,
}

/// Result of [`resolve_fallback_tool_calls`].
#[derive(Debug, Clone, PartialEq)]
pub struct FallbackToolCallResolution {
    pub tool_calls: Vec<NormalizedToolCall>,
    pub cleaned_content: String,
}

fn is_unsafe_key(key: &str) -> bool {
    matches!(key, "__proto__" | "constructor" | "prototype")
}

/// Escapes literal ASCII control characters (`< 0x20`) strictly inside JSON strings.
/// Never invents missing quotes, keys, braces, or source code.
fn escape_controls(text: &str) -> String {
    let mut quoted = false;
    let mut escaped = false;
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if escaped {
            escaped = false;
            out.push(ch);
            continue;
        }
        if quoted && ch == '\\' {
            escaped = true;
            out.push(ch);
            continue;
        }
        if ch == '"' {
            quoted = !quoted;
            out.push(ch);
            continue;
        }
        if quoted {
            let code = ch as u32;
            if code < 0x20 {
                match ch {
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    _ => out.push_str(&format!("\\u{code:04x}")),
                }
                continue;
            }
        }
        out.push(ch);
    }
    out
}

/// Removes trailing commas immediately before `}` or `]` outside string literals.
fn strip_trailing_commas(text: &str) -> (String, bool) {
    let bytes = text.as_bytes();
    let mut quoted = false;
    let mut escaped = false;
    let mut changed = false;
    let mut out = String::with_capacity(text.len());

    let mut i = 0;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    while i < chars.len() {
        let (byte_idx, ch) = chars[i];
        if escaped {
            escaped = false;
            out.push(ch);
            i += 1;
            continue;
        }
        if quoted && ch == '\\' {
            escaped = true;
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' {
            quoted = !quoted;
            out.push(ch);
            i += 1;
            continue;
        }
        if !quoted && ch == ',' {
            let mut j = byte_idx + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\n' | b'\r') {
                j += 1;
            }
            if j < bytes.len() && matches!(bytes[j], b'}' | b']') {
                changed = true;
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    (out, changed)
}

/// Extracts an embedded markdown JSON fence or a single unambiguous top-level JSON object.
fn extract_single_json_object(text: &str) -> Option<(String, &'static str)> {
    if let Some(caps) = EMBEDDED_FENCE_RE.captures(text) {
        let inner = caps.get(1)?.as_str().trim();
        if inner.starts_with('{') {
            return Some((inner.to_string(), "stripped_markdown_fence"));
        }
    }

    let mut quoted = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut start: Option<usize> = None;
    let mut spans: Vec<(usize, usize)> = Vec::new();

    for (idx, ch) in text.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if quoted && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            quoted = !quoted;
            continue;
        }
        if quoted {
            continue;
        }
        if ch == '{' {
            if depth == 0 {
                start = Some(idx);
            }
            depth += 1;
        } else if ch == '}' && depth > 0 {
            depth -= 1;
            if depth == 0 {
                if let Some(s) = start.take() {
                    spans.push((s, idx + ch.len_utf8()));
                }
            }
        }
    }

    if depth == 0 && spans.len() == 1 {
        let (s, e) = spans[0];
        let slice = &text[s..e];
        if slice != text {
            return Some((slice.to_string(), "extracted_single_object"));
        }
    }
    None
}

fn has_unsafe_keys(value: &Value, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    match value {
        Value::Array(items) => items.iter().any(|item| has_unsafe_keys(item, depth + 1)),
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| is_unsafe_key(k) || has_unsafe_keys(v, depth + 1)),
        _ => false,
    }
}

fn has_non_finite_number(value: &Value, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    match value {
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                !f.is_finite()
            } else {
                false
            }
        }
        Value::Array(items) => items
            .iter()
            .any(|item| has_non_finite_number(item, depth + 1)),
        Value::Object(map) => map.values().any(|v| has_non_finite_number(v, depth + 1)),
        _ => false,
    }
}

/// Splits a string containing one or more consecutive top-level JSON objects
/// (optionally separated by whitespace) into their exact raw object substrings.
///
/// Strictly safe:
/// - Tracks string literals, backslash escapes, and nested braces in O(n).
/// - Validates every segment with strict `serde_json::from_str`.
/// - Returns `None` on empty, truncated, unbalanced, non-object, extra-token, or non-finite input.
/// - Never invents or auto-closes missing quotes, braces, or brackets.
pub fn split_top_level_json_objects(text: &str) -> Option<Vec<&str>> {
    let trimmed = text.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return None;
    }

    let mut quoted = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut start: Option<usize> = None;
    let mut parts = Vec::new();

    for (idx, ch) in trimmed.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if quoted {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        if depth == 0 {
            if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                continue;
            }
            if ch == '{' {
                start = Some(idx);
                depth = 1;
                continue;
            }
            return None;
        }
        match ch {
            '"' => quoted = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let s = start.take()?;
                    parts.push(&trimmed[s..idx + ch.len_utf8()]);
                }
            }
            _ => {}
        }
    }

    if quoted || escaped || depth != 0 || parts.is_empty() {
        return None;
    }

    for part in &parts {
        let parsed: Value = serde_json::from_str(part).ok()?;
        if !parsed.is_object() || has_non_finite_number(&parsed, 0) {
            return None;
        }
    }

    Some(parts)
}

fn validate_value_against_schema(
    value: &Value,
    schema: Option<&ToolParameterProperty>,
    field_path: &str,
) -> Option<String> {
    let schema = schema?;
    match schema.param_type.as_str() {
        "array" => {
            let Value::Array(items) = value else {
                return Some(format!("Expected array for {field_path}."));
            };
            if let Some(item_schema) = schema.items.as_deref() {
                for (i, item) in items.iter().enumerate() {
                    if let Some(err) = validate_value_against_schema(
                        item,
                        Some(item_schema),
                        &format!("{field_path}[{i}]"),
                    ) {
                        return Some(err);
                    }
                }
            }
        }
        "integer" => {
            let ok = match value {
                Value::Number(n) => {
                    n.as_i64().is_some()
                        || n.as_u64().is_some()
                        || n.as_f64()
                            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
                }
                _ => false,
            };
            if !ok {
                return Some(format!("Expected integer for {field_path}."));
            }
        }
        "number" => {
            let ok = match value {
                Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
                _ => false,
            };
            if !ok {
                return Some(format!("Expected finite number for {field_path}."));
            }
        }
        "string" => {
            if !value.is_string() {
                return Some(format!("Expected string for {field_path}."));
            }
        }
        "boolean" => {
            if !value.is_boolean() {
                return Some(format!("Expected boolean for {field_path}."));
            }
        }
        "object" => {
            let Value::Object(map) = value else {
                return Some(format!("Expected object for {field_path}."));
            };
            if let Some(required) = &schema.required {
                for req_key in required {
                    if !map.contains_key(req_key) {
                        return Some(format!("Missing required field {field_path}.{req_key}."));
                    }
                }
            }
            if let Some(props) = &schema.properties {
                for (k, v) in map {
                    if let Some(err) =
                        validate_value_against_schema(v, props.get(k), &format!("{field_path}.{k}"))
                    {
                        return Some(err);
                    }
                }
            }
        }
        _ => {}
    }

    if let Some(enum_values) = &schema.enum_values {
        if !enum_values.is_empty() {
            let matches = value
                .as_str()
                .is_some_and(|s| enum_values.iter().any(|e| e == s));
            if !matches {
                return Some(format!("Invalid enum value for {field_path}."));
            }
        }
    }

    None
}

fn invalid_result(name: &str, reason: &str, detail: Option<String>) -> ArgumentRecoveryResult {
    let message = detail.unwrap_or_else(|| {
        format!(
            "Invalid arguments for {name}. Supply one complete JSON object matching its schema."
        )
    });
    ArgumentRecoveryResult {
        ok: false,
        args: None,
        recovered: false,
        repairs: Vec::new(),
        reason: Some(reason.to_string()),
        error_message: Some(message),
    }
}

/// Parses and validates tool arguments with strictly safe, non-inventive JSON recovery.
///
/// Repairs allowed:
/// - Stripping a single outer or embedded markdown JSON fence
/// - Escaping literal control characters inside JSON strings
/// - Removing trailing commas immediately before `}` or `]` outside strings
/// - Extracting a single unambiguous top-level JSON object surrounded by brief prose
///
/// Always enforces schema types, required fields, enum values, finite numbers,
/// prototype-pollution guards, and identical-edit rejection.
pub fn recover_tool_arguments(
    name: &str,
    raw: &Value,
    tools: &[ToolDefinitionSchema],
) -> ArgumentRecoveryResult {
    let Some(tool) = tools.iter().find(|t| t.name == name) else {
        return invalid_result(
            name,
            "unknown_tool",
            Some("The requested tool is unavailable.".to_string()),
        );
    };

    let mut repairs: Vec<String> = Vec::new();
    let parsed_value: Value;

    if let Value::String(raw_str) = raw {
        let mut text = raw_str.trim().to_string();
        if text.is_empty() {
            return invalid_result(name, "empty_input", None);
        }

        if let Some(caps) = FULL_FENCE_RE.captures(&text) {
            if let Some(inner) = caps.get(1) {
                text = inner.as_str().trim().to_string();
                repairs.push("stripped_markdown_fence".to_string());
            }
        }

        let try_parse = |candidate: &str| -> Option<Value> {
            let v: Value = serde_json::from_str(candidate).ok()?;
            if has_non_finite_number(&v, 0) {
                return None;
            }
            Some(v)
        };

        let mut parsed = try_parse(&text);

        // Attempt 1: escape literal control chars inside JSON strings
        if parsed.is_none() {
            let escaped = escape_controls(&text);
            if escaped != text {
                parsed = try_parse(&escaped);
                if parsed.is_some() {
                    repairs.push("escaped_control_chars".to_string());
                }
            }
        }

        // Attempt 2: strip trailing commas outside strings (+ control escaping)
        if parsed.is_none() {
            let (stripped, changed) = strip_trailing_commas(&text);
            if changed {
                parsed = try_parse(&stripped);
                if parsed.is_some() {
                    repairs.push("removed_trailing_commas".to_string());
                } else {
                    let escaped_and_stripped = escape_controls(&stripped);
                    parsed = try_parse(&escaped_and_stripped);
                    if parsed.is_some() {
                        repairs.push("removed_trailing_commas".to_string());
                        repairs.push("escaped_control_chars".to_string());
                    }
                }
            }
        }

        // Attempt 3: extract single unambiguous JSON object surrounded by prose/fence
        if parsed.is_none() {
            if let Some((extracted, repair)) = extract_single_json_object(&text) {
                parsed = try_parse(&extracted);
                if parsed.is_some() {
                    repairs.push(repair.to_string());
                } else {
                    let escaped = escape_controls(&extracted);
                    let (stripped, changed) = strip_trailing_commas(&escaped);
                    parsed = try_parse(&stripped);
                    if parsed.is_some() {
                        repairs.push(repair.to_string());
                        if escaped != extracted {
                            repairs.push("escaped_control_chars".to_string());
                        }
                        if changed {
                            repairs.push("removed_trailing_commas".to_string());
                        }
                    }
                }
            }
        }

        let Some(v) = parsed else {
            if let Some(glued) = split_top_level_json_objects(&text) {
                if glued.len() > 1 {
                    return invalid_result(
                        name,
                        "multiple_objects",
                        Some(format!(
                            "Invalid arguments for {name}. Multiple JSON objects received; supply exactly one complete JSON object."
                        )),
                    );
                }
            }
            return invalid_result(name, "malformed_json", None);
        };

        if UNSAFE_KEY_RAW_RE.is_match(raw_str) {
            return invalid_result(
                name,
                "unsafe_key",
                Some(format!(
                    "Invalid arguments for {name}. Unsafe property name rejected."
                )),
            );
        }

        parsed_value = v;
    } else {
        parsed_value = raw.clone();
    }

    let Value::Object(args) = parsed_value else {
        return invalid_result(name, "not_an_object", None);
    };

    if has_unsafe_keys(&Value::Object(args.clone()), 0) {
        return invalid_result(
            name,
            "unsafe_key",
            Some(format!(
                "Invalid arguments for {name}. Unsafe property name rejected."
            )),
        );
    }

    if name == "edit_file" {
        if let (Some(Value::String(target)), Some(Value::String(replacement))) =
            (args.get("target_content"), args.get("replacement_content"))
        {
            if target == replacement {
                return invalid_result(
                    name,
                    "identical_edit",
                    Some(
                        "Identical edit. Copy the original target_content from the file. Put the change only in replacement_content."
                            .to_string(),
                    ),
                );
            }
        }
    }

    if let Some(required) = &tool.parameters.required {
        for key in required {
            if !args.contains_key(key) {
                return invalid_result(name, "missing_required_field", None);
            }
        }
    }

    for (key, arg) in &args {
        if validate_value_against_schema(arg, tool.parameters.properties.get(key), key).is_some() {
            return invalid_result(name, "schema_type_mismatch", None);
        }
    }

    let recovered = !repairs.is_empty();
    ArgumentRecoveryResult {
        ok: true,
        args: Some(args),
        recovered,
        repairs,
        reason: None,
        error_message: None,
    }
}

/// Parses and validates tool arguments, returning [`InvalidToolArguments`] on failure.
pub fn parse_tool_arguments(
    name: &str,
    raw: &Value,
    tools: &[ToolDefinitionSchema],
) -> Result<Map<String, Value>, InvalidToolArguments> {
    let result = recover_tool_arguments(name, raw, tools);
    match (result.ok, result.args) {
        (true, Some(args)) => Ok(args),
        _ => Err(InvalidToolArguments::new(
            result.error_message.unwrap_or_else(|| {
                format!("Invalid arguments for {name}. Supply one complete JSON object matching its schema.")
            }),
            result.reason.unwrap_or_else(|| "invalid".to_string()),
        )),
    }
}

/// Returns true if `content` consists of 2+ complete JSON objects naming registered tools.
pub fn has_complete_glued_tool_call_payloads(
    content: &str,
    tools: &[ToolDefinitionSchema],
) -> bool {
    let Some(parts) = split_top_level_json_objects(content) else {
        return false;
    };
    if parts.len() <= 1 {
        return false;
    }
    let tool_names: HashSet<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    parts.iter().all(|part| {
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(part) else {
            return false;
        };
        obj.get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|n| !n.is_empty() && tool_names.contains(n))
    })
}

/// Returns true when `content` appears to be truncated or malformed glued JSON objects.
pub fn looks_like_truncated_glued_json(content: &str) -> bool {
    let trimmed = content.trim();
    if !trimmed.starts_with('{') {
        return false;
    }
    if split_top_level_json_objects(trimmed).is_some() {
        return false;
    }
    GLUED_OPEN_BRACE_RE.is_match(trimmed) || GLUED_NAME_FIELD_RE.find_iter(trimmed).count() >= 2
}

/// Atomically splits and validates 2+ glued JSON tool-call envelopes.
/// If any envelope fails validation (unsafe key, bad schema, identical edit), the entire
/// batch is rejected with `Err(InvalidToolArguments)` so no partial call executes.
pub fn parse_glued_tool_call_payloads(
    content: &str,
    tools: &[ToolDefinitionSchema],
) -> Result<Option<Vec<NormalizedToolCall>>, InvalidToolArguments> {
    let Some(parts) = split_top_level_json_objects(content) else {
        return Ok(None);
    };
    if parts.len() <= 1 {
        return Ok(None);
    }

    let tool_names: HashSet<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    let mut calls = Vec::with_capacity(parts.len());
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);

    for (i, part) in parts.iter().enumerate() {
        if UNSAFE_KEY_RAW_RE.is_match(part) {
            return Err(InvalidToolArguments::new(
                "Invalid tool call payload. Unsafe property name rejected.",
                "unsafe_key",
            ));
        }
        let Value::Object(envelope) = serde_json::from_str::<Value>(part).map_err(|_| {
            InvalidToolArguments::new(
                "Malformed JSON in glued tool call payload.",
                "malformed_json",
            )
        })?
        else {
            return Ok(None);
        };
        let raw_name = envelope
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if raw_name.is_empty() || !tool_names.contains(raw_name) {
            return Ok(None);
        }
        let raw_args = envelope
            .get("arguments")
            .or_else(|| envelope.get("parameters"))
            .or_else(|| envelope.get("args"));
        let Some(raw_args) = raw_args else {
            return Ok(None);
        };
        let parsed_args = parse_tool_arguments(raw_name, raw_args, tools)?;
        let seq = GLUED_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
        calls.push(NormalizedToolCall {
            id: format!("call_{ts}_{seq}_{i}"),
            call_type: "function".to_string(),
            function: NormalizedToolCallFunction {
                name: raw_name.to_string(),
                arguments: parsed_args,
            },
        });
    }

    Ok(Some(calls))
}

/// Fail-closed guard for native tool calls emitted with `finish_reason=length`.
pub fn guard_native_tool_calls_finish_reason(
    stop_reason: Option<&str>,
    has_native_tool_calls: bool,
) -> Result<(), InvalidToolArguments> {
    if has_native_tool_calls
        && stop_reason
            .is_some_and(|r| matches!(r.to_ascii_lowercase().as_str(), "length" | "max_tokens"))
    {
        return Err(InvalidToolArguments::new(
            TRUNCATED_TOOL_CALL_MESSAGE,
            "truncated_length",
        ));
    }
    Ok(())
}

/// Resolves fallback text-encoded tool calls while failing closed on `finish_reason=length`
/// or truncated glued JSON payloads.
///
/// Mirrors `resolveFallbackToolCalls` in `src/providers/llama-cpp.ts`.
pub fn resolve_fallback_tool_calls(
    content: &str,
    tools: &[ToolDefinitionSchema],
    stop_reason: Option<&str>,
) -> Result<FallbackToolCallResolution, InvalidToolArguments> {
    if stop_reason == Some("length") {
        let extracted = extract_tool_calls(content);
        if extracted.has_tool_calls
            || has_complete_glued_tool_call_payloads(content, tools)
            || looks_like_truncated_glued_json(content)
        {
            return Err(InvalidToolArguments::new(
                TRUNCATED_TOOL_CALL_MESSAGE,
                "truncated_length",
            ));
        }
        return Ok(FallbackToolCallResolution {
            tool_calls: Vec::new(),
            cleaned_content: content.to_string(),
        });
    }

    if let Some(glued) = parse_glued_tool_call_payloads(content, tools)? {
        return Ok(FallbackToolCallResolution {
            tool_calls: glued,
            cleaned_content: String::new(),
        });
    }

    if looks_like_truncated_glued_json(content) {
        return Err(InvalidToolArguments::new(
            "Truncated or malformed glued JSON tool call payload. No tool ran.",
            "truncated_glued_json",
        ));
    }

    let extracted = extract_tool_calls(content);
    if extracted.has_tool_calls {
        let tool_names: HashSet<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        let mut validated = Vec::with_capacity(extracted.tool_calls.len());
        for mut call in extracted.tool_calls {
            if !tool_names.contains(call.function.name.as_str()) {
                return Ok(FallbackToolCallResolution {
                    tool_calls: Vec::new(),
                    cleaned_content: content.to_string(),
                });
            }
            let args_val = Value::Object(call.function.arguments);
            call.function.arguments = parse_tool_arguments(&call.function.name, &args_val, tools)?;
            validated.push(call);
        }
        return Ok(FallbackToolCallResolution {
            tool_calls: validated,
            cleaned_content: extracted.cleaned_text,
        });
    }

    Ok(FallbackToolCallResolution {
        tool_calls: Vec::new(),
        cleaned_content: content.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolParameters;
    use serde_json::json;
    use std::collections::BTreeMap;

    fn prop(param_type: &str) -> ToolParameterProperty {
        ToolParameterProperty {
            param_type: param_type.to_string(),
            description: Some(param_type.to_string()),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        }
    }

    fn sample_tools() -> Vec<ToolDefinitionSchema> {
        let mut view_props = BTreeMap::new();
        view_props.insert("path".to_string(), prop("string"));
        view_props.insert("start_line".to_string(), prop("integer"));
        view_props.insert("end_line".to_string(), prop("integer"));

        let mut edit_props = BTreeMap::new();
        edit_props.insert("path".to_string(), prop("string"));
        edit_props.insert("target_content".to_string(), prop("string"));
        edit_props.insert("replacement_content".to_string(), prop("string"));

        let mut write_props = BTreeMap::new();
        write_props.insert("path".to_string(), prop("string"));
        write_props.insert("content".to_string(), prop("string"));

        let mut int_props = BTreeMap::new();
        int_props.insert("count".to_string(), prop("integer"));
        int_props.insert(
            "mode".to_string(),
            ToolParameterProperty {
                param_type: "string".to_string(),
                description: Some("mode".to_string()),
                enum_values: Some(vec!["fast".to_string(), "safe".to_string()]),
                items: None,
                properties: None,
                required: None,
            },
        );

        vec![
            ToolDefinitionSchema {
                name: "view_file".to_string(),
                description: "Read a file".to_string(),
                parameters: ToolParameters {
                    schema_type: "object".to_string(),
                    properties: view_props,
                    required: Some(vec!["path".to_string()]),
                },
            },
            ToolDefinitionSchema {
                name: "edit_file".to_string(),
                description: "Edit a file".to_string(),
                parameters: ToolParameters {
                    schema_type: "object".to_string(),
                    properties: edit_props,
                    required: Some(vec![
                        "path".to_string(),
                        "target_content".to_string(),
                        "replacement_content".to_string(),
                    ]),
                },
            },
            ToolDefinitionSchema {
                name: "write_file".to_string(),
                description: "Write a file".to_string(),
                parameters: ToolParameters {
                    schema_type: "object".to_string(),
                    properties: write_props,
                    required: Some(vec!["path".to_string(), "content".to_string()]),
                },
            },
            ToolDefinitionSchema {
                name: "int_tool".to_string(),
                description: "Test integer and enum validation".to_string(),
                parameters: ToolParameters {
                    schema_type: "object".to_string(),
                    properties: int_props,
                    required: Some(vec!["count".to_string()]),
                },
            },
        ]
    }

    #[test]
    fn split_top_level_json_objects_handles_glued_escapes_nested_and_emoji() {
        assert_eq!(
            split_top_level_json_objects(r#"{"a":1}{"b":2}"#),
            Some(vec![r#"{"a":1}"#, r#"{"b":2}"#])
        );
        assert_eq!(
            split_top_level_json_objects("  {\"a\": 1} \n\t {\"b\": 2}   {\"c\": 3}\n"),
            Some(vec![r#"{"a": 1}"#, r#"{"b": 2}"#, r#"{"c": 3}"#])
        );
        assert_eq!(
            split_top_level_json_objects(r#"{"a":1}"#),
            Some(vec![r#"{"a":1}"#])
        );

        let first = r#"{"path":"src/app.ts","target_content":"const s = \"hello {world} }\";","meta":{"lines":[1,{"end":2}]}}"#;
        let second = r#"{"path":"C:\\tmp\\","note":"closing \\"}"#;
        let combined = format!("{first}{second}");
        assert_eq!(
            split_top_level_json_objects(&combined),
            Some(vec![first, second])
        );

        let emoji1 = r#"{"msg":"🚀 {not a brace} \"ok\""}"#;
        let emoji2 = r#"{"ok":true}"#;
        let emoji_combined = format!("{emoji1}{emoji2}");
        assert_eq!(
            split_top_level_json_objects(&emoji_combined),
            Some(vec![emoji1, emoji2])
        );
    }

    #[test]
    fn split_top_level_json_objects_rejects_malformed_truncated_non_object_and_non_finite() {
        let rejected = [
            "",
            "   ",
            "{",
            r#"{"a":1"#,
            r#"{"a":1}{"b":2"#,
            r#"{"a":"unterminated}"#,
            r#"{"a":"unterminated\"}"#,
            r#"{"a":1}{"b":"cut off"#,
            r#"{"a":1}}"#,
            "}{",
            r#"{"a":1},{"b":2}"#,
            r#"{"a":1} trailing"#,
            r#"prefix {"a":1}{"b":2}"#,
            r#"{"a":1} junk {"b":2}"#,
            r#"{"a":1}"str""#,
            "[1,2][3,4]",
            "null",
            "true",
            "42",
            "{a:1}{b:2}",
            r#"{"a":1,}{"b":2}"#,
            r#"{"a":NaN}"#,
            r#"{"a":Infinity}"#,
            r#"{"a":-Infinity}"#,
            r#"{"a":1}{"b":NaN}"#,
            r#"{"a":1}{"b":Infinity}"#,
            r#"{"a":1e309}"#,
            r#"{{"a":1}}"#,
            r#"{"arr":[1}}"#,
            "{\"a\":\"raw\nnewline\"}",
        ];
        for input in rejected {
            assert_eq!(
                split_top_level_json_objects(input),
                None,
                "Expected None for: {input:?}"
            );
        }
    }

    #[test]
    fn recover_tool_arguments_repairs_controls_trailing_commas_and_fences() {
        let tools = sample_tools();
        let raw = Value::String(
            "Sure, here is the call:\n```json\n{\"path\":\"src/a.ts\",\"target_content\":\"a\nb\",\"replacement_content\":\"c\nd\",}\n```\nDone."
                .to_string(),
        );
        let res = recover_tool_arguments("edit_file", &raw, &tools);
        assert!(res.ok);
        assert!(res.recovered);
        let args = res.args.expect("args");
        assert_eq!(args["path"], "src/a.ts");
        assert_eq!(args["target_content"], "a\nb");
        assert_eq!(args["replacement_content"], "c\nd");
        assert!(!res.repairs.is_empty());

        let nested =
            Value::String(r#"{"path":"src/a.ts","start_line":1,"end_line":20,}"#.to_string());
        let nested_res = recover_tool_arguments("view_file", &nested, &tools);
        assert!(nested_res.ok);
        assert!(nested_res.recovered);
        assert_eq!(nested_res.args.expect("args")["start_line"], 1);

        // Full-string fence with multiline control characters
        let input = json!({
            "path": "a.ts",
            "target_content": "say(\"don't\")",
            "replacement_content": "a\n\tb\r\n"
        });
        let malformed = serde_json::to_string(&input)
            .expect("serialize")
            .replace("\\n", "\n")
            .replace("\\t", "\t");
        let fenced = Value::String(format!("```json\n{malformed}\n```"));
        let parsed = parse_tool_arguments("edit_file", &fenced, &tools).expect("parsed");
        assert_eq!(Value::Object(parsed), input);
    }

    #[test]
    fn recover_tool_arguments_rejects_truncated_unsafe_coerced_and_identical_edits() {
        let tools = sample_tools();
        let truncated = [
            (
                "edit_file",
                r#"{"path":"src/a.ts","target_content":"old","replacement_content":"new"#,
            ),
            (
                "write_file",
                r#"{"path":"src/a.ts","content":"export const x = 1;"#,
            ),
            (
                "write_file",
                r#"{"path":"src/a.ts","content":"function f() { return 1; }"#,
            ),
            ("view_file", r#"{"path":"src/a.ts","start_line":1"#),
            ("view_file", r#"{"path":"src/a.ts","start_line":NaN}"#),
            ("view_file", r#"{"path":"src/a.ts","start_line":Infinity}"#),
            ("view_file", r#"{"path":"src/a.ts","start_line":-Infinity}"#),
        ];
        for (tool, raw) in truncated {
            let v = Value::String(raw.to_string());
            let res = recover_tool_arguments(tool, &v, &tools);
            assert!(!res.ok, "Must reject truncated {tool}: {raw}");
            assert!(parse_tool_arguments(tool, &v, &tools).is_err());
        }

        // Glued multiple objects rejected for single tool call
        let glued = Value::String(r#"{"path":"a.ts"}{"path":"b.ts"}"#.to_string());
        let glued_res = recover_tool_arguments("view_file", &glued, &tools);
        assert!(!glued_res.ok);
        assert_eq!(glued_res.reason.as_deref(), Some("multiple_objects"));

        // Prototype pollution guards (top-level and nested)
        for unsafe_json in [
            r#"{"path":"a.ts","__proto__":{"polluted":true}}"#,
            r#"{"path":"a.ts","constructor":{"prototype":{"polluted":true}}}"#,
            r#"{"path":"a.ts","prototype":{"x":1}}"#,
            r#"{"path":"a.ts","nested":{"__proto__":{"polluted":true}}}"#,
        ] {
            let v = Value::String(unsafe_json.to_string());
            let res = recover_tool_arguments("view_file", &v, &tools);
            assert!(!res.ok);
            assert_eq!(res.reason.as_deref(), Some("unsafe_key"));
        }

        // Identical no-op edit_file guard
        let noop = json!({"path":"a.ts","target_content":"same","replacement_content":"same"});
        let noop_res = recover_tool_arguments("edit_file", &noop, &tools);
        assert!(!noop_res.ok);
        assert_eq!(noop_res.reason.as_deref(), Some("identical_edit"));
        assert!(noop_res
            .error_message
            .as_deref()
            .is_some_and(|m| m.contains("Identical edit")));

        // Coercion, integer, enum, unknown tool, empty, and huge garbage
        let bad_cases: Vec<(&str, Value)> = vec![
            ("view_file", Value::String(String::new())),
            ("view_file", Value::String("   ".to_string())),
            (
                "view_file",
                Value::String(r#"{"path":"a.ts"} {"path":"b.ts"}"#.to_string()),
            ),
            (
                "view_file",
                Value::String(r#"{"path":"a.ts","start_line":"1"}"#.to_string()),
            ),
            ("int_tool", Value::String(r#"{"count":1.5}"#.to_string())),
            (
                "int_tool",
                Value::String(r#"{"count":1,"mode":"unsafe"}"#.to_string()),
            ),
            ("nonexistent", json!({"path":"a.ts"})),
            ("view_file", Value::String("x".repeat(200_000))),
            ("view_file", Value::Null),
            ("view_file", json!([])),
            ("view_file", json!({})),
            ("view_file", json!({"path": 1})),
            ("view_file", json!({"file": "a"})),
        ];
        for (tool, val) in bad_cases {
            let res = recover_tool_arguments(tool, &val, &tools);
            assert!(!res.ok, "Should reject {tool} with {val:?}");
            assert!(parse_tool_arguments(tool, &val, &tools).is_err());
        }
    }

    #[test]
    fn fail_closed_on_finish_reason_length_for_native_and_fallback_calls() {
        let tools = sample_tools();

        // Native tool call truncated at length limit fails closed
        let native_err = guard_native_tool_calls_finish_reason(Some("length"), true)
            .expect_err("must reject native call on length");
        assert!(native_err.message.contains("finish_reason=length"));
        assert!(guard_native_tool_calls_finish_reason(Some("length"), false).is_ok());
        assert!(guard_native_tool_calls_finish_reason(Some("stop"), true).is_ok());

        // XML text tool call truncated at length limit
        let xml = r#"<tool_call>{"name":"edit_file","arguments":{"path":"a.ts","target_content":"old","replacement_content":"new"}}</tool_call>"#;
        let err =
            resolve_fallback_tool_calls(xml, &tools, Some("length")).expect_err("xml at length");
        assert!(err.message.contains("finish_reason=length"));

        // Glued JSON tool calls truncated at length limit
        let glued = r#"{"name":"view_file","arguments":{"path":"a.ts"}}{"name":"edit_file","arguments":{"path":"b.ts","target_content":"x","replacement_content":"y"}}"#;
        let err = resolve_fallback_tool_calls(glued, &tools, Some("length"))
            .expect_err("glued at length");
        assert!(err.message.contains("finish_reason=length"));

        // Plain text truncated at length limit returns normally
        let plain = "Here is a partial explanation of how the parser works...";
        let res = resolve_fallback_tool_calls(plain, &tools, Some("length")).expect("plain text");
        assert!(res.tool_calls.is_empty());
        assert_eq!(res.cleaned_content, plain);

        // Unclosed XML tool_call tag truncated at length limit does not execute
        let unclosed_xml =
            r#"<tool_call>{"name":"write_file","arguments":{"path":"a.ts","content":"partial"#;
        let res2 = resolve_fallback_tool_calls(unclosed_xml, &tools, Some("length"))
            .expect("unclosed xml");
        assert!(res2.tool_calls.is_empty());
    }

    #[test]
    fn resolves_complete_glued_tool_calls_and_rejects_invalid_batches_atomically() {
        let tools = sample_tools();

        let valid = r#"{"name":"edit_file","arguments":{"path":"src/a.ts","target_content":"const x = { a: 1 };","replacement_content":"const x = { a: 2 };"}}{"name":"view_file","arguments":{"path":"src/b.ts"}}"#;
        let res = resolve_fallback_tool_calls(valid, &tools, Some("stop")).expect("valid glued");
        assert_eq!(res.tool_calls.len(), 2);
        assert_eq!(res.tool_calls[0].function.name, "edit_file");
        assert_eq!(res.tool_calls[1].function.name, "view_file");
        assert_eq!(res.cleaned_content, "");

        // Unsafe outer envelope rejected
        let unsafe_env = r#"{"name":"view_file","arguments":{"path":"a.ts"}}{"__proto__":{"polluted":true},"name":"view_file","arguments":{"path":"b.ts"}}"#;
        assert!(resolve_fallback_tool_calls(unsafe_env, &tools, Some("stop")).is_err());

        // One invalid call rejects entire batch
        let partial_bad = r#"{"name":"view_file","arguments":{"path":"a.ts"}}{"name":"edit_file","arguments":{"path":"b.ts","target_content":"same","replacement_content":"same"}}"#;
        assert!(resolve_fallback_tool_calls(partial_bad, &tools, Some("stop")).is_err());

        // Truncated second object rejects entire batch
        let truncated_second = r#"{"name":"view_file","arguments":{"path":"a.ts"}}{"name":"edit_file","arguments":{"path":"b.ts","target_content":"old","replacement_content":"new"#;
        assert!(resolve_fallback_tool_calls(truncated_second, &tools, Some("stop")).is_err());
    }

    #[test]
    fn guard_native_tool_calls_finish_reason_rejects_length_and_max_tokens() {
        for reason in ["length", "max_tokens", "MAX_TOKENS"] {
            assert!(
                guard_native_tool_calls_finish_reason(Some(reason), true).is_err(),
                "must reject truncated native tool call for finish reason {reason}"
            );
            assert!(guard_native_tool_calls_finish_reason(Some(reason), false).is_ok());
        }
        assert!(guard_native_tool_calls_finish_reason(Some("stop"), true).is_ok());
        assert!(guard_native_tool_calls_finish_reason(Some("end_turn"), true).is_ok());
        assert!(guard_native_tool_calls_finish_reason(None, true).is_ok());
    }
}

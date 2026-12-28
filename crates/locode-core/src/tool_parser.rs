//! Universal tool-call fallback and reasoning rescue parser.
//!
//! Faithful port of `src/utils/tool-parser.ts`. Rescues tool calls when small local
//! models emit raw XML, fenced JSON, Python-style calls, or inline JSON inside
//! `message.content` instead of native `tool_calls`.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

static CALL_SEQ: AtomicU64 = AtomicU64::new(0);

/// Default tool names recognized by the Python-style fallback regex.
pub const DEFAULT_KNOWN_TOOLS: &[&str] = &[
    "view_file",
    "edit_file",
    "multi_edit_file",
    "write_file",
    "run_command",
    "list_dir",
    "search_code",
    "semantic_search",
    "batch_read_files",
    "fetch_web",
    "search_web",
    "delegate_task",
];

static TOOL_CALL_XML_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<tool_call>([\s\S]*?)</tool_call>").expect("static regex"));
static TOOL_NAME_FIELD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)"name"\s*:\s*"([^"]+)""#).expect("static regex"));
static FUNCTION_TAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<(?:function|call)[=:\s]+([a-zA-Z0-9_\-.]+)>([\s\S]*?)</(?:function|call)>")
        .expect("static regex")
});
static CODE_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?is)```(?:tool_call|json)?\s*(\{\s*"name"\s*:\s*"[^"]+".*?\})\s*```"#)
        .expect("static regex")
});
static EMBEDDED_JSON_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"\{\s*"name"\s*:\s*"([a-zA-Z0-9_\-.]+)"\s*,\s*"(?:arguments|parameters|args)"\s*:\s*(\{[\s\S]*?\})\s*\}"#)
        .expect("static regex")
});
static KWARG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"([a-zA-Z0-9_]+)\s*=\s*(?:"([^"\\]*(?:\\.[^"\\]*)*)"|'([^'\\]*(?:\\.[^'\\]*)*)'|([^,\s)]+))"#,
    )
    .expect("static regex")
});

/// Function payload inside a [`NormalizedToolCall`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedToolCallFunction {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// OpenAI-style normalized tool call extracted from assistant text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: NormalizedToolCallFunction,
}

/// Output of [`extract_tool_calls`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolParseResult {
    pub tool_calls: Vec<NormalizedToolCall>,
    pub cleaned_text: String,
    pub has_tool_calls: bool,
}

fn next_call_id(index: usize) -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("call_{ts}_{seq}_{index}")
}

fn has_unsafe_key(obj: &Map<String, Value>) -> bool {
    obj.keys()
        .any(|k| k == "__proto__" || k == "constructor" || k == "prototype")
}

/// Safely normalizes `arguments` / `parameters` / `args` into a JSON object map.
fn normalize_arguments(raw_args: Option<&Value>) -> Map<String, Value> {
    let Some(val) = raw_args else {
        return Map::new();
    };
    match val {
        Value::Null | Value::Bool(false) => Map::new(),
        Value::Object(map) => {
            if has_unsafe_key(map) {
                Map::new()
            } else {
                map.clone()
            }
        }
        Value::String(raw) => normalize_string_arguments(raw),
        _ => Map::new(),
    }
}

fn normalize_string_arguments(raw: &str) -> Map<String, Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Map::new();
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
        return match parsed {
            Value::Object(map) => {
                if has_unsafe_key(&map) {
                    Map::new()
                } else {
                    map
                }
            }
            other => {
                let mut m = Map::new();
                m.insert("value".to_string(), other);
                m
            }
        };
    }
    // Relaxed single-quote fallback matching TS `tool-parser.ts`.
    let relaxed = trimmed.replace('\'', "\"").replace("\\\"", "'");
    let relaxed_ts = trimmed.replace('\'', "\"").replace("\\'", "'");
    for candidate in [relaxed_ts, relaxed] {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&candidate) {
            if !has_unsafe_key(&map) {
                return map;
            }
        }
    }
    let mut m = Map::new();
    m.insert("raw".to_string(), Value::String(raw.to_string()));
    m
}

/// Parses Python-style `key="val"` keyword arguments inside function call parentheses.
fn parse_kwargs(args_str: &str) -> Map<String, Value> {
    let mut result = Map::new();
    let trimmed = args_str.trim();
    if trimmed.is_empty() {
        return result;
    }
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
            if !has_unsafe_key(&map) {
                return map;
            }
        }
    }

    for caps in KWARG_RE.captures_iter(trimmed) {
        let Some(key_m) = caps.get(1) else {
            continue;
        };
        let key = key_m.as_str();
        if key == "__proto__" || key == "constructor" || key == "prototype" {
            continue;
        }
        let val = if let Some(dq) = caps.get(2) {
            Value::String(dq.as_str().replace("\\n", "\n").replace("\\\"", "\""))
        } else if let Some(sq) = caps.get(3) {
            Value::String(sq.as_str().replace("\\n", "\n").replace("\\'", "'"))
        } else if let Some(bare) = caps.get(4) {
            let raw_val = bare.as_str();
            if raw_val == "true" {
                Value::Bool(true)
            } else if raw_val == "false" {
                Value::Bool(false)
            } else if let Ok(n) = raw_val.parse::<i64>() {
                Value::Number(Number::from(n))
            } else if let Ok(f) = raw_val.parse::<f64>() {
                Number::from_f64(f)
                    .map(Value::Number)
                    .unwrap_or_else(|| Value::String(raw_val.to_string()))
            } else {
                Value::String(raw_val.to_string())
            }
        } else {
            continue;
        };
        result.insert(key.to_string(), val);
    }
    result
}

fn extract_args_field(obj: &Map<String, Value>) -> Option<&Value> {
    obj.get("arguments")
        .or_else(|| obj.get("parameters"))
        .or_else(|| obj.get("args"))
}

fn push_call(calls: &mut Vec<NormalizedToolCall>, name: &str, args: Map<String, Value>) {
    let idx = calls.len();
    calls.push(NormalizedToolCall {
        id: next_call_id(idx),
        call_type: "function".to_string(),
        function: NormalizedToolCallFunction {
            name: name.trim().to_string(),
            arguments: args,
        },
    });
}

/// Extracts fallback tool calls from assistant content using [`DEFAULT_KNOWN_TOOLS`].
pub fn extract_tool_calls(content: &str) -> ToolParseResult {
    extract_tool_calls_with_tools(content, DEFAULT_KNOWN_TOOLS)
}

/// Extracts fallback tool calls from assistant content with a custom list of known tool names.
///
/// Order of rescue strategies matches `src/utils/tool-parser.ts`:
/// 1. `<tool_call>{...}</tool_call>` (Qwen XML format)
/// 2. `<function=name>{...}</function>` / `<call:name>{...}</call>`
/// 3. Fenced markdown ```` ```tool_call ```` / ```` ```json ```` with `{"name": "..."}`
/// 4. Python-style `tool_name(key="val", ...)` for `known_tools`
/// 5. Inline embedded `{"name": "...", "arguments": {...}}`
/// 6. Entire response body is a JSON object with a string `name` field
pub fn extract_tool_calls_with_tools(content: &str, known_tools: &[&str]) -> ToolParseResult {
    if content.is_empty() {
        return ToolParseResult {
            tool_calls: Vec::new(),
            cleaned_text: String::new(),
            has_tool_calls: false,
        };
    }

    let mut calls = Vec::new();

    // 1. <tool_call>{...}</tool_call>
    for caps in TOOL_CALL_XML_RE.captures_iter(content) {
        let block = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        if let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(block) {
            if let Some(name) = parsed.get("name").and_then(Value::as_str) {
                if !name.trim().is_empty() && !has_unsafe_key(&parsed) {
                    let args = normalize_arguments(extract_args_field(&parsed));
                    push_call(&mut calls, name, args);
                }
            }
        } else if let Some(name_caps) = TOOL_NAME_FIELD_RE.captures(block) {
            if let Some(name) = name_caps.get(1).map(|m| m.as_str().trim()) {
                if !name.is_empty() {
                    push_call(&mut calls, name, Map::new());
                }
            }
        }
    }
    if !calls.is_empty() {
        let cleaned = TOOL_CALL_XML_RE.replace_all(content, "").trim().to_string();
        return ToolParseResult {
            tool_calls: calls,
            cleaned_text: cleaned,
            has_tool_calls: true,
        };
    }

    // 2. <function=name>{...}</function> or <call:name>{...}</call>
    for caps in FUNCTION_TAG_RE.captures_iter(content) {
        let name = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let body = caps.get(2).map(|m| m.as_str().trim()).unwrap_or("");
        if !name.is_empty() {
            let args = normalize_string_arguments(body);
            push_call(&mut calls, name, args);
        }
    }
    if !calls.is_empty() {
        let cleaned = FUNCTION_TAG_RE.replace_all(content, "").trim().to_string();
        return ToolParseResult {
            tool_calls: calls,
            cleaned_text: cleaned,
            has_tool_calls: true,
        };
    }

    // 3. Markdown code blocks ```tool_call or ```json containing {"name": "..."}
    for caps in CODE_BLOCK_RE.captures_iter(content) {
        let block = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        if let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(block) {
            if let Some(name) = parsed.get("name").and_then(Value::as_str) {
                if !name.trim().is_empty() && !has_unsafe_key(&parsed) {
                    let args = normalize_arguments(extract_args_field(&parsed));
                    push_call(&mut calls, name, args);
                }
            }
        }
    }
    if !calls.is_empty() {
        let cleaned = CODE_BLOCK_RE.replace_all(content, "").trim().to_string();
        return ToolParseResult {
            tool_calls: calls,
            cleaned_text: cleaned,
            has_tool_calls: true,
        };
    }

    // 4. Python-style tool_name(...)
    let escaped_names: Vec<String> = known_tools
        .iter()
        .filter(|n| !n.trim().is_empty())
        .map(|n| regex::escape(n.trim()))
        .collect();
    if !escaped_names.is_empty() {
        let pattern = format!(
            r"(?is)(?:^|\n)\s*({})\(([\s\S]*?)\)(?:\s*\n|$)",
            escaped_names.join("|")
        );
        if let Ok(python_re) = Regex::new(&pattern) {
            for caps in python_re.captures_iter(content) {
                let name = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
                let arg_str = caps.get(2).map(|m| m.as_str().trim()).unwrap_or("");
                if !name.is_empty() {
                    let args = parse_kwargs(arg_str);
                    push_call(&mut calls, name, args);
                }
            }
            if !calls.is_empty() {
                let cleaned = python_re.replace_all(content, "").trim().to_string();
                return ToolParseResult {
                    tool_calls: calls,
                    cleaned_text: cleaned,
                    has_tool_calls: true,
                };
            }
        }
    }

    // 5. Embedded JSON {"name": "...", "arguments": {...}}
    for caps in EMBEDDED_JSON_RE.captures_iter(content) {
        let name = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let arg_json = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        if let Ok(Value::Object(args)) = serde_json::from_str::<Value>(arg_json) {
            if !name.is_empty() && !has_unsafe_key(&args) {
                push_call(&mut calls, name, args);
            }
        }
    }
    if !calls.is_empty() {
        let cleaned = EMBEDDED_JSON_RE.replace_all(content, "").trim().to_string();
        return ToolParseResult {
            tool_calls: calls,
            cleaned_text: cleaned,
            has_tool_calls: true,
        };
    }

    // 6. Entire text is a JSON object with a string `name` field
    let trimmed = content.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        if let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(trimmed) {
            if let Some(name) = parsed.get("name").and_then(Value::as_str) {
                if !name.trim().is_empty() && !has_unsafe_key(&parsed) {
                    let args = normalize_arguments(extract_args_field(&parsed));
                    push_call(&mut calls, name, args);
                    return ToolParseResult {
                        tool_calls: calls,
                        cleaned_text: String::new(),
                        has_tool_calls: true,
                    };
                }
            }
        }
    }

    ToolParseResult {
        tool_calls: Vec::new(),
        cleaned_text: trimmed.to_string(),
        has_tool_calls: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extracts_standard_qwen_tool_call_tags_with_json_arguments() {
        let content = "I will read the project entry point.\n<tool_call>\n{\"name\": \"view_file\", \"arguments\": {\"path\": \"src/index.ts\"}}\n</tool_call>";
        let result = extract_tool_calls(content);
        assert!(result.has_tool_calls);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].function.name, "view_file");
        assert_eq!(
            Value::Object(result.tool_calls[0].function.arguments.clone()),
            json!({ "path": "src/index.ts" })
        );
        assert_eq!(result.cleaned_text, "I will read the project entry point.");
    }

    #[test]
    fn extracts_qwen_tool_call_with_stringified_json_arguments() {
        let content = r#"<tool_call>
{"name": "edit_file", "arguments": "{\"path\": \"app.ts\", \"target_content\": \"foo\", \"replacement_content\": \"bar\"}"}
</tool_call>"#;
        let result = extract_tool_calls(content);
        assert!(result.has_tool_calls);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].function.name, "edit_file");
        assert_eq!(
            Value::Object(result.tool_calls[0].function.arguments.clone()),
            json!({
                "path": "app.ts",
                "target_content": "foo",
                "replacement_content": "bar"
            })
        );
        assert_eq!(result.cleaned_text, "");
    }

    #[test]
    fn extracts_qwen_tool_call_with_parameters_or_args_alias() {
        let content = r#"<tool_call>
{"name": "run_command", "parameters": {"command": "npm test"}}
</tool_call>"#;
        let result = extract_tool_calls(content);
        assert!(result.has_tool_calls);
        assert_eq!(result.tool_calls[0].function.name, "run_command");
        assert_eq!(
            Value::Object(result.tool_calls[0].function.arguments.clone()),
            json!({ "command": "npm test" })
        );

        let args_alias = r#"<tool_call>{"name": "list_dir", "args": {"path": "src"}}</tool_call>"#;
        let r2 = extract_tool_calls(args_alias);
        assert!(r2.has_tool_calls);
        assert_eq!(r2.tool_calls[0].function.name, "list_dir");
        assert_eq!(
            Value::Object(r2.tool_calls[0].function.arguments.clone()),
            json!({ "path": "src" })
        );
    }

    #[test]
    fn extracts_multiple_sequential_tool_call_blocks() {
        let content = "<tool_call>\n{\"name\": \"view_file\", \"arguments\": {\"path\": \"file1.ts\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"view_file\", \"arguments\": {\"path\": \"file2.ts\"}}\n</tool_call>";
        let result = extract_tool_calls(content);
        assert!(result.has_tool_calls);
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(
            Value::Object(result.tool_calls[0].function.arguments.clone()),
            json!({ "path": "file1.ts" })
        );
        assert_eq!(
            Value::Object(result.tool_calls[1].function.arguments.clone()),
            json!({ "path": "file2.ts" })
        );
        assert_eq!(result.cleaned_text, "");
    }

    #[test]
    fn extracts_function_and_call_tags() {
        let content =
            "Let me inspect the directory:\n<function=list_dir>{\"path\": \".\"}</function>";
        let result = extract_tool_calls(content);
        assert!(result.has_tool_calls);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].function.name, "list_dir");
        assert_eq!(
            Value::Object(result.tool_calls[0].function.arguments.clone()),
            json!({ "path": "." })
        );
        assert_eq!(result.cleaned_text, "Let me inspect the directory:");

        let call_tag = r#"<call:view_file>{"path": "README.md"}</call>"#;
        let r2 = extract_tool_calls(call_tag);
        assert!(r2.has_tool_calls);
        assert_eq!(r2.tool_calls[0].function.name, "view_file");
    }

    #[test]
    fn extracts_fenced_code_block_and_embedded_and_full_json() {
        let fenced = "Here:\n```tool_call\n{\"name\": \"view_file\", \"arguments\": {\"path\": \"a.ts\"}}\n```";
        let r1 = extract_tool_calls(fenced);
        assert!(r1.has_tool_calls);
        assert_eq!(r1.tool_calls[0].function.name, "view_file");
        assert_eq!(r1.cleaned_text, "Here:");

        let embedded = r#"Calling {"name": "search_code", "arguments": {"pattern": "TODO"}} now"#;
        let r2 = extract_tool_calls(embedded);
        assert!(r2.has_tool_calls);
        assert_eq!(r2.tool_calls[0].function.name, "search_code");

        let full = r#"{"name": "list_dir", "arguments": {"path": "."}}"#;
        let r3 = extract_tool_calls(full);
        assert!(r3.has_tool_calls);
        assert_eq!(r3.cleaned_text, "");
    }

    #[test]
    fn extracts_python_style_function_call_syntax() {
        let content = "I will run the test suite:\nrun_command(command=\"npm run build\")";
        let result = extract_tool_calls(content);
        assert!(result.has_tool_calls);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].function.name, "run_command");
        assert_eq!(
            Value::Object(result.tool_calls[0].function.arguments.clone()),
            json!({ "command": "npm run build" })
        );

        let typed = "search_code(pattern='foo', max_results=10, case_sensitive=true)";
        let r2 = extract_tool_calls(typed);
        assert!(r2.has_tool_calls);
        assert_eq!(
            Value::Object(r2.tool_calls[0].function.arguments.clone()),
            json!({ "pattern": "foo", "max_results": 10, "case_sensitive": true })
        );
    }

    #[test]
    fn preserves_thinking_blocks_while_rescuing_tool_call() {
        let content = "<think>\nI need to check package.json to verify scripts.\n</think>\n<tool_call>\n{\"name\": \"view_file\", \"arguments\": {\"path\": \"package.json\"}}\n</tool_call>";
        let result = extract_tool_calls(content);
        assert!(result.has_tool_calls);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].function.name, "view_file");
        assert!(result.cleaned_text.contains("<think>"));
        assert!(!result.cleaned_text.contains("<tool_call>"));
    }

    #[test]
    fn returns_false_on_normal_conversational_text_and_empty_input() {
        let content = "I have completed the task and updated the configuration files.";
        let result = extract_tool_calls(content);
        assert!(!result.has_tool_calls);
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.cleaned_text, content);

        let empty = extract_tool_calls("");
        assert!(!empty.has_tool_calls);
        assert_eq!(empty.cleaned_text, "");
    }

    #[test]
    fn rejects_unsafe_prototype_keys_and_handles_truncated_xml() {
        let unsafe_xml = r#"<tool_call>{"name":"view_file","__proto__":{"polluted":true},"arguments":{"path":"a.ts"}}</tool_call>"#;
        let r1 = extract_tool_calls(unsafe_xml);
        assert!(!r1.has_tool_calls);

        let truncated_xml = r#"<tool_call>{"name":"view_file","arguments":{"path":"a.ts""#;
        let r2 = extract_tool_calls(truncated_xml);
        assert!(!r2.has_tool_calls);

        let unclosed_obj = r#"<tool_call>{"name":"view_file","arguments":"cut</tool_call>"#;
        let r3 = extract_tool_calls(unclosed_obj);
        assert!(r3.has_tool_calls);
        assert_eq!(r3.tool_calls[0].function.name, "view_file");
        assert!(r3.tool_calls[0].function.arguments.is_empty());
    }
}

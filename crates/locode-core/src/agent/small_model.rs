//! Small-model task-mode classification, tool schema reduction, and pre-dispatch guards.
//!
//! Faithful port of `src/agent/small-model.ts`.

use crate::types::{
    AgentContext, ChatMessage, MessageRole, ProviderType, ToolCallArguments, ToolDefinitionSchema,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

const SMALL_MODELS: &[&str] = &["lfm", "spark", "qwen35-4b", "gemma4-e4b"];

/// All supported Locode task execution modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentTaskMode {
    Ask,
    Plan,
    Build,
    Debug,
    Review,
    Refactor,
    Test,
    Research,
}

impl AgentTaskMode {
    pub const ALL: &'static [AgentTaskMode] = &[
        AgentTaskMode::Ask,
        AgentTaskMode::Plan,
        AgentTaskMode::Build,
        AgentTaskMode::Debug,
        AgentTaskMode::Review,
        AgentTaskMode::Refactor,
        AgentTaskMode::Test,
        AgentTaskMode::Research,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Plan => "plan",
            Self::Build => "build",
            Self::Debug => "debug",
            Self::Review => "review",
            Self::Refactor => "refactor",
            Self::Test => "test",
            Self::Research => "research",
        }
    }

    pub fn allowlist(self) -> &'static [&'static str] {
        match self {
            Self::Ask | Self::Plan => &["view_file", "list_dir", "search_code"],
            Self::Review => &[
                "view_file",
                "list_dir",
                "search_code",
                "run_command",
                "get_diagnostics",
                "worktree_list",
            ],
            Self::Research => &[
                "view_file",
                "list_dir",
                "search_code",
                "search_web",
                "fetch_web",
            ],
            Self::Build | Self::Debug | Self::Refactor | Self::Test => &[
                "view_file",
                "list_dir",
                "search_code",
                "edit_file",
                "write_file",
                "run_command",
                "get_diagnostics",
                "worktree_create",
                "worktree_list",
                "worktree_remove",
            ],
        }
    }
}

pub const AGENT_TASK_MODES: &[AgentTaskMode] = AgentTaskMode::ALL;

fn is_mutating_tool(name: &str) -> bool {
    matches!(
        name,
        "edit_file" | "write_file" | "multi_edit_file" | "patch_file"
    )
}

fn short_description(name: &str) -> Option<&'static str> {
    match name {
        "view_file" => {
            Some("Use first when a filename is known. Read a project-relative file or line range.")
        }
        "edit_file" => {
            Some("Replace exact target_content (without line numbers) with replacement_content.")
        }
        "search_code" => Some("Locate code by pattern when the file is unknown."),
        "list_dir" => Some("List files in a directory."),
        "write_file" => Some("Create or overwrite a file."),
        "run_command" => Some("Run a shell command in the workspace."),
        "search_web" => Some("Search the live web."),
        "fetch_web" => Some("Fetch content from a URL."),
        "delegate_task" => Some("Delegate an isolated subtask."),
        "get_diagnostics" => {
            Some("Get compiler/syntax/type diagnostics (Rust, TS/JS, JSON, Py, Go).")
        }
        "worktree_create" => Some("Create isolated git worktree under .locode/worktrees/."),
        "worktree_list" => Some("List git worktrees."),
        "worktree_remove" => Some("Remove worktree under .locode/worktrees/."),
        _ => None,
    }
}

fn camel_to_snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn shorten_prop_description(desc: &str) -> String {
    let trimmed = desc.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let first_sentence = trimmed.split('.').next().unwrap_or(trimmed).trim();
    if first_sentence.chars().count() <= 64 {
        first_sentence.to_string()
    } else {
        let mut s: String = first_sentence.chars().take(61).collect();
        if let Some(ws) = s.rfind(' ') {
            if ws >= 32 {
                s.truncate(ws);
            }
        }
        s.push_str("...");
        s
    }
}

/// Produces ultra-lean tool schemas for local/compact models while preserving every
/// required parameter, type, enum, item schema, and `path` hint intact.
///
/// Specifically:
/// - Applies concise tool descriptions (or first sentence <= 64 chars for dynamic/MCP tools).
/// - Removes non-required camelCase alias duplicates when the snake_case sibling exists
///   (e.g. `validateSyntax` alongside `validate_syntax`).
/// - Trims verbose property descriptions to short single-line hints.
pub fn compact_tool_schemas(tools: &[ToolDefinitionSchema]) -> Vec<ToolDefinitionSchema> {
    tools
        .iter()
        .cloned()
        .map(|mut tool| {
            tool.description = short_description(&tool.name)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| shorten_prop_description(&tool.description));

            let required_set: HashSet<String> = tool
                .parameters
                .required
                .clone()
                .unwrap_or_default()
                .into_iter()
                .collect();
            let existing_keys: HashSet<String> =
                tool.parameters.properties.keys().cloned().collect();

            let mut new_props = BTreeMap::new();
            for (key, mut prop) in tool.parameters.properties {
                // Drop redundant camelCase alias when canonical snake_case exists and alias isn't required.
                if key.chars().any(|c| c.is_ascii_uppercase()) && !required_set.contains(&key) {
                    let snake = camel_to_snake(&key);
                    if snake != key && existing_keys.contains(&snake) {
                        continue;
                    }
                }
                if key != "path" {
                    let is_self_explanatory = matches!(
                        key.as_str(),
                        "start_line"
                            | "end_line"
                            | "outline"
                            | "depth"
                            | "limit"
                            | "force"
                            | "include_warnings"
                            | "max_diagnostics"
                            | "timeout_secs"
                            | "timeout"
                            | "base_ref"
                            | "branch"
                            | "name"
                            | "shell"
                            | "role"
                            | "validate_syntax"
                            | "max_steps"
                    );
                    if is_self_explanatory {
                        prop.description = None;
                    } else {
                        prop.description = prop
                            .description
                            .as_deref()
                            .map(shorten_prop_description)
                            .filter(|s| !s.is_empty());
                    }
                } else {
                    prop.description = prop
                        .description
                        .as_deref()
                        .map(shorten_prop_description)
                        .filter(|s| !s.is_empty());
                }
                new_props.insert(key, prop);
            }
            tool.parameters.properties = new_props;
            tool
        })
        .collect()
}

static EXPLICIT_MODE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:/|mode:\s*)(ask|plan|build|debug|review|refactor|test|research)\b")
        .expect("static regex")
});
static WEB_RESEARCH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(search the web|look up|latest (?:version|release|docs?)|documentation online|current events?|weather|news|web search|compare .* libraries|fetch url|https?://)\b")
        .expect("static regex")
});
static WANTS_PLAN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(make a plan|write a plan|create a plan|propose a plan|plan out|plan the|step[- ]by[- ]step plan|design doc|roadmap|just plan)\b")
        .expect("static regex")
});
static FORBIDS_EDIT_CLAUSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:without editing|do not edit|don't edit)\b([^,.;!?\n]*)")
        .expect("static regex")
});
static GLOBAL_NO_EDITS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bno edits?\b(?:\s*(?:$|[,.;!?\n]|at all\b|please\b|for now\b))")
        .expect("static regex")
});
static GLOBAL_EDIT_TARGET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(?:(?:any|the|my|all)\s+)?(?:files?|anything|code|repo|repository|codebase|project|it|this file|at all|please)(?:\s+(?:yet|for now|please|at all|yet|here))?$",
    )
    .expect("static regex")
});

/// Returns true only when the user globally forbids editing (e.g. "without editing",
/// "do not edit any files", "no edits"), NOT when they specify a scoped exclusion
/// like "do not edit any tests" or "don't edit package.json".
fn forbids_all_edits(text: &str) -> bool {
    if GLOBAL_NO_EDITS_RE.is_match(text) {
        return true;
    }
    for caps in FORBIDS_EDIT_CLAUSE_RE.captures_iter(text) {
        let rest = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        if rest.is_empty() || GLOBAL_EDIT_TARGET_RE.is_match(rest) {
            return true;
        }
    }
    false
}
static WANTS_REVIEW_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(review|code review|audit|critique|find bugs?|look for (?:issues|bugs)|spot issues?|check for vulnerabilities|security audit|pr review|inspect diff)\b")
        .expect("static regex")
});
static LOOK_FOR_ISSUES_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\blook for (?:issues|bugs)\b").expect("static regex"));
static AND_THEN_FIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:and|then)\s+(?:fix|edit|change|implement)\b").expect("static regex")
});
static WANTS_REFACTOR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(refactor|clean up|restructure|reorganize|extract (?:function|helper|module|component)|simplify|modularize|rename .* across|deduplicate)\b")
        .expect("static regex")
});
static WANTS_TEST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(run|write|add|fix|update|create|verify)\s+(?:the\s+|all\s+)?(?:unit\s+|integration\s+|e2e\s+)?tests?\b|\b(pytest|vitest|jest|mocha|typecheck|tsc --noemit|test suite)\b")
        .expect("static regex")
});
static WANTS_DEBUG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(debug|diagnose|troubleshoot|trace|stack ?trace|crash|exception|error\s+ts\d+|typeerror|syntaxerror|referenceerror|failing|broken|bug|why is .* failing|fix)\b")
        .expect("static regex")
});
static WANTS_BUILD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(add|build|create|implement|edit|modify|update|change|write|setup|set up|remove|delete|replace|install|wire|integrate|style|redesign)\b")
        .expect("static regex")
});
static WANTS_ASK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(explain|what does|what is|how does|how do|where is|tell me|summarize|describe|list|show me|walk me through|understand)\b")
        .expect("static regex")
});
static DISABLE_TOOLS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:do not|don't|never)\s+(?:use|call|invoke)(?:\s+any)?\s+tools?|without\s+(?:using|calling|invoking)(?:\s+any)?\s+tools?|no tool calls?)\b")
        .expect("static regex")
});
static DELEGATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(delegate|sub[ -]?agents?|parallel agents?)\b").expect("static regex")
});
static FILE_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^File:\s+([^\s\n]+)").expect("static regex"));
static READ_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:×\s+)?Failed to read file\b|\bENOENT\b").expect("static regex")
});
static PATH_VALUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\.?\.?/?(?:[a-zA-Z0-9_.-]+/)*[a-zA-Z0-9_.-]+\.[a-zA-Z0-9]{1,10}$")
        .expect("static regex")
});

static HARD_PLACEHOLDER_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        Regex::new(r"(?i)(?:^|/)path/to/").expect("static regex"),
        Regex::new(r"(?i)(?:^|/)your[-_ ]?(?:file|module|project|dir|path)").expect("static regex"),
        Regex::new(r"(?i)<[^>]*(?:file|path|name|dir)[^>]*>").expect("static regex"),
        Regex::new(r"(?i)\[[^\]]*(?:file|path|name|dir)[^\]]*\]").expect("static regex"),
    ]
});
static SOFT_PLACEHOLDER_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![Regex::new(
        r"(?i)(?:^|/)(?:example|placeholder|sample|dummy|my[-_ ]file)\.(?:ts|tsx|js|jsx|py|rs|go)$",
    )
    .expect("static regex")]
});

/// Returns true if the context targets a compact local desktop model tier.
pub fn compact_model(
    provider: Option<ProviderType>,
    model: &str,
    api_base: Option<&str>,
    fast_local: Option<bool>,
) -> bool {
    provider == Some(ProviderType::Llamacpp)
        && api_base.is_none_or(str::is_empty)
        && (fast_local == Some(true) || SMALL_MODELS.contains(&model))
}

/// Convenience wrapper matching TS `compactModel(context)`.
pub fn compact_model_from_context(context: &AgentContext) -> bool {
    compact_model(
        context.provider,
        &context.model,
        context.api_base.as_deref(),
        context.fast_local,
    )
}

/// Classifies a user request into the most specific [`AgentTaskMode`].
pub fn infer_task_mode(request: &str) -> AgentTaskMode {
    let text = request.trim();
    if text.is_empty() {
        return AgentTaskMode::Build;
    }

    if let Some(caps) = EXPLICIT_MODE_RE.captures(text) {
        if let Some(m) = caps.get(1) {
            match m.as_str().to_ascii_lowercase().as_str() {
                "ask" => return AgentTaskMode::Ask,
                "plan" => return AgentTaskMode::Plan,
                "build" => return AgentTaskMode::Build,
                "debug" => return AgentTaskMode::Debug,
                "review" => return AgentTaskMode::Review,
                "refactor" => return AgentTaskMode::Refactor,
                "test" => return AgentTaskMode::Test,
                "research" => return AgentTaskMode::Research,
                _ => {}
            }
        }
    }

    let wants_web = WEB_RESEARCH_RE.is_match(text);
    let wants_plan = WANTS_PLAN_RE.is_match(text);
    let forbids_edit = forbids_all_edits(text);
    let wants_review = WANTS_REVIEW_RE.is_match(text);
    let wants_refactor = WANTS_REFACTOR_RE.is_match(text);
    let wants_test = WANTS_TEST_RE.is_match(text);
    let wants_debug = WANTS_DEBUG_RE.is_match(text);
    let wants_build = WANTS_BUILD_RE.is_match(text);
    let wants_ask = WANTS_ASK_RE.is_match(text) || text.ends_with('?');

    if wants_plan {
        return AgentTaskMode::Plan;
    }
    if LOOK_FOR_ISSUES_RE.is_match(text) && !AND_THEN_FIX_RE.is_match(text) {
        return AgentTaskMode::Review;
    }
    if forbids_edit {
        if wants_review {
            return AgentTaskMode::Review;
        }
        if wants_web {
            return AgentTaskMode::Research;
        }
        if wants_ask {
            return AgentTaskMode::Ask;
        }
        return AgentTaskMode::Plan;
    }
    if wants_web && !wants_build {
        return AgentTaskMode::Research;
    }
    if wants_review && !wants_debug && !wants_build {
        return AgentTaskMode::Review;
    }
    if wants_refactor {
        return AgentTaskMode::Refactor;
    }
    if wants_test && !wants_build {
        return AgentTaskMode::Test;
    }
    if wants_debug {
        return AgentTaskMode::Debug;
    }
    if wants_build {
        return AgentTaskMode::Build;
    }
    if wants_ask {
        return AgentTaskMode::Ask;
    }
    AgentTaskMode::Build
}

/// Returns true if the prompt explicitly forbids tool calls.
pub fn explicitly_disables_tools(request: &str) -> bool {
    DISABLE_TOOLS_RE.is_match(request)
}

/// Filters tools based on compact-model tier, web policy, task mode, and delegation intent.
pub fn select_tools(
    tools: &[ToolDefinitionSchema],
    compact: bool,
    web: bool,
    request: &str,
    mode: Option<AgentTaskMode>,
) -> Vec<ToolDefinitionSchema> {
    let delegate = DELEGATE_RE.is_match(request);
    let web_filtered: Vec<ToolDefinitionSchema> = tools
        .iter()
        .filter(|t| web || (t.name != "fetch_web" && t.name != "search_web"))
        .cloned()
        .collect();

    if !compact {
        let Some(explicit_mode) = mode else {
            return web_filtered;
        };
        return match explicit_mode {
            AgentTaskMode::Ask | AgentTaskMode::Plan => web_filtered
                .into_iter()
                .filter(|t| !is_mutating_tool(&t.name) && t.name != "run_command")
                .collect(),
            AgentTaskMode::Review | AgentTaskMode::Research => web_filtered
                .into_iter()
                .filter(|t| !is_mutating_tool(&t.name))
                .collect(),
            _ => web_filtered,
        };
    }

    let effective_mode = mode.unwrap_or_else(|| infer_task_mode(request));
    let allowed_set: HashSet<&str> = effective_mode.allowlist().iter().copied().collect();

    web_filtered
        .into_iter()
        .filter(|t| {
            if t.name == "delegate_task" {
                return delegate;
            }
            if t.name == "multi_edit_file" || t.name == "batch_read_files" {
                return false;
            }
            allowed_set.contains(t.name.as_str())
        })
        .collect()
}

/// Returns the tool definitions exposed for a single request, compacting descriptions
/// in `fast_local` mode while keeping `path` property metadata intact.
pub fn request_tools(
    context: &AgentContext,
    tools: &[ToolDefinitionSchema],
    web: bool,
    request: &str,
    mode: Option<AgentTaskMode>,
) -> Vec<ToolDefinitionSchema> {
    if explicitly_disables_tools(request) {
        return Vec::new();
    }
    let selected = select_tools(
        tools,
        compact_model_from_context(context),
        web,
        request,
        mode,
    );
    let allowed: Vec<ToolDefinitionSchema> = if context.demo_file.is_some() {
        selected
            .into_iter()
            .filter(|t| t.name == "view_file" || t.name == "edit_file")
            .collect()
    } else {
        selected
    };
    if context.fast_local == Some(true) {
        return allowed
            .into_iter()
            .map(|mut tool| {
                if let Some(short_desc) = short_description(&tool.name) {
                    tool.description = short_desc.to_string();
                    let mut new_props = BTreeMap::new();
                    for (key, mut prop) in tool.parameters.properties {
                        if key != "path" {
                            prop.description = Some(String::new());
                        }
                        new_props.insert(key, prop);
                    }
                    tool.parameters.properties = new_props;
                }
                tool
            })
            .collect();
    }

    // All local providers (llama.cpp, Ollama, LM Studio, vLLM) get ultra-lean schemas
    // to cut per-turn prompt-eval overhead while keeping full JSON Schema validity.
    let is_local_provider = context.provider.is_some_and(|p| !p.is_cloud());
    if is_local_provider {
        return compact_tool_schemas(&allowed);
    }

    allowed
}

// ============================================================================
// Small-model runtime guard helpers: duplicate-read, repetition, invented-path
// ============================================================================

/// Historical record of a tool invocation for guard inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub name: String,
    pub args: Map<String, Value>,
    pub result: Option<String>,
    pub is_error: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateReadDetection {
    pub is_duplicate: bool,
    pub count: usize,
    pub last_read_index: Option<usize>,
    pub reason: Option<String>,
    pub suggestion: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepetitionDetection {
    pub detected: bool,
    pub period: usize,
    pub repetitions: usize,
    pub signature: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InventedPathDetection {
    pub suspicious: bool,
    pub reason: Option<String>,
    pub suggestions: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GuardAction {
    Allow,
    Warn,
    Block,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmallModelCallInspection {
    pub action: GuardAction,
    pub duplicate_read: DuplicateReadDetection,
    pub repetition: RepetitionDetection,
    pub invented_path: InventedPathDetection,
    pub message: Option<String>,
}

/// Normalizes a file path for guard comparisons (relative to `cwd` when inside).
pub fn normalize_guard_path(file_path: &str, cwd: Option<&Path>) -> String {
    let raw = file_path
        .trim()
        .trim_matches(|c| matches!(c, '\'' | '"' | '`'));
    if raw.is_empty() {
        return String::new();
    }
    let mut normalized = raw.to_string();
    if let Some(root) = cwd {
        let p = Path::new(raw);
        if p.is_absolute() {
            if let Ok(rel) = p.strip_prefix(root) {
                normalized = rel.to_string_lossy().to_string();
            } else {
                // Handle lexical relative calculation without panicking.
                let rel = lexical_relative(root, p);
                if let Some(r) = rel {
                    normalized = r;
                }
            }
        }
    }
    let mut s = normalized.replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    s = s.trim_end_matches('/').to_string();
    if cfg!(windows) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

fn lexical_relative(base: &Path, target: &Path) -> Option<String> {
    let base_parts: Vec<Component<'_>> = base.components().collect();
    let target_parts: Vec<Component<'_>> = target.components().collect();
    let mut i = 0;
    while i < base_parts.len() && i < target_parts.len() && base_parts[i] == target_parts[i] {
        i += 1;
    }
    if i == 0 || i < base_parts.len() {
        return None;
    }
    let mut rel = PathBuf::new();
    for part in &target_parts[i..] {
        rel.push(part);
    }
    Some(rel.to_string_lossy().to_string())
}

fn parse_line_bound(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|f| f.is_finite())
                .map(|f| f.floor() as i64)
        }),
        Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
                trimmed.parse::<i64>().ok()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn read_range_from_args(args: &Map<String, Value>) -> (Option<i64>, Option<i64>) {
    let start = parse_line_bound(args.get("start_line").or_else(|| args.get("startLine")));
    let end = parse_line_bound(args.get("end_line").or_else(|| args.get("endLine")));
    (start, end)
}

fn canonicalize_value(value: &Value, depth: usize) -> Value {
    if depth > 6 {
        return value.clone();
    }
    match value {
        Value::String(s) => Value::String(s.trim().replace("\r\n", "\n")),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|v| canonicalize_value(v, depth + 1))
                .collect(),
        ),
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::new();
            for key in keys {
                if let Some(v) = map.get(key) {
                    if !v.is_null() {
                        sorted.insert(key.clone(), canonicalize_value(v, depth + 1));
                    }
                }
            }
            Value::Object(sorted)
        }
        other => other.clone(),
    }
}

/// Computes a canonical signature string for a tool call.
pub fn tool_call_signature(name: &str, args: &Map<String, Value>) -> String {
    let norm_name = name.trim().to_ascii_lowercase();
    let canon = canonicalize_value(&Value::Object(args.clone()), 0);
    let json = serde_json::to_string(&canon).unwrap_or_else(|_| "{}".to_string());
    format!("{norm_name}:{json}")
}

/// Detects duplicate or subsumed `view_file` reads since the last successful edit to the file.
pub fn detect_duplicate_read(
    history: &[ToolCallRecord],
    candidate_tool: &str,
    candidate_args: &Map<String, Value>,
    cwd: Option<&Path>,
) -> DuplicateReadDetection {
    if candidate_tool != "view_file" {
        return DuplicateReadDetection {
            is_duplicate: false,
            count: 0,
            last_read_index: None,
            reason: None,
            suggestion: None,
        };
    }

    let raw_path = candidate_args
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or("");
    let target_path = normalize_guard_path(raw_path, cwd);
    if target_path.is_empty() {
        return DuplicateReadDetection {
            is_duplicate: false,
            count: 0,
            last_read_index: None,
            reason: None,
            suggestion: None,
        };
    }

    let (cand_start, cand_end) = read_range_from_args(candidate_args);
    let cand_is_full = cand_start.is_none() && cand_end.is_none();
    let mut count = 0usize;
    let mut last_read_index = None;

    for (i, rec) in history.iter().enumerate().rev() {
        let rec_raw = rec
            .args
            .get("path")
            .or_else(|| rec.args.get("filePath"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if normalize_guard_path(rec_raw, cwd) != target_path {
            continue;
        }
        if is_mutating_tool(&rec.name) && !rec.is_error {
            break;
        }
        if rec.name == "view_file" && !rec.is_error {
            let (prev_start, prev_end) = read_range_from_args(&rec.args);
            let prev_is_full = prev_start.is_none() && prev_end.is_none();

            let covered = (prev_is_full && cand_is_full)
                || (prev_is_full && !cand_is_full)
                || (!prev_is_full
                    && !cand_is_full
                    && prev_start.zip(cand_start).is_some_and(|(ps, cs)| ps <= cs)
                    && prev_end.unwrap_or(i64::MAX) >= cand_end.unwrap_or(i64::MAX));
            if covered {
                count += 1;
                if last_read_index.is_none() {
                    last_read_index = Some(i);
                }
            }
        }
    }

    if count == 0 {
        return DuplicateReadDetection {
            is_duplicate: false,
            count: 0,
            last_read_index: None,
            reason: None,
            suggestion: None,
        };
    }

    DuplicateReadDetection {
        is_duplicate: true,
        count,
        last_read_index,
        reason: Some(format!(
            "Already read {raw_path} ({count}x) with no intervening edit."
        )),
        suggestion: Some(
            "Use the content already in context, read a different line range, or proceed to editing/answering."
                .to_string(),
        ),
    }
}

/// Detects repeating periodic tool-call loops (period 1, 2, or 3).
pub fn detect_repetition_loop(
    history: &[ToolCallRecord],
    candidate_tool: Option<&str>,
    candidate_args: Option<&Map<String, Value>>,
    max_window: usize,
) -> RepetitionDetection {
    let start_idx = history.len().saturating_sub(max_window);
    let mut sigs: Vec<String> = history[start_idx..]
        .iter()
        .map(|h| tool_call_signature(&h.name, &h.args))
        .collect();
    if let Some(tool) = candidate_tool {
        let empty = Map::new();
        sigs.push(tool_call_signature(tool, candidate_args.unwrap_or(&empty)));
    }

    let len = sigs.len();
    let last_sig = sigs.last().cloned().unwrap_or_default();

    // Period 1: identical call 3+ times in a row.
    if len >= 3 && sigs[len - 1] == sigs[len - 2] && sigs[len - 2] == sigs[len - 3] {
        let mut reps = 3usize;
        while len > reps && sigs[len - reps - 1] == last_sig {
            reps += 1;
        }
        return RepetitionDetection {
            detected: true,
            period: 1,
            repetitions: reps,
            signature: last_sig,
            summary: format!("Repeated identical tool call {reps} times in a row."),
        };
    }

    // Period 2 (A-B-A-B) and Period 3 (A-B-C-A-B-C).
    for period in [2usize, 3usize] {
        if len < period * 2 {
            continue;
        }
        let matches = (0..period).all(|k| sigs[len - 1 - k] == sigs[len - 1 - period - k]);
        if matches {
            let mut reps = 2usize;
            while len >= period * (reps + 1) {
                let block_match =
                    (0..period).all(|k| sigs[len - 1 - k] == sigs[len - 1 - period * reps - k]);
                if !block_match {
                    break;
                }
                reps += 1;
            }
            return RepetitionDetection {
                detected: true,
                period,
                repetitions: reps,
                signature: sigs[len - period..].join(" -> "),
                summary: format!("Detected period-{period} repeating tool cycle ({reps}x)."),
            };
        }
    }

    RepetitionDetection {
        detected: false,
        period: 0,
        repetitions: 0,
        signature: last_sig,
        summary: String::new(),
    }
}

fn bounded_levenshtein(a: &str, b: &str, max_dist: usize) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    if a_chars.len().abs_diff(b_chars.len()) > max_dist {
        return max_dist + 1;
    }
    let mut dp: Vec<usize> = (0..=b_chars.len()).collect();
    for (i, ac) in a_chars.iter().enumerate() {
        let mut prev = dp[0];
        dp[0] = i + 1;
        let mut row_min = dp[0];
        for (j, bc) in b_chars.iter().enumerate() {
            let temp = dp[j + 1];
            let cost = usize::from(ac != bc);
            dp[j + 1] = (dp[j + 1] + 1).min(dp[j] + 1).min(prev + cost);
            prev = temp;
            row_min = row_min.min(dp[j + 1]);
        }
        if row_min > max_dist {
            return max_dist + 1;
        }
    }
    dp[b_chars.len()]
}

/// Extracts real file/directory paths observed in conversation messages while ignoring
/// guard rejections and ENOENT errors so fake paths never poison `known`.
pub fn collect_known_paths(
    messages: &[ChatMessage],
    extra_paths: &[String],
    cwd: Option<&Path>,
) -> HashSet<String> {
    let mut known = HashSet::new();
    let mut add = |p: &str| {
        let norm = normalize_guard_path(p, cwd);
        if !norm.is_empty() && norm.len() <= 260 && !norm.contains("://") {
            known.insert(norm);
        }
    };

    for p in extra_paths {
        add(p);
    }

    for msg in messages {
        if !msg.content.is_empty() {
            let trimmed = msg.content.trim();
            if trimmed.starts_with("[SMALL-MODEL GUARD")
                || trimmed.starts_with("[EXECUTION BLOCKED")
                || trimmed.starts_with("[PROGRESS GUARD")
                || (msg.role == MessageRole::Tool && READ_ERROR_RE.is_match(trimmed))
            {
                continue;
            }
            for token in msg.content.split(|c: char| {
                c.is_whitespace()
                    || matches!(c, '"' | '\'' | '`' | '(' | ')' | '[' | ']' | ':' | ',')
            }) {
                if !token.is_empty() && PATH_VALUE_RE.is_match(token) {
                    add(token);
                }
            }
            if let Some(caps) = FILE_HEADER_RE.captures(trimmed) {
                if let Some(m) = caps.get(1) {
                    add(m.as_str());
                }
            }
        }
        if msg.role == MessageRole::Assistant {
            if let Some(tool_calls) = &msg.tool_calls {
                for tc in tool_calls {
                    if tc.function.name != "write_file" {
                        continue;
                    }
                    let path_val = match &tc.function.arguments {
                        ToolCallArguments::Value(v) => {
                            v.get("path").and_then(Value::as_str).map(String::from)
                        }
                        ToolCallArguments::String(s) => serde_json::from_str::<Value>(s)
                            .ok()
                            .and_then(|v| v.get("path").and_then(Value::as_str).map(String::from)),
                    };
                    if let Some(p) = path_val {
                        add(&p);
                    }
                }
            }
        }
    }

    known
}

fn suggest_closest_paths(target: &str, known_set: &HashSet<String>) -> Vec<String> {
    let target_base = target.rsplit('/').next().unwrap_or(target);
    let mut scored: Vec<(usize, usize, &str)> = Vec::new();
    for candidate in known_set {
        let cand_base = candidate.rsplit('/').next().unwrap_or(candidate);
        let score = if cand_base == target_base {
            0
        } else if candidate.ends_with(&format!("/{target}"))
            || target.ends_with(&format!("/{candidate}"))
        {
            1
        } else {
            let dist = bounded_levenshtein(target_base, cand_base, 3);
            if dist <= 3 {
                2 + dist
            } else {
                continue;
            }
        };
        scored.push((score, candidate.len(), candidate.as_str()));
    }
    scored.sort_by_key(|&(score, len, p)| (score, len, p));
    scored
        .into_iter()
        .take(3)
        .map(|(_, _, p)| p.to_string())
        .collect()
}

fn is_placeholder_path(norm: &str) -> bool {
    HARD_PLACEHOLDER_PATTERNS.iter().any(|re| re.is_match(norm))
        || SOFT_PLACEHOLDER_PATTERNS.iter().any(|re| re.is_match(norm))
}

/// Flags placeholder or unseen paths before calling file tools, suggesting closest real matches.
pub fn detect_invented_path(
    candidate_path: &str,
    known_paths: &HashSet<String>,
    cwd: Option<&Path>,
    tool_name: Option<&str>,
) -> InventedPathDetection {
    let norm = normalize_guard_path(candidate_path, cwd);
    if norm.is_empty() {
        return InventedPathDetection {
            suspicious: true,
            reason: Some("Empty path.".to_string()),
            suggestions: Vec::new(),
        };
    }

    let known_norm: HashSet<String> = known_paths
        .iter()
        .map(|p| normalize_guard_path(p, cwd))
        .filter(|p| !p.is_empty())
        .collect();

    if HARD_PLACEHOLDER_PATTERNS
        .iter()
        .any(|re| re.is_match(&norm))
    {
        return InventedPathDetection {
            suspicious: true,
            reason: Some(format!(
                "Path \"{candidate_path}\" looks like a placeholder rather than a real project path."
            )),
            suggestions: suggest_closest_paths(&norm, &known_norm),
        };
    }

    if known_norm.contains(&norm) {
        return InventedPathDetection {
            suspicious: false,
            reason: None,
            suggestions: Vec::new(),
        };
    }

    if SOFT_PLACEHOLDER_PATTERNS
        .iter()
        .any(|re| re.is_match(&norm))
    {
        return InventedPathDetection {
            suspicious: true,
            reason: Some(format!(
                "Path \"{candidate_path}\" looks like a placeholder rather than a real project path."
            )),
            suggestions: suggest_closest_paths(&norm, &known_norm),
        };
    }

    if tool_name == Some("write_file") {
        return InventedPathDetection {
            suspicious: false,
            reason: None,
            suggestions: Vec::new(),
        };
    }

    if !known_norm.is_empty()
        && matches!(
            tool_name,
            Some("view_file" | "edit_file" | "multi_edit_file")
        )
    {
        return InventedPathDetection {
            suspicious: true,
            reason: Some(format!(
                "Path \"{candidate_path}\" has not been seen in workspace listings, search results, or user prompt."
            )),
            suggestions: suggest_closest_paths(&norm, &known_norm),
        };
    }

    InventedPathDetection {
        suspicious: false,
        reason: None,
        suggestions: Vec::new(),
    }
}

/// Combined pre-dispatch guard check for small-model tool calls.
pub fn inspect_small_model_tool_call(
    history: &[ToolCallRecord],
    tool_name: &str,
    args: &Map<String, Value>,
    known_paths: &HashSet<String>,
    cwd: Option<&Path>,
) -> SmallModelCallInspection {
    let duplicate_read = detect_duplicate_read(history, tool_name, args, cwd);
    let repetition = detect_repetition_loop(history, Some(tool_name), Some(args), 18);
    let path_arg = args.get("path").and_then(Value::as_str).unwrap_or("");
    let invented_path = if !path_arg.is_empty() {
        detect_invented_path(path_arg, known_paths, cwd, Some(tool_name))
    } else {
        InventedPathDetection {
            suspicious: false,
            reason: None,
            suggestions: Vec::new(),
        }
    };

    let mut action = GuardAction::Allow;
    let mut notes = Vec::new();

    if repetition.detected && repetition.repetitions >= 3 {
        action = GuardAction::Block;
        notes.push(repetition.summary.clone());
    } else if repetition.detected {
        action = GuardAction::Warn;
        notes.push(repetition.summary.clone());
    }

    if duplicate_read.is_duplicate {
        if duplicate_read.count >= 2 && action != GuardAction::Block {
            action = GuardAction::Block;
        } else if action == GuardAction::Allow {
            action = GuardAction::Warn;
        }
        if let Some(reason) = &duplicate_read.reason {
            notes.push(reason.clone());
        }
    }

    if invented_path.suspicious {
        let norm_path = normalize_guard_path(path_arg, cwd);
        if is_placeholder_path(&norm_path) {
            action = GuardAction::Block;
        } else if action == GuardAction::Allow {
            action = GuardAction::Warn;
        }
        let hint = if invented_path.suggestions.is_empty() {
            String::new()
        } else {
            format!(" Closest known: {}.", invented_path.suggestions.join(", "))
        };
        if let Some(reason) = &invented_path.reason {
            notes.push(format!("{reason}{hint}"));
        }
    }

    let message = if notes.is_empty() {
        None
    } else {
        Some(notes.join(" "))
    };

    SmallModelCallInspection {
        action,
        duplicate_read,
        repetition,
        invented_path,
        message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolParameters;
    use serde_json::json;

    fn make_tool(name: &str) -> ToolDefinitionSchema {
        let mut props = BTreeMap::new();
        props.insert(
            "path".to_string(),
            crate::types::ToolParameterProperty {
                param_type: "string".to_string(),
                description: Some("Project-relative path".to_string()),
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        props.insert(
            "content".to_string(),
            crate::types::ToolParameterProperty {
                param_type: "string".to_string(),
                description: Some("File content".to_string()),
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        ToolDefinitionSchema {
            name: name.to_string(),
            description: format!("Full description of {name}"),
            parameters: ToolParameters {
                schema_type: "object".to_string(),
                properties: props,
                required: None,
            },
        }
    }

    fn all_sample_tools() -> Vec<ToolDefinitionSchema> {
        [
            "view_file",
            "edit_file",
            "multi_edit_file",
            "write_file",
            "run_command",
            "list_dir",
            "search_code",
            "batch_read_files",
            "fetch_web",
            "search_web",
            "delegate_task",
        ]
        .into_iter()
        .map(make_tool)
        .collect()
    }

    fn names(tools: &[ToolDefinitionSchema]) -> Vec<&str> {
        let mut v: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        v.sort_unstable();
        v
    }

    fn obj(v: Value) -> Map<String, Value> {
        match v {
            Value::Object(m) => m,
            _ => Map::new(),
        }
    }

    #[test]
    fn compact_model_tier_heuristics_match_ts() {
        for model in ["lfm", "spark", "gemma4-e4b", "qwen35-4b"] {
            assert!(compact_model(
                Some(ProviderType::Llamacpp),
                model,
                None,
                None
            ));
        }
        assert!(!compact_model(
            Some(ProviderType::Llamacpp),
            "spark",
            Some("http://localhost"),
            None
        ));
        assert!(!compact_model(
            Some(ProviderType::Openai),
            "lfm",
            None,
            None
        ));
        assert!(!compact_model(
            Some(ProviderType::Llamacpp),
            "locode-gguf",
            None,
            None
        ));
        assert!(compact_model(
            Some(ProviderType::Llamacpp),
            "custom-small",
            None,
            Some(true)
        ));
    }

    #[test]
    fn mode_classifier_distinguishes_all_8_modes() {
        assert_eq!(
            infer_task_mode("explain how src/auth.ts works"),
            AgentTaskMode::Ask
        );
        assert_eq!(
            infer_task_mode(
                "explain how src/config.js computes timeoutMs without editing any files"
            ),
            AgentTaskMode::Ask
        );
        assert_eq!(
            infer_task_mode("what is the entry point?"),
            AgentTaskMode::Ask
        );
        assert_eq!(
            infer_task_mode("make a plan for adding caching without editing"),
            AgentTaskMode::Plan
        );
        assert_eq!(
            infer_task_mode("propose a plan for migrating storage"),
            AgentTaskMode::Plan
        );
        assert_eq!(
            infer_task_mode("review src/auth.ts without editing"),
            AgentTaskMode::Review
        );
        assert_eq!(
            infer_task_mode("add caching without editing"),
            AgentTaskMode::Plan
        );
        assert_eq!(
            infer_task_mode("review src/agent/context.ts for bugs"),
            AgentTaskMode::Review
        );
        assert_eq!(
            infer_task_mode("search the web for latest llama.cpp release notes"),
            AgentTaskMode::Research
        );
        assert_eq!(
            infer_task_mode("refactor the parser into smaller helpers"),
            AgentTaskMode::Refactor
        );
        assert_eq!(
            infer_task_mode("run the unit tests and report failures"),
            AgentTaskMode::Test
        );
        assert_eq!(
            infer_task_mode("debug the TypeError crash in login.ts"),
            AgentTaskMode::Debug
        );
        assert_eq!(infer_task_mode("fix"), AgentTaskMode::Debug);
        assert_eq!(
            infer_task_mode("add a retry helper to src/http.ts"),
            AgentTaskMode::Build
        );
        assert_eq!(
            infer_task_mode("/plan migrate database"),
            AgentTaskMode::Plan
        );
        assert_eq!(
            infer_task_mode("mode: review check diff"),
            AgentTaskMode::Review
        );
        // Scoped exclusions must NOT downgrade coding tasks into read-only Plan mode.
        assert_eq!(
            infer_task_mode(
                "Fix the failing tests in src/lib.rs. Do not edit any tests. Run cargo test."
            ),
            AgentTaskMode::Debug
        );
        assert_eq!(
            infer_task_mode("Fix bug in src/auth.rs without editing package.json"),
            AgentTaskMode::Debug
        );
        assert_eq!(
            infer_task_mode("Refactor parser.rs, don't edit the public API"),
            AgentTaskMode::Refactor
        );
        assert_eq!(
            infer_task_mode("Add logging, do not edit unrelated files"),
            AgentTaskMode::Build
        );
        assert_eq!(
            infer_task_mode("Add caching, no edits to existing tests"),
            AgentTaskMode::Build
        );
        assert_eq!(infer_task_mode(""), AgentTaskMode::Build);
    }

    #[test]
    fn compact_tool_schemas_shrinks_payload_and_preserves_required_fields() {
        let full = crate::tools::index::canonical_tool_schemas();
        let lean = compact_tool_schemas(&full);
        assert_eq!(lean.len(), full.len());

        let full_bytes = serde_json::to_string(&full).expect("ser full").len();
        let lean_bytes = serde_json::to_string(&lean).expect("ser lean").len();
        assert!(
            lean_bytes < full_bytes * 70 / 100,
            "expected >=30% schema reduction, got full={full_bytes} lean={lean_bytes}"
        );

        for (orig, comp) in full.iter().zip(lean.iter()) {
            assert_eq!(orig.name, comp.name);
            assert_eq!(orig.parameters.required, comp.parameters.required);
            if let Some(ref reqs) = orig.parameters.required {
                for r in reqs {
                    assert!(
                        comp.parameters.properties.contains_key(r),
                        "required field {r} missing from compacted {}",
                        comp.name
                    );
                }
            }
        }
        // Redundant camelCase alias validateSyntax is dropped when validate_syntax exists.
        let multi = lean
            .iter()
            .find(|t| t.name == "multi_edit_file")
            .expect("multi_edit_file");
        assert!(multi.parameters.properties.contains_key("validate_syntax"));
        assert!(!multi.parameters.properties.contains_key("validateSyntax"));
    }

    #[test]
    fn tool_filtering_and_fast_local_description_compaction() {
        let all = all_sample_tools();
        assert_eq!(
            names(&select_tools(&all, true, false, "fix", None)),
            vec![
                "edit_file",
                "list_dir",
                "run_command",
                "search_code",
                "view_file",
                "write_file"
            ]
        );
        assert!(select_tools(&all, true, true, "delegate this", None)
            .iter()
            .any(|t| t.name == "delegate_task"));
        assert_eq!(
            names(&select_tools(
                &all,
                true,
                true,
                "explain how auth works",
                Some(AgentTaskMode::Ask)
            )),
            vec!["list_dir", "search_code", "view_file"]
        );
        assert_eq!(
            names(&select_tools(
                &all,
                true,
                false,
                "review diff",
                Some(AgentTaskMode::Review)
            )),
            vec!["list_dir", "run_command", "search_code", "view_file"]
        );
        assert_eq!(
            names(&select_tools(
                &all,
                true,
                false,
                "research React 19",
                Some(AgentTaskMode::Research)
            )),
            vec!["list_dir", "search_code", "view_file"]
        );
        assert_eq!(
            names(&select_tools(
                &all,
                true,
                true,
                "research React 19",
                Some(AgentTaskMode::Research)
            )),
            vec![
                "fetch_web",
                "list_dir",
                "search_code",
                "search_web",
                "view_file"
            ]
        );
        assert_eq!(select_tools(&all, false, true, "", None).len(), all.len());

        let non_compact_ask_tools =
            select_tools(&all, false, true, "explain", Some(AgentTaskMode::Ask));
        let non_compact_ask = names(&non_compact_ask_tools);
        assert!(!non_compact_ask.contains(&"edit_file"));
        assert!(!non_compact_ask.contains(&"write_file"));
        assert!(!non_compact_ask.contains(&"run_command"));

        let ctx = AgentContext {
            fast_local: Some(true),
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: ".".to_string(),
            auto_approve: false,
            allow_test_edits: None,
            model: "lfm".to_string(),
            ollama_host: String::new(),
            provider: Some(ProviderType::Llamacpp),
            api_base: None,
            api_key: None,
            num_ctx: None,
            interactive: None,
            trust_project_mcp: None,
            hardware_profile: None,
            architect_model: None,
            mode: None,
            llama_config: None,
            stagnation_thresholds: None,
            max_output_tokens: None,
            reasoning_budget: None,
            command_timeout_ms: None,
        };
        let fast = request_tools(&ctx, &all, false, "explain how index.ts works", None);
        assert_eq!(names(&fast), vec!["list_dir", "search_code", "view_file"]);
        let view = fast
            .iter()
            .find(|t| t.name == "view_file")
            .expect("view_file");
        assert!(view.parameters.properties["path"]
            .description
            .as_deref()
            .is_some_and(|d| !d.is_empty()));
        assert_eq!(
            view.parameters.properties["content"].description.as_deref(),
            Some("")
        );

        assert!(request_tools(&ctx, &all, false, "do not use tools", None).is_empty());
    }

    #[test]
    fn duplicate_read_repetition_and_invented_path_guards() {
        let history = vec![ToolCallRecord {
            name: "view_file".to_string(),
            args: obj(json!({"path": "src/app.ts", "start_line": 1, "end_line": 100})),
            result: None,
            is_error: false,
        }];
        assert!(
            detect_duplicate_read(
                &history,
                "view_file",
                &obj(json!({"path": "src/app.ts", "start_line": 1, "end_line": 100})),
                None
            )
            .is_duplicate
        );
        assert!(
            detect_duplicate_read(
                &history,
                "view_file",
                &obj(json!({"path": "src/app.ts", "start_line": 20, "end_line": 40})),
                None
            )
            .is_duplicate
        );
        assert!(
            !detect_duplicate_read(
                &history,
                "view_file",
                &obj(json!({"path": "src/app.ts", "start_line": 101, "end_line": 200})),
                None
            )
            .is_duplicate
        );

        let mut after_edit = history.clone();
        after_edit.push(ToolCallRecord {
            name: "edit_file".to_string(),
            args: obj(
                json!({"path": "src/app.ts", "target_content": "a", "replacement_content": "b"}),
            ),
            result: None,
            is_error: false,
        });
        assert!(
            !detect_duplicate_read(
                &after_edit,
                "view_file",
                &obj(json!({"path": "src/app.ts", "start_line": 1, "end_line": 100})),
                None
            )
            .is_duplicate
        );

        // Period 1
        let p1 = vec![
            ToolCallRecord {
                name: "list_dir".to_string(),
                args: obj(json!({"path": "."})),
                result: None,
                is_error: false,
            },
            ToolCallRecord {
                name: "list_dir".to_string(),
                args: obj(json!({"path": "."})),
                result: None,
                is_error: false,
            },
        ];
        let r1 =
            detect_repetition_loop(&p1, Some("list_dir"), Some(&obj(json!({"path": "."}))), 18);
        assert!(r1.detected && r1.period == 1 && r1.repetitions == 3);

        // Period 2
        let p2 = vec![
            ToolCallRecord {
                name: "view_file".to_string(),
                args: obj(json!({"path": "a.ts"})),
                result: None,
                is_error: false,
            },
            ToolCallRecord {
                name: "search_code".to_string(),
                args: obj(json!({"pattern": "foo"})),
                result: None,
                is_error: false,
            },
            ToolCallRecord {
                name: "view_file".to_string(),
                args: obj(json!({"path": "a.ts"})),
                result: None,
                is_error: false,
            },
        ];
        let r2 = detect_repetition_loop(
            &p2,
            Some("search_code"),
            Some(&obj(json!({"pattern": "foo"}))),
            18,
        );
        assert!(r2.detected && r2.period == 2);

        // Period 3
        let p3 = vec![
            ToolCallRecord {
                name: "list_dir".to_string(),
                args: obj(json!({"path": "src"})),
                result: None,
                is_error: false,
            },
            ToolCallRecord {
                name: "view_file".to_string(),
                args: obj(json!({"path": "a.ts"})),
                result: None,
                is_error: false,
            },
            ToolCallRecord {
                name: "view_file".to_string(),
                args: obj(json!({"path": "b.ts"})),
                result: None,
                is_error: false,
            },
            ToolCallRecord {
                name: "list_dir".to_string(),
                args: obj(json!({"path": "src"})),
                result: None,
                is_error: false,
            },
            ToolCallRecord {
                name: "view_file".to_string(),
                args: obj(json!({"path": "a.ts"})),
                result: None,
                is_error: false,
            },
        ];
        let r3 = detect_repetition_loop(
            &p3,
            Some("view_file"),
            Some(&obj(json!({"path": "b.ts"}))),
            18,
        );
        assert!(r3.detected && r3.period == 3);

        // Known paths & invented paths
        let msgs = vec![
            ChatMessage {
                role: MessageRole::User,
                content: "Fix src/auth/service.ts".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::Tool,
                content: "src/auth/service.ts\nsrc/auth/types.ts\nsrc/index.ts".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::Tool,
                content: "[SMALL-MODEL GUARD BLOCKED] example.ts".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::Tool,
                content: "Failed to read file \"src/missing.ts\": ENOENT".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let known = collect_known_paths(&msgs, &[], None);
        assert!(known.contains("src/auth/service.ts"));
        assert!(known.contains("src/auth/types.ts"));
        assert!(!known.contains("example.ts"));
        assert!(!known.contains("src/missing.ts"));

        for fake in [
            "path/to/file.ts",
            "<filename>",
            "src/your-file.ts",
            "example.ts",
        ] {
            assert!(detect_invented_path(fake, &known, None, Some("write_file")).suspicious);
        }
        let typo = detect_invented_path("src/auth/serivce.ts", &known, None, Some("view_file"));
        assert!(typo.suspicious);
        assert!(typo
            .suggestions
            .contains(&"src/auth/service.ts".to_string()));
        assert!(
            !detect_invented_path("src/auth/new-helper.ts", &known, None, Some("write_file"))
                .suspicious
        );

        let inspection = inspect_small_model_tool_call(
            &[
                ToolCallRecord {
                    name: "view_file".to_string(),
                    args: obj(json!({"path": "src/auth/service.ts"})),
                    result: None,
                    is_error: false,
                },
                ToolCallRecord {
                    name: "view_file".to_string(),
                    args: obj(json!({"path": "src/auth/service.ts"})),
                    result: None,
                    is_error: false,
                },
            ],
            "view_file",
            &obj(json!({"path": "src/auth/service.ts"})),
            &known,
            None,
        );
        assert_eq!(inspection.action, GuardAction::Block);
        assert!(inspection.message.is_some());
    }
}

//! OpenAI-compatible HTTP/SSE provider (`FP-S40`).
//!
//! Covers OpenAI, Groq, OpenRouter, NVIDIA NIM, LM Studio, vLLM, and APInex.
//! Faithful port of `src/providers/openai-compatible.ts` with SSE streaming,
//! `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`,
//! `reasoning_content` streaming, tool-call delta accumulation, and retry/backoff.

use crate::providers::tool_arguments::guard_native_tool_calls_finish_reason;
use crate::providers::types::{
    ChatOptions, ChatProviderResponse, LlmProvider, ModelCapabilities, ModelLimits, ProviderError,
    ProviderFuture, ProviderToolCall, ProviderToolCallFunction, ProviderUsage, ThinkingOption,
    TokenCallback, ToolChoice,
};
use crate::secret_redactor::redact_secrets_from_messages;
use crate::types::{ChatMessage, ToolCallArguments, ToolDefinitionSchema};
use futures_util::StreamExt;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

const DEFAULT_MODEL: &str = "local-model";
const DEFAULT_API_BASE: &str = "http://localhost:1234/v1";
const DEFAULT_NUM_CTX: u32 = 128_000;
const DEFAULT_TIMEOUT_MS: u64 = 120_000;
const DEFAULT_MAX_RETRIES: usize = 2;

static BILLING_URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"https?://[^\s"]+"#).expect("static regex"));
static TOOL_CALL_TAG_DETECT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)<(?:tool_call|function|call)").expect("static regex"));
static TOOL_CALL_BLOCK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<tool_call>.*?</tool_call>").expect("static regex"));
static FUNC_CALL_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<(?:function|call)[=:\s]+.*?</(?:function|call)>").expect("static regex")
});

/// UTF-8-safe incremental line decoder for SSE and NDJSON byte streams.
///
/// Buffers raw bytes until `\n` so multi-byte UTF-8 sequences split across TCP
/// packet boundaries never turn into replacement characters.
#[derive(Default)]
pub(crate) struct SseLineDecoder {
    buf: Vec<u8>,
}

impl SseLineDecoder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut lines = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut raw = self.buf.drain(..=pos).collect::<Vec<u8>>();
            raw.pop(); // drop '\n'
            if raw.last() == Some(&b'\r') {
                raw.pop();
            }
            lines.push(String::from_utf8_lossy(&raw).into_owned());
        }
        lines
    }

    pub(crate) fn finish(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        let mut raw = std::mem::take(&mut self.buf);
        if raw.last() == Some(&b'\r') {
            raw.pop();
        }
        Some(String::from_utf8_lossy(&raw).into_owned())
    }
}

pub(crate) fn round_one_decimal(value: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    (value * 10.0).round() / 10.0
}

pub(crate) fn is_retryable_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504 | 529)
}

pub(crate) fn compute_retry_delay(
    base_delay: Duration,
    attempt: usize,
    retry_after: Option<&str>,
) -> Duration {
    if let Some(secs) = retry_after.and_then(|s| s.trim().parse::<f64>().ok()) {
        if secs.is_finite() && secs >= 0.0 {
            return Duration::from_secs_f64(secs.min(5.0));
        }
    }
    let multiplier = 1u32.checked_shl(attempt as u32).unwrap_or(8);
    let delay = base_delay.saturating_mul(multiplier);
    delay.min(Duration::from_secs(5))
}

pub(crate) fn parse_json_object_args(
    raw: &str,
    tool_name: &str,
) -> Result<Map<String, Value>, ProviderError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => Err(ProviderError::MalformedResponse(format!(
            "tool call '{tool_name}' arguments must be a JSON object"
        ))),
        Err(e) => Err(ProviderError::MalformedResponse(format!(
            "tool call '{tool_name}' returned malformed JSON arguments: {e}"
        ))),
    }
}

pub(crate) fn strip_leaked_tool_tags(content: &str) -> String {
    if !TOOL_CALL_TAG_DETECT_RE.is_match(content) {
        return content.to_string();
    }
    let s = TOOL_CALL_BLOCK_RE.replace_all(content, "");
    FUNC_CALL_BLOCK_RE.replace_all(&s, "").trim().to_string()
}

fn normalize_args_json_str(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(_) => trimmed.to_string(),
        Err(_) => "{}".to_string(),
    }
}

fn format_tool_call_arguments_json(args: &ToolCallArguments) -> String {
    match args {
        ToolCallArguments::String(s) => normalize_args_json_str(s),
        ToolCallArguments::Value(Value::Null) => "{}".to_string(),
        ToolCallArguments::Value(Value::String(s)) => normalize_args_json_str(s),
        ToolCallArguments::Value(v) => {
            serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string())
        }
    }
}

pub(crate) fn format_openai_messages(messages: &[ChatMessage]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let content = match &m.images {
                Some(images) if !images.is_empty() => {
                    let mut parts = Vec::with_capacity(images.len() + 1);
                    parts.push(json!({ "type": "text", "text": m.content }));
                    for img in images {
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": { "url": img.url },
                        }));
                    }
                    Value::Array(parts)
                }
                _ => Value::String(m.content.clone()),
            };
            let mut msg = json!({
                "role": m.role,
                "content": content,
            });
            if let Some(tcs) = &m.tool_calls {
                let formatted_tcs: Vec<Value> = tcs
                    .iter()
                    .map(|tc| {
                        let args_str = format_tool_call_arguments_json(&tc.function.arguments);
                        let mut obj = Map::new();
                        if let Some(id) = &tc.id {
                            obj.insert("id".to_string(), json!(id));
                        }
                        if let Some(call_type) = &tc.call_type {
                            obj.insert("type".to_string(), json!(call_type));
                        }
                        obj.insert(
                            "function".to_string(),
                            json!({
                                "name": tc.function.name,
                                "arguments": args_str,
                            }),
                        );
                        Value::Object(obj)
                    })
                    .collect();
                msg["tool_calls"] = Value::Array(formatted_tcs);
            }
            if let Some(name) = &m.name {
                msg["name"] = json!(name);
            }
            if let Some(id) = &m.tool_call_id {
                msg["tool_call_id"] = json!(id);
            }
            msg
        })
        .collect()
}

#[derive(Default)]
struct StreamToolAccumulator {
    id: Option<String>,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct ServerTimings {
    prompt_per_second: Option<f64>,
    predicted_per_second: Option<f64>,
    prompt_ms: Option<f64>,
    predicted_ms: Option<f64>,
}

impl ServerTimings {
    fn from_value(v: &Value) -> Self {
        Self {
            prompt_per_second: v.get("prompt_per_second").and_then(Value::as_f64),
            predicted_per_second: v.get("predicted_per_second").and_then(Value::as_f64),
            prompt_ms: v.get("prompt_ms").and_then(Value::as_f64),
            predicted_ms: v.get("predicted_ms").and_then(Value::as_f64),
        }
    }
}

/// OpenAI-compatible HTTP/SSE provider implementing [`LlmProvider`].
pub struct OpenAICompatibleProvider {
    model: String,
    api_base: String,
    api_key: String,
    num_ctx: u32,
    extra_headers: BTreeMap<String, String>,
    client: reqwest::Client,
    max_retries: usize,
    retry_base_delay: Duration,
}

impl Default for OpenAICompatibleProvider {
    fn default() -> Self {
        Self::new(
            DEFAULT_MODEL,
            DEFAULT_API_BASE,
            "not-needed",
            DEFAULT_NUM_CTX,
            BTreeMap::new(),
        )
    }
}

impl OpenAICompatibleProvider {
    /// Creates a new OpenAI-compatible provider.
    pub fn new(
        model: impl Into<String>,
        api_base: impl Into<String>,
        api_key: impl Into<String>,
        num_ctx: u32,
        extra_headers: BTreeMap<String, String>,
    ) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            model: model.into(),
            api_base: api_base.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            num_ctx,
            extra_headers,
            client,
            max_retries: DEFAULT_MAX_RETRIES,
            retry_base_delay: Duration::from_millis(250),
        }
    }

    /// Configures retry count and base backoff delay (useful for tests).
    pub fn with_retry_config(mut self, max_retries: usize, base_delay: Duration) -> Self {
        self.max_retries = max_retries;
        self.retry_base_delay = base_delay;
        self
    }

    /// Returns the normalized base URL configured for this provider.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    fn is_local(&self) -> bool {
        self.api_base.contains("localhost")
            || self.api_base.contains("127.0.0.1")
            || self.api_base.contains("0.0.0.0")
    }

    /// Formats an HTTP error response from the upstream API, including APInex 402 billing hints.
    pub fn format_api_error(&self, status: u16, err_text: &str) -> ProviderError {
        if let Ok(parsed) = serde_json::from_str::<Value>(err_text) {
            let err_msg = parsed
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .or_else(|| parsed.get("message").and_then(Value::as_str));

            let is_billing = status == 402
                || err_msg.is_some_and(|m| {
                    let lower = m.to_ascii_lowercase();
                    lower.contains("insufficient balance")
                        || lower.contains("top up")
                        || lower.contains("billing")
                });
            if is_billing {
                if self.api_base.contains("apinex") {
                    let billing_url = err_msg
                        .and_then(|m| BILLING_URL_RE.find(m))
                        .map(|m| m.as_str())
                        .unwrap_or("https://apinex.bond/billing");
                    return ProviderError::Request(format!(
                        "Insufficient APInex balance for model \"{}\".\n  • Top up credits at: {billing_url}\n  • Or switch immediately to a free-tier model: /model free/deepseek-v4.1-flash or /model free/gemini-3.8-flash",
                        self.model
                    ));
                }
                return ProviderError::Request(format!(
                    "Insufficient account balance (402): {}",
                    err_msg.unwrap_or(err_text)
                ));
            }
            if let Some(msg) = parsed
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
            {
                return ProviderError::Request(format!("OpenAI API error ({status}): {msg}"));
            }
        }
        ProviderError::Request(format!("OpenAI API error ({status}): {err_text}"))
    }

    fn build_headers(&self, include_content_type: bool) -> BTreeMap<String, String> {
        let mut headers = BTreeMap::new();
        if include_content_type {
            headers.insert("Content-Type".to_string(), "application/json".to_string());
        }
        for (k, v) in &self.extra_headers {
            headers.insert(k.clone(), v.clone());
        }
        if !self.api_key.is_empty() && self.api_key != "not-needed" {
            headers.insert(
                "Authorization".to_string(),
                format!("Bearer {}", self.api_key),
            );
        }
        if self.api_base.contains("openrouter.ai") {
            headers
                .entry("HTTP-Referer".to_string())
                .or_insert_with(|| "https://github.com/locode/locode".to_string());
            headers
                .entry("X-Title".to_string())
                .or_insert_with(|| "Locode".to_string());
        }
        headers
    }

    fn fallback_models(&self) -> Vec<String> {
        let base = self.api_base.to_ascii_lowercase();
        let candidates: &[&str] = if base.contains("groq.com") {
            &["qwen/qwen3.8-27b"]
        } else if base.contains("nvidia.com") {
            &["deepseek/deepseek-v4.1-flash"]
        } else if base.contains("openrouter.ai") {
            &[
                "anthropic/claude-sonnet-5.5",
                "openai/gpt-6.1-sol",
                "google/gemini-3.8-flash",
                "deepseek/deepseek-v4.1-flash",
            ]
        } else if base.contains("openai.com") {
            &["gpt-6.1-sol", "free/gpt-6-luna"]
        } else if base.contains("apinex") {
            &[
                "free/deepseek-v4.1-flash",
                "free/gemini-3.8-flash",
                "free/qwen-3.8-max",
                "free/kimi-k3",
                "free/glm-5.3-flash",
                "free/claude-sonnet-4.6",
                "free/claude-opus-4.6",
                "free/muse-spark-1.3",
                "free/minimax-m3.1-flash",
                "free/gpt-6-luna",
                "claude-sonnet-5.5",
                "gpt-6.1-sol",
                "deepseek-v4.1-flash",
                "kimi-k2.8",
                "jev-1.13",
            ]
        } else {
            &[]
        };

        let mut out = Vec::new();
        let mut seen = HashSet::new();
        if seen.insert(self.model.clone()) {
            out.push(self.model.clone());
        }
        for c in candidates {
            if seen.insert((*c).to_string()) {
                out.push((*c).to_string());
            }
        }
        out
    }

    fn build_request_body(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        options: Option<&ChatOptions>,
        stream: bool,
    ) -> Value {
        let sanitized = redact_secrets_from_messages(messages);
        let formatted_messages = format_openai_messages(&sanitized);
        let max_tokens = options
            .and_then(|o| o.max_tokens)
            .unwrap_or(if self.is_local() { 4_096 } else { 8_192 });
        let temperature = options.and_then(|o| o.temperature).unwrap_or(0.2);

        let mut payload = json!({
            "model": self.model,
            "messages": formatted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        });

        if !tools.is_empty() {
            let formatted_tools: Vec<Value> = tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                    })
                })
                .collect();
            payload["tools"] = Value::Array(formatted_tools);
        }

        if let Some(choice) = options.and_then(|o| o.tool_choice) {
            payload["tool_choice"] = match choice {
                ToolChoice::Auto => json!("auto"),
                ToolChoice::None => json!("none"),
                ToolChoice::Required => json!("required"),
            };
        }

        if let Some(thinking) = options.and_then(|o| o.thinking.as_ref()) {
            match thinking {
                ThinkingOption::Enabled(false) => {
                    payload["reasoning_effort"] = json!("none");
                }
                ThinkingOption::Config {
                    kind,
                    budget_tokens,
                    effort,
                } => {
                    if kind.as_deref() == Some("disabled")
                        || *budget_tokens == Some(0)
                        || effort.as_deref() == Some("none")
                    {
                        payload["reasoning_effort"] = json!("none");
                    } else if let Some(eff) = effort {
                        payload["reasoning_effort"] = json!(eff);
                    }
                }
                ThinkingOption::Enabled(true) => {}
            }
        }

        if stream {
            payload["stream"] = json!(true);
            payload["stream_options"] = json!({ "include_usage": true });
        }

        payload
    }

    async fn send_with_retry(
        &self,
        payload: &Value,
        timeout_ms: u64,
    ) -> Result<reqwest::Response, ProviderError> {
        let url = format!("{}/chat/completions", self.api_base);
        let headers = self.build_headers(true);
        let timeout = Duration::from_millis(timeout_ms);

        for attempt in 0..=self.max_retries {
            let mut req = self.client.post(&url).timeout(timeout).json(payload);
            for (k, v) in &headers {
                req = req.header(k, v);
            }
            match req.send().await {
                Ok(res) => {
                    let status = res.status();
                    if status.is_success() {
                        return Ok(res);
                    }
                    let retry_after = res
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string);
                    let err_text = res.text().await.unwrap_or_default();
                    if is_retryable_status(status.as_u16()) && attempt < self.max_retries {
                        let delay = compute_retry_delay(
                            self.retry_base_delay,
                            attempt,
                            retry_after.as_deref(),
                        );
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(self.format_api_error(status.as_u16(), &err_text));
                }
                Err(err) => {
                    if err.is_timeout() {
                        return Err(ProviderError::Timeout(timeout_ms));
                    }
                    if attempt < self.max_retries && (err.is_connect() || err.is_request()) {
                        let delay = compute_retry_delay(self.retry_base_delay, attempt, None);
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(ProviderError::Transport(format!(
                        "OpenAI-compatible request failed: {err}"
                    )));
                }
            }
        }

        Err(ProviderError::Transport(
            "OpenAI-compatible request exhausted retry attempts".to_string(),
        ))
    }
}

impl LlmProvider for OpenAICompatibleProvider {
    fn get_model(&self) -> &str {
        &self.model
    }

    fn set_model(&mut self, model: String) {
        self.model = model;
    }

    fn is_healthy(&self) -> ProviderFuture<'_, bool> {
        Box::pin(async move {
            let url = format!("{}/models", self.api_base);
            let mut req = self.client.get(&url).timeout(Duration::from_millis(4000));
            for (k, v) in self.build_headers(false) {
                req = req.header(k, v);
            }
            let res = req.send().await;
            Ok(res.is_ok_and(|r| r.status().is_success()))
        })
    }

    fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
        Box::pin(async move {
            let fallback = self.fallback_models();
            let base = self.api_base.to_ascii_lowercase();
            let url = format!("{}/models", self.api_base);
            let mut req = self.client.get(&url).timeout(Duration::from_millis(4000));
            for (k, v) in self.build_headers(false) {
                req = req.header(k, v);
            }
            let Ok(res) = req.send().await else {
                return Ok(fallback);
            };
            if !res.status().is_success() {
                return Ok(fallback);
            }
            let Ok(data) = res.json::<Value>().await else {
                return Ok(fallback);
            };
            let mut ids: Vec<String> = data
                .get("data")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|m| {
                            m.get("id").and_then(Value::as_str).map(ToString::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default();

            if base.contains("openai.com") {
                ids.retain(|id| {
                    !id.contains("whisper")
                        && !id.contains("tts")
                        && !id.contains("embedding")
                        && !id.contains("dall-e")
                });
            }
            if base.contains("apinex") {
                ids.sort_by(|a, b| {
                    if a == "free/deepseek-v4.1-flash" {
                        return std::cmp::Ordering::Less;
                    }
                    if b == "free/deepseek-v4.1-flash" {
                        return std::cmp::Ordering::Greater;
                    }
                    if a == "free/gemini-3.8-flash" {
                        return std::cmp::Ordering::Less;
                    }
                    if b == "free/gemini-3.8-flash" {
                        return std::cmp::Ordering::Greater;
                    }
                    let a_free = a.starts_with("free/");
                    let b_free = b.starts_with("free/");
                    match (a_free, b_free) {
                        (true, false) => std::cmp::Ordering::Less,
                        (false, true) => std::cmp::Ordering::Greater,
                        _ => a.cmp(b),
                    }
                });
            }

            if ids.is_empty() {
                return Ok(fallback);
            }
            let mut out = Vec::new();
            let mut seen = HashSet::new();
            if seen.insert(self.model.clone()) {
                out.push(self.model.clone());
            }
            for id in ids {
                if seen.insert(id.clone()) {
                    out.push(id);
                }
            }
            Ok(out)
        })
    }

    fn get_capabilities(&self) -> Option<ModelCapabilities> {
        let local = self.is_local();
        let m = &self.model;
        Some(ModelCapabilities {
            supports_tool_calling: true,
            supports_streaming: true,
            supports_structured_output: !local,
            supports_thinking: m.contains("r1")
                || m.contains("o1")
                || m.contains("o3")
                || m.contains("thinking"),
            supports_usage_reporting: true,
            max_context_tokens: self.num_ctx,
            max_output_tokens: if local { 4_096 } else { 8_192 },
            default_output_tokens: if local { 4_096 } else { 8_192 },
            cost_per_million_input_tokens: None,
            cost_per_million_output_tokens: None,
        })
    }

    fn get_num_ctx(&self) -> Option<u32> {
        Some(self.num_ctx)
    }

    fn set_num_ctx(&mut self, num_ctx: u32) {
        self.num_ctx = num_ctx;
    }

    fn get_model_limits(&self) -> Option<ModelLimits> {
        Some(ModelLimits {
            max_output_tokens: Some(8_192),
        })
    }

    fn chat<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        tools: &'a [ToolDefinitionSchema],
        on_token: Option<TokenCallback>,
        options: Option<&'a ChatOptions>,
    ) -> ProviderFuture<'a, ChatProviderResponse> {
        Box::pin(async move {
            let start = Instant::now();
            let timeout_ms = options
                .and_then(|o| o.timeout_ms)
                .unwrap_or(DEFAULT_TIMEOUT_MS);

            if let Some(callback) = on_token {
                let payload = self.build_request_body(messages, tools, options, true);
                let response = self.send_with_retry(&payload, timeout_ms).await?;

                let mut stream = response.bytes_stream();
                let mut decoder = SseLineDecoder::new();
                let mut full_content = String::new();
                let mut reasoning_content = String::new();
                let mut tool_acc: BTreeMap<usize, StreamToolAccumulator> = BTreeMap::new();
                let mut stop_reason: Option<String> = None;
                let mut prompt_tokens: u64 = 0;
                let mut completion_tokens: u64 = 0;
                let mut total_tokens: u64 = 0;
                let mut cache_read_tokens: Option<u64> = None;
                let mut reasoning_tokens: Option<u64> = None;
                let mut first_token_at: Option<Instant> = None;
                let mut server_timings: Option<ServerTimings> = None;
                let on_reasoning = options.and_then(|o| o.on_reasoning.as_ref());
                let mut last_tool_idx: Option<usize> = None;
                let mut next_auto_idx: usize = 0;

                let mut handle_line = |line: &str| -> Result<(), ProviderError> {
                    let trimmed = line.trim();
                    let Some(rest) = trimmed.strip_prefix("data:") else {
                        return Ok(());
                    };
                    if trimmed == "data: [DONE]" {
                        return Ok(());
                    }
                    let json_str = rest.trim();
                    if json_str.is_empty() {
                        return Ok(());
                    }
                    let Ok(chunk) = serde_json::from_str::<Value>(json_str) else {
                        return Ok(());
                    };
                    if let Some(err_val) = chunk.get("error") {
                        let msg = err_val
                            .get("message")
                            .and_then(Value::as_str)
                            .or_else(|| err_val.as_str())
                            .unwrap_or("Unknown OpenAI-compatible stream error");
                        return Err(ProviderError::Request(format!(
                            "OpenAI-compatible stream error: {msg}"
                        )));
                    }
                    if let Some(t) = chunk.get("timings") {
                        server_timings = Some(ServerTimings::from_value(t));
                    }
                    if let Some(usage) = chunk.get("usage") {
                        if let Some(v) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                            prompt_tokens = v;
                        }
                        if let Some(v) = usage.get("completion_tokens").and_then(Value::as_u64) {
                            completion_tokens = v;
                        }
                        if let Some(v) = usage.get("total_tokens").and_then(Value::as_u64) {
                            total_tokens = v;
                        }
                        if let Some(v) = usage
                            .get("prompt_tokens_details")
                            .and_then(|d| d.get("cached_tokens"))
                            .and_then(Value::as_u64)
                        {
                            cache_read_tokens = Some(v);
                        }
                        if let Some(v) = usage
                            .get("completion_tokens_details")
                            .and_then(|d| d.get("reasoning_tokens"))
                            .and_then(Value::as_u64)
                        {
                            reasoning_tokens = Some(v);
                        }
                    }

                    let Some(choice) = chunk
                        .get("choices")
                        .and_then(Value::as_array)
                        .and_then(|c| c.first())
                    else {
                        return Ok(());
                    };
                    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                        stop_reason = Some(reason.to_string());
                    }
                    let Some(delta) = choice.get("delta") else {
                        return Ok(());
                    };
                    if let Some(reasoning) = delta.get("reasoning_content").and_then(Value::as_str)
                    {
                        if !reasoning.is_empty() {
                            first_token_at.get_or_insert_with(Instant::now);
                            reasoning_content.push_str(reasoning);
                            if let Some(cb) = on_reasoning {
                                cb(reasoning);
                            }
                        }
                    }
                    if let Some(text) = delta.get("content").and_then(Value::as_str) {
                        if !text.is_empty() {
                            first_token_at.get_or_insert_with(Instant::now);
                            full_content.push_str(text);
                            callback(text);
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        first_token_at.get_or_insert_with(Instant::now);
                        for tc in tcs {
                            let idx = match tc.get("index").and_then(Value::as_u64) {
                                Some(explicit) => {
                                    let idx = explicit as usize;
                                    next_auto_idx = next_auto_idx.max(idx + 1);
                                    idx
                                }
                                None => {
                                    let tc_id = tc
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty());
                                    if let Some(id) = tc_id {
                                        if let Some((&existing_idx, _)) = tool_acc
                                            .iter()
                                            .find(|(_, e)| e.id.as_deref() == Some(id))
                                        {
                                            existing_idx
                                        } else {
                                            let idx = next_auto_idx;
                                            next_auto_idx += 1;
                                            idx
                                        }
                                    } else if let Some(prev) = last_tool_idx {
                                        prev
                                    } else {
                                        let idx = next_auto_idx;
                                        next_auto_idx += 1;
                                        idx
                                    }
                                }
                            };
                            last_tool_idx = Some(idx);
                            let entry = tool_acc.entry(idx).or_default();
                            if let Some(id) = tc
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                entry.id = Some(id.to_string());
                            }
                            if let Some(func) = tc.get("function") {
                                if let Some(name) = func.get("name").and_then(Value::as_str) {
                                    entry.name.push_str(name);
                                }
                                if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                    entry.arguments.push_str(args);
                                }
                            }
                        }
                    }
                    Ok(())
                };

                while let Some(chunk_res) = stream.next().await {
                    let bytes = chunk_res.map_err(|e| {
                        if e.is_timeout() {
                            ProviderError::Timeout(timeout_ms)
                        } else {
                            ProviderError::Transport(format!(
                                "OpenAI-compatible stream read error: {e}"
                            ))
                        }
                    })?;
                    for line in decoder.push(&bytes) {
                        handle_line(&line)?;
                    }
                }
                if let Some(tail) = decoder.finish() {
                    handle_line(&tail)?;
                }

                guard_native_tool_calls_finish_reason(stop_reason.as_deref(), !tool_acc.is_empty())
                    .map_err(|e| ProviderError::MalformedResponse(e.message))?;

                let mut tool_calls = Vec::with_capacity(tool_acc.len());
                for (_, item) in tool_acc {
                    let args = parse_json_object_args(&item.arguments, &item.name)?;
                    tool_calls.push(ProviderToolCall {
                        id: item.id,
                        call_type: Some("function".to_string()),
                        function: ProviderToolCallFunction {
                            name: item.name,
                            arguments: args,
                        },
                        thought_signature: None,
                        thought_signature_snake: None,
                    });
                }

                let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
                let generation_ms = first_token_at
                    .map(|ft| ft.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(duration_ms);
                let prefill_ms = first_token_at
                    .map(|ft| ft.saturating_duration_since(start).as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);

                let usage = build_usage(
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    duration_ms,
                    generation_ms,
                    prefill_ms,
                    server_timings.as_ref(),
                    cache_read_tokens,
                    reasoning_tokens,
                );

                return Ok(ChatProviderResponse {
                    content: full_content,
                    reasoning_content: (!reasoning_content.is_empty()).then_some(reasoning_content),
                    tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                    stop_reason,
                    usage: Some(usage),
                });
            }

            // Non-streaming path
            let payload = self.build_request_body(messages, tools, options, false);
            let response = self.send_with_retry(&payload, timeout_ms).await?;
            let data: Value = response.json().await.map_err(|e| {
                ProviderError::MalformedResponse(format!("OpenAI-compatible JSON parse error: {e}"))
            })?;
            let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

            let choice = data
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|c| c.first());
            let message = choice.and_then(|c| c.get("message"));
            let content = message
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let reasoning_content = message
                .and_then(|m| m.get("reasoning_content"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let stop_reason = choice
                .and_then(|c| c.get("finish_reason"))
                .and_then(Value::as_str)
                .map(ToString::to_string);

            let mut parsed_tool_calls: Option<Vec<ProviderToolCall>> = None;
            if let Some(raw_calls) = message
                .and_then(|m| m.get("tool_calls"))
                .and_then(Value::as_array)
            {
                let mut calls = Vec::with_capacity(raw_calls.len());
                for tc in raw_calls {
                    let func = tc.get("function");
                    let name = func
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let args: Map<String, Value> = match func.and_then(|f| f.get("arguments")) {
                        Some(Value::Object(map)) => map.clone(),
                        Some(Value::String(s)) => parse_json_object_args(s, &name)?,
                        Some(Value::Null) | None => Map::new(),
                        Some(other) => {
                            return Err(ProviderError::MalformedResponse(format!(
                                "tool call '{name}' arguments must be a JSON object, got {other}"
                            )));
                        }
                    };
                    calls.push(ProviderToolCall {
                        id: tc
                            .get("id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                        call_type: Some("function".to_string()),
                        function: ProviderToolCallFunction {
                            name,
                            arguments: args,
                        },
                        thought_signature: None,
                        thought_signature_snake: None,
                    });
                }
                parsed_tool_calls = Some(calls);
            }

            let usage_val = data.get("usage");
            let prompt_tokens = usage_val
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let completion_tokens = usage_val
                .and_then(|u| u.get("completion_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let total_tokens = usage_val
                .and_then(|u| u.get("total_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or_else(|| prompt_tokens.saturating_add(completion_tokens));
            let cache_read_tokens = usage_val
                .and_then(|u| u.get("prompt_tokens_details"))
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64);
            let reasoning_tokens = usage_val
                .and_then(|u| u.get("completion_tokens_details"))
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(Value::as_u64);
            let timings = data.get("timings").map(ServerTimings::from_value);

            let usage = build_usage(
                prompt_tokens,
                completion_tokens,
                total_tokens,
                duration_ms,
                duration_ms,
                0.0,
                timings.as_ref(),
                cache_read_tokens,
                reasoning_tokens,
            );

            Ok(ChatProviderResponse {
                content,
                reasoning_content,
                tool_calls: parsed_tool_calls,
                stop_reason,
                usage: Some(usage),
            })
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_usage(
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    duration_ms: f64,
    generation_ms: f64,
    prefill_ms: f64,
    server_timings: Option<&ServerTimings>,
    cache_read_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
) -> ProviderUsage {
    let tps = match server_timings.and_then(|t| t.predicted_per_second) {
        Some(p) if p.is_finite() && p > 0.0 => p,
        _ if completion_tokens > 0 && generation_ms > 0.0 => {
            completion_tokens as f64 / (generation_ms / 1000.0)
        }
        _ => 0.0,
    };
    let prefill_tps = match server_timings {
        Some(t) => t
            .prompt_per_second
            .filter(|&p| p.is_finite() && p > 0.0)
            .map(round_one_decimal),
        None if prompt_tokens > 0 && prefill_ms > 0.0 => Some(round_one_decimal(
            prompt_tokens as f64 / (prefill_ms / 1000.0),
        )),
        None => None,
    };
    let prompt_ms = server_timings
        .and_then(|t| t.prompt_ms)
        .filter(|&m| m > 0.0)
        .map(f64::round)
        .or_else(|| (prefill_ms > 0.0).then(|| prefill_ms.round()));
    let predicted_ms = server_timings
        .and_then(|t| t.predicted_ms)
        .filter(|&m| m > 0.0)
        .map(f64::round);

    ProviderUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: if total_tokens > 0 {
            total_tokens
        } else {
            prompt_tokens.saturating_add(completion_tokens)
        },
        duration_ms,
        tokens_per_second: round_one_decimal(tps),
        prefill_tokens_per_second: prefill_tps,
        prompt_ms,
        predicted_ms,
        cache_read_tokens,
        cache_creation_tokens: None,
        reasoning_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MessageRole;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn read_request(stream: &mut tokio::net::TcpStream) -> (String, String, String) {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.expect("read");
            if n == 0 {
                return (String::new(), String::new(), String::new());
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let header_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
        let content_length = header_str
            .lines()
            .find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_length {
            let n = stream.read(&mut tmp).await.expect("read body");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let body = String::from_utf8_lossy(
            &buf[header_end..header_end + content_length.min(buf.len() - header_end)],
        )
        .to_string();
        let req_line = header_str.lines().next().unwrap_or_default().to_string();
        (req_line, header_str, body)
    }

    fn header_value<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
        headers.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.eq_ignore_ascii_case(name).then(|| v.trim())
        })
    }

    #[tokio::test]
    async fn openrouter_headers_streaming_tool_calls_reasoning_and_cached_tokens() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let captured_headers = Arc::new(Mutex::new(String::new()));
        let ch = Arc::clone(&captured_headers);

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let (_, headers, _) = read_request(&mut sock).await;
            *ch.lock().expect("lock") = headers;

            let chunks = [
                json!({ "choices": [{ "delta": { "reasoning_content": "Thinking. " } }] }),
                json!({ "choices": [{ "delta": { "content": "Fixing the math function " } }] }),
                json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_edit_01",
                                "function": { "name": "edit_file", "arguments": "{\"path\":\"math.js\"" }
                            }]
                        }
                    }]
                }),
                json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "arguments": ",\"target\":\"0\",\"replacement\":\"a+b\"}" }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }]
                }),
                json!({
                    "usage": {
                        "prompt_tokens": 40,
                        "completion_tokens": 25,
                        "total_tokens": 65,
                        "prompt_tokens_details": { "cached_tokens": 32 },
                        "completion_tokens_details": { "reasoning_tokens": 10 }
                    }
                }),
            ];
            let mut body = String::new();
            for c in chunks {
                body.push_str(&format!("data: {c}\n\n"));
            }
            body.push_str("data: [DONE]\n\n");
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });

        let provider = OpenAICompatibleProvider::new(
            "deepseek/deepseek-v4.1-flash",
            format!("http://127.0.0.1:{port}/openrouter.ai/api/v1"),
            "sk-or-test",
            128_000,
            BTreeMap::new(),
        );
        let streamed = Arc::new(Mutex::new(String::new()));
        let sc = Arc::clone(&streamed);
        let reasoned = Arc::new(Mutex::new(String::new()));
        let rc = Arc::clone(&reasoned);

        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "fix math".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let opts = ChatOptions {
            on_reasoning: Some(Arc::new(move |r| rc.lock().expect("lock").push_str(r))),
            ..Default::default()
        };

        let response = provider
            .chat(
                &msgs,
                &[],
                Some(Arc::new(move |t| sc.lock().expect("lock").push_str(t))),
                Some(&opts),
            )
            .await
            .expect("stream ok");
        server.await.expect("server");

        let headers = captured_headers.lock().expect("lock");
        assert_eq!(
            header_value(&headers, "http-referer"),
            Some("https://github.com/locode/locode")
        );
        assert_eq!(header_value(&headers, "x-title"), Some("Locode"));
        assert_eq!(
            header_value(&headers, "authorization"),
            Some("Bearer sk-or-test")
        );

        assert_eq!(*reasoned.lock().expect("lock"), "Thinking. ");
        assert_eq!(*streamed.lock().expect("lock"), "Fixing the math function ");
        assert_eq!(response.content, "Fixing the math function ");
        assert_eq!(response.reasoning_content.as_deref(), Some("Thinking. "));
        let tcs = response.tool_calls.expect("tool calls");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].id.as_deref(), Some("call_edit_01"));
        assert_eq!(tcs[0].function.name, "edit_file");
        assert_eq!(tcs[0].function.arguments["path"], "math.js");
        assert_eq!(tcs[0].function.arguments["replacement"], "a+b");
        let usage = response.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 40);
        assert_eq!(usage.completion_tokens, 25);
        assert_eq!(usage.total_tokens, 65);
        assert_eq!(usage.cache_read_tokens, Some(32));
        assert_eq!(usage.reasoning_tokens, Some(10));
    }

    #[test]
    fn apinex_402_error_formatting_includes_billing_and_free_tier_hint() {
        let provider = OpenAICompatibleProvider::new(
            "claude-sonnet-5.5",
            "https://api.apinex.bond/v1",
            "sk-apx-sample",
            200_000,
            BTreeMap::new(),
        );
        let raw_402 = json!({
            "error": {
                "message": "Insufficient balance. Top up your balance to continue: https://apinex.bond/billing",
                "type": "billing_error"
            }
        })
        .to_string();
        let err = provider.format_api_error(402, &raw_402).to_string();
        assert!(err.contains("Insufficient APInex balance"));
        assert!(err.contains("https://apinex.bond/billing"));
        assert!(err.contains("/model free/deepseek-v4.1-flash"));
    }

    #[tokio::test]
    async fn openai_compatible_retries_on_503_and_recovers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let hits = Arc::new(Mutex::new(0usize));
        let hits_clone = Arc::clone(&hits);

        let server = tokio::spawn(async move {
            for attempt in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let _ = read_request(&mut sock).await;
                *hits_clone.lock().expect("lock") += 1;
                if attempt == 0 {
                    let body = r#"{"error":{"message":"overloaded"}}"#;
                    let resp = format!(
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write 503");
                } else {
                    let body = json!({
                        "choices": [{ "message": { "content": "ok after retry" }, "finish_reason": "stop" }],
                        "usage": { "prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8 }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write 200");
                }
            }
        });

        let provider = OpenAICompatibleProvider::new(
            "gpt-6.1-sol",
            format!("http://127.0.0.1:{port}/v1"),
            "sk-test",
            128_000,
            BTreeMap::new(),
        )
        .with_retry_config(2, Duration::from_millis(5));
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "hi".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let res = provider.chat(&msgs, &[], None, None).await.expect("ok");
        server.await.expect("server");
        assert_eq!(*hits.lock().expect("lock"), 2);
        assert_eq!(res.content, "ok after retry");
    }

    #[test]
    fn sse_line_decoder_handles_split_utf8_characters() {
        let mut decoder = SseLineDecoder::new();
        let full = "data: café\n\n".as_bytes();
        let split = full
            .iter()
            .position(|&b| b == 0xc3)
            .expect("utf8 lead byte")
            + 1;
        let first = decoder.push(&full[..split]);
        assert!(first.is_empty());
        let second = decoder.push(&full[split..]);
        assert_eq!(second, vec!["data: café", ""]);
    }

    #[test]
    fn format_openai_messages_always_serializes_tool_call_arguments_as_json_string() {
        use crate::types::{ToolCall, ToolCallFunction};

        let messages = vec![
            ChatMessage {
                role: MessageRole::Assistant,
                content: String::new(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![
                    ToolCall {
                        id: Some("call_obj".to_string()),
                        call_type: Some("function".to_string()),
                        function: ToolCallFunction {
                            name: "edit_file".to_string(),
                            arguments: ToolCallArguments::Value(json!({
                                "path": "src/main.rs",
                                "line": 42
                            })),
                        },
                    },
                    ToolCall {
                        id: Some("call_str".to_string()),
                        call_type: Some("function".to_string()),
                        function: ToolCallFunction {
                            name: "view_file".to_string(),
                            arguments: ToolCallArguments::String(
                                r#"{"path":"README.md"}"#.to_string(),
                            ),
                        },
                    },
                    ToolCall {
                        id: Some("call_null".to_string()),
                        call_type: None,
                        function: ToolCallFunction {
                            name: "list_dir".to_string(),
                            arguments: ToolCallArguments::Value(Value::Null),
                        },
                    },
                    ToolCall {
                        id: Some("call_empty".to_string()),
                        call_type: Some("function".to_string()),
                        function: ToolCallFunction {
                            name: "noop".to_string(),
                            arguments: ToolCallArguments::String("   ".to_string()),
                        },
                    },
                    ToolCall {
                        id: Some("call_malformed".to_string()),
                        call_type: Some("function".to_string()),
                        function: ToolCallFunction {
                            name: "broken".to_string(),
                            arguments: ToolCallArguments::String("{not json".to_string()),
                        },
                    },
                    ToolCall {
                        id: Some("call_val_str".to_string()),
                        call_type: Some("function".to_string()),
                        function: ToolCallFunction {
                            name: "preencoded".to_string(),
                            arguments: ToolCallArguments::Value(Value::String(
                                r#"{"ok":true}"#.to_string(),
                            )),
                        },
                    },
                ]),
            },
            ChatMessage {
                role: MessageRole::Tool,
                content: "ok".to_string(),
                images: None,
                name: Some("edit_file".to_string()),
                tool_call_id: Some("call_obj".to_string()),
                tool_calls: None,
            },
        ];

        let formatted = format_openai_messages(&messages);
        let tcs = formatted[0]["tool_calls"]
            .as_array()
            .expect("tool_calls array");
        assert_eq!(tcs.len(), 6);

        // Object arguments must become a JSON string that roundtrips cleanly
        let raw_obj_args = tcs[0]["function"]["arguments"]
            .as_str()
            .expect("object args must be serialized as JSON string");
        let parsed_obj: Value = serde_json::from_str(raw_obj_args).expect("valid JSON string");
        assert_eq!(parsed_obj, json!({ "path": "src/main.rs", "line": 42 }));

        // Already-stringified JSON arguments must not be double-encoded
        let raw_str_args = tcs[1]["function"]["arguments"]
            .as_str()
            .expect("string args must stay a JSON string");
        assert_eq!(raw_str_args, r#"{"path":"README.md"}"#);
        let parsed_str: Value = serde_json::from_str(raw_str_args).expect("valid JSON string");
        assert_eq!(parsed_str, json!({ "path": "README.md" }));

        // Null, blank, and malformed arguments normalize to "{}"
        assert_eq!(tcs[2]["function"]["arguments"], json!("{}"));
        assert!(tcs[2].get("type").is_none());
        assert_eq!(tcs[3]["function"]["arguments"], json!("{}"));
        assert_eq!(tcs[4]["function"]["arguments"], json!("{}"));
        // Value::String containing JSON is not double-encoded
        assert_eq!(tcs[5]["function"]["arguments"], json!(r#"{"ok":true}"#));

        // Full serde roundtrip back to ChatMessage preserves arguments as String variant
        let roundtripped: ChatMessage =
            serde_json::from_value(formatted[0].clone()).expect("roundtrip ChatMessage");
        let rt_tcs = roundtripped.tool_calls.expect("roundtripped tool_calls");
        assert_eq!(
            rt_tcs[0].function.arguments,
            ToolCallArguments::String(raw_obj_args.to_string())
        );
        assert_eq!(
            rt_tcs[1].function.arguments,
            ToolCallArguments::String(r#"{"path":"README.md"}"#.to_string())
        );

        // Outbound build_request_body (after secret redaction) also emits JSON string arguments
        let provider = OpenAICompatibleProvider::default();
        let body = provider.build_request_body(&messages, &[], None, false);
        let body_args = body["messages"][0]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .expect("outbound request body arguments must be JSON string");
        assert_eq!(
            serde_json::from_str::<Value>(body_args).expect("valid JSON"),
            json!({ "path": "src/main.rs", "line": 42 })
        );
    }

    #[tokio::test]
    async fn openai_stream_inline_error_and_omitted_index_and_truncated_guard() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();

        let server = tokio::spawn(async move {
            // 1. Inline SSE error (followed by trailing open pause? close immediately after writing error)
            let (mut sock, _) = listener.accept().await.expect("accept 1");
            let _ = read_request(&mut sock).await;
            let body = "data: {\"error\":{\"message\":\"upstream boom\"}}\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.expect("write 1");

            // 2. Omitted index: two distinct IDs + repeated ID continuation chunk + empty id continuation
            let (mut sock, _) = listener.accept().await.expect("accept 2");
            let _ = read_request(&mut sock).await;
            let chunks = [
                json!({ "choices": [{ "delta": { "tool_calls": [{ "id": "call_a", "function": { "name": "view_file", "arguments": "{\"path\":" } }] } }] }),
                json!({ "choices": [{ "delta": { "tool_calls": [{ "id": "call_a", "function": { "arguments": "\"a.rs\"}" } }] } }] }),
                json!({ "choices": [{ "delta": { "tool_calls": [{ "id": "call_b", "function": { "name": "view_file", "arguments": "{\"path\":\"b.rs\"}" } }] } }] }),
                json!({ "choices": [{ "delta": { "tool_calls": [{ "id": "", "function": { "arguments": "" } }] }, "finish_reason": "tool_calls" }] }),
            ];
            let mut body2 = String::new();
            for c in chunks {
                body2.push_str(&format!("data: {c}\n\n"));
            }
            body2.push_str("data: [DONE]\n\n");
            let resp2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body2}",
                body2.len()
            );
            sock.write_all(resp2.as_bytes()).await.expect("write 2");

            // 3. Streaming finish_reason=length with native tool call rejected
            let (mut sock, _) = listener.accept().await.expect("accept 3");
            let _ = read_request(&mut sock).await;
            let body3 = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_t\",\"function\":{\"name\":\"edit_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"\"}}]},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n";
            let resp3 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body3}",
                body3.len()
            );
            sock.write_all(resp3.as_bytes()).await.expect("write 3");

            // 4. Non-streaming non-object tool arguments rejected instead of coerced to {}
            let (mut sock, _) = listener.accept().await.expect("accept 4");
            let _ = read_request(&mut sock).await;
            let body4 = json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "call_bad",
                            "function": { "name": "view_file", "arguments": [1, 2, 3] }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }]
            })
            .to_string();
            let resp4 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body4}",
                body4.len()
            );
            sock.write_all(resp4.as_bytes()).await.expect("write 4");
        });

        let provider = OpenAICompatibleProvider::new(
            "gpt-test",
            format!("http://127.0.0.1:{port}/v1"),
            "sk-test",
            32_000,
            BTreeMap::new(),
        );
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "go".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let cb: TokenCallback = Arc::new(|_| {});

        let err1 = provider
            .chat(&msgs, &[], Some(Arc::clone(&cb)), None)
            .await
            .expect_err("inline stream error must fail");
        assert!(err1.to_string().contains("upstream boom"), "got: {err1}");

        let ok2 = provider
            .chat(&msgs, &[], Some(Arc::clone(&cb)), None)
            .await
            .expect("omitted index stream ok");
        let tcs = ok2.tool_calls.expect("two tool calls");
        assert_eq!(
            tcs.len(),
            2,
            "repeated id must not split tool call: {tcs:?}"
        );
        assert_eq!(tcs[0].id.as_deref(), Some("call_a"));
        assert_eq!(tcs[0].function.arguments["path"], "a.rs");
        assert_eq!(tcs[1].id.as_deref(), Some("call_b"));
        assert_eq!(tcs[1].function.arguments["path"], "b.rs");

        let err3 = provider
            .chat(&msgs, &[], Some(cb), None)
            .await
            .expect_err("truncated native tool call must fail");
        assert!(
            err3.to_string().contains("finish_reason=length"),
            "got: {err3}"
        );

        let err4 = provider
            .chat(&msgs, &[], None, None)
            .await
            .expect_err("non-object args must fail");
        assert!(
            err4.to_string().contains("must be a JSON object"),
            "got: {err4}"
        );

        server.await.expect("server");
    }
}

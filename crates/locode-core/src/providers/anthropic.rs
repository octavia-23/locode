//! Anthropic Messages API provider (`FP-S35`).
//!
//! Faithful port of `src/providers/anthropic.ts` with SSE streaming, `tool_use`
//! assembly, thinking/reasoning blocks, prompt-caching headers and usage fields,
//! and bounded retry/backoff for transient HTTP errors.

use crate::providers::openai_compatible::{
    compute_retry_delay, is_retryable_status, parse_json_object_args, round_one_decimal,
    SseLineDecoder,
};
use crate::providers::tool_arguments::guard_native_tool_calls_finish_reason;
use crate::providers::types::{
    ChatOptions, ChatProviderResponse, LlmProvider, ModelCapabilities, ModelLimits, ProviderError,
    ProviderFuture, ProviderToolCall, ProviderToolCallFunction, ProviderUsage, ThinkingOption,
    TokenCallback, ToolChoice,
};
use crate::secret_redactor::{redact_secrets, redact_value};
use crate::types::{ChatMessage, MessageRole, ToolCallArguments, ToolDefinitionSchema};
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_MODEL: &str = "claude-sonnet-5.5";
const DEFAULT_API_BASE: &str = "https://api.anthropic.com";
const DEFAULT_NUM_CTX: u32 = 200_000;
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 8_192;
const DEFAULT_TIMEOUT_MS: u64 = 120_000;
const ANTHROPIC_VERSION: &str = "2023-06-01";
const ANTHROPIC_BETA_PROMPT_CACHING: &str = "prompt-caching-2024-07-31";
const DEFAULT_MAX_RETRIES: usize = 2;

/// Anthropic Messages API client implementing [`LlmProvider`].
pub struct AnthropicProvider {
    model: String,
    api_key: String,
    api_base: String,
    num_ctx: u32,
    client: reqwest::Client,
    max_retries: usize,
    retry_base_delay: Duration,
}

impl Default for AnthropicProvider {
    fn default() -> Self {
        Self::new(DEFAULT_MODEL, None, None, DEFAULT_NUM_CTX)
    }
}

impl AnthropicProvider {
    /// Creates a new Anthropic provider with optional explicit credentials and endpoint.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        api_base: Option<String>,
        num_ctx: u32,
    ) -> Self {
        let resolved_key = api_key
            .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
            .unwrap_or_default();
        let resolved_base = api_base
            .unwrap_or_else(|| DEFAULT_API_BASE.to_string())
            .trim_end_matches('/')
            .to_string();
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            model: model.into(),
            api_key: resolved_key,
            api_base: resolved_base,
            num_ctx,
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

    fn build_request_body(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        options: Option<&ChatOptions>,
        stream: bool,
    ) -> Value {
        let mut system_parts: Vec<String> = Vec::new();
        let mut anthropic_messages: Vec<Value> = Vec::new();

        for msg in messages {
            match msg.role {
                MessageRole::System => {
                    if !msg.content.is_empty() {
                        system_parts.push(redact_secrets(&msg.content));
                    }
                }
                MessageRole::User => {
                    let user_text = redact_secrets(&msg.content);
                    if let Some(prev) = anthropic_messages.last_mut() {
                        if prev.get("role").and_then(Value::as_str) == Some("user") {
                            match prev.get_mut("content") {
                                Some(Value::String(s)) => {
                                    s.push_str("\n\n");
                                    s.push_str(&user_text);
                                }
                                Some(Value::Array(arr)) => {
                                    arr.push(json!({ "type": "text", "text": user_text }));
                                }
                                _ => {}
                            }
                            continue;
                        }
                    }
                    anthropic_messages.push(json!({
                        "role": "user",
                        "content": user_text,
                    }));
                }
                MessageRole::Assistant => {
                    let mut content_parts: Vec<Value> = Vec::new();
                    if !msg.content.is_empty() {
                        content_parts.push(json!({
                            "type": "text",
                            "text": redact_secrets(&msg.content),
                        }));
                    }
                    if let Some(tool_calls) = &msg.tool_calls {
                        let ts = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_millis())
                            .unwrap_or(0);
                        for (i, tc) in tool_calls.iter().enumerate() {
                            let input_val = match &tc.function.arguments {
                                ToolCallArguments::String(raw) => {
                                    serde_json::from_str::<Value>(raw)
                                        .ok()
                                        .filter(Value::is_object)
                                        .unwrap_or_else(|| json!({}))
                                }
                                ToolCallArguments::Value(v) => {
                                    if v.is_null() {
                                        json!({})
                                    } else {
                                        v.clone()
                                    }
                                }
                            };
                            let tool_id = tc
                                .id
                                .as_deref()
                                .filter(|id| !id.is_empty())
                                .map(ToString::to_string)
                                .unwrap_or_else(|| format!("call_{i}_{ts}"));
                            content_parts.push(json!({
                                "type": "tool_use",
                                "id": tool_id,
                                "name": tc.function.name,
                                "input": redact_value(&input_val, None),
                            }));
                        }
                    }
                    if content_parts.is_empty() {
                        content_parts.push(json!({ "type": "text", "text": "" }));
                    }

                    if let Some(prev) = anthropic_messages.last_mut() {
                        if prev.get("role").and_then(Value::as_str) == Some("assistant") {
                            match prev.get_mut("content") {
                                Some(Value::Array(arr)) => {
                                    arr.extend(content_parts);
                                }
                                Some(other) => {
                                    let existing = other.clone();
                                    let mut merged =
                                        vec![json!({ "type": "text", "text": existing })];
                                    merged.extend(content_parts);
                                    *other = Value::Array(merged);
                                }
                                None => {}
                            }
                            continue;
                        }
                    }
                    anthropic_messages.push(json!({
                        "role": "assistant",
                        "content": content_parts,
                    }));
                }
                MessageRole::Tool => {
                    let tool_result_block = json!({
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id.as_deref().unwrap_or("unknown"),
                        "content": redact_secrets(&msg.content),
                    });
                    if let Some(prev) = anthropic_messages.last_mut() {
                        if prev.get("role").and_then(Value::as_str) == Some("user") {
                            match prev.get_mut("content") {
                                Some(Value::Array(arr)) => arr.push(tool_result_block),
                                Some(other) => {
                                    let prev_text = match other {
                                        Value::String(s) => s.clone(),
                                        ref v => v.to_string(),
                                    };
                                    *other = json!([
                                        { "type": "text", "text": prev_text },
                                        tool_result_block
                                    ]);
                                }
                                None => {}
                            }
                            continue;
                        }
                    }
                    anthropic_messages.push(json!({
                        "role": "user",
                        "content": [tool_result_block],
                    }));
                }
            }
        }

        let mut max_tokens = options
            .and_then(|o| o.max_tokens)
            .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
        let temperature = options.and_then(|o| o.temperature).unwrap_or(0.2);

        let mut payload = json!({
            "model": self.model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        });

        if !system_parts.is_empty() {
            payload["system"] = json!([{
                "type": "text",
                "text": system_parts.join("\n\n"),
                "cache_control": { "type": "ephemeral" },
            }]);
        }

        let tool_choice_opt = options.and_then(|o| o.tool_choice);
        if tool_choice_opt != Some(ToolChoice::None) && !tools.is_empty() {
            let mut formatted_tools: Vec<Value> = tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": {
                            "type": "object",
                            "properties": t.parameters.properties,
                            "required": t.parameters.required.clone().unwrap_or_default(),
                        },
                    })
                })
                .collect();
            if let Some(last) = formatted_tools.last_mut() {
                last["cache_control"] = json!({ "type": "ephemeral" });
            }
            payload["tools"] = Value::Array(formatted_tools);
            match tool_choice_opt {
                Some(ToolChoice::Required) => payload["tool_choice"] = json!({ "type": "any" }),
                Some(ToolChoice::Auto) => payload["tool_choice"] = json!({ "type": "auto" }),
                _ => {}
            }
        }

        if let Some(thinking) = options.and_then(|o| o.thinking.as_ref()) {
            match thinking {
                ThinkingOption::Enabled(false) => {
                    payload["thinking"] = json!({ "type": "disabled" });
                }
                ThinkingOption::Enabled(true) => {
                    let budget = 2048u32;
                    payload["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
                    if max_tokens <= budget {
                        max_tokens = budget.saturating_add(4096);
                        payload["max_tokens"] = json!(max_tokens);
                    }
                    if let Some(obj) = payload.as_object_mut() {
                        obj.remove("temperature");
                    }
                }
                ThinkingOption::Config {
                    kind,
                    budget_tokens,
                    ..
                } => {
                    if kind.as_deref() == Some("disabled") || *budget_tokens == Some(0) {
                        payload["thinking"] = json!({ "type": "disabled" });
                    } else if kind.as_deref() == Some("enabled") {
                        let budget = budget_tokens.unwrap_or(2048).max(1024);
                        payload["thinking"] = json!({
                            "type": "enabled",
                            "budget_tokens": budget,
                        });
                        if max_tokens <= budget {
                            max_tokens = budget.saturating_add(4096);
                            payload["max_tokens"] = json!(max_tokens);
                        }
                        if let Some(obj) = payload.as_object_mut() {
                            obj.remove("temperature");
                        }
                    }
                }
            }
        }

        if stream {
            payload["stream"] = json!(true);
        }

        payload
    }

    async fn send_with_retry(
        &self,
        payload: &Value,
        timeout_ms: u64,
    ) -> Result<reqwest::Response, ProviderError> {
        let url = format!("{}/v1/messages", self.api_base);
        let timeout = Duration::from_millis(timeout_ms);

        for attempt in 0..=self.max_retries {
            let res = self
                .client
                .post(&url)
                .header("Content-Type", "application/json")
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", ANTHROPIC_VERSION)
                .header("anthropic-beta", ANTHROPIC_BETA_PROMPT_CACHING)
                .timeout(timeout)
                .json(payload)
                .send()
                .await;

            match res {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        return Ok(response);
                    }
                    let retry_after = response
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string);
                    let err_text = response.text().await.unwrap_or_default();
                    if is_retryable_status(status.as_u16()) && attempt < self.max_retries {
                        let delay = compute_retry_delay(
                            self.retry_base_delay,
                            attempt,
                            retry_after.as_deref(),
                        );
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(ProviderError::Request(format!(
                        "Anthropic API error ({}): {err_text}",
                        status.as_u16()
                    )));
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
                        "Anthropic request failed: {err}"
                    )));
                }
            }
        }

        Err(ProviderError::Transport(
            "Anthropic request exhausted retry attempts".to_string(),
        ))
    }
}

#[derive(Default)]
struct StreamToolState {
    id: String,
    name: String,
    json: String,
}

impl LlmProvider for AnthropicProvider {
    fn get_model(&self) -> &str {
        &self.model
    }

    fn set_model(&mut self, model: String) {
        self.model = model;
    }

    fn is_healthy(&self) -> ProviderFuture<'_, bool> {
        let healthy = self.api_key.len() > 5;
        Box::pin(async move { Ok(healthy) })
    }

    fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
        Box::pin(async { Ok(vec![DEFAULT_MODEL.to_string()]) })
    }

    fn get_capabilities(&self) -> Option<ModelCapabilities> {
        Some(ModelCapabilities {
            supports_tool_calling: true,
            supports_streaming: true,
            supports_structured_output: true,
            supports_thinking: self.model.contains("sonnet") || self.model.contains("opus"),
            supports_usage_reporting: true,
            max_context_tokens: self.num_ctx,
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            default_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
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
            max_output_tokens: Some(DEFAULT_MAX_OUTPUT_TOKENS),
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
            if self.api_key.is_empty() {
                return Err(ProviderError::Request(
                    "Anthropic API key is required. Set ANTHROPIC_API_KEY in your environment, or pass --api-key."
                        .to_string(),
                ));
            }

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
                let mut tool_acc: BTreeMap<usize, StreamToolState> = BTreeMap::new();
                let mut stop_reason: Option<String> = None;
                let mut input_tokens: u64 = 0;
                let mut cache_read_tokens: Option<u64> = None;
                let mut cache_creation_tokens: Option<u64> = None;
                let mut completion_tokens: u64 = 0;

                let mut process_line = |line: &str| -> Result<(), ProviderError> {
                    let trimmed = line.trim();
                    let Some(rest) = trimmed.strip_prefix("data:") else {
                        return Ok(());
                    };
                    let json_str = rest.trim();
                    if json_str.is_empty() {
                        return Ok(());
                    }
                    let Ok(event) = serde_json::from_str::<Value>(json_str) else {
                        return Ok(());
                    };

                    match event.get("type").and_then(Value::as_str) {
                        Some("message_start") => {
                            if let Some(usage) = event.get("message").and_then(|m| m.get("usage")) {
                                input_tokens = usage
                                    .get("input_tokens")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0);
                                cache_read_tokens =
                                    usage.get("cache_read_input_tokens").and_then(Value::as_u64);
                                cache_creation_tokens = usage
                                    .get("cache_creation_input_tokens")
                                    .and_then(Value::as_u64);
                            }
                        }
                        Some("content_block_start") => {
                            let idx =
                                event.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            if let Some(block) = event.get("content_block") {
                                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                                    tool_acc.insert(
                                        idx,
                                        StreamToolState {
                                            id: block
                                                .get("id")
                                                .and_then(Value::as_str)
                                                .unwrap_or_default()
                                                .to_string(),
                                            name: block
                                                .get("name")
                                                .and_then(Value::as_str)
                                                .unwrap_or_default()
                                                .to_string(),
                                            json: String::new(),
                                        },
                                    );
                                }
                            }
                        }
                        Some("content_block_delta") => {
                            let idx =
                                event.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            if let Some(delta) = event.get("delta") {
                                match delta.get("type").and_then(Value::as_str) {
                                    Some("text_delta") => {
                                        if let Some(text) =
                                            delta.get("text").and_then(Value::as_str)
                                        {
                                            full_content.push_str(text);
                                            callback(text);
                                        }
                                    }
                                    Some("thinking_delta") => {
                                        if let Some(thinking) =
                                            delta.get("thinking").and_then(Value::as_str)
                                        {
                                            reasoning_content.push_str(thinking);
                                            if let Some(on_r) =
                                                options.and_then(|o| o.on_reasoning.as_ref())
                                            {
                                                on_r(thinking);
                                            }
                                        }
                                    }
                                    Some("input_json_delta") => {
                                        if let Some(partial) =
                                            delta.get("partial_json").and_then(Value::as_str)
                                        {
                                            if let Some(entry) = tool_acc.get_mut(&idx) {
                                                entry.json.push_str(partial);
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        Some("message_delta") => {
                            if let Some(reason) = event
                                .get("delta")
                                .and_then(|d| d.get("stop_reason"))
                                .and_then(Value::as_str)
                            {
                                stop_reason = Some(reason.to_string());
                            }
                            if let Some(out) = event
                                .get("usage")
                                .and_then(|u| u.get("output_tokens"))
                                .and_then(Value::as_u64)
                            {
                                completion_tokens = out;
                            }
                        }
                        Some("error") => {
                            let msg = event
                                .get("error")
                                .and_then(|e| e.get("message"))
                                .and_then(Value::as_str)
                                .unwrap_or("Anthropic stream error");
                            return Err(ProviderError::Request(format!(
                                "Anthropic API stream error: {msg}"
                            )));
                        }
                        _ => {}
                    }
                    Ok(())
                };

                while let Some(chunk_res) = stream.next().await {
                    let bytes = chunk_res.map_err(|e| {
                        if e.is_timeout() {
                            ProviderError::Timeout(timeout_ms)
                        } else {
                            ProviderError::Transport(format!("Anthropic stream read error: {e}"))
                        }
                    })?;
                    for line in decoder.push(&bytes) {
                        process_line(&line)?;
                    }
                }
                if let Some(tail) = decoder.finish() {
                    process_line(&tail)?;
                }

                guard_native_tool_calls_finish_reason(stop_reason.as_deref(), !tool_acc.is_empty())
                    .map_err(|e| ProviderError::MalformedResponse(e.message))?;

                let mut tool_calls = Vec::with_capacity(tool_acc.len());
                for (_, item) in tool_acc {
                    let args = parse_json_object_args(&item.json, &item.name)?;
                    tool_calls.push(ProviderToolCall {
                        id: (!item.id.is_empty()).then_some(item.id),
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
                let prompt_tokens = input_tokens
                    .saturating_add(cache_read_tokens.unwrap_or(0))
                    .saturating_add(cache_creation_tokens.unwrap_or(0));
                let total_tokens = prompt_tokens.saturating_add(completion_tokens);
                let tps = if completion_tokens > 0 && duration_ms > 0.0 {
                    round_one_decimal(completion_tokens as f64 / (duration_ms / 1000.0))
                } else {
                    0.0
                };

                return Ok(ChatProviderResponse {
                    content: full_content,
                    reasoning_content: (!reasoning_content.is_empty()).then_some(reasoning_content),
                    tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                    stop_reason,
                    usage: Some(ProviderUsage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        duration_ms,
                        tokens_per_second: tps,
                        prefill_tokens_per_second: None,
                        prompt_ms: None,
                        predicted_ms: None,
                        cache_read_tokens,
                        cache_creation_tokens,
                        reasoning_tokens: None,
                    }),
                });
            }

            // Non-streaming path
            let payload = self.build_request_body(messages, tools, options, false);
            let response = self.send_with_retry(&payload, timeout_ms).await?;
            let data: Value = response.json().await.map_err(|e| {
                ProviderError::MalformedResponse(format!("Anthropic JSON parse error: {e}"))
            })?;
            let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

            let mut full_content = String::new();
            let mut reasoning_content = String::new();
            let mut tool_calls = Vec::new();

            if let Some(blocks) = data.get("content").and_then(Value::as_array) {
                for block in blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(text) = block.get("text").and_then(Value::as_str) {
                                full_content.push_str(text);
                            }
                        }
                        Some("thinking") => {
                            if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                                reasoning_content.push_str(t);
                            }
                        }
                        Some("tool_use") => {
                            let id = block
                                .get("id")
                                .and_then(Value::as_str)
                                .map(ToString::to_string);
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string();
                            let args: Map<String, Value> = block
                                .get("input")
                                .and_then(Value::as_object)
                                .cloned()
                                .unwrap_or_default();
                            tool_calls.push(ProviderToolCall {
                                id,
                                call_type: Some("function".to_string()),
                                function: ProviderToolCallFunction {
                                    name,
                                    arguments: args,
                                },
                                thought_signature: None,
                                thought_signature_snake: None,
                            });
                        }
                        _ => {}
                    }
                }
            }

            let usage = data.get("usage");
            let input_tokens = usage
                .and_then(|u| u.get("input_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cache_read_tokens = usage
                .and_then(|u| u.get("cache_read_input_tokens"))
                .and_then(Value::as_u64);
            let cache_creation_tokens = usage
                .and_then(|u| u.get("cache_creation_input_tokens"))
                .and_then(Value::as_u64);
            let prompt_tokens = input_tokens
                .saturating_add(cache_read_tokens.unwrap_or(0))
                .saturating_add(cache_creation_tokens.unwrap_or(0));
            let completion_tokens = usage
                .and_then(|u| u.get("output_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let total_tokens = prompt_tokens.saturating_add(completion_tokens);
            let tps = if completion_tokens > 0 && duration_ms > 0.0 {
                round_one_decimal(completion_tokens as f64 / (duration_ms / 1000.0))
            } else {
                0.0
            };

            Ok(ChatProviderResponse {
                content: full_content,
                reasoning_content: (!reasoning_content.is_empty()).then_some(reasoning_content),
                tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                stop_reason: data
                    .get("stop_reason")
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                usage: Some(ProviderUsage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    duration_ms,
                    tokens_per_second: tps,
                    prefill_tokens_per_second: None,
                    prompt_ms: None,
                    predicted_ms: None,
                    cache_read_tokens,
                    cache_creation_tokens,
                    reasoning_tokens: None,
                }),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ToolCall, ToolCallFunction, ToolParameterProperty, ToolParameters};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, String, String) {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.expect("read request");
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
        let first_line = header_str.lines().next().unwrap_or_default().to_string();
        (first_line, header_str, body)
    }

    fn header_value<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
        headers.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.eq_ignore_ascii_case(name).then(|| v.trim())
        })
    }

    #[tokio::test]
    async fn anthropic_formats_system_merges_tool_results_and_parses_tools_and_cache_usage() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let captured = Arc::new(Mutex::new((String::new(), Value::Null)));
        let cap_clone = Arc::clone(&captured);

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let (_, headers, body) = read_http_request(&mut sock).await;
            let parsed: Value = serde_json::from_str(&body).expect("json body");
            *cap_clone.lock().expect("lock") = (headers, parsed);

            let resp_body = json!({
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [
                    { "type": "text", "text": "Inspecting code..." },
                    { "type": "tool_use", "id": "toolu_01", "name": "view_file", "input": { "path": "src/main.ts" } }
                ],
                "stop_reason": "tool_use",
                "usage": {
                    "input_tokens": 200,
                    "cache_read_input_tokens": 40,
                    "cache_creation_input_tokens": 10,
                    "output_tokens": 42
                }
            })
            .to_string();
            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            sock.write_all(http_resp.as_bytes()).await.expect("write");
        });

        let provider = AnthropicProvider::new(
            "claude-sonnet-5.5",
            Some("sk-ant-test".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            200_000,
        );

        let messages = vec![
            ChatMessage {
                role: MessageRole::System,
                content: "You are Claude Code developer agent.".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::User,
                content: "Fix the failing test".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::Assistant,
                content: "Checking...".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![ToolCall {
                    id: Some("call_1".to_string()),
                    call_type: Some("function".to_string()),
                    function: ToolCallFunction {
                        name: "run_command".to_string(),
                        arguments: ToolCallArguments::Value(json!({ "command": "npm test" })),
                    },
                }]),
            },
            ChatMessage {
                role: MessageRole::Tool,
                content: "FAIL test.ts".to_string(),
                images: None,
                name: None,
                tool_call_id: Some("call_1".to_string()),
                tool_calls: None,
            },
        ];

        let mut props = BTreeMap::new();
        props.insert(
            "path".to_string(),
            ToolParameterProperty {
                param_type: "string".to_string(),
                description: Some("File path".to_string()),
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        let tools = vec![ToolDefinitionSchema {
            name: "view_file".to_string(),
            description: "View file content".to_string(),
            parameters: ToolParameters {
                schema_type: "object".to_string(),
                properties: props,
                required: Some(vec!["path".to_string()]),
            },
        }];

        let response = provider
            .chat(&messages, &tools, None, None)
            .await
            .expect("chat ok");
        server.await.expect("server");

        let (headers, body) = captured.lock().expect("lock").clone();
        assert_eq!(header_value(&headers, "x-api-key"), Some("sk-ant-test"));
        assert_eq!(
            header_value(&headers, "anthropic-version"),
            Some("2023-06-01")
        );
        assert_eq!(
            header_value(&headers, "anthropic-beta"),
            Some("prompt-caching-2024-07-31")
        );
        assert_eq!(
            body["system"],
            json!([{
                "type": "text",
                "text": "You are Claude Code developer agent.",
                "cache_control": { "type": "ephemeral" }
            }])
        );
        assert_eq!(body["tools"][0]["name"], "view_file");
        assert_eq!(
            body["tools"][0]["input_schema"]["required"],
            json!(["path"])
        );
        let last_msg = body["messages"]
            .as_array()
            .expect("messages")
            .last()
            .expect("last");
        assert_eq!(last_msg["role"], "user");
        assert_eq!(last_msg["content"][0]["type"], "tool_result");
        assert_eq!(last_msg["content"][0]["tool_use_id"], "call_1");

        assert_eq!(response.content, "Inspecting code...");
        let tcs = response.tool_calls.expect("tool calls");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].id.as_deref(), Some("toolu_01"));
        assert_eq!(tcs[0].function.name, "view_file");
        assert_eq!(tcs[0].function.arguments["path"], "src/main.ts");
        let usage = response.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 250);
        assert_eq!(usage.cache_read_tokens, Some(40));
        assert_eq!(usage.cache_creation_tokens, Some(10));
        assert_eq!(usage.completion_tokens, 42);
        assert_eq!(usage.total_tokens, 292);
    }

    #[tokio::test]
    async fn anthropic_streams_sse_text_thinking_and_tool_json_assembly() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let _ = read_http_request(&mut sock).await;

            let events = [
                json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_999",
                        "usage": { "input_tokens": 150, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 10, "output_tokens": 1 }
                    }
                }),
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": { "type": "thinking_delta", "thinking": "Plan step. " }
                }),
                json!({
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": { "type": "text", "text": "" }
                }),
                json!({
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": { "type": "text_delta", "text": "Reading directory..." }
                }),
                json!({
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": { "type": "tool_use", "id": "toolu_abc", "name": "list_dir", "input": {} }
                }),
                json!({
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": { "type": "input_json_delta", "partial_json": "{\"path\":\".\"" }
                }),
                json!({
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": { "type": "input_json_delta", "partial_json": "}" }
                }),
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": "tool_use" },
                    "usage": { "output_tokens": 35 }
                }),
                json!({ "type": "message_stop" }),
            ];
            let mut body = String::new();
            for ev in events {
                body.push_str(&format!("data: {ev}\n\n"));
            }
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });

        let provider = AnthropicProvider::new(
            "claude-sonnet-5.5",
            Some("sk-ant-test".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            200_000,
        );
        let streamed = Arc::new(Mutex::new(String::new()));
        let streamed_clone = Arc::clone(&streamed);
        let reasoned = Arc::new(Mutex::new(String::new()));
        let reasoned_clone = Arc::clone(&reasoned);

        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "What files are here?".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let opts = ChatOptions {
            on_reasoning: Some(Arc::new(move |r| {
                reasoned_clone.lock().expect("lock").push_str(r);
            })),
            ..Default::default()
        };

        let response = provider
            .chat(
                &msgs,
                &[],
                Some(Arc::new(move |t| {
                    streamed_clone.lock().expect("lock").push_str(t);
                })),
                Some(&opts),
            )
            .await
            .expect("stream ok");
        server.await.expect("server");

        assert_eq!(*streamed.lock().expect("lock"), "Reading directory...");
        assert_eq!(*reasoned.lock().expect("lock"), "Plan step. ");
        assert_eq!(response.content, "Reading directory...");
        assert_eq!(response.reasoning_content.as_deref(), Some("Plan step. "));
        let tcs = response.tool_calls.expect("tool calls");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].id.as_deref(), Some("toolu_abc"));
        assert_eq!(tcs[0].function.name, "list_dir");
        assert_eq!(tcs[0].function.arguments["path"], ".");
        let usage = response.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 180);
        assert_eq!(usage.cache_read_tokens, Some(20));
        assert_eq!(usage.cache_creation_tokens, Some(10));
        assert_eq!(usage.completion_tokens, 35);
        assert_eq!(usage.total_tokens, 215);
    }

    #[tokio::test]
    async fn anthropic_honors_thinking_config_and_expands_max_tokens() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
        let bodies_clone = Arc::clone(&bodies);

        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let (_, _, body) = read_http_request(&mut sock).await;
                bodies_clone
                    .lock()
                    .expect("lock")
                    .push(serde_json::from_str(&body).expect("json"));
                let resp_body = json!({
                    "content": [{ "type": "text", "text": "ok" }],
                    "usage": { "input_tokens": 5, "output_tokens": 2 },
                    "stop_reason": "end_turn"
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                sock.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let provider = AnthropicProvider::new(
            "claude-sonnet-5.5",
            Some("key".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            200_000,
        );
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "hi".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        provider
            .chat(
                &msgs,
                &[],
                None,
                Some(&ChatOptions {
                    thinking: Some(ThinkingOption::Config {
                        kind: Some("disabled".to_string()),
                        budget_tokens: Some(0),
                        effort: Some("none".to_string()),
                    }),
                    ..Default::default()
                }),
            )
            .await
            .expect("disabled ok");
        provider
            .chat(
                &msgs,
                &[],
                None,
                Some(&ChatOptions {
                    max_tokens: Some(2048),
                    thinking: Some(ThinkingOption::Config {
                        kind: Some("enabled".to_string()),
                        budget_tokens: Some(4096),
                        effort: Some("high".to_string()),
                    }),
                    ..Default::default()
                }),
            )
            .await
            .expect("enabled ok");
        server.await.expect("server");

        let captured = bodies.lock().expect("lock");
        assert_eq!(captured[0]["thinking"], json!({ "type": "disabled" }));
        assert!(captured[0].get("temperature").is_some());
        assert_eq!(
            captured[1]["thinking"],
            json!({ "type": "enabled", "budget_tokens": 4096 })
        );
        assert!(captured[1]["max_tokens"].as_u64().expect("max_tokens") > 4096);
        assert!(
            captured[1].get("temperature").is_none(),
            "temperature must be omitted when thinking is enabled"
        );
    }

    #[test]
    fn anthropic_thinking_enabled_omits_temperature_and_bumps_max_tokens() {
        let provider = AnthropicProvider::new(
            "claude-sonnet-5.5",
            Some("sk-ant-test".to_string()),
            Some("http://127.0.0.1:9999".to_string()),
            200_000,
        );
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "solve this carefully".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];

        // ThinkingOption::Enabled(true) with max_tokens <= 2048 and explicit temperature
        let body_bool = provider.build_request_body(
            &msgs,
            &[],
            Some(&ChatOptions {
                max_tokens: Some(1024),
                temperature: Some(0.5),
                thinking: Some(ThinkingOption::Enabled(true)),
                ..Default::default()
            }),
            false,
        );
        assert_eq!(
            body_bool["thinking"],
            json!({ "type": "enabled", "budget_tokens": 2048 })
        );
        assert!(
            body_bool["max_tokens"].as_u64().expect("max_tokens") > 2048,
            "max_tokens must exceed budget_tokens (2048), got {}",
            body_bool["max_tokens"]
        );
        assert!(
            body_bool.get("temperature").is_none(),
            "temperature must be omitted for ThinkingOption::Enabled(true)"
        );

        // ThinkingOption::Enabled(true) at exact boundary max_tokens == 2048
        let body_boundary = provider.build_request_body(
            &msgs,
            &[],
            Some(&ChatOptions {
                max_tokens: Some(2048),
                thinking: Some(ThinkingOption::Enabled(true)),
                ..Default::default()
            }),
            false,
        );
        assert!(body_boundary["max_tokens"].as_u64().expect("max_tokens") > 2048);
        assert!(body_boundary.get("temperature").is_none());

        // ThinkingOption::Enabled(true) with large max_tokens keeps it unchanged
        let body_large = provider.build_request_body(
            &msgs,
            &[],
            Some(&ChatOptions {
                max_tokens: Some(16_384),
                thinking: Some(ThinkingOption::Enabled(true)),
                ..Default::default()
            }),
            false,
        );
        assert_eq!(body_large["max_tokens"], json!(16_384));
        assert!(body_large.get("temperature").is_none());

        // ThinkingOption::Config with kind="enabled" and default temperature also omits temperature
        let body_cfg = provider.build_request_body(
            &msgs,
            &[],
            Some(&ChatOptions {
                max_tokens: Some(512),
                thinking: Some(ThinkingOption::Config {
                    kind: Some("enabled".to_string()),
                    budget_tokens: None,
                    effort: None,
                }),
                ..Default::default()
            }),
            false,
        );
        assert_eq!(
            body_cfg["thinking"],
            json!({ "type": "enabled", "budget_tokens": 2048 })
        );
        assert!(body_cfg["max_tokens"].as_u64().expect("max_tokens") > 2048);
        assert!(body_cfg.get("temperature").is_none());

        // ThinkingOption::Enabled(false) keeps temperature
        let body_disabled = provider.build_request_body(
            &msgs,
            &[],
            Some(&ChatOptions {
                max_tokens: Some(1024),
                thinking: Some(ThinkingOption::Enabled(false)),
                ..Default::default()
            }),
            false,
        );
        assert_eq!(body_disabled["thinking"], json!({ "type": "disabled" }));
        assert_eq!(body_disabled["max_tokens"], json!(1024));
        assert_eq!(body_disabled["temperature"], json!(0.2));
    }

    #[tokio::test]
    async fn anthropic_retries_transient_429_and_succeeds() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let hits = Arc::new(Mutex::new(0usize));
        let hits_clone = Arc::clone(&hits);

        let server = tokio::spawn(async move {
            for attempt in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let _ = read_http_request(&mut sock).await;
                *hits_clone.lock().expect("lock") += 1;
                if attempt == 0 {
                    let msg = r#"{"error":{"message":"rate limited"}}"#;
                    let resp = format!(
                        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        msg.len(),
                        msg
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write 429");
                } else {
                    let msg = r#"{"content":[{"type":"text","text":"recovered"}],"usage":{"input_tokens":3,"output_tokens":1},"stop_reason":"end_turn"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        msg.len(),
                        msg
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write 200");
                }
            }
        });

        let provider = AnthropicProvider::new(
            "claude-sonnet-5.5",
            Some("sk-ant-retry".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            200_000,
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
        let res = provider
            .chat(&msgs, &[], None, None)
            .await
            .expect("retry ok");
        server.await.expect("server");

        assert_eq!(*hits.lock().expect("lock"), 2);
        assert_eq!(res.content, "recovered");
    }

    #[tokio::test]
    async fn anthropic_fails_fast_without_api_key() {
        let provider = AnthropicProvider::new(
            "claude-sonnet-5.5",
            Some(String::new()),
            Some("http://127.0.0.1:9999".to_string()),
            200_000,
        );
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "hello".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let err = provider
            .chat(&msgs, &[], None, None)
            .await
            .expect_err("must fail without key");
        assert!(err.to_string().contains("Anthropic API key is required"));
    }

    #[tokio::test]
    async fn anthropic_stream_rejects_max_tokens_truncated_tool_use() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let _ = read_http_request(&mut sock).await;
            let body = concat!(
                "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"edit_file\"}}\n\n",
                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"a.rs\\\"\"}}\n\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":10}}\n\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });

        let provider = AnthropicProvider::new(
            "claude-sonnet-5.5",
            Some("sk-ant-test".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            200_000,
        );
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "edit".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let cb: TokenCallback = Arc::new(|_| {});
        let err = provider
            .chat(&msgs, &[], Some(cb), None)
            .await
            .expect_err("truncated max_tokens tool_use must fail");
        assert!(
            err.to_string().contains("finish_reason=length"),
            "got: {err}"
        );
        server.await.expect("server");
    }
}

//! Google Gemini Generative Language API provider (`FP-S37`).
//!
//! Faithful port of `src/providers/gemini.ts` with SSE streaming,
//! `functionCall`/`functionResponse`, `thoughtSignature` preservation,
//! thought/reasoning streaming, `usageMetadata` (including
//! `cachedContentTokenCount` and `thoughtsTokenCount`), and 503 sister-model fallback.

use crate::providers::openai_compatible::{round_one_decimal, SseLineDecoder};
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
use std::collections::HashSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const DEFAULT_MODEL: &str = "gemini-3.6-flash";
const DEFAULT_API_BASE: &str = "https://generativelanguage.googleapis.com";
const DEFAULT_NUM_CTX: u32 = 1_048_576;
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 8_192;
const DEFAULT_NON_STREAM_TIMEOUT_MS: u64 = 120_000;
const DEFAULT_STREAM_TIMEOUT_MS: u64 = 300_000;

fn normalize_gemini_model(model: &str) -> String {
    let clean = model.strip_prefix("models/").unwrap_or(model);
    if clean == "gemini-flash" {
        DEFAULT_MODEL.to_string()
    } else {
        clean.to_string()
    }
}

fn fallback_candidates_for(model: &str) -> &'static [&'static str] {
    match model {
        "gemini-3.8-flash" | "gemini-3.7-flash" => &[
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3-flash-preview",
        ],
        "gemini-3.6-flash" => &["gemini-3.5-flash", "gemini-3-flash-preview"],
        "gemini-3.5-flash" => &["gemini-3.6-flash", "gemini-3-flash-preview"],
        "gemini-3.1-pro-preview" => &["gemini-3.6-flash", "gemini-3.5-flash"],
        _ => &["gemini-3.6-flash", "gemini-3.5-flash"],
    }
}

/// Google Gemini API client implementing [`LlmProvider`].
pub struct GeminiProvider {
    model: String,
    active_model: Mutex<String>,
    api_key: String,
    api_base: String,
    num_ctx: u32,
    client: reqwest::Client,
}

impl Default for GeminiProvider {
    fn default() -> Self {
        Self::new(DEFAULT_MODEL, None, None, DEFAULT_NUM_CTX)
    }
}

impl GeminiProvider {
    /// Creates a new Gemini provider with optional explicit credentials and endpoint.
    pub fn new(
        model: impl Into<String>,
        api_key: Option<String>,
        api_base: Option<String>,
        num_ctx: u32,
    ) -> Self {
        let normalized = normalize_gemini_model(&model.into());
        let resolved_key = api_key
            .or_else(|| std::env::var("GEMINI_API_KEY").ok())
            .or_else(|| std::env::var("GOOGLE_API_KEY").ok())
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
            active_model: Mutex::new(normalized.clone()),
            model: normalized,
            api_key: resolved_key,
            api_base: resolved_base,
            num_ctx,
            client,
        }
    }

    /// Returns the active model after any 503 sister-model fallback.
    pub fn active_model(&self) -> String {
        self.active_model
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| self.model.clone())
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
    ) -> Value {
        let mut system_parts: Vec<String> = Vec::new();
        let mut contents: Vec<Value> = Vec::new();

        for msg in messages {
            match msg.role {
                MessageRole::System => {
                    if !msg.content.is_empty() {
                        system_parts.push(redact_secrets(&msg.content));
                    }
                }
                MessageRole::User => {
                    let part = json!({ "text": redact_secrets(&msg.content) });
                    if let Some(last) = contents.last_mut() {
                        if last.get("role").and_then(Value::as_str) == Some("user") {
                            if let Some(parts) = last.get_mut("parts").and_then(Value::as_array_mut)
                            {
                                parts.push(part);
                            }
                            continue;
                        }
                    }
                    contents.push(json!({ "role": "user", "parts": [part] }));
                }
                MessageRole::Assistant => {
                    let mut parts: Vec<Value> = Vec::new();
                    if !msg.content.is_empty() {
                        parts.push(json!({ "text": redact_secrets(&msg.content) }));
                    }
                    if let Some(tool_calls) = &msg.tool_calls {
                        for tc in tool_calls {
                            let args_val = match &tc.function.arguments {
                                ToolCallArguments::String(raw) => {
                                    serde_json::from_str::<Value>(raw)
                                        .ok()
                                        .filter(Value::is_object)
                                        .unwrap_or_else(|| json!({}))
                                }
                                ToolCallArguments::Value(v) => {
                                    if v.is_object() {
                                        v.clone()
                                    } else {
                                        json!({})
                                    }
                                }
                            };
                            parts.push(json!({
                                "functionCall": {
                                    "name": tc.function.name,
                                    "args": redact_value(&args_val, None),
                                },
                                "thoughtSignature": "skip_thought_signature_validator",
                            }));
                        }
                    }
                    if parts.is_empty() {
                        parts.push(json!({ "text": "" }));
                    }

                    if let Some(last) = contents.last_mut() {
                        if last.get("role").and_then(Value::as_str) == Some("model") {
                            if let Some(existing) =
                                last.get_mut("parts").and_then(Value::as_array_mut)
                            {
                                existing.extend(parts);
                            }
                            continue;
                        }
                    }
                    contents.push(json!({ "role": "model", "parts": parts }));
                }
                MessageRole::Tool => {
                    let clean_content = redact_secrets(&msg.content);
                    let response_obj = match serde_json::from_str::<Value>(&clean_content) {
                        Ok(Value::Object(map)) => Value::Object(map),
                        Ok(other) => json!({ "result": other }),
                        Err(_) => json!({ "result": clean_content }),
                    };
                    let part = json!({
                        "functionResponse": {
                            "name": msg.name.as_deref().unwrap_or("tool"),
                            "response": response_obj,
                        }
                    });
                    if let Some(last) = contents.last_mut() {
                        if last.get("role").and_then(Value::as_str) == Some("user") {
                            if let Some(parts) = last.get_mut("parts").and_then(Value::as_array_mut)
                            {
                                parts.push(part);
                            }
                            continue;
                        }
                    }
                    contents.push(json!({ "role": "user", "parts": [part] }));
                }
            }
        }

        let mut gen_config = json!({
            "temperature": options.and_then(|o| o.temperature).unwrap_or(0.2),
            "maxOutputTokens": options.and_then(|o| o.max_tokens).unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
        });

        if let Some(thinking) = options.and_then(|o| o.thinking.as_ref()) {
            match thinking {
                ThinkingOption::Enabled(false) => {
                    gen_config["thinkingConfig"] = json!({ "thinkingBudget": 0 });
                }
                ThinkingOption::Enabled(true) => {
                    gen_config["thinkingConfig"] = json!({ "thinkingBudget": -1 });
                }
                ThinkingOption::Config {
                    kind,
                    budget_tokens,
                    ..
                } => {
                    if kind.as_deref() == Some("disabled") || *budget_tokens == Some(0) {
                        gen_config["thinkingConfig"] = json!({ "thinkingBudget": 0 });
                    } else if kind.as_deref() == Some("enabled") {
                        let budget = budget_tokens
                            .filter(|&b| b > 0)
                            .map(i64::from)
                            .unwrap_or(-1);
                        gen_config["thinkingConfig"] = json!({ "thinkingBudget": budget });
                    }
                }
            }
        }

        let mut body = json!({
            "contents": contents,
            "generationConfig": gen_config,
        });

        if !system_parts.is_empty() {
            body["systemInstruction"] = json!({
                "parts": [{ "text": system_parts.join("\n\n") }]
            });
        }

        if !tools.is_empty() {
            let declarations: Vec<Value> = tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "parameters": {
                            "type": "OBJECT",
                            "properties": t.parameters.properties,
                            "required": t.parameters.required.clone().unwrap_or_default(),
                        }
                    })
                })
                .collect();
            body["tools"] = json!([{ "functionDeclarations": declarations }]);

            match options.and_then(|o| o.tool_choice) {
                Some(ToolChoice::None) => {
                    body["toolConfig"] = json!({ "functionCallingConfig": { "mode": "NONE" } });
                }
                Some(ToolChoice::Required) => {
                    body["toolConfig"] = json!({ "functionCallingConfig": { "mode": "ANY" } });
                }
                Some(ToolChoice::Auto) => {
                    body["toolConfig"] = json!({ "functionCallingConfig": { "mode": "AUTO" } });
                }
                None => {}
            }
        }

        body
    }

    fn build_endpoint(
        &self,
        candidate_model: &str,
        stream: bool,
    ) -> Result<url::Url, ProviderError> {
        let action = if stream {
            "streamGenerateContent"
        } else {
            "generateContent"
        };
        let raw = format!("{}/v1beta/models/{candidate_model}:{action}", self.api_base);
        let mut parsed = url::Url::parse(&raw)
            .map_err(|e| ProviderError::Request(format!("invalid Gemini URL '{raw}': {e}")))?;
        {
            let mut query = parsed.query_pairs_mut();
            query.append_pair("key", &self.api_key);
            if stream {
                query.append_pair("alt", "sse");
            }
        }
        Ok(parsed)
    }

    async fn execute_with_fallback(
        &self,
        body: &Value,
        stream: bool,
        timeout_ms: u64,
    ) -> Result<(reqwest::Response, String), ProviderError> {
        let starting = self.active_model();
        let mut unique_models = Vec::new();
        let mut seen = HashSet::new();
        for candidate in std::iter::once(starting.as_str())
            .chain(fallback_candidates_for(&starting).iter().copied())
        {
            if seen.insert(candidate.to_string()) {
                unique_models.push(candidate.to_string());
            }
        }

        let timeout = Duration::from_millis(timeout_ms);
        let mut last_error: Option<ProviderError> = None;

        for (i, candidate) in unique_models.iter().enumerate() {
            let endpoint = self.build_endpoint(candidate, stream)?;
            match self
                .client
                .post(endpoint)
                .header("Content-Type", "application/json")
                .timeout(timeout)
                .json(body)
                .send()
                .await
            {
                Ok(res) => {
                    let status = res.status();
                    if status.as_u16() == 503 {
                        let err_text = res.text().await.unwrap_or_default();
                        if let Some(next_model) = unique_models.get(i + 1) {
                            if let Ok(mut guard) = self.active_model.lock() {
                                *guard = next_model.clone();
                            }
                            continue;
                        }
                        return Err(ProviderError::Request(format!(
                            "Gemini API error (503): {err_text}"
                        )));
                    }
                    if !status.is_success() {
                        let err_text = res.text().await.unwrap_or_default();
                        return Err(ProviderError::Request(format!(
                            "Gemini API error ({}): {err_text}",
                            status.as_u16()
                        )));
                    }
                    if let Ok(mut guard) = self.active_model.lock() {
                        *guard = candidate.clone();
                    }
                    return Ok((res, candidate.clone()));
                }
                Err(err) => {
                    if err.is_timeout() {
                        last_error = Some(ProviderError::Timeout(timeout_ms));
                    } else {
                        last_error = Some(ProviderError::Transport(format!(
                            "Gemini request failed: {err}"
                        )));
                    }
                    if let Some(next_model) = unique_models.get(i + 1) {
                        if let Ok(mut guard) = self.active_model.lock() {
                            *guard = next_model.clone();
                        }
                        continue;
                    }
                }
            }
        }

        Err(last_error.unwrap_or_else(|| {
            ProviderError::Transport(
                "Failed to connect to Gemini API after trying candidate models".to_string(),
            )
        }))
    }

    fn fallback_models(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for m in [
            self.model.as_str(),
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
        ] {
            if seen.insert(m.to_string()) {
                out.push(m.to_string());
            }
        }
        out
    }
}

fn parse_gemini_parts(
    parts: &[Value],
    full_content: &mut String,
    reasoning_content: &mut String,
    tool_calls: &mut Vec<ProviderToolCall>,
    on_token: Option<&TokenCallback>,
    on_reasoning: Option<&crate::providers::types::ReasoningCallback>,
) {
    for part in parts {
        let is_thought = part
            .get("thought")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if is_thought {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                reasoning_content.push_str(text);
                if let Some(cb) = on_reasoning {
                    cb(text);
                }
            }
            continue;
        }
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            full_content.push_str(text);
            if let Some(cb) = on_token {
                cb(text);
            }
        }
        if let Some(fc) = part.get("functionCall") {
            let name = fc
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let args: Map<String, Value> = fc
                .get("args")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let sig_camel = part
                .get("thoughtSignature")
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let sig_snake = part
                .get("thought_signature")
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let thought_signature = sig_camel.or_else(|| sig_snake.clone());
            tool_calls.push(ProviderToolCall {
                id: None,
                call_type: Some("function".to_string()),
                function: ProviderToolCallFunction {
                    name,
                    arguments: args,
                },
                thought_signature,
                thought_signature_snake: sig_snake,
            });
        }
    }
}

impl LlmProvider for GeminiProvider {
    fn get_model(&self) -> &str {
        &self.model
    }

    fn set_model(&mut self, model: String) {
        let normalized = normalize_gemini_model(&model);
        self.model = normalized.clone();
        if let Ok(mut guard) = self.active_model.lock() {
            *guard = normalized;
        }
    }

    fn is_healthy(&self) -> ProviderFuture<'_, bool> {
        Box::pin(async move {
            if self.api_key.is_empty() {
                return Ok(false);
            }
            let Ok(mut url) = url::Url::parse(&format!("{}/v1beta/models", self.api_base)) else {
                return Ok(false);
            };
            url.query_pairs_mut().append_pair("key", &self.api_key);
            let res = self
                .client
                .get(url)
                .timeout(Duration::from_millis(4000))
                .send()
                .await;
            Ok(res.is_ok_and(|r| r.status().is_success()))
        })
    }

    fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
        Box::pin(async move {
            let fallback = self.fallback_models();
            if self.api_key.is_empty() {
                return Ok(fallback);
            }
            let Ok(mut url) = url::Url::parse(&format!("{}/v1beta/models", self.api_base)) else {
                return Ok(fallback);
            };
            url.query_pairs_mut().append_pair("key", &self.api_key);
            let Ok(res) = self
                .client
                .get(url)
                .timeout(Duration::from_millis(4000))
                .send()
                .await
            else {
                return Ok(fallback);
            };
            if !res.status().is_success() {
                return Ok(fallback);
            }
            let Ok(data) = res.json::<Value>().await else {
                return Ok(fallback);
            };
            let mut models = Vec::new();
            let mut seen = HashSet::new();
            if seen.insert(self.model.clone()) {
                models.push(self.model.clone());
            }
            let mut found_any = false;
            if let Some(items) = data.get("models").and_then(Value::as_array) {
                for item in items {
                    if let Some(raw_name) = item.get("name").and_then(Value::as_str) {
                        let name = raw_name.strip_prefix("models/").unwrap_or(raw_name);
                        if name.to_ascii_lowercase().contains("gemini") {
                            found_any = true;
                            if seen.insert(name.to_string()) {
                                models.push(name.to_string());
                            }
                        }
                    }
                }
            }
            if found_any {
                Ok(models)
            } else {
                Ok(fallback)
            }
        })
    }

    fn get_capabilities(&self) -> Option<ModelCapabilities> {
        Some(ModelCapabilities {
            supports_tool_calling: true,
            supports_streaming: true,
            supports_structured_output: true,
            supports_thinking: self.model.contains("3.8") || self.model.contains("thinking"),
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
                    "Gemini API key is required. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment, or pass --api-key."
                        .to_string(),
                ));
            }

            let start = Instant::now();
            let request_body = self.build_request_body(messages, tools, options);
            let on_reasoning = options.and_then(|o| o.on_reasoning.as_ref());

            if let Some(callback) = on_token {
                let timeout_ms = options
                    .and_then(|o| o.timeout_ms)
                    .unwrap_or(DEFAULT_STREAM_TIMEOUT_MS);
                let (response, _) = self
                    .execute_with_fallback(&request_body, true, timeout_ms)
                    .await?;

                let mut stream = response.bytes_stream();
                let mut decoder = SseLineDecoder::new();
                let mut full_content = String::new();
                let mut reasoning_content = String::new();
                let mut tool_calls = Vec::new();
                let mut stop_reason: Option<String> = None;
                let mut prompt_tokens: u64 = 0;
                let mut completion_tokens: u64 = 0;
                let mut total_tokens: u64 = 0;
                let mut cache_read_tokens: Option<u64> = None;
                let mut reasoning_tokens: Option<u64> = None;

                let mut handle_line = |line: &str| -> Result<(), ProviderError> {
                    let trimmed = line.trim();
                    let Some(rest) = trimmed.strip_prefix("data:") else {
                        return Ok(());
                    };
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
                            .unwrap_or("Unknown Gemini stream error");
                        return Err(ProviderError::Request(format!(
                            "Gemini API stream error: {msg}"
                        )));
                    }
                    if let Some(usage) = chunk.get("usageMetadata") {
                        if let Some(v) = usage.get("promptTokenCount").and_then(Value::as_u64) {
                            prompt_tokens = v;
                        }
                        if let Some(v) = usage.get("candidatesTokenCount").and_then(Value::as_u64) {
                            completion_tokens = v;
                        }
                        if let Some(v) = usage.get("totalTokenCount").and_then(Value::as_u64) {
                            total_tokens = v;
                        }
                        if let Some(v) =
                            usage.get("cachedContentTokenCount").and_then(Value::as_u64)
                        {
                            cache_read_tokens = Some(v);
                        }
                        if let Some(v) = usage.get("thoughtsTokenCount").and_then(Value::as_u64) {
                            reasoning_tokens = Some(v);
                        }
                    }
                    if let Some(candidate) = chunk
                        .get("candidates")
                        .and_then(Value::as_array)
                        .and_then(|c| c.first())
                    {
                        if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str)
                        {
                            stop_reason = Some(reason.to_string());
                        }
                        if let Some(parts) = candidate
                            .get("content")
                            .and_then(|c| c.get("parts"))
                            .and_then(Value::as_array)
                        {
                            parse_gemini_parts(
                                parts,
                                &mut full_content,
                                &mut reasoning_content,
                                &mut tool_calls,
                                Some(&callback),
                                on_reasoning,
                            );
                        }
                    }
                    Ok(())
                };

                while let Some(chunk_res) = stream.next().await {
                    let bytes = chunk_res.map_err(|e| {
                        if e.is_timeout() {
                            ProviderError::Timeout(timeout_ms)
                        } else {
                            ProviderError::Transport(format!("Gemini stream read error: {e}"))
                        }
                    })?;
                    for line in decoder.push(&bytes) {
                        handle_line(&line)?;
                    }
                }
                if let Some(tail) = decoder.finish() {
                    handle_line(&tail)?;
                }

                guard_native_tool_calls_finish_reason(
                    stop_reason.as_deref(),
                    !tool_calls.is_empty(),
                )
                .map_err(|e| ProviderError::MalformedResponse(e.message))?;

                let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
                let final_total = if total_tokens > 0 {
                    total_tokens
                } else {
                    prompt_tokens.saturating_add(completion_tokens)
                };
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
                        total_tokens: final_total,
                        duration_ms,
                        tokens_per_second: tps,
                        prefill_tokens_per_second: None,
                        prompt_ms: None,
                        predicted_ms: None,
                        cache_read_tokens,
                        cache_creation_tokens: None,
                        reasoning_tokens,
                    }),
                });
            }

            // Non-streaming path
            let timeout_ms = options
                .and_then(|o| o.timeout_ms)
                .unwrap_or(DEFAULT_NON_STREAM_TIMEOUT_MS);
            let (response, _) = self
                .execute_with_fallback(&request_body, false, timeout_ms)
                .await?;
            let data: Value = response.json().await.map_err(|e| {
                ProviderError::MalformedResponse(format!("Gemini JSON parse error: {e}"))
            })?;
            let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

            let candidate = data
                .get("candidates")
                .and_then(Value::as_array)
                .and_then(|c| c.first());
            let mut full_content = String::new();
            let mut reasoning_content = String::new();
            let mut tool_calls = Vec::new();
            if let Some(parts) = candidate
                .and_then(|c| c.get("content"))
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                parse_gemini_parts(
                    parts,
                    &mut full_content,
                    &mut reasoning_content,
                    &mut tool_calls,
                    None,
                    on_reasoning,
                );
            }

            let usage = data.get("usageMetadata");
            let prompt_tokens = usage
                .and_then(|u| u.get("promptTokenCount"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let completion_tokens = usage
                .and_then(|u| u.get("candidatesTokenCount"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let total_tokens = usage
                .and_then(|u| u.get("totalTokenCount"))
                .and_then(Value::as_u64)
                .unwrap_or_else(|| prompt_tokens.saturating_add(completion_tokens));
            let cache_read_tokens = usage
                .and_then(|u| u.get("cachedContentTokenCount"))
                .and_then(Value::as_u64);
            let reasoning_tokens = usage
                .and_then(|u| u.get("thoughtsTokenCount"))
                .and_then(Value::as_u64);
            let tps = if completion_tokens > 0 && duration_ms > 0.0 {
                round_one_decimal(completion_tokens as f64 / (duration_ms / 1000.0))
            } else {
                0.0
            };

            Ok(ChatProviderResponse {
                content: full_content,
                reasoning_content: (!reasoning_content.is_empty()).then_some(reasoning_content),
                tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                stop_reason: candidate
                    .and_then(|c| c.get("finishReason"))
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
                    cache_creation_tokens: None,
                    reasoning_tokens,
                }),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ToolCall, ToolCallFunction, ToolParameterProperty, ToolParameters};
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn read_request(stream: &mut tokio::net::TcpStream) -> (String, String) {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.expect("read");
            if n == 0 {
                return (String::new(), String::new());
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
        (req_line, body)
    }

    #[tokio::test]
    async fn gemini_formats_system_contents_tools_and_cached_tokens() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let captured = Arc::new(Mutex::new((String::new(), Value::Null)));
        let cap_clone = Arc::clone(&captured);

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let (req_line, body) = read_request(&mut sock).await;
            *cap_clone.lock().expect("lock") =
                (req_line, serde_json::from_str(&body).expect("json"));

            let resp_body = json!({
                "candidates": [{
                    "content": {
                        "parts": [
                            { "text": "I will inspect the file." },
                            { "functionCall": { "name": "view_file", "args": { "path": "index.ts" } }, "thoughtSignature": "sig_123" }
                        ],
                        "role": "model"
                    },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "candidatesTokenCount": 45,
                    "totalTokenCount": 165,
                    "cachedContentTokenCount": 60,
                    "thoughtsTokenCount": 15
                }
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });

        let provider = GeminiProvider::new(
            "gemini-3.8-flash",
            Some("test-key".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            1_048_576,
        );
        let messages = vec![
            ChatMessage {
                role: MessageRole::System,
                content: "You are an autonomous AI software engineer.".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::User,
                content: "Fix the bug in index.ts".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::Assistant,
                content: "Reading the file...".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![ToolCall {
                    id: None,
                    call_type: None,
                    function: ToolCallFunction {
                        name: "view_file".to_string(),
                        arguments: ToolCallArguments::Value(json!({ "path": "index.ts" })),
                    },
                }]),
            },
            ChatMessage {
                role: MessageRole::Tool,
                content: "const a = 1;".to_string(),
                images: None,
                name: Some("view_file".to_string()),
                tool_call_id: None,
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

        let (req_line, body) = captured.lock().expect("lock").clone();
        assert!(req_line.contains("key=test-key"));
        assert_eq!(
            body["systemInstruction"]["parts"][0]["text"],
            "You are an autonomous AI software engineer."
        );
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["name"],
            "view_file"
        );
        assert_eq!(response.content, "I will inspect the file.");
        let tcs = response.tool_calls.expect("tool calls");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name, "view_file");
        assert_eq!(tcs[0].function.arguments["path"], "index.ts");
        assert_eq!(tcs[0].thought_signature.as_deref(), Some("sig_123"));
        let usage = response.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 120);
        assert_eq!(usage.completion_tokens, 45);
        assert_eq!(usage.total_tokens, 165);
        assert_eq!(usage.cache_read_tokens, Some(60));
        assert_eq!(usage.reasoning_tokens, Some(15));
    }

    #[tokio::test]
    async fn gemini_streams_sse_thoughts_tokens_and_cached_metadata() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let _ = read_request(&mut sock).await;
            let body = format!(
                "data: {}\n\ndata: {}\n\ndata: {}\n\n",
                json!({ "candidates": [{ "content": { "parts": [{ "thought": true, "text": "Thinking... " }] } }] }),
                json!({ "candidates": [{ "content": { "parts": [{ "text": "Step 1: " }] } }] }),
                json!({
                    "candidates": [{
                        "content": { "parts": [{ "text": "Running test now." }] },
                        "finishReason": "STOP"
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 50,
                        "candidatesTokenCount": 20,
                        "totalTokenCount": 70,
                        "cachedContentTokenCount": 30
                    }
                })
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });

        let provider = GeminiProvider::new(
            "gemini-3.6-flash",
            Some("test-key".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            1_048_576,
        );
        let streamed = Arc::new(Mutex::new(String::new()));
        let streamed_clone = Arc::clone(&streamed);
        let reasoned = Arc::new(Mutex::new(String::new()));
        let reasoned_clone = Arc::clone(&reasoned);

        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "Run test".to_string(),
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

        assert_eq!(*streamed.lock().expect("lock"), "Step 1: Running test now.");
        assert_eq!(*reasoned.lock().expect("lock"), "Thinking... ");
        assert_eq!(response.content, "Step 1: Running test now.");
        assert_eq!(response.reasoning_content.as_deref(), Some("Thinking... "));
        let usage = response.usage.expect("usage");
        assert_eq!(usage.total_tokens, 70);
        assert_eq!(usage.cache_read_tokens, Some(30));
    }

    #[tokio::test]
    async fn gemini_fails_fast_when_api_key_missing() {
        let provider = GeminiProvider::new(
            "gemini-3.8-flash",
            Some(String::new()),
            Some("http://127.0.0.1:9999".to_string()),
            1_048_576,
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
            .expect_err("must fail");
        assert!(err.to_string().contains("Gemini API key is required"));
    }

    #[tokio::test]
    async fn gemini_falls_back_to_sister_model_on_503() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let attempted = Arc::new(Mutex::new(Vec::<String>::new()));
        let att_clone = Arc::clone(&attempted);

        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let (req_line, _) = read_request(&mut sock).await;
                att_clone.lock().expect("lock").push(req_line.clone());
                if req_line.contains("gemini-3.8-flash") {
                    let msg =
                        r#"{"error":{"code":503,"message":"high demand","status":"UNAVAILABLE"}}"#;
                    let resp = format!(
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        msg.len(),
                        msg
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write 503");
                } else {
                    let msg = json!({
                        "candidates": [{
                            "content": { "parts": [{ "text": "Response from 3.6 fallback" }], "role": "model" },
                            "finishReason": "STOP"
                        }],
                        "usageMetadata": { "promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15 }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        msg.len(),
                        msg
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write 200");
                }
            }
        });

        let provider = GeminiProvider::new(
            "gemini-3.8-flash",
            Some("test-key".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            1_048_576,
        );
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "hello".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let response = provider.chat(&msgs, &[], None, None).await.expect("ok");
        server.await.expect("server");

        let urls = attempted.lock().expect("lock");
        assert_eq!(urls.len(), 2);
        assert!(urls[0].contains("gemini-3.8-flash"));
        assert!(urls[1].contains("gemini-3.6-flash"));
        assert_eq!(response.content, "Response from 3.6 fallback");
        assert_eq!(provider.active_model(), "gemini-3.6-flash");
    }

    #[tokio::test]
    async fn gemini_honors_thinking_off_and_on_settings() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
        let bodies_clone = Arc::clone(&bodies);

        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let (_, body) = read_request(&mut sock).await;
                bodies_clone
                    .lock()
                    .expect("lock")
                    .push(serde_json::from_str(&body).expect("json"));
                let msg = json!({
                    "candidates": [{ "content": { "parts": [{ "text": "ok" }] }, "finishReason": "STOP" }],
                    "usageMetadata": { "promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7 }
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    msg.len(),
                    msg
                );
                sock.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let provider = GeminiProvider::new(
            "gemini-3.8-flash",
            Some("key".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            1_048_576,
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
            .expect("disabled");
        provider
            .chat(
                &msgs,
                &[],
                None,
                Some(&ChatOptions {
                    thinking: Some(ThinkingOption::Config {
                        kind: Some("enabled".to_string()),
                        budget_tokens: None,
                        effort: Some("max".to_string()),
                    }),
                    ..Default::default()
                }),
            )
            .await
            .expect("enabled");
        server.await.expect("server");

        let captured = bodies.lock().expect("lock");
        assert_eq!(
            captured[0]["generationConfig"]["thinkingConfig"],
            json!({ "thinkingBudget": 0 })
        );
        assert_eq!(
            captured[1]["generationConfig"]["thinkingConfig"],
            json!({ "thinkingBudget": -1 })
        );
    }

    #[tokio::test]
    async fn gemini_stream_inline_error_and_max_tokens_tool_guard() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept 1");
            let _ = read_request(&mut sock).await;
            let body1 = "data: {\"error\":{\"message\":\"quota blown\"}}\n\n";
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body1}",
                body1.len()
            );
            sock.write_all(resp1.as_bytes()).await.expect("write 1");

            let (mut sock, _) = listener.accept().await.expect("accept 2");
            let _ = read_request(&mut sock).await;
            let body2 = format!(
                "data: {}\n\n",
                json!({
                    "candidates": [{
                        "content": { "parts": [{ "functionCall": { "name": "edit_file", "args": {} } }] },
                        "finishReason": "MAX_TOKENS"
                    }]
                })
            );
            let resp2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body2}",
                body2.len()
            );
            sock.write_all(resp2.as_bytes()).await.expect("write 2");
        });

        let provider = GeminiProvider::new(
            "gemini-3.8-flash",
            Some("test-key".to_string()),
            Some(format!("http://127.0.0.1:{port}")),
            1_048_576,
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
            .expect_err("inline error must fail");
        assert!(err1.to_string().contains("quota blown"), "got: {err1}");

        let err2 = provider
            .chat(&msgs, &[], Some(cb), None)
            .await
            .expect_err("MAX_TOKENS tool call must fail");
        assert!(
            err2.to_string().contains("finish_reason=length"),
            "got: {err2}"
        );

        server.await.expect("server");
    }
}

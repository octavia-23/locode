//! Managed local `llama.cpp` (`llama-server`) provider (`FP-S38`).
//!
//! Faithful port of `src/providers/llama-cpp.ts`:
//! - `/v1/chat/completions` SSE streaming with NO 120s timeout cap
//! - `/props` `chat_template_caps` discovery and per-request `enable_thinking` / `reasoning_effort`
//! - `cache_prompt: true` + `id_slot: 0` pinning when `managed == true`
//! - Prefill and generation `tok/s` timing stats (never fabricating prefill speed on cache hit)
//! - Glued JSON splitting and fail-closed `finish_reason == "length"` guard via `tool_arguments`
//! - OpenAI multimodal `image_url` parts for `mmproj` vision support

use crate::providers::openai_compatible::{
    format_openai_messages, round_one_decimal, strip_leaked_tool_tags, SseLineDecoder,
};
use crate::providers::tool_arguments::{
    guard_native_tool_calls_finish_reason, parse_tool_arguments, resolve_fallback_tool_calls,
};
use crate::providers::types::{
    ChatOptions, ChatProviderResponse, LlmProvider, ModelCapabilities, ProviderError,
    ProviderFuture, ProviderToolCall, ProviderToolCallFunction, ProviderUsage, ThinkingOption,
    TokenCallback, ToolChoice,
};
use crate::runtime::manager::LlamaCppRuntime;
use crate::types::{ChatMessage, ToolDefinitionSchema};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const DEFAULT_MODEL_ALIAS: &str = "locode-qwen35b-a3b";
const DEFAULT_NUM_CTX: u32 = 262_144;
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 4_096;

#[derive(Debug, Clone)]
struct ThinkingCaps {
    supports_reasoning_effort: bool,
    effort_levels: Vec<String>,
    supports_enable_thinking: bool,
}

#[derive(Default)]
struct StreamToolAcc {
    id: Option<String>,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct LlamaTimings {
    prompt_per_second: Option<f64>,
    predicted_per_second: Option<f64>,
    prompt_ms: Option<f64>,
    predicted_ms: Option<f64>,
}

impl LlamaTimings {
    fn from_value(v: &Value) -> Self {
        Self {
            prompt_per_second: v.get("prompt_per_second").and_then(Value::as_f64),
            predicted_per_second: v.get("predicted_per_second").and_then(Value::as_f64),
            prompt_ms: v.get("prompt_ms").and_then(Value::as_f64),
            predicted_ms: v.get("predicted_ms").and_then(Value::as_f64),
        }
    }
}

/// Local `llama.cpp` HTTP/SSE provider implementing [`LlmProvider`].
///
/// Built without a default request/body timeout so massive local context prefills
/// and long streaming responses never hit an artificial 120s cutoff.
pub struct LlamaCppTurboQuantProvider {
    runtime: Arc<LlamaCppRuntime>,
    model: String,
    num_ctx: u32,
    client: reqwest::Client,
    props_cache: Mutex<Option<(String, ThinkingCaps)>>,
}

impl LlamaCppTurboQuantProvider {
    /// Creates a provider backed by `runtime`.
    pub fn new(
        runtime: Arc<LlamaCppRuntime>,
        model_alias: impl Into<String>,
        num_ctx: u32,
    ) -> Self {
        // Intentionally NO overall/read timeout — only a generous connect timeout
        // matching the undici Agent(headersTimeout: 0, bodyTimeout: 0, connectTimeout: 60000).
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(60))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            runtime,
            model: model_alias.into(),
            num_ctx,
            client,
            props_cache: Mutex::new(None),
        }
    }

    /// Creates a provider using the default Qwen model alias and 262k context window.
    pub fn with_defaults(runtime: Arc<LlamaCppRuntime>) -> Self {
        Self::new(runtime, DEFAULT_MODEL_ALIAS, DEFAULT_NUM_CTX)
    }

    /// Returns the shared [`LlamaCppRuntime`] backing this provider.
    pub fn get_runtime(&self) -> &Arc<LlamaCppRuntime> {
        &self.runtime
    }

    async fn get_thinking_caps(&self) -> Option<ThinkingCaps> {
        let api_base = self.runtime.get_api_base();
        if let Ok(guard) = self.props_cache.lock() {
            if let Some((cached_base, caps)) = guard.as_ref() {
                if cached_base == &api_base {
                    return Some(caps.clone());
                }
            }
        }

        let base = api_base
            .trim_end_matches('/')
            .strip_suffix("/v1")
            .unwrap_or(api_base.trim_end_matches('/'));
        let url = format!("{base}/props");
        let res = self
            .client
            .get(&url)
            .timeout(Duration::from_millis(1500))
            .send()
            .await
            .ok()?;
        if !res.status().is_success() {
            return None;
        }
        let props: Value = res.json().await.ok()?;
        let caps = props.get("chat_template_caps");
        let tpl = props
            .get("chat_template")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let effort_levels: Vec<String> = caps
            .and_then(|c| c.get("reasoning_effort_levels"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let supports_reasoning_effort = caps
            .and_then(|c| c.get("supports_reasoning_effort"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
            && !effort_levels.is_empty();
        let supports_preserve_reasoning = caps
            .and_then(|c| c.get("supports_preserve_reasoning"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let info = ThinkingCaps {
            supports_reasoning_effort,
            effort_levels: effort_levels.clone(),
            supports_enable_thinking: tpl.contains("enable_thinking")
                || tpl.contains("<think>")
                || supports_preserve_reasoning
                || !effort_levels.is_empty(),
        };

        if let Ok(mut guard) = self.props_cache.lock() {
            *guard = Some((api_base, info.clone()));
        }
        Some(info)
    }

    async fn build_thinking_fields(
        &self,
        thinking: Option<&ThinkingOption>,
    ) -> serde_json::Map<String, Value> {
        let mut fields = serde_json::Map::new();
        let Some(thinking) = thinking else {
            return fields;
        };
        let caps = self.get_thinking_caps().await;
        let disabled = match thinking {
            ThinkingOption::Enabled(b) => !*b,
            ThinkingOption::Config {
                kind,
                budget_tokens,
                effort,
            } => {
                kind.as_deref() == Some("disabled")
                    || *budget_tokens == Some(0)
                    || effort.as_deref() == Some("none")
            }
        };

        let enable_supported = caps.as_ref().is_none_or(|c| c.supports_enable_thinking);
        if disabled {
            if enable_supported {
                fields.insert(
                    "chat_template_kwargs".to_string(),
                    json!({ "enable_thinking": false }),
                );
            }
            return fields;
        }

        if enable_supported {
            fields.insert(
                "chat_template_kwargs".to_string(),
                json!({ "enable_thinking": true }),
            );
        }

        let requested_effort = match thinking {
            ThinkingOption::Config { effort, .. } => effort.as_deref(),
            ThinkingOption::Enabled(_) => None,
        };
        if let (Some(effort), Some(caps)) = (requested_effort, caps.as_ref()) {
            if caps.supports_reasoning_effort {
                let mapped = if caps.effort_levels.iter().any(|l| l == effort) {
                    Some(effort.to_string())
                } else if effort == "max" && caps.effort_levels.iter().any(|l| l == "high") {
                    Some("high".to_string())
                } else if effort == "minimal" && caps.effort_levels.iter().any(|l| l == "low") {
                    Some("low".to_string())
                } else if effort == "medium" {
                    if caps.effort_levels.iter().any(|l| l == "high") {
                        Some("high".to_string())
                    } else if caps.effort_levels.iter().any(|l| l == "low") {
                        Some("low".to_string())
                    } else {
                        caps.effort_levels.first().cloned()
                    }
                } else {
                    None
                };
                if let Some(level) = mapped {
                    fields.insert("reasoning_effort".to_string(), json!(level));
                }
            }
        }

        fields
    }

    fn build_request_body(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        options: Option<&ChatOptions>,
        thinking_fields: &serde_json::Map<String, Value>,
        stream: bool,
    ) -> Value {
        let mut sorted_tools = tools.to_vec();
        sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));
        let formatted_tools: Vec<Value> = sorted_tools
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

        let formatted_messages = format_openai_messages(messages);

        let mut payload = json!({
            "model": self.model,
            "messages": formatted_messages,
            "temperature": options.and_then(|o| o.temperature).unwrap_or(0.1),
            "top_p": 0.9,
            "top_k": 20,
            "min_p": 0.08,
            "presence_penalty": options.and_then(|o| o.presence_penalty).unwrap_or(0.0),
            "frequency_penalty": options.and_then(|o| o.frequency_penalty).unwrap_or(0.0),
            "repeat_penalty": options.and_then(|o| o.repeat_penalty).unwrap_or(1.0),
            "max_tokens": options.and_then(|o| o.max_tokens).unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
        });

        if !formatted_tools.is_empty() {
            payload["tools"] = Value::Array(formatted_tools);
        }
        if let Some(choice) = options.and_then(|o| o.tool_choice) {
            payload["tool_choice"] = match choice {
                ToolChoice::Auto => json!("auto"),
                ToolChoice::None => json!("none"),
                ToolChoice::Required => json!("required"),
            };
        }
        if let Some(grammar) = options.and_then(|o| o.grammar.as_ref()) {
            payload["grammar"] = json!(grammar);
        }
        if self.runtime.get_config().managed == Some(true) {
            payload["cache_prompt"] = json!(true);
            payload["id_slot"] = json!(0);
        }
        if let Some(obj) = payload.as_object_mut() {
            for (k, v) in thinking_fields {
                obj.insert(k.clone(), v.clone());
            }
        }
        if stream {
            payload["stream"] = json!(true);
            payload["stream_options"] = json!({ "include_usage": true });
        }
        payload
    }

    async fn chat_non_streaming(
        &self,
        endpoint: &str,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        options: Option<&ChatOptions>,
        thinking_fields: &serde_json::Map<String, Value>,
        start: Instant,
    ) -> Result<ChatProviderResponse, ProviderError> {
        let payload = self.build_request_body(messages, tools, options, thinking_fields, false);
        let mut req = self.client.post(endpoint).json(&payload);
        // Only apply a request timeout when the caller explicitly asks for one.
        if let Some(ms) = options.and_then(|o| o.timeout_ms) {
            req = req.timeout(Duration::from_millis(ms));
        }
        let response = req.send().await.map_err(|e| {
            if e.is_timeout() {
                ProviderError::Timeout(options.and_then(|o| o.timeout_ms).unwrap_or(0))
            } else {
                ProviderError::Transport(format!("llama-server request failed: {e}"))
            }
        })?;
        if !response.status().is_success() {
            let status = response.status().as_u16();
            let err_text = response.text().await.unwrap_or_default();
            return Err(ProviderError::Request(format!(
                "llama-server API error ({status}): {err_text}"
            )));
        }

        let data: Value = response.json().await.map_err(|e| {
            ProviderError::MalformedResponse(format!("llama-server JSON parse error: {e}"))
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

        let raw_tool_calls = message
            .and_then(|m| m.get("tool_calls"))
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty());

        let (final_calls, cleaned_content) = if let Some(tcs) = raw_tool_calls {
            guard_native_tool_calls_finish_reason(stop_reason.as_deref(), true)
                .map_err(|e| ProviderError::MalformedResponse(e.message))?;
            let mut parsed = Vec::with_capacity(tcs.len());
            for tc in tcs {
                let func = tc.get("function");
                let name = func
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let raw_args = func
                    .and_then(|f| f.get("arguments"))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let args = parse_tool_arguments(&name, &raw_args, tools)
                    .map_err(|e| ProviderError::MalformedResponse(e.message))?;
                parsed.push(ProviderToolCall {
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
            (parsed, strip_leaked_tool_tags(&content))
        } else {
            let fallback = resolve_fallback_tool_calls(&content, tools, stop_reason.as_deref())
                .map_err(|e| ProviderError::MalformedResponse(e.message))?;
            let calls = fallback
                .tool_calls
                .into_iter()
                .map(|c| ProviderToolCall {
                    id: Some(c.id),
                    call_type: Some(c.call_type),
                    function: ProviderToolCallFunction {
                        name: c.function.name,
                        arguments: c.function.arguments,
                    },
                    thought_signature: None,
                    thought_signature_snake: None,
                })
                .collect();
            (calls, fallback.cleaned_content)
        };

        let usage = data.get("usage");
        let prompt_tokens = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let completion_tokens = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let total_tokens = usage
            .and_then(|u| u.get("total_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or_else(|| prompt_tokens.saturating_add(completion_tokens));
        let timings = data.get("timings").map(LlamaTimings::from_value);

        Ok(ChatProviderResponse {
            content: cleaned_content,
            reasoning_content,
            tool_calls: (!final_calls.is_empty()).then_some(final_calls),
            stop_reason,
            usage: Some(build_llama_usage(
                prompt_tokens,
                completion_tokens,
                total_tokens,
                duration_ms,
                duration_ms,
                0.0,
                timings.as_ref(),
            )),
        })
    }
}

fn build_llama_usage(
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    duration_ms: f64,
    generation_ms: f64,
    prefill_ms: f64,
    timings: Option<&LlamaTimings>,
) -> ProviderUsage {
    let tps = match timings.and_then(|t| t.predicted_per_second) {
        Some(p) if p.is_finite() && p > 0.0 => p,
        _ if completion_tokens > 0 && generation_ms > 0.0 => {
            completion_tokens as f64 / (generation_ms / 1000.0)
        }
        _ => 0.0,
    };
    // Never fabricate prefill speed on cache hit when server reported timings with prompt_per_second <= 0.
    let prefill_tps = match timings {
        Some(t) => t
            .prompt_per_second
            .filter(|&p| p.is_finite() && p > 0.0)
            .map(round_one_decimal),
        None if prompt_tokens > 0 && prefill_ms > 0.0 => Some(round_one_decimal(
            prompt_tokens as f64 / (prefill_ms / 1000.0),
        )),
        None => None,
    };
    let prompt_ms = timings
        .and_then(|t| t.prompt_ms)
        .filter(|&m| m > 0.0)
        .map(f64::round)
        .or_else(|| (prefill_ms > 0.0).then(|| prefill_ms.round()));
    let predicted_ms = timings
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
        cache_read_tokens: None,
        cache_creation_tokens: None,
        reasoning_tokens: None,
    }
}

impl LlmProvider for LlamaCppTurboQuantProvider {
    fn get_model(&self) -> &str {
        &self.model
    }

    fn set_model(&mut self, model: String) {
        if self.model != model {
            self.model = model;
            if let Ok(mut guard) = self.props_cache.lock() {
                *guard = None;
            }
        }
    }

    fn is_healthy(&self) -> ProviderFuture<'_, bool> {
        Box::pin(async move {
            let url = format!("{}/models", self.runtime.get_api_base());
            let res = self
                .client
                .get(&url)
                .timeout(Duration::from_millis(2000))
                .send()
                .await;
            Ok(res.is_ok_and(|r| r.status().is_success()))
        })
    }

    fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
        Box::pin(async move {
            let url = format!("{}/models", self.runtime.get_api_base());
            let Ok(res) = self
                .client
                .get(&url)
                .timeout(Duration::from_millis(2000))
                .send()
                .await
            else {
                return Ok(vec![self.model.clone()]);
            };
            if !res.status().is_success() {
                return Ok(vec![self.model.clone()]);
            }
            let Ok(data) = res.json::<Value>().await else {
                return Ok(vec![self.model.clone()]);
            };
            let ids: Vec<String> = data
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
            if ids.is_empty() {
                Ok(vec![self.model.clone()])
            } else {
                Ok(ids)
            }
        })
    }

    fn get_capabilities(&self) -> Option<ModelCapabilities> {
        Some(ModelCapabilities {
            supports_tool_calling: true,
            supports_streaming: true,
            supports_structured_output: false,
            supports_thinking: false,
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
        self.runtime.update_config(|cfg| {
            cfg.context_size = u64::from(num_ctx);
        });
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
            let endpoint = format!("{}/chat/completions", self.runtime.get_api_base());
            let thinking_fields = self
                .build_thinking_fields(options.and_then(|o| o.thinking.as_ref()))
                .await;

            if let Some(callback) = on_token {
                let payload =
                    self.build_request_body(messages, tools, options, &thinking_fields, true);
                let mut req = self.client.post(&endpoint).json(&payload);
                // NO default 120s timeout cap — only apply when explicitly configured by caller.
                if let Some(ms) = options.and_then(|o| o.timeout_ms) {
                    req = req.timeout(Duration::from_millis(ms));
                }

                let response = match req.send().await {
                    Ok(res) if res.status().is_success() => res,
                    Ok(res) => {
                        let status = res.status().as_u16();
                        let err_text = res.text().await.unwrap_or_default();
                        return Err(ProviderError::Request(format!(
                            "llama-server API error ({status}): {err_text}"
                        )));
                    }
                    Err(e) if e.is_timeout() => {
                        return Err(ProviderError::Timeout(
                            options.and_then(|o| o.timeout_ms).unwrap_or(0),
                        ));
                    }
                    Err(_) => {
                        return self
                            .chat_non_streaming(
                                &endpoint,
                                messages,
                                tools,
                                options,
                                &thinking_fields,
                                start,
                            )
                            .await;
                    }
                };

                let mut stream = response.bytes_stream();
                let mut decoder = SseLineDecoder::new();
                let mut full_content = String::new();
                let mut reasoning_content = String::new();
                let mut tool_acc: BTreeMap<usize, StreamToolAcc> = BTreeMap::new();
                let mut prompt_tokens: u64 = 0;
                let mut completion_tokens: u64 = 0;
                let mut total_tokens: u64 = 0;
                let mut stop_reason: Option<String> = None;
                let mut first_token_at: Option<Instant> = None;
                let mut server_timings: Option<LlamaTimings> = None;
                let mut emitted_any_token = false;
                let mut last_tool_idx: Option<usize> = None;
                let mut next_auto_idx: usize = 0;
                let on_reasoning = options.and_then(|o| o.on_reasoning.as_ref());

                let mut handle_line = |line: &str| -> Result<(), ProviderError> {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || !trimmed.starts_with("data:") {
                        return Ok(());
                    }
                    if trimmed == "data: [DONE]" {
                        return Ok(());
                    }
                    let json_str = trimmed[5..].trim();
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
                            .unwrap_or("Unknown llama-server stream error");
                        return Err(ProviderError::Request(format!(
                            "llama-server stream error: {msg}"
                        )));
                    }
                    if let Some(t) = chunk.get("timings") {
                        server_timings = Some(LlamaTimings::from_value(t));
                    }
                    if let Some(usage) = chunk.get("usage") {
                        prompt_tokens = usage
                            .get("prompt_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(prompt_tokens);
                        completion_tokens = usage
                            .get("completion_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(completion_tokens);
                        total_tokens = usage
                            .get("total_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(total_tokens);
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
                    if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                        if !r.is_empty() {
                            first_token_at.get_or_insert_with(Instant::now);
                            emitted_any_token = true;
                            reasoning_content.push_str(r);
                            if let Some(cb) = on_reasoning {
                                cb(r);
                            }
                        }
                    }
                    if let Some(text) = delta.get("content").and_then(Value::as_str) {
                        if !text.is_empty() {
                            first_token_at.get_or_insert_with(Instant::now);
                            emitted_any_token = true;
                            full_content.push_str(text);
                            callback(text);
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                        first_token_at.get_or_insert_with(Instant::now);
                        emitted_any_token = true;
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
                    let bytes = match chunk_res {
                        Ok(b) => b,
                        Err(e) if !emitted_any_token && !e.is_timeout() => {
                            return self
                                .chat_non_streaming(
                                    &endpoint,
                                    messages,
                                    tools,
                                    options,
                                    &thinking_fields,
                                    start,
                                )
                                .await;
                        }
                        Err(e) if e.is_timeout() => {
                            return Err(ProviderError::Timeout(
                                options.and_then(|o| o.timeout_ms).unwrap_or(0),
                            ));
                        }
                        Err(e) => {
                            return Err(ProviderError::Transport(format!(
                                "llama-server stream read error: {e}"
                            )));
                        }
                    };
                    for line in decoder.push(&bytes) {
                        handle_line(&line)?;
                    }
                }
                if let Some(tail) = decoder.finish() {
                    handle_line(&tail)?;
                }

                let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
                guard_native_tool_calls_finish_reason(stop_reason.as_deref(), !tool_acc.is_empty())
                    .map_err(|e| ProviderError::MalformedResponse(e.message))?;

                let mut parsed_tool_calls = Vec::with_capacity(tool_acc.len());
                for (_, tc) in tool_acc {
                    let args_val = Value::String(tc.arguments);
                    let args = parse_tool_arguments(&tc.name, &args_val, tools)
                        .map_err(|e| ProviderError::MalformedResponse(e.message))?;
                    parsed_tool_calls.push(ProviderToolCall {
                        id: tc.id,
                        call_type: Some("function".to_string()),
                        function: ProviderToolCallFunction {
                            name: tc.name,
                            arguments: args,
                        },
                        thought_signature: None,
                        thought_signature_snake: None,
                    });
                }

                let (final_calls, cleaned_content) = if parsed_tool_calls.is_empty() {
                    let fallback =
                        resolve_fallback_tool_calls(&full_content, tools, stop_reason.as_deref())
                            .map_err(|e| ProviderError::MalformedResponse(e.message))?;
                    let calls = fallback
                        .tool_calls
                        .into_iter()
                        .map(|c| ProviderToolCall {
                            id: Some(c.id),
                            call_type: Some(c.call_type),
                            function: ProviderToolCallFunction {
                                name: c.function.name,
                                arguments: c.function.arguments,
                            },
                            thought_signature: None,
                            thought_signature_snake: None,
                        })
                        .collect();
                    (calls, fallback.cleaned_content)
                } else {
                    (parsed_tool_calls, strip_leaked_tool_tags(&full_content))
                };

                let generation_ms = first_token_at
                    .map(|ft| ft.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(duration_ms);
                let prefill_ms = first_token_at
                    .map(|ft| ft.saturating_duration_since(start).as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);

                return Ok(ChatProviderResponse {
                    content: cleaned_content,
                    reasoning_content: (!reasoning_content.is_empty()).then_some(reasoning_content),
                    tool_calls: (!final_calls.is_empty()).then_some(final_calls),
                    stop_reason,
                    usage: Some(build_llama_usage(
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        duration_ms,
                        generation_ms,
                        prefill_ms,
                        server_timings.as_ref(),
                    )),
                });
            }

            self.chat_non_streaming(&endpoint, messages, tools, options, &thinking_fields, start)
                .await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::profiles::LlamaRuntimeOverrides;
    use crate::types::{ChatImage, MessageRole, ToolParameterProperty, ToolParameters};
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

    fn view_file_tool() -> ToolDefinitionSchema {
        let mut props = BTreeMap::new();
        props.insert(
            "path".to_string(),
            ToolParameterProperty {
                param_type: "string".to_string(),
                description: Some("file path".to_string()),
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        ToolDefinitionSchema {
            name: "view_file".to_string(),
            description: "View file contents".to_string(),
            parameters: ToolParameters {
                schema_type: "object".to_string(),
                properties: props,
                required: Some(vec!["path".to_string()]),
            },
        }
    }

    #[tokio::test]
    async fn llama_cpp_streams_tool_calls_pins_slot_zero_and_uses_conservative_defaults() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
        let bc = Arc::clone(&bodies);

        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let (req_line, body) = read_request(&mut sock).await;
                if req_line.contains("/v1/models") {
                    let resp_body = json!({ "data": [{ "id": "locode-qwen35b-a3b" }] }).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write models");
                    continue;
                }
                if req_line.contains("/v1/chat/completions") {
                    let parsed: Value = serde_json::from_str(&body).expect("json");
                    let is_stream = parsed.get("stream").and_then(Value::as_bool) == Some(true);
                    bc.lock().expect("lock").push(parsed);
                    if is_stream {
                        let sse = format!(
                            "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                            json!({ "choices": [{ "delta": { "content": "I am reading " } }] }),
                            json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "id": "call_1", "function": { "name": "view_file", "arguments": "{\"path\":\"index.ts\"}" } }] } }] }),
                            json!({ "usage": { "prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23 } })
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            sse.len(),
                            sse
                        );
                        sock.write_all(resp.as_bytes()).await.expect("write sse");
                    } else {
                        let resp_body = json!({
                            "choices": [{
                                "message": {
                                    "content": "Inspecting codebase",
                                    "tool_calls": [{ "id": "call_1", "type": "function", "function": { "name": "view_file", "arguments": "{\"path\":\"index.ts\"}" } }]
                                },
                                "finish_reason": "tool_calls"
                            }],
                            "usage": { "prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30 }
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            resp_body.len(),
                            resp_body
                        );
                        sock.write_all(resp.as_bytes()).await.expect("write json");
                        break;
                    }
                }
            }
        });

        let runtime = Arc::new(LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            auto_start: Some(false),
            managed: Some(true),
            model_alias: Some("locode-qwen35b-a3b".to_string()),
            ..Default::default()
        })));
        let provider = LlamaCppTurboQuantProvider::new(runtime, "locode-qwen35b-a3b", 32_768);
        assert!(provider.is_healthy().await.expect("healthy"));
        assert_eq!(
            provider.get_available_models().await.expect("models"),
            vec!["locode-qwen35b-a3b"]
        );

        let streamed = Arc::new(Mutex::new(String::new()));
        let sc = Arc::clone(&streamed);
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "What is in index.ts?".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let tool = view_file_tool();
        let stream_res = provider
            .chat(
                &msgs,
                std::slice::from_ref(&tool),
                Some(Arc::new(move |t| sc.lock().expect("lock").push_str(t))),
                Some(&ChatOptions {
                    presence_penalty: Some(0.15),
                    ..Default::default()
                }),
            )
            .await
            .expect("stream ok");
        assert_eq!(*streamed.lock().expect("lock"), "I am reading ");
        assert_eq!(stream_res.content, "I am reading ");
        assert_eq!(
            stream_res.tool_calls.as_ref().expect("tcs")[0]
                .function
                .arguments["path"],
            "index.ts"
        );

        let non_stream = provider
            .chat(
                &msgs,
                &[tool],
                None,
                Some(&ChatOptions {
                    presence_penalty: Some(0.25),
                    ..Default::default()
                }),
            )
            .await
            .expect("non-stream ok");
        server.await.expect("server");
        assert_eq!(non_stream.content, "Inspecting codebase");

        let captured = bodies.lock().expect("lock");
        assert_eq!(captured.len(), 2);
        for (i, body) in captured.iter().enumerate() {
            assert_eq!(body["temperature"], 0.1);
            assert_eq!(body["top_p"], 0.9);
            assert_eq!(body["top_k"], 20);
            assert_eq!(body["min_p"], 0.08);
            assert_eq!(body["repeat_penalty"], 1.0);
            assert_eq!(body["cache_prompt"], true);
            assert_eq!(body["id_slot"], 0);
            assert_eq!(body["presence_penalty"], if i == 0 { 0.15 } else { 0.25 });
        }
    }

    #[tokio::test]
    async fn llama_cpp_extracts_timings_without_fabricating_prefill_on_cache_hit() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            for mode in ["full", "cache-hit", "non-stream"] {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let _ = read_request(&mut sock).await;
                if mode == "non-stream" {
                    let body = json!({
                        "choices": [{ "message": { "content": "Done" }, "finish_reason": "stop" }],
                        "usage": { "prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160 },
                        "timings": { "prompt_per_second": 215.44, "prompt_ms": 556.9, "predicted_per_second": 48.27, "predicted_ms": 828.6 }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write");
                } else {
                    let timings = if mode == "full" {
                        json!({ "prompt_per_second": 184.26, "prompt_ms": 814.1, "predicted_per_second": 42.63, "predicted_ms": 586.4 })
                    } else {
                        json!({ "prompt_per_second": 0, "prompt_ms": 0, "predicted_per_second": 51.05, "predicted_ms": 489.7 })
                    };
                    let sse = format!(
                        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                        json!({ "choices": [{ "delta": { "content": "Hello" } }] }),
                        json!({ "usage": { "prompt_tokens": 150, "completion_tokens": 25, "total_tokens": 175 }, "timings": timings })
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write");
                }
            }
        });

        let runtime = Arc::new(LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            auto_start: Some(false),
            ..Default::default()
        })));
        let provider = LlamaCppTurboQuantProvider::new(runtime, "spark", 16_384);
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "Hi".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let noop_cb: TokenCallback = Arc::new(|_| {});

        let full = provider
            .chat(&msgs, &[], Some(Arc::clone(&noop_cb)), None)
            .await
            .expect("full");
        let fu = full.usage.expect("usage");
        assert_eq!(fu.prefill_tokens_per_second, Some(184.3));
        assert_eq!(fu.tokens_per_second, 42.6);
        assert_eq!(fu.prompt_ms, Some(814.0));
        assert_eq!(fu.predicted_ms, Some(586.0));

        let cached = provider
            .chat(&msgs, &[], Some(noop_cb), None)
            .await
            .expect("cached");
        let cu = cached.usage.expect("usage");
        assert_eq!(cu.prefill_tokens_per_second, None);
        assert_eq!(cu.tokens_per_second, 51.1);
        assert_eq!(cu.predicted_ms, Some(490.0));

        let non_stream = provider
            .chat(&msgs, &[], None, None)
            .await
            .expect("non-stream");
        let nu = non_stream.usage.expect("usage");
        assert_eq!(nu.prefill_tokens_per_second, Some(215.4));
        assert_eq!(nu.tokens_per_second, 48.3);
        assert_eq!(nu.prompt_ms, Some(557.0));
        assert_eq!(nu.predicted_ms, Some(829.0));
        server.await.expect("server");
    }

    #[tokio::test]
    async fn llama_cpp_props_thinking_caps_and_reasoning_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
        let bc = Arc::clone(&bodies);

        let server = tokio::spawn(async move {
            let mut chat_seen = 0usize;
            while chat_seen < 3 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let (req_line, body) = read_request(&mut sock).await;
                if req_line.contains("/props") {
                    let props = json!({
                        "chat_template_caps": {
                            "supports_reasoning_effort": true,
                            "reasoning_effort_levels": ["low", "high"],
                            "supports_preserve_reasoning": true
                        }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        props.len(),
                        props
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write props");
                } else {
                    chat_seen += 1;
                    bc.lock()
                        .expect("lock")
                        .push(serde_json::from_str(&body).expect("json"));
                    let sse = format!(
                        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                        json!({ "choices": [{ "delta": { "reasoning_content": "Step 1. " } }] }),
                        json!({ "choices": [{ "delta": { "content": "Done" }, "finish_reason": "stop" }] })
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write sse");
                }
            }
        });

        let runtime = Arc::new(LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            auto_start: Some(false),
            ..Default::default()
        })));
        let provider = LlamaCppTurboQuantProvider::new(runtime, "spark", 16_384);
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "hi".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let reasoned = Arc::new(Mutex::new(String::new()));
        let rc = Arc::clone(&reasoned);
        let noop: TokenCallback = Arc::new(|_| {});

        provider
            .chat(
                &msgs,
                &[],
                Some(Arc::clone(&noop)),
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
                Some(Arc::clone(&noop)),
                Some(&ChatOptions {
                    thinking: Some(ThinkingOption::Config {
                        kind: Some("enabled".to_string()),
                        budget_tokens: Some(4096),
                        effort: Some("high".to_string()),
                    }),
                    on_reasoning: Some(Arc::new(move |r| rc.lock().expect("lock").push_str(r))),
                    ..Default::default()
                }),
            )
            .await
            .expect("high");
        provider
            .chat(
                &msgs,
                &[],
                Some(noop),
                Some(&ChatOptions {
                    thinking: Some(ThinkingOption::Config {
                        kind: Some("enabled".to_string()),
                        budget_tokens: Some(1024),
                        effort: Some("medium".to_string()),
                    }),
                    ..Default::default()
                }),
            )
            .await
            .expect("medium");
        server.await.expect("server");

        let captured = bodies.lock().expect("lock");
        assert_eq!(
            captured[0]["chat_template_kwargs"],
            json!({ "enable_thinking": false })
        );
        assert!(captured[0].get("reasoning_effort").is_none());
        assert_eq!(
            captured[1]["chat_template_kwargs"],
            json!({ "enable_thinking": true })
        );
        assert_eq!(captured[1]["reasoning_effort"], "high");
        assert_eq!(captured[2]["reasoning_effort"], "high");
        assert!(reasoned.lock().expect("lock").contains("Step 1. "));
    }

    #[tokio::test]
    async fn llama_cpp_formats_multimodal_images_splits_glued_json_and_rejects_length_truncation() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let cc = Arc::clone(&captured);

        let server = tokio::spawn(async move {
            for mode in ["image", "glued", "length"] {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let (_, body) = read_request(&mut sock).await;
                cc.lock()
                    .expect("lock")
                    .push(serde_json::from_str(&body).expect("json"));
                let resp_body = match mode {
                    "image" => json!({
                        "choices": [{ "message": { "content": "Looks good" }, "finish_reason": "stop" }],
                        "usage": { "prompt_tokens": 800, "completion_tokens": 5, "total_tokens": 805 }
                    }),
                    "glued" => json!({
                        "choices": [{
                            "message": {
                                "content": "{\"name\":\"view_file\",\"arguments\":{\"path\":\"a.rs\"}}{\"name\":\"view_file\",\"arguments\":{\"path\":\"b.rs\"}}"
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20 }
                    }),
                    _ => json!({
                        "choices": [{
                            "message": {
                                "content": "",
                                "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "view_file", "arguments": "{\"path\":\"a" } }]
                            },
                            "finish_reason": "length"
                        }],
                        "usage": { "prompt_tokens": 10, "completion_tokens": 4096, "total_tokens": 4106 }
                    }),
                }
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                sock.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let runtime = Arc::new(LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            auto_start: Some(false),
            ..Default::default()
        })));
        let provider = LlamaCppTurboQuantProvider::new(runtime, "locode-gguf", 16_384);
        let img_url = "data:image/png;base64,iVBORw0KGgo=";
        let img_msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "Describe this".to_string(),
            images: Some(vec![ChatImage {
                url: img_url.to_string(),
                name: Some("shot.png".to_string()),
            }]),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let tool = view_file_tool();
        let _ = provider
            .chat(&img_msgs, std::slice::from_ref(&tool), None, None)
            .await
            .expect("image ok");

        let text_msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "Read both".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let glued_res = provider
            .chat(&text_msgs, std::slice::from_ref(&tool), None, None)
            .await
            .expect("glued split ok");
        let glued_calls = glued_res.tool_calls.expect("glued calls");
        assert_eq!(glued_calls.len(), 2);
        assert_eq!(glued_calls[0].function.arguments["path"], "a.rs");
        assert_eq!(glued_calls[1].function.arguments["path"], "b.rs");

        let trunc_err = provider
            .chat(&text_msgs, &[tool], None, None)
            .await
            .expect_err("truncated length must fail closed");
        assert!(trunc_err.to_string().contains("finish_reason=length"));
        server.await.expect("server");

        let sent = captured.lock().expect("lock");
        assert_eq!(
            sent[0]["messages"][0]["content"],
            json!([
                { "type": "text", "text": "Describe this" },
                { "type": "image_url", "image_url": { "url": img_url } }
            ])
        );
    }

    #[tokio::test]
    async fn llama_stream_inline_error_aborts_and_omitted_index_preserves_calls() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let hits = Arc::new(Mutex::new(0usize));
        let hits_clone = Arc::clone(&hits);

        let server = tokio::spawn(async move {
            // 1. Inline SSE error must NOT trigger non-streaming fallback hit.
            let (mut sock, _) = listener.accept().await.expect("accept 1");
            let _ = read_request(&mut sock).await;
            *hits_clone.lock().expect("lock") += 1;
            let body1 = "data: {\"error\":{\"message\":\"kv cache full\"}}\n\n";
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body1}",
                body1.len()
            );
            sock.write_all(resp1.as_bytes()).await.expect("write 1");

            // 2. Omitted index with repeated id + second distinct id.
            let (mut sock, _) = listener.accept().await.expect("accept 2");
            let _ = read_request(&mut sock).await;
            *hits_clone.lock().expect("lock") += 1;
            let chunks = [
                json!({ "choices": [{ "delta": { "tool_calls": [{ "id": "lc_1", "function": { "name": "view_file", "arguments": "{\"path\":" } }] } }] }),
                json!({ "choices": [{ "delta": { "tool_calls": [{ "id": "lc_1", "function": { "arguments": "\"one.rs\"}" } }] } }] }),
                json!({ "choices": [{ "delta": { "tool_calls": [{ "id": "lc_2", "function": { "name": "view_file", "arguments": "{\"path\":\"two.rs\"}" } }] }, "finish_reason": "tool_calls" }] }),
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
        });

        let runtime = Arc::new(LlamaCppRuntime::new(Some(LlamaRuntimeOverrides {
            port: Some(port),
            auto_start: Some(false),
            ..Default::default()
        })));
        let provider = LlamaCppTurboQuantProvider::new(runtime, "local-model", 16_384);
        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "go".to_string(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let tool = view_file_tool();
        let cb: TokenCallback = Arc::new(|_| {});

        let err1 = provider
            .chat(
                &msgs,
                std::slice::from_ref(&tool),
                Some(Arc::clone(&cb)),
                None,
            )
            .await
            .expect_err("inline stream error must fail");
        assert!(err1.to_string().contains("kv cache full"), "got: {err1}");

        let ok2 = provider
            .chat(&msgs, &[tool], Some(cb), None)
            .await
            .expect("omitted index stream ok");
        let tcs = ok2.tool_calls.expect("two tool calls");
        assert_eq!(tcs.len(), 2, "got: {tcs:?}");
        assert_eq!(tcs[0].id.as_deref(), Some("lc_1"));
        assert_eq!(tcs[0].function.arguments["path"], "one.rs");
        assert_eq!(tcs[1].id.as_deref(), Some("lc_2"));
        assert_eq!(tcs[1].function.arguments["path"], "two.rs");

        server.await.expect("server");
        assert_eq!(
            *hits.lock().expect("lock"),
            2,
            "must not fall back to non-streaming"
        );
    }
}

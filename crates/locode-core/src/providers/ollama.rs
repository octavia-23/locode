//! Ollama local HTTP API provider (`FP-S39`).
//!
//! Faithful port of `src/providers/ollama.ts` using NDJSON `/api/chat` streaming,
//! `/api/tags` discovery/health, native + fallback tool calls, thinking support,
//! image base64 stripping, and `options.num_ctx`.

use crate::providers::openai_compatible::{round_one_decimal, SseLineDecoder};
use crate::providers::types::{
    ChatOptions, ChatProviderResponse, LlmProvider, ModelCapabilities, ProviderError,
    ProviderFuture, ProviderToolCall, ProviderToolCallFunction, ProviderUsage, ThinkingOption,
    TokenCallback,
};
use crate::tool_parser::extract_tool_calls;
use crate::types::{ChatMessage, ToolCallArguments, ToolDefinitionSchema};
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::time::{Duration, Instant};

const DEFAULT_MODEL: &str = "qwen3.6:35b-a3b";
const DEFAULT_HOST: &str = "http://127.0.0.1:11434";
const DEFAULT_NUM_CTX: u32 = 8_192;
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 4_096;

/// Ollama HTTP provider implementing [`LlmProvider`].
pub struct OllamaProvider {
    model: String,
    host: String,
    num_ctx: u32,
    client: reqwest::Client,
}

impl Default for OllamaProvider {
    fn default() -> Self {
        Self::new(DEFAULT_MODEL, None, DEFAULT_NUM_CTX)
    }
}

impl OllamaProvider {
    /// Creates a new Ollama provider targeting `host` (or `OLLAMA_HOST` / `127.0.0.1:11434`).
    pub fn new(model: impl Into<String>, host: Option<String>, num_ctx: u32) -> Self {
        let resolved_host = host
            .or_else(|| std::env::var("OLLAMA_HOST").ok())
            .unwrap_or_else(|| DEFAULT_HOST.to_string())
            .trim_end_matches('/')
            .to_string();
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            model: model.into(),
            host: resolved_host,
            num_ctx,
            client,
        }
    }

    pub fn get_host(&self) -> &str {
        &self.host
    }

    pub fn set_host(&mut self, host: impl Into<String>) {
        self.host = host.into().trim_end_matches('/').to_string();
    }

    fn build_request_body(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        options: Option<&ChatOptions>,
        stream: bool,
    ) -> Result<Value, ProviderError> {
        let mut ollama_messages = Vec::with_capacity(messages.len());
        for m in messages {
            let mut msg = json!({
                "role": m.role,
                "content": m.content,
            });
            if let Some(tc_id) = &m.tool_call_id {
                msg["tool_call_id"] = json!(tc_id);
            }
            if let Some(name) = &m.name {
                msg["tool_name"] = json!(name);
            }
            if let Some(images) = &m.images {
                if !images.is_empty() {
                    let stripped: Vec<String> = images
                        .iter()
                        .map(|img| strip_data_url_prefix(&img.url).to_string())
                        .collect();
                    msg["images"] = json!(stripped);
                }
            }
            if let Some(tool_calls) = &m.tool_calls {
                let mut formatted = Vec::with_capacity(tool_calls.len());
                for tc in tool_calls {
                    let args_val = match &tc.function.arguments {
                        ToolCallArguments::String(raw) => serde_json::from_str::<Value>(raw)
                            .unwrap_or_else(|_| Value::Object(Map::new())),
                        ToolCallArguments::Value(v) => v.clone(),
                    };
                    let mut entry = json!({
                        "function": {
                            "name": tc.function.name,
                            "arguments": args_val,
                        }
                    });
                    if let Some(id) = &tc.id {
                        entry["id"] = json!(id);
                    }
                    formatted.push(entry);
                }
                msg["tool_calls"] = Value::Array(formatted);
            }
            ollama_messages.push(msg);
        }

        let mut payload = json!({
            "model": self.model,
            "messages": ollama_messages,
            "stream": stream,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": options.and_then(|o| o.temperature).unwrap_or(0.1),
                "repeat_penalty": options.and_then(|o| o.repeat_penalty).unwrap_or(1.1),
                "num_predict": options.and_then(|o| o.max_tokens).unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS),
            }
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

        let supports_thinking = self.get_capabilities().is_some_and(|c| c.supports_thinking);
        if supports_thinking {
            if let Some(thinking) = options.and_then(|o| o.thinking.as_ref()) {
                let flag = match thinking {
                    ThinkingOption::Enabled(b) => Some(*b),
                    ThinkingOption::Config {
                        kind,
                        budget_tokens,
                        ..
                    } => {
                        if kind.as_deref() == Some("disabled") || *budget_tokens == Some(0) {
                            Some(false)
                        } else if kind.as_deref() == Some("enabled") {
                            Some(true)
                        } else {
                            None
                        }
                    }
                };
                if let Some(think) = flag {
                    payload["think"] = json!(think);
                }
            }
        }

        Ok(payload)
    }

    async fn chat_non_streaming(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinitionSchema],
        options: Option<&ChatOptions>,
        start: Instant,
    ) -> Result<ChatProviderResponse, ProviderError> {
        let payload = self.build_request_body(messages, tools, options, false)?;
        let url = format!("{}/api/chat", self.host);
        let mut req = self.client.post(&url).json(&payload);
        if let Some(ms) = options.and_then(|o| o.timeout_ms) {
            req = req.timeout(Duration::from_millis(ms));
        }

        let res = req.send().await.map_err(|e| {
            if e.is_timeout() {
                ProviderError::Timeout(options.and_then(|o| o.timeout_ms).unwrap_or(0))
            } else {
                ProviderError::Transport(format!("Ollama request failed: {e}"))
            }
        })?;
        if !res.status().is_success() {
            let status = res.status().as_u16();
            let err_text = res.text().await.unwrap_or_default();
            return Err(ProviderError::Request(format!(
                "Ollama API error ({status}): {err_text}"
            )));
        }

        let data: Value = res.json().await.map_err(|e| {
            ProviderError::MalformedResponse(format!("Ollama JSON parse error: {e}"))
        })?;

        let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
        let msg = data.get("message");
        let content = msg
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let reasoning_content = msg
            .and_then(|m| m.get("thinking"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let mut tool_calls = extract_ollama_tool_calls(msg)?;
        let mut cleaned_content = content;
        if tool_calls.is_empty() {
            let extracted = extract_tool_calls(&cleaned_content);
            if extracted.has_tool_calls {
                tool_calls = extracted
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
                cleaned_content = extracted.cleaned_text;
            }
        }

        let prompt_tokens = data
            .get("prompt_eval_count")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let completion_tokens = data.get("eval_count").and_then(Value::as_u64).unwrap_or(0);
        let prompt_eval_ns = data
            .get("prompt_eval_duration")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let eval_ns = data
            .get("eval_duration")
            .and_then(Value::as_u64)
            .unwrap_or(0);

        let usage = build_ollama_usage(
            prompt_tokens,
            completion_tokens,
            prompt_eval_ns,
            eval_ns,
            duration_ms,
        );

        Ok(ChatProviderResponse {
            content: cleaned_content,
            reasoning_content,
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            stop_reason: data
                .get("done_reason")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .or_else(|| Some("stop".to_string())),
            usage: Some(usage),
        })
    }
}

fn strip_data_url_prefix(url: &str) -> &str {
    if let Some(rest) = url.strip_prefix("data:") {
        if rest.to_ascii_lowercase().starts_with("image/") {
            if let Some(marker) = rest.find(";base64,") {
                return &rest[marker + 8..];
            }
        }
    }
    url
}

fn extract_ollama_tool_calls(
    message: Option<&Value>,
) -> Result<Vec<ProviderToolCall>, ProviderError> {
    let Some(items) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(func) = item.get("function") else {
            continue;
        };
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let args: Map<String, Value> = match func.get("arguments") {
            Some(Value::Object(map)) => map.clone(),
            Some(Value::String(s)) => {
                crate::providers::openai_compatible::parse_json_object_args(s, name)?
            }
            Some(Value::Null) | None => Map::new(),
            Some(other) => {
                return Err(ProviderError::MalformedResponse(format!(
                    "Ollama tool call '{name}' arguments must be a JSON object, got {other}"
                )));
            }
        };
        out.push(ProviderToolCall {
            id: item
                .get("id")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            call_type: Some("function".to_string()),
            function: ProviderToolCallFunction {
                name: name.to_string(),
                arguments: args,
            },
            thought_signature: None,
            thought_signature_snake: None,
        });
    }
    Ok(out)
}

fn build_ollama_usage(
    prompt_tokens: u64,
    completion_tokens: u64,
    prompt_eval_ns: u64,
    eval_ns: u64,
    duration_ms: f64,
) -> ProviderUsage {
    let tps = if eval_ns > 0 {
        completion_tokens as f64 / (eval_ns as f64 / 1e9)
    } else if completion_tokens > 0 && duration_ms > 0.0 {
        completion_tokens as f64 / (duration_ms / 1000.0)
    } else {
        0.0
    };
    let prefill_tps = if prompt_eval_ns > 0 && prompt_tokens > 0 {
        Some(round_one_decimal(
            prompt_tokens as f64 / (prompt_eval_ns as f64 / 1e9),
        ))
    } else {
        None
    };
    let prompt_ms = (prompt_eval_ns > 0).then(|| (prompt_eval_ns as f64 / 1e6).round());
    let predicted_ms = (eval_ns > 0).then(|| (eval_ns as f64 / 1e6).round());

    ProviderUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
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

impl LlmProvider for OllamaProvider {
    fn get_model(&self) -> &str {
        &self.model
    }

    fn set_model(&mut self, model: String) {
        self.model = model;
    }

    fn is_healthy(&self) -> ProviderFuture<'_, bool> {
        Box::pin(async move {
            let url = format!("{}/api/tags", self.host);
            let res = self
                .client
                .get(&url)
                .timeout(Duration::from_millis(4000))
                .send()
                .await;
            Ok(res.is_ok_and(|r| r.status().is_success()))
        })
    }

    fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
        Box::pin(async move {
            let url = format!("{}/api/tags", self.host);
            let Ok(res) = self
                .client
                .get(&url)
                .timeout(Duration::from_millis(4000))
                .send()
                .await
            else {
                return Ok(Vec::new());
            };
            if !res.status().is_success() {
                return Ok(Vec::new());
            }
            let Ok(data) = res.json::<Value>().await else {
                return Ok(Vec::new());
            };
            let models = data
                .get("models")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|m| {
                            m.get("name")
                                .and_then(Value::as_str)
                                .map(ToString::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default();
            Ok(models)
        })
    }

    fn get_capabilities(&self) -> Option<ModelCapabilities> {
        Some(ModelCapabilities {
            supports_tool_calling: true,
            supports_streaming: true,
            supports_structured_output: false,
            supports_thinking: self.model.contains("r1") || self.model.contains("thinking"),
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

    fn chat<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        tools: &'a [ToolDefinitionSchema],
        on_token: Option<TokenCallback>,
        options: Option<&'a ChatOptions>,
    ) -> ProviderFuture<'a, ChatProviderResponse> {
        Box::pin(async move {
            let start = Instant::now();
            if let Some(callback) = on_token {
                let payload = self.build_request_body(messages, tools, options, true)?;
                let url = format!("{}/api/chat", self.host);
                let mut req = self.client.post(&url).json(&payload);
                if let Some(ms) = options.and_then(|o| o.timeout_ms) {
                    req = req.timeout(Duration::from_millis(ms));
                }

                let response = match req.send().await {
                    Ok(res) if res.status().is_success() => res,
                    Ok(res) => {
                        let status = res.status().as_u16();
                        let err_text = res.text().await.unwrap_or_default();
                        return Err(ProviderError::Request(format!(
                            "Ollama API error ({status}): {err_text}"
                        )));
                    }
                    Err(e) if e.is_timeout() => {
                        return Err(ProviderError::Timeout(
                            options.and_then(|o| o.timeout_ms).unwrap_or(0),
                        ));
                    }
                    Err(_) => {
                        return self
                            .chat_non_streaming(messages, tools, options, start)
                            .await;
                    }
                };

                let mut stream = response.bytes_stream();
                let mut decoder = SseLineDecoder::new();
                let mut full_content = String::new();
                let mut reasoning_content = String::new();
                let mut accumulated_calls: Vec<ProviderToolCall> = Vec::new();
                let mut prompt_tokens: u64 = 0;
                let mut completion_tokens: u64 = 0;
                let mut prompt_eval_ns: u64 = 0;
                let mut eval_ns: u64 = 0;
                let mut done_reason: Option<String> = None;
                let mut saw_any_chunk = false;

                let mut handle_line = |line: &str| -> Result<(), ProviderError> {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        return Ok(());
                    }
                    let Ok(chunk) = serde_json::from_str::<Value>(trimmed) else {
                        return Ok(());
                    };
                    saw_any_chunk = true;
                    if let Some(err_val) = chunk.get("error") {
                        let msg = err_val
                            .get("message")
                            .and_then(Value::as_str)
                            .or_else(|| err_val.as_str())
                            .unwrap_or("Unknown Ollama stream error");
                        return Err(ProviderError::Request(format!(
                            "Ollama stream error: {msg}"
                        )));
                    }
                    if let Some(msg) = chunk.get("message") {
                        if let Some(thinking) = msg.get("thinking").and_then(Value::as_str) {
                            if !thinking.is_empty() {
                                reasoning_content.push_str(thinking);
                                if let Some(on_r) = options.and_then(|o| o.on_reasoning.as_ref()) {
                                    on_r(thinking);
                                }
                            }
                        }
                        if let Some(text) = msg.get("content").and_then(Value::as_str) {
                            if !text.is_empty() {
                                full_content.push_str(text);
                                callback(text);
                            }
                        }
                        let calls = extract_ollama_tool_calls(Some(msg))?;
                        if !calls.is_empty() {
                            accumulated_calls.extend(calls);
                        }
                    }
                    if let Some(v) = chunk.get("prompt_eval_count").and_then(Value::as_u64) {
                        prompt_tokens = v;
                    }
                    if let Some(v) = chunk.get("eval_count").and_then(Value::as_u64) {
                        completion_tokens = v;
                    }
                    if let Some(v) = chunk.get("prompt_eval_duration").and_then(Value::as_u64) {
                        prompt_eval_ns = v;
                    }
                    if let Some(v) = chunk.get("eval_duration").and_then(Value::as_u64) {
                        eval_ns = v;
                    }
                    if let Some(reason) = chunk.get("done_reason").and_then(Value::as_str) {
                        done_reason = Some(reason.to_string());
                    }
                    Ok(())
                };

                while let Some(chunk_res) = stream.next().await {
                    let bytes = match chunk_res {
                        Ok(b) => b,
                        Err(e) if !saw_any_chunk && !e.is_timeout() => {
                            return self
                                .chat_non_streaming(messages, tools, options, start)
                                .await;
                        }
                        Err(e) if e.is_timeout() => {
                            return Err(ProviderError::Timeout(
                                options.and_then(|o| o.timeout_ms).unwrap_or(0),
                            ));
                        }
                        Err(e) => {
                            return Err(ProviderError::Transport(format!(
                                "Ollama NDJSON stream read error: {e}"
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
                let mut cleaned_content = full_content;
                if accumulated_calls.is_empty() {
                    let extracted = extract_tool_calls(&cleaned_content);
                    if extracted.has_tool_calls {
                        accumulated_calls = extracted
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
                        cleaned_content = extracted.cleaned_text;
                    }
                }

                return Ok(ChatProviderResponse {
                    content: cleaned_content,
                    reasoning_content: (!reasoning_content.is_empty()).then_some(reasoning_content),
                    tool_calls: (!accumulated_calls.is_empty()).then_some(accumulated_calls),
                    stop_reason: done_reason.or_else(|| Some("stop".to_string())),
                    usage: Some(build_ollama_usage(
                        prompt_tokens,
                        completion_tokens,
                        prompt_eval_ns,
                        eval_ns,
                        duration_ms,
                    )),
                });
            }

            self.chat_non_streaming(messages, tools, options, start)
                .await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChatImage, MessageRole};
    use std::sync::{Arc, Mutex};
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
    async fn ollama_tags_health_and_available_models() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let (req_line, _) = read_request(&mut sock).await;
                assert!(req_line.contains("/api/tags"));
                let body = json!({
                    "models": [
                        { "name": "qwen3.6:35b-a3b" },
                        { "name": "deepseek-r1:14b" }
                    ]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let provider = OllamaProvider::new(
            "qwen3.6:35b-a3b",
            Some(format!("http://127.0.0.1:{port}")),
            16_384,
        );
        assert!(provider.is_healthy().await.expect("health"));
        let models = provider.get_available_models().await.expect("models");
        assert_eq!(models, vec!["qwen3.6:35b-a3b", "deepseek-r1:14b"]);
        server.await.expect("server");
    }

    #[tokio::test]
    async fn ollama_streams_ndjson_thinking_content_tool_calls_and_timings() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let captured = Arc::new(Mutex::new(Value::Null));
        let cap_clone = Arc::clone(&captured);

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let (_, body) = read_request(&mut sock).await;
            *cap_clone.lock().expect("lock") = serde_json::from_str(&body).expect("json");

            let lines = [
                json!({ "message": { "role": "assistant", "thinking": "Let me check. ", "content": "" }, "done": false }),
                json!({ "message": { "role": "assistant", "content": "Opening " }, "done": false }),
                json!({
                    "message": {
                        "role": "assistant",
                        "content": "file.",
                        "tool_calls": [{ "function": { "name": "view_file", "arguments": { "path": "a.rs" } } }]
                    },
                    "done": false
                }),
                json!({
                    "done": true,
                    "done_reason": "stop",
                    "prompt_eval_count": 100,
                    "prompt_eval_duration": 500_000_000u64,
                    "eval_count": 50,
                    "eval_duration": 1_000_000_000u64
                }),
            ];
            let mut body = String::new();
            for line in lines {
                body.push_str(&format!("{line}\n"));
            }
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.expect("write");
        });

        let provider = OllamaProvider::new(
            "deepseek-r1:14b",
            Some(format!("http://127.0.0.1:{port}")),
            32_768,
        );
        let streamed = Arc::new(Mutex::new(String::new()));
        let sc = Arc::clone(&streamed);
        let reasoned = Arc::new(Mutex::new(String::new()));
        let rc = Arc::clone(&reasoned);

        let msgs = vec![ChatMessage {
            role: MessageRole::User,
            content: "Inspect screenshot".to_string(),
            images: Some(vec![ChatImage {
                url: "data:image/png;base64,AAAA".to_string(),
                name: Some("s.png".to_string()),
            }]),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
        let opts = ChatOptions {
            thinking: Some(ThinkingOption::Enabled(true)),
            on_reasoning: Some(Arc::new(move |r| rc.lock().expect("lock").push_str(r))),
            ..Default::default()
        };

        let res = provider
            .chat(
                &msgs,
                &[],
                Some(Arc::new(move |t| sc.lock().expect("lock").push_str(t))),
                Some(&opts),
            )
            .await
            .expect("stream ok");
        server.await.expect("server");

        let body = captured.lock().expect("lock");
        assert_eq!(body["options"]["num_ctx"], 32_768);
        assert_eq!(body["think"], true);
        assert_eq!(body["messages"][0]["images"], json!(["AAAA"]));

        assert_eq!(*streamed.lock().expect("lock"), "Opening file.");
        assert_eq!(*reasoned.lock().expect("lock"), "Let me check. ");
        assert_eq!(res.content, "Opening file.");
        assert_eq!(res.reasoning_content.as_deref(), Some("Let me check. "));
        let tcs = res.tool_calls.expect("tool calls");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name, "view_file");
        assert_eq!(tcs[0].function.arguments["path"], "a.rs");
        let usage = res.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 50);
        assert_eq!(usage.prefill_tokens_per_second, Some(200.0));
        assert_eq!(usage.tokens_per_second, 50.0);
        assert_eq!(usage.prompt_ms, Some(500.0));
        assert_eq!(usage.predicted_ms, Some(1000.0));
    }

    #[test]
    fn ollama_gates_think_preserves_ids_and_rejects_malformed_response_args() {
        let provider = OllamaProvider::new(
            "llama3:8b",
            Some("http://127.0.0.1:11434".to_string()),
            8192,
        );
        let msgs = vec![ChatMessage {
            role: MessageRole::Assistant,
            content: String::new(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: Some(vec![crate::types::ToolCall {
                id: Some("call_abc".to_string()),
                call_type: Some("function".to_string()),
                function: crate::types::ToolCallFunction {
                    name: "view_file".to_string(),
                    arguments: ToolCallArguments::String("{not json".to_string()),
                },
            }]),
        }];
        let opts = ChatOptions {
            thinking: Some(ThinkingOption::Enabled(true)),
            ..Default::default()
        };
        let payload = provider
            .build_request_body(&msgs, &[], Some(&opts), false)
            .expect("historical malformed args must not brick request");
        assert!(
            payload.get("think").is_none(),
            "think must be gated on capability"
        );
        assert_eq!(payload["messages"][0]["tool_calls"][0]["id"], "call_abc");

        let bad_msg = json!({
            "tool_calls": [{
                "id": "t1",
                "function": { "name": "view_file", "arguments": "{broken" }
            }]
        });
        assert!(extract_ollama_tool_calls(Some(&bad_msg)).is_err());
    }

    #[tokio::test]
    async fn ollama_stream_inline_error_and_malformed_tool_args_fail() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept 1");
            let _ = read_request(&mut sock).await;
            let body1 = "{\"error\":\"model crashed\"}\n";
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body1}",
                body1.len()
            );
            sock.write_all(resp1.as_bytes()).await.expect("write 1");

            let (mut sock, _) = listener.accept().await.expect("accept 2");
            let _ = read_request(&mut sock).await;
            let body2 = "{\"message\":{\"tool_calls\":[{\"id\":\"t1\",\"function\":{\"name\":\"view_file\",\"arguments\":\"{broken\"}}]},\"done\":true}\n";
            let resp2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body2}",
                body2.len()
            );
            sock.write_all(resp2.as_bytes()).await.expect("write 2");
        });

        let provider =
            OllamaProvider::new("llama3:8b", Some(format!("http://127.0.0.1:{port}")), 8192);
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
            .expect_err("inline NDJSON error must fail");
        assert!(err1.to_string().contains("model crashed"), "got: {err1}");

        let err2 = provider
            .chat(&msgs, &[], Some(cb), None)
            .await
            .expect_err("malformed streaming tool args must fail");
        assert!(err2.to_string().contains("view_file"), "got: {err2}");

        server.await.expect("server");
    }
}

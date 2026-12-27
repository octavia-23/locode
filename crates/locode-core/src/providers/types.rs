//! Provider request/response types, usage statistics, model capabilities,
//! streaming event chunks, and provider trait definitions.
//!
//! Faithful port of `src/providers/types.ts`.

use crate::types::{ChatMessage, ToolDefinitionSchema};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// Boxed future returned by provider trait methods (no extra `async-trait` dep).
pub type ProviderFuture<'a, T> =
    Pin<Box<dyn Future<Output = Result<T, ProviderError>> + Send + 'a>>;

/// Error surfaced by LLM provider operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProviderError {
    #[error("provider request failed: {0}")]
    Request(String),
    #[error("provider transport error: {0}")]
    Transport(String),
    #[error("provider response malformed: {0}")]
    MalformedResponse(String),
    #[error("provider request timed out after {0}ms")]
    Timeout(u64),
    #[error("provider request cancelled")]
    Cancelled,
    #[error("provider does not support this operation: {0}")]
    Unsupported(String),
}

/// Normalized tool call emitted in a provider response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderToolCallFunction {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// Tool call item attached to [`ChatProviderResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    pub function: ProviderToolCallFunction,
    #[serde(
        rename = "thoughtSignature",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub thought_signature: Option<String>,
    #[serde(
        rename = "thought_signature",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub thought_signature_snake: Option<String>,
}

/// Token usage, prompt-cache, and timing telemetry returned by a provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub duration_ms: f64,
    pub tokens_per_second: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tokens_per_second: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
}

/// Complete response from a single LLM chat turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatProviderResponse {
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(
        rename = "tool_calls",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub tool_calls: Option<Vec<ProviderToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ProviderUsage>,
}

/// Tool selection strategy for chat requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
}

/// Thinking configuration passed to reasoning-capable providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ThinkingOption {
    Enabled(bool),
    Config {
        #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
        kind: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        budget_tokens: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<String>,
    },
}

/// Callback invoked for streamed reasoning tokens.
pub type ReasoningCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Callback invoked for streamed content tokens.
pub type TokenCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Optional generation parameters passed to a provider chat call.
#[derive(Clone, Default)]
pub struct ChatOptions {
    pub tool_choice: Option<ToolChoice>,
    pub max_tokens: Option<u32>,
    pub repeat_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub temperature: Option<f64>,
    pub grammar: Option<String>,
    pub timeout_ms: Option<u64>,
    pub on_reasoning: Option<ReasoningCallback>,
    pub thinking: Option<ThinkingOption>,
}

impl std::fmt::Debug for ChatOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatOptions")
            .field("tool_choice", &self.tool_choice)
            .field("max_tokens", &self.max_tokens)
            .field("repeat_penalty", &self.repeat_penalty)
            .field("presence_penalty", &self.presence_penalty)
            .field("frequency_penalty", &self.frequency_penalty)
            .field("temperature", &self.temperature)
            .field("grammar", &self.grammar)
            .field("timeout_ms", &self.timeout_ms)
            .field("has_on_reasoning", &self.on_reasoning.is_some())
            .field("thinking", &self.thinking)
            .finish()
    }
}

/// Capability matrix describing a model/provider pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCapabilities {
    pub supports_tool_calling: bool,
    pub supports_streaming: bool,
    pub supports_structured_output: bool,
    pub supports_thinking: bool,
    pub supports_usage_reporting: bool,
    pub max_context_tokens: u32,
    pub max_output_tokens: u32,
    pub default_output_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_million_input_tokens: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_million_output_tokens: Option<f64>,
}

/// Discriminator for streaming response events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamChunkType {
    TextDelta,
    ToolCallDelta,
    ThoughtDelta,
    Usage,
    Done,
    Error,
}

/// Incremental tool-call fragment within a [`ModelStreamChunk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamToolCallDelta {
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments_delta: Option<String>,
}

/// Minimal token usage payload emitted during streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

/// Single event yielded by a streaming LLM call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelStreamChunk {
    #[serde(rename = "type")]
    pub chunk_type: StreamChunkType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call: Option<StreamToolCallDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<StreamUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Normalized request passed to streaming providers.
#[derive(Debug, Clone)]
pub struct NormalizedModelRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<ToolDefinitionSchema>>,
    pub options: Option<ChatOptions>,
}

/// Context and output limits optionally reported by a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelLimits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
}

/// Unified interface implemented by all local and cloud LLM providers.
pub trait LlmProvider: Send + Sync {
    fn get_model(&self) -> &str;
    fn set_model(&mut self, model: String);
    fn is_healthy(&self) -> ProviderFuture<'_, bool>;
    fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>>;
    fn chat<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        tools: &'a [ToolDefinitionSchema],
        on_token: Option<TokenCallback>,
        options: Option<&'a ChatOptions>,
    ) -> ProviderFuture<'a, ChatProviderResponse>;

    fn get_capabilities(&self) -> Option<ModelCapabilities> {
        None
    }

    fn get_num_ctx(&self) -> Option<u32> {
        None
    }

    fn set_num_ctx(&mut self, _num_ctx: u32) {}

    fn get_model_limits(&self) -> Option<ModelLimits> {
        None
    }
}

/// Infers default [`ModelCapabilities`] from a model identifier and optional context size.
///
/// Mirrors `getDefaultCapabilities` in `src/providers/types.ts`.
pub fn get_default_capabilities(model: &str, num_ctx: Option<u32>) -> ModelCapabilities {
    let m = model.to_ascii_lowercase();
    let is_cloud = m.starts_with("gemini")
        || m.starts_with("claude")
        || m.starts_with("gpt-")
        || m.starts_with("o1")
        || m.starts_with("o3")
        || m.contains("groq");

    let valid_ctx = num_ctx.filter(|&c| c > 0);
    let mut max_context = valid_ctx.unwrap_or(if is_cloud { 128_000 } else { 32_768 });
    let mut max_output = 8_192;

    if m.starts_with("gemini") {
        max_context = valid_ctx.unwrap_or(1_048_576);
        max_output = 8_192;
    } else if m.starts_with("claude") {
        max_context = valid_ctx.unwrap_or(200_000);
        max_output = 8_192;
    } else if m.contains("35b") || m.contains("a3b") {
        max_context = valid_ctx.unwrap_or(262_144);
        max_output = 4_096;
    }

    ModelCapabilities {
        supports_tool_calling: true,
        supports_streaming: true,
        supports_structured_output: is_cloud,
        supports_thinking: m.contains("o1")
            || m.contains("o3")
            || m.contains("r1")
            || m.contains("thinking")
            || m.contains("3.8"),
        supports_usage_reporting: true,
        max_context_tokens: max_context,
        max_output_tokens: max_output,
        default_output_tokens: if is_cloud { 8_192 } else { 4_096 },
        cost_per_million_input_tokens: None,
        cost_per_million_output_tokens: None,
    }
}

/// Returns explicit capabilities from `provider`, falling back to [`get_default_capabilities`].
pub fn get_model_capabilities(provider: &dyn LlmProvider) -> ModelCapabilities {
    if let Some(caps) = provider.get_capabilities() {
        return caps;
    }
    get_default_capabilities(provider.get_model(), provider.get_num_ctx())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubProvider {
        model: String,
        num_ctx: Option<u32>,
        caps: Option<ModelCapabilities>,
    }

    impl LlmProvider for StubProvider {
        fn get_model(&self) -> &str {
            &self.model
        }
        fn set_model(&mut self, model: String) {
            self.model = model;
        }
        fn is_healthy(&self) -> ProviderFuture<'_, bool> {
            Box::pin(async { Ok(true) })
        }
        fn get_available_models(&self) -> ProviderFuture<'_, Vec<String>> {
            let m = self.model.clone();
            Box::pin(async move { Ok(vec![m]) })
        }
        fn chat<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _tools: &'a [ToolDefinitionSchema],
            _on_token: Option<TokenCallback>,
            _options: Option<&'a ChatOptions>,
        ) -> ProviderFuture<'a, ChatProviderResponse> {
            Box::pin(async {
                Ok(ChatProviderResponse {
                    content: "ok".to_string(),
                    reasoning_content: None,
                    tool_calls: None,
                    stop_reason: Some("stop".to_string()),
                    usage: None,
                })
            })
        }
        fn get_capabilities(&self) -> Option<ModelCapabilities> {
            self.caps.clone()
        }
        fn get_num_ctx(&self) -> Option<u32> {
            self.num_ctx
        }
    }

    #[test]
    fn default_capabilities_match_ts_heuristics() {
        let gemini = get_default_capabilities("gemini-2.5-pro", None);
        assert_eq!(gemini.max_context_tokens, 1_048_576);
        assert_eq!(gemini.max_output_tokens, 8_192);
        assert!(gemini.supports_structured_output);
        assert_eq!(gemini.default_output_tokens, 8_192);

        let claude = get_default_capabilities("claude-3-7-sonnet", None);
        assert_eq!(claude.max_context_tokens, 200_000);
        assert!(claude.supports_structured_output);

        let moe = get_default_capabilities("Qwen3.6-35B-A3B", None);
        assert_eq!(moe.max_context_tokens, 262_144);
        assert_eq!(moe.max_output_tokens, 4_096);
        assert!(!moe.supports_structured_output);

        let thinking = get_default_capabilities("deepseek-r1", Some(16_384));
        assert_eq!(thinking.max_context_tokens, 16_384);
        assert!(thinking.supports_thinking);

        let o3 = get_default_capabilities("o3-mini", None);
        assert!(o3.supports_thinking);
        assert_eq!(o3.max_context_tokens, 128_000);

        let local = get_default_capabilities("lfm", Some(0));
        assert_eq!(local.max_context_tokens, 32_768);
        assert_eq!(local.default_output_tokens, 4_096);
        assert!(!local.supports_structured_output);
    }

    #[test]
    fn get_model_capabilities_prefers_explicit_then_fallback() {
        let custom = ModelCapabilities {
            supports_tool_calling: true,
            supports_streaming: false,
            supports_structured_output: false,
            supports_thinking: true,
            supports_usage_reporting: true,
            max_context_tokens: 65_536,
            max_output_tokens: 2_048,
            default_output_tokens: 1_024,
            cost_per_million_input_tokens: Some(1.5),
            cost_per_million_output_tokens: Some(6.0),
        };
        let p_custom = StubProvider {
            model: "custom".to_string(),
            num_ctx: Some(8_192),
            caps: Some(custom.clone()),
        };
        assert_eq!(get_model_capabilities(&p_custom), custom);

        let p_fallback = StubProvider {
            model: "claude-sonnet".to_string(),
            num_ctx: Some(100_000),
            caps: None,
        };
        let resolved = get_model_capabilities(&p_fallback);
        assert_eq!(resolved.max_context_tokens, 100_000);
        assert!(resolved.supports_structured_output);
    }

    #[test]
    fn stream_chunk_and_usage_serde_roundtrip() {
        let chunk = ModelStreamChunk {
            chunk_type: StreamChunkType::ToolCallDelta,
            text: None,
            tool_call: Some(StreamToolCallDelta {
                index: 0,
                id: Some("call_1".to_string()),
                name: Some("view_file".to_string()),
                arguments_delta: Some("{\"path\":".to_string()),
            }),
            thought: None,
            usage: None,
            stop_reason: None,
            error: None,
        };
        let val = serde_json::to_value(&chunk).expect("serialize chunk");
        assert_eq!(val["type"], "tool_call_delta");
        assert_eq!(val["toolCall"]["argumentsDelta"], "{\"path\":");
        let decoded: ModelStreamChunk = serde_json::from_value(val).expect("deserialize chunk");
        assert_eq!(decoded, chunk);

        let usage = ProviderUsage {
            prompt_tokens: 120,
            completion_tokens: 45,
            total_tokens: 165,
            duration_ms: 1234.5,
            tokens_per_second: 36.4,
            prefill_tokens_per_second: Some(412.0),
            prompt_ms: Some(291.2),
            predicted_ms: Some(943.3),
            cache_read_tokens: Some(80),
            cache_creation_tokens: Some(0),
            reasoning_tokens: Some(12),
        };
        let json = serde_json::to_string(&usage).expect("serialize usage");
        let decoded_usage: ProviderUsage = serde_json::from_str(&json).expect("deserialize usage");
        assert_eq!(decoded_usage, usage);
    }

    #[test]
    fn thinking_option_bool_and_config_roundtrip() {
        let b: ThinkingOption = serde_json::from_str("true").expect("bool");
        assert_eq!(b, ThinkingOption::Enabled(true));

        let c: ThinkingOption =
            serde_json::from_str(r#"{"type":"enabled","budget_tokens":4096,"effort":"high"}"#)
                .expect("config");
        assert_eq!(
            c,
            ThinkingOption::Config {
                kind: Some("enabled".to_string()),
                budget_tokens: Some(4096),
                effort: Some("high".to_string()),
            }
        );
    }
}

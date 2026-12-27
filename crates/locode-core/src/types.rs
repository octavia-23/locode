//! Core domain types shared across Locode crates.
//!
//! Faithful port of `src/types.ts`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// JSON-schema property describing a tool parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolParameterProperty {
    #[serde(rename = "type")]
    pub param_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(rename = "enum", default, skip_serializing_if = "Option::is_none")]
    pub enum_values: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items: Option<Box<ToolParameterProperty>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub properties: Option<BTreeMap<String, ToolParameterProperty>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required: Option<Vec<String>>,
}

/// Top-level JSON schema object for tool parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolParameters {
    #[serde(rename = "type")]
    pub schema_type: String,
    pub properties: BTreeMap<String, ToolParameterProperty>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required: Option<Vec<String>>,
}

impl Default for ToolParameters {
    fn default() -> Self {
        Self {
            schema_type: "object".to_string(),
            properties: BTreeMap::new(),
            required: None,
        }
    }
}

/// Serializable metadata for a tool definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinitionSchema {
    pub name: String,
    pub description: String,
    pub parameters: ToolParameters,
}

/// Result returned by executing a tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResult {
    pub result: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
}

/// Image attachment included on a chat message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatImage {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Role of a message in chat history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Arguments carried by a tool call: either a parsed JSON object/value or a raw JSON string.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolCallArguments {
    String(String),
    Value(Value),
}

/// Function invocation descriptor within a tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: ToolCallArguments,
}

/// Single tool call emitted by an assistant message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    pub function: ToolCallFunction,
}

/// Message exchanged with an LLM provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: MessageRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<ChatImage>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// Supported LLM provider identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderType {
    Ollama,
    Openai,
    Lmstudio,
    Vllm,
    Llamacpp,
    Gemini,
    Anthropic,
    Openrouter,
    Groq,
    Nim,
    Nvidia,
    Apinex,
}

impl ProviderType {
    pub const ALL: &'static [ProviderType] = &[
        ProviderType::Ollama,
        ProviderType::Openai,
        ProviderType::Lmstudio,
        ProviderType::Vllm,
        ProviderType::Llamacpp,
        ProviderType::Gemini,
        ProviderType::Anthropic,
        ProviderType::Openrouter,
        ProviderType::Groq,
        ProviderType::Nim,
        ProviderType::Nvidia,
        ProviderType::Apinex,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            ProviderType::Ollama => "ollama",
            ProviderType::Openai => "openai",
            ProviderType::Lmstudio => "lmstudio",
            ProviderType::Vllm => "vllm",
            ProviderType::Llamacpp => "llamacpp",
            ProviderType::Gemini => "gemini",
            ProviderType::Anthropic => "anthropic",
            ProviderType::Openrouter => "openrouter",
            ProviderType::Groq => "groq",
            ProviderType::Nim => "nim",
            ProviderType::Nvidia => "nvidia",
            ProviderType::Apinex => "apinex",
        }
    }

    /// Returns true if this provider sends prompts to a remote cloud API.
    pub const fn is_cloud(self) -> bool {
        matches!(
            self,
            ProviderType::Openai
                | ProviderType::Gemini
                | ProviderType::Anthropic
                | ProviderType::Openrouter
                | ProviderType::Groq
                | ProviderType::Nim
                | ProviderType::Nvidia
                | ProviderType::Apinex
        )
    }
}

impl fmt::Display for ProviderType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing an unknown `ProviderType`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown provider type: {0}")]
pub struct ParseProviderTypeError(pub String);

impl FromStr for ProviderType {
    type Err = ParseProviderTypeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ollama" => Ok(ProviderType::Ollama),
            "openai" => Ok(ProviderType::Openai),
            "lmstudio" => Ok(ProviderType::Lmstudio),
            "vllm" => Ok(ProviderType::Vllm),
            "llamacpp" => Ok(ProviderType::Llamacpp),
            "gemini" => Ok(ProviderType::Gemini),
            "anthropic" => Ok(ProviderType::Anthropic),
            "openrouter" => Ok(ProviderType::Openrouter),
            "groq" => Ok(ProviderType::Groq),
            "nim" => Ok(ProviderType::Nim),
            "nvidia" => Ok(ProviderType::Nvidia),
            "apinex" => Ok(ProviderType::Apinex),
            other => Err(ParseProviderTypeError(other.to_string())),
        }
    }
}

/// Reasoning / thinking effort level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
    On,
}

impl ThinkingLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            ThinkingLevel::Off => "off",
            ThinkingLevel::Minimal => "minimal",
            ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
            ThinkingLevel::Xhigh => "xhigh",
            ThinkingLevel::Max => "max",
            ThinkingLevel::On => "on",
        }
    }
}

impl fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Agent operating role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentMode {
    Worker,
    Architect,
}

/// Progress snapshot emitted during long-running shell commands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CommandProgress {
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_output: Option<String>,
}

/// Serializable runtime context fields matching TS `AgentContext`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentContext {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fast_local: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub demo_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_checkpoints_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<ThinkingLevel>,
    pub cwd: String,
    pub auto_approve: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_test_edits: Option<bool>,
    pub model: String,
    pub ollama_host: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderType>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_base: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactive: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_project_mcp: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware_profile: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architect_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<AgentMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_config: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stagnation_thresholds: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_timeout_ms: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_type_roundtrip_all_variants() {
        assert_eq!(ProviderType::ALL.len(), 12);
        for provider in ProviderType::ALL {
            let serialized = serde_json::to_string(provider).expect("serialize provider");
            let deserialized: ProviderType =
                serde_json::from_str(&serialized).expect("deserialize provider");
            assert_eq!(deserialized, *provider);
            let parsed: ProviderType = provider.as_str().parse().expect("parse provider");
            assert_eq!(parsed, *provider);
        }
        assert!("unknown".parse::<ProviderType>().is_err());
    }

    #[test]
    fn provider_cloud_classification_matches_ts() {
        for p in [
            ProviderType::Openai,
            ProviderType::Gemini,
            ProviderType::Anthropic,
            ProviderType::Openrouter,
            ProviderType::Groq,
            ProviderType::Nim,
            ProviderType::Nvidia,
            ProviderType::Apinex,
        ] {
            assert!(p.is_cloud(), "{p} should be cloud");
        }
        for p in [
            ProviderType::Ollama,
            ProviderType::Lmstudio,
            ProviderType::Vllm,
            ProviderType::Llamacpp,
        ] {
            assert!(!p.is_cloud(), "{p} should be local");
        }
    }

    #[test]
    fn chat_message_and_tool_call_serde_roundtrip() {
        let msg = ChatMessage {
            role: MessageRole::Assistant,
            content: "Checking file".to_string(),
            images: Some(vec![ChatImage {
                url: "data:image/png;base64,AAAA".to_string(),
                name: Some("shot.png".to_string()),
            }]),
            name: None,
            tool_call_id: None,
            tool_calls: Some(vec![
                ToolCall {
                    id: Some("call_1".to_string()),
                    call_type: Some("function".to_string()),
                    function: ToolCallFunction {
                        name: "view_file".to_string(),
                        arguments: ToolCallArguments::String(r#"{"path":"README.md"}"#.to_string()),
                    },
                },
                ToolCall {
                    id: Some("call_2".to_string()),
                    call_type: Some("function".to_string()),
                    function: ToolCallFunction {
                        name: "list_dir".to_string(),
                        arguments: ToolCallArguments::Value(serde_json::json!({"path": "."})),
                    },
                },
            ]),
        };

        let json = serde_json::to_string(&msg).expect("serialize chat message");
        assert!(json.contains("\"role\":\"assistant\""));
        assert!(!json.contains("tool_call_id"));

        let decoded: ChatMessage = serde_json::from_str(&json).expect("deserialize chat message");
        assert_eq!(decoded, msg);
    }

    #[test]
    fn agent_context_camel_case_roundtrip() {
        let ctx = AgentContext {
            fast_local: Some(true),
            demo_file: None,
            session_dir: Some("/tmp/s".to_string()),
            file_checkpoints_only: Some(false),
            thinking_level: Some(ThinkingLevel::Off),
            cwd: "/repo".to_string(),
            auto_approve: false,
            allow_test_edits: Some(true),
            model: "qwen".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: Some(ProviderType::Llamacpp),
            api_base: None,
            api_key: None,
            num_ctx: Some(65536),
            interactive: Some(true),
            trust_project_mcp: Some(false),
            hardware_profile: None,
            architect_model: None,
            mode: Some(AgentMode::Worker),
            llama_config: None,
            stagnation_thresholds: None,
            max_output_tokens: Some(4096),
            reasoning_budget: Some(0),
            command_timeout_ms: Some(30_000),
        };

        let val = serde_json::to_value(&ctx).expect("serialize context");
        assert_eq!(val["autoApprove"], false);
        assert_eq!(val["ollamaHost"], "http://127.0.0.1:11434");
        assert_eq!(val["thinkingLevel"], "off");
        assert_eq!(val["numCtx"], 65536);
        assert_eq!(val["commandTimeoutMs"], 30_000);

        let decoded: AgentContext = serde_json::from_value(val).expect("deserialize context");
        assert_eq!(decoded, ctx);
    }

    #[test]
    fn tool_definition_schema_roundtrip() {
        let mut props = BTreeMap::new();
        props.insert(
            "path".to_string(),
            ToolParameterProperty {
                param_type: "string".to_string(),
                description: Some("Relative file path".to_string()),
                enum_values: None,
                items: None,
                properties: None,
                required: None,
            },
        );
        let schema = ToolDefinitionSchema {
            name: "view_file".to_string(),
            description: "Read a file".to_string(),
            parameters: ToolParameters {
                schema_type: "object".to_string(),
                properties: props,
                required: Some(vec!["path".to_string()]),
            },
        };
        let json = serde_json::to_string(&schema).expect("serialize tool schema");
        let decoded: ToolDefinitionSchema =
            serde_json::from_str(&json).expect("deserialize tool schema");
        assert_eq!(decoded, schema);
    }
}

//! Senior Architect diagnostic escalation engine.
//!
//! Faithful port of `src/agent/architect.ts` (`FP-S01`).

use crate::types::{ChatMessage, MessageRole};

/// System instruction sent to the Architect model during diagnostic escalation.
pub const ARCHITECT_SYSTEM_PROMPT: &str =
    "You are an authoritative Senior Systems Architect providing precise debugging plans.";

/// Provider-agnostic synchronous chat adapter for [`ArchitectEngine`].
pub trait ArchitectChatClient {
    fn chat(&self, messages: &[ChatMessage]) -> Result<String, String>;
}

/// Generates deep structural root-cause diagnoses when the worker model stalls
/// during automated verification repair.
pub struct ArchitectEngine;

impl ArchitectEngine {
    /// Builds the objective string passed to an isolated read-only Architect subagent.
    pub fn build_subagent_objective(command: &str) -> String {
        format!(
            "Analyze verification failure for command '{command}', inspect the referenced source files, and determine the root cause and surgical fix directive."
        )
    }

    /// Formats the diagnostic prompt matching `src/agent/architect.ts`.
    pub fn build_diagnosis_prompt(
        error_output: &str,
        command: &str,
        recent_messages: &[ChatMessage],
    ) -> String {
        let error_excerpt = truncate_chars(error_output, 2000);
        let recent_edits: Vec<&ChatMessage> = recent_messages
            .iter()
            .filter(|m| {
                m.role == MessageRole::Tool
                    || (m.role == MessageRole::Assistant && m.tool_calls.is_some())
            })
            .collect();
        let start = recent_edits.len().saturating_sub(6);
        let recent_summary = recent_edits[start..]
            .iter()
            .map(|m| {
                let role = match m.role {
                    MessageRole::System => "system",
                    MessageRole::User => "user",
                    MessageRole::Assistant => "assistant",
                    MessageRole::Tool => "tool",
                };
                format!("[{role}] {}", truncate_chars(&m.content, 300))
            })
            .collect::<Vec<_>>()
            .join("\n");

        format!(
            "You are the Lead Systems Architect in an elite software engineering team.\n\
The fast code editor model introduced changes that broke automated verification.\n\
The automated repair loop needs your senior diagnostic analysis to unblock the build.\n\
\n\
VERIFICATION COMMAND:\n\
`{command}`\n\
\n\
FAILURE STACK TRACE & COMPILER OUTPUT:\n\
```\n\
{error_excerpt}\n\
```\n\
\n\
RECENT ACTIONS TAKEN:\n\
{recent_summary}\n\
\n\
Provide an EXECUTIVE ARCHITECTURAL DIAGNOSIS with:\n\
1. ROOT CAUSE ANALYSIS: Exactly why the compiler or test is failing (type mismatch, missing export, async unhandled, broken import).\n\
2. AFFECTED CONTRACT: The specific file(s), line(s), and function signatures that must be reconciled.\n\
3. SURGICAL FIX DIRECTIVE: Exact instructions for the worker model on what to replace in 'edit_file'.\n\
\n\
Be authoritative, precise, and concise. Do NOT output conversational boilerplate."
        )
    }

    /// Builds the system + user message pair sent to the Architect provider.
    pub fn build_diagnosis_messages(
        error_output: &str,
        command: &str,
        recent_messages: &[ChatMessage],
    ) -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: MessageRole::System,
                content: ARCHITECT_SYSTEM_PROMPT.to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::User,
                content: Self::build_diagnosis_prompt(error_output, command, recent_messages),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ]
    }

    /// Runs diagnosis against `client`, trimming the response or returning an explicit
    /// error summary string matching `src/agent/architect.ts`.
    pub fn diagnose(
        error_output: &str,
        command: &str,
        recent_messages: &[ChatMessage],
        client: &dyn ArchitectChatClient,
    ) -> String {
        let messages = Self::build_diagnosis_messages(error_output, command, recent_messages);
        match client.chat(&messages) {
            Ok(content) => content.trim().to_string(),
            Err(err) => format!("Failed to generate architect diagnosis: {err}"),
        }
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ToolCall, ToolCallArguments, ToolCallFunction};
    use std::cell::RefCell;

    struct RecordingClient {
        seen_prompt: RefCell<String>,
        response: Result<String, String>,
    }

    impl ArchitectChatClient for RecordingClient {
        fn chat(&self, messages: &[ChatMessage]) -> Result<String, String> {
            let joined = messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            *self.seen_prompt.borrow_mut() = joined;
            self.response.clone()
        }
    }

    #[test]
    fn diagnose_formats_senior_diagnostic_directive() {
        let client = RecordingClient {
            seen_prompt: RefCell::new(String::new()),
            response: Ok("  ROOT CAUSE: Missing import in auth.ts\nAFFECTED CONTRACT: auth.ts and index.ts\nSURGICAL FIX: import { verifyToken } from \"./jwt.js\"  ".to_string()),
        };

        let recent = vec![
            ChatMessage {
                role: MessageRole::User,
                content: "ignored user message".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: MessageRole::Assistant,
                content: "editing auth.ts".to_string(),
                images: None,
                name: None,
                tool_call_id: None,
                tool_calls: Some(vec![ToolCall {
                    id: Some("c1".to_string()),
                    call_type: Some("function".to_string()),
                    function: ToolCallFunction {
                        name: "edit_file".to_string(),
                        arguments: ToolCallArguments::String("{}".to_string()),
                    },
                }]),
            },
            ChatMessage {
                role: MessageRole::Tool,
                content: "updated auth.ts".to_string(),
                images: None,
                name: None,
                tool_call_id: Some("c1".to_string()),
                tool_calls: None,
            },
        ];

        let plan = ArchitectEngine::diagnose(
            "TS2304: Cannot find name verifyToken",
            "npm run typecheck",
            &recent,
            &client,
        );

        assert!(plan.contains("ROOT CAUSE"));
        assert!(plan.contains("SURGICAL FIX"));
        assert!(!plan.starts_with(' '));
        assert!(!plan.ends_with(' '));

        let seen = client.seen_prompt.borrow();
        assert!(seen.contains("TS2304"));
        assert!(seen.contains("EXECUTIVE ARCHITECTURAL DIAGNOSIS"));
        assert!(seen.contains("[assistant] editing auth.ts"));
        assert!(seen.contains("[tool] updated auth.ts"));
        assert!(!seen.contains("ignored user message"));
    }

    #[test]
    fn diagnose_surfaces_client_errors_and_truncates_utf8_safely() {
        let client = RecordingClient {
            seen_prompt: RefCell::new(String::new()),
            response: Err("timeout".to_string()),
        };
        let huge_error = "é".repeat(2500);
        let res = ArchitectEngine::diagnose(&huge_error, "cargo test", &[], &client);
        assert_eq!(res, "Failed to generate architect diagnosis: timeout");
        assert!(client.seen_prompt.borrow().contains("cargo test"));
        assert!(ArchitectEngine::build_subagent_objective("cargo test").contains("cargo test"));
    }
}

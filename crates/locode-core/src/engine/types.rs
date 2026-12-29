//! Execution engine state and result contracts.
//!
//! Faithful port of `src/engine/types.ts` (`FP-S25`).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// High-level state machine state for an agent turn execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionState {
    Idle,
    Initializing,
    PromptProcessing,
    ModelQuerying,
    EvaluatingOutcome,
    ValidatingTools,
    RequestingPermissions,
    ExecutingTools,
    Verifying,
    Repairing,
    Recovering,
    Completed,
    Failed,
    Halted,
}

impl ExecutionState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Initializing => "initializing",
            Self::PromptProcessing => "prompt_processing",
            Self::ModelQuerying => "model_querying",
            Self::EvaluatingOutcome => "evaluating_outcome",
            Self::ValidatingTools => "validating_tools",
            Self::RequestingPermissions => "requesting_permissions",
            Self::ExecutingTools => "executing_tools",
            Self::Verifying => "verifying",
            Self::Repairing => "repairing",
            Self::Recovering => "recovering",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Halted => "halted",
        }
    }
}

/// Outcome of validating tool arguments against a tool's JSON schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolValidationResult {
    pub valid: bool,
    pub errors: Vec<String>,
}

/// Terminal durable outcome status for a dispatched tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DurableToolStatus {
    Success,
    ValidationFailed,
    PermissionDenied,
    ExecutionError,
    Blocked,
    Cancelled,
}

impl DurableToolStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::ValidationFailed => "validation_failed",
            Self::PermissionDenied => "permission_denied",
            Self::ExecutionError => "execution_error",
            Self::Blocked => "blocked",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Before/after content and hash record for a mutating file tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileChangeRecord {
    pub path: String,
    pub changed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_after: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash_before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash_after: Option<String>,
}

/// Durable structured record produced by dispatching a single tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DurableToolResult {
    pub call_id: String,
    pub tool_name: String,
    #[serde(default)]
    pub arguments: Map<String, Value>,
    pub status: DurableToolStatus,
    pub output: String,
    pub is_error: bool,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_changes: Option<FileChangeRecord>,
}

/// Result of evaluating whether a tool call is permitted to execute.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PermissionEvaluation {
    pub allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_prompt: Option<bool>,
}

/// Per-dispatch permission and runtime policy overrides.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolDispatchOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_approve: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_outside_workspace: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_network: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_available: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interactive: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorized_for_cloud: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_global_mutations: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_state_and_tool_status_roundtrip() {
        let states = [
            (ExecutionState::Idle, "\"idle\""),
            (ExecutionState::Initializing, "\"initializing\""),
            (ExecutionState::PromptProcessing, "\"prompt_processing\""),
            (ExecutionState::ModelQuerying, "\"model_querying\""),
            (ExecutionState::EvaluatingOutcome, "\"evaluating_outcome\""),
            (ExecutionState::ValidatingTools, "\"validating_tools\""),
            (
                ExecutionState::RequestingPermissions,
                "\"requesting_permissions\"",
            ),
            (ExecutionState::ExecutingTools, "\"executing_tools\""),
            (ExecutionState::Verifying, "\"verifying\""),
            (ExecutionState::Repairing, "\"repairing\""),
            (ExecutionState::Recovering, "\"recovering\""),
            (ExecutionState::Completed, "\"completed\""),
            (ExecutionState::Failed, "\"failed\""),
            (ExecutionState::Halted, "\"halted\""),
        ];
        for (state, expected) in states {
            let json = serde_json::to_string(&state).expect("serialize state");
            assert_eq!(json, expected);
            let decoded: ExecutionState = serde_json::from_str(&json).expect("deserialize state");
            assert_eq!(decoded, state);
        }

        let statuses = [
            (DurableToolStatus::Success, "\"success\""),
            (DurableToolStatus::ValidationFailed, "\"validation_failed\""),
            (DurableToolStatus::PermissionDenied, "\"permission_denied\""),
            (DurableToolStatus::ExecutionError, "\"execution_error\""),
            (DurableToolStatus::Blocked, "\"blocked\""),
            (DurableToolStatus::Cancelled, "\"cancelled\""),
        ];
        for (status, expected) in statuses {
            let json = serde_json::to_string(&status).expect("serialize status");
            assert_eq!(json, expected);
            let decoded: DurableToolStatus =
                serde_json::from_str(&json).expect("deserialize status");
            assert_eq!(decoded, status);
        }
    }

    #[test]
    fn durable_tool_result_camel_case_roundtrip() {
        let mut args = Map::new();
        args.insert("path".to_string(), Value::String("src/lib.rs".to_string()));
        let rec = DurableToolResult {
            call_id: "call_42".to_string(),
            tool_name: "edit_file".to_string(),
            arguments: args,
            status: DurableToolStatus::Success,
            output: "updated".to_string(),
            is_error: false,
            duration_ms: 17,
            file_changes: Some(FileChangeRecord {
                path: "src/lib.rs".to_string(),
                changed: true,
                content_before: Some("a".to_string()),
                content_after: Some("b".to_string()),
                hash_before: Some("h1".to_string()),
                hash_after: Some("h2".to_string()),
            }),
        };
        let val = serde_json::to_value(&rec).expect("serialize durable tool result");
        assert_eq!(val["callId"], "call_42");
        assert_eq!(val["toolName"], "edit_file");
        assert_eq!(val["isError"], false);
        assert_eq!(val["durationMs"], 17);
        assert_eq!(val["fileChanges"]["contentBefore"], "a");
        let decoded: DurableToolResult =
            serde_json::from_value(val).expect("deserialize durable tool result");
        assert_eq!(decoded, rec);
    }
}

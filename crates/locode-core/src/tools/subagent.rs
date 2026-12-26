//! Thin tool adapter for delegating isolated subtasks to specialized subagents.
//!
//! Faithful port of `src/tools/subagent.ts` (`FP-S52`).
//!
//! Exposes a clean [`SubagentExecutor`] trait and canonical `delegate_task` schema
//! so `crate::agent::subagents::SubagentRunner` plugs straight in without duplication.

use crate::types::{
    AgentContext, ToolDefinitionSchema, ToolParameterProperty, ToolParameters, ToolResult,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

pub const TOOL_NAME: &str = "delegate_task";
pub const DEFAULT_MAX_STEPS: u32 = 5;
pub const MIN_MAX_STEPS: u32 = 1;
pub const MAX_MAX_STEPS: u32 = 10;

/// Specialized role for an isolated subagent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubagentRole {
    Explorer,
    Architect,
    Verifier,
}

impl SubagentRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            SubagentRole::Explorer => "explorer",
            SubagentRole::Architect => "architect",
            SubagentRole::Verifier => "verifier",
        }
    }
}

impl fmt::Display for SubagentRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Tool call arguments for `delegate_task`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DelegateTaskArgs {
    pub role: SubagentRole,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
}

/// Request handed to a [`SubagentExecutor`] implementation.
#[derive(Debug, Clone)]
pub struct DelegateTaskRequest<'a> {
    pub role: SubagentRole,
    pub objective: &'a str,
    pub max_steps: Option<u32>,
    pub auto_approve: bool,
    pub context: &'a AgentContext,
}

/// Structured outcome returned by a subagent execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubagentOutcome {
    pub role: SubagentRole,
    pub summary: String,
    #[serde(default)]
    pub findings: Vec<String>,
    #[serde(default)]
    pub inspected_files: Vec<String>,
    #[serde(default)]
    pub suggested_actions: Vec<String>,
    pub steps_used: u32,
    pub duration_ms: u64,
}

/// Trait implemented by the subagent runner (`agent::subagents`).
pub trait SubagentExecutor {
    fn run_subagent(&self, req: DelegateTaskRequest<'_>) -> Result<SubagentOutcome, String>;
}

/// Canonical tool definition schema matching `src/tools/subagent.ts`.
pub fn delegate_task_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "role".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some(
                "Specialized role for the subagent: explorer (read-only search), architect (contract diagnosis), verifier (automated testing)."
                    .to_string(),
            ),
            enum_values: Some(vec![
                "explorer".to_string(),
                "architect".to_string(),
                "verifier".to_string(),
            ]),
            items: None,
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "prompt".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some(
                "Specific actionable objective or question for the subagent to investigate or solve."
                    .to_string(),
            ),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );
    properties.insert(
        "maxSteps".to_string(),
        ToolParameterProperty {
            param_type: "number".to_string(),
            description: Some(
                "Maximum turns allowed for the subagent (1-10, default: 5).".to_string(),
            ),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );

    ToolDefinitionSchema {
        name: TOOL_NAME.to_string(),
        description: "Delegates an isolated subtask to a specialized subagent (explorer, architect, verifier) with role-specific tool restrictions, bounded steps, and ephemeral context.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["role".to_string(), "prompt".to_string()]),
        },
    }
}

/// Formats a [`SubagentOutcome`] into the exact summary string returned to the parent model.
pub fn format_subagent_outcome(outcome: &SubagentOutcome) -> String {
    let mut parts = vec![
        format!(
            "[Subagent '{}' completed with {} steps in {}ms]",
            outcome.role, outcome.steps_used, outcome.duration_ms
        ),
        format!("Summary:\n{}", outcome.summary),
    ];

    if !outcome.findings.is_empty() {
        let lines = outcome
            .findings
            .iter()
            .map(|f| format!("- {f}"))
            .collect::<Vec<_>>()
            .join("\n");
        parts.push(format!("Key Findings:\n{lines}"));
    }

    if !outcome.inspected_files.is_empty() {
        parts.push(format!(
            "Inspected Files: {}",
            outcome.inspected_files.join(", ")
        ));
    }

    if !outcome.suggested_actions.is_empty() {
        let lines = outcome
            .suggested_actions
            .iter()
            .map(|a| format!("- {a}"))
            .collect::<Vec<_>>()
            .join("\n");
        parts.push(format!("Suggested Actions:\n{lines}"));
    }

    parts.join("\n\n")
}

/// Clamps requested `maxSteps` into `[1, 10]`, defaulting to `5`.
pub fn clamp_max_steps(max_steps: Option<u32>) -> u32 {
    max_steps
        .unwrap_or(DEFAULT_MAX_STEPS)
        .clamp(MIN_MAX_STEPS, MAX_MAX_STEPS)
}

/// Executes `delegate_task` through the supplied [`SubagentExecutor`].
pub fn execute_delegate_task<E: SubagentExecutor>(
    args: &DelegateTaskArgs,
    context: &AgentContext,
    executor: &E,
) -> ToolResult {
    let req = DelegateTaskRequest {
        role: args.role,
        objective: &args.prompt,
        max_steps: Some(clamp_max_steps(args.max_steps)),
        auto_approve: context.auto_approve,
        context,
    };

    match executor.run_subagent(req) {
        Ok(outcome) => ToolResult {
            result: format_subagent_outcome(&outcome),
            is_error: None,
        },
        Err(err) => ToolResult {
            result: format!("Subagent execution failed: {err}"),
            is_error: Some(true),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockExecutor {
        captured_max_steps: std::cell::Cell<Option<u32>>,
        captured_auto_approve: std::cell::Cell<bool>,
    }

    impl SubagentExecutor for MockExecutor {
        fn run_subagent(&self, req: DelegateTaskRequest<'_>) -> Result<SubagentOutcome, String> {
            self.captured_max_steps.set(req.max_steps);
            self.captured_auto_approve.set(req.auto_approve);
            Ok(SubagentOutcome {
                role: req.role,
                summary: format!("Handled: {}", req.objective),
                findings: vec!["Found root cause".to_string()],
                inspected_files: vec!["src/main.rs".to_string(), "src/lib.rs".to_string()],
                suggested_actions: vec!["Add regression test".to_string()],
                steps_used: 3,
                duration_ms: 42,
            })
        }
    }

    fn sample_context(auto_approve: bool) -> AgentContext {
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: ".".to_string(),
            auto_approve,
            allow_test_edits: None,
            model: "mock".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: None,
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
        }
    }

    #[test]
    fn schema_matches_ts_contract() {
        let schema = delegate_task_schema();
        assert_eq!(schema.name, "delegate_task");
        assert_eq!(
            schema.parameters.required.as_deref(),
            Some(&["role".to_string(), "prompt".to_string()][..])
        );
        let role = schema.parameters.properties.get("role").expect("role prop");
        assert_eq!(
            role.enum_values.as_deref(),
            Some(
                &[
                    "explorer".to_string(),
                    "architect".to_string(),
                    "verifier".to_string()
                ][..]
            )
        );
        assert!(schema.parameters.properties.contains_key("prompt"));
        assert!(schema.parameters.properties.contains_key("maxSteps"));
    }

    #[test]
    fn execute_formats_outcome_and_clamps_steps_and_inherits_approval() {
        let exec = MockExecutor {
            captured_max_steps: std::cell::Cell::new(None),
            captured_auto_approve: std::cell::Cell::new(true),
        };
        let ctx = sample_context(false);
        let res = execute_delegate_task(
            &DelegateTaskArgs {
                role: SubagentRole::Architect,
                prompt: "Diagnose state machine".to_string(),
                max_steps: Some(99),
            },
            &ctx,
            &exec,
        );
        assert_eq!(res.is_error, None);
        assert_eq!(exec.captured_max_steps.get(), Some(MAX_MAX_STEPS));
        assert!(!exec.captured_auto_approve.get());
        assert!(res
            .result
            .contains("[Subagent 'architect' completed with 3 steps in 42ms]"));
        assert!(res
            .result
            .contains("Summary:\nHandled: Diagnose state machine"));
        assert!(res.result.contains("Key Findings:\n- Found root cause"));
        assert!(res
            .result
            .contains("Inspected Files: src/main.rs, src/lib.rs"));
        assert!(res
            .result
            .contains("Suggested Actions:\n- Add regression test"));
    }

    #[test]
    fn clamp_max_steps_bounds_values() {
        assert_eq!(clamp_max_steps(None), 5);
        assert_eq!(clamp_max_steps(Some(0)), 1);
        assert_eq!(clamp_max_steps(Some(7)), 7);
        assert_eq!(clamp_max_steps(Some(50)), 10);
    }

    #[test]
    fn execute_propagates_errors() {
        struct FailExec;
        impl SubagentExecutor for FailExec {
            fn run_subagent(
                &self,
                _req: DelegateTaskRequest<'_>,
            ) -> Result<SubagentOutcome, String> {
                Err("approval unavailable".to_string())
            }
        }
        let res = execute_delegate_task(
            &DelegateTaskArgs {
                role: SubagentRole::Verifier,
                prompt: "Run checks".to_string(),
                max_steps: None,
            },
            &sample_context(false),
            &FailExec,
        );
        assert_eq!(res.is_error, Some(true));
        assert!(res.result.contains("approval unavailable"));
    }
}

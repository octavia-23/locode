//! Pre-execution permission evaluation engine.
//!
//! Faithful port of `src/engine/permission-engine.ts` (`FP-S18`), reusing
//! [`crate::security`] and [`crate::secret_redactor`] with zero duplicated guards.

use crate::engine::types::{PermissionEvaluation, ToolDispatchOptions};
use crate::secret_redactor::is_unredactable_sensitive_file;
use crate::security::{
    classify_command_security, classify_global_system_mutation, is_mutating_read_only_command,
    is_ssrf_safe_url, resolve_safe_path, CommandSecurityDecision,
};
use crate::types::{AgentContext, ProviderType};
use regex::Regex;
use serde_json::{Map, Value};
use std::path::{Component, Path, PathBuf};

/// Policy governing workspace access, network access, and approval defaults.
#[derive(Debug, Clone, Default)]
pub struct PermissionPolicy {
    pub read_only: Option<bool>,
    pub allow_outside_workspace: Option<bool>,
    pub allow_network: Option<bool>,
    pub allowed_commands: Vec<Regex>,
    pub blocked_commands: Vec<Regex>,
    pub auto_approve: Option<bool>,
    pub allow_test_edits: Option<bool>,
    pub allow_global_mutations: Option<bool>,
}

/// Evaluates permissions before any tool execution can begin.
///
/// Fails closed whenever required approvals or security checks are unavailable.
#[derive(Debug, Clone, Default)]
pub struct PermissionEngine {
    policy: PermissionPolicy,
}

impl PermissionEngine {
    pub fn new(policy: PermissionPolicy) -> Self {
        Self { policy }
    }

    pub fn set_policy(&mut self, update: PermissionPolicy) {
        if update.read_only.is_some() {
            self.policy.read_only = update.read_only;
        }
        if update.allow_outside_workspace.is_some() {
            self.policy.allow_outside_workspace = update.allow_outside_workspace;
        }
        if update.allow_network.is_some() {
            self.policy.allow_network = update.allow_network;
        }
        if !update.allowed_commands.is_empty() {
            self.policy.allowed_commands = update.allowed_commands;
        }
        if !update.blocked_commands.is_empty() {
            self.policy.blocked_commands = update.blocked_commands;
        }
        if update.auto_approve.is_some() {
            self.policy.auto_approve = update.auto_approve;
        }
        if update.allow_test_edits.is_some() {
            self.policy.allow_test_edits = update.allow_test_edits;
        }
        if update.allow_global_mutations.is_some() {
            self.policy.allow_global_mutations = update.allow_global_mutations;
        }
    }

    pub fn policy(&self) -> &PermissionPolicy {
        &self.policy
    }

    /// Evaluates permissions for `tool_name` with the given JSON object arguments.
    pub fn evaluate(
        &self,
        tool_name: &str,
        needs_approval: bool,
        args: &Map<String, Value>,
        context: &AgentContext,
        options: Option<&ToolDispatchOptions>,
    ) -> PermissionEvaluation {
        let is_auto_approve = options
            .and_then(|o| o.auto_approve)
            .or(self.policy.auto_approve)
            .unwrap_or(context.auto_approve);
        let allow_outside = options
            .and_then(|o| o.allow_outside_workspace)
            .or(self.policy.allow_outside_workspace)
            .unwrap_or(false);
        let allow_network = options
            .and_then(|o| o.allow_network)
            .or(self.policy.allow_network)
            .unwrap_or(true);
        let is_approval_available = options.and_then(|o| o.approval_available) != Some(false)
            && options.and_then(|o| o.interactive) != Some(false)
            && context.interactive != Some(false);

        // 0. Guided demo sandbox restriction
        if let Some(demo_file) = &context.demo_file {
            let allowed_tool = matches!(tool_name, "view_file" | "edit_file");
            let matches_demo = args.get("path").and_then(Value::as_str).is_some_and(|p| {
                normalize_path_for_compare(&context.cwd, p)
                    == normalize_path_for_compare(&context.cwd, demo_file)
            });
            if !allowed_tool || !matches_demo {
                return PermissionEvaluation {
                    allowed: false,
                    reason: Some(
                        "The guided demo can only read and edit its sample file.".to_string(),
                    ),
                    requires_prompt: None,
                };
            }
        }

        // 1. Read-only policy enforcement
        if self.policy.read_only.unwrap_or(false) {
            if is_mutating_file_tool(tool_name) {
                return PermissionEvaluation {
                    allowed: false,
                    reason: Some(format!(
                        "Permission Denied: Workspace is in read-only mode. Tool \"{tool_name}\" is prohibited."
                    )),
                    requires_prompt: None,
                };
            }
            if tool_name == "run_command" {
                let cmd = extract_command_arg(args);
                if is_mutating_read_only_command(&cmd) {
                    return PermissionEvaluation {
                        allowed: false,
                        reason: Some(format!(
                            "Permission Denied: Destructive or state-mutating command \"{cmd}\" is blocked in read-only mode."
                        )),
                        requires_prompt: None,
                    };
                }
            }
        }

        // 2. Network access check
        if !allow_network && matches!(tool_name, "fetch_web" | "search_web") {
            return PermissionEvaluation {
                allowed: false,
                reason: Some(format!(
                    "Permission Denied: Network access is disabled by security profile. Tool \"{tool_name}\" is blocked."
                )),
                requires_prompt: None,
            };
        }

        // 3. SSRF validation for web tools
        if tool_name == "fetch_web" {
            if let Some(url_val) = args.get("url").filter(|v| !v.is_null()) {
                let url_str = value_to_string(url_val);
                if !url_str.is_empty() {
                    let ssrf_check = is_ssrf_safe_url(&url_str);
                    if !ssrf_check.safe {
                        return PermissionEvaluation {
                            allowed: false,
                            reason: Some(format!(
                                "Security Blocked: {}",
                                ssrf_check
                                    .reason
                                    .as_deref()
                                    .unwrap_or("URL violates SSRF safety policy.")
                            )),
                            requires_prompt: None,
                        };
                    }
                }
            }
        }

        // 4. Filesystem path validation & containment
        // Mutating file tools NEVER allow writing outside workspace.
        let effective_allow_outside = if is_mutating_file_tool(tool_name) {
            false
        } else {
            allow_outside
        };

        let paths_to_check = collect_paths(args);
        let is_path_sensitive = matches!(
            tool_name,
            "view_file"
                | "batch_read_files"
                | "write_file"
                | "edit_file"
                | "multi_edit_file"
                | "list_dir"
                | "search_code"
        );

        let cwd_path = Path::new(&context.cwd);
        if is_path_sensitive && !paths_to_check.is_empty() {
            for p in &paths_to_check {
                if let Err(err) = resolve_safe_path(p, cwd_path, effective_allow_outside) {
                    return PermissionEvaluation {
                        allowed: false,
                        reason: Some(err.to_string()),
                        requires_prompt: None,
                    };
                }
            }
        }

        // 5. Cloud privacy check: ALL paths (e.g. batch_read_files) checked against unredactable rules
        let is_cloud = context.provider.is_some_and(ProviderType::is_cloud);
        if is_cloud && !paths_to_check.is_empty() {
            let unredactable: Vec<&str> = paths_to_check
                .iter()
                .map(String::as_str)
                .filter(|p| is_unredactable_sensitive_file(p))
                .collect();
            if !unredactable.is_empty() {
                let list = unredactable
                    .iter()
                    .map(|p| format!("\"{p}\""))
                    .collect::<Vec<_>>()
                    .join(", ");
                let authorized_for_cloud = options
                    .and_then(|o| o.authorized_for_cloud)
                    .unwrap_or(false);
                if !authorized_for_cloud {
                    if !is_approval_available {
                        return PermissionEvaluation {
                            allowed: false,
                            requires_prompt: Some(false),
                            reason: Some(format!(
                                "Permission Denied: File(s) {list} contain unredactable sensitive cryptographic keys/secrets. Transmission to cloud provider is blocked without explicit interactive authorization."
                            )),
                        };
                    }
                    return PermissionEvaluation {
                        allowed: true,
                        requires_prompt: Some(true),
                        reason: Some(format!(
                            "File(s) {list} contain sensitive cryptographic credentials that cannot be safely redacted. Explicit authorization is required to transmit content to cloud provider."
                        )),
                    };
                }
            }
        }

        // 6. Command security classification (deny, ask, allow)
        if tool_name == "run_command" {
            let cmd = extract_command_arg(args).trim().to_string();
            let check = classify_command_security(&cmd);

            // Unconditional DENY: Prohibited commands can NEVER execute under any circumstances.
            if check.decision == CommandSecurityDecision::Deny {
                return PermissionEvaluation {
                    allowed: false,
                    requires_prompt: Some(false),
                    reason: Some(format!(
                        "Execution Prohibited: Command is unconditionally denied by security policy: {}",
                        check.reason.as_deref().unwrap_or("prohibited command")
                    )),
                };
            }

            // Policy blocked_commands / allowed_commands enforcement
            if self
                .policy
                .blocked_commands
                .iter()
                .any(|re| re.is_match(&cmd))
            {
                return PermissionEvaluation {
                    allowed: false,
                    requires_prompt: Some(false),
                    reason: Some(format!(
                        "Permission Denied: Command \"{cmd}\" matches policy blocked_commands."
                    )),
                };
            }
            if !self.policy.allowed_commands.is_empty()
                && !self
                    .policy
                    .allowed_commands
                    .iter()
                    .any(|re| re.is_match(&cmd))
            {
                return PermissionEvaluation {
                    allowed: false,
                    requires_prompt: Some(false),
                    reason: Some(format!(
                        "Permission Denied: Command \"{cmd}\" is not permitted by policy allowed_commands."
                    )),
                };
            }

            // HARD POLICY: Global toolchain/package/OS mutations are NEVER silently
            // auto-approved in autonomous (-y) mode.
            let allow_global_mutations = options
                .and_then(|o| o.allow_global_mutations)
                .or(self.policy.allow_global_mutations)
                .unwrap_or(false);
            if !allow_global_mutations {
                if let Some(reason) = classify_global_system_mutation(&cmd) {
                    if is_auto_approve || !is_approval_available {
                        return PermissionEvaluation {
                            allowed: false,
                            requires_prompt: Some(false),
                            reason: Some(format!(
                                "Permission Denied (Global System Mutation Guard): \"{cmd}\" triggers {reason}. Autonomous mode (-y) cannot modify global toolchains, system packages, or OS settings. Use the already-installed environment or ask the user to run it manually."
                            )),
                        };
                    }
                    return PermissionEvaluation {
                        allowed: true,
                        requires_prompt: Some(true),
                        reason: Some(format!(
                            "{reason} requires explicit user confirmation (never auto-approved)."
                        )),
                    };
                }
            }

            // ASK: High-risk commands requiring explicit approval unless auto-approval is enabled.
            if check.decision == CommandSecurityDecision::Ask && !is_auto_approve {
                if !is_approval_available {
                    return PermissionEvaluation {
                        allowed: false,
                        requires_prompt: Some(false),
                        reason: Some(format!(
                            "Permission Denied: Command requires explicit approval, but approval is unavailable: {}",
                            check.reason.as_deref().unwrap_or("high-risk command")
                        )),
                    };
                }
                return PermissionEvaluation {
                    allowed: true,
                    requires_prompt: Some(true),
                    reason: check.reason,
                };
            }
        }

        // 7. Interactive approval evaluation (fail-closed when unavailable)
        if needs_approval && !is_auto_approve {
            if !is_approval_available {
                return PermissionEvaluation {
                    allowed: false,
                    requires_prompt: Some(false),
                    reason: Some(format!(
                        "Permission Denied: Tool \"{tool_name}\" requires user approval, but approval is unavailable (non-interactive context)."
                    )),
                };
            }
            return PermissionEvaluation {
                allowed: true,
                requires_prompt: Some(true),
                reason: Some(format!(
                    "Tool \"{tool_name}\" requires user approval before execution."
                )),
            };
        }

        PermissionEvaluation {
            allowed: true,
            reason: None,
            requires_prompt: Some(false),
        }
    }
}

fn is_mutating_file_tool(tool_name: &str) -> bool {
    matches!(tool_name, "write_file" | "edit_file" | "multi_edit_file")
}

fn extract_command_arg(args: &Map<String, Value>) -> String {
    if let Some(v) = args.get("command").filter(|v| !v.is_null()) {
        let s = value_to_string(v);
        if !s.is_empty() {
            return s;
        }
    }
    if let Some(v) = args.get("cmd").filter(|v| !v.is_null()) {
        return value_to_string(v);
    }
    String::new()
}

fn value_to_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn collect_paths(args: &Map<String, Value>) -> Vec<String> {
    let mut paths = Vec::new();
    if let Some(p) = args.get("path").and_then(Value::as_str) {
        paths.push(p.to_string());
    }
    if let Some(arr) = args.get("paths").and_then(Value::as_array) {
        for item in arr {
            if let Some(p) = item.as_str() {
                paths.push(p.to_string());
            }
        }
    }
    if let Some(arr) = args.get("files").and_then(Value::as_array) {
        for item in arr {
            if let Some(p) = item.get("path").and_then(Value::as_str) {
                paths.push(p.to_string());
            }
        }
    }
    if let Some(arr) = args.get("edits").and_then(Value::as_array) {
        for item in arr {
            if let Some(p) = item.get("path").and_then(Value::as_str) {
                paths.push(p.to_string());
            }
        }
    }
    paths
}

fn normalize_path_for_compare(base_cwd: &str, target_path: &str) -> String {
    let joined = {
        let t = Path::new(target_path);
        if t.is_absolute() {
            t.to_path_buf()
        } else {
            Path::new(base_cwd).join(t)
        }
    };
    let mut prefix: Option<PathBuf> = None;
    let mut has_root = false;
    let mut stack = Vec::new();
    for comp in joined.components() {
        match comp {
            Component::Prefix(p) => prefix = Some(PathBuf::from(p.as_os_str())),
            Component::RootDir => has_root = true,
            Component::CurDir => {}
            Component::ParentDir => {
                if stack.last().is_some_and(|s| s != "..") {
                    stack.pop();
                } else if !has_root {
                    stack.push(comp.as_os_str().to_os_string());
                }
            }
            Component::Normal(name) => stack.push(name.to_os_string()),
        }
    }
    let mut out = PathBuf::new();
    if let Some(p) = prefix {
        out.push(p);
    }
    if has_root {
        out.push(std::path::MAIN_SEPARATOR.to_string());
    }
    for seg in stack {
        out.push(seg);
    }
    let s = out.to_string_lossy().to_string();
    if cfg!(windows) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_ctx(cwd: &Path) -> AgentContext {
        AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: cwd.to_string_lossy().to_string(),
            auto_approve: false,
            allow_test_edits: None,
            model: "test-model".to_string(),
            ollama_host: "http://127.0.0.1:11434".to_string(),
            provider: None,
            api_base: None,
            api_key: None,
            num_ctx: None,
            interactive: Some(true),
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

    fn obj(val: Value) -> Map<String, Value> {
        val.as_object().cloned().expect("json object")
    }

    #[test]
    fn enforces_read_only_mode_containment_and_mutating_commands() {
        let engine = PermissionEngine::new(PermissionPolicy {
            read_only: Some(true),
            allow_outside_workspace: Some(false),
            ..Default::default()
        });
        let cwd = std::env::current_dir().expect("cwd");
        let ctx = test_ctx(&cwd);

        // Blocks write_file in read-only mode
        let write_eval = engine.evaluate(
            "write_file",
            false,
            &obj(json!({ "path": "test.txt", "content": "hello" })),
            &ctx,
            None,
        );
        assert!(!write_eval.allowed);
        assert!(write_eval
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("read-only mode")));

        // Allows passive view_file inside workspace
        let read_eval = engine.evaluate(
            "view_file",
            false,
            &obj(json!({ "path": "Cargo.toml" })),
            &ctx,
            None,
        );
        assert!(read_eval.allowed);

        // Blocks path traversal outside workspace
        let traverse_eval = engine.evaluate(
            "view_file",
            false,
            &obj(json!({ "path": "../../some-external-file.txt" })),
            &ctx,
            None,
        );
        assert!(!traverse_eval.allowed);
        assert!(traverse_eval
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("workspace")));

        // Blocks mutating shell commands and redirections in read-only mode
        let mut_cmd = engine.evaluate(
            "run_command",
            false,
            &obj(json!({ "command": "echo hi > out.txt" })),
            &ctx,
            None,
        );
        assert!(!mut_cmd.allowed);
        assert!(mut_cmd
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("read-only mode")));

        // Allows non-mutating command
        let ok_cmd = engine.evaluate(
            "run_command",
            false,
            &obj(json!({ "command": "git status" })),
            &ctx,
            None,
        );
        assert!(ok_cmd.allowed);
    }

    #[test]
    fn checks_all_paths_in_multi_path_arguments_and_blocks_outside_writes() {
        let engine = PermissionEngine::new(PermissionPolicy {
            allow_outside_workspace: Some(true),
            ..Default::default()
        });
        let cwd = std::env::current_dir().expect("cwd");
        let mut ctx = test_ctx(&cwd);
        ctx.auto_approve = true;

        // Mutating file tool must NEVER allow writing outside workspace even if allow_outside=true
        let outside_write = engine.evaluate(
            "write_file",
            false,
            &obj(json!({ "path": "../../outside.txt", "content": "x" })),
            &ctx,
            None,
        );
        assert!(!outside_write.allowed);

        // Multi-path read with unsafe second path blocked when allow_outside=false
        let strict_engine = PermissionEngine::new(PermissionPolicy {
            allow_outside_workspace: Some(false),
            ..Default::default()
        });
        let batch_eval = strict_engine.evaluate(
            "batch_read_files",
            false,
            &obj(json!({ "paths": ["Cargo.toml", "../../outside.txt"] })),
            &ctx,
            None,
        );
        assert!(!batch_eval.allowed);
        assert!(batch_eval
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("Security Violation")));

        // multi_edit_file checks edits[].path
        let multi_edit = strict_engine.evaluate(
            "multi_edit_file",
            false,
            &obj(json!({ "edits": [{ "path": "../../outside.rs" }] })),
            &ctx,
            None,
        );
        assert!(!multi_edit.allowed);
    }

    #[test]
    fn fails_closed_when_approval_unavailable() {
        let engine = PermissionEngine::new(PermissionPolicy {
            auto_approve: Some(false),
            ..Default::default()
        });
        let cwd = std::env::current_dir().expect("cwd");
        let mut ctx = test_ctx(&cwd);
        ctx.interactive = Some(false);

        let eval = engine.evaluate(
            "write_file",
            true,
            &obj(json!({ "path": "test.txt" })),
            &ctx,
            None,
        );
        assert!(!eval.allowed);
        assert_eq!(eval.requires_prompt, Some(false));
        assert!(eval
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("requires user approval")));
    }

    #[test]
    fn unconditional_deny_never_bypassed_by_auto_approve() {
        let engine = PermissionEngine::new(PermissionPolicy {
            auto_approve: Some(true),
            ..Default::default()
        });
        let cwd = std::env::current_dir().expect("cwd");
        let mut ctx = test_ctx(&cwd);
        ctx.auto_approve = true;

        let eval = engine.evaluate(
            "run_command",
            false,
            &obj(json!({ "command": "rm -rf /" })),
            &ctx,
            None,
        );
        assert!(!eval.allowed);
        assert!(eval
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("unconditionally denied")));
    }

    #[test]
    fn blocks_network_and_ssrf_targets() {
        let cwd = std::env::current_dir().expect("cwd");
        let ctx = test_ctx(&cwd);

        let no_net = PermissionEngine::new(PermissionPolicy {
            allow_network: Some(false),
            ..Default::default()
        });
        assert!(
            !no_net
                .evaluate(
                    "fetch_web",
                    false,
                    &obj(json!({ "url": "https://example.com" })),
                    &ctx,
                    None
                )
                .allowed
        );
        assert!(
            !no_net
                .evaluate(
                    "search_web",
                    false,
                    &obj(json!({ "query": "rust" })),
                    &ctx,
                    None
                )
                .allowed
        );

        let net_ok = PermissionEngine::default();
        let ssrf = net_ok.evaluate(
            "fetch_web",
            false,
            &obj(json!({ "url": "http://169.254.169.254/latest/meta-data" })),
            &ctx,
            None,
        );
        assert!(!ssrf.allowed);
        assert!(ssrf
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("Security Blocked")));
    }

    #[test]
    fn cloud_privacy_blocks_unredactable_secrets_without_auth() {
        let cwd = std::env::current_dir().expect("cwd");
        let mut ctx = test_ctx(&cwd);
        ctx.provider = Some(ProviderType::Openai);
        ctx.interactive = Some(false);

        let engine = PermissionEngine::default();
        let denied = engine.evaluate(
            "batch_read_files",
            false,
            &obj(json!({ "paths": ["Cargo.toml", ".env"] })),
            &ctx,
            None,
        );
        assert!(!denied.allowed);
        assert!(denied
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("unredactable")));

        // With interactive approval available, asks user
        ctx.interactive = Some(true);
        let prompted = engine.evaluate(
            "view_file",
            false,
            &obj(json!({ "path": "id_rsa" })),
            &ctx,
            None,
        );
        assert!(prompted.allowed);
        assert_eq!(prompted.requires_prompt, Some(true));

        // With explicit cloud authorization when non-interactive
        ctx.interactive = Some(false);
        let opts = ToolDispatchOptions {
            authorized_for_cloud: Some(true),
            ..Default::default()
        };
        let auth = engine.evaluate(
            "view_file",
            false,
            &obj(json!({ "path": "id_rsa" })),
            &ctx,
            Some(&opts),
        );
        assert!(auth.allowed);
        assert_eq!(auth.requires_prompt, Some(false));
    }

    #[test]
    fn guided_demo_file_restricts_tools_and_paths() {
        let cwd = std::env::current_dir().expect("cwd");
        let mut ctx = test_ctx(&cwd);
        ctx.demo_file = Some("demo/sample.rs".to_string());
        let engine = PermissionEngine::default();

        assert!(
            engine
                .evaluate(
                    "view_file",
                    false,
                    &obj(json!({ "path": "./demo/sample.rs" })),
                    &ctx,
                    None
                )
                .allowed
        );
        assert!(
            !engine
                .evaluate(
                    "view_file",
                    false,
                    &obj(json!({ "path": "Cargo.toml" })),
                    &ctx,
                    None
                )
                .allowed
        );
        assert!(
            !engine
                .evaluate(
                    "run_command",
                    false,
                    &obj(json!({ "command": "ls" })),
                    &ctx,
                    None
                )
                .allowed
        );
    }

    #[test]
    fn enforces_blocked_and_allowed_command_policies() {
        let cwd = std::env::current_dir().expect("cwd");
        let ctx = test_ctx(&cwd);
        let engine = PermissionEngine::new(PermissionPolicy {
            allowed_commands: vec![Regex::new(r"^cargo\s+test").expect("re")],
            blocked_commands: vec![Regex::new(r"--ignored").expect("re")],
            auto_approve: Some(true),
            ..Default::default()
        });

        assert!(
            engine
                .evaluate(
                    "run_command",
                    true,
                    &obj(json!({ "command": "cargo test --lib" })),
                    &ctx,
                    None
                )
                .allowed
        );
        assert!(
            !engine
                .evaluate(
                    "run_command",
                    true,
                    &obj(json!({ "command": "cargo test --ignored" })),
                    &ctx,
                    None
                )
                .allowed
        );
        assert!(
            !engine
                .evaluate(
                    "run_command",
                    true,
                    &obj(json!({ "command": "echo hi" })),
                    &ctx,
                    None
                )
                .allowed
        );
    }

    #[test]
    fn authorized_for_cloud_skips_prompt_and_allows_non_interactive() {
        let cwd = std::env::current_dir().expect("cwd");
        let mut ctx = test_ctx(&cwd);
        ctx.provider = Some(ProviderType::Openai);
        ctx.interactive = Some(false);
        let engine = PermissionEngine::default();
        let args = obj(json!({ "path": "id_rsa" }));

        let denied = engine.evaluate("view_file", false, &args, &ctx, None);
        assert!(!denied.allowed);

        let allowed = engine.evaluate(
            "view_file",
            false,
            &args,
            &ctx,
            Some(&ToolDispatchOptions {
                authorized_for_cloud: Some(true),
                ..Default::default()
            }),
        );
        assert!(allowed.allowed);
        assert_eq!(allowed.requires_prompt, Some(false));
    }

    #[test]
    fn global_mutations_blocked_in_auto_approve_and_prompt_when_interactive() {
        let cwd = std::env::current_dir().expect("cwd");
        let mut ctx = test_ctx(&cwd);
        ctx.auto_approve = true;
        ctx.interactive = Some(true);
        let engine = PermissionEngine::default();

        // Blocked even with auto_approve=true!
        let denied = engine.evaluate(
            "run_command",
            true,
            &obj(json!({ "command": "rustup update nightly" })),
            &ctx,
            None,
        );
        assert!(!denied.allowed);
        assert_eq!(denied.requires_prompt, Some(false));
        assert!(denied
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("Global System Mutation Guard")));

        // Read-only rustup query stays allowed under auto_approve=true.
        let read_ok = engine.evaluate(
            "run_command",
            true,
            &obj(json!({ "command": "rustup show" })),
            &ctx,
            None,
        );
        assert!(read_ok.allowed);

        // Explicit interactive mode (auto_approve=false) prompts the user instead of silent block.
        ctx.auto_approve = false;
        let prompt = engine.evaluate(
            "run_command",
            true,
            &obj(json!({ "command": "cargo install ripgrep" })),
            &ctx,
            None,
        );
        assert!(prompt.allowed);
        assert_eq!(prompt.requires_prompt, Some(true));

        // Explicit opt-in allows it.
        ctx.auto_approve = true;
        let opt_in = engine.evaluate(
            "run_command",
            true,
            &obj(json!({ "command": "rustup update nightly" })),
            &ctx,
            Some(&ToolDispatchOptions {
                allow_global_mutations: Some(true),
                ..Default::default()
            }),
        );
        assert!(opt_in.allowed);
    }
}

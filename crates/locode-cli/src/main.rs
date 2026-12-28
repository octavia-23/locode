//! Locode command-line interface (`locode`).
//!
//! Preserves all CLI flags from `src/cli.ts`, keeps `--version`/`--help` ultra-fast,
//! and wires the native Rust CLI directly to `locode_core::agent::loop_runner::AgentLoop`.

mod commands;
mod diff_viewer;
mod prompt;
mod renderer;
mod theme;

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use clap::Parser;
use locode_core::agent::loop_runner::{AgentEvent, AgentEventSink, AgentLoop};
use locode_core::agent::verifier::CodeVerifier;
use locode_core::config::{
    default_global_env_path, get_api_key_for_provider, get_env_key_name_for_provider,
    identify_provider_from_api_key, load_environment_variables, mask_api_key,
    save_api_key_to_global_env,
};
use locode_core::engine::tool_dispatcher::{DispatchFuture, PromptHandler};
use locode_core::git_checkpoint::CheckpointManager;
use locode_core::hardware::{HardwareDetector, HardwareProfile};
use locode_core::journal::VerificationStatus;
use locode_core::mcp::McpConfigFile;
use locode_core::memory::SessionMemory;
use locode_core::providers::factory::{
    get_default_context_for_provider, get_default_model_for_provider, is_cloud_provider,
    resolve_provider_with_env, SUPPORTED_PROVIDERS,
};
use locode_core::runtime::detector::RuntimeDetector;
use locode_core::runtime::profiles::{
    default_qwen_model_path, resolve_profile_config, resolve_profile_for_hardware,
    InferenceProfileName,
};
use locode_core::security::strip_verbatim_prefix;
use locode_core::tools::index::canonical_tool_schemas;
use locode_core::types::{AgentContext, AgentMode, CommandProgress, ProviderType};
use locode_core::LOCODE_VERSION;
use serde_json::{Map, Value};

use crate::commands::{
    dispatch_slash_line, format_help, parse_context_option, CommandExecutor, CommandOutcome,
};
use crate::diff_viewer::show_diff_tui;
use crate::prompt::{read_interactive_prompt, PromptOutcome};
use crate::renderer::{format_with_commas, TerminalRenderer};
use crate::theme::Theme;

/// Local-First AI Developer CLI.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "locode",
    about = "Local-First AI Developer CLI",
    disable_version_flag = true
)]
pub struct Cli {
    /// Print version
    #[arg(short = 'V', long = "version")]
    pub version: bool,

    /// Provider: gemini | anthropic | apinex | openai | openrouter | groq | nim | nvidia | llamacpp | ollama | lmstudio | vllm
    #[arg(short = 'p', long = "provider")]
    pub provider: Option<String>,

    /// Model to use (or alias for local TurboQuant model)
    #[arg(short = 'm', long = "model")]
    pub model: Option<String>,

    /// Context window size (e.g. 32k, 64k, 128k, 262k)
    #[arg(short = 'c', long = "ctx")]
    pub ctx: Option<String>,

    /// Inference profile: ultra-context | performance | large-context | balanced
    #[arg(long = "profile")]
    pub profile: Option<String>,

    /// Absolute path to local .gguf model file
    #[arg(long = "model-path")]
    pub model_path: Option<String>,

    /// Path to llama-server executable
    #[arg(long = "llama-server")]
    pub llama_server: Option<String>,

    /// Port for local model server (default: 8081 or auto-selected)
    #[arg(long = "port")]
    pub port: Option<u16>,

    /// Disable automatic start of llama-server
    #[arg(long = "no-auto-start")]
    pub no_auto_start: bool,

    /// Base URL for OpenAI-compatible provider (e.g. http://localhost:1234/v1)
    #[arg(long = "api-base")]
    pub api_base: Option<String>,

    /// API key for cloud or OpenAI-compatible provider
    #[arg(long = "api-key")]
    pub api_key: Option<String>,

    /// Automatically approve all tool executions without prompting
    #[arg(short = 'y', long = "yes")]
    pub yes: bool,

    /// Run in Autonomous Mode (alias for -y, --yes)
    #[arg(long = "auto")]
    pub auto: bool,

    /// Resume interrupted task from durable execution journal
    #[arg(long = "resume")]
    pub resume: bool,

    /// Load prompt from a text/markdown file
    #[arg(short = 'f', long = "file")]
    pub file: Option<String>,

    /// Workspace directory
    #[arg(short = 'd', long = "dir")]
    pub dir: Option<String>,

    /// Secondary deep reasoning / architect model for complex bug escalation
    #[arg(long = "architect")]
    pub architect: Option<String>,

    /// Allow modifying or deleting test assertions
    #[arg(long = "allow-test-edits")]
    pub allow_test_edits: bool,

    /// Initial execution mode: worker | architect
    #[arg(long = "mode", default_value = "worker")]
    pub mode: String,

    /// Ollama API host URL
    #[arg(long = "host", default_value = "http://127.0.0.1:11434")]
    pub host: String,

    /// Initial coding instruction to execute
    #[arg(trailing_var_arg = true)]
    pub prompt: Vec<String>,
}

/// Session execution telemetry tracked by [`CliRuntime`].
#[derive(Debug, Clone, Default)]
pub struct SessionStats {
    pub turns: u64,
    pub model_calls: u64,
    pub tool_calls: u64,
    pub successful_tool_calls: u64,
    pub failed_tool_calls: u64,
    pub total_tokens: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_duration_ms: u64,
}

/// Optional override seam for custom/test prompt runners.
/// When unset (the default), [`CliRuntime`] executes directly via [`AgentLoop`].
pub trait AgentRunner {
    fn run_prompt(&mut self, prompt: &str, context: &AgentContext) -> Result<String, String>;
}

/// Shared streaming state updated by the [`AgentEventSink`] attached to [`AgentLoop`].
#[derive(Default)]
struct CliEventState {
    streamed_tokens: AtomicUsize,
    mid_stream_line: AtomicBool,
    in_reasoning: AtomicBool,
    emit_to_terminal: AtomicBool,
}

impl CliEventState {
    fn new(emit_to_terminal: bool) -> Arc<Self> {
        Arc::new(Self {
            streamed_tokens: AtomicUsize::new(0),
            mid_stream_line: AtomicBool::new(false),
            in_reasoning: AtomicBool::new(false),
            emit_to_terminal: AtomicBool::new(emit_to_terminal),
        })
    }

    fn reset_turn(&self) {
        self.streamed_tokens.store(0, Ordering::SeqCst);
        self.mid_stream_line.store(false, Ordering::SeqCst);
        self.in_reasoning.store(false, Ordering::SeqCst);
    }

    fn flush_line_if_needed(&self) {
        if self.mid_stream_line.swap(false, Ordering::SeqCst)
            || self.in_reasoning.swap(false, Ordering::SeqCst)
        {
            println!();
            let _ = io::stdout().flush();
        }
    }
}

/// Interactive terminal approval & progress handler wired into [`AgentLoop`].
struct CliPromptHandler {
    event_state: Arc<CliEventState>,
}

impl PromptHandler for CliPromptHandler {
    fn confirm_approval<'a>(
        &'a self,
        tool_name: &'a str,
        args: &'a Map<String, Value>,
        reason: Option<&'a str>,
    ) -> DispatchFuture<'a, bool> {
        let tool_name = tool_name.to_string();
        let args = args.clone();
        let reason = reason.map(ToString::to_string);
        let event_state = Arc::clone(&self.event_state);
        Box::pin(async move {
            event_state.flush_line_if_needed();
            let renderer = TerminalRenderer::new();
            let theme = renderer.theme();
            println!(
                "\n  {} {}",
                theme.warning("!"),
                theme.strong(&format!("Approval required for tool: {tool_name}"))
            );
            if let Some(ref why) = reason {
                if !why.trim().is_empty() {
                    println!("    {}", theme.muted(why));
                }
            }
            if !args.is_empty() {
                if let Ok(pretty) = serde_json::to_string_pretty(&Value::Object(args)) {
                    for line in pretty.lines().take(20) {
                        println!("    {}", theme.secondary(line));
                    }
                }
            }
            print!("  {} ", theme.accent("Allow execution? [y/N]:"));
            let _ = io::stdout().flush();
            let mut input = String::new();
            match io::stdin().read_line(&mut input) {
                Ok(_) => matches!(input.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
                Err(_) => false,
            }
        })
    }

    fn on_before_approval(&self) {
        self.event_state.flush_line_if_needed();
    }

    fn on_execution_started(&self, _tool_name: &str, _args: &Map<String, Value>) {
        // Tool start header is emitted once via AgentEvent::ToolCallStarted in build_cli_event_sink.
    }

    fn on_progress(&self, progress: CommandProgress) {
        if !self.event_state.emit_to_terminal.load(Ordering::SeqCst) {
            return;
        }
        if let Some(last) = progress.last_output.filter(|s| !s.trim().is_empty()) {
            let renderer = TerminalRenderer::new();
            println!(
                "    {}",
                renderer.theme().dim(&format!(
                    "[{:.1}s] {}",
                    progress.elapsed_ms as f64 / 1000.0,
                    last.trim()
                ))
            );
        }
    }
}

fn build_cli_event_sink(event_state: Arc<CliEventState>) -> AgentEventSink {
    Arc::new(move |event: AgentEvent| {
        if !event_state.emit_to_terminal.load(Ordering::SeqCst) {
            if matches!(event, AgentEvent::Token { .. }) {
                event_state.streamed_tokens.fetch_add(1, Ordering::SeqCst);
            }
            return;
        }
        let renderer = TerminalRenderer::new();
        match event {
            AgentEvent::Reasoning { text } => {
                if !text.is_empty() {
                    if !event_state.in_reasoning.swap(true, Ordering::SeqCst) {
                        event_state.flush_line_if_needed();
                        event_state.in_reasoning.store(true, Ordering::SeqCst);
                    }
                    print!("{}", renderer.format_thought_chunk(&text));
                    let _ = io::stdout().flush();
                }
            }
            AgentEvent::Token { text } => {
                if !text.is_empty() {
                    if event_state.in_reasoning.swap(false, Ordering::SeqCst) {
                        println!();
                    }
                    if event_state.streamed_tokens.fetch_add(1, Ordering::SeqCst) == 0 {
                        print!("  ");
                    }
                    event_state.mid_stream_line.store(true, Ordering::SeqCst);
                    print!("{text}");
                    let _ = io::stdout().flush();
                }
            }
            AgentEvent::ToolCallStarted {
                tool_name,
                arguments,
                ..
            } => {
                event_state.flush_line_if_needed();
                println!(
                    "{}",
                    renderer.format_tool_call(&tool_name, &Value::Object(arguments))
                );
                let _ = io::stdout().flush();
            }
            AgentEvent::ToolCallResult { result } => {
                event_state.flush_line_if_needed();
                println!(
                    "{}",
                    renderer.format_tool_result(&result.tool_name, &result.output, result.is_error)
                );
                let _ = io::stdout().flush();
            }
            AgentEvent::MentionedFiles { files } => {
                event_state.flush_line_if_needed();
                print!("{}", renderer.format_mentioned_files(&files));
                let _ = io::stdout().flush();
            }
            AgentEvent::Warning { message } => {
                event_state.flush_line_if_needed();
                println!("{}", renderer.format_warning(&message));
            }
            AgentEvent::Error { message } => {
                event_state.flush_line_if_needed();
                println!("{}", renderer.format_error(&message));
            }
            AgentEvent::Info { message } => {
                event_state.flush_line_if_needed();
                println!("  {}", renderer.theme().muted(&message));
            }
            AgentEvent::Verification { result } => {
                event_state.flush_line_if_needed();
                let label = result.command.as_deref().unwrap_or("verification");
                match result.status {
                    VerificationStatus::Passed => {
                        println!("{}", renderer.format_success(&format!("{label}: passed")));
                    }
                    VerificationStatus::NotRun => {
                        if let Some(reason) =
                            result.reason.as_deref().filter(|s| !s.trim().is_empty())
                        {
                            println!(
                                "  {}",
                                renderer
                                    .theme()
                                    .muted(&format!("{label}: not run ({reason})"))
                            );
                        }
                    }
                    VerificationStatus::Inconclusive => {
                        println!(
                            "{}",
                            renderer.format_warning(&format!("{label}: inconclusive"))
                        );
                    }
                    VerificationStatus::Failed => {
                        println!("{}", renderer.format_warning(&format!("{label}: failed")));
                    }
                }
            }
            AgentEvent::Compacted { event } => {
                event_state.flush_line_if_needed();
                println!(
                    "  {}",
                    renderer.theme().muted(&format!(
                        "context compacted: {} -> {} tokens",
                        event.before_tokens, event.after_tokens
                    ))
                );
            }
            AgentEvent::CommandProgress { progress } => {
                if let Some(last) = progress.last_output.filter(|s| !s.trim().is_empty()) {
                    println!(
                        "    {}",
                        renderer.theme().dim(&format!(
                            "[{:.1}s] {}",
                            progress.elapsed_ms as f64 / 1000.0,
                            last.trim()
                        ))
                    );
                }
            }
            AgentEvent::StateChanged { .. }
            | AgentEvent::AssistantMessage { .. }
            | AgentEvent::Usage { .. }
            | AgentEvent::TurnCompleted { .. } => {}
        }
    })
}

fn ensure_tokio_rt(
    slot: &mut Option<tokio::runtime::Runtime>,
) -> Result<&tokio::runtime::Runtime, String> {
    if slot.is_none() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("failed to initialize async runtime: {e}"))?;
        *slot = Some(rt);
    }
    slot.as_ref()
        .ok_or_else(|| "async runtime unavailable".to_string())
}

/// CLI runtime state tying `locode-core` modules, `AgentLoop`, slash commands, and the REPL loop.
pub struct CliRuntime {
    pub context: AgentContext,
    pub hardware: HardwareProfile,
    pub profile_name: InferenceProfileName,
    pub renderer: TerminalRenderer,
    pub checkpoint: CheckpointManager,
    pub stats: SessionStats,
    pub agent_runner: Option<Box<dyn AgentRunner>>,
    agent_loop: Option<AgentLoop>,
    event_state: Arc<CliEventState>,
    last_streamed_tokens: usize,
    tokio_rt: Option<tokio::runtime::Runtime>,
}

impl CliRuntime {
    /// Builds a [`CliRuntime`] from parsed CLI flags and live environment/hardware probes.
    pub fn from_cli(cli: &Cli) -> Result<Self, String> {
        let cwd = match &cli.dir {
            Some(d) => PathBuf::from(d),
            None => std::env::current_dir().map_err(|e| format!("failed to resolve cwd: {e}"))?,
        };
        let cwd = strip_verbatim_prefix(&cwd.canonicalize().unwrap_or(cwd));

        let _ = load_environment_variables(&cwd);

        let mode = match cli.mode.trim().to_ascii_lowercase().as_str() {
            "worker" => AgentMode::Worker,
            "architect" => AgentMode::Architect,
            other => {
                return Err(format!(
                    "invalid --mode \"{other}\". Choose 'worker' or 'architect'."
                ))
            }
        };

        let hardware = HardwareDetector::detect_profile(cli.model.as_deref(), None);

        let model_path = cli
            .model_path
            .clone()
            .or_else(|| std::env::var("LOCODE_LOCAL_MODEL_PATH").ok())
            .map(PathBuf::from)
            .unwrap_or_else(default_qwen_model_path);
        let local_model_present = RuntimeDetector::is_executable_valid(&model_path);

        let explicit_provider = match &cli.provider {
            Some(raw) => Some(raw.parse::<ProviderType>().map_err(|e| e.to_string())?),
            None => match std::env::var("LOCODE_PROVIDER") {
                Ok(v) if !v.trim().is_empty() => match v.parse::<ProviderType>() {
                    Ok(p) => Some(p),
                    Err(err) => {
                        eprintln!("warning: ignoring invalid LOCODE_PROVIDER \"{v}\": {err}");
                        None
                    }
                },
                _ => None,
            },
        };

        let mut chosen_provider = resolve_provider_with_env(
            explicit_provider,
            cli.model.as_deref(),
            cli.api_key.as_deref(),
            cli.api_base.as_deref(),
            |key| std::env::var(key).ok(),
        );
        if explicit_provider.is_none()
            && chosen_provider == ProviderType::Ollama
            && local_model_present
        {
            chosen_provider = ProviderType::Llamacpp;
        }

        let active_api_key = if chosen_provider.is_cloud() {
            if let Some(ref k) = cli.api_key {
                let env_name = get_env_key_name_for_provider(chosen_provider.as_str());
                let _ = save_api_key_to_global_env(env_name, k);
                Some(k.clone())
            } else {
                get_api_key_for_provider(chosen_provider.as_str(), None)
            }
        } else {
            cli.api_key.clone()
        };

        let env_profile = std::env::var("LOCODE_INFERENCE_PROFILE")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let profile_name = if let Some(source) = cli.profile.as_deref().or(env_profile.as_deref()) {
            parse_profile_name(source)?
        } else {
            resolve_profile_for_hardware(&hardware, None).profile_name
        };

        let cli_ctx = match &cli.ctx {
            Some(raw) => Some(parse_context_option(raw).ok_or_else(|| {
                format!("invalid --ctx value \"{raw}\". Choose 8k, 16k, 32k, 64k, 128k, or 262k.")
            })?),
            None => std::env::var("LOCODE_LOCAL_MODEL_CONTEXT")
                .ok()
                .and_then(|v| parse_context_option(&v)),
        };

        let num_ctx = cli_ctx.unwrap_or_else(|| match chosen_provider {
            ProviderType::Llamacpp => {
                resolve_profile_config(profile_name, None).context_size as u32
            }
            ProviderType::Ollama | ProviderType::Lmstudio | ProviderType::Vllm => {
                hardware.recommended_ctx as u32
            }
            other => get_default_context_for_provider(other),
        });

        let model_name = cli
            .model
            .clone()
            .unwrap_or_else(|| get_default_model_for_provider(chosen_provider).to_string());

        let llama_config = serde_json::json!({
            "profileName": format_profile_name(profile_name),
            "modelPath": model_path.to_string_lossy(),
            "modelAlias": model_name,
            "serverPath": cli.llama_server.clone().or_else(|| std::env::var("LOCODE_LLAMA_SERVER_PATH").ok()),
            "port": cli.port.or_else(|| std::env::var("LOCODE_LOCAL_MODEL_PORT").ok().and_then(|p| p.parse().ok())).unwrap_or(8081),
            "autoStart": !cli.no_auto_start && std::env::var("LOCODE_LOCAL_MODEL_AUTO_START").as_deref() != Ok("false"),
            "contextSize": num_ctx,
        });

        let hardware_json = serde_json::to_value(&hardware).ok();

        let context = AgentContext {
            fast_local: None,
            demo_file: None,
            session_dir: None,
            file_checkpoints_only: None,
            thinking_level: None,
            cwd: cwd.to_string_lossy().to_string(),
            auto_approve: cli.yes || cli.auto,
            allow_test_edits: Some(cli.allow_test_edits),
            model: model_name,
            ollama_host: cli.host.clone(),
            provider: Some(chosen_provider),
            api_base: cli.api_base.clone(),
            api_key: active_api_key,
            num_ctx: Some(num_ctx),
            interactive: Some(true),
            trust_project_mcp: None,
            hardware_profile: hardware_json,
            architect_model: cli.architect.clone(),
            mode: Some(mode),
            llama_config: Some(llama_config),
            stagnation_thresholds: None,
            max_output_tokens: None,
            reasoning_budget: None,
            command_timeout_ms: None,
        };

        let checkpoint = CheckpointManager::new(&cwd);
        Ok(Self {
            context,
            hardware,
            profile_name,
            renderer: TerminalRenderer::new(),
            checkpoint,
            stats: SessionStats::default(),
            agent_runner: None,
            agent_loop: None,
            event_state: CliEventState::new(true),
            last_streamed_tokens: 0,
            tokio_rt: None,
        })
    }

    fn theme(&self) -> &Theme {
        self.renderer.theme()
    }

    fn cwd_path(&self) -> PathBuf {
        PathBuf::from(&self.context.cwd)
    }

    fn block_on<F: std::future::Future>(&mut self, fut: F) -> Result<F::Output, String> {
        let rt = ensure_tokio_rt(&mut self.tokio_rt)?;
        Ok(rt.block_on(fut))
    }

    fn sync_stats_from_loop(&mut self) {
        if let Some(ref agent) = self.agent_loop {
            let s = agent.stats();
            self.stats = SessionStats {
                turns: s.turns,
                model_calls: s.model_calls,
                tool_calls: s.tool_calls,
                successful_tool_calls: s.successful_tool_calls,
                failed_tool_calls: s.failed_tool_calls,
                total_tokens: s.total_tokens,
                prompt_tokens: s.prompt_tokens,
                completion_tokens: s.completion_tokens,
                total_duration_ms: s.total_duration_ms.max(0.0).round() as u64,
            };
        }
    }

    fn reset_agent_loop(&mut self) {
        if let Some(mut agent) = self.agent_loop.take() {
            if let Ok(rt) = ensure_tokio_rt(&mut self.tokio_rt) {
                rt.block_on(agent.close());
            }
        }
    }

    fn ensure_agent_loop(&mut self) -> Result<(), String> {
        if self.agent_loop.is_some() {
            return Ok(());
        }
        let sink = build_cli_event_sink(Arc::clone(&self.event_state));
        let prompt_handler: Arc<dyn PromptHandler> = Arc::new(CliPromptHandler {
            event_state: Arc::clone(&self.event_state),
        });
        let mut agent =
            AgentLoop::new(self.context.clone(), None, Some(sink), Some(prompt_handler));
        let rt = ensure_tokio_rt(&mut self.tokio_rt)?;
        rt.block_on(agent.init())
            .map_err(|e| format!("failed to initialize agent loop: {e}"))?;
        self.agent_loop = Some(agent);
        Ok(())
    }

    /// Executes a user prompt through [`AgentLoop`] (or a custom [`AgentRunner`] override).
    pub fn run_prompt(&mut self, prompt: &str) -> Result<String, String> {
        self.last_streamed_tokens = 0;
        if let Some(runner) = self.agent_runner.as_mut() {
            return runner.run_prompt(prompt, &self.context);
        }
        self.ensure_agent_loop()?;
        self.event_state.reset_turn();
        let res = {
            let rt = ensure_tokio_rt(&mut self.tokio_rt)?;
            let agent = self
                .agent_loop
                .as_mut()
                .ok_or_else(|| "agent loop unavailable".to_string())?;
            rt.block_on(agent.run(prompt, None))
                .map_err(|e| format!("agent execution error: {e}"))?
        };
        self.event_state.flush_line_if_needed();
        self.last_streamed_tokens = self.event_state.streamed_tokens.load(Ordering::SeqCst);
        self.sync_stats_from_loop();
        Ok(res.final_message)
    }

    /// Inspects the durable execution journal via [`AgentLoop::resume_task`] and resumes
    /// eligible interrupted tasks. Returns `Ok(None)` when no journal exists.
    pub fn resume_from_journal(&mut self) -> Result<Option<String>, String> {
        self.last_streamed_tokens = 0;
        self.ensure_agent_loop()?;
        let report = {
            let agent = self
                .agent_loop
                .as_mut()
                .ok_or_else(|| "agent loop unavailable".to_string())?;
            agent
                .resume_task()
                .map_err(|e| format!("failed to inspect execution journal: {e}"))?
        };
        if !report.has_journal {
            return Ok(None);
        }
        if !report.can_safely_resume {
            let reason = report
                .reason
                .unwrap_or_else(|| "uncertain state detected in journal".to_string());
            return Err(format!("cannot safely resume task: {reason}"));
        }
        let objective = report
            .snapshot
            .as_ref()
            .map(|s| s.objective.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("the interrupted task");
        let resume_prompt =
            format!("Resume and finish the previously interrupted task: {objective}");
        let reply = self.run_prompt(&resume_prompt)?;
        Ok(Some(reply))
    }

    fn print_prompt_reply(&mut self, reply: &str) {
        if self.last_streamed_tokens > 0 {
            if !reply.is_empty() {
                println!();
            }
        } else {
            self.renderer.print_assistant_message(reply);
        }
    }

    /// Closes any active MCP server subprocesses managed by [`AgentLoop`].
    pub fn shutdown(&mut self) {
        self.reset_agent_loop();
    }

    /// Prints the startup banner card using live `LOCODE_VERSION` and runtime state.
    pub fn print_banner(&self) {
        self.renderer.print_header(
            &self.context.model,
            &self.context.cwd,
            self.context.auto_approve,
            Some(&self.hardware),
            self.context.num_ctx,
            self.context.provider.map(ProviderType::as_str),
        );
    }

    fn print_outcome(&mut self, outcome: CommandOutcome) -> bool {
        match outcome {
            CommandOutcome::Handled { output } => {
                if !output.is_empty() {
                    println!("{output}");
                }
                false
            }
            CommandOutcome::Error { message } => {
                self.renderer.print_error(&message);
                false
            }
            CommandOutcome::Exit { message } => {
                println!("  {}", self.theme().muted(&message));
                true
            }
        }
    }
}

impl CommandExecutor for CliRuntime {
    fn cmd_key(&mut self, key: Option<&str>) -> CommandOutcome {
        let Some(raw) = key.map(str::trim).filter(|s| !s.is_empty()) else {
            return CommandOutcome::Error {
                message: "usage: /key <api-key>".to_string(),
            };
        };

        let Some(detected) = identify_provider_from_api_key(Some(raw)) else {
            return CommandOutcome::Error {
                message: "could not identify provider from key format. Use /provider <name> with --api-key or set the env var directly.".to_string(),
            };
        };

        let env_name = get_env_key_name_for_provider(detected.as_str());
        let saved_path = match save_api_key_to_global_env(env_name, raw) {
            Ok(p) => p.to_string_lossy().to_string(),
            Err(e) => {
                return CommandOutcome::Error {
                    message: format!("failed to persist API key: {e}"),
                }
            }
        };
        let default_model = get_default_model_for_provider(detected);
        let default_ctx = get_default_context_for_provider(detected);
        self.context.provider = Some(detected);
        self.context.model = default_model.to_string();
        self.context.api_key = Some(raw.to_string());
        self.context.api_base = None;
        self.context.num_ctx = Some(default_ctx);
        self.reset_agent_loop();

        let badge = if detected.is_cloud() {
            "Cloud Frontier"
        } else {
            "Local Quantized"
        };
        CommandOutcome::Handled {
            output: format!(
                "\n  {} Identified provider: {} ({} = {})\n  {} Saved credentials to {}\n  {} active provider is now {} [{}] (model: {}, ctx: {})\n",
                self.theme().check(),
                self.theme().accent(detected.as_str()),
                env_name,
                mask_api_key(Some(raw)),
                self.theme().check(),
                self.theme().secondary(&saved_path),
                self.theme().check(),
                detected.as_str(),
                badge,
                default_model,
                format_with_commas(u64::from(default_ctx))
            ),
        }
    }

    fn cmd_provider(&mut self, name: Option<&str>) -> CommandOutcome {
        let active = self.context.provider.unwrap_or(ProviderType::Ollama);
        let Some(raw) = name.map(str::trim).filter(|s| !s.is_empty()) else {
            let mut lines = vec![
                format!(
                    "\n  {} {}\n",
                    self.theme().diamond(),
                    self.theme().strong("LLM Providers")
                ),
                format!(
                    "    {} {} [{}]\n",
                    self.theme().muted("active:"),
                    self.theme().accent(active.as_str()),
                    if active.is_cloud() { "cloud" } else { "local" }
                ),
                format!("    {}", self.theme().muted("available providers:")),
            ];
            for p in SUPPORTED_PROVIDERS {
                let is_act = p.name == active;
                let marker = if is_act {
                    self.theme().check()
                } else {
                    " ".to_string()
                };
                let tag = if p.is_cloud { "(cloud)" } else { "(local)" };
                let label = if is_act {
                    self.theme().strong(p.name.as_str())
                } else {
                    self.theme().secondary(p.name.as_str())
                };
                lines.push(format!(
                    "    {marker} {:<14} {:<9} default: {}",
                    label,
                    self.theme().dim(tag),
                    p.default_model
                ));
            }
            lines.push(format!(
                "\n  {}\n",
                self.theme()
                    .faint("switch with: /provider <name> (e.g. /provider gemini)")
            ));
            return CommandOutcome::Handled {
                output: lines.join("\n"),
            };
        };

        let Ok(target) = raw.parse::<ProviderType>() else {
            let supported: Vec<&str> = SUPPORTED_PROVIDERS
                .iter()
                .map(|p| p.name.as_str())
                .collect();
            return CommandOutcome::Error {
                message: format!(
                    "unknown provider \"{raw}\". Choose: {}",
                    supported.join(", ")
                ),
            };
        };

        let api_key = if target.is_cloud() {
            match get_api_key_for_provider(target.as_str(), None) {
                Some(k) => Some(k),
                None => {
                    let env_name = get_env_key_name_for_provider(target.as_str());
                    return CommandOutcome::Error {
                        message: format!(
                            "API key for {} is required. Set {env_name} or use /key",
                            target.as_str()
                        ),
                    };
                }
            }
        } else {
            None
        };

        let new_model = get_default_model_for_provider(target);
        let new_ctx = get_default_context_for_provider(target);
        self.context.provider = Some(target);
        self.context.model = new_model.to_string();
        self.context.api_key = api_key;
        self.context.api_base = None;
        self.context.num_ctx = Some(new_ctx);
        self.reset_agent_loop();

        let badge = if target.is_cloud() {
            "Cloud Frontier"
        } else {
            "Local Quantized"
        };
        CommandOutcome::Handled {
            output: self.renderer.format_success(&format!(
                "provider switched to {} [{badge}] (model: {new_model}, ctx: {})",
                target.as_str(),
                format_with_commas(u64::from(new_ctx))
            )),
        }
    }

    fn cmd_model(&mut self, name: Option<&str>) -> CommandOutcome {
        let Some(new_model) = name.map(str::trim).filter(|s| !s.is_empty()) else {
            return CommandOutcome::Handled {
                output: format!(
                    "\n  {}\n  {} {}\n  {}\n",
                    self.theme().strong("models"),
                    self.theme().muted("active:"),
                    self.theme().accent(&self.context.model),
                    self.theme().faint("switch with: /model <name>")
                ),
            };
        };
        self.context.model = new_model.to_string();
        self.reset_agent_loop();
        CommandOutcome::Handled {
            output: self
                .renderer
                .format_success(&format!("model switched to {new_model}")),
        }
    }

    fn cmd_auto(&mut self, enabled: Option<bool>) -> CommandOutcome {
        let new_auto = enabled.unwrap_or(!self.context.auto_approve);
        self.context.auto_approve = new_auto;
        self.reset_agent_loop();
        let msg = if new_auto {
            "autonomous mode active (permissionless tool execution)"
        } else {
            "interactive mode active (confirmation required)"
        };
        CommandOutcome::Handled {
            output: self.renderer.format_success(msg),
        }
    }

    fn cmd_verify(&mut self, command: Option<&str>) -> CommandOutcome {
        let cwd = self.cwd_path();
        let custom = command.map(str::to_string);
        let result =
            match self.block_on(async move { CodeVerifier::run(&cwd, custom.as_deref()).await }) {
                Ok(r) => r,
                Err(e) => return CommandOutcome::Error { message: e },
            };

        let Some(cmd) = result.command else {
            return CommandOutcome::Handled {
                output: format!(
                    "\n  {}\n",
                    self.theme()
                        .muted("no verification command detected in workspace")
                ),
            };
        };

        let mut lines = vec![
            format!(
                "\n  {} {}\n",
                self.theme().diamond(),
                self.theme().strong("Verification Report")
            ),
            format!(
                "    {} {}",
                self.theme().muted(&format!("{:<12}", "command")),
                self.theme().code(&cmd)
            ),
        ];
        if result.passed {
            lines.push(format!(
                "    {} {} {}\n",
                self.theme().muted(&format!("{:<12}", "status")),
                self.theme().check(),
                self.theme().success("passed (0 errors)")
            ));
        } else {
            lines.push(format!(
                "    {} {} {}",
                self.theme().muted(&format!("{:<12}", "status")),
                self.theme().cross(),
                self.theme().error("failed")
            ));
            if let Some(err) = result.error_output.filter(|s| !s.trim().is_empty()) {
                lines.push(String::new());
                for l in err.lines() {
                    lines.push(format!("    {}", self.theme().muted(l)));
                }
                lines.push(String::new());
            }
        }
        CommandOutcome::Handled {
            output: lines.join("\n"),
        }
    }

    fn cmd_undo(&mut self) -> CommandOutcome {
        let res = if let Some(ref agent) = self.agent_loop {
            agent.undo()
        } else {
            self.checkpoint.undo()
        };
        if res.success {
            CommandOutcome::Handled {
                output: self.renderer.format_success(&res.message),
            }
        } else {
            CommandOutcome::Error {
                message: res.message,
            }
        }
    }

    fn cmd_diff(&mut self, file: Option<&str>) -> CommandOutcome {
        match show_diff_tui(&self.cwd_path(), file, self.theme()) {
            Ok(output) => CommandOutcome::Handled { output },
            Err(message) => CommandOutcome::Error { message },
        }
    }

    fn cmd_commit(&mut self, message: Option<&str>) -> CommandOutcome {
        let cwd = self.cwd_path();
        let status = Command::new("git")
            .args(["status", "-s"])
            .current_dir(&cwd)
            .stdin(Stdio::null())
            .output();
        let Ok(status_out) = status else {
            return CommandOutcome::Error {
                message: "failed to run git status".to_string(),
            };
        };
        if !status_out.status.success() {
            return CommandOutcome::Error {
                message: format!(
                    "git status failed: {}",
                    String::from_utf8_lossy(&status_out.stderr).trim()
                ),
            };
        }
        if String::from_utf8_lossy(&status_out.stdout)
            .trim()
            .is_empty()
        {
            return CommandOutcome::Handled {
                output: format!(
                    "\n  {}\n",
                    self.theme().muted("clean working tree, nothing to commit")
                ),
            };
        }

        let already_staged = Command::new("git")
            .args(["diff", "--cached", "--quiet"])
            .current_dir(&cwd)
            .stdin(Stdio::null())
            .status()
            .is_ok_and(|s| s.code() == Some(1));
        let has_tracked_unstaged = !already_staged
            && Command::new("git")
                .args(["diff", "--quiet"])
                .current_dir(&cwd)
                .stdin(Stdio::null())
                .status()
                .is_ok_and(|s| s.code() == Some(1));
        if !already_staged && !has_tracked_unstaged {
            return CommandOutcome::Error {
                message: "no staged or modified tracked changes to commit. Stage untracked files explicitly with `git add <file>` first.".to_string(),
            };
        }

        let commit_msg = match message.map(str::trim).filter(|s| !s.is_empty()) {
            Some(msg) => msg.to_string(),
            None => {
                let diff_args: &[&str] = if already_staged {
                    &["diff", "--cached"]
                } else {
                    &["diff"]
                };
                let diff_text = Command::new("git")
                    .args(diff_args)
                    .current_dir(&cwd)
                    .stdin(Stdio::null())
                    .output()
                    .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                    .unwrap_or_default();
                if let Err(err) = self.ensure_agent_loop() {
                    return CommandOutcome::Error {
                        message: format!("failed to generate commit message: {err}"),
                    };
                }
                let generated = {
                    let rt = match ensure_tokio_rt(&mut self.tokio_rt) {
                        Ok(rt) => rt,
                        Err(err) => return CommandOutcome::Error { message: err },
                    };
                    let Some(ref agent) = self.agent_loop else {
                        return CommandOutcome::Error {
                            message: "agent loop unavailable".to_string(),
                        };
                    };
                    rt.block_on(agent.generate_commit_message(&diff_text))
                };
                generated.trim().to_string()
            }
        };
        if commit_msg.is_empty() {
            return CommandOutcome::Error {
                message: "generated commit message was empty. Use /commit <message>.".to_string(),
            };
        }

        if !already_staged {
            let add = Command::new("git")
                .args(["add", "-u"])
                .current_dir(&cwd)
                .output();
            match add {
                Ok(o) if o.status.success() => {}
                Ok(o) => {
                    return CommandOutcome::Error {
                        message: format!(
                            "git add -u failed: {}",
                            String::from_utf8_lossy(&o.stderr).trim()
                        ),
                    }
                }
                Err(e) => {
                    return CommandOutcome::Error {
                        message: format!("failed to run git add -u: {e}"),
                    }
                }
            }
        }

        let commit = Command::new("git")
            .args(["commit", "-m", &commit_msg])
            .current_dir(&cwd)
            .output();
        match commit {
            Ok(o) if o.status.success() => CommandOutcome::Handled {
                output: self
                    .renderer
                    .format_success(&format!("committed: \"{commit_msg}\"")),
            },
            Ok(o) => CommandOutcome::Error {
                message: format!(
                    "git commit failed: {}",
                    String::from_utf8_lossy(&o.stderr).trim()
                ),
            },
            Err(e) => CommandOutcome::Error {
                message: format!("failed to run git commit: {e}"),
            },
        }
    }

    fn cmd_stats(&self) -> CommandOutcome {
        let provider = self
            .context
            .provider
            .map(ProviderType::as_str)
            .unwrap_or("auto");
        let is_cloud = is_cloud_provider(Some(provider));
        let avg_tps = if self.stats.total_duration_ms > 0 {
            self.stats.completion_tokens as f64 / (self.stats.total_duration_ms as f64 / 1000.0)
        } else {
            0.0
        };
        let sec = self.stats.total_duration_ms as f64 / 1000.0;
        let tool_pct = if self.stats.tool_calls > 0 {
            (self.stats.successful_tool_calls as f64 / self.stats.tool_calls as f64) * 100.0
        } else {
            100.0
        };
        let active_ctx = u64::from(self.context.num_ctx.unwrap_or(262_144));

        let output = format!(
            "\n  {} {}\n\n    {:<16} {} [{}]\n    {:<16} {}\n    {:<16} {}\n    {:<16} {}\n    {:<16} {} ({} ok, {} fail) {} {}%\n    {:<16} {}\n    {:<16} {}\n    {:<16} {}\n    {:<16} {} tokens\n    {:<16} {sec:.1}s\n    {:<16} {avg_tps:.1} tok/s\n",
            self.theme().diamond(),
            self.theme().strong("Session Telemetry & Dashboard"),
            "provider",
            self.theme().accent(provider),
            if is_cloud { "Cloud Frontier" } else { "Local Quantized" },
            "model",
            self.theme().secondary(&self.context.model),
            "turns",
            self.stats.turns,
            "model calls",
            self.stats.model_calls,
            "tool calls",
            self.stats.tool_calls,
            self.stats.successful_tool_calls,
            self.stats.failed_tool_calls,
            self.theme().gauge(tool_pct, 6),
            tool_pct.round() as u64,
            "total tokens",
            format_with_commas(self.stats.total_tokens),
            "prompt tok",
            format_with_commas(self.stats.prompt_tokens),
            "output tok",
            format_with_commas(self.stats.completion_tokens),
            "active context",
            format_with_commas(active_ctx),
            "duration",
            "avg speed"
        );
        CommandOutcome::Handled { output }
    }

    fn cmd_context(&mut self, size: Option<&str>) -> CommandOutcome {
        let Some(raw) = size.map(str::trim).filter(|s| !s.is_empty()) else {
            let current = u64::from(self.context.num_ctx.unwrap_or(262_144));
            let output = format!(
                "\n  {}\n  {} {} tokens\n  {} presets:\n  {} /context 16k   (16,384 tokens)\n  {} /context 32k   (32,768 tokens - performance)\n  {} /context 64k   (65,536 tokens - large context)\n  {} /context 128k  (131,072 tokens)\n  {} /context 262k  (262,144 tokens - ultra-context)\n",
                self.theme().strong("context window"),
                self.theme().muted("active:"),
                self.theme().accent(&format_with_commas(current)),
                self.theme().muted("presets"),
                self.theme().bullet(),
                self.theme().bullet(),
                self.theme().bullet(),
                self.theme().bullet(),
                self.theme().bullet(),
            );
            return CommandOutcome::Handled { output };
        };

        match parse_context_option(raw) {
            Some(parsed) if parsed >= 1_024 => {
                self.context.num_ctx = Some(parsed);
                self.reset_agent_loop();
                CommandOutcome::Handled {
                    output: self.renderer.format_success(&format!(
                        "context window switched to {} tokens.",
                        format_with_commas(u64::from(parsed))
                    )),
                }
            }
            _ => CommandOutcome::Error {
                message: format!(
                    "invalid context size \"{raw}\". Choose 8k, 16k, 32k, 64k, 128k, or 262k."
                ),
            },
        }
    }

    fn cmd_profile(&mut self, name: Option<&str>) -> CommandOutcome {
        let Some(raw) = name.map(str::trim).filter(|s| !s.is_empty()) else {
            let output = format!(
                "\n  {}\n  {} {}\n  {} ultra-context (262K context, MoE 34)\n  {} performance   (32K context, MoE 24)\n  {} large-context (128K context, MoE 24)\n  {} balanced      (64K context, MoE 28)\n",
                self.theme().strong("inference profiles"),
                self.theme().muted("active:"),
                self.theme().accent(format_profile_name(self.profile_name)),
                self.theme().bullet(),
                self.theme().bullet(),
                self.theme().bullet(),
                self.theme().bullet(),
            );
            return CommandOutcome::Handled { output };
        };

        let profile = match parse_profile_name(raw) {
            Ok(p) => p,
            Err(message) => return CommandOutcome::Error { message },
        };
        let cfg = resolve_profile_config(profile, None);
        self.profile_name = profile;
        self.context.num_ctx = Some(cfg.context_size as u32);
        let mut merged = match self.context.llama_config.take() {
            Some(serde_json::Value::Object(map)) => map,
            _ => serde_json::Map::new(),
        };
        merged.insert(
            "profileName".to_string(),
            serde_json::Value::String(format_profile_name(profile).to_string()),
        );
        merged.insert(
            "contextSize".to_string(),
            serde_json::json!(cfg.context_size),
        );
        merged.insert("nCpuMoe".to_string(), serde_json::json!(cfg.n_cpu_moe));
        self.context.llama_config = Some(serde_json::Value::Object(merged));
        self.reset_agent_loop();
        CommandOutcome::Handled {
            output: self.renderer.format_success(&format!(
                "switched to {} profile ({} tokens)",
                format_profile_name(profile),
                format_with_commas(cfg.context_size)
            )),
        }
    }

    fn cmd_hardware(&self) -> CommandOutcome {
        let hw = &self.hardware;
        let active_ctx = u64::from(self.context.num_ctx.unwrap_or(hw.recommended_ctx as u32));
        let mut lines = vec![
            format!(
                "\n  {} {}\n",
                self.theme().diamond(),
                self.theme().strong("Hardware & Telemetry")
            ),
            format!(
                "    {:<12} {} [{:?}]",
                self.theme().muted("device"),
                self.theme().secondary(&hw.device_name),
                hw.kind
            ),
        ];
        if hw.total_vram_mb > 0 {
            let used = hw.total_vram_mb.saturating_sub(hw.free_vram_mb);
            lines.push(format!(
                "    {:<12} {:.1} GB (free: {:.1} GB, used: {:.1} GB)",
                self.theme().muted("vram"),
                hw.total_vram_mb as f64 / 1024.0,
                hw.free_vram_mb as f64 / 1024.0,
                used as f64 / 1024.0
            ));
        }
        lines.push(format!(
            "    {:<12} {:.1} GB (free: {:.1} GB)",
            self.theme().muted("ram"),
            hw.total_ram_mb as f64 / 1024.0,
            hw.free_ram_mb as f64 / 1024.0
        ));
        lines.push(format!(
            "    {:<12} {:?}",
            self.theme().muted("backend"),
            hw.backend
        ));
        lines.push(format!(
            "    {:<12} {}",
            self.theme().muted("model"),
            self.context.model
        ));
        lines.push(format!(
            "    {:<12} {} tokens (recommended: {})",
            self.theme().muted("context"),
            format_with_commas(active_ctx),
            format_with_commas(hw.recommended_ctx)
        ));
        let offload = if hw.measured_gpu_offload_verified {
            "100% gpu offload (verified)"
        } else if hw.estimated_full_offload_7b {
            "gpu offload"
        } else {
            "hybrid moe"
        };
        lines.push(format!(
            "    {:<12} {offload}",
            self.theme().muted("offload")
        ));
        if !hw.notes.is_empty() {
            lines.push(format!("\n    {}", self.theme().muted("notes:")));
            for note in &hw.notes {
                lines.push(format!("      {} {note}", self.theme().bullet()));
            }
        }
        lines.push(String::new());
        CommandOutcome::Handled {
            output: lines.join("\n"),
        }
    }

    fn cmd_mcp(&self) -> CommandOutcome {
        let cwd = self.cwd_path();
        let config_path = [cwd.join(".mcp.json"), cwd.join("mcp.json")]
            .into_iter()
            .find(|p| p.exists());
        let Some(path) = config_path else {
            return CommandOutcome::Handled {
                output: format!(
                    "\n  {}\n  {}\n  {}\n",
                    self.theme().strong("mcp servers"),
                    self.theme().muted("no active mcp servers connected"),
                    self.theme().faint(
                        "create a .mcp.json file to connect servers (e.g. sqlite, github, fetch)"
                    )
                ),
            };
        };
        let raw = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                return CommandOutcome::Error {
                    message: format!("failed to read {}: {err}", path.display()),
                }
            }
        };
        let cfg = match serde_json::from_str::<McpConfigFile>(&raw) {
            Ok(c) => c,
            Err(err) => {
                return CommandOutcome::Error {
                    message: format!("invalid MCP config {}: {err}", path.display()),
                }
            }
        };
        if cfg.mcp_servers.is_empty() {
            return CommandOutcome::Handled {
                output: format!(
                    "\n  {}\n  {}\n",
                    self.theme().strong("mcp servers"),
                    self.theme()
                        .muted(&format!("no servers defined in {}", path.display()))
                ),
            };
        }
        let mut lines = vec![format!(
            "\n  {} ({})",
            self.theme().strong("mcp servers"),
            self.theme().secondary(&path.display().to_string())
        )];
        let status = if self.agent_loop.is_some() {
            "initialized with agent loop"
        } else {
            "configured (connects on first prompt)"
        };
        for (name, server) in &cfg.mcp_servers {
            let cmd = if server.args.is_empty() {
                server.command.clone()
            } else {
                format!("{} {}", server.command, server.args.join(" "))
            };
            lines.push(format!(
                "  {} {} {} {}",
                self.theme().bullet(),
                self.theme().accent(name),
                self.theme().secondary(&cmd),
                self.theme().dim(&format!("[{status}]"))
            ));
        }
        lines.push(String::new());
        CommandOutcome::Handled {
            output: lines.join("\n"),
        }
    }

    fn cmd_tools(&self) -> CommandOutcome {
        let mut lines = vec![format!("\n  {}", self.theme().strong("available tools"))];
        for tool in canonical_tool_schemas() {
            lines.push(format!(
                "  {} {} {}",
                self.theme().bullet(),
                self.theme().secondary(&tool.name),
                self.theme().muted(&format!("- {}", tool.description))
            ));
        }
        lines.push(String::new());
        CommandOutcome::Handled {
            output: lines.join("\n"),
        }
    }

    fn cmd_memory(&self) -> CommandOutcome {
        let mut mem = SessionMemory::new(
            &self.cwd_path(),
            self.context
                .session_dir
                .as_deref()
                .map(std::path::Path::new),
        );
        if !mem.has_previous_session() {
            return CommandOutcome::Handled {
                output: format!(
                    "\n  {}\n",
                    self.theme()
                        .muted("no saved session memory in .locode/session.json")
                ),
            };
        }
        let Some(data) = mem.load_session(None) else {
            return CommandOutcome::Handled {
                output: format!(
                    "\n  {}\n",
                    self.theme()
                        .muted("session memory file is empty or invalid")
                ),
            };
        };
        let mut lines = vec![
            format!("\n  {}", self.theme().strong("persisted memory")),
            format!("  {}  {}", self.theme().muted("updated:"), data.updated_at),
            format!("  {}    {}", self.theme().muted("model:"), data.model),
            format!(
                "  {} {}",
                self.theme().muted("messages:"),
                data.messages.len()
            ),
        ];
        if !data.recent_files.is_empty() {
            lines.push(format!(
                "  {}    {}",
                self.theme().muted("files:"),
                data.recent_files.join(", ")
            ));
        }
        if !data.last_decisions.is_empty() {
            lines.push(format!("  {}", self.theme().muted("decisions:")));
            for d in &data.last_decisions {
                lines.push(format!("    {} {d}", self.theme().bullet()));
            }
        }
        lines.push(String::new());
        CommandOutcome::Handled {
            output: lines.join("\n"),
        }
    }

    fn cmd_clear(&mut self) -> CommandOutcome {
        if let Some(ref mut agent) = self.agent_loop {
            if let Err(err) = agent.clear_history() {
                return CommandOutcome::Error {
                    message: format!("failed to clear conversation history: {err}"),
                };
            }
        } else {
            let mem = SessionMemory::new(&self.cwd_path(), None);
            if let Err(err) = mem.clear_session() {
                return CommandOutcome::Error {
                    message: format!("failed to clear session memory: {err}"),
                };
            }
        }
        self.stats = SessionStats::default();
        CommandOutcome::Handled {
            output: self.renderer.format_success("conversation memory reset"),
        }
    }

    fn cmd_help(&self) -> CommandOutcome {
        CommandOutcome::Handled {
            output: format_help(self.theme()),
        }
    }
}

fn parse_profile_name(raw: &str) -> Result<InferenceProfileName, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ultra-context" | "262k" => Ok(InferenceProfileName::UltraContext),
        "performance" => Ok(InferenceProfileName::Performance),
        "large-context" | "128k" => Ok(InferenceProfileName::LargeContext),
        "balanced" | "64k" => Ok(InferenceProfileName::Balanced),
        other => Err(format!(
            "unknown profile \"{other}\". Choose: ultra-context, performance, large-context, balanced."
        )),
    }
}

fn format_profile_name(profile: InferenceProfileName) -> &'static str {
    match profile {
        InferenceProfileName::UltraContext => "ultra-context",
        InferenceProfileName::Performance => "performance",
        InferenceProfileName::LargeContext => "large-context",
        InferenceProfileName::Balanced => "balanced",
        InferenceProfileName::Custom => "custom",
    }
}

fn run_repl(runtime: &mut CliRuntime) {
    runtime.print_banner();
    loop {
        let prov = runtime
            .context
            .provider
            .map(ProviderType::as_str)
            .unwrap_or("ollama")
            .to_string();
        let last_tps = if runtime.stats.total_duration_ms > 0 {
            Some(
                runtime.stats.completion_tokens as f64
                    / (runtime.stats.total_duration_ms as f64 / 1000.0),
            )
        } else {
            None
        };
        runtime.renderer.print_status_hud(
            &runtime.context.model,
            &prov,
            runtime.context.num_ctx,
            None,
            runtime.context.auto_approve,
            None,
            last_tps,
        );

        let mode_tag = if runtime.context.auto_approve {
            runtime.theme().accent("auto")
        } else {
            runtime.theme().muted("safe")
        };
        let prefix = format!(
            "{} {} {mode_tag} {} ",
            runtime.theme().muted("locode"),
            runtime.theme().faint("·"),
            runtime.theme().prompt_glyph()
        );

        match read_interactive_prompt(&prefix) {
            Ok(PromptOutcome::Eof) => {
                println!("\n{}", runtime.theme().muted("Exiting Locode."));
                break;
            }
            Ok(PromptOutcome::Interrupted) => {
                println!("^C\n{}", runtime.theme().muted("Exiting Locode."));
                break;
            }
            Ok(PromptOutcome::Line(line)) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.starts_with('/') {
                    if let Some(outcome) = dispatch_slash_line(trimmed, runtime) {
                        if runtime.print_outcome(outcome) {
                            break;
                        }
                        continue;
                    }
                }
                match runtime.run_prompt(trimmed) {
                    Ok(reply) => runtime.print_prompt_reply(&reply),
                    Err(err) => runtime.renderer.print_error(&err),
                }
            }
            Err(err) => {
                runtime.renderer.print_error(&format!("input error: {err}"));
                break;
            }
        }
    }
    runtime.shutdown();
}

fn main() {
    let cli = Cli::parse();

    // Ultra-fast path: zero hardware probe, zero .env load, zero tokio init.
    if cli.version {
        println!("{LOCODE_VERSION}");
        return;
    }

    let _ = crate::theme::load_persisted_theme();
    let mut prompt_text = cli.prompt.join(" ").trim().to_string();
    if let Some(ref file) = cli.file {
        match std::fs::read_to_string(file) {
            Ok(contents) => prompt_text = contents.trim().to_string(),
            Err(err) => {
                let mut renderer = TerminalRenderer::new();
                renderer.print_error(&format!("Failed to load prompt file \"{file}\": {err}"));
                std::process::exit(1);
            }
        }
    }

    let mut runtime = match CliRuntime::from_cli(&cli) {
        Ok(rt) => rt,
        Err(err) => {
            let mut renderer = TerminalRenderer::new();
            renderer.print_error(&err);
            std::process::exit(1);
        }
    };

    if cli.resume {
        runtime.print_banner();
        match runtime.resume_from_journal() {
            Ok(None) => {
                runtime
                    .renderer
                    .print_warning("No durable execution journal found in .locode/journal.");
            }
            Ok(Some(reply)) => runtime.print_prompt_reply(&reply),
            Err(err) => {
                runtime.renderer.print_error(&err);
                runtime.shutdown();
                std::process::exit(1);
            }
        }
        runtime.shutdown();
        return;
    }

    if !prompt_text.is_empty() {
        if prompt_text.starts_with('/') {
            if let Some(outcome) = dispatch_slash_line(&prompt_text, &mut runtime) {
                let is_error = matches!(outcome, CommandOutcome::Error { .. });
                runtime.print_outcome(outcome);
                runtime.shutdown();
                if is_error {
                    std::process::exit(1);
                }
                return;
            }
        }
        runtime.print_banner();
        println!(
            "  {} {}\n",
            runtime.theme().prompt_glyph(),
            runtime.theme().strong(&prompt_text)
        );
        match runtime.run_prompt(&prompt_text) {
            Ok(reply) => runtime.print_prompt_reply(&reply),
            Err(err) => {
                runtime.renderer.print_error(&err);
                runtime.shutdown();
                std::process::exit(1);
            }
        }
        runtime.shutdown();
        return;
    }

    let _ = default_global_env_path();
    run_repl(&mut runtime);
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn clap_definition_has_no_conflicts() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_long_and_short_version_flags() {
        let long_cli = Cli::try_parse_from(["locode", "--version"]).expect("--version parses");
        assert!(long_cli.version);

        let short_cli = Cli::try_parse_from(["locode", "-V"]).expect("-V parses");
        assert!(short_cli.version);
    }

    #[test]
    fn parses_all_cli_flags_from_ts_parity_spec() {
        let cli = Cli::try_parse_from([
            "locode",
            "-p",
            "anthropic",
            "-m",
            "claude-sonnet-5.5",
            "-c",
            "64k",
            "--profile",
            "performance",
            "--model-path",
            "/models/qwen.gguf",
            "--llama-server",
            "/bin/llama-server",
            "--port",
            "9090",
            "--no-auto-start",
            "--api-base",
            "http://127.0.0.1:9090/v1",
            "--api-key",
            "sk-ant-test",
            "-y",
            "--auto",
            "--resume",
            "-f",
            "prompt.md",
            "-d",
            "/workspace",
            "--architect",
            "claude-opus",
            "--allow-test-edits",
            "--mode",
            "architect",
            "--host",
            "http://127.0.0.1:11435",
            "fix",
            "the",
            "bug",
        ])
        .expect("all flags parse");

        assert_eq!(cli.provider.as_deref(), Some("anthropic"));
        assert_eq!(cli.model.as_deref(), Some("claude-sonnet-5.5"));
        assert_eq!(cli.ctx.as_deref(), Some("64k"));
        assert_eq!(cli.profile.as_deref(), Some("performance"));
        assert_eq!(cli.model_path.as_deref(), Some("/models/qwen.gguf"));
        assert_eq!(cli.llama_server.as_deref(), Some("/bin/llama-server"));
        assert_eq!(cli.port, Some(9090));
        assert!(cli.no_auto_start);
        assert_eq!(cli.api_base.as_deref(), Some("http://127.0.0.1:9090/v1"));
        assert_eq!(cli.api_key.as_deref(), Some("sk-ant-test"));
        assert!(cli.yes);
        assert!(cli.auto);
        assert!(cli.resume);
        assert_eq!(cli.file.as_deref(), Some("prompt.md"));
        assert_eq!(cli.dir.as_deref(), Some("/workspace"));
        assert_eq!(cli.architect.as_deref(), Some("claude-opus"));
        assert!(cli.allow_test_edits);
        assert_eq!(cli.mode, "architect");
        assert_eq!(cli.host, "http://127.0.0.1:11435");
        assert_eq!(cli.prompt, vec!["fix", "the", "bug"]);
    }

    #[test]
    fn parses_no_args_and_defaults() {
        let cli = Cli::try_parse_from(["locode"]).expect("no args parses");
        assert!(!cli.version);
        assert!(!cli.yes);
        assert!(!cli.auto);
        assert!(!cli.no_auto_start);
        assert!(!cli.resume);
        assert!(!cli.allow_test_edits);
        assert_eq!(cli.mode, "worker");
        assert_eq!(cli.host, "http://127.0.0.1:11434");
        assert!(cli.prompt.is_empty());
    }

    #[test]
    fn help_succeeds_without_error() {
        let err = Cli::try_parse_from(["locode", "--help"]).expect_err("--help exits via clap");
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        assert_eq!(err.exit_code(), 0);
    }

    #[test]
    fn version_constant_is_expected_format_and_not_hardcoded() {
        assert_eq!(LOCODE_VERSION, env!("CARGO_PKG_VERSION"));
        assert!(!LOCODE_VERSION.is_empty());
        let src = include_str!("main.rs");
        assert!(src.contains("LOCODE_VERSION"));
        assert!(!src.contains("\"0.5.0\""));
    }

    #[test]
    fn cli_runtime_executes_real_core_commands() {
        let tmp = std::env::temp_dir().join(format!("locode-cli-rt-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);

        let cli = Cli::try_parse_from([
            "locode",
            "-p",
            "ollama",
            "-m",
            "test-model",
            "-c",
            "32k",
            "-d",
            tmp.to_str().unwrap_or("."),
        ])
        .expect("parse cli");

        let mut rt = CliRuntime::from_cli(&cli).expect("runtime init");
        assert_eq!(rt.context.model, "test-model");
        assert_eq!(rt.context.num_ctx, Some(32_768));

        // Tools lists real 12 canonical tools from locode-core.
        match rt.cmd_tools() {
            CommandOutcome::Handled { output } => {
                assert!(output.contains("view_file"));
                assert!(output.contains("edit_file"));
                assert!(output.contains("delegate_task"));
            }
            other => panic!("unexpected tools outcome: {other:?}"),
        }

        // Auto toggle updates live AgentContext.
        assert!(!rt.context.auto_approve);
        let _ = rt.cmd_auto(None);
        assert!(rt.context.auto_approve);
        let _ = rt.cmd_auto(Some(false));
        assert!(!rt.context.auto_approve);

        // Context & profile updates live AgentContext.
        let _ = rt.cmd_context(Some("64k"));
        assert_eq!(rt.context.num_ctx, Some(65_536));
        let _ = rt.cmd_profile(Some("performance"));
        assert_eq!(rt.context.num_ctx, Some(32_768));

        // Hardware, stats, mcp, memory, help all return Handled cleanly.
        assert!(matches!(rt.cmd_hardware(), CommandOutcome::Handled { .. }));
        assert!(matches!(rt.cmd_stats(), CommandOutcome::Handled { .. }));
        assert!(matches!(rt.cmd_mcp(), CommandOutcome::Handled { .. }));
        assert!(matches!(rt.cmd_memory(), CommandOutcome::Handled { .. }));
        assert!(matches!(rt.cmd_help(), CommandOutcome::Handled { .. }));
        assert!(matches!(rt.cmd_exit(), CommandOutcome::Exit { .. }));

        // /mcp reflects real .mcp.json configuration.
        let mcp_path = tmp.join(".mcp.json");
        std::fs::write(
            &mcp_path,
            r#"{"mcpServers":{"demo":{"command":"echo","args":["hi"]}}}"#,
        )
        .expect("write .mcp.json");
        match rt.cmd_mcp() {
            CommandOutcome::Handled { output } => {
                assert!(output.contains("demo"));
                assert!(output.contains("echo hi"));
            }
            other => panic!("unexpected mcp outcome: {other:?}"),
        }

        // resume_from_journal reports None cleanly when no journal exists.
        assert_eq!(rt.resume_from_journal().expect("resume check"), None);
        rt.shutdown();

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_runtime_seam_plugs_in_custom_agent_runner() {
        struct TestRunner;
        impl AgentRunner for TestRunner {
            fn run_prompt(&mut self, prompt: &str, ctx: &AgentContext) -> Result<String, String> {
                Ok(format!("ran:{prompt}:{}", ctx.model))
            }
        }

        let cli = Cli::try_parse_from(["locode", "-p", "ollama", "-m", "m1"]).expect("parse cli");
        let mut rt = CliRuntime::from_cli(&cli).expect("runtime init");
        rt.agent_runner = Some(Box::new(TestRunner));
        assert_eq!(rt.run_prompt("ping").expect("ok"), "ran:ping:m1");
    }

    #[test]
    fn cli_runs_real_prompt_end_to_end_via_agent_loop_over_loopback_openai_sse() {
        use std::io::{BufRead, BufReader};
        use std::net::TcpListener;
        use std::sync::Mutex;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let captured_requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_clone = Arc::clone(&captured_requests);

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept request");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut req_line = String::new();
            let _ = reader.read_line(&mut req_line);

            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    if k.eq_ignore_ascii_case("content-length") {
                        content_length = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body_bytes = vec![0u8; content_length];
            let _ = std::io::Read::read_exact(&mut reader, &mut body_bytes);
            let body = String::from_utf8_lossy(&body_bytes).to_string();
            captured_clone
                .lock()
                .expect("capture lock")
                .push(format!("{req_line}\n{body}"));

            let sse = concat!(
                "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello \"},\"finish_reason\":null}]}\n\n",
                "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"from AgentLoop!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":5,\"total_tokens\":19}}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        });

        let tmp = std::env::temp_dir().join(format!(
            "locode-cli-e2e-{}-{}",
            std::process::id(),
            addr.port()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp workspace");

        let api_base = format!("http://127.0.0.1:{}/v1", addr.port());
        let cli = Cli::try_parse_from([
            "locode",
            "-p",
            "llamacpp",
            "--no-auto-start",
            "--api-base",
            &api_base,
            "-m",
            "test-local",
            "-c",
            "32k",
            "-y",
            "-d",
            tmp.to_str().expect("utf8 tmp"),
        ])
        .expect("parse cli");

        let mut rt = CliRuntime::from_cli(&cli).expect("runtime init");
        rt.event_state
            .emit_to_terminal
            .store(false, Ordering::SeqCst);

        let reply = rt
            .run_prompt("Reply with a short greeting")
            .expect("AgentLoop prompt succeeded");
        assert_eq!(reply, "Hello from AgentLoop!");
        assert!(
            rt.last_streamed_tokens >= 2,
            "expected streamed SSE chunks, got {}",
            rt.last_streamed_tokens
        );

        // Live stats reflect AgentLoop telemetry.
        assert!(rt.stats.turns >= 1);
        assert!(rt.stats.model_calls >= 1);
        assert_eq!(rt.stats.prompt_tokens, 14);
        assert_eq!(rt.stats.completion_tokens, 5);
        assert_eq!(rt.stats.total_tokens, 19);

        // /stats, /memory, /undo, /clear all work cleanly against live state.
        match rt.cmd_stats() {
            CommandOutcome::Handled { output } => {
                assert!(output.contains("19"));
                assert!(output.contains("test-local"));
            }
            other => panic!("unexpected stats outcome: {other:?}"),
        }
        assert!(matches!(rt.cmd_memory(), CommandOutcome::Handled { .. }));
        assert!(matches!(
            rt.cmd_undo(),
            CommandOutcome::Handled { .. } | CommandOutcome::Error { .. }
        ));
        assert!(matches!(rt.cmd_clear(), CommandOutcome::Handled { .. }));
        assert_eq!(rt.stats.turns, 0);

        server.join().expect("server thread finished");
        let captured = captured_requests.lock().expect("capture lock");
        assert_eq!(captured.len(), 1);
        assert!(captured[0].contains("/v1/chat/completions"));
        assert!(captured[0].contains("Reply with a short greeting"));

        rt.shutdown();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn profile_aliases_and_merge_preserve_existing_llama_config() {
        assert_eq!(
            parse_profile_name("128k").expect("128k"),
            InferenceProfileName::LargeContext
        );
        assert_eq!(
            parse_profile_name("64k").expect("64k"),
            InferenceProfileName::Balanced
        );
        assert_eq!(
            parse_profile_name("262k").expect("262k"),
            InferenceProfileName::UltraContext
        );
        assert_eq!(
            resolve_profile_config(InferenceProfileName::LargeContext, None).context_size,
            131_072
        );
        assert_eq!(
            resolve_profile_config(InferenceProfileName::Balanced, None).context_size,
            65_536
        );

        // Exercise actual `cmd_profile` merge and display output.
        let tmp = std::env::temp_dir().join(format!(
            "locode-cli-profile-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("epoch")
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let model_path = tmp.join("custom.gguf");
        let server_path = tmp.join("llama-server.exe");
        let cli = Cli::try_parse_from([
            "locode",
            "-p",
            "llamacpp",
            "-m",
            "my-alias",
            "--model-path",
            model_path.to_str().expect("utf8 model"),
            "--llama-server",
            server_path.to_str().expect("utf8 server"),
            "--port",
            "19123",
            "--no-auto-start",
            "--profile",
            "balanced",
            "-d",
            tmp.to_str().expect("utf8 tmp"),
        ])
        .expect("parse cli");
        let mut rt = CliRuntime::from_cli(&cli).expect("runtime init");
        match rt.cmd_profile(None) {
            CommandOutcome::Handled { output } => {
                assert!(output.contains("128K context"), "output: {output}");
                assert!(output.contains("64K context"), "output: {output}");
            }
            other => panic!("unexpected listing outcome: {other:?}"),
        }
        assert!(matches!(
            rt.cmd_profile(Some("128k")),
            CommandOutcome::Handled { .. }
        ));
        let cfg = rt.context.llama_config.as_ref().expect("llama_config");
        assert_eq!(
            cfg.get("profileName").and_then(|v| v.as_str()),
            Some("large-context")
        );
        assert_eq!(
            cfg.get("contextSize").and_then(|v| v.as_u64()),
            Some(131_072)
        );
        assert_eq!(cfg.get("nCpuMoe").and_then(|v| v.as_u64()), Some(24));
        // Existing fields MUST be preserved across profile switches.
        assert_eq!(
            cfg.get("modelPath").and_then(|v| v.as_str()),
            Some(tmp.join("custom.gguf").to_string_lossy().as_ref())
        );
        assert_eq!(
            cfg.get("modelAlias").and_then(|v| v.as_str()),
            Some("my-alias")
        );
        assert_eq!(
            cfg.get("serverPath").and_then(|v| v.as_str()),
            Some(tmp.join("llama-server.exe").to_string_lossy().as_ref())
        );
        assert_eq!(cfg.get("port").and_then(|v| v.as_u64()), Some(19123));
        assert_eq!(cfg.get("autoStart").and_then(|v| v.as_bool()), Some(false));
        rt.shutdown();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cmd_commit_respects_staged_changes_and_never_adds_untracked_secrets() {
        let tmp = std::env::temp_dir().join(format!(
            "locode-cli-commit-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("epoch")
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let git = |args: &[&str]| {
            let out = Command::new("git")
                .args(args)
                .current_dir(&tmp)
                .output()
                .expect("git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).to_string()
        };
        git(&["init"]);
        git(&["config", "user.email", "test@example.com"]);
        git(&["config", "user.name", "Test"]);
        std::fs::write(tmp.join("a.txt"), "v1\n").expect("write a");
        std::fs::write(tmp.join("b.txt"), "v1\n").expect("write b");
        git(&["add", "a.txt", "b.txt"]);
        git(&["commit", "-m", "initial"]);

        let cli = Cli::try_parse_from([
            "locode",
            "-p",
            "llamacpp",
            "-m",
            "test-local",
            "--port",
            "19124",
            "--no-auto-start",
            "-d",
            tmp.to_str().expect("utf8 tmp"),
        ])
        .expect("parse cli");
        let mut rt = CliRuntime::from_cli(&cli).expect("runtime init");

        // 1. Untracked-only file must error and NOT be committed.
        std::fs::write(tmp.join(".env"), "SECRET=123\n").expect("write .env");
        assert!(matches!(
            rt.cmd_commit(Some("should fail")),
            CommandOutcome::Error { .. }
        ));

        // 2. Staged a.txt + unstaged b.txt + untracked .env -> commits ONLY a.txt.
        std::fs::write(tmp.join("a.txt"), "v2\n").expect("update a");
        std::fs::write(tmp.join("b.txt"), "v2\n").expect("update b");
        git(&["add", "a.txt"]);
        assert!(matches!(
            rt.cmd_commit(Some("commit only staged")),
            CommandOutcome::Handled { .. }
        ));
        let files_in_commit = git(&["show", "--name-only", "--pretty=format:"]);
        assert_eq!(files_in_commit.trim(), "a.txt");
        assert!(git(&["status", "--porcelain"]).contains(".env"));
        assert!(git(&["status", "--porcelain"]).contains("b.txt"));

        // 3. Tracked unstaged b.txt + untracked .env -> commits b.txt via `git add -u`, NOT .env.
        assert!(matches!(
            rt.cmd_commit(Some("commit tracked only")),
            CommandOutcome::Handled { .. }
        ));
        let files_in_commit2 = git(&["show", "--name-only", "--pretty=format:"]);
        assert_eq!(files_in_commit2.trim(), "b.txt");
        assert!(git(&["status", "--porcelain"]).contains(".env"));

        rt.shutdown();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

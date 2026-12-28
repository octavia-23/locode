//! Pure slash command parser and executor trait for all 18 canonical REPL commands (`FP-S56`).
//!
//! Port of `src/ui/commands.ts` preserving exact command names, aliases, and semantics.

use crate::theme::Theme;

/// Metadata describing a single canonical slash command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommandSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub usage: &'static str,
    pub description: &'static str,
}

/// Canonical table of all 18 slash commands matching `src/ui/commands.ts`.
pub const SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        name: "/key",
        aliases: &["/apikey", "/auth"],
        usage: "/key [key]",
        description: "Configure API key with auto-detection & model discovery",
    },
    SlashCommandSpec {
        name: "/provider",
        aliases: &[],
        usage: "/provider [name]",
        description: "Switch active provider (gemini, anthropic, openai, llamacpp, ollama)",
    },
    SlashCommandSpec {
        name: "/model",
        aliases: &[],
        usage: "/model [name]",
        description: "Switch active LLM on the fly",
    },
    SlashCommandSpec {
        name: "/auto",
        aliases: &["/yes"],
        usage: "/auto [on|off]",
        description: "Toggle autonomous zero-confirmation mode",
    },
    SlashCommandSpec {
        name: "/verify",
        aliases: &[],
        usage: "/verify [cmd]",
        description: "Run linter & automated test suite",
    },
    SlashCommandSpec {
        name: "/undo",
        aliases: &[],
        usage: "/undo",
        description: "Rollback workspace to checkpoint before last turn",
    },
    SlashCommandSpec {
        name: "/diff",
        aliases: &[],
        usage: "/diff [file]",
        description: "Inspect colored diff and pending modifications",
    },
    SlashCommandSpec {
        name: "/commit",
        aliases: &[],
        usage: "/commit [msg]",
        description: "Stage and commit workspace changes with git",
    },
    SlashCommandSpec {
        name: "/stats",
        aliases: &[],
        usage: "/stats",
        description: "Display session token count and generation speed",
    },
    SlashCommandSpec {
        name: "/context",
        aliases: &["/ctx"],
        usage: "/context [sz]",
        description: "Switch context window (16k, 32k, 64k, 128k, 262k)",
    },
    SlashCommandSpec {
        name: "/profile",
        aliases: &[],
        usage: "/profile [p]",
        description:
            "Switch inference profile (ultra-context, performance, large-context, balanced)",
    },
    SlashCommandSpec {
        name: "/hardware",
        aliases: &[],
        usage: "/hardware",
        description: "Inspect GPU, VRAM, and offload telemetry",
    },
    SlashCommandSpec {
        name: "/mcp",
        aliases: &[],
        usage: "/mcp",
        description: "List connected MCP servers and external tools",
    },
    SlashCommandSpec {
        name: "/tools",
        aliases: &[],
        usage: "/tools",
        description: "List registered agent tools",
    },
    SlashCommandSpec {
        name: "/memory",
        aliases: &[],
        usage: "/memory",
        description: "View persisted project session memory",
    },
    SlashCommandSpec {
        name: "/clear",
        aliases: &[],
        usage: "/clear",
        description: "Reset conversation memory",
    },
    SlashCommandSpec {
        name: "/help",
        aliases: &[],
        usage: "/help",
        description: "Show available slash commands",
    },
    SlashCommandSpec {
        name: "/exit",
        aliases: &["/quit"],
        usage: "/exit",
        description: "Exit locode",
    },
];

/// Parsed representation of the 18 canonical slash commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Key { key: Option<String> },
    Provider { name: Option<String> },
    Model { name: Option<String> },
    Auto { enabled: Option<bool> },
    Verify { command: Option<String> },
    Undo,
    Diff { file: Option<String> },
    Commit { message: Option<String> },
    Stats,
    Context { size: Option<String> },
    Profile { name: Option<String> },
    Hardware,
    Mcp,
    Tools,
    Memory,
    Clear,
    Help,
    Exit,
}

/// Result of parsing a line of user input as a potential slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseCommandResult {
    NotACommand,
    Command(SlashCommand),
    Unknown {
        raw: String,
    },
    InvalidArg {
        command: &'static str,
        message: String,
    },
}

/// Result returned when executing a parsed slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandOutcome {
    Handled { output: String },
    Exit { message: String },
    Error { message: String },
}

/// Parses context size flags/arguments such as `8k`, `16k`, `32k`, `64k`, `128k`, `192k`, `256k`, `262k`, or raw integers.
pub fn parse_context_option(raw: &str) -> Option<u32> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    match lower.as_str() {
        "8k" => Some(8_192),
        "16k" => Some(16_384),
        "32k" => Some(32_768),
        "64k" => Some(65_536),
        "128k" => Some(131_072),
        "192k" => Some(196_608),
        "256k" | "262k" => Some(262_144),
        _ => {
            if let Some(num) = lower.strip_suffix("kb").or_else(|| lower.strip_suffix('k')) {
                let parsed = num.parse::<u32>().ok()?;
                parsed.checked_mul(1_024)
            } else {
                lower.parse::<u32>().ok()
            }
        }
    }
}

/// Parses a user input line into one of the 18 canonical slash commands.
pub fn parse_slash_command(input: &str) -> ParseCommandResult {
    let trimmed = input.trim();
    if !trimmed.starts_with('/') {
        return ParseCommandResult::NotACommand;
    }

    let mut parts = trimmed.split_whitespace();
    let cmd = parts.next().unwrap_or("").to_ascii_lowercase();
    let rest = parts.collect::<Vec<_>>().join(" ");
    let opt_arg = if rest.is_empty() { None } else { Some(rest) };

    match cmd.as_str() {
        "/key" | "/apikey" | "/auth" => {
            ParseCommandResult::Command(SlashCommand::Key { key: opt_arg })
        }
        "/provider" => ParseCommandResult::Command(SlashCommand::Provider { name: opt_arg }),
        "/model" => ParseCommandResult::Command(SlashCommand::Model { name: opt_arg }),
        "/auto" | "/yes" => match opt_arg
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            None => ParseCommandResult::Command(SlashCommand::Auto { enabled: None }),
            Some("on" | "true" | "1" | "yes") => ParseCommandResult::Command(SlashCommand::Auto {
                enabled: Some(true),
            }),
            Some("off" | "false" | "0" | "no") => ParseCommandResult::Command(SlashCommand::Auto {
                enabled: Some(false),
            }),
            Some(other) => ParseCommandResult::InvalidArg {
                command: "/auto",
                message: format!(
                    "invalid /auto value \"{other}\". Use on, off, true, false, yes, or no."
                ),
            },
        },
        "/verify" => ParseCommandResult::Command(SlashCommand::Verify { command: opt_arg }),
        "/undo" => ParseCommandResult::Command(SlashCommand::Undo),
        "/diff" => ParseCommandResult::Command(SlashCommand::Diff { file: opt_arg }),
        "/commit" => ParseCommandResult::Command(SlashCommand::Commit { message: opt_arg }),
        "/stats" => ParseCommandResult::Command(SlashCommand::Stats),
        "/context" | "/ctx" => {
            if let Some(ref raw) = opt_arg {
                match parse_context_option(raw) {
                    Some(v) if v >= 1_024 => {
                        ParseCommandResult::Command(SlashCommand::Context { size: opt_arg })
                    }
                    _ => ParseCommandResult::InvalidArg {
                        command: "/context",
                        message: format!(
                            "invalid context size \"{raw}\". Choose 8k, 16k, 32k, 64k, 128k, or 262k."
                        ),
                    },
                }
            } else {
                ParseCommandResult::Command(SlashCommand::Context { size: None })
            }
        }
        "/profile" => ParseCommandResult::Command(SlashCommand::Profile { name: opt_arg }),
        "/hardware" => ParseCommandResult::Command(SlashCommand::Hardware),
        "/mcp" => ParseCommandResult::Command(SlashCommand::Mcp),
        "/tools" => ParseCommandResult::Command(SlashCommand::Tools),
        "/memory" => ParseCommandResult::Command(SlashCommand::Memory),
        "/clear" => ParseCommandResult::Command(SlashCommand::Clear),
        "/help" => ParseCommandResult::Command(SlashCommand::Help),
        "/exit" | "/quit" => ParseCommandResult::Command(SlashCommand::Exit),
        _ if cmd.len() > 1 && cmd[1..].contains('/') => ParseCommandResult::NotACommand,
        _ => ParseCommandResult::Unknown { raw: cmd },
    }
}

/// Renders the `/help` table from the canonical `SLASH_COMMANDS` list.
pub fn format_help(theme: &Theme) -> String {
    let mut lines = vec![format!(
        "\n  {} {}\n",
        theme.diamond(),
        theme.strong("Commands")
    )];
    let col_width = 18;
    for spec in SLASH_COMMANDS {
        lines.push(format!(
            "    {} {}",
            theme.accent(&format!("{:<col_width$}", spec.usage)),
            theme.muted(spec.description)
        ));
    }
    lines.push(String::new());
    lines.join("\n")
}

/// Executor trait implemented by `CliRuntime` (and test doubles) to handle all 18 slash commands.
pub trait CommandExecutor {
    fn cmd_key(&mut self, key: Option<&str>) -> CommandOutcome;
    fn cmd_provider(&mut self, name: Option<&str>) -> CommandOutcome;
    fn cmd_model(&mut self, name: Option<&str>) -> CommandOutcome;
    fn cmd_auto(&mut self, enabled: Option<bool>) -> CommandOutcome;
    fn cmd_verify(&mut self, command: Option<&str>) -> CommandOutcome;
    fn cmd_undo(&mut self) -> CommandOutcome;
    fn cmd_diff(&mut self, file: Option<&str>) -> CommandOutcome;
    fn cmd_commit(&mut self, message: Option<&str>) -> CommandOutcome;
    fn cmd_stats(&self) -> CommandOutcome;
    fn cmd_context(&mut self, size: Option<&str>) -> CommandOutcome;
    fn cmd_profile(&mut self, name: Option<&str>) -> CommandOutcome;
    fn cmd_hardware(&self) -> CommandOutcome;
    fn cmd_mcp(&self) -> CommandOutcome;
    fn cmd_tools(&self) -> CommandOutcome;
    fn cmd_memory(&self) -> CommandOutcome;
    fn cmd_clear(&mut self) -> CommandOutcome;
    fn cmd_help(&self) -> CommandOutcome {
        CommandOutcome::Handled {
            output: format_help(&Theme::new()),
        }
    }
    fn cmd_exit(&mut self) -> CommandOutcome {
        CommandOutcome::Exit {
            message: "bye".to_string(),
        }
    }
}

/// Dispatches a parsed [`SlashCommand`] to the given [`CommandExecutor`].
pub fn execute_command<E: CommandExecutor>(cmd: &SlashCommand, exec: &mut E) -> CommandOutcome {
    match cmd {
        SlashCommand::Key { key } => exec.cmd_key(key.as_deref()),
        SlashCommand::Provider { name } => exec.cmd_provider(name.as_deref()),
        SlashCommand::Model { name } => exec.cmd_model(name.as_deref()),
        SlashCommand::Auto { enabled } => exec.cmd_auto(*enabled),
        SlashCommand::Verify { command } => exec.cmd_verify(command.as_deref()),
        SlashCommand::Undo => exec.cmd_undo(),
        SlashCommand::Diff { file } => exec.cmd_diff(file.as_deref()),
        SlashCommand::Commit { message } => exec.cmd_commit(message.as_deref()),
        SlashCommand::Stats => exec.cmd_stats(),
        SlashCommand::Context { size } => exec.cmd_context(size.as_deref()),
        SlashCommand::Profile { name } => exec.cmd_profile(name.as_deref()),
        SlashCommand::Hardware => exec.cmd_hardware(),
        SlashCommand::Mcp => exec.cmd_mcp(),
        SlashCommand::Tools => exec.cmd_tools(),
        SlashCommand::Memory => exec.cmd_memory(),
        SlashCommand::Clear => exec.cmd_clear(),
        SlashCommand::Help => exec.cmd_help(),
        SlashCommand::Exit => exec.cmd_exit(),
    }
}

/// Parses and dispatches a raw user line, returning `None` if it is not a slash command.
pub fn dispatch_slash_line<E: CommandExecutor>(
    input: &str,
    exec: &mut E,
) -> Option<CommandOutcome> {
    match parse_slash_command(input) {
        ParseCommandResult::NotACommand => None,
        ParseCommandResult::Command(cmd) => Some(execute_command(&cmd, exec)),
        ParseCommandResult::Unknown { raw } => Some(CommandOutcome::Error {
            message: format!("unknown command \"{raw}\". Type /help for options."),
        }),
        ParseCommandResult::InvalidArg { message, .. } => Some(CommandOutcome::Error { message }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct RecordingExecutor {
        calls: Vec<String>,
    }

    impl RecordingExecutor {
        fn record(&mut self, label: impl Into<String>) -> CommandOutcome {
            let label = label.into();
            self.calls.push(label.clone());
            CommandOutcome::Handled { output: label }
        }
    }

    impl CommandExecutor for RecordingExecutor {
        fn cmd_key(&mut self, key: Option<&str>) -> CommandOutcome {
            self.record(format!("key:{key:?}"))
        }
        fn cmd_provider(&mut self, name: Option<&str>) -> CommandOutcome {
            self.record(format!("provider:{name:?}"))
        }
        fn cmd_model(&mut self, name: Option<&str>) -> CommandOutcome {
            self.record(format!("model:{name:?}"))
        }
        fn cmd_auto(&mut self, enabled: Option<bool>) -> CommandOutcome {
            self.record(format!("auto:{enabled:?}"))
        }
        fn cmd_verify(&mut self, command: Option<&str>) -> CommandOutcome {
            self.record(format!("verify:{command:?}"))
        }
        fn cmd_undo(&mut self) -> CommandOutcome {
            self.record("undo")
        }
        fn cmd_diff(&mut self, file: Option<&str>) -> CommandOutcome {
            self.record(format!("diff:{file:?}"))
        }
        fn cmd_commit(&mut self, message: Option<&str>) -> CommandOutcome {
            self.record(format!("commit:{message:?}"))
        }
        fn cmd_stats(&self) -> CommandOutcome {
            CommandOutcome::Handled {
                output: "stats".to_string(),
            }
        }
        fn cmd_context(&mut self, size: Option<&str>) -> CommandOutcome {
            self.record(format!("context:{size:?}"))
        }
        fn cmd_profile(&mut self, name: Option<&str>) -> CommandOutcome {
            self.record(format!("profile:{name:?}"))
        }
        fn cmd_hardware(&self) -> CommandOutcome {
            CommandOutcome::Handled {
                output: "hardware".to_string(),
            }
        }
        fn cmd_mcp(&self) -> CommandOutcome {
            CommandOutcome::Handled {
                output: "mcp".to_string(),
            }
        }
        fn cmd_tools(&self) -> CommandOutcome {
            CommandOutcome::Handled {
                output: "tools".to_string(),
            }
        }
        fn cmd_memory(&self) -> CommandOutcome {
            CommandOutcome::Handled {
                output: "memory".to_string(),
            }
        }
        fn cmd_clear(&mut self) -> CommandOutcome {
            self.record("clear")
        }
        fn cmd_help(&self) -> CommandOutcome {
            CommandOutcome::Handled {
                output: "help".to_string(),
            }
        }
        fn cmd_exit(&mut self) -> CommandOutcome {
            self.calls.push("exit".to_string());
            CommandOutcome::Exit {
                message: "bye".to_string(),
            }
        }
    }

    #[test]
    fn canonical_command_table_has_exact_18_commands() {
        assert_eq!(SLASH_COMMANDS.len(), 18);
        let names: Vec<&str> = SLASH_COMMANDS.iter().map(|c| c.name).collect();
        for expected in [
            "/key",
            "/provider",
            "/model",
            "/auto",
            "/verify",
            "/undo",
            "/diff",
            "/commit",
            "/stats",
            "/context",
            "/profile",
            "/hardware",
            "/mcp",
            "/tools",
            "/memory",
            "/clear",
            "/help",
            "/exit",
        ] {
            assert!(names.contains(&expected), "missing {expected}");
        }
    }

    #[test]
    fn parses_and_executes_all_18_commands_and_aliases() {
        let mut exec = RecordingExecutor::default();
        let cases = [
            ("/key sk-test", "key:Some(\"sk-test\")"),
            ("/apikey", "key:None"),
            ("/auth mykey", "key:Some(\"mykey\")"),
            ("/provider anthropic", "provider:Some(\"anthropic\")"),
            ("/model qwen3.6:35b-a3b", "model:Some(\"qwen3.6:35b-a3b\")"),
            ("/auto", "auto:None"),
            ("/auto on", "auto:Some(true)"),
            ("/yes off", "auto:Some(false)"),
            ("/verify cargo test", "verify:Some(\"cargo test\")"),
            ("/undo", "undo"),
            ("/diff src/main.rs", "diff:Some(\"src/main.rs\")"),
            ("/commit fix: typo", "commit:Some(\"fix: typo\")"),
            ("/stats", "stats"),
            ("/context 64k", "context:Some(\"64k\")"),
            ("/ctx 262k", "context:Some(\"262k\")"),
            ("/profile performance", "profile:Some(\"performance\")"),
            ("/hardware", "hardware"),
            ("/mcp", "mcp"),
            ("/tools", "tools"),
            ("/memory", "memory"),
            ("/clear", "clear"),
            ("/help", "help"),
        ];

        for (input, expected) in cases {
            let outcome = dispatch_slash_line(input, &mut exec).expect("should be command");
            assert_eq!(
                outcome,
                CommandOutcome::Handled {
                    output: expected.to_string()
                },
                "failed for {input}"
            );
        }

        assert_eq!(
            dispatch_slash_line("/exit", &mut exec),
            Some(CommandOutcome::Exit {
                message: "bye".to_string()
            })
        );
        assert_eq!(
            dispatch_slash_line("/quit", &mut exec),
            Some(CommandOutcome::Exit {
                message: "bye".to_string()
            })
        );
        assert_eq!(dispatch_slash_line("regular prompt", &mut exec), None);
    }

    #[test]
    fn parse_context_option_supports_presets_and_rejects_invalid() {
        assert_eq!(parse_context_option("8k"), Some(8_192));
        assert_eq!(parse_context_option("16K"), Some(16_384));
        assert_eq!(parse_context_option("32k"), Some(32_768));
        assert_eq!(parse_context_option("64k"), Some(65_536));
        assert_eq!(parse_context_option("128k"), Some(131_072));
        assert_eq!(parse_context_option("192k"), Some(196_608));
        assert_eq!(parse_context_option("256k"), Some(262_144));
        assert_eq!(parse_context_option("262k"), Some(262_144));
        assert_eq!(parse_context_option("48k"), Some(49_152));
        assert_eq!(parse_context_option("49152"), Some(49_152));
        assert_eq!(parse_context_option(""), None);
        assert_eq!(parse_context_option("huge"), None);
        assert_eq!(parse_context_option("-10"), None);
    }

    #[test]
    fn rejects_unknown_and_invalid_args() {
        assert!(matches!(
            parse_slash_command("/nonexistent"),
            ParseCommandResult::Unknown { .. }
        ));
        assert_eq!(
            parse_slash_command("/etc/hosts explain this file"),
            ParseCommandResult::NotACommand
        );
        assert!(matches!(
            parse_slash_command("/context 100"),
            ParseCommandResult::InvalidArg {
                command: "/context",
                ..
            }
        ));
        assert!(matches!(
            parse_slash_command("/auto maybe"),
            ParseCommandResult::InvalidArg {
                command: "/auto",
                ..
            }
        ));
    }

    #[test]
    fn help_output_contains_all_18_commands() {
        let help = format_help(&Theme::plain());
        for spec in SLASH_COMMANDS {
            assert!(help.contains(spec.usage), "help missing {}", spec.usage);
        }
    }
}

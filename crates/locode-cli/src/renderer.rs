//! Terminal rendering: startup banner, Markdown, streaming output, and telemetry (`FP-S59`).
//!
//! Port of `src/ui/renderer.ts`. Always reads `locode_core::LOCODE_VERSION` (zero hardcoded versions).

use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use locode_core::hardware::HardwareProfile;
use locode_core::providers::factory::is_cloud_provider;
use locode_core::LOCODE_VERSION;
use serde_json::Value;

use crate::theme::{strip_ansi, visible_len, Theme, BOX_BL, BOX_BR, BOX_H, BOX_TL, BOX_TR, BOX_V};

/// Per-turn or aggregate token usage statistics for telemetry footers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TokenUsage {
    pub total_tokens: u64,
    pub completion_tokens: u64,
    pub duration_ms: u64,
    pub tokens_per_second: f64,
}

/// Context window utilization details for telemetry footers.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ContextDisplayInfo {
    pub used_tokens: u64,
    pub max_tokens: u64,
    pub cache_hit_rate: Option<u64>,
}

/// Lightweight terminal renderer supporting colorized and plain modes.
#[derive(Debug, Clone)]
pub struct TerminalRenderer {
    theme: Theme,
    terminal_width: Option<usize>,
    active_spinner: Option<String>,
}

impl Default for TerminalRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalRenderer {
    pub fn new() -> Self {
        Self {
            theme: Theme::new(),
            terminal_width: None,
            active_spinner: None,
        }
    }

    pub fn with_theme(theme: Theme, terminal_width: Option<usize>) -> Self {
        Self {
            theme,
            terminal_width,
            active_spinner: None,
        }
    }

    pub fn theme(&self) -> &Theme {
        &self.theme
    }

    pub fn refresh_theme(&mut self) {
        self.theme = Theme::new();
    }

    fn effective_width(&self) -> usize {
        self.terminal_width.filter(|&w| w > 30).unwrap_or(80)
    }

    /// Formats the startup banner card using `locode_core::LOCODE_VERSION`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_header(
        &self,
        model: &str,
        cwd: &str,
        auto_approve: bool,
        hardware_profile: Option<&HardwareProfile>,
        num_ctx: Option<u32>,
        provider_name: Option<&str>,
        git_branch: Option<&str>,
    ) -> String {
        let prov_display = match provider_name {
            Some("llamacpp") => "llama.cpp",
            Some(p) if !p.is_empty() => p,
            _ => "ollama",
        };
        let ctx_val: u64 = num_ctx
            .map(u64::from)
            .or_else(|| hardware_profile.map(|h| h.selected_ctx))
            .or_else(|| hardware_profile.map(|h| h.recommended_ctx))
            .unwrap_or(32_768);
        let mode_str = if auto_approve {
            "autonomous"
        } else {
            "interactive"
        };

        let term_width = self.effective_width();
        let card_width = term_width.saturating_sub(4).clamp(56, 72);
        let inner_width = card_width - 4;

        let mut lines = Vec::new();
        let push_row = |lines: &mut Vec<String>, content: String| {
            let vis = visible_len(&content);
            let (text, actual_len) = if vis > inner_width {
                let raw = strip_ansi(&content);
                let truncated: String = raw.chars().take(inner_width.saturating_sub(1)).collect();
                (self.theme.muted(&format!("{truncated}…")), inner_width)
            } else {
                (content, vis)
            };
            let pad = inner_width.saturating_sub(actual_len);
            lines.push(format!(
                "{} {}{} {}",
                self.theme.faint(&BOX_V.to_string()),
                text,
                " ".repeat(pad),
                self.theme.faint(&BOX_V.to_string())
            ));
        };

        let h_rule = BOX_H.to_string().repeat(card_width - 2);
        let top_border = self.theme.faint(&format!("{BOX_TL}{h_rule}{BOX_TR}"));
        let bot_border = self.theme.faint(&format!("{BOX_BL}{h_rule}{BOX_BR}"));
        let empty_row = self
            .theme
            .faint(&format!("{BOX_V}{}{BOX_V}", " ".repeat(card_width - 2)));

        lines.push(String::new());
        lines.push(top_border);

        let title_left = format!(
            "{} {} {}",
            self.theme.diamond(),
            self.theme.strong("locode"),
            self.theme.muted(&format!("v{LOCODE_VERSION}"))
        );
        let title_right = if is_cloud_provider(provider_name) {
            self.theme.dim("hybrid cloud agent")
        } else {
            self.theme.dim("local-first agent")
        };
        let title_pad = inner_width
            .saturating_sub(visible_len(&title_left) + visible_len(&title_right))
            .max(1);
        push_row(
            &mut lines,
            format!("{title_left}{}{title_right}", " ".repeat(title_pad)),
        );

        lines.push(empty_row.clone());

        let label_pad = 11;
        let model_str = truncate_chars(model, 20);
        push_row(
            &mut lines,
            format!(
                "{} {} {}",
                self.theme.muted(&format!("{:<label_pad$}", "model")),
                self.theme.text(&model_str),
                self.theme.dim(&format!("({prov_display})"))
            ),
        );
        push_row(
            &mut lines,
            format!(
                "{} {} {} {}",
                self.theme.muted(&format!("{:<label_pad$}", "context")),
                self.theme
                    .accent(&format!("{} tokens", format_with_commas(ctx_val))),
                self.theme.faint("·"),
                self.theme.tag(mode_str)
            ),
        );

        if is_cloud_provider(provider_name) {
            push_row(
                &mut lines,
                format!(
                    "{} {} {} {}",
                    self.theme.muted(&format!("{:<label_pad$}", "engine")),
                    self.theme.secondary("Cloud Frontier API"),
                    self.theme.faint("·"),
                    self.theme.dim("zero local vram")
                ),
            );
        } else if let Some(hw) = hardware_profile {
            let mem_gb = if hw.total_vram_mb > 0 {
                hw.total_vram_mb as f64 / 1024.0
            } else {
                hw.total_ram_mb as f64 / 1024.0
            };
            let offload_badge = if hw.measured_gpu_offload_verified {
                "100% offload"
            } else if hw.estimated_full_offload_7b {
                "gpu offload"
            } else {
                "hybrid moe"
            };
            let dev_short = truncate_chars(&hw.device_name, 22);
            push_row(
                &mut lines,
                format!(
                    "{} {} {} {} {}",
                    self.theme.muted(&format!("{:<label_pad$}", "device")),
                    self.theme.secondary(&dev_short),
                    self.theme.dim(&format!("[{mem_gb:.1} GB]")),
                    self.theme.faint("·"),
                    self.theme.dim(offload_badge)
                ),
            );
        }

        let branch = git_branch.filter(|b| !b.is_empty());
        let branch_display = branch
            .map(|b| format!(" {}", self.theme.dim(&format!("({b})"))))
            .unwrap_or_default();
        let branch_reserve = branch.map(|b| b.chars().count() + 3).unwrap_or(0);
        let max_path_len = inner_width
            .saturating_sub(label_pad + branch_reserve + 2)
            .max(16);
        let short_cwd = truncate_path_left(cwd, max_path_len);
        push_row(
            &mut lines,
            format!(
                "{} {}{}",
                self.theme.muted(&format!("{:<label_pad$}", "workspace")),
                self.theme.secondary(&short_cwd),
                branch_display
            ),
        );

        lines.push(empty_row);

        let hint_text = if inner_width >= 62 {
            "enter prompt or /help · /undo · /verify · /diff · /stats"
        } else {
            "/help for commands · /undo rollback · /verify test"
        };
        push_row(&mut lines, self.theme.faint(hint_text));

        lines.push(bot_border);
        lines.push(String::new());
        lines.join("\n")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn print_header(
        &self,
        model: &str,
        cwd: &str,
        auto_approve: bool,
        hardware_profile: Option<&HardwareProfile>,
        num_ctx: Option<u32>,
        provider_name: Option<&str>,
    ) {
        let branch = get_git_branch(Path::new(cwd));
        println!(
            "{}",
            self.render_header(
                model,
                cwd,
                auto_approve,
                hardware_profile,
                num_ctx,
                provider_name,
                branch.as_deref()
            )
        );
    }

    /// Lightweight ANSI Markdown renderer with fenced code block highlighting fallback.
    pub fn render_markdown(&self, text: &str) -> String {
        let mut out = Vec::new();
        let mut in_code_block = false;
        let mut code_lang = String::new();

        for line in text.lines() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("```") {
                if !in_code_block {
                    in_code_block = true;
                    code_lang = rest.trim().to_ascii_lowercase();
                    let label = if code_lang.is_empty() {
                        "code".to_string()
                    } else {
                        code_lang.clone()
                    };
                    out.push(format!(
                        "  {} {}",
                        self.theme.faint("┌─"),
                        self.theme.dim(&label)
                    ));
                } else {
                    in_code_block = false;
                    code_lang.clear();
                    out.push(format!("  {}", self.theme.faint("└─")));
                }
                continue;
            }

            if in_code_block {
                let highlighted = highlight_code_line(line, &code_lang, &self.theme);
                out.push(format!("  {} {highlighted}", self.theme.faint("│")));
                continue;
            }

            if let Some(heading) = parse_heading(trimmed) {
                out.push(
                    self.theme
                        .strong(&render_inline_markdown(heading, &self.theme)),
                );
            } else if let Some(quote) = trimmed.strip_prefix("> ") {
                out.push(format!(
                    "  {} {}",
                    self.theme.faint("│"),
                    self.theme
                        .muted(&render_inline_markdown(quote, &self.theme))
                ));
            } else if is_horizontal_rule(trimmed) {
                out.push(self.theme.faint(&"─".repeat(40)));
            } else if let Some(item) = trimmed
                .strip_prefix("- ")
                .or_else(|| trimmed.strip_prefix("* "))
            {
                let indent = line.len().saturating_sub(trimmed.len());
                out.push(format!(
                    "{}{} {}",
                    " ".repeat(indent),
                    self.theme.bullet(),
                    render_inline_markdown(item, &self.theme)
                ));
            } else {
                out.push(render_inline_markdown(line, &self.theme));
            }
        }

        out.join("\n").trim_end().to_string()
    }

    pub fn format_status(&self, text: &str) -> String {
        format!("  {} {}", self.theme.muted("◌"), self.theme.secondary(text))
    }

    pub fn start_spinner(&mut self, text: &str) {
        self.active_spinner = Some(text.to_string());
        let line = self.format_status(text);
        if self.theme.color_enabled() {
            print!("\r\x1b[2K{line}");
            let _ = io::stdout().flush();
        }
    }

    pub fn stop_spinner(&mut self) {
        if self.active_spinner.take().is_some() && self.theme.color_enabled() {
            print!("\r\x1b[2K");
            let _ = io::stdout().flush();
        }
    }

    pub fn format_thought_chunk(&self, text: &str) -> String {
        let mut lines = Vec::new();
        for t_line in text.lines() {
            if !t_line.trim().is_empty() {
                lines.push(format!(
                    "  {} {}",
                    self.theme.faint("│"),
                    self.theme.muted(t_line)
                ));
            }
        }
        lines.join("\n")
    }

    pub fn print_thought_chunk(&self, text: &str) {
        let formatted = self.format_thought_chunk(text);
        if !formatted.is_empty() {
            println!("{formatted}");
        }
    }

    pub fn print_text_chunk(&self, chunk: &str) {
        print!("{chunk}");
        let _ = io::stdout().flush();
    }

    pub fn format_tool_call(&self, name: &str, args: &Value) -> String {
        let dot = self.theme.action_dot();
        let str_arg = |key: &str| args.get(key).and_then(Value::as_str).unwrap_or("");

        match name {
            "view_file" => {
                let p = str_arg("path");
                let range = match args.get("start_line").and_then(Value::as_u64) {
                    Some(start) => {
                        let end = args
                            .get("end_line")
                            .and_then(Value::as_u64)
                            .map(|e| e.to_string())
                            .unwrap_or_default();
                        self.theme.muted(&format!(" (lines {start}–{end})"))
                    }
                    None => String::new(),
                };
                format!("{dot} Read {}{range}", self.theme.path(p))
            }
            "edit_file" => {
                let p = if !str_arg("path").is_empty() {
                    str_arg("path")
                } else {
                    str_arg("target_file")
                };
                format!("{dot} Update {}", self.theme.path(p))
            }
            "multi_edit_file" => {
                let label = if !str_arg("path").is_empty() {
                    str_arg("path").to_string()
                } else if let Some(files) = args.get("files").and_then(Value::as_array) {
                    format!("{} file(s)", files.len())
                } else if let Some(edits) = args.get("edits").and_then(Value::as_array) {
                    let mut uniq = std::collections::BTreeSet::new();
                    for e in edits {
                        if let Some(p) = e.get("path").and_then(Value::as_str) {
                            uniq.insert(p);
                        }
                    }
                    format!("{} file(s)", uniq.len())
                } else {
                    "0 file(s)".to_string()
                };
                format!("{dot} Multi-edit {}", self.theme.path(&label))
            }
            "delegate_task" => {
                let role = if !str_arg("role").is_empty() {
                    str_arg("role")
                } else {
                    "subagent"
                };
                format!(
                    "{dot} Delegate to {}: {}",
                    self.theme.code(role),
                    self.theme.dim(str_arg("instruction"))
                )
            }
            "write_file" => format!("{dot} Write {}", self.theme.path(str_arg("path"))),
            "batch_read_files" => {
                let count = args
                    .get("paths")
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .unwrap_or(0);
                format!("{dot} Read {}", self.theme.path(&format!("{count} files")))
            }
            "run_command" => format!("{dot} Shell {}", self.theme.code(str_arg("command"))),
            "search_code" => {
                let q = if !str_arg("pattern").is_empty() {
                    str_arg("pattern")
                } else {
                    str_arg("query")
                };
                format!("{dot} Search {}", self.theme.code(&format!("\"{q}\"")))
            }
            "list_dir" => {
                let p = if !str_arg("path").is_empty() {
                    str_arg("path")
                } else {
                    "."
                };
                format!("{dot} List {}", self.theme.path(p))
            }
            _ => format!("{dot} {name} {}", self.theme.dim(&args.to_string())),
        }
    }

    pub fn print_tool_call(&mut self, name: &str, args: &Value) {
        self.stop_spinner();
        println!("{}", self.format_tool_call(name, args));
    }

    pub fn format_tool_result(&self, _name: &str, result: &str, is_error: bool) -> String {
        let lines: Vec<&str> = result.trim().lines().collect();
        let first_line = lines.first().copied().unwrap_or("");
        let mut out = Vec::new();

        if is_error {
            out.push(format!(
                "{}{} {}",
                self.theme.branch(),
                self.theme.cross(),
                self.theme.error(first_line)
            ));
            for l in lines.iter().skip(1).take(4) {
                out.push(format!(
                    "{}{}",
                    self.theme.branch_sub(),
                    self.theme.error(l)
                ));
            }
        } else {
            out.push(format!(
                "{}{} {}",
                self.theme.branch(),
                self.theme.check(),
                self.theme.secondary(first_line)
            ));
            if lines.len() > 1 && lines.len() <= 6 {
                for l in lines.iter().skip(1) {
                    out.push(format!(
                        "{}{}",
                        self.theme.branch_sub(),
                        self.theme.muted(l)
                    ));
                }
            } else if lines.len() > 6 {
                for l in lines.iter().skip(1).take(3) {
                    out.push(format!(
                        "{}{}",
                        self.theme.branch_sub(),
                        self.theme.muted(l)
                    ));
                }
                out.push(format!(
                    "{}{}",
                    self.theme.branch_sub(),
                    self.theme
                        .faint(&format!("... [{} more lines in context]", lines.len() - 4))
                ));
            }
        }
        out.join("\n")
    }

    pub fn print_tool_result(&mut self, name: &str, result: &str, is_error: bool) {
        self.stop_spinner();
        println!("{}\n", self.format_tool_result(name, result, is_error));
    }

    pub fn format_assistant_message(&self, content: &str) -> String {
        let trimmed = content.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        if let Some((thought, remaining)) = split_think_block(trimmed) {
            let mut parts = Vec::new();
            if !thought.is_empty() {
                parts.push(format!(
                    "  {} {}",
                    self.theme.faint("│"),
                    self.theme.dim("Thinking:")
                ));
                parts.push(self.format_thought_chunk(&thought));
            }
            if !remaining.is_empty() {
                parts.push(self.render_markdown(&remaining));
            }
            parts.join("\n\n")
        } else {
            self.render_markdown(trimmed)
        }
    }

    pub fn print_assistant_message(&mut self, content: &str) {
        self.stop_spinner();
        let formatted = self.format_assistant_message(content);
        if !formatted.is_empty() {
            println!("\n{formatted}\n");
        }
    }

    pub fn format_error(&self, message: &str) -> String {
        format!("  {} {}", self.theme.cross(), self.theme.error(message))
    }

    pub fn print_error(&mut self, message: &str) {
        self.stop_spinner();
        println!("\n{}\n", self.format_error(message));
    }

    pub fn format_warning(&self, message: &str) -> String {
        format!("  {} {}", self.theme.alert(), self.theme.warning(message))
    }

    pub fn print_warning(&mut self, message: &str) {
        self.stop_spinner();
        println!("\n{}\n", self.format_warning(message));
    }

    pub fn format_success(&self, message: &str) -> String {
        format!("  {} {}", self.theme.check(), self.theme.success(message))
    }

    pub fn print_success(&mut self, message: &str) {
        self.stop_spinner();
        println!("\n{}\n", self.format_success(message));
    }

    pub fn format_mentioned_files(&self, files: &[String]) -> String {
        if files.is_empty() {
            return String::new();
        }
        let formatted: Vec<String> = files
            .iter()
            .map(|f| self.theme.accent(&format!("@{f}")))
            .collect();
        format!("  {} context: {}", self.theme.arrow(), formatted.join(" "))
    }

    /// Formats the token/speed/context telemetry footer.
    pub fn format_telemetry(
        &self,
        usage: &TokenUsage,
        context_info: Option<&ContextDisplayInfo>,
        provider: Option<&str>,
    ) -> String {
        let sec = usage.duration_ms as f64 / 1000.0;
        let mut parts = Vec::new();
        if usage.tokens_per_second > 0.0 {
            parts.push(format!("{:.1} tok/s", usage.tokens_per_second));
        }
        let tok_count = if usage.completion_tokens > 0 {
            usage.completion_tokens
        } else {
            usage.total_tokens
        };
        parts.push(format!("{} tok", format_with_commas(tok_count)));
        parts.push(format!("{sec:.1}s"));

        if let Some(ctx) = context_info {
            if ctx.max_tokens > 0 {
                let pct = ((ctx.used_tokens as f64 / ctx.max_tokens as f64) * 100.0)
                    .round()
                    .clamp(0.0, 100.0);
                let used_k = ctx.used_tokens as f64 / 1024.0;
                let max_k = ctx.max_tokens as f64 / 1024.0;
                let gauge = self.theme.gauge(pct, 7);
                parts.push(format!(
                    "ctx {gauge} {}% ({used_k:.1}k/{max_k:.1}k)",
                    pct as u64
                ));
            }
            if let Some(hit) = ctx.cache_hit_rate.filter(|&r| r > 0) {
                parts.push(format!("cache {hit}%"));
            }
        }

        if is_cloud_provider(provider) {
            parts.push(self.theme.dim("cloud api"));
        } else {
            parts.push(self.theme.dim("$0.00 local"));
        }

        let sep = format!(" {} ", self.theme.faint("·"));
        format!(
            "  {} {}",
            self.theme.faint("──"),
            self.theme.muted(&parts.join(&sep))
        )
    }

    pub fn print_telemetry(
        &self,
        usage: &TokenUsage,
        context_info: Option<&ContextDisplayInfo>,
        provider: Option<&str>,
    ) {
        println!("{}\n", self.format_telemetry(usage, context_info, provider));
    }

    /// Formats the single-line interactive REPL status HUD.
    #[allow(clippy::too_many_arguments)]
    pub fn format_status_hud(
        &self,
        model: &str,
        provider: &str,
        num_ctx: Option<u32>,
        used_tokens: Option<u64>,
        auto_approve: bool,
        session_name: Option<&str>,
        last_tps: Option<f64>,
    ) -> String {
        let is_cloud = is_cloud_provider(Some(provider));
        let prov_display = if provider == "llamacpp" {
            "llama.cpp"
        } else if provider.is_empty() {
            "ollama"
        } else {
            provider
        };
        let cloud_badge = if is_cloud {
            self.theme.accent("cloud")
        } else {
            self.theme.dim(prov_display)
        };
        let session_str = session_name
            .filter(|s| !s.is_empty())
            .map(|s| format!("{} {} ", self.theme.secondary(s), self.theme.faint("·")))
            .unwrap_or_default();
        let mode_tag = if auto_approve {
            self.theme.accent("auto")
        } else {
            self.theme.dim("safe")
        };

        let mut parts = Vec::new();
        parts.push(format!(
            "{} {session_str}{} [{cloud_badge}]",
            self.theme.diamond(),
            self.theme.text(model)
        ));

        if let Some(max_ctx) = num_ctx.filter(|&c| c > 0) {
            let used = used_tokens.unwrap_or(0);
            let pct = ((used as f64 / f64::from(max_ctx)) * 100.0)
                .round()
                .clamp(0.0, 100.0);
            let used_k = used as f64 / 1024.0;
            let max_k = f64::from(max_ctx) / 1024.0;
            let gauge = self.theme.gauge(pct, 6);
            parts.push(format!(
                "ctx {gauge} {}% {}",
                pct as u64,
                self.theme.dim(&format!("({used_k:.1}k/{max_k:.0}k)"))
            ));
        }

        if let Some(tps) = last_tps.filter(|&t| t > 0.0) {
            parts.push(self.theme.accent(&format!("{tps:.1} tok/s")));
        }

        parts.push(mode_tag);
        let sep = format!(" {} ", self.theme.faint("·"));
        format!("  {}", parts.join(&sep))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn print_status_hud(
        &self,
        model: &str,
        provider: &str,
        num_ctx: Option<u32>,
        used_tokens: Option<u64>,
        auto_approve: bool,
        session_name: Option<&str>,
        last_tps: Option<f64>,
    ) {
        println!(
            "\n{}",
            self.format_status_hud(
                model,
                provider,
                num_ctx,
                used_tokens,
                auto_approve,
                session_name,
                last_tps
            )
        );
    }

    /// Formats a compact inline diff preview between `old_content` and `new_content`.
    pub fn format_inline_diff(
        &self,
        file_path: &str,
        old_content: &str,
        new_content: &str,
    ) -> String {
        let hunks = crate::diff_viewer::compute_simple_diff_lines(old_content, new_content);
        let mut out = vec![format!(
            "{}Changes in {}:",
            self.theme.branch(),
            self.theme.path(file_path)
        )];

        let max_display = 10;
        let changes_total = hunks
            .iter()
            .filter(|h| h.kind != DiffLineKind::Context)
            .count();
        let display: Vec<&InlineDiffLine> = if hunks.len() <= max_display {
            hunks.iter().collect()
        } else {
            hunks
                .iter()
                .enumerate()
                .filter(|(idx, h)| {
                    h.kind != DiffLineKind::Context
                        || (*idx > 0 && hunks[*idx - 1].kind != DiffLineKind::Context)
                        || (*idx + 1 < hunks.len() && hunks[*idx + 1].kind != DiffLineKind::Context)
                })
                .map(|(_, h)| h)
                .take(max_display)
                .collect()
        };

        let mut shown_changes = 0usize;
        for h in display {
            let gutter = self.theme.gutter(&h.line_no.to_string(), 4);
            match h.kind {
                DiffLineKind::Add => {
                    shown_changes += 1;
                    out.push(format!(
                        "     {gutter}{}",
                        self.theme.diff_add(&format!("+ {}", h.text))
                    ));
                }
                DiffLineKind::Del => {
                    shown_changes += 1;
                    out.push(format!(
                        "     {gutter}{}",
                        self.theme.diff_del(&format!("- {}", h.text))
                    ));
                }
                DiffLineKind::Context => {
                    out.push(format!(
                        "     {gutter}{}",
                        self.theme.diff_context(&format!("  {}", h.text))
                    ));
                }
            }
        }

        let omitted = changes_total.saturating_sub(shown_changes);
        if omitted > 0 {
            out.push(format!(
                "     {}{}",
                self.theme.gutter("...", 4),
                self.theme.muted(&format!("[{omitted} more changed lines]"))
            ));
        }

        out.join("\n")
    }

    pub fn print_diff(&mut self, file_path: &str, old_content: &str, new_content: &str) {
        self.stop_spinner();
        println!(
            "{}",
            self.format_inline_diff(file_path, old_content, new_content)
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffLineKind {
    Add,
    Del,
    Context,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineDiffLine {
    pub line_no: usize,
    pub kind: DiffLineKind,
    pub text: String,
}

/// Formats an unsigned integer with ASCII comma thousands separators.
pub fn format_with_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let prefix: String = s.chars().take(max_chars.saturating_sub(2)).collect();
    format!("{prefix}…")
}

fn truncate_path_left(path: &str, max_chars: usize) -> String {
    let len = path.chars().count();
    if len <= max_chars {
        return path.to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let tail: String = path.chars().skip(len.saturating_sub(keep)).collect();
    format!("...{tail}")
}

fn parse_heading(line: &str) -> Option<&str> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) && line.as_bytes().get(hashes) == Some(&b' ') {
        Some(line[hashes + 1..].trim())
    } else {
        None
    }
}

fn is_horizontal_rule(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.len() >= 3
        && (trimmed.chars().all(|c| c == '-')
            || trimmed.chars().all(|c| c == '*')
            || trimmed.chars().all(|c| c == '_'))
}

fn render_inline_markdown(line: &str, theme: &Theme) -> String {
    let mut out = String::with_capacity(line.len());
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        if chars[i] == '`' {
            if let Some(end) = chars[i + 1..].iter().position(|&c| c == '`') {
                let code: String = chars[i + 1..i + 1 + end].iter().collect();
                out.push_str(&theme.code(&code));
                i = i + 2 + end;
                continue;
            }
        }
        if chars[i] == '*' && chars.get(i + 1) == Some(&'*') {
            if let Some(end) = (i + 2..chars.len().saturating_sub(1))
                .find(|&j| chars[j] == '*' && chars[j + 1] == '*')
            {
                let bold: String = chars[i + 2..end].iter().collect();
                out.push_str(&theme.strong(&bold));
                i = end + 2;
                continue;
            }
        }
        if chars[i] == '*' && chars.get(i + 1).is_some_and(|c| !c.is_whitespace()) {
            if let Some(end) = chars[i + 1..].iter().position(|&c| c == '*') {
                let ital: String = chars[i + 1..i + 1 + end].iter().collect();
                if !ital.is_empty() {
                    out.push_str(&theme.italic(&ital));
                    i = i + 2 + end;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    out
}

/// Lightweight syntax highlighting fallback for fenced code blocks.
pub fn highlight_code_line(line: &str, lang: &str, theme: &Theme) -> String {
    let trimmed = line.trim_start();
    if trimmed.starts_with("//")
        || (matches!(
            lang,
            "py" | "python" | "sh" | "bash" | "toml" | "yaml" | "yml"
        ) && trimmed.starts_with('#'))
    {
        return theme.gray(line);
    }

    if !theme.color_enabled() {
        return line.to_string();
    }

    let keywords: &[&str] = match lang {
        "rs" | "rust" => &[
            "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "match", "if", "else",
            "for", "while", "return", "use", "mod", "async", "await", "const", "where", "true",
            "false",
        ],
        "ts" | "tsx" | "js" | "jsx" | "typescript" | "javascript" => &[
            "function",
            "const",
            "let",
            "var",
            "return",
            "if",
            "else",
            "for",
            "while",
            "import",
            "export",
            "from",
            "class",
            "interface",
            "type",
            "async",
            "await",
            "true",
            "false",
            "null",
            "undefined",
        ],
        "py" | "python" => &[
            "def", "class", "return", "if", "elif", "else", "for", "while", "import", "from",
            "async", "await", "True", "False", "None", "with", "as",
        ],
        _ => &[],
    };

    if keywords.is_empty() {
        return theme.code(line);
    }

    let mut out = String::with_capacity(line.len() + 16);
    let mut token = String::new();
    let flush = |tok: &mut String, out: &mut String| {
        if tok.is_empty() {
            return;
        }
        if keywords.contains(&tok.as_str()) {
            out.push_str(&theme.magenta(tok));
        } else {
            out.push_str(&theme.text(tok));
        }
        tok.clear();
    };

    let mut in_str: Option<char> = None;
    let mut escaped = false;
    for ch in line.chars() {
        if let Some(q) = in_str {
            token.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                out.push_str(&theme.green(&token));
                token.clear();
                in_str = None;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            flush(&mut token, &mut out);
            in_str = Some(ch);
            token.push(ch);
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            token.push(ch);
        } else {
            flush(&mut token, &mut out);
            out.push(ch);
        }
    }
    if in_str.is_some() {
        out.push_str(&theme.green(&token));
    } else {
        flush(&mut token, &mut out);
    }
    out
}

/// Extracts `<think>...</think>` block (case-insensitive) and returns `(thought, remaining)`.
pub fn split_think_block(content: &str) -> Option<(String, String)> {
    let lower = content.to_ascii_lowercase();
    let start_idx = lower.find("<think>")?;
    let body_start = start_idx + "<think>".len();
    let end_rel = lower[body_start..].find("</think>")?;
    let body_end = body_start + end_rel;
    let close_end = body_end + "</think>".len();

    let thought = content[body_start..body_end].trim().to_string();
    let remaining = format!(
        "{}{}",
        content[..start_idx].trim_end(),
        content[close_end..].trim_start()
    )
    .trim()
    .to_string();
    Some((thought, remaining))
}

/// Queries the active git branch and dirty marker (`*`) using explicit arg vectors.
pub fn get_git_branch(cwd: &Path) -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let branch = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if branch.is_empty() {
        return None;
    }
    let is_dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .is_some_and(|s| {
            s.status.success() && !String::from_utf8_lossy(&s.stdout).trim().is_empty()
        });
    if is_dirty {
        Some(format!("{branch}*"))
    } else {
        Some(branch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::PALETTES;

    #[test]
    fn banner_uses_locode_version_and_no_hardcoded_version() {
        let renderer = TerminalRenderer::with_theme(Theme::plain(), Some(80));
        let banner = renderer.render_header(
            "qwen3.6:35b-a3b",
            "/workspace/project",
            false,
            None,
            Some(65_536),
            Some("ollama"),
            Some("main*"),
        );

        assert!(banner.contains(&format!("v{LOCODE_VERSION}")));
        assert!(banner.contains("qwen3.6:35b-a3b"));
        assert!(banner.contains("65,536 tokens"));
        assert!(banner.contains("[interactive]"));
        assert!(banner.contains("main*"));
        assert!(banner.contains("local-first agent"));
        assert!(banner.contains(BOX_TL));
        assert!(banner.contains(BOX_BR));
    }

    #[test]
    fn banner_renders_cloud_badge_and_autonomous_mode() {
        let renderer = TerminalRenderer::with_theme(Theme::plain(), Some(80));
        let banner = renderer.render_header(
            "claude-sonnet-5.5",
            "/repo",
            true,
            None,
            Some(200_000),
            Some("anthropic"),
            None,
        );
        assert!(banner.contains("hybrid cloud agent"));
        assert!(banner.contains("Cloud Frontier API"));
        assert!(banner.contains("[autonomous]"));
    }

    #[test]
    fn markdown_renderer_handles_headings_lists_and_code_blocks() {
        let renderer =
            TerminalRenderer::with_theme(Theme::with_options(&PALETTES[0], true), Some(80));
        let md = "# Title\n\n- item `code`\n\n```rust\nlet x = \"hi\";\n// comment\n```";
        let rendered = renderer.render_markdown(md);
        let plain = strip_ansi(&rendered);
        assert!(plain.contains("Title"));
        assert!(plain.contains("• item code"));
        assert!(plain.contains("rust"));
        assert!(plain.contains("let x = \"hi\";"));
        assert!(plain.contains("// comment"));
        assert!(rendered.contains("\x1b["));
    }

    #[test]
    fn split_think_block_and_assistant_message() {
        let renderer = TerminalRenderer::with_theme(Theme::plain(), Some(80));
        let msg = "<think>checking files</think>\n\nDone! **All good**.";
        let out = renderer.format_assistant_message(msg);
        assert!(out.contains("Thinking:"));
        assert!(out.contains("checking files"));
        assert!(out.contains("Done! All good."));
        assert!(!out.contains("<think>"));
    }

    #[test]
    fn telemetry_and_status_hud_format_cleanly() {
        let renderer = TerminalRenderer::with_theme(Theme::plain(), Some(80));
        let usage = TokenUsage {
            total_tokens: 1500,
            completion_tokens: 1200,
            duration_ms: 4000,
            tokens_per_second: 300.0,
        };
        let ctx = ContextDisplayInfo {
            used_tokens: 8192,
            max_tokens: 32768,
            cache_hit_rate: Some(75),
        };
        let footer = renderer.format_telemetry(&usage, Some(&ctx), Some("llamacpp"));
        assert!(footer.contains("300.0 tok/s"));
        assert!(footer.contains("1,200 tok"));
        assert!(footer.contains("4.0s"));
        assert!(footer.contains("25%"));
        assert!(footer.contains("cache 75%"));
        assert!(footer.contains("$0.00 local"));

        let hud = renderer.format_status_hud(
            "qwen35b",
            "llamacpp",
            Some(65536),
            Some(12000),
            true,
            Some("main"),
            Some(28.4),
        );
        assert!(hud.contains("qwen35b"));
        assert!(hud.contains("llama.cpp"));
        assert!(hud.contains("28.4 tok/s"));
        assert!(hud.contains("auto"));
    }

    #[test]
    fn tool_call_and_result_formatting() {
        let renderer = TerminalRenderer::with_theme(Theme::plain(), Some(80));
        let call = renderer.format_tool_call(
            "view_file",
            &serde_json::json!({"path": "src/main.rs", "start_line": 1, "end_line": 20}),
        );
        assert!(call.contains("Read src/main.rs (lines 1–20)"));

        let res_ok = renderer.format_tool_result("view_file", "line1\nline2", false);
        assert!(res_ok.contains("✓ line1"));
        assert!(res_ok.contains("line2"));

        let res_err = renderer.format_tool_result("run_command", "boom\nstack", true);
        assert!(res_err.contains("× boom"));
    }

    #[test]
    fn renderer_source_contains_no_hardcoded_semver_versions() {
        let src = include_str!("renderer.rs");
        assert!(src.contains("LOCODE_VERSION"));
        assert!(!src.contains("\"v0.5.0\""));
        assert!(!src.contains("\"0.5.0\""));
    }
}

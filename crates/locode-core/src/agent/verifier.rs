//! In-process fast syntax verification and workspace verification runner.
//!
//! Faithful port of `src/agent/verifier.ts` (`FP-S13`).
//!
//! Replaces `esbuild.transformSync` with in-process `oxc_parser` parsing for JS/TS/JSX/TSX
//! syntax checks (<50ms without spawning subprocesses). Uses explicit-argv execution for
//! Python `py_compile`, `npm`, `tsc`, `pytest`, `cargo check`, and `go test`.

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use oxc_allocator::Allocator;
use oxc_parser::Parser;
use oxc_span::SourceType;

use crate::runtime::job::assign_tokio_kill_on_close;

pub const DEFAULT_VERIFY_TIMEOUT_MS: u64 = 120_000;
pub const DEFAULT_FAST_LINT_TIMEOUT_MS: u64 = 5_000;
pub const DEFAULT_SANITIZE_MAX_CHARS: usize = 2_500;

static FAILURE_SECTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\s*(?:[✖×x]\s+failing tests:|={2,}\s*FAILURES\s*={2,}|={2,}\s*ERRORS\s*={2,}|FAILURES|AssertionError\b|error\s+TS\d+)",
    )
    .expect("static regex")
});

/// Outcome category for code verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VerificationStatus {
    Passed,
    Failed,
    NotRun,
    Inconclusive,
}

/// Full verification run result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerificationResult {
    pub status: VerificationStatus,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Single diagnostic produced by fast in-process verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FastVerificationDiagnostic {
    pub file: String,
    pub line: usize,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// Aggregate result returned by [`CodeVerifier::verify_files_fast`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FastVerificationResult {
    pub passed: bool,
    pub duration_ms: u64,
    pub errors: Vec<FastVerificationDiagnostic>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// Stateless code verification namespace matching TS `CodeVerifier`.
pub struct CodeVerifier;

impl CodeVerifier {
    /// Automatically detects the appropriate verification command for the workspace.
    pub fn detect_command(cwd: &Path) -> Option<String> {
        // 1. Node.js / TypeScript project
        if let Ok(pkg_content) = fs::read_to_string(cwd.join("package.json")) {
            if let Ok(pkg) = serde_json::from_str::<serde_json::Value>(&pkg_content) {
                if let Some(scripts) = pkg.get("scripts").and_then(|v| v.as_object()) {
                    if scripts.get("typecheck").and_then(|v| v.as_str()).is_some() {
                        return Some("npm run typecheck".to_string());
                    }
                    if scripts.get("check").and_then(|v| v.as_str()).is_some() {
                        return Some("npm run check".to_string());
                    }
                    if cwd.join("tsconfig.json").exists() {
                        return Some("npx --no-install tsc --noEmit".to_string());
                    }
                    if let Some(test_script) = scripts.get("test").and_then(|v| v.as_str()) {
                        if !test_script.contains("no test specified") {
                            return Some("npm test".to_string());
                        }
                    }
                } else if cwd.join("tsconfig.json").exists() {
                    return Some("npx --no-install tsc --noEmit".to_string());
                }
            }
        }

        // 2. Python project with explicit configuration
        if cwd.join("pyproject.toml").exists() || cwd.join("pytest.ini").exists() {
            return Some("pytest".to_string());
        }

        // 3. Rust project
        if cwd.join("Cargo.toml").exists() {
            return Some("cargo check".to_string());
        }

        // 4. Go project
        if cwd.join("go.mod").exists() {
            return Some("go test ./...".to_string());
        }

        // 5. Fallback for Python projects that only have a generic tests/ directory
        if cwd.join("tests").exists() {
            return Some("pytest".to_string());
        }

        None
    }

    /// Fast in-memory syntactic verification of raw code content via `oxc_parser` (<5ms).
    pub fn verify_content_fast(file_path: &str, content: &str) -> Vec<FastVerificationDiagnostic> {
        let mut errors = Vec::new();
        let ext = Path::new(file_path)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();

        match ext.as_str() {
            "ts" | "tsx" | "mts" | "cts" | "js" | "jsx" | "mjs" | "cjs" => {
                let source_type = source_type_for_ext(&ext);
                let allocator = Allocator::default();
                let ret = Parser::new(&allocator, content, source_type).parse();
                if !ret.diagnostics.is_empty() {
                    for diag in ret.diagnostics {
                        let byte_offset = diag
                            .labels
                            .first()
                            .map(|label| label.offset() as usize)
                            .unwrap_or(0);
                        let line = line_number_at_offset(content, byte_offset);
                        errors.push(FastVerificationDiagnostic {
                            file: file_path.to_string(),
                            line,
                            message: diag.message.to_string(),
                            code: Some("TS_SYNTAX_ERROR".to_string()),
                        });
                    }
                }
            }
            "json" => {
                if let Err(err) = serde_json::from_str::<serde_json::Value>(content) {
                    errors.push(FastVerificationDiagnostic {
                        file: file_path.to_string(),
                        line: err.line().max(1),
                        message: format!("Invalid JSON syntax: {err}"),
                        code: Some("JSON_SYNTAX_ERROR".to_string()),
                    });
                }
            }
            _ => {}
        }

        errors
    }

    /// Fast in-memory compiler check across modified files without spawning subprocesses.
    pub fn verify_files_fast<S: AsRef<str>>(
        file_paths: &[S],
        cwd: &Path,
    ) -> FastVerificationResult {
        let start = Instant::now();
        let mut errors = Vec::new();

        for raw in file_paths {
            let file_path = raw.as_ref();
            let candidate = Path::new(file_path);
            let full_path = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                cwd.join(candidate)
            };
            let rel_path = relative_slash_path(cwd, &full_path);

            let content = match fs::read_to_string(&full_path) {
                Ok(c) => c,
                Err(err) => {
                    errors.push(FastVerificationDiagnostic {
                        file: rel_path,
                        line: 1,
                        message: format!("Could not read file: {err}"),
                        code: None,
                    });
                    continue;
                }
            };

            let file_errors = Self::verify_content_fast(&rel_path, &content);
            errors.extend(file_errors);
        }

        let duration_ms = start.elapsed().as_millis() as u64;
        let passed = errors.is_empty();
        let summary = if passed {
            format!(
                "Fast compiler check passed ({} files in {}ms)",
                file_paths.len(),
                duration_ms
            )
        } else {
            format!(
                "Fast compiler check failed with {} diagnostic error(s)",
                errors.len()
            )
        };

        FastVerificationResult {
            passed,
            duration_ms,
            errors,
            summary: Some(summary),
        }
    }

    /// Fast file-level or workspace-level linter check executed immediately after an edit.
    pub async fn run_fast_lint(cwd: &Path, target_file: Option<&str>) -> VerificationResult {
        // 0. Instant in-memory JS/TS/JSX/TSX check via oxc_parser
        if let Some(tf) = target_file {
            let ext = Path::new(tf)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(
                ext.as_str(),
                "ts" | "tsx" | "mts" | "cts" | "js" | "jsx" | "mjs" | "cjs"
            ) {
                let full = if Path::new(tf).is_absolute() {
                    PathBuf::from(tf)
                } else {
                    cwd.join(tf)
                };
                if full.is_file() {
                    let fast = Self::verify_files_fast(&[tf], cwd);
                    if !fast.passed && !fast.errors.is_empty() {
                        let error_lines = fast
                            .errors
                            .iter()
                            .map(|e| {
                                format!(
                                    "{}:{} - error {}: {}",
                                    e.file,
                                    e.line,
                                    e.code.as_deref().unwrap_or(""),
                                    e.message
                                )
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        return VerificationResult {
                            status: VerificationStatus::Failed,
                            passed: false,
                            command: Some(format!("verifyFilesFast ({tf})")),
                            output: None,
                            error_output: Some(Self::sanitize_error_output(
                                &error_lines,
                                DEFAULT_SANITIZE_MAX_CHARS,
                            )),
                            reason: None,
                        };
                    }
                }
            }
        }

        // 1. Python quick syntax check via explicit argv (safe with spaces in paths)
        if let Some(tf) = target_file {
            if tf.ends_with(".py") {
                let full = if Path::new(tf).is_absolute() {
                    PathBuf::from(tf)
                } else {
                    cwd.join(tf)
                };
                let quoted_target =
                    serde_json::to_string(tf).unwrap_or_else(|_| format!("\"{tf}\""));
                let display_cmd = format!("python -m py_compile {quoted_target}");
                let full_str = full.to_string_lossy().into_owned();

                for candidate in ["python", "python3"] {
                    match exec_argv_with_timeout(
                        candidate,
                        &["-m", "py_compile", &full_str],
                        cwd,
                        DEFAULT_FAST_LINT_TIMEOUT_MS,
                    )
                    .await
                    {
                        Ok((code, stdout, stderr)) => {
                            if code != 0 {
                                let combined = format!("{stdout}\n{stderr}").trim().to_string();
                                return VerificationResult {
                                    status: VerificationStatus::Failed,
                                    passed: false,
                                    command: Some(display_cmd),
                                    output: None,
                                    error_output: Some(Self::sanitize_error_output(
                                        &combined,
                                        DEFAULT_SANITIZE_MAX_CHARS,
                                    )),
                                    reason: None,
                                };
                            }
                            return VerificationResult {
                                status: VerificationStatus::Passed,
                                passed: true,
                                command: Some(display_cmd),
                                output: Some(stdout.trim().to_string()),
                                error_output: None,
                                reason: None,
                            };
                        }
                        Err(ExecError::NotFound) => continue,
                        Err(ExecError::TimedOut) => {
                            return VerificationResult {
                                status: VerificationStatus::Inconclusive,
                                passed: false,
                                command: Some(display_cmd),
                                output: None,
                                error_output: Some("Python syntax check timed out.".to_string()),
                                reason: Some("Verification execution timed out".to_string()),
                            };
                        }
                        Err(ExecError::Io(msg)) => {
                            if candidate == "python3" {
                                return VerificationResult {
                                    status: VerificationStatus::NotRun,
                                    passed: false,
                                    command: Some(display_cmd),
                                    output: None,
                                    error_output: None,
                                    reason: Some(format!("Python interpreter unavailable: {msg}")),
                                };
                            }
                        }
                    }
                }

                return VerificationResult {
                    status: VerificationStatus::NotRun,
                    passed: false,
                    command: Some(display_cmd),
                    output: None,
                    error_output: None,
                    reason: Some("No Python interpreter found on PATH.".to_string()),
                };
            }
        }

        // 2. Node/TypeScript fast typecheck/check/lint
        if let Ok(pkg_content) = fs::read_to_string(cwd.join("package.json")) {
            if let Ok(pkg) = serde_json::from_str::<serde_json::Value>(&pkg_content) {
                let scripts = pkg.get("scripts").and_then(|v| v.as_object());
                let cmd = if scripts
                    .and_then(|s| s.get("typecheck"))
                    .and_then(|v| v.as_str())
                    .is_some()
                {
                    Some("npm run typecheck")
                } else if scripts
                    .and_then(|s| s.get("check"))
                    .and_then(|v| v.as_str())
                    .is_some()
                {
                    Some("npm run check")
                } else if scripts
                    .and_then(|s| s.get("lint"))
                    .and_then(|v| v.as_str())
                    .is_some()
                {
                    Some("npm run lint")
                } else if cwd.join("tsconfig.json").exists() {
                    Some("npx --no-install tsc --noEmit")
                } else {
                    None
                };

                if let Some(cmd) = cmd {
                    let v_res = Self::run(cwd, Some(cmd)).await;
                    return apply_target_attribution(v_res, target_file);
                }
            }
        }

        // 3. Rust: cargo check
        if cwd.join("Cargo.toml").exists() {
            let v_res = Self::run(cwd, Some("cargo check")).await;
            return apply_target_attribution(v_res, target_file);
        }

        VerificationResult {
            status: VerificationStatus::NotRun,
            passed: false,
            command: None,
            output: None,
            error_output: None,
            reason: Some("No fast linter configured for this workspace".to_string()),
        }
    }

    /// Executes the verification command (explicit-argv for recognized commands)
    /// and classifies the outcome as `passed`, `failed`, `not-run`, or `inconclusive`.
    pub async fn run(cwd: &Path, custom_command: Option<&str>) -> VerificationResult {
        let detected;
        let command = match custom_command {
            Some(c) if !c.trim().is_empty() => c,
            _ => {
                detected = Self::detect_command(cwd);
                match detected.as_deref() {
                    Some(c) => c,
                    None => {
                        return VerificationResult {
                            status: VerificationStatus::NotRun,
                            passed: false,
                            command: None,
                            output: None,
                            error_output: None,
                            reason: Some(
                                "No verification or test command configured for this project."
                                    .to_string(),
                            ),
                        };
                    }
                }
            }
        };

        let exec_res = if let Some((prog, args)) = explicit_argv_for_command(command) {
            let arg_refs: Vec<&str> = args.to_vec();
            exec_argv_with_timeout(prog, &arg_refs, cwd, DEFAULT_VERIFY_TIMEOUT_MS).await
        } else {
            exec_shell_with_timeout(command, cwd, DEFAULT_VERIFY_TIMEOUT_MS).await
        };

        match exec_res {
            Ok((0, stdout, _stderr)) => VerificationResult {
                status: VerificationStatus::Passed,
                passed: true,
                command: Some(command.to_string()),
                output: Some(stdout.trim().to_string()),
                error_output: None,
                reason: None,
            },
            Ok((_code, stdout, stderr)) => {
                let combined = format!("{stdout}\n{stderr}").trim().to_string();
                VerificationResult {
                    status: VerificationStatus::Failed,
                    passed: false,
                    command: Some(command.to_string()),
                    output: None,
                    error_output: Some(Self::sanitize_error_output(
                        &combined,
                        DEFAULT_SANITIZE_MAX_CHARS,
                    )),
                    reason: None,
                }
            }
            Err(ExecError::TimedOut) => VerificationResult {
                status: VerificationStatus::Inconclusive,
                passed: false,
                command: Some(command.to_string()),
                output: None,
                error_output: Some(format!(
                    "Verification timed out after {}ms.",
                    DEFAULT_VERIFY_TIMEOUT_MS
                )),
                reason: Some("Verification execution timed out".to_string()),
            },
            Err(ExecError::NotFound) => VerificationResult {
                status: VerificationStatus::Failed,
                passed: false,
                command: Some(command.to_string()),
                output: None,
                error_output: Some(format!("Verification executable not found for: {command}")),
                reason: None,
            },
            Err(ExecError::Io(msg)) => VerificationResult {
                status: VerificationStatus::Failed,
                passed: false,
                command: Some(command.to_string()),
                output: None,
                error_output: Some(msg),
                reason: None,
            },
        }
    }

    /// Strips noisy npm/build boilerplate and keeps actionable compiler/test error lines.
    ///
    /// When output exceeds `max_chars`, prioritizes `failing tests:`, `FAILURES`, `ERRORS`,
    /// `AssertionError`, and `error TS\d+` blocks instead of head-slicing away the actual error.
    pub fn sanitize_error_output(raw: &str, max_chars: usize) -> String {
        let filtered: Vec<&str> = raw
            .lines()
            .filter(|line| {
                let l = line.trim();
                if l.is_empty() {
                    return false;
                }
                if l.starts_with("npm ERR! code")
                    || l.starts_with("npm ERR! path")
                    || l.starts_with("npm ERR! command failed")
                    || l.starts_with("npm ERR! A complete log of this run can be found in")
                {
                    return false;
                }
                true
            })
            .collect();

        let result = filtered.join("\n");
        let total_chars = result.chars().count();
        if total_chars <= max_chars {
            return result;
        }

        let marker = "... [Passing/verbose lines omitted to preserve failure details] ...\n";
        let marker_chars = marker.chars().count();
        let section_start = filtered
            .iter()
            .position(|line| FAILURE_SECTION_RE.is_match(line));

        if let Some(idx) = section_start {
            let head_budget = 400usize.min(max_chars.saturating_mul(16) / 100);
            let head_joined = filtered[..idx.min(6)].join("\n");
            let head = take_chars(&head_joined, head_budget);
            let failure_block = filtered[idx..].join("\n");
            let remaining = max_chars
                .saturating_sub(head.chars().count())
                .saturating_sub(marker_chars)
                .saturating_sub(1);

            if failure_block.chars().count() <= remaining {
                return format!("{head}\n{marker}{failure_block}");
            }

            let keep_start = remaining.saturating_mul(70) / 100;
            let keep_end = remaining.saturating_sub(keep_start).saturating_sub(40);
            let truncated_failure = if keep_end > 0 {
                format!(
                    "{}\n... [middle truncated] ...\n{}",
                    take_chars(&failure_block, keep_start),
                    take_tail_chars(&failure_block, keep_end)
                )
            } else {
                take_chars(&failure_block, remaining).to_string()
            };
            return format!("{head}\n{marker}{truncated_failure}");
        }

        let tail_budget = max_chars.saturating_sub(marker_chars).max(100);
        format!("{marker}{}", take_tail_chars(&result, tail_budget))
    }
}

fn source_type_for_ext(ext: &str) -> SourceType {
    match ext {
        "tsx" => SourceType::tsx(),
        "ts" | "mts" | "cts" => SourceType::ts(),
        "jsx" => SourceType::jsx(),
        "cjs" => SourceType::cjs(),
        "mjs" => SourceType::mjs(),
        _ => SourceType::mjs(),
    }
}

fn line_number_at_offset(content: &str, byte_offset: usize) -> usize {
    let clamped = byte_offset.min(content.len());
    content.as_bytes()[..clamped]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

fn relative_slash_path(cwd: &Path, full_path: &Path) -> String {
    match full_path.strip_prefix(cwd) {
        Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
        Err(_) => full_path.to_string_lossy().replace('\\', "/"),
    }
}

fn apply_target_attribution(
    v_res: VerificationResult,
    target_file: Option<&str>,
) -> VerificationResult {
    if !v_res.passed {
        if let (Some(tf), Some(err_out)) = (target_file, v_res.error_output.as_deref()) {
            let base = Path::new(tf)
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            let target_rel = tf.replace('\\', "/").to_ascii_lowercase();
            let err_lower = err_out.to_ascii_lowercase();
            if (!base.is_empty() && !err_lower.contains(&base)) && !err_lower.contains(&target_rel)
            {
                let cmd_desc = v_res.command.as_deref().unwrap_or("verifier");
                return VerificationResult {
                    status: VerificationStatus::Inconclusive,
                    passed: false,
                    command: v_res.command.clone(),
                    output: None,
                    error_output: v_res.error_output,
                    reason: Some(format!(
                        "Verification failed on {cmd_desc}, but attribution to edited file \"{tf}\" is inconclusive."
                    )),
                };
            }
        }
    }
    v_res
}

fn take_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn take_tail_chars(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let skip = total - max_chars;
    match s.char_indices().nth(skip) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

/// Maps well-known verification commands to explicit `(program, argv)` tuples without a shell.
fn explicit_argv_for_command(command: &str) -> Option<(&'static str, Vec<&'static str>)> {
    let npm = if cfg!(windows) { "npm.cmd" } else { "npm" };
    let npx = if cfg!(windows) { "npx.cmd" } else { "npx" };
    match command.trim() {
        "npm run typecheck" => Some((npm, vec!["run", "typecheck"])),
        "npm run check" => Some((npm, vec!["run", "check"])),
        "npm run lint" => Some((npm, vec!["run", "lint"])),
        "npm test" => Some((npm, vec!["test"])),
        "npx --no-install tsc --noEmit" => Some((npx, vec!["--no-install", "tsc", "--noEmit"])),
        "pytest" => Some(("pytest", vec![])),
        "cargo check" => Some(("cargo", vec!["check"])),
        "go test ./..." => Some(("go", vec!["test", "./..."])),
        _ => None,
    }
}

enum ExecError {
    NotFound,
    TimedOut,
    Io(String),
}

async fn exec_argv_with_timeout(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout_ms: u64,
) -> Result<(i32, String, String), ExecError> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    run_tokio_command(cmd, timeout_ms).await
}

async fn exec_shell_with_timeout(
    command: &str,
    cwd: &Path,
    timeout_ms: u64,
) -> Result<(i32, String, String), ExecError> {
    let mut cmd = if cfg!(windows) {
        let mut c = tokio::process::Command::new("cmd.exe");
        c.args(["/C", command]);
        c
    } else {
        let mut c = tokio::process::Command::new("sh");
        c.args(["-c", command]);
        c
    };
    cmd.current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

    run_tokio_command(cmd, timeout_ms).await
}

async fn run_tokio_command(
    mut cmd: tokio::process::Command,
    timeout_ms: u64,
) -> Result<(i32, String, String), ExecError> {
    cmd.env_clear()
        .envs(crate::tools::terminal::build_sanitized_child_env(
            std::env::vars(),
        ));
    let child = cmd.spawn().map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            ExecError::NotFound
        } else {
            ExecError::Io(err.to_string())
        }
    })?;

    // Keep kill-on-close Job Object alive until the child finishes or times out.
    let _job = assign_tokio_kill_on_close(&child).ok();

    match tokio::time::timeout(Duration::from_millis(timeout_ms), child.wait_with_output()).await {
        Ok(Ok(output)) => {
            let code = output.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            Ok((code, stdout, stderr))
        }
        Ok(Err(err)) => Err(ExecError::Io(err.to_string())),
        Err(_) => Err(ExecError::TimedOut),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn detect_command_prioritizes_typecheck_and_supports_languages() {
        let dir = make_temp_dir("locode-ver-detect");
        fs::write(
            dir.join("package.json"),
            r#"{"scripts":{"typecheck":"tsc --noEmit","test":"node --test"}}"#,
        )
        .expect("write pkg");
        assert_eq!(
            CodeVerifier::detect_command(&dir).as_deref(),
            Some("npm run typecheck")
        );
        let _ = fs::remove_dir_all(&dir);

        let py_dir = make_temp_dir("locode-ver-py");
        fs::write(py_dir.join("pyproject.toml"), "[project]\nname='demo'\n").expect("write py");
        assert_eq!(
            CodeVerifier::detect_command(&py_dir).as_deref(),
            Some("pytest")
        );
        let _ = fs::remove_dir_all(&py_dir);

        let rs_dir = make_temp_dir("locode-ver-rs");
        fs::write(rs_dir.join("Cargo.toml"), "[package]\nname='demo'\n").expect("write cargo");
        assert_eq!(
            CodeVerifier::detect_command(&rs_dir).as_deref(),
            Some("cargo check")
        );
        let _ = fs::remove_dir_all(&rs_dir);

        let go_dir = make_temp_dir("locode-ver-go");
        fs::write(go_dir.join("go.mod"), "module example.com/demo\n").expect("write go");
        assert_eq!(
            CodeVerifier::detect_command(&go_dir).as_deref(),
            Some("go test ./...")
        );
        let _ = fs::remove_dir_all(&go_dir);

        let empty_dir = make_temp_dir("locode-ver-empty");
        assert_eq!(CodeVerifier::detect_command(&empty_dir), None);
        let _ = fs::remove_dir_all(&empty_dir);
    }

    #[test]
    fn verify_files_fast_checks_clean_ts_and_catches_syntax_error_under_50ms() {
        let dir = make_temp_dir("locode-ver-fast");
        let good = dir.join("clean.ts");
        let bad = dir.join("broken.ts");
        let bad_tsx = dir.join("broken.tsx");
        let bad_json = dir.join("broken.json");

        fs::write(&good, "export const answer: number = 42;\nexport function add(a: number, b: number): number { return a + b; }\n").expect("write good");
        fs::write(&bad, "export const value: = 999;\n").expect("write bad");
        fs::write(
            &bad_tsx,
            "export const App = () => <div><span>unclosed</div>;\n",
        )
        .expect("write bad tsx");
        fs::write(&bad_json, r#"{"a": }"#).expect("write bad json");

        let max_ms = if cfg!(debug_assertions) { 250 } else { 50 };

        let ok_res = CodeVerifier::verify_files_fast(&["clean.ts"], &dir);
        assert!(ok_res.passed, "expected clean.ts to pass: {ok_res:?}");
        assert!(ok_res.errors.is_empty());
        assert!(
            ok_res.duration_ms < max_ms,
            "oxc_parser check took {}ms (must be <{max_ms}ms)",
            ok_res.duration_ms
        );

        let err_res = CodeVerifier::verify_files_fast(&["broken.ts"], &dir);
        assert!(!err_res.passed);
        assert!(!err_res.errors.is_empty());
        assert_eq!(err_res.errors[0].file, "broken.ts");
        assert_eq!(err_res.errors[0].code.as_deref(), Some("TS_SYNTAX_ERROR"));
        assert!(
            err_res.duration_ms < max_ms,
            "oxc_parser error check took {}ms (must be <{max_ms}ms)",
            err_res.duration_ms
        );

        let tsx_res = CodeVerifier::verify_files_fast(&["broken.tsx"], &dir);
        assert!(!tsx_res.passed, "broken.tsx must fail syntax check");

        let json_res = CodeVerifier::verify_files_fast(&["broken.json"], &dir);
        assert!(!json_res.passed, "broken.json must fail syntax check");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_fast_lint_handles_python_files_with_spaces_in_path() {
        let dir = make_temp_dir("locode-py-spaces");
        let py_file = dir.join("my script.py");
        fs::write(&py_file, "def broken_func(\n  return 42\n").expect("write py");

        let res = CodeVerifier::run_fast_lint(&dir, Some("my script.py")).await;
        match res.status {
            VerificationStatus::Failed | VerificationStatus::Passed => {
                assert!(
                    res.command
                        .as_deref()
                        .is_some_and(|c| c.contains("\"my script.py\"")),
                    "command should properly quote filename with spaces: {:?}",
                    res.command
                );
                assert_eq!(res.status, VerificationStatus::Failed);
            }
            VerificationStatus::NotRun => {
                // Acceptable only if python isn't installed in the test environment
            }
            VerificationStatus::Inconclusive => {
                panic!("unexpected inconclusive result: {res:?}");
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_executes_command_and_sanitizes_errors() {
        let dir = make_temp_dir("locode-ver-run");
        let ok = CodeVerifier::run(&dir, Some("echo Test passed")).await;
        assert!(ok.passed, "expected pass: {ok:?}");
        assert!(ok.output.unwrap_or_default().contains("Test passed"));

        let fail = CodeVerifier::run(
            &dir,
            Some(
                "node -e \"console.error('TS2339: Property foo does not exist'); process.exit(1)\"",
            ),
        )
        .await;
        assert!(!fail.passed);
        assert_eq!(fail.status, VerificationStatus::Failed);
        assert!(fail.error_output.unwrap_or_default().contains("TS2339"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitize_error_output_preserves_node_test_failing_diff_past_2500_chars() {
        let mut lines: Vec<String> = (0..80)
            .map(|i| format!("✔ passing test case number {i} completed cleanly (0.5ms)"))
            .collect();
        lines.extend(
            [
                "✖ failing tests:",
                "test at test/csv.test.js:12:1",
                "✖ basic csv (1.9ms)",
                "  AssertionError [ERR_ASSERTION]: Expected values to be strictly deep-equal:",
                "  + actual - expected",
                "  + [['a', 'b'], ['1', '2'], ['']]",
                "  - [['a', 'b'], ['1', '2']]",
                "npm ERR! code 1",
                "npm ERR! command failed",
            ]
            .into_iter()
            .map(String::from),
        );
        let raw = lines.join("\n");
        assert!(raw.len() > 2500, "fixture must exceed 2500 chars");

        let sanitized = CodeVerifier::sanitize_error_output(&raw, 2500);
        assert!(sanitized.chars().count() <= 2600);
        assert!(sanitized.to_ascii_lowercase().contains("failing tests:"));
        assert!(sanitized.contains("AssertionError"));
        assert!(sanitized.contains("+ actual - expected"));
        assert!(sanitized.contains("['a', 'b'], ['1', '2'], ['']"));
        assert!(!sanitized.contains("npm ERR! code 1"));
        assert!(!sanitized.contains("npm ERR! command failed"));
    }

    #[test]
    fn sanitize_error_output_preserves_pytest_failures_past_2500_chars() {
        let mut lines: Vec<String> = (0..90)
            .map(|i| format!("test_module.py::test_ok_{i} PASSED [ 50%]"))
            .collect();
        lines.extend(
            [
                "=================================== FAILURES ===================================",
                "_______________________________ test_parse_edge ________________________________",
                "E       AssertionError: assert 3 == 2",
                "E       +  where 3 = len(rows)",
            ]
            .into_iter()
            .map(String::from),
        );
        let raw = lines.join("\n");
        assert!(raw.len() > 2500);

        let sanitized = CodeVerifier::sanitize_error_output(&raw, 2500);
        assert!(sanitized.contains("FAILURES"));
        assert!(sanitized.contains("AssertionError: assert 3 == 2"));
        assert!(sanitized.contains("len(rows)"));
    }

    #[test]
    fn sanitize_error_output_strips_npm_noise_on_short_input() {
        let raw = "line 1\nnpm ERR! code 1\nAssertionError: boom\n";
        assert_eq!(
            CodeVerifier::sanitize_error_output(raw, 2500),
            "line 1\nAssertionError: boom"
        );
    }

    #[test]
    fn sanitize_error_output_handles_unicode_safely() {
        let raw = format!(
            "{}\n✖ failing tests:\nAssertionError: résumé ≠ naïve",
            "🚀".repeat(1200)
        );
        let sanitized = CodeVerifier::sanitize_error_output(&raw, 400);
        assert!(sanitized.contains("failing tests:"), "got: {sanitized}");
        assert!(sanitized.contains("AssertionError"), "got: {sanitized}");
    }

    #[test]
    fn detect_command_prefers_cargo_and_go_over_generic_tests_dir() {
        let rust_dir = make_temp_dir("locode-ver-rust-tests");
        fs::create_dir_all(rust_dir.join("tests")).expect("mkdir tests");
        fs::write(
            rust_dir.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        )
        .expect("write Cargo.toml");
        assert_eq!(
            CodeVerifier::detect_command(&rust_dir).as_deref(),
            Some("cargo check")
        );
        let _ = fs::remove_dir_all(&rust_dir);

        let go_dir = make_temp_dir("locode-ver-go-tests");
        fs::create_dir_all(go_dir.join("tests")).expect("mkdir tests");
        fs::write(go_dir.join("go.mod"), "module example.com/demo\n").expect("write go.mod");
        assert_eq!(
            CodeVerifier::detect_command(&go_dir).as_deref(),
            Some("go test ./...")
        );
        let _ = fs::remove_dir_all(&go_dir);
    }

    #[test]
    fn default_verify_timeout_is_at_least_120s() {
        const { assert!(DEFAULT_VERIFY_TIMEOUT_MS >= 120_000) };
    }
}

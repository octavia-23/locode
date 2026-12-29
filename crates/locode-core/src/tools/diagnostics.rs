//! Fast structured compiler/LSP-grade diagnostics tool (`get_diagnostics`).
//!
//! Uses the fastest real, zero-daemon analyzer available per language:
//! - JS/TS/JSX/TSX: in-process `oxc_parser` syntax checks (<10 ms) + optional
//!   local `tsc --noEmit --pretty false` type diagnostics when `tsconfig.json` exists.
//! - Rust: `cargo check --message-format=json` (zero ANSI noise, structured
//!   `compiler-message` JSON with exact `file`, `line`, `col`, `code`, `message`).
//! - JSON: in-process `serde_json` parse diagnostic with exact line/column.
//! - Python: `python -m py_compile` (explicit argv, no shell interpolation).
//! - Go: `go vet` when `go.mod` / `.go` file is targeted.
//!
//! Security & edge-case invariants:
//! - Target paths are validated via [`resolve_safe_path(..., false)`].
//! - Subprocesses run with explicit argv, clamped timeouts (`1..=120 s`),
//!   cancellation support, and Win32 Job Object kill-on-close.
//! - Errors are sorted ahead of warnings and capped so context never overflows.

use crate::agent::verifier::CodeVerifier;
use crate::runtime::job::assign_tokio_kill_on_close;
use crate::security::resolve_safe_path;
use crate::tools::terminal::CancellationToken;
use crate::types::{ToolDefinitionSchema, ToolParameterProperty, ToolParameters, ToolResult};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

pub const DEFAULT_DIAG_TIMEOUT_SECS: u64 = 45;
pub const MAX_DIAG_TIMEOUT_SECS: u64 = 120;
pub const DEFAULT_MAX_DIAGNOSTICS: usize = 40;

static TSC_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(.+?)\((\d+),(\d+)\):\s*(error|warning)\s+(TS\d+):\s*(.+)$")
        .expect("static regex")
});
static PY_LINE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"File "([^"]+)", line (\d+)"#).expect("static regex"));
static GO_LINE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(.+?):(\d+):(\d+):\s*(.+)$").expect("static regex"));

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiagnosticSeverity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodeDiagnostic {
    pub severity: DiagnosticSeverity,
    pub file: String,
    pub line: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GetDiagnosticsArgs {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub include_warnings: Option<bool>,
    #[serde(default)]
    pub max_diagnostics: Option<usize>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

fn str_prop(desc: &str) -> ToolParameterProperty {
    ToolParameterProperty {
        param_type: "string".to_string(),
        description: Some(desc.to_string()),
        enum_values: None,
        items: None,
        properties: None,
        required: None,
    }
}

fn bool_prop(desc: &str) -> ToolParameterProperty {
    ToolParameterProperty {
        param_type: "boolean".to_string(),
        description: Some(desc.to_string()),
        enum_values: None,
        items: None,
        properties: None,
        required: None,
    }
}

fn num_prop(desc: &str) -> ToolParameterProperty {
    ToolParameterProperty {
        param_type: "number".to_string(),
        description: Some(desc.to_string()),
        enum_values: None,
        items: None,
        properties: None,
        required: None,
    }
}

pub fn get_diagnostics_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "path".to_string(),
        str_prop("Optional workspace-relative file or directory to diagnose."),
    );
    properties.insert(
        "include_warnings".to_string(),
        bool_prop("Include warnings in addition to errors (default: false)."),
    );
    properties.insert(
        "max_diagnostics".to_string(),
        num_prop("Maximum diagnostics to return (default: 40)."),
    );
    properties.insert(
        "timeout_secs".to_string(),
        num_prop("Timeout in seconds for compiler checks (1-120, default: 45)."),
    );
    ToolDefinitionSchema {
        name: "get_diagnostics".to_string(),
        description: "Get structured compiler/syntax/type diagnostics (Rust cargo check JSON, TS/JS oxc + tsc, JSON, Python, Go) faster and cleaner than full builds.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: None,
        },
    }
}

/// Parses `cargo check --message-format=json` lines into structured diagnostics.
pub fn parse_cargo_json_diagnostics(
    stdout: &str,
    include_warnings: bool,
    file_filter: Option<&str>,
) -> Vec<CodeDiagnostic> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let norm_filter = file_filter.map(|f| f.replace('\\', "/").to_ascii_lowercase());

    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if val.get("reason").and_then(Value::as_str) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = val.get("message") else {
            continue;
        };
        let level = msg.get("level").and_then(Value::as_str).unwrap_or("");
        let severity = match level {
            "error" => DiagnosticSeverity::Error,
            "warning" if include_warnings => DiagnosticSeverity::Warning,
            _ => continue,
        };
        let text = msg
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() {
            continue;
        }
        let code = msg
            .get("code")
            .and_then(|c| c.get("code"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let spans = msg.get("spans").and_then(Value::as_array);
        let primary = spans.and_then(|arr| {
            arr.iter()
                .find(|s| s.get("is_primary").and_then(Value::as_bool) == Some(true))
                .or_else(|| arr.first())
        });
        let (file, line_no, col_no) = if let Some(sp) = primary {
            (
                sp.get("file_name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .replace('\\', "/"),
                sp.get("line_start").and_then(Value::as_u64).unwrap_or(0) as usize,
                sp.get("column_start")
                    .and_then(Value::as_u64)
                    .map(|c| c as usize),
            )
        } else {
            (String::new(), 0, None)
        };
        if let Some(ref flt) = norm_filter {
            let lf = file.to_ascii_lowercase();
            if !lf.is_empty() && !lf.ends_with(flt) && lf != *flt {
                continue;
            }
        }
        let dedup = (
            severity,
            file.clone(),
            line_no,
            col_no,
            code.clone(),
            text.clone(),
        );
        if seen.insert(dedup) {
            out.push(CodeDiagnostic {
                severity,
                file,
                line: line_no,
                column: col_no,
                code,
                message: text,
            });
        }
    }
    out
}

/// Parses `tsc --noEmit --pretty false` output into structured diagnostics.
pub fn parse_tsc_diagnostics(output: &str, include_warnings: bool) -> Vec<CodeDiagnostic> {
    let mut out = Vec::new();
    for line in output.lines() {
        if let Some(caps) = TSC_LINE_RE.captures(line.trim()) {
            let sev = if caps[4].eq_ignore_ascii_case("error") {
                DiagnosticSeverity::Error
            } else if include_warnings {
                DiagnosticSeverity::Warning
            } else {
                continue;
            };
            out.push(CodeDiagnostic {
                severity: sev,
                file: caps[1].replace('\\', "/"),
                line: caps[2].parse().unwrap_or(0),
                column: caps[3].parse().ok(),
                code: Some(caps[5].to_string()),
                message: caps[6].trim().to_string(),
            });
        }
    }
    out
}

fn parse_go_vet_diagnostics(output: &str) -> Vec<CodeDiagnostic> {
    let mut out = Vec::new();
    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(caps) = GO_LINE_RE.captures(trimmed) {
            out.push(CodeDiagnostic {
                severity: DiagnosticSeverity::Error,
                file: caps[1].replace('\\', "/"),
                line: caps[2].parse().unwrap_or(0),
                column: caps[3].parse().ok(),
                code: None,
                message: caps[4].trim().to_string(),
            });
        }
    }
    out
}

async fn run_cmd_capture(
    program: &str,
    args: &[&str],
    cwd: &Path,
    timeout: Duration,
    cancel: Option<&CancellationToken>,
) -> Result<(bool, String, String), String> {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err("Cancelled.".to_string());
    }
    let mut cmd = Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start {program}: {e}"))?;
    let _job = assign_tokio_kill_on_close(&child);

    let mut out_pipe = child.stdout.take();
    let mut err_pipe = child.stderr.take();
    let read_out = async move {
        let mut b = Vec::new();
        if let Some(mut p) = out_pipe.take() {
            let _ = p.read_to_end(&mut b).await;
        }
        b
    };
    let read_err = async move {
        let mut b = Vec::new();
        if let Some(mut p) = err_pipe.take() {
            let _ = p.read_to_end(&mut b).await;
        }
        b
    };

    let res = {
        let fut = async {
            let st = child.wait().await;
            let (ob, eb) = tokio::join!(read_out, read_err);
            (st, ob, eb)
        };
        tokio::pin!(fut);

        tokio::time::timeout(timeout, async {
            if let Some(tok) = cancel {
                tokio::select! {
                    r = &mut fut => Some(r),
                    _ = tok.cancelled() => None,
                }
            } else {
                Some(fut.await)
            }
        })
        .await
    };

    match res {
        Ok(Some((Ok(st), ob, eb))) => Ok((
            st.success(),
            String::from_utf8_lossy(&ob).into_owned(),
            String::from_utf8_lossy(&eb).into_owned(),
        )),
        Ok(Some((Err(e), _, _))) => Err(format!("Failed waiting for {program}: {e}")),
        Ok(None) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            Err("Cancelled.".to_string())
        }
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            Err(format!("{program} timed out after {}s.", timeout.as_secs()))
        }
    }
}

fn find_nearest_file(start: &Path, stop_at: &Path, filename: &str) -> Option<PathBuf> {
    let mut cur = if start.is_file() {
        start.parent()?
    } else {
        start
    };
    loop {
        let candidate = cur.join(filename);
        if candidate.is_file() {
            return Some(cur.to_path_buf());
        }
        if cur == stop_at {
            break;
        }
        cur = cur.parent()?;
    }
    None
}

pub async fn get_diagnostics(
    args: &GetDiagnosticsArgs,
    cwd: &Path,
    cancel: Option<&CancellationToken>,
) -> ToolResult {
    let include_warnings = args.include_warnings.unwrap_or(false);
    let max_diag = args
        .max_diagnostics
        .unwrap_or(DEFAULT_MAX_DIAGNOSTICS)
        .clamp(1, 200);
    let timeout = Duration::from_secs(
        args.timeout_secs
            .unwrap_or(DEFAULT_DIAG_TIMEOUT_SECS)
            .clamp(1, MAX_DIAG_TIMEOUT_SECS),
    );

    let (target_path, rel_filter) = if let Some(ref raw) = args.path {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            (cwd.to_path_buf(), None)
        } else {
            match resolve_safe_path(trimmed, cwd, false) {
                Ok(safe) => {
                    if !safe.exists() {
                        return ToolResult {
                            result: format!("Target path does not exist: {trimmed}"),
                            is_error: Some(true),
                        };
                    }
                    let rel = safe
                        .strip_prefix(cwd)
                        .ok()
                        .map(|p| p.to_string_lossy().replace('\\', "/"));
                    (safe, rel)
                }
                Err(e) => {
                    return ToolResult {
                        result: format!("Invalid diagnostics path: {e}"),
                        is_error: Some(true),
                    };
                }
            }
        }
    } else {
        (cwd.to_path_buf(), None)
    };

    let mut analyzers = Vec::new();
    let mut diagnostics: Vec<CodeDiagnostic> = Vec::new();
    let mut notes = Vec::new();

    let ext = target_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    // 1. Direct single-file fast checks (JSON, JS/TS syntax, Python syntax)
    if target_path.is_file() {
        if ext == "json" {
            analyzers.push("serde_json");
            match fs::read_to_string(&target_path) {
                Ok(raw) => {
                    if let Err(e) = serde_json::from_str::<Value>(&raw) {
                        diagnostics.push(CodeDiagnostic {
                            severity: DiagnosticSeverity::Error,
                            file: rel_filter.clone().unwrap_or_default(),
                            line: e.line(),
                            column: Some(e.column()),
                            code: Some("JSON".to_string()),
                            message: e.to_string(),
                        });
                    }
                }
                Err(e) => notes.push(format!("Could not read JSON file: {e}")),
            }
        } else if matches!(
            ext.as_str(),
            "js" | "jsx" | "ts" | "tsx" | "mjs" | "cjs" | "mts" | "cts"
        ) {
            analyzers.push("oxc_parser");
            let file_str = rel_filter
                .clone()
                .unwrap_or_else(|| target_path.to_string_lossy().into_owned());
            let fast = CodeVerifier::verify_files_fast(&[file_str], cwd);
            for err in fast.errors {
                diagnostics.push(CodeDiagnostic {
                    severity: DiagnosticSeverity::Error,
                    file: err.file,
                    line: err.line,
                    column: None,
                    code: err.code,
                    message: err.message,
                });
            }
        } else if ext == "py" {
            analyzers.push("py_compile");
            let py = if cfg!(windows) { "python" } else { "python3" };
            let f_arg = target_path.to_string_lossy().into_owned();
            match run_cmd_capture(py, &["-m", "py_compile", &f_arg], cwd, timeout, cancel).await {
                Ok((true, _, _)) => {}
                Ok((false, out, err)) => {
                    let combined = format!("{out}\n{err}");
                    let line_no = PY_LINE_RE
                        .captures(&combined)
                        .and_then(|c| c[2].parse().ok())
                        .unwrap_or(0);
                    let msg = combined
                        .lines()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("Syntax error")
                        .trim()
                        .to_string();
                    diagnostics.push(CodeDiagnostic {
                        severity: DiagnosticSeverity::Error,
                        file: rel_filter.clone().unwrap_or_default(),
                        line: line_no,
                        column: None,
                        code: Some("PY".to_string()),
                        message: msg,
                    });
                }
                Err(e) => notes.push(e),
            }
        }
    }

    // 2. Rust: cargo check --message-format=json
    let want_rust = !target_path.is_file()
        || ext == "rs"
        || target_path.file_name().is_some_and(|n| n == "Cargo.toml");
    if want_rust {
        if let Some(cargo_dir) = find_nearest_file(&target_path, cwd, "Cargo.toml") {
            analyzers.push("cargo_check_json");
            match run_cmd_capture(
                "cargo",
                &["check", "--message-format=json", "--quiet"],
                &cargo_dir,
                timeout,
                cancel,
            )
            .await
            {
                Ok((_, stdout, stderr)) => {
                    let filter = if target_path.is_file() && ext == "rs" {
                        rel_filter.as_deref()
                    } else {
                        None
                    };
                    let mut parsed =
                        parse_cargo_json_diagnostics(&stdout, include_warnings, filter);
                    if parsed.is_empty() && stderr.contains("error") {
                        notes.push(stderr.lines().take(5).collect::<Vec<_>>().join("\n"));
                    }
                    diagnostics.append(&mut parsed);
                }
                Err(e) => notes.push(e),
            }
        }
    }

    // 3. TypeScript project: local tsc --noEmit --pretty false (no network download!)
    let want_ts = !target_path.is_file() || matches!(ext.as_str(), "ts" | "tsx" | "mts" | "cts");
    if want_ts {
        if let Some(ts_dir) = find_nearest_file(&target_path, cwd, "tsconfig.json") {
            let local_tsc = if cfg!(windows) {
                ts_dir.join("node_modules/.bin/tsc.cmd")
            } else {
                ts_dir.join("node_modules/.bin/tsc")
            };
            if local_tsc.is_file() {
                analyzers.push("tsc");
                let tsc_str = local_tsc.to_string_lossy().into_owned();
                match run_cmd_capture(
                    &tsc_str,
                    &["--noEmit", "--pretty", "false"],
                    &ts_dir,
                    timeout,
                    cancel,
                )
                .await
                {
                    Ok((_, stdout, stderr)) => {
                        let combined = format!("{stdout}\n{stderr}");
                        diagnostics.append(&mut parse_tsc_diagnostics(&combined, include_warnings));
                    }
                    Err(e) => notes.push(e),
                }
            }
        }
    }

    // 4. Go: go vet
    let want_go = !target_path.is_file() || ext == "go";
    if want_go {
        if let Some(go_dir) = find_nearest_file(&target_path, cwd, "go.mod") {
            analyzers.push("go_vet");
            match run_cmd_capture("go", &["vet", "./..."], &go_dir, timeout, cancel).await {
                Ok((true, _, _)) => {}
                Ok((false, out, err)) => {
                    let combined = format!("{out}\n{err}");
                    diagnostics.append(&mut parse_go_vet_diagnostics(&combined));
                }
                Err(e) => notes.push(e),
            }
        }
    }

    if analyzers.is_empty() {
        return ToolResult {
            result: "No supported diagnostics analyzer found for the target path (supports Cargo/Rust, TS/JS, JSON, Python, Go).".to_string(),
            is_error: Some(false),
        };
    }

    // Errors always sort before warnings, then file, then line.
    diagnostics.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then_with(|| a.file.cmp(&b.file))
            .then_with(|| a.line.cmp(&b.line))
    });

    let total = diagnostics.len();
    let error_count = diagnostics
        .iter()
        .filter(|d| d.severity == DiagnosticSeverity::Error)
        .count();
    let warning_count = total.saturating_sub(error_count);
    let truncated = total > max_diag;
    diagnostics.truncate(max_diag);

    let payload = json!({
        "analyzers": analyzers,
        "errorCount": error_count,
        "warningCount": warning_count,
        "truncated": truncated,
        "diagnostics": diagnostics,
        "notes": notes,
    });
    ToolResult {
        result: serde_json::to_string_pretty(&payload)
            .unwrap_or_else(|_| format!("{error_count} error(s), {warning_count} warning(s)")),
        is_error: Some(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_temp(prefix: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("locode_diag_{prefix}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn parses_cargo_json_and_filters_warnings_and_files() {
        let sample = r#"
{"reason":"compiler-artifact","package_id":"demo"}
{"reason":"compiler-message","message":{"message":"cannot find value `x`","code":{"code":"E0425"},"level":"error","spans":[{"file_name":"src/main.rs","line_start":12,"column_start":5,"is_primary":true}]}}
{"reason":"compiler-message","message":{"message":"cannot find value `x`","code":{"code":"E0425"},"level":"error","spans":[{"file_name":"src/main.rs","line_start":12,"column_start":5,"is_primary":true}]}}
{"reason":"compiler-message","message":{"message":"unused variable `y`","code":{"code":"unused_variables"},"level":"warning","spans":[{"file_name":"src/lib.rs","line_start":4,"column_start":9,"is_primary":true}]}}
"#;
        let errs_only = parse_cargo_json_diagnostics(sample, false, None);
        assert_eq!(
            errs_only.len(),
            1,
            "duplicates and warnings must be filtered"
        );
        assert_eq!(errs_only[0].code.as_deref(), Some("E0425"));
        assert_eq!(errs_only[0].line, 12);

        let with_warn = parse_cargo_json_diagnostics(sample, true, Some("src/lib.rs"));
        assert_eq!(with_warn.len(), 1);
        assert_eq!(with_warn[0].severity, DiagnosticSeverity::Warning);
    }

    #[test]
    fn parses_tsc_diagnostics_accurately() {
        let sample = "\
src/app.ts(10,3): error TS2322: Type 'string' is not assignable to type 'number'.
src/app.ts(2,1): warning TS6133: 'foo' is declared but its value is never read.
";
        let errs = parse_tsc_diagnostics(sample, false);
        assert_eq!(errs.len(), 1);
        assert_eq!(errs[0].code.as_deref(), Some("TS2322"));
        assert_eq!(errs[0].line, 10);
        assert_eq!(errs[0].column, Some(3));
        assert_eq!(parse_tsc_diagnostics(sample, true).len(), 2);
    }

    #[tokio::test]
    async fn json_ts_syntax_and_traversal_checks() {
        let dir = make_temp("files");
        fs::write(dir.join("bad.json"), "{\n  \"a\": 1,\n}").expect("write json");
        let jres = get_diagnostics(
            &GetDiagnosticsArgs {
                path: Some("bad.json".to_string()),
                include_warnings: None,
                max_diagnostics: None,
                timeout_secs: None,
            },
            &dir,
            None,
        )
        .await;
        assert_eq!(jres.is_error, Some(false));
        assert!(jres.result.contains("\"errorCount\": 1"));

        fs::write(dir.join("bad.ts"), "export const x: number = ;\n").expect("write ts");
        let tres = get_diagnostics(
            &GetDiagnosticsArgs {
                path: Some("bad.ts".to_string()),
                include_warnings: None,
                max_diagnostics: None,
                timeout_secs: None,
            },
            &dir,
            None,
        )
        .await;
        assert_eq!(tres.is_error, Some(false));
        assert!(tres.result.contains("oxc_parser"));
        assert!(tres.result.contains("\"errorCount\": 1"));

        let escape = get_diagnostics(
            &GetDiagnosticsArgs {
                path: Some("../outside.rs".to_string()),
                include_warnings: None,
                max_diagnostics: None,
                timeout_secs: None,
            },
            &dir,
            None,
        )
        .await;
        assert_eq!(escape.is_error, Some(true));
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn rust_cargo_check_json_catches_real_type_error() {
        let dir = make_temp("cargo");
        fs::create_dir_all(dir.join("src")).expect("mkdir src");
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"diag_smoke\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .expect("write Cargo.toml");
        fs::write(
            dir.join("src/lib.rs"),
            "pub fn bad() -> i32 { \"not_an_int\" }\n",
        )
        .expect("write lib.rs");

        let res = get_diagnostics(
            &GetDiagnosticsArgs {
                path: None,
                include_warnings: Some(false),
                max_diagnostics: Some(10),
                timeout_secs: Some(60),
            },
            &dir,
            None,
        )
        .await;
        assert_eq!(res.is_error, Some(false), "{}", res.result);
        assert!(
            res.result.contains("E0308"),
            "expected E0308 in: {}",
            res.result
        );
        assert!(res.result.contains("src/lib.rs"));
        let _ = fs::remove_dir_all(&dir);
    }
}

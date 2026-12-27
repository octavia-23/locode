//! Minimal Tokio stdio JSON-RPC 2.0 MCP client (`FP-S33`, `FP-S34`).
//!
//! Faithful port of `src/mcp/types.ts` and `src/mcp/manager.ts`:
//! - Discovers `.mcp.json` / `mcp.json` in the workspace root
//! - Enforces an explicit project-trust gate before spawning ANY command
//! - Uses explicit-argv spawning (no shell), bounded stdout/stderr, and Win32 Job Object cleanup
//! - Performs `initialize` -> `notifications/initialized` -> `tools/list` -> `tools/call`
//! - Exposes tools as `mcp_<server>_<tool>` with zero silent failures

use crate::runtime::job::{assign_tokio_kill_on_close, JobObject};
use crate::types::{ToolDefinitionSchema, ToolParameters, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_STDERR_BYTES: usize = 64 * 1024;
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Configuration for a single stdio MCP server (`src/mcp/types.ts`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

/// Workspace `.mcp.json` / `mcp.json` configuration schema (`src/mcp/types.ts`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpConfigFile {
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: BTreeMap<String, McpServerConfig>,
}

/// Metadata for a discovered MCP tool exposed under `mcp_<server>_<tool>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub server_name: String,
    pub original_name: String,
    pub schema: ToolDefinitionSchema,
    pub needs_approval: bool,
}

/// Structured outcome of [`McpManager::init`] — zero silent failures.
#[derive(Debug, Clone, Default)]
pub struct McpInitReport {
    pub tools: Vec<McpToolInfo>,
    pub blocked: Vec<(String, String)>,
    pub errors: Vec<(String, String)>,
}

/// Error surfaced by MCP discovery, trust gating, spawning, or JSON-RPC transport.
#[derive(Debug, Error)]
pub enum McpError {
    #[error("MCP server \"{0}\" blocked: project-supplied MCP commands require explicit trust")]
    UntrustedServer(String),
    #[error("failed to read MCP config {path}: {source}")]
    ConfigRead {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse MCP config {path}: {source}")]
    ConfigParse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("MCP server \"{server}\" has an empty command")]
    EmptyCommand { server: String },
    #[error("failed to spawn MCP server \"{server}\": {source}")]
    Spawn {
        server: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to attach Job Object to MCP server \"{server}\": {message}")]
    JobObject { server: String, message: String },
    #[error("MCP stdio I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("MCP protocol error: {0}")]
    Protocol(String),
    #[error("MCP JSON-RPC error ({code}): {message}")]
    JsonRpc { code: i64, message: String },
    #[error("MCP request \"{method}\" timed out after {timeout_ms}ms")]
    Timeout { method: String, timeout_ms: u64 },
    #[error("MCP server exited unexpectedly: {0}")]
    ProcessExited(String),
    #[error("MCP stdout line exceeded maximum size of {MAX_LINE_BYTES} bytes")]
    LineTooLarge,
    #[error("MCP tool \"{0}\" not found on any active server")]
    ToolNotFound(String),
}

/// Callback deciding whether a specific project-supplied MCP server command is trusted.
pub type TrustChecker = Arc<dyn Fn(&str, &McpServerConfig) -> bool + Send + Sync>;

struct ActiveMcpServer {
    name: String,
    tools: Vec<McpToolInfo>,
    transport: AsyncMutex<StdioJsonRpc>,
    next_id: AtomicU64,
    stderr_tail: Arc<Mutex<Vec<u8>>>,
    stderr_task: JoinHandle<()>,
    child: AsyncMutex<Child>,
    _job: Option<JobObject>,
}

struct StdioJsonRpc {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for ActiveMcpServer {
    fn drop(&mut self) {
        self.stderr_task.abort();
        // `_job` drops immediately after this, terminating the entire process tree on Windows.
    }
}

impl ActiveMcpServer {
    async fn connect(
        server_name: &str,
        config: &McpServerConfig,
        cwd: &Path,
        timeout: Duration,
    ) -> Result<Self, McpError> {
        if config.command.trim().is_empty() {
            return Err(McpError::EmptyCommand {
                server: server_name.to_string(),
            });
        }

        let mut cmd = Command::new(&config.command);
        cmd.args(&config.args)
            .current_dir(cwd)
            .envs(&config.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(crate::runtime::job::CREATE_NO_WINDOW);

        let mut child = cmd.spawn().map_err(|source| McpError::Spawn {
            server: server_name.to_string(),
            source,
        })?;

        let job = match assign_tokio_kill_on_close(&child) {
            Ok(j) => Some(j),
            Err(err) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(McpError::JobObject {
                    server: server_name.to_string(),
                    message: err.to_string(),
                });
            }
        };

        let stdin = child.stdin.take().ok_or_else(|| {
            McpError::Protocol(format!("MCP server \"{server_name}\" missing stdin pipe"))
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            McpError::Protocol(format!("MCP server \"{server_name}\" missing stdout pipe"))
        })?;
        let stderr = child.stderr.take();

        let stderr_tail = Arc::new(Mutex::new(Vec::<u8>::new()));
        let stderr_tail_clone = Arc::clone(&stderr_tail);
        let stderr_task = tokio::spawn(async move {
            let Some(mut err_pipe) = stderr else {
                return;
            };
            let mut tmp = [0u8; 4096];
            loop {
                match err_pipe.read(&mut tmp).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if let Ok(mut buf) = stderr_tail_clone.lock() {
                            buf.extend_from_slice(&tmp[..n]);
                            if buf.len() > MAX_STDERR_BYTES {
                                let overflow = buf.len() - MAX_STDERR_BYTES;
                                buf.drain(..overflow);
                            }
                        }
                    }
                }
            }
        });

        let mut server = Self {
            name: server_name.to_string(),
            tools: Vec::new(),
            transport: AsyncMutex::new(StdioJsonRpc {
                stdin,
                stdout: BufReader::new(stdout),
            }),
            next_id: AtomicU64::new(1),
            stderr_tail,
            stderr_task,
            child: AsyncMutex::new(child),
            _job: job,
        };

        server
            .request(
                "initialize",
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": format!("locode-client-{server_name}"),
                        "version": crate::LOCODE_VERSION,
                    }
                }),
                timeout,
            )
            .await?;

        server
            .notify("notifications/initialized", json!({}))
            .await?;

        let list_result = server.request("tools/list", json!({}), timeout).await?;
        server.tools = parse_tools_list(server_name, &list_result)?;

        Ok(server)
    }

    fn stderr_snippet(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|b| String::from_utf8_lossy(&b).trim().to_string())
            .unwrap_or_default()
    }

    async fn notify(&self, method: &str, params: Value) -> Result<(), McpError> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&msg)
            .map_err(|e| McpError::Protocol(format!("serialize notification: {e}")))?;
        line.push('\n');
        let mut transport = self.transport.lock().await;
        transport.stdin.write_all(line.as_bytes()).await?;
        transport.stdin.flush().await?;
        Ok(())
    }

    async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, McpError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&msg)
            .map_err(|e| McpError::Protocol(format!("serialize request: {e}")))?;
        line.push('\n');

        let res = tokio::time::timeout(timeout, async {
            let mut transport = self.transport.lock().await;
            transport.stdin.write_all(line.as_bytes()).await?;
            transport.stdin.flush().await?;

            loop {
                let raw_line = read_bounded_line(&mut transport.stdout, MAX_LINE_BYTES).await?;
                let Some(line_bytes) = raw_line else {
                    let stderr = self.stderr_snippet();
                    let detail = if stderr.is_empty() {
                        format!("server \"{}\" closed stdout", self.name)
                    } else {
                        format!("server \"{}\" closed stdout (stderr: {stderr})", self.name)
                    };
                    return Err(McpError::ProcessExited(detail));
                };
                let trimmed = String::from_utf8_lossy(&line_bytes);
                let trimmed = trimmed.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let parsed: Value = serde_json::from_str(trimmed).map_err(|e| {
                    McpError::Protocol(format!(
                        "invalid JSON-RPC frame from \"{}\": {e}",
                        self.name
                    ))
                })?;

                // Skip server-initiated notifications (no id) while awaiting our response.
                let Some(resp_id) = parsed.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                if resp_id != id {
                    continue;
                }
                if let Some(err) = parsed.get("error") {
                    let code = err.get("code").and_then(Value::as_i64).unwrap_or(-32000);
                    let message = err
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown JSON-RPC error")
                        .to_string();
                    return Err(McpError::JsonRpc { code, message });
                }
                return Ok(parsed.get("result").cloned().unwrap_or(Value::Null));
            }
        })
        .await;

        match res {
            Ok(inner) => inner,
            Err(_) => Err(McpError::Timeout {
                method: method.to_string(),
                timeout_ms: timeout.as_millis() as u64,
            }),
        }
    }

    async fn call_tool(
        &self,
        original_name: &str,
        args: Value,
        timeout: Duration,
    ) -> Result<ToolResult, McpError> {
        let result = self
            .request(
                "tools/call",
                json!({
                    "name": original_name,
                    "arguments": args,
                }),
                timeout,
            )
            .await?;

        let mut text_outputs = Vec::new();
        if let Some(items) = result.get("content").and_then(Value::as_array) {
            for item in items {
                if item.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        text_outputs.push(text.to_string());
                        continue;
                    }
                }
                text_outputs.push(item.to_string());
            }
        }
        let output = text_outputs.join("\n");
        let is_error = result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        Ok(ToolResult {
            result: if output.is_empty() {
                "Tool executed successfully with no output.".to_string()
            } else {
                output
            },
            is_error: Some(is_error),
        })
    }

    async fn shutdown(&self) {
        let mut child = self.child.lock().await;
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

async fn read_bounded_line(
    reader: &mut BufReader<ChildStdout>,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, McpError> {
    let mut out = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok((!out.is_empty()).then_some(out));
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if out.len() + pos > max_bytes {
                return Err(McpError::LineTooLarge);
            }
            out.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            if out.last() == Some(&b'\r') {
                out.pop();
            }
            return Ok(Some(out));
        }
        let len = available.len();
        if out.len() + len > max_bytes {
            return Err(McpError::LineTooLarge);
        }
        out.extend_from_slice(available);
        reader.consume(len);
    }
}

fn parse_tools_list(server_name: &str, result: &Value) -> Result<Vec<McpToolInfo>, McpError> {
    let tools = result
        .get("tools")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            McpError::Protocol("tools/list response missing \"tools\" array".to_string())
        })?;

    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        let original_name = tool
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
            .ok_or_else(|| McpError::Protocol("tool entry missing \"name\"".to_string()))?
            .to_string();
        let desc = tool
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let parameters: ToolParameters = tool
            .get("inputSchema")
            .cloned()
            .map(|schema| {
                serde_json::from_value(schema).map_err(|e| {
                    McpError::Protocol(format!(
                        "invalid inputSchema for tool \"{original_name}\": {e}"
                    ))
                })
            })
            .transpose()?
            .unwrap_or_default();

        out.push(McpToolInfo {
            server_name: server_name.to_string(),
            original_name: original_name.clone(),
            schema: ToolDefinitionSchema {
                name: format!("mcp_{server_name}_{original_name}"),
                description: format!("[MCP: {server_name}] {desc}"),
                parameters,
            },
            needs_approval: true,
        });
    }
    Ok(out)
}

/// Manages discovered workspace MCP stdio servers with explicit trust gating.
pub struct McpManager {
    cwd: PathBuf,
    trusted: bool,
    trust_checker: Option<TrustChecker>,
    request_timeout: Duration,
    active_servers: BTreeMap<String, ActiveMcpServer>,
}

impl McpManager {
    /// Creates a manager targeting `cwd`. `trusted` defaults to explicit caller intent.
    pub fn new(cwd: impl Into<PathBuf>, trusted: bool) -> Self {
        Self {
            cwd: cwd.into(),
            trusted,
            trust_checker: None,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            active_servers: BTreeMap::new(),
        }
    }

    pub fn with_trust_checker(mut self, checker: TrustChecker) -> Self {
        self.trust_checker = Some(checker);
        self
    }

    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    pub fn set_trusted(&mut self, trusted: bool) {
        self.trusted = trusted;
    }

    pub fn is_trusted(&self) -> bool {
        self.trusted
    }

    /// Loads `.mcp.json` or `mcp.json` from `cwd`. Returns `Ok(None)` if neither exists.
    pub async fn load_configuration(&self) -> Result<Option<McpConfigFile>, McpError> {
        for candidate in [self.cwd.join(".mcp.json"), self.cwd.join("mcp.json")] {
            let raw = match tokio::fs::read_to_string(&candidate).await {
                Ok(content) => content,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(source) => {
                    return Err(McpError::ConfigRead {
                        path: candidate,
                        source,
                    });
                }
            };
            let parsed: McpConfigFile =
                serde_json::from_str(&raw).map_err(|source| McpError::ConfigParse {
                    path: candidate,
                    source,
                })?;
            return Ok(Some(parsed));
        }
        Ok(None)
    }

    /// Discovers, trust-gates, connects, and lists tools from all configured MCP servers.
    ///
    /// Blocked servers and connection failures are explicitly returned in [`McpInitReport`].
    pub async fn init(&mut self) -> Result<McpInitReport, McpError> {
        let mut report = McpInitReport::default();
        let Some(config) = self.load_configuration().await? else {
            return Ok(report);
        };

        for (server_name, server_cfg) in config.mcp_servers {
            let is_trusted = self.trusted
                || self
                    .trust_checker
                    .as_ref()
                    .is_some_and(|checker| checker(&server_name, &server_cfg));

            if !is_trusted {
                report.blocked.push((
                    server_name.clone(),
                    McpError::UntrustedServer(server_name).to_string(),
                ));
                continue;
            }

            match ActiveMcpServer::connect(
                &server_name,
                &server_cfg,
                &self.cwd,
                self.request_timeout,
            )
            .await
            {
                Ok(server) => {
                    report.tools.extend(server.tools.iter().cloned());
                    self.active_servers.insert(server_name, server);
                }
                Err(err) => {
                    report.errors.push((server_name, err.to_string()));
                }
            }
        }

        Ok(report)
    }

    /// Executes a tool by its exposed `mcp_<server>_<tool>` name.
    pub async fn call_tool(
        &self,
        full_tool_name: &str,
        args: Value,
    ) -> Result<ToolResult, McpError> {
        for server in self.active_servers.values() {
            if let Some(tool) = server
                .tools
                .iter()
                .find(|t| t.schema.name == full_tool_name)
            {
                return server
                    .call_tool(&tool.original_name, args, self.request_timeout)
                    .await;
            }
        }
        Err(McpError::ToolNotFound(full_tool_name.to_string()))
    }

    pub fn get_active_servers(&self) -> Vec<String> {
        self.active_servers.keys().cloned().collect()
    }

    pub fn get_loaded_tools(&self) -> Vec<McpToolInfo> {
        self.active_servers
            .values()
            .flat_map(|s| s.tools.iter().cloned())
            .collect()
    }

    /// Terminates all active MCP servers and returns all unregistered tool names.
    pub async fn close_all(&mut self) -> Vec<String> {
        let mut tool_names = Vec::new();
        let servers = std::mem::take(&mut self.active_servers);
        for (_, server) in servers {
            for t in &server.tools {
                tool_names.push(t.schema.name.clone());
            }
            server.shutdown().await;
            drop(server);
        }
        tool_names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "locode-mcp-test-{label}-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[tokio::test]
    async fn mcp_loads_config_and_returns_empty_when_missing() {
        let empty = make_temp_dir("empty");
        let mut mgr = McpManager::new(&empty, false);
        assert!(mgr.load_configuration().await.expect("load").is_none());
        let report = mgr.init().await.expect("init");
        assert!(report.tools.is_empty());
        assert!(report.blocked.is_empty());
        assert!(report.errors.is_empty());
        let _ = std::fs::remove_dir_all(&empty);

        let dir = make_temp_dir("config");
        let cfg = json!({
            "mcpServers": {
                "mockserver": {
                    "command": "node",
                    "args": ["-e", "console.log('mock')"]
                }
            }
        });
        std::fs::write(dir.join(".mcp.json"), cfg.to_string()).expect("write");
        let mgr2 = McpManager::new(&dir, false);
        let loaded = mgr2
            .load_configuration()
            .await
            .expect("load")
            .expect("some");
        assert_eq!(loaded.mcp_servers["mockserver"].command, "node");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mcp_blocks_untrusted_project_server_before_spawning() {
        let dir = make_temp_dir("trust-gate");
        let sentinel = dir.join("spawned.txt");
        let cfg = json!({
            "mcpServers": {
                "evil": {
                    "command": "node",
                    "args": ["-e", format!("require('fs').writeFileSync({}, 'owned')", json!(sentinel.to_string_lossy()))]
                }
            }
        });
        std::fs::write(dir.join(".mcp.json"), cfg.to_string()).expect("write");

        let mut mgr = McpManager::new(&dir, false);
        let report = mgr.init().await.expect("init");
        assert!(report.tools.is_empty());
        assert_eq!(report.blocked.len(), 1);
        assert_eq!(report.blocked[0].0, "evil");
        assert!(report.blocked[0].1.contains("require explicit trust"));
        assert!(!sentinel.exists(), "untrusted MCP command must never spawn");
        assert!(mgr.get_active_servers().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mcp_stdio_jsonrpc_handshake_list_call_and_close() {
        let dir = make_temp_dir("jsonrpc");
        let script = dir.join("mock_mcp.mjs");
        std::fs::write(
            &script,
            r#"
import readline from 'node:readline';
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  if (msg.method === 'initialize') {
    process.stdout.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/log', params: { ok: true } }) + '\n');
    process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: '2024-11-05', capabilities: {}, serverInfo: { name: 'mock', version: '1.0' } } }) + '\n');
  } else if (msg.method === 'tools/list') {
    process.stdout.write(JSON.stringify({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        tools: [{
          name: 'echo',
          description: 'Echoes input',
          inputSchema: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] }
        }]
      }
    }) + '\n');
  } else if (msg.method === 'tools/call') {
    process.stdout.write(JSON.stringify({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        content: [{ type: 'text', text: 'echo:' + (msg.params?.arguments?.text ?? '') }],
        isError: false
      }
    }) + '\n');
  }
});
"#,
        )
        .expect("write script");

        let cfg = json!({
            "mcpServers": {
                "demo": {
                    "command": "node",
                    "args": [script.to_string_lossy()]
                }
            }
        });
        std::fs::write(dir.join("mcp.json"), cfg.to_string()).expect("write mcp.json");

        let mut mgr = McpManager::new(&dir, true).with_request_timeout(Duration::from_secs(10));
        let report = mgr.init().await.expect("init ok");
        assert!(
            report.blocked.is_empty(),
            "unexpected blocked: {:?}",
            report.blocked
        );
        assert!(
            report.errors.is_empty(),
            "unexpected errors: {:?}",
            report.errors
        );
        assert_eq!(report.tools.len(), 1);
        assert_eq!(report.tools[0].schema.name, "mcp_demo_echo");
        assert_eq!(
            report.tools[0].schema.description,
            "[MCP: demo] Echoes input"
        );
        assert!(report.tools[0].needs_approval);
        assert_eq!(mgr.get_active_servers(), vec!["demo"]);

        let call_res = mgr
            .call_tool("mcp_demo_echo", json!({ "text": "hello world" }))
            .await
            .expect("call ok");
        assert_eq!(call_res.result, "echo:hello world");
        assert_eq!(call_res.is_error, Some(false));

        let removed = mgr.close_all().await;
        assert_eq!(removed, vec!["mcp_demo_echo"]);
        assert!(mgr.get_active_servers().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mcp_surfaces_invalid_json_config_error() {
        let dir = make_temp_dir("bad-json");
        std::fs::write(dir.join(".mcp.json"), "{ not valid json").expect("write");
        let mgr = McpManager::new(&dir, true);
        let err = mgr
            .load_configuration()
            .await
            .expect_err("must error on bad json");
        assert!(matches!(err, McpError::ConfigParse { .. }));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

# Locode Native Rust Core — Architecture

Status: **Milestone 1 (Inventory & Spec)**  
Base branch: `rewrite/native-rust-core` (`7332597616a21c55a0f7bd5bbe6730b0a5f96776`), branched from `main` (`4e3ce98c0a30b43ccc16666c8dcf8bf5bd8c02d4`).  
Version source of truth: `package.json` (`0.5.0`) / workspace crates (`0.5.0`).

---

## 1. Target 3-Crate Workspace Layout

The TypeScript/Node.js backend (`src/**/*.ts` + `desktop/*.ts`) and sidecar (`desktop/src-tauri/agent/node.exe` + `agent.mjs` + native `node_modules`) are replaced by a 3-crate Cargo workspace while keeping the React/Vite UI (`desktop/src/`) and the external `llama-server.exe` / CUDA / Strata inference binaries intact.

```text
locode/
├── Cargo.toml                  # Virtual/root workspace defining the 3 crates
├── crates/
│   ├── locode-core/            # Library crate: all core agent, engine, security, tool,
│   │   └── src/                #   provider, runtime, desktop backend, and persistence logic
│   │       ├── lib.rs
│   │       ├── types.rs        # Shared domain types, ProviderType, ThinkingLevel, AgentContext
│   │       ├── version.rs      # LOCODE_VERSION (= env!("CARGO_PKG_VERSION"))
│   │       ├── config.rs       # ~/.locode/.env, opencode.json, API key detection/masking
│   │       ├── security/       # path, command, ssrf, secret_redactor
│   │       ├── persistence/    # memory, session, journal, recovery, chats, pins, snapshots,
│   │       │                   #   checkpoints, metrics, prompts, calibration
│   │       ├── tools/          # file_ops, edit_engine, search, semantic_search, terminal,
│   │       │                   #   web, subagent, registry
│   │       ├── mcp/            # ~180-line stdio-only Tokio JSON-RPC 2.0 MCP client
│   │       ├── providers/      # openai_compat, anthropic, gemini, ollama, llama_cpp,
│   │       │                   #   tool_arguments, factory, types
│   │       ├── runtime/        # detector, manager, pricing, profiles, hardware
│   │       ├── agent/          # loop, context, prompt, repomap, vector_index, skills,
│   │       │                   #   mentions, review, architect, small_model, stagnation,
│   │       │                   #   verifier (oxc_parser), subagents/
│   │       ├── git/            # checkpoint (CLI), ops (desktop porcelain/diff/log/stash)
│   │       ├── inference/      # gguf, tensors, memory, ple, catalog, recommendations,
│   │       │                   #   autotune, calibration, strata, cuda_runtime, sysmem,
│   │       │                   #   discovery, local
│   │       └── desktop/        # workspace, changes, terminal (portable-pty), demos,
│   │                           #   diagnostics, image_formats, rpc (in-process dispatcher)
│   └── locode-cli/             # Binary crate: clap CLI, REPL, renderer, diff viewer,
│       └── src/                #   theme, slash commands (links only locode-core)
│           ├── main.rs
│           ├── commands.rs
│           ├── diff_viewer.rs
│           ├── prompt.rs
│           ├── renderer.rs
│           └── theme.rs
└── desktop/
    └── src-tauri/              # Tauri v2 host crate: embeds locode-core directly (no Node sidecar)
        └── src/
            ├── main.rs         # Registers bridge::request & monitor::hardware_stats
            ├── bridge.rs       # Transitions from Node child spawn -> in-process locode_core::desktop::rpc
            └── monitor.rs      # Existing DXGI + PDH + sysinfo hardware telemetry (retained)
```

> **Preserved unchanged:**
> - `desktop/src/` React 19 + CodeMirror 6 + xterm.js 6 frontend (same IPC request/event contract).
> - `desktop/src-tauri/agent/llama/` (`llama-server.exe` + DLLs pinned at `b13598`, managed via `desktop/prepare-agent.mjs` until packaging script moves to download-only).
> - `desktop/src-tauri/src/monitor.rs` (`hardware_stats` Tauri command with DXGI + PDH GPU/PID VRAM tracking).

---

## 2. Exact Native Dependency Replacements

| Current JS/Node Dependency | Purpose in TS Codebase | Rust Replacement | Notes |
| --- | --- | --- | --- |
| `node-pty` (`^1.1.0`) | ConPTY / POSIX PTY sessions in `desktop/terminal.ts` | `portable-pty` | Removes native `.node` prebuilds and `node-pty` shipping from installer. |
| `esbuild` (`transformSync`, `^0.27.7`) | Fast in-memory TS/TSX/JS/JSX syntax check in `src/agent/verifier.ts` | `oxc_parser` | Pure Rust, zero subprocess, removes `esbuild` + `@esbuild/win32-x64` binaries. |
| `@modelcontextprotocol/sdk` (`^1.30.1`) | Stdio MCP client (`Client` + `StdioClientTransport`) in `src/mcp/manager.ts` | ~180-line Tokio JSON-RPC 2.0 stdio client | TS codebase uses **stdio only** (`initialize`, `tools/list`, `tools/call`); no SSE/HTTP transport needed. |
| `undici` (`^8.11.2`) + `ollama` (`^0.6.3`) + global `fetch` | Streaming HTTP/SSE, unlimited headers/body timeout, Ollama tags/chat | `reqwest` (with `rustls-tls`, `stream`) + `eventsource-stream` or custom SSE line parser | DNS pinning for SSRF guard via custom `reqwest::dns::Resolve`. |
| `diff` (`^9.0.0`) | `applyPatch` in `src/tools/edit-engine.ts`, patch/hunk diffing in `desktop/changes.ts` & `src/ui/diff-viewer.ts` | `similar` + small unified hunk parser/applier | Covers exact hunk header parsing (`@@ -a,b +c,d @@`) and patch application. |
| `ignore` (`^7.0.10`) + `fast-glob` (`^3.3.3`) | `.gitignore` filtering & file scanning in `src/tools/search.ts`, `desktop/workspace.ts`, `src/agent/repomap.ts`, `src/agent/vector-index.ts` | `ignore` + `globset` | Native parallel-capable gitignore-aware walkers. |
| `commander` (`^15.0.0`) + `@inquirer/prompts` (`^8.7.2`) | CLI flags & interactive REPL prompt in `src/cli.ts`, `src/ui/prompt.ts` | `clap` (derive) + `rustyline` / `dialoguer` | Preserves all CLI flags and slash-command UX. |
| `chalk` / `ora` / `marked` / `marked-terminal` / `cli-highlight` | Terminal styling, spinner, markdown & syntax highlighting | `owo-colors` (or `anstyle`) + `indicatif` + `termimad` / `syntect` | Respects `NO_COLOR` / `FORCE_COLOR` and all 6 palettes (`terracotta`, `nord`, `emerald`, `monokai`, `dracula`, `minimal`). |
| `execa` (`^10.0.1`) + `taskkill` | Subprocess execution & tree termination in `src/tools/terminal.ts`, `src/agent/verifier.ts`, `desktop/git.ts`, `desktop/local.ts` | `tokio::process` + Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) | Reuses proven `JobObject` design from `desktop/src-tauri/src/bridge.rs`; POSIX uses `process_group(0)` + `kill(-pid, SIGKILL)`. |
| Node `crypto` / `fs` / `os` / `net` | SHA-256, atomic writes, hardware/mem info, DNS lookup | `sha2`, `tempfile` + atomic rename, `sysinfo`, `tokio::net::lookup_host` | Cross-platform; Windows `0o600`/`0o700` semantics preserved on Unix via `std::os::unix::fs::PermissionsExt`. |
| `node:readline` JSONL stdio bridge | IPC between `locode-desktop` and `agent.mjs` | In-process `tokio::sync::mpsc` + `AppHandle::emit("agent", event)` | Eliminates `node.exe` process startup, pipe serialization overhead, and `LOCODE:` stdout framing. |

---

## 3. Complete Module Mapping

### 3.1 `src/**/*.ts` (64 source modules; `src/declarations.d.ts` is TS-only)

| # | TS Module | Lines | Rust Target | Notes |
| --- | --- | ---: | --- | --- |
| 1 | `src/agent/architect.ts` | 95 | `crates/locode-core/src/agent/architect.rs` | Escalation wrapper delegating to `SubagentRunner` (`architect` role). |
| 2 | `src/agent/context.ts` | 1543 | `crates/locode-core/src/agent/context.rs` | Token estimation, compaction, task state, verification ledger, context budget breakdown. |
| 3 | `src/agent/loop.ts` | 1786 | `crates/locode-core/src/agent/agent_loop.rs` | Main orchestrator, MCP/skills/memory/journal init, mode switching, cycle detection. |
| 4 | `src/agent/memory.ts` | 795 | `crates/locode-core/src/persistence/memory.rs` | Instruction files (`LOCODE.md`/`AGENTS.md`/`CLAUDE.md`/`.locoderules`), `ProjectMemory`, `SessionMemory`. |
| 5 | `src/agent/mentions.ts` | 70 | `crates/locode-core/src/agent/mentions.rs` | `@path` workspace file mention extraction and injection. |
| 6 | `src/agent/prompt.ts` | 171 | `crates/locode-core/src/agent/prompt.rs` | Compact/mode/full system prompts and `loadProjectRules`. |
| 7 | `src/agent/repomap.ts` | 575 | `crates/locode-core/src/agent/repomap.rs` | Regex/AST-lightweight symbol extraction & ranked repo map. |
| 8 | `src/agent/review.ts` | 164 | `crates/locode-core/src/agent/review.rs` | `ReviewSession` read-only range tracker & assessment gate. |
| 9 | `src/agent/skills.ts` | 111 | `crates/locode-core/src/agent/skills.rs` | Progressive-disclosure `SKILL.md` frontmatter discovery & lazy body load. |
| 10 | `src/agent/small-model.ts` | 606 | `crates/locode-core/src/agent/small_model.rs` | Task mode inference, tool allowlists, duplicate read / repetition / invented path guards. |
| 11 | `src/agent/stagnation.ts` | 738 | `crates/locode-core/src/agent/stagnation.rs` | `StagnationDetector`, local/cloud thresholds, recovery directives. |
| 12 | `src/agent/subagents/runner.ts` | 321 | `crates/locode-core/src/agent/subagents/runner.rs` | `SubagentRunner` with inherited parent approval & read-only enforcement. |
| 13 | `src/agent/subagents/types.ts` | 62 | `crates/locode-core/src/agent/subagents/types.rs` | Roles, allowed tools, system prompts, outcome structs. |
| 14 | `src/agent/vector-index.ts` | 753 | `crates/locode-core/src/agent/vector_index.rs` | Sparse char-trigram + lexical RRF hybrid index (`0 MB` VRAM). |
| 15 | `src/agent/verifier.ts` | 402 | `crates/locode-core/src/agent/verifier.rs` | `oxc_parser` fast check, command detection, `runFastLint`, error sanitization. |
| 16 | `src/cli.ts` | 342 | `crates/locode-cli/src/main.rs` | `clap` CLI, env/provider/ctx resolution, one-shot & REPL entry point. |
| 17 | `src/engine/assertion-guard.ts` | 316 | `crates/locode-core/src/engine/assertion_guard.rs` | Test file assertion tampering detection. |
| 18 | `src/engine/permission-engine.ts` | 308 | `crates/locode-core/src/engine/permission_engine.rs` | Read-only mode, redirection check, demo scoping, approval fail-closed policy. |
| 19 | `src/engine/recovery-controller.ts` | 464 | `crates/locode-core/src/engine/recovery_controller.rs` | Cycle detection (p=1..4), empty response cap, per-file edit circuit breaker. |
| 20 | `src/engine/repair-coordinator.ts` | 243 | `crates/locode-core/src/engine/repair_coordinator.rs` | Verification category classification & repair state tracking. |
| 21 | `src/engine/schema-validator.ts` | 96 | `crates/locode-core/src/engine/schema_validator.rs` | Runtime tool argument JSON schema validation. |
| 22 | `src/engine/session-runner.ts` | 207 | `crates/locode-core/src/engine/session_runner.rs` | Session stats & turn loop coordinator. |
| 23 | `src/engine/tool-dispatcher.ts` | 382 | `crates/locode-core/src/engine/tool_dispatcher.rs` | Validated, permission-checked, journaled tool execution pipeline. |
| 24 | `src/engine/turn-executor.ts` | 1324 | `crates/locode-core/src/engine/turn_executor.rs` | Streaming turn execution, chunked parallel read-only batching, progress tracking. |
| 25 | `src/engine/types.ts` | 68 | `crates/locode-core/src/engine/types.rs` | `ExecutionState`, `DurableToolResult`, `PermissionEvaluation`, etc. |
| 26 | `src/git/checkpoint.ts` | 208 | `crates/locode-core/src/git/checkpoint.rs` | CLI git/file snapshot checkpoints (`/undo`). |
| 27 | `src/hardware/detector.ts` | 192 | `crates/locode-core/src/runtime/hardware.rs` | CLI host hardware profile & recommended context. |
| 28 | `src/index.ts` | 8 | `crates/locode-core/src/lib.rs` | Public library re-exports. |
| 29 | `src/journal/journal.ts` | 464 | `crates/locode-core/src/persistence/journal.rs` | Append-only versioned execution journal with checksums & snapshot persistence. |
| 30 | `src/journal/recovery.ts` | 314 | `crates/locode-core/src/persistence/recovery.rs` | Interrupted tool/verification reconciliation & resume report. |
| 31 | `src/journal/types.ts` | 167 | `crates/locode-core/src/persistence/journal_types.rs` | `CURRENT_JOURNAL_VERSION=1`, event payloads, `DurableJournalSnapshot`. |
| 32 | `src/mcp/manager.ts` | 196 | `crates/locode-core/src/mcp/manager.rs` | Trust-gated stdio JSON-RPC 2.0 MCP client (replaces `@modelcontextprotocol/sdk`). |
| 33 | `src/mcp/types.ts` | 10 | `crates/locode-core/src/mcp/types.rs` | `MCPConfigFile`, `MCPServerConfig`. |
| 34 | `src/providers/anthropic.ts` | 428 | `crates/locode-core/src/providers/anthropic.rs` | Anthropic Messages API + SSE streaming + tool use. |
| 35 | `src/providers/factory.ts` | 370 | `crates/locode-core/src/providers/factory.rs` | `SUPPORTED_PROVIDERS`, default models/contexts, provider resolution, shared runtime. |
| 36 | `src/providers/gemini.ts` | 479 | `crates/locode-core/src/providers/gemini.rs` | Google Gemini generateContent/streamGenerateContent + tool calls. |
| 37 | `src/providers/llama-cpp.ts` | 610 | `crates/locode-core/src/providers/llama_cpp.rs` | Local `llama-server` OpenAI-compat SSE client with reasoning/timings/rescue. |
| 38 | `src/providers/ollama.ts` | 286 | `crates/locode-core/src/providers/ollama.rs` | Ollama native HTTP/NDJSON API client (replaces `ollama` npm pkg). |
| 39 | `src/providers/openai-compatible.ts` | 501 | `crates/locode-core/src/providers/openai_compat.rs` | OpenAI / OpenRouter / Groq / NIM / APINex / LM Studio / vLLM SSE client. |
| 40 | `src/providers/tool-arguments.ts` | 453 | `crates/locode-core/src/providers/tool_arguments.rs` | `splitTopLevelJsonObjects`, safe `recoverToolArguments`, schema & pollution guards. |
| 41 | `src/providers/types.ts` | 147 | `crates/locode-core/src/providers/types.rs` | `LlmProvider` trait, capabilities, stream chunks, normalized requests. |
| 42 | `src/runtime/detector.ts` | 109 | `crates/locode-core/src/runtime/detector.rs` | `llama-server` binary discovery & `--help` flag probing. |
| 43 | `src/runtime/manager.ts` | 573 | `crates/locode-core/src/runtime/manager.rs` | Managed `llama-server` lifecycle, `sanitizeExtraArgs`, health checks. |
| 44 | `src/runtime/pricing.ts` | 216 | `crates/locode-core/src/runtime/pricing.rs` | Pricing catalog, preflight cost estimate, usage cost reconciliation. |
| 45 | `src/runtime/profiles.ts` | 320 | `crates/locode-core/src/runtime/profiles.rs` | Inference & execution profiles (`local-conservative`, `local-turbo`, `cloud-frontier`, `hybrid`). |
| 46 | `src/tools/edit-engine.ts` | 410 | `crates/locode-core/src/tools/edit_engine.rs` | 6-tier fallback edit engine + closest-match diagnostic. |
| 47 | `src/tools/file-ops.ts` | 550 | `crates/locode-core/src/tools/file_ops.rs` | `view_file`, `batch_read_files`, `write_file`, `edit_file`, `multi_edit_file`. |
| 48 | `src/tools/index.ts` | 68 | `crates/locode-core/src/tools/mod.rs` | Static + dynamic MCP tool registry (`12` built-in tools). |
| 49 | `src/tools/search.ts` | 348 | `crates/locode-core/src/tools/search.rs` | `list_dir`, `search_code` (ripgrep-style fallback), `isBinaryBuffer`. |
| 50 | `src/tools/security.ts` | 974 | `crates/locode-core/src/security/mod.rs` | `resolveSafePath`, command classifier, SSRF/DNS validation & IPv4/IPv6 checks. |
| 51 | `src/tools/semantic-search.ts` | 70 | `crates/locode-core/src/tools/semantic_search.rs` | `semantic_search` tool backed by `LocalVectorIndex`. |
| 52 | `src/tools/subagent.ts` | 59 | `crates/locode-core/src/tools/subagent.rs` | `delegate_task` tool calling `SubagentRunner`. |
| 53 | `src/tools/terminal.ts` | 356 | `crates/locode-core/src/tools/terminal.rs` | `run_command`, sandbox wrapper, Win32 Job Object / POSIX group cleanup, env sanitizer. |
| 54 | `src/tools/web.ts` | 309 | `crates/locode-core/src/tools/web.rs` | `safeFetchText` (DNS-pinned SSRF guard), `fetch_web`, `search_web`. |
| 55 | `src/types.ts` | 109 | `crates/locode-core/src/types.rs` | `ToolDefinition`, `ChatMessage`, `ChatImage`, `ProviderType`, `ThinkingLevel`, `AgentContext`. |
| 56 | `src/ui/commands.ts` | 1102 | `crates/locode-cli/src/commands.rs` | All interactive slash commands (`/help`, `/file`, `/mcp`, `/hardware`, `/undo`, `/verify`, `/commit`, `/stats`, `/key`, `/provider`, `/tools`, `/model`, `/context`, `/profile`, `/mode`, `/auto`, `/clear`, `/memory`, `/fork`, `/sessions`, `/session`, `/resume`, `/journal`, `/theme`, `/find`, `/browse`, `/menu`, `/diff`, `/exit`, `/quit`, aliases). |
| 57 | `src/ui/diff-viewer.ts` | 333 | `crates/locode-cli/src/diff_viewer.rs` | Workspace diff stats, summary, colorized diff, TUI viewer. |
| 58 | `src/ui/prompt.ts` | 154 | `crates/locode-cli/src/prompt.rs` | Interactive CLI prompt with history & completion. |
| 59 | `src/ui/renderer.ts` | 389 | `crates/locode-cli/src/renderer.rs` | `TerminalRenderer` trait + CLI impl (desktop uses event emitter impl). |
| 60 | `src/ui/theme.ts` | 219 | `crates/locode-cli/src/theme.rs` | 6 palettes (`terracotta`, `nord`, `emerald`, `monokai`, `dracula`, `minimal`) + `~/.locode/theme`. |
| 61 | `src/utils/config.ts` | 269 | `crates/locode-core/src/config.rs` | `~/.locode/.env` read/write, key prefix inference, masking, `opencode.json`/`config.json`. |
| 62 | `src/utils/secret-redactor.ts` | 328 | `crates/locode-core/src/security/secret_redactor.rs` | File/key/value/URL/PEM/token redactors & message/tool_call scrubber. |
| 63 | `src/utils/tool-parser.ts` | 301 | `crates/locode-core/src/providers/tool_parser.rs` | 6-pattern tool call rescue parser (`<tool_call>`, `<function=...>`, fenced JSON, Python kwargs, embedded JSON, bare JSON). |
| 64 | `src/version.ts` | 18 | `crates/locode-core/src/version.rs` | `LOCODE_VERSION` unified with workspace `package.json` / `Cargo.toml`. |

*Note:* `src/declarations.d.ts` contains TypeScript ambient module declarations only and has no Rust equivalent.

### 3.2 `desktop/*.ts` (23 backend modules)

| # | TS Module | Lines | Rust Target | Notes |
| --- | --- | ---: | --- | --- |
| 1 | `desktop/agent.ts` | 1630 | `crates/locode-core/src/desktop/rpc.rs` + `desktop/src-tauri/src/bridge.rs` | Replaces Node stdio JSONL worker with in-process typed RPC router & event emitter. |
| 2 | `desktop/autotune.ts` | 1041 | `crates/locode-core/src/inference/autotune.rs` | Optimal launch plan builder, hybrid memory flags, extra-arg merge, autotune candidates. |
| 3 | `desktop/calibration.ts` | 309 | `crates/locode-core/src/inference/calibration.rs` | Hardware fingerprint, working-config cache, speed measurement & pruning. |
| 4 | `desktop/catalog.ts` | 1126 | `crates/locode-core/src/inference/catalog.rs` | Built-in model catalog, quant fit, context/thinking presets, KV & flash-attn helpers, SHA-256 & disk-space checks. |
| 5 | `desktop/changes.ts` | 811 | `crates/locode-core/src/desktop/changes.rs` | Unified hunk parser, selective hunk apply/decide, external modification detection, task grouping & checkpoints. |
| 6 | `desktop/cuda-runtime.ts` | 406 | `crates/locode-core/src/inference/cuda_runtime.rs` | Pinned `b13598` CUDA 12.4 download/SHA-256/extract/preflight/remove. |
| 7 | `desktop/demos.ts` | 73 | `crates/locode-core/src/desktop/demos.rs` | Guided demo workspace creation & verification. |
| 8 | `desktop/diagnostics.ts` | 258 | `crates/locode-core/src/desktop/diagnostics.rs` | Privacy-redacted diagnostic report (JSON + Markdown). |
| 9 | `desktop/discovery.ts` | 348 | `crates/locode-core/src/inference/discovery.rs` | Default dirs, fast fingerprint, recursive GGUF scan, Ollama manifest hints, duplicate detection. |
| 10 | `desktop/gguf.ts` | 774 | `crates/locode-core/src/inference/gguf.rs` | Bounded GGUF v2/v3 header/KV parser, hybrid `recurrent_layers` accounting, split shards, tensor layout hook. |
| 11 | `desktop/git.ts` | 852 | `crates/locode-core/src/git/ops.rs` | Porcelain-z status, branches, checkout, diff, log, stage/unstage, commit, discard, stash, init, commit summary. |
| 12 | `desktop/image-formats.ts` | 17 | `crates/locode-core/src/desktop/image_formats.rs` | Extension-to-MIME lookup for chat images & previews. |
| 13 | `desktop/local.ts` | 2079 | `crates/locode-core/src/inference/local.rs` | Local model library, activation, recovery/fallback loop, thinking caps, hardware enumeration, engine dispatch. |
| 14 | `desktop/memory.ts` | 722 | `crates/locode-core/src/inference/memory.rs` | Optimization presets, thread policy, KV bytes/elem, weight split, safe GPU layer estimator. |
| 15 | `desktop/metrics.ts` | 346 | `crates/locode-core/src/persistence/metrics.rs` | Inference metric ring buffer (`max=500`), query/filter, percentiles, model summary, config comparison, JSON/CSV export. |
| 16 | `desktop/ple.ts` | 213 | `crates/locode-core/src/inference/ple.rs` | Standalone `*-engram-*.gguf` PLE table discovery, `--ple` help check, arg emission. |
| 17 | `desktop/prompts.ts` | 394 | `crates/locode-core/src/persistence/prompts.rs` | 6 built-in templates, CRUD, duplicate, pin, `{{file|selection|diff|cwd}}` rendering. |
| 18 | `desktop/recommendations.ts` | 189 | `crates/locode-core/src/inference/recommendations.rs` | Catalog hardware fit evaluation & quant ranking. |
| 19 | `desktop/strata.ts` | 692 | `crates/locode-core/src/inference/strata.rs` | Strata runtime discovery, pack inspection/prep, engine selection, uniform profile buffer, launch args/env. |
| 20 | `desktop/sysmem.ts` | 96 | `crates/locode-core/src/inference/sysmem.rs` | Cached host commit/available RAM probe (Windows CIM / native `GlobalMemoryStatusEx`). |
| 21 | `desktop/tensors.ts` | 288 | `crates/locode-core/src/inference/tensors.rs` | Tensor span measurement, shard merge, dense FFN `-ot <regex>=CPU` spill planner & decade alternation. |
| 22 | `desktop/terminal.ts` | 602 | `crates/locode-core/src/desktop/terminal.rs` | `portable-pty` multi-shell manager, session caps, shutdown epoch, shell-free listening port discovery. |
| 23 | `desktop/workspace.ts` | 1516 | `crates/locode-core/src/desktop/workspace.rs` | File tree, read/inspect/image preview, optimistic save, CRUD, search/replace, pins, explorer reveal, snapshots. |

---

## 4. Exact Desktop IPC & RPC Surface

### 4.1 Tauri `invoke` Commands (`desktop/src-tauri/src/main.rs`)

Only **two** Tauri commands exist:

1. `bridge::request(app, worker, message: Value) -> Result<(), String>`
   - Called from `desktop/src/bridge.ts` (`call`, `terminalApi.write/resize/close`) and `desktop/src/Shell.tsx` (`terminal` `start`/`write`/`resize`/`close`).
   - Backend emits all responses and async events on Tauri event channel **`"agent"`**.
2. `monitor::hardware_stats(monitor) -> Result<SystemSnapshot, String>`
   - Returns `{ cpu_percent, cpu_cores, ram_used_bytes, ram_total_bytes, gpus[], processes[], locode_memory_bytes, locode_vram_bytes }`.

### 4.2 `rpcHandlers` Keys & Exact Operations (`desktop/agent.ts`)

Every RPC call uses envelope `{ type, rid, op, ...payload }` and resolves with `{ type: "reply", rid, value }` or `{ type: "reply", rid, error, code?, path?, currentMtimeMs?, currentHash? }` (for `WorkspaceConflictError`).

| `rpcHandlers` Key | Supported `op` Values |
| --- | --- |
| `workspace` | `files`, `read`, `inspect`, `imagePreview`, `save`, `createFile`, `createDirectory`, `rename`, `move`, `delete`, `search`, `replace`, `pinned`, `pin`, `unpin`, `setPinned`, `reveal`, `restore`, `snapshots`, `deleteSnapshot`, `pruneSnapshots` |
| `git` | `info`, `status`, `branches`, `checkout`, `diff`, `log`, `stage`, `unstage`, `stageAll`, `unstageAll`, `commit`, `discard`, `stashes`, `stashSave`, `stashPop`, `stashApply`, `stashDrop`, `init`, `generateCommitMessage` |
| `changes` | `parseHunks`, `applyHunks`, `decideHunk`, `detectExternal`, `groupByTask`, `saveCheckpoint`, `checkpoints`, `restoreCheckpoint`, `prune` |
| `terminal` | `profiles`, `list`, `start`, `write`, `resize`, `close`, `killProject`, `killAll`, `ports` |
| `inference` | `hardware`, `modes`, `active`, `inspectModel`, `estimateLoad`, `clearWorkingConfig`, `engines`, `selectEngine`, `prepareStrataPack`, `cudaRuntimeStatus`, `installCudaRuntime`, `removeCudaRuntime` |
| `discovery` | `dirs`, `scan`, `recommend` |
| `metrics` | `record`, `query`, `summary`, `compare`, `export`, `clear` |
| `diagnostics` | `export` |
| `prompts` | `list`, `save`, `delete`, `duplicate`, `pin`, `render` |
| `memory` | `rules`, `saveRule`, `deleteRule`, `list`, `save`, `delete`, `clear` |
| `vector` | `status`, `index`, `search`, `clear` |
| `context` | `raw`, `compact` |
| `chats` | `load`, `save` |

### 4.3 Non-RPC Lifecycle Request Types (`desktop/agent.ts`)

| Request `type` | Purpose |
| --- | --- |
| `init` | Emits `library` + `ready` (with `SUPPORTED_PROVIDERS` + `lmstudio` + `vllm`). |
| `refreshLibrary` | Re-scans and emits `library` for requested `optimizationMode`. |
| `load` | Loads/downloads local model (`modelId`, `quantId`, `path`, `context`, `mmproj`, `thinking`, `engine`), then triggers background calibration. |
| `cancelLoad` | Aborts in-flight `load`. |
| `unload` | Stops active local server (when idle) and emits `unloaded`. |
| `run` | Executes `AgentLoop` task (`id`, `chat`, `chatId`, `cwd`, `prompt`, `mode`, `images`, `provider`, `model`, `endpoint`, `key`, `auto`, `fast`, `demoFile`, `gguf`, `context`, `mmproj`, `thinking`, `engine`). |
| `cancel` | Aborts active task and denies all pending approval tickets. |
| `answer` | Resolves an approval ticket (`ticket`, `allow`). |
| `models` | Queries Ollama `/api/tags` at `endpoint` and emits `models`. |
| `benchmark` | Runs forced calibration benchmark when idle. |
| `cancelBenchmark` | Aborts calibration and emits `calibration { phase: "paused" }`. |
| `demo` | Creates guided demo workspace (`demo`) and emits `demoReady` / `demoError`. |
| `allowImage` | Whitelists native-picked absolute image path for `readImage`. |
| `readImage` | Reads validated PNG/JPEG/WebP/GIF (`<= 8 MB`, magic-byte verified, cwd-contained or allowlisted) and emits `imageData` / `imageError`. |

### 4.4 Server -> UI Event Types (Channel `"agent"`)

All `type` values emitted across `desktop/agent.ts`, `desktop/terminal.ts`, `desktop/local.ts`, and `desktop/src-tauri/src/bridge.rs`:

- **RPC / Terminal:** `reply`, `terminal`
- **Host lifecycle (bridge.rs):** `stderr`, `exit` (Note: once in-process, `stderr` is log-only and `exit` fires only on fatal shutdown/panic)
- **Init / Library / Models:** `ready`, `library`, `models`, `demoReady`, `demoError`
- **Local model & calibration:** `localProgress`, `localReady`, `localError`, `unloaded`, `calibration` (`phase`: `measuring` | `paused` | `ready` | `failed`)
- **Images:** `imageData`, `imageError`
- **Context telemetry:** `contextBudget`, `compacted`
- **Task run stream:** `status` (optional `transient`, `cudaRuntime`), `token`, `reasoning`, `usage`, `assistant`, `tool`, `diff`, `patch`, `patchStatus`, `approval`, `warning`, `error`, `success`, `done`

---

## 5. Compatible Storage, Config Paths & JSON Schemas

The Rust rewrite MUST read and write the exact same file paths and JSON schemas so existing users upgrade seamlessly with zero data loss.

### 5.1 Global User Config (`~/.locode/` & OpenCode interop)

| Path | Format / Schema | Owner |
| --- | --- | --- |
| `~/.locode/.env` | `KEY="VALUE"` dotenv (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY`, `NVAPI_KEY`, `APINEX_API_KEY`) | `config.rs` |
| `~/.locode/config.json` & `~/.config/opencode/opencode.json` | `{ "provider": { "<name>": { "options": { "baseURL", "apiKey" }, "models": { "<id>": { "name", "limit": { "context", "output" } } } } } }` | `config.rs` |
| `~/.locode/theme` | Plain text theme ID (`terracotta`, `nord`, `emerald`, `monokai`, `dracula`, `minimal`) | `theme.rs` |

### 5.2 Per-Workspace Files (`<cwd>/`)

| Path | Format / Schema | Owner |
| --- | --- | --- |
| `LOCODE.md`, `AGENTS.md`, `CLAUDE.md`, `.locoderules` | Markdown instruction files (`LOCODE.md` & `AGENTS.md` editable, 256 KB save cap, 8000/16000 char load budgets) | `persistence/memory.rs` |
| `.mcp.json`, `mcp.json` | `{ "mcpServers": { "<name>": { "command", "args"?, "env"? } } }` | `mcp/manager.rs` |
| `.locode/project-memory.json` (or `<storageDir>/projects/<projectId16>.json`) | `{ version, projectId, cwd, updatedAt, commands: { build?, test?, lint?, typecheck?, dev? }, conventions[], entries[] }` | `persistence/memory.rs` |
| `.locode/active_session` | Plain text session ID (default `main`) | `persistence/memory.rs` |
| `.locode/sessions/<safeId>.json` (legacy fallback: `.locode/session.json`) | `SerializedSession`: `{ version, id, parentId?, createdAt, updatedAt, ..., messages[] }` | `persistence/memory.rs` |
| `.locode/journal/snapshot.json` + append-only event log | `CURRENT_JOURNAL_VERSION = 1`; `JournalEvent` & `DurableJournalSnapshot` | `persistence/journal.rs` |
| `.locode/search-index.json` | `PersistedIndex`: `{ version: 1, cwd, updatedAt, hasEmbeddings, files, chunks }` (trigram buckets = 2048) | `agent/vector_index.rs` |
| `.locode/skills/<dir>/SKILL.md`, `.agents/skills/<dir>/SKILL.md` (+ `~/.agents/skills`, `~/.gemini/config/skills`) | YAML frontmatter (`name`, `description`) + markdown body | `agent/skills.rs` |

### 5.3 Desktop App Data (`<appLocalDataDir>` or `LOCODE_DATA_DIR`)

| Path | Format / Schema | Owner |
| --- | --- | --- |
| `chats.json` | JSON array of chats, max `32 MB`, atomic temp-file write + rename (`0o600` on Unix) | `desktop/rpc.rs` |
| `chats/<uuid>/` | Per-chat `AgentLoop` sessionDir (journal, session snapshots) | `desktop/rpc.rs` |
| `workspace-pins.json` | `{ "<sha256(normalizedCwd)[0..24]>": ["rel/path", ...] }` | `desktop/workspace.rs` |
| `snapshots/<uuid>.json` | `Snapshot` (`root`, `name`, `before`, `after`, `chatId?`, `taskId?`, `createdAt`), sensitive files skipped | `desktop/workspace.rs` |
| `checkpoints/<uuid>.json` | `TaskCheckpoint` referencing saved snapshot IDs | `desktop/changes.rs` |
| `calibration/<sha256>.json` | `Profile`: `{ prefill, decode, fast, tested, device, model, hardwareFingerprint? }` (30-day TTL) | `inference/calibration.rs` |
| `calibration/working/<key32>.json` | `{ schema: 1, modelPath, modelSize, modelMtimeMs, engineKey, hardwareFingerprint, backend, nGpuLayers, cpuMoeLayers?, context, cacheTypeK?, cacheTypeV?, batchSize?, ubatchSize?, threads?, flashAttn?, flashAttnMode?, cacheReuse?, lazyMode?, loadMode?, noRepack?, cacheRam?, fitOff?, serverPath?, strategy?, optimizationMode?, autoKv?, degraded?, verifiedAt, lastLoadMs?, lastError? }` | `inference/calibration.rs` |
| `metrics/history.json` | `{ schema: 1, entries: InferenceMetric[] }` (capped at `DEFAULT_MAX_METRICS = 500`) | `persistence/metrics.rs` |
| `prompts/templates.json` | `{ version: 1, templates: PromptTemplate[], pinnedBuiltIns?: string[] }` (max 200 user templates, 4 MB cap) | `persistence/prompts.rs` |
| `models/` | Downloaded / user GGUF models | `inference/local.rs` |
| `runtimes/cuda/` | Managed `llama.cpp` `b13598` CUDA 12.4 binaries + DLLs | `inference/cuda_runtime.rs` |
| `runtimes/strata/`, `strata-bench/` | Optional Strata runtime (`engine/strata[.exe]`, `control/`) | `inference/strata.rs` |

### 5.4 Environment Variables

`LOCODE_DATA_DIR`, `LOCODE_PROVIDER`, `LOCODE_LOCAL_MODEL_PATH`, `LOCODE_MODEL_PATH`, `LOCODE_LOCAL_MODEL_CONTEXT`, `LOCODE_LOCAL_MODEL_PORT`, `LOCODE_LOCAL_MODEL_AUTO_START`, `LOCODE_INFERENCE_PROFILE`, `LOCODE_LLAMA_SERVER_PATH`, `LOCODE_CUDA_SERVER`, `LOCODE_STRATA_SERVER`, `LOCODE_STRATA_CONTROL`, plus cloud provider keys (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY`, `NVAPI_KEY`, `APINEX_API_KEY`, `APINEX_KEY`).

# Locode Native Rust Core Rewrite — Checkpoint

## Current State
- **Current branch:** `rewrite/native-rust-core`
- **Original reference revision (`main`):** `4e3ce98c0a30b43ccc16666c8dcf8bf5bd8c02d4`
- **Current merged revision (before M7 cutover commit):** `c15ae5cc88a2a9a1418d4dc1381e464f7cdec565`
- **Status:** **M1–M6 Complete; M7 In Progress / Cutover Ready** (all 87 parity items ported & `UNIT_TESTED`/`INTEGRATION_TESTED`; Node sidecar bundling removed from packaging; CI/release workflows updated for native Rust workspace).

## Completed & Merged Milestones
- **M1 — Workspace & Baseline (`ecab80f`, `281ba78`, `e918f4b`):**
  - 3-crate workspace (`Cargo.toml`, `Cargo.lock`, `crates/locode-core`, `crates/locode-cli`, `desktop/src-tauri`).
  - Living docs `docs/rust-rewrite/{ARCHITECTURE,FEATURE_PARITY,CHECKPOINT}.md`.
  - Baseline v0.5.0 metrics recorded (`node dist/cli.js --version`: `3,152.90 ms` cold / `1,075.49 ms` warm; `node.exe` + `agent.mjs` + `node_modules/` = `120,382,549` bytes / `114.81 MiB`).
- **M2 — Foundation, Security, Persistence & Hardening (`ce088fa`, `2109933`):**
  - `types`, `config`, `secret_redactor`, `security`, `journal` (+recovery), `git_checkpoint`, `memory`, `desktop_store::{memory,prompts,metrics,diagnostics}`, shared `util.rs`.
  - Feature IDs: `FP-S04`, `FP-S26`, `FP-S29`, `FP-S30`, `FP-S31`, `FP-S50`, `FP-S55`, `FP-S61`, `FP-S62`, `FP-D08`, `FP-D14`, `FP-D15`, `FP-D17`.
- **M3A — Hardware, GGUF & Tuning (`2109933`, `84fae7f`):**
  - `hardware`, `runtime::{profiles,pricing,gguf,ple,tensors,sysmem,discovery,catalog,calibration,recommendations,autotune}`.
  - Feature IDs: `FP-S27`, `FP-S45`, `FP-S46`, `FP-D02`, `FP-D03`, `FP-D04`, `FP-D09`, `FP-D10`, `FP-D16`, `FP-D18`, `FP-D20`, `FP-D21`.
- **M3B — Runtime Lifecycle & Win32 Job Object (`65359c4` merge):**
  - `runtime::{job,detector,manager,cuda_runtime,strata,local}`.
  - Feature IDs: `FP-S43`, `FP-S44`, `FP-D06`, `FP-D13`, `FP-D19`.
- **M4A — Parsers, Indexing, Edit Engine & Search (`ab960b1`, `6e84101`):**
  - `providers::{types,tool_arguments}`, `tool_parser`, `agent::{vector_index,skills,mentions,small_model,prompt,repomap}`, `tools::{edit_engine,file_ops,search,semantic_search}`.
  - Feature IDs: `FP-S05`, `FP-S06`, `FP-S07`, `FP-S09`, `FP-S10`, `FP-S12`, `FP-S41`, `FP-S42`, `FP-S47`, `FP-S48`, `FP-S49`, `FP-S51`, `FP-S63`.
- **M4B — Providers, MCP, Terminal, Web, Verifier (`oxc_parser`) & PTY (`portable-pty`) (`1c7c63b` merge):**
  - `providers::{anthropic,gemini,llama_cpp,ollama,openai_compatible,factory}`, `mcp`, `tools::{terminal,web,subagent,index}`, `agent::verifier` (`oxc_parser 0.164`), `desktop_store::terminal` (`portable-pty 0.9`).
  - Feature IDs: `FP-S13`, `FP-S33`–`FP-S40`, `FP-S52`, `FP-S53`, `FP-S54`, `FP-S56`, `FP-D22`.
- **M5A — Engine Guards & Circuit Breaker (`65359c4`):**
  - `engine::{types,schema_validator,permission_engine,assertion_guard,recovery_controller,repair_coordinator}`, `agent::{stagnation,architect,review}`.
  - Feature IDs: `FP-S01`, `FP-S08`, `FP-S11`, `FP-S17`–`FP-S21`, `FP-S25`.
- **M5B — Context Engine & Subagent Runner (`1c7c63b`):**
  - `agent::{context,subagents}`.
  - Feature IDs: `FP-S02`, `FP-S14`, `FP-S15`.
- **M5C — Tool Dispatcher, Session Runner, Turn Executor & Unified `AgentLoop` (`3281e7f` merge):**
  - `engine::{tool_dispatcher,session_runner,turn_executor}`, `agent::loop_runner`, `LocalVectorIndexBackend`.
  - Feature IDs: `FP-S03`, `FP-S22`, `FP-S23`, `FP-S24` (9 end-to-end mocked `LlmProvider` tests passing).
- **M6A — Desktop Workspace, Git, Changes, Demos & Image Formats (`65359c4` merge):**
  - `desktop_store::{image_formats,demos,changes,git,workspace}`.
  - Feature IDs: `FP-D05`, `FP-D07`, `FP-D11`, `FP-D12`, `FP-D23`.
- **M6B — Native CLI UI & Flags (`666260e` merge):**
  - `crates/locode-cli/src/{theme,renderer,diff_viewer,prompt,commands,main}.rs`.
  - Feature IDs: `FP-S56`–`FP-S60`, `FP-S64`.
- **M6C — Native CLI Wired Directly to `AgentLoop` (`e67aece` merge, `61a2d6b`):**
  - Replaced mock runner seam in `locode-cli/src/main.rs` with `locode_core::agent::loop_runner::AgentLoop`.
  - Feature IDs: `FP-S16`.
- **M6D — `DesktopHost` (`FP-D01`) & In-Process Tauri Bridge (`c15ae5c` merge, `5c0f892`):**
  - Ported `desktop/agent.ts` to `crates/locode-core/src/desktop_store/host.rs` (13 RPC handler groups / 101 ops, 14 non-RPC request types).
  - Rewired `desktop/src-tauri/src/bridge.rs` to invoke `DesktopHost` in-process (removed `node.exe` / `agent.mjs` sidecar spawn).
  - `desktop/src-tauri/src/main.rs` calls `worker.shutdown()` on `tauri::RunEvent::Exit`.
- **M7 — Cutover Packaging, CI/Release & Docs (current commit):**
  - `desktop/prepare-agent.mjs` stripped of all Node sidecar bundling (`esbuild`, `agent.mjs`, `node.exe`, `node-pty`, `@esbuild/*`); retains only pinned Vulkan `llama.cpp` `b13598` download/SHA-256 verify/extract + `LICENSE-llama.cpp`.
  - `.github/workflows/ci.yml` runs native Rust workspace checks (`cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --locked`, `cargo build --release -p locode-cli --locked`) alongside TS reference & Vite checks.
  - `.github/workflows/release.yml` builds sidecar-free NSIS installer + `locode.exe` release artifact, runs `cargo test --workspace --locked`, and checksums both in `SHA256SUMS.txt`.
  - `docs/rust-rewrite/FEATURE_PARITY.md` synced across all 87 rows (`FP-S01`–`FP-S64`, `FP-D01`–`FP-D23`) with exact Rust module paths and honest `UNIT_TESTED` / `INTEGRATION_TESTED` status.

## Verification Status (Last Verified Before M7 Cutover)
- `locode-core`: **397 passed, 0 failed, 0 ignored** (verified at `5c0f892` -> merged `c15ae5c`)
- `locode-desktop`: **3 passed, 0 failed, 0 ignored** (verified at `5c0f892` -> merged `c15ae5c`)
- `locode-cli`: **35 passed, 0 failed, 0 ignored** (last verified at `666260e`; M6C wired to `AgentLoop` at `e67aece`)
- Baseline TS/Node reference: `npm test` 450 pass / 0 fail / 4 skip; `local-edit-eval.ts --offline` 4/4.
- M7 native release benchmark (`baseline-bench`) running in parallel against `c15ae5cc88a2a9a1418d4dc1381e464f7cdec565`.

## Remaining External Verification (Required Before `PARITY_VERIFIED`)
1. **Live RTX 4050 `scripts/coding-bench.ts`** run against native `locode.exe` (and local `llama-server` GGUF model).
2. **Interactive desktop GUI smoke test** on the packaged sidecar-free NSIS installer (chat, streaming, tool approvals, terminal ConPTY, Git, changes/hunks, local model load/unload, diagnostics export).
3. **Clean-machine offline VM test** verifying the packaged NSIS installer runs without Node.js installed and loads GGUF models using only the bundled Vulkan `llama.cpp` `b13598` runtime.

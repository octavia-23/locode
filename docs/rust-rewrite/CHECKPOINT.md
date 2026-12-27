# Locode Native Rust Core Rewrite — Checkpoint

## Current State
- **Current branch:** `rewrite/native-rust-core` → merging into `main`
- **Original reference revision (`main`):** `4e3ce98c0a30b43ccc16666c8dcf8bf5bd8c02d4`
- **Last verified cutover revision:** `1fc4972` (preceded by `a59ddd0`, `d157cfe`, `43691b4`, `53eb00e`, `b36d65b`)
- **Status:** **M1–M7 Complete & Verified — Merged locally into `main` (push/public release held pending manual GUI & clean offline VM checks)**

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
- **M7 — Cutover Packaging, CI/Release & Docs (`b36d65b` + final polish commit):**
  - `desktop/prepare-agent.mjs` stripped of all Node sidecar bundling (`esbuild`, `agent.mjs`, `node.exe`, `node-pty`, `@esbuild/*`); retains only pinned Vulkan `llama.cpp` `b13598` download/SHA-256 verify/extract + `LICENSE-llama.cpp`, and auto-cleans stale pre-cutover `node.exe`, `node`, `agent.mjs`, and `node_modules` inside `desktop/src-tauri/agent/` (leaving `llama/` untouched).
  - `.github/workflows/ci.yml` runs native Rust workspace checks (`cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --locked`, `cargo build --release -p locode-cli --locked`) alongside TS reference & Vite checks.
  - `.github/workflows/release.yml` builds sidecar-free NSIS installer + `locode.exe` release artifact, runs `cargo test --workspace --locked`, and checksums both in `SHA256SUMS.txt`.
  - `docs/rust-rewrite/FEATURE_PARITY.md` synced across all 87 rows (`FP-S01`–`FP-S64`, `FP-D01`–`FP-D23`) with exact Rust module paths and honest `UNIT_TESTED` / `INTEGRATION_TESTED` status.
  - `docs/BENCHMARKS.md` updated with native Rust vs. v0.5.0 TS/Node comparison tables and caveats.

## Verification Status (Verified at `b36d65bf2b2b50b30b5cd0024cb50681b6bf8e6b`)
- **Workspace checks & tests:**
  - `cargo fmt --all -- --check` — exit `0` (`1,071 ms`, clean)
  - `cargo check --workspace --all-targets` — exit `0` (`693 ms`, clean `dev` profile)
  - `cargo clippy --workspace --all-targets -- -D warnings` — exit `0` (`682 ms`, 0 warnings)
  - `cargo test --workspace --locked` — exit `0` (`13,564 ms`, **436/436 passed**, 0 failed, 0 ignored: `locode-cli` **36**, `locode-core` **397**, `locode-desktop` **3**, doc-tests **0**)
- **Frontend & release builds:**
  - `npm --prefix desktop run build` — exit `0` (`12,330 ms`, Vite `7.89s`, chunk-size warning only)
  - `cargo build --release -p locode-cli --locked` — exit `0` (`354 ms` cached rebuild; clean build on `c15ae5c` `1m 55s`) -> `target\release\locode.exe` **`13,146,112` B (12.54 MiB / 13.15 MB)**
  - `cargo build --release -p locode-desktop --locked` — exit `0` (`86,851 ms` with `$env:RC` pointing to Windows Kits `10.0.26100.0\x64\rc.exe`) -> `target\release\locode-desktop.exe` **`23,499,776` B (22.41 MiB / 23.50 MB)**
  - *Windows build note:* Default non-VS PowerShell lacked `rc.exe` on `PATH` (`tauri-winres` exit `101`); setting `$env:RC` or adding `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64` to `PATH` resolves it cleanly.
- **Native vs. v0.5.0 TS/Node benchmark highlights:**
  - Desktop payload (excl. `llama/`): `124.88 MiB` -> **`22.41 MiB`** (**`-102.47 MiB` / `-82.1%`**; `114.81 MiB` Node sidecar eliminated; `llama/` unchanged at `61.86 MiB`, 33 files).
  - CLI `--version` startup: Cold* median `3,152.90 ms` -> **`8.48 ms`** (**`~372×` faster**; run 1 `808.62 ms`, run 2 `8.48 ms`, run 3 `8.21 ms`); Warm median `1,075.49 ms` -> **`8.39 ms`** (**`~128×` faster**).
  - CLI `--help` 1-shot memory: Node RSS `107.44 MiB` vs. native Win32 `PeakWorkingSetSize` **`5.49 MiB`** (`PeakPagefile` `1.02 MiB`, **`~19.6×` lower**; different measurement methodology, not WebView2 desktop idle RSS).
- **Sidecar audit & stale artifact warning:**
  - `git grep -nE "agent\.mjs|node\.exe|node-pty|esbuild" -- crates/ desktop/src-tauri/src/ desktop/prepare-agent.mjs` -> **0 runtime sidecar references** (3 doc comments, 2 `terminal.rs` unit-test `tasklist` strings, 1 `monitor.rs:280` dev-process classifier).
  - **Warning:** Pre-cutover untracked/gitignored artifacts (`node.exe` `95.46 MiB`, `agent.mjs` `5.74 MiB`, `node_modules/` `13.61 MiB` / 57 files) were still present on disk under `desktop/src-tauri/agent/` during `#88` audit. They are now auto-cleaned by `desktop/prepare-agent.mjs` (`rm` with `{ recursive: true, force: true }`, leaving `llama/` untouched) before `tauri build` bundles `agent/`.
- **Baseline TS/Node reference:** `npm test` 450 pass / 0 fail / 4 skip; `local-edit-eval.ts --offline` 4/4.

## Final Cutover Verification (`a59ddd0` / `1fc4972`)
- `cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings` — exit `0`
- `cargo test --workspace --locked` — **442/442 passed, 0 failed** (`locode-core`: **403**, `locode-cli`: **36**, `locode-desktop`: **3**)
- `verify_all.mjs` — **36/36 passed**; `verify_deep.mjs` — **10/10 passed**; `test_engine_migration.ts` — **6/6 passed**
- Live Qwen4-35B-A3B-GSQ-RCO (`IQ3_XXS`) 5-task coding bench — **5/5 hidden grader, 5/5 self-tests** (`1,192.2 s`); live High-reasoning check — **19.62 tok/s** (`41.1` prompt tok/s) on optimal flags
- Release artifacts: `locode.exe` (`12.65 MiB`), `locode-desktop.exe` (`23.56 MiB`), `Locode_0.5.0_x64-setup.exe` (`22.01 MiB`, `-54.9%` vs v0.4.0); `desktop/src-tauri/agent/` contains only `llama/`
- Legacy `src/` and `desktop/*.ts` retained for one release as reference.

## Remaining External Verification (Required Before Public Release)
1. **Interactive desktop GUI walkthrough** on the packaged sidecar-free build (chat, streaming, tool approvals, terminal ConPTY, Git, changes/hunks, local model load/unload, diagnostics export).
2. **Clean-machine offline VM test** verifying the packaged NSIS installer installs/upgrades/uninstalls without Node.js installed and loads GGUF models using only the bundled Vulkan `llama.cpp` `b13598` runtime.
3. **Live cloud provider API checks** (automated suite covers loopback SSE mocks).

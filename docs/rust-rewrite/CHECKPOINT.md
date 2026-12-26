# Locode Native Rust Core Rewrite — Checkpoint

## Current State
- **Current branch:** `rewrite/native-rust-core`
- **Original reference revision (`main`):** `4e3ce98c0a30b43ccc16666c8dcf8bf5bd8c02d4`
- **Current merged revision:** `666260e5f44b7422b2748c4e8ab495926d9a5a3d` (before this checkpoint commit)
- **Active pause reason:** Quota at ~4% remaining (resets `2026-12-26T23:59:49Z`). All completed milestones are cleanly merged and tested; `m5c-engine-loop` worktree is preserved untouched with all 4 files written.

## Completed & Merged Milestones
- **M1 — Workspace & Baseline (`ecab80f`, `281ba78`, `e918f4b`):**
  - 3-crate workspace (`Cargo.toml`, `Cargo.lock`, `crates/locode-core`, `crates/locode-cli`, `desktop/src-tauri`).
  - Living docs `docs/rust-rewrite/{ARCHITECTURE,FEATURE_PARITY,CHECKPOINT}.md`.
  - Baseline v0.5.0 metrics recorded (from `baseline-bench` `#6`).
- **M2 — Foundation, Security, Persistence & Hardening (`ce088fa`, `2109933`):**
  - `types`, `config`, `secret_redactor`, `security`, `journal` (+recovery), `git_checkpoint`, `memory`, `desktop_store::{memory,prompts,metrics,diagnostics}`, shared `util.rs` (`sha256`, `iso8601_utc`, `write_file_atomic`), safe Windows `.env` rename, workspace-wide `cargo fmt` clean.
  - Feature IDs: `FP-S04`, `FP-S26`, `FP-S29`, `FP-S30`, `FP-S31`, `FP-S50`, `FP-S55`, `FP-S61`, `FP-S62`, `FP-D08`, `FP-D14`, `FP-D15`, `FP-D17`.
- **M3A — Hardware, GGUF & Tuning (`2109933`, `84fae7f`):**
  - `hardware`, `runtime::{profiles,pricing,gguf,ple,tensors,sysmem,discovery,catalog,calibration,recommendations,autotune}`.
  - Feature IDs: `FP-S27`, `FP-S45`, `FP-S46`, `FP-D02`, `FP-D03`, `FP-D04`, `FP-D09`, `FP-D10`, `FP-D16`, `FP-D18`, `FP-D20`, `FP-D21`.
- **M3B — Runtime Lifecycle & Win32 Job Object (`65359c4` merge):**
  - `runtime::{job,detector,manager,cuda_runtime,strata,local}` + M3A SHA-256/GGUF/tensor dedup + `tokio`/`reqwest`/`futures-util`.
  - Feature IDs: `FP-S43`, `FP-S44`, `FP-D06`, `FP-D13`, `FP-D19`.
- **M4A — Parsers, Indexing, Edit Engine & Search (`ab960b1`, `6e84101`):**
  - `providers::{types,tool_arguments}`, `tool_parser`, `agent::{vector_index,skills,mentions,small_model,prompt,repomap}`, `tools::{edit_engine,file_ops,search,semantic_search}`.
  - Feature IDs: `FP-S05`, `FP-S06`, `FP-S07`, `FP-S09`, `FP-S10`, `FP-S12`, `FP-S41`, `FP-S42`, `FP-S47`, `FP-S48`, `FP-S49`, `FP-S51`, `FP-S63`.
- **M4B — Providers, MCP, Terminal, Web, Verifier (`oxc_parser`) & PTY (`portable-pty`) (`1c7c63b` merge):**
  - `providers::{anthropic,gemini,llama_cpp,ollama,openai_compatible,factory}`, `mcp` (Tokio stdio JSON-RPC 2.0 + trust gate + Job Object), `tools::{terminal,web,subagent,index}`, `agent::verifier` (`oxc_parser 0.164`), `desktop_store::terminal` (`portable-pty 0.9` ConPTY).
  - Feature IDs: `FP-S13`, `FP-S33`–`FP-S40`, `FP-S52`, `FP-S53`, `FP-S54`, `FP-S56`, `FP-D22`.
- **M5A — Engine Guards & Circuit Breaker (`65359c4`):**
  - `engine::{types,schema_validator,permission_engine,assertion_guard,recovery_controller,repair_coordinator}`, `agent::{stagnation,architect,review}`.
  - Feature IDs: `FP-S01`, `FP-S08`, `FP-S11`, `FP-S17`–`FP-S21`, `FP-S25`.
- **M5B — Context Engine & Subagent Runner (`1c7c63b`):**
  - `agent::{context,subagents}`.
  - Feature IDs: `FP-S02`, `FP-S14`, `FP-S15`.
- **M6A — Desktop Workspace, Git, Changes, Demos & Image Formats (`65359c4` merge):**
  - `desktop_store::{image_formats,demos,changes,git,workspace}`.
  - Feature IDs: `FP-D05`, `FP-D07`, `FP-D11`, `FP-D12`, `FP-D23`.
- **M6B (partial) — Native CLI UI & Flags (`666260e`):**
  - `crates/locode-cli/src/{theme,renderer,diff_viewer,prompt,commands,main}.rs` (+3 `Cargo.lock` edges for `serde`, `serde_json`, `tokio`).
  - Feature IDs: `FP-S56` (CLI commands), `FP-S57`, `FP-S58`, `FP-S59`, `FP-S60`.

## Tests Executed & Passing
- `locode-core`: **378 passed, 0 failed, 0 ignored** (at `1c7c63b`)
- `locode-cli`: **35 passed, 0 failed, 0 ignored** (at `666260e`, `--locked`)
- `locode-desktop`: **7 passed, 0 failed, 0 ignored** (at `1c7c63b`, `--locked`)
- Total verified workspace tests: **420 passed, 0 failed, 0 ignored**
- Baseline TS/Node reference (unchanged on `main`/`rewrite`): `npm test` 450 pass / 0 fail / 4 skip; `local-edit-eval.ts --offline` 4/4; `node.exe` + `agent.mjs` + `node_modules/` = `120,382,549` bytes (114.81 MiB).

## Work In Progress (Preserved in Swarm Worktree — DO NOT KILL BEFORE LANDING)
- Worker `m5c-engine-loop` worktree:
  `C:\Users\aksha\.gemini\antigravity\worktrees\3b2f9de2-2857-4af2-a7ca-07849cd06290\swarm-m5c-engine-loop-1078e547`
  (based on `1c7c63b`; NOT yet verified or committed)
  - Modified: `crates/locode-core/src/agent.rs`, `crates/locode-core/src/engine.rs`, `crates/locode-core/src/tools/semantic_search.rs`
  - Untracked (written!): `crates/locode-core/src/agent/loop_runner.rs`, `crates/locode-core/src/engine/session_runner.rs`, `crates/locode-core/src/engine/tool_dispatcher.rs`, `crates/locode-core/src/engine/turn_executor.rs`
  - Feature IDs: `FP-S03`, `FP-S22`, `FP-S23`, `FP-S24`

## Remaining Work (Exact Next Actions After Quota Reset)
1. **Land M5C (`m5c-engine-loop`):**
   - Run `cargo fmt -p locode-core -- --check`, `cargo check -p locode-core --all-targets`, `cargo test -p locode-core --locked`, `cargo clippy -p locode-core --all-targets -- -D warnings` in `swarm-m5c-engine-loop-1078e547`. Fix any remaining compile/clippy/test errors, commit, verify, and merge into `rewrite/native-rust-core` (unioning `agent.rs` if needed — currently no conflict expected).
2. **Wire `locode-cli/src/main.rs` (`AgentRunner` seam) to `locode_core::agent::loop_runner::AgentLoop`.**
3. **Implement `DesktopHost` (`FP-D01`, port of `desktop/agent.ts`)** in `crates/locode-core/src/desktop_store/host.rs` and rewire `desktop/src-tauri/src/bridge.rs` to call `DesktopHost` in-process (eliminating `node.exe`, `agent.mjs`, stdio IPC).
4. **Update packaging & CI (M7):**
   - Update `desktop/prepare-agent.mjs` to bundle ONLY `llama-server` (drop `node.exe`, `agent.mjs`, `node-pty`, `esbuild`).
   - Update `.github/workflows/{ci,release}.yml` and `docs/rust-rewrite/FEATURE_PARITY.md` (sync all 87 rows).
   - Run full workspace release build + `cargo fmt --all -- --check` + `cargo clippy --workspace --all-targets -- -D warnings` + `cargo test --workspace --locked` + `npm --prefix desktop run build`.
   - Benchmark native `locode.exe` startup/size/RSS & packaged desktop app (and `scripts/coding-bench.ts` against native `locode` CLI if GPU/model ready), record before/after numbers in `docs/BENCHMARKS.md` and final report.

## Commands to Resume
```powershell
git status; git log --oneline -n 10
# Check WIP M5C worktree:
git -C "C:\Users\aksha\.gemini\antigravity\worktrees\3b2f9de2-2857-4af2-a7ca-07849cd06290\swarm-m5c-engine-loop-1078e547" status -s
cargo test --workspace --locked
```

## External Blockers
- Quota exhausted/low (~4% remaining, resets `2026-12-26T23:59:49Z`).

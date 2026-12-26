# Locode Native Rust Core — Checkpoint

Last updated: Milestone 1 (`parity-inventory`)  
Active branch: `rewrite/native-rust-core`  
Original `main`: `4e3ce98c0a30b43ccc16666c8dcf8bf5bd8c02d4`  
Current base commit: `7332597616a21c55a0f7bd5bbe6730b0a5f96776` (`chore: update ROADMAP.md to v0.5.0 and unify CLI version via LOCODE_VERSION`)

---

## 1. Completed Work

- **Milestone 1 (Inventory & Spec) — docs authored by `parity-inventory`:**
  - [ARCHITECTURE.md](./ARCHITECTURE.md): Exact 3-crate layout, full mapping for all **64** `src/**/*.ts` and **23** `desktop/*.ts` files, exact native dependency replacements, exact Tauri/RPC surface (2 Tauri commands, 13 `rpcHandlers` keys, 14 non-RPC request types, all emitted event types), compatible storage/config paths & JSON schemas.
  - [FEATURE_PARITY.md](./FEATURE_PARITY.md): Complete feature matrix covering all 64 `src/**/*.ts` + 23 `desktop/*.ts` files mapped to 67 existing test files, plus concrete edge-case invariants for all 15 critical subsystems.
  - `CHECKPOINT.md` (this file).
- **Parallel M1 workstreams (in flight / awaiting verifier merge):**
  - `workspace-scaffold`: 3-crate Cargo workspace (`crates/locode-core`, `crates/locode-cli`, `desktop/src-tauri`).
  - `baseline-bench`: Read-only v0.5.0 Node/TS baseline measurements (see §3).

---

## 2. Milestones (M1 – M7)

| Milestone | Scope | Status |
| --- | --- | --- |
| **M1** | Inventory, architecture spec, parity matrix, 3-crate workspace scaffold, baseline benchmarks | **IN_PROGRESS** (docs complete; awaiting scaffold + bench merge) |
| **M2** | Foundation, security & persistence (`version`, `types`, `config`, `security/*`, `secret_redactor`, `persistence/{memory,journal,recovery,metrics,prompts}`) | **PENDING** |
| **M3** | Tools, MCP stdio client, `oxc_parser` verifier & edit engine (`file_ops`, `edit_engine`, `search`, `terminal` + Job Object, `web` + DNS pinning, `mcp`, `vector_index`, `repomap`, `skills`, `mentions`) | **PENDING** |
| **M4** | Providers, argument recovery & core agent engine (`openai_compat`, `anthropic`, `gemini`, `ollama`, `llama_cpp`, `tool_arguments`, `tool_parser`, `permission_engine`, `recovery_controller`, `stagnation`, `turn_executor`, `tool_dispatcher`, `context`, `loop`, `review`, `subagents`, `architect`) | **PENDING** |
| **M5** | Inference & desktop backend (`gguf`, `tensors`, `memory`, `ple`, `catalog`, `recommendations`, `autotune`, `calibration`, `strata`, `cuda_runtime`, `sysmem`, `discovery`, `local`, `workspace`, `git/ops`, `changes`, `terminal` via `portable-pty`, `diagnostics`, `demos`) | **PENDING** |
| **M6** | Desktop Tauri host cutover (in-process `locode_core::desktop::rpc`, remove `node.exe`/`agent.mjs`/`node_modules` from installer, keep `llama-server.exe`) + `locode-cli` (`clap`, REPL, slash commands, renderer, diff viewer, theme) | **PENDING** |
| **M7** | Parity verification, `local-edit-eval --offline`, `coding-bench`, NSIS bundle size / cold-start / idle-RSS comparison vs v0.5.0 baseline, cleanup & release | **PENDING** |

---

## 3. Baseline Metrics (v0.5.0 TypeScript / Node.js)

> Exact read-only measurements recorded from `baseline-bench` (board `#6`, `HEAD` `7332597616a21c55a0f7bd5bbe6730b0a5f96776`).

### 3.1 Host Specs (`#6`)
- **OS:** Microsoft Windows 11 Home Single Language 10.0.26300 (Build 26300), 64-bit
- **CPU:** 13th Gen Intel Core i5-13420H (8 cores, 12 logical)
- **RAM:** 15.65 GB (`16,802,910,208` bytes)
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` VRAM, driver `621.47`)
- **Toolchains:** Node `v26.13.0` / npm `11.20.0`, `rustc 1.99.1` / `cargo 1.99.1`

### 3.2 CLI Startup, Sizes, Verification & RSS (`#6`)

| Metric | v0.5.0 TS/Node Baseline | Rust Target / Result |
| --- | --- | --- |
| Cold\* CLI startup (`node dist/cli.js --version`) | Median **3,152.90 ms** (min 2,957.91 / max 3,491.37) | PENDING (M6/M7) |
| Warm CLI startup (`node dist/cli.js --version`) | Median **1,075.49 ms** (min 943.92 / max 1,180.26) | PENDING (M6/M7) |
| Dev CLI startup (`tsx.cmd src/cli.ts --version`) | Cold\* median **5,258.28 ms** / Warm median **1,604.91 ms** | PENDING (M6/M7) |
| `npx tsx src/cli.ts --version` | Cold\* median **10,462.17 ms** / Warm median **12,426.35 ms** | N/A (removed) |
| `dist/` total size | `730,082` B (0.70 MiB / 0.73 MB, 5 files) | N/A (removed) |
| `desktop/src-tauri/agent/node.exe` size | `100,097,864` B (95.46 MiB / 100.10 MB) | `0 B` (removed) |
| `desktop/src-tauri/agent/agent.mjs` size | `6,014,421` B (5.74 MiB / 6.01 MB) | `0 B` (removed) |
| `desktop/src-tauri/agent/node_modules/` total | `14,270,264` B (13.61 MiB / 14.27 MB, 57 files: `node-pty` `2,739,556` B, `esbuild` `143,823` B, `@esbuild` `11,386,885` B) | `0 B` (removed) |
| **Total Node sidecar eliminated** | **`120,382,549` B (114.81 MiB / 120.38 MB)** | **`0 B`** |
| `desktop/src-tauri/agent/llama/` size (retained) | `64,865,107` B (61.86 MiB / 64.87 MB, 33 files) | Retained |
| `locode-desktop.exe` (pre-v0.5.0 release build) | `10,561,536` B (10.07 MiB / 10.56 MB) | PENDING (M6/M7) |
| Latest NSIS installer (`Locode_0.4.0_x64-setup.exe`; no v0.5.0 built yet) | `51,197,709` B (48.83 MiB / 51.20 MB) | PENDING (M6/M7) |
| Node idle RSS (1-shot probes, NOT WebView2 idle RSS) | Bare `47.68 MiB`; `dist/index.js` loaded **`106.44 MiB`**; CLI `--help` exit **`107.44 MiB`**; peak WS `107.31 MiB` | PENDING (M6/M7) |
| `npm test` (67 test files) | `454` total, `450` pass, `0` fail, `4` skipped (`29,410.97 ms` reported / `30,306.56 ms` wall) | PENDING (M7) |
| `local-edit-eval.ts --offline` | `4/4` (`100.0%`), 1st-try `100.0%`, mode `100.0%`, avg tools `2.3`, invalid `0`, blocked `0`, extra `0` (`1,343 ms` reported) | PENDING (M7) |
| `cargo test --locked --manifest-path desktop/src-tauri/Cargo.toml` | `7` passed, `0` failed, `0` ignored (`0.04s` run / `16.77s` compile) | PENDING (M1/M6/M7) |

*\*Cold = first 3 invocations in session without flushing Windows standby/disk cache; concurrent swarm activity present on host.*

### 3.3 RTX 4050 Reference Benchmarks (`docs/BENCHMARKS.md` @ `7332597616a21c55a0f7bd5bbe6730b0a5f96776`, via `#6`)
- Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`llama-server.exe b13598`, CUDA 12.4, `-c 65536 -np 1 --device CUDA0 -ngl 41 --n-cpu-moe 34 -b 512 -ub 128 -fa on --cache-type-k q4_0 --cache-type-v q4_0 -t 8 --no-repack --load-mode mmap --lazy-mode on --fit off --cache-ram 0 --cache-reuse 256`, thinking OFF).
- 5-task agentic suite vs OpenCode `v2.2.7`: Pass@1 **5/5 (100%)** vs 4/5 (80%), Hidden Grader **5/5** vs 5/5, Self-Tests **5/5** vs 4/5, Tool Calls **30** vs 44 (-32%), Completion Tokens **13,431** vs 17,685 (-24%), Wall Time **1,032.8s (17m 13s)** vs 1,507.4s (25m 07s) (1.46× faster), Extra Files **0** vs 0.
- Microbench (`docs/BENCHMARKS.md`, 384 gen tokens): `novel_code` **20.95 tok/s**, `repo_edit` **20.85 tok/s**, min VRAM free **1,328 MiB** (peak ~4,593 MiB). Speculative decoding off by default.

---

## 4. Exact Next Actions — Milestone 2 (Foundation, Security & Persistence)

Once `verifier` approves M1 (`workspace-scaffold` + `parity-inventory`) and coordinator merges both branches into `rewrite/native-rust-core`:

1. **`crates/locode-core/src/version.rs` & `types.rs` & `config.rs`**
   - Implement `LOCODE_VERSION`, `ProviderType` (12 variants), `ThinkingLevel`, `ToolDefinition`, `ChatMessage`, `ChatImage`, `AgentContext`.
   - Implement `~/.locode/.env` read/write/mask/prefix-detect and `opencode.json`/`config.json` loader (`FP-S55`, `FP-S61`, `FP-S64`).
2. **`crates/locode-core/src/security/`**
   - `path.rs`: `resolve_safe_path` w/ Windows case-insensitivity, symlink/junction `realpath`, and `ENOENT` ancestor walk (`FP-S50` §4.1).
   - `command.rs`: `classify_command_security` w/ wrapper unwrapping, backslash escape normalization, compound splitter, substitution & inline script extractors (incl. PowerShell `-enc` UTF-16LE decode), base64/hex pipe guard (`FP-S50` §4.3).
   - `ssrf.rs`: `normalize_hostname`, full IPv4/IPv6 CIDR expansion (fail-closed), metadata blocks, DNS resolution returning pinned socket addresses (`FP-S50` §4.4).
   - `secret_redactor.rs`: `is_sensitive_file`, `is_unredactable_sensitive_file`, `is_sensitive_key_name`, `redact_structured_content`, `redact_secrets`, `redact_secrets_from_messages` (`FP-S62` §4.2).
3. **`crates/locode-core/src/persistence/`**
   - `memory.rs`: instruction files (`LOCODE.md`/`AGENTS.md`/`CLAUDE.md`/`.locoderules`), `ProjectMemory`, `SessionMemory` w/ `/fork` & legacy `session.json` fallback (`FP-S04`).
   - `journal_types.rs`, `journal.rs`, `recovery.rs`: schema v1 checksummed event log, snapshot persistence, interrupted tool/verification reconciliation (`FP-S29`, `FP-S30`, `FP-S31`).
   - `metrics.rs` & `prompts.rs`: `metrics/history.json` (`schema: 1`, `max=500`, percentiles/compare/CSV) and `prompts/templates.json` (`version: 1`, 6 built-ins, CRUD/render) (`FP-D15`, `FP-D17`).
4. **Milestone 2 Gate:**
   - Port security, secret-redactor, config, memory, journal, metrics, and prompts tests into `crates/locode-core/tests/` (including roundtrip tests reading real TS-generated JSON fixtures).
   - Pass `cargo test --workspace --locked` and `cargo clippy --workspace --all-targets -- -D warnings`.
   - Flip corresponding rows in `FEATURE_PARITY.md` to `VERIFIED` and update this checkpoint.

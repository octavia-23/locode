# Locode Roadmap

## Our Mission

Locode's goal is to get the **best possible performance and reliability out of ANY open-weight model** — from 1B dense models to 24B–35B+ and MoE models — **on `<16 GB` VRAM consumer hardware**. Lightweight, zero-config, local-first, and easy to use: smart GPU/RAM/MoE offloading, KV cache and flash-attention tuning, tight context budgeting, zero-VRAM local retrieval, and strict privacy.

> Want to help shape priorities? [Open an issue on GitHub](https://github.com/octavia-23/locode/issues/new) with your GPU/VRAM, system RAM, OS, and the open-weight models or workflows you care about most.

---

## Current Release: `v0.7.0` *(Diagnostics, Worktrees, Hooks & Hardening)*

See the [v0.7.0 release](https://github.com/octavia-23/locode/releases/tag/v0.7.0) for the Windows NSIS installer, standalone `locode.exe`, and checksums, and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full reproducible `v0.6.0` benchmark methodology and results. The legacy TypeScript/Node `v0.5.0` codebase is preserved on branch [`backup/typescript-v0.5.0`](https://github.com/octavia-23/locode/tree/backup/typescript-v0.5.0).

### Shipped in `v0.7.0`
- **Structured diagnostics tool (`get_diagnostics`):** Fast, zero-daemon diagnostics across JS/TS/JSX/TSX (`oxc_parser` + optional `tsc --noEmit`), Rust (`cargo check --message-format=json`), JSON (`serde_json`), Python (`python -m py_compile`), and Go (`go vet`), with path validation, bounded timeouts, Job Object kill-on-close, and error-first capped output.
- **Git worktree isolation tools (`worktree_create`, `worktree_list`, `worktree_remove`):** Creates, lists, and safely removes isolated Git worktrees confined to `.locode/worktrees/` with strict branch/name validation, explicit `git` argv calls, and dirty-worktree guards.
- **Deterministic lifecycle hooks (`.locode/hooks.json`):** Non-LLM `pre_tool` (non-zero blocks execution), `post_edit` (appends structured feedback), and `on_failure` hooks with env-var-only context passing, sanitized child environments, clamped timeouts (`100–60,000 ms`), and Job Object kill-on-close.
- **Global system mutation guard:** `classify_global_system_mutation` prevents silent auto-approval in `--auto` mode for global toolchain, package manager, registry/service, execution-policy, and global/system `git config` writes across compound commands, command substitutions, and inline scripts.
- **Lean local tool schemas (`compact_tool_schemas`):** Drops redundant camelCase alias siblings and trims verbose descriptions for local/compact models while preserving required fields, types, enums, and `path` hints (16 canonical built-in tools).
- **Hardening across core, runtime, CLI & desktop (12 commits since `v0.6.0`):** `sliding_window_pattern` KV cache accounting and LKG degradation checks; unified stagnation detector with loop/snowball guards; OpenAI tool args, Anthropic thinking, repair split-brain, and journal tail replay fixes; Strata and vector deadlock fixes; `chats.json` protection, desktop shutdown/in-flight guards, IPC contract alignment, and UI regressions; GGUF/Strata/mmproj and autotune recovery hardening; llama props cache clearing and API key forwarding; CLI env/context/slash and PDH monitor hardening; scoped plan-mode triggering, local action gate on shell probes, and `medium` → `high` effort mapping.

---

## Previously Shipped

### `v0.6.0` *(Native Rust Core)*

See the [v0.6.0 release](https://github.com/octavia-23/locode/releases/tag/v0.6.0) for the `v0.6.0` installer, CLI binary, and checksums.

### Verified Benchmarks & Hardware Results (RTX 4050 Laptop, 6 GB VRAM, `i5-13420H`, 16 GB RAM, Windows 11)
- **Locode vs. OpenCode `v2.2.7`** (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `llama-b13598` CUDA 12.4, `-c 65536`, `q4_0` KV, `--n-cpu-moe 34`, thinking strictly **off**):
  - **Pass@1 (hidden grader + self-tests):** Locode **5 / 5 (100%)** vs. OpenCode **4 / 5 (80%)** (`+20%`).
  - **Tool calls:** **30** vs. 44 (**32% fewer**).
  - **Completion tokens:** **13,431** vs. 17,685 (**24% fewer**).
  - **Wall time:** **1,032.8s (17m 13s)** vs. 1,507.4s (25m 07s) (**1.46× faster**).
  - **Extra / hallucinated files:** **0** vs. 0.
- **Lossless decode speed sweep** (16 single-variable configs + 5-task `scripts/coding-bench.ts` validation):
  - Locked RTX 4050 defaults: `--n-cpu-moe 34`, `-t 8`, `--cache-type-k q4_0 --cache-type-v q4_0`, `--poll 50`, speculative decoding **off** by default.
  - Real multi-turn validation showed `ngram-simple` dropped aggregate decode by **-26%** (`15.43 tok/s`) and `ngram-mod` (`n-match=24`) broke even (`20.11 tok/s`) vs. baseline (`~20.8 tok/s`), despite inflated verbatim-copy microbenchmarks (`43.26–44.21 tok/s`).
- **Automated suite (Native Rust core cutover, `1fc4972`):** `cargo test --workspace --locked` **442 passed, 0 failed** (`locode-core`: **403**, `locode-cli`: **36**, `locode-desktop`: **3**) · `verify_all.mjs` **36/36** · `verify_deep.mjs` **10/10** · desktop migration tests **6/6** · `tsc --noEmit && vite build` clean · prior TS reference `npm test` **448 passed, 0 failed, 4 skipped** (`main` at `4e3ce98`) · `scripts/local-edit-eval.ts --offline` **4/4 passing**.
- **Native Rust vs. TS/Node (`v0.5.0`, RTX 4050 6 GB, Qwen4-35B-A3B-GSQ-RCO `IQ3_XXS`):**
  - **5-task coding bench (full prompt parity):** **5/5 hidden grader, 5/5 self-tests** (`42` turns, `13,674` gen tok, `19.40–20.47 tok/s`, `1,192.2 s`).
  - **High-reasoning live comparison (`768` tok):** optimal `--n-cpu-moe 34 -b 512 -ub 128` achieved **19.62 tok/s** (`41.1` prompt tok/s, `40.4 s`) vs. legacy saved `--moe-cache-fit --n-cpu-moe 41 -b 2048 -ub 2048` (`16.89 tok/s`, `16.9` prompt tok/s, `48.6 s`).
  - **Footprint & startup:** `114.81 MiB` Node sidecar eliminated · desktop payload excl. `llama/` **22.41–23.56 MiB** (`-82.1%`) · NSIS installer **22.01 MiB** (`-54.9%` vs. v0.4.0's `48.83 MiB`) · CLI `--version` **8.4 ms** (~128–372× faster) · CLI `--help` PeakWS **5.49 MiB** (~19.6× lower).

### Shipped in `v0.6.0` — Native Rust Core Rewrite
- **Shared 3-crate native Rust architecture (`locode-core`, `locode-cli`, `locode-desktop`):** Replaced the Node.js agent backend, CLI, and sidecar IPC with an in-process Rust core shared by the standalone `locode.exe` (`12.65 MiB`) and Tauri desktop app (`locode-desktop.exe`, `23.56 MiB`). Eliminated `node.exe`, `agent.mjs`, and `node_modules/` from `desktop/src-tauri/agent/` (`llama/` `b13598` only). Legacy TypeScript backend files were removed from `main` after cutover and remain preserved on `backup/typescript-v0.5.0`.
- **Full agent & tool parity:** Ported all 64 `src/**/*.ts` and 23 `desktop/*.ts` modules (87/87 feature parity items), including cached `RepoMapGenerator` in Turn 1 prompts, Windows `\\?\` prefix stripping, anti-procrastination nudge, project-only skill discovery in `AgentLoop`, compaction gating, `oxc_parser 0.164` pre-write syntax rollback in `multi_edit_file`, hardened `TestAssertionGuard` (blocking tautological `assert.equal` / `assert.strictEqual` / `assert.deepEqual` / `expect` literals), durable journal `--resume` safety, ConPTY terminal (`portable-pty`), and Win32 Job Object cleanup.
- **Automatic stale-flag migration & Engine Reset:** One-shot migration strips legacy `--moe-cache-fit` / `--moe-cache-cpu-share` / `--n-cpu-moe 41` / `-b 2048 -ub 2048` overrides from saved `localStorage` so `autotune.rs` takes over automatically, plus a **Reset to Auto** button in Model settings.

### Shipped in `v0.5.0` & Post-`v0.5.0` `main`
- **On-demand CUDA runtime manager & UI:** Download, verify, and manage CUDA runtimes independently of desktop releases, with hardened runtime RPC guards, typed bridge methods, and a minimal CUDA runtime row in Engine Settings.
- **GSQ-RCO catalog & standalone `--ple` Engram support:** Shared `Q8_0` n-gram table catalog support and standalone `--ple` Engram table discovery wired into the local model loader.
- **Dense FFN `-ot` tensor-spill offload:** Keeps KV cache on GPU by selectively spilling dense FFN tensors when VRAM is tight.
- **Reproducible 5-task coding benchmark suite:** `scripts/coding-bench.ts` with independent hidden graders and documented apples-to-apples comparisons in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Agent reliability & tool-call recovery:**
  - Safe glued JSON splitting and fail-closed length truncation in `tool-arguments.ts`.
  - Real `CLOSED → OPEN → HALF-OPEN → LOCKED` edit oscillation and churn circuit breaker (`recovery-controller.ts`, `turn-executor.ts`) plus `forceActionNow` deadlock fix.
  - Test output truncation updated to preserve `failing tests:` / `AssertionError` / `FAILURES` blocks.
  - Prevented follow-up tool calls after text-only replies.
- **Security & sandbox hardening:** Parent approval enforced in `SubagentRunner` (fail-closed), hardened secret redactor and command filter, `bwrap --tmpfs /tmp` workspace visibility fix on Linux, `npm audit fix`, and explicit documentation of Windows unsandboxed shell limits in [README.md](README.md) and [docs/PRIVACY.md](docs/PRIVACY.md).
- **Desktop UI polish & maintainability:** Redesigned Settings, dialogs, search, Quick start, streaming UI, diff viewer, Hardware monitor accessibility, ErrorBoundary protection, chat image previews, GPU-composited motion system with reduced-motion support, split `workspace.css` into ordered feature stylesheets, extracted app types/constants/helpers/`MessageRow`, and removed legacy model names.
- **CI & verification parity:** Added `npm run verify` matching CI checks (typecheck, build, test, sidecar typecheck, desktop build, `cargo test --locked`) and offline-safe web tests.

---

### `v0.4.0`
- **Lightweight progressive-disclosure `SKILL.md` loader** (REA compatible) to add reusable skills without bloating the default prompt budget.
- **`ReviewSession` read-only code review mode** and duplicate-read guard.
- **Inference defaults & self-healing:** Relaxed balanced defaults, `cpuMoeLayers` override, `strictAccuracy` guard, skipping n-gram tables during scans, KV slot 0 pinning, sorted tool definitions, stabilized system prompt prefix, opt-in `ngram-simple` (off by default), tightened `llama.cpp` sampling, lifted 120s timeout cap with repeated-timeout loop detection, and LKG degraded self-healing.

### `v0.3.0`
- **Bundled offline Windows runtime + custom backends:** Pinned Vulkan `llama.cpp` (`b13598`) and Node sidecar with SHA-256 verification bound to `127.0.0.1`, plus CUDA runtime discovery, custom `llama-server` binaries, Ollama, OpenAI-compatible endpoints, and optional pluggable **Strata** backend (with RAM/commit gate and `sm_75` flag handling).
- **CUDA hybrid MoE & disk-backed n-gram support:** Automatic `--n-cpu-moe` placement, `--lazy-mode on`, `--load-mode mmap`, `--no-repack`, `--cache-ram 0`, `--fit off`, `--cache-reuse`, Windows commit-charge checks, and accurate hybrid KV accounting (`*.attention.recurrent_layers`).
- **Context, KV & speculative controls:** `Auto`–`256K` context presets, `Auto` / `q8_0` / `q4_0` / `f16` KV selector, fallback ladder, optimization modes, opt-in `draft-mtp` / `ngram-mod`, and `Strata 0.1.89` comparison on 16 GB RAM.
- **8-model GGUF catalog & split-shard downloads:** Resumable SHA-256 verified downloads, GGUF v2/v3 validation, `mmproj` vision projector support, adaptive `/props` thinking controls, read-only local GGUF scanning, local JSON/CSV metrics store, redacted diagnostics, and off-UI-thread Rust hardware monitor.
- **Desktop Workspace, Context & Agent Intelligence:** Context Inspector, zero-VRAM hybrid vector search (`LocalVectorIndex` + `semantic_search`), prompt/rules/memory UI + Plan panel, `.gitignore`-aware file tree, CodeMirror editor, inline/side-by-side diffs, Git panel, multi-tab multi-shell terminal, split panes, command palette, prompt queueing, agent modes, multi-strategy edits + `/undo`, and offline edit eval harness (`scripts/local-edit-eval.ts`).
- **Security & packaging:** Windows Job Object cleanup (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), bounded `stderr`/PDH buffers, workspace path containment, safe `execFile` argv calls, stripped child env secrets, `extraArgs` denylist, sensitive-file blocks, secret redaction, SSRF defenses, VC++ runtime bundling, embedded WebView2 bootstrapper, per-user NSIS upgrades preserving models/chats, and Ubuntu + Windows CI/Release workflows.

---

## Next / In Progress

- **Expanded hardware & harness benchmark matrix:** Extend `scripts/coding-bench.ts` beyond RTX 4050 6 GB / OpenCode across `8–12 GB` and `12–16 GB` VRAM, `32 GB` RAM (including RAM-resident Strata), AMD/Intel GPUs, and CPU-only systems — and compare against Cline and Aider.

---

## Public Windows Beta

- **Clean-machine installer QA:** Fresh Windows 10/11 VM verification covering install, first-run onboarding, WebView2 bootstrap, VC++ runtime loading, upgrade preserving local models/chats, and clean uninstall.
- **Code signing, auto-updater & rollback:** Authenticode signing for Windows releases, signed in-app update checks, and safe rollback.
- **Published benchmark table & landing docs:** Reproducible speed, VRAM/RAM, and task-completion numbers across consumer GPUs.

---

## Later / Under Exploration

- **MCP management UI:** Visual server discovery, configuration, health status, and per-tool permissions inside the desktop app.
- **LSP integration:** Go-to-definition, find references, rename, and real-time language diagnostics wired into both the editor and agent loop.
- **Persistent cross-restart prompt/KV cache & external draft models:** Reuse slot/KV state across app restarts and support optional separate draft models beyond built-in `draft-mtp` / `ngram-mod`.
- **Git worktree PR workflows & desktop UI:** Build desktop UI panels, PR drafting, and review comment triage on top of the core `worktree_*` tools shipped in `v0.7.0`.
- **Optional dense neural embeddings:** Plug-in local embedding backends on top of the zero-VRAM hybrid index.
- **Cross-platform desktop builds:** Linux (Vulkan/ROCm/CUDA) and macOS (Apple Silicon Metal) installers alongside Windows x64.
- **Multi-model routing:** Automatic delegation between fast local helper models, larger coding/reasoning models, and optional cloud fallbacks based on task complexity and hardware headroom.

---

## Feedback & Hardware Reports

Locode improves fastest with real-world reports. If you hit an OOM, slow prompt processing, or a quirk with a specific GGUF model, please [open an issue](https://github.com/octavia-23/locode/issues/new) and include:

- GPU model & VRAM (or CPU-only) and system RAM
- OS version & backend (`Vulkan`, `CUDA`, `Strata`, `CPU`, or `Ollama`)
- Model name, quantization, KV cache precision, and context window
- Redacted diagnostic bundle export (when available)

See also: [README](README.md) · [Benchmarks](docs/BENCHMARKS.md) · [Hardware Guide](docs/HARDWARE_GUIDE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Privacy & Security](docs/PRIVACY.md)

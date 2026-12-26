# Locode Roadmap

## Our Mission

Locode's goal is to get the **best possible performance and reliability out of ANY open-weight model** — from 1B dense models to 24B–35B+ and MoE models — **on `<16 GB` VRAM consumer hardware**. Lightweight, zero-config, local-first, and easy to use: smart GPU/RAM/MoE offloading, KV cache and flash-attention tuning, tight context budgeting, zero-VRAM local retrieval, and strict privacy.

> Want to help shape priorities? [Open an issue on GitHub](https://github.com/octavia-23/locode/issues/new) with your GPU/VRAM, system RAM, OS, and the open-weight models or workflows you care about most.

---

## Current Release: `v0.5.0` *(plus active post-`v0.5.0` `main`)*

See the [v0.5.0 release notes](https://github.com/octavia-23/locode/releases/tag/v0.5.0) for the installer and checksums, and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full reproducible benchmark methodology and results.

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
- **Automated suite (`main` at `4e3ce98`):** `npm test` **448 passed, 0 failed, 4 skipped** (`452` total) · `cargo test --locked` **7/7 passed** · `scripts/local-edit-eval.ts --offline` **4/4 passing**.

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

## Previously Shipped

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

- **Rust core evaluation (`locode-core`):** Consolidate the agent engine, runtime/GGUF planner, providers, tools, and MCP client into a native Rust crate shared by CLI and Tauri desktop to eliminate the bundled `node.exe` (~95.5 MB) sidecar, `agent.mjs`, and stdio IPC overhead.
- **MCP management UI:** Visual server discovery, configuration, health status, and per-tool permissions inside the desktop app.
- **LSP integration:** Go-to-definition, find references, rename, and real-time language diagnostics wired into both the editor and agent loop.
- **Persistent cross-restart prompt/KV cache & external draft models:** Reuse slot/KV state across app restarts and support optional separate draft models beyond built-in `draft-mtp` / `ngram-mod`.
- **Git worktrees & PR workflows:** Isolated parallel agent tasks on separate worktrees, PR drafting, and review comment triage.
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

# Locode Roadmap

## Our Mission

Locode's goal is to get the **best possible performance and reliability out of ANY open-weight model** — from 1B dense models to 24B–35B+ and MoE models — **on `<16 GB` VRAM consumer hardware**. Lightweight, zero-config, local-first, and easy to use: smart GPU/RAM/MoE offloading, KV cache and flash-attention tuning, tight context budgeting, zero-VRAM local retrieval, and strict privacy.

> Want to help shape priorities? [Open an issue on GitHub](https://github.com/octavia-23/locode/issues/new) with your GPU/VRAM, system RAM, OS, and the open-weight models or workflows you care about most.

---

## Shipped in `v0.3.0`

See the [v0.3.0 release notes](https://github.com/octavia-23/locode/releases/tag/v0.3.0) for the installer and checksums. Verification varies by feature and hardware.

### Verified Hardware Results
- **Automated suite:** `npm test` **391 passed, 0 failed** (`1` OS-skipped Windows symlink test) · `cargo test --locked` **7/7 passed** · Ubuntu + Windows CI green.
- **RTX 4050 Laptop (6 GB VRAM, `i5-13420H`, 16 GB DDR4-3200):**
  - `LFM3 1.7B Q4_K_M` and `OLMoE 1B-7B Q3_K_M` at 4,096 context (see [rtx-4050-tuning.md](docs/rtx-4050-tuning.md)).
  - **Qwen4-35B-A3B GSQ-RCO** (`llama-b13598` CUDA 12.4, `-np 1`, `t=8`, `mmap`, `lazy-mode on`):
    - `IQ2_S`, `ncmoe=29`, `q4_0` KV, 8K: **22.4 tok/s** decode (`5,145 MiB` VRAM used, `776 MiB` free).
    - `IQ3_XXS`, `ncmoe=31`, `q4_0` KV, built-in MTP `n=1`, 8K: **17.9 tok/s** decode (**91.9%** draft accept, `5,587 MiB` VRAM used).
    - `IQ3_XXS`, `q4_0` KV needle recall verified at **64K** (`4,905 MiB`), **128K** (`5,217 MiB`), and **256K** (`5,781 MiB`, tight).
  - **Strata `0.1.89` (`sm_89`) comparison:** On 16 GB RAM with tight Windows commit, Strata fell back to SSD mmap experts (`13.3–14.0 tok/s`). Its profiler measured compute at `~25.4 ms/tok` (`~39 tok/s` base), so Auto mode stays on `llama.cpp` when RAM/commit is tight and prefers Strata when the cold expert complement fits in memory.
  - Full details in [docs/HARDWARE_GUIDE.md](docs/HARDWARE_GUIDE.md).

### Local Inference & Low-VRAM Optimization
- **Bundled offline Windows runtime + custom backends:** Pinned Vulkan `llama.cpp` (`b13598`) and Node sidecar with SHA-256 verification bound to `127.0.0.1`, plus CUDA runtime discovery, custom `llama-server` binaries, Ollama, and OpenAI-compatible endpoints.
- **CUDA hybrid MoE & disk-backed n-gram support:** Automatic `--n-cpu-moe` placement, `--lazy-mode on`, `--load-mode mmap`, `--no-repack`, `--cache-ram 0`, `--fit off`, `--cache-reuse`, and Windows commit-charge memory safety checks.
- **Accurate hybrid KV accounting:** Parses GGUF `*.attention.recurrent_layers` so hybrid recurrent/attention models (e.g. Qwen4-35B-A3B) only budget growing KV cache on full-attention layers plus fixed recurrent state (`159.5 MiB` est. vs `169.34 MiB` actual at 8K `q8_0`).
- **Context & KV controls:** `Auto`–`256K` context presets, `Auto` / `q8_0` / `q4_0` / `f16` KV cache selector right inside **Models**, `q8_0 → q4_0 → f16` fallback ladder, optimization modes (`performance`, `balanced`, `low-memory`, `battery-saver`), partial GPU offload recovery, and hardware-fingerprint-keyed last-known-good config recovery.
- **Opt-in speculative decoding:** Capability-gated `--spec-type draft-mtp` (`n=1`) and `ngram-mod` in Settings → Engine (kept opt-in because results are model-dependent: `+9%` on `IQ3_XXS`, slower on `IQ2_S`).
- **Optional pluggable Strata backend:** Runtime discovery (no hardcoded paths), RAM/commit gate, Turing (`sm_75`) flag auto-configuration, pack preparation, managed `serve/server.py` spawning with automatic fallback to `llama-server`, and a **Backend engine** selector in Settings → Engine.
- **8-model GGUF catalog & split-shard downloads:** Curated models from `1.7B` to `35B-A3B` with multi-quant picking, resumable SHA-256 verified downloads, speed/ETA reporting, and GGUF v2/v3 validation before rename. *(Removed legacy `Gemma 4 12B`, `Ministral 3 14B`, and `Qwen3-Coder 30B-A3B`.)*
- **Adaptive thinking, vision, discovery & telemetry:** Per-request `enable_thinking` / `reasoning_effort` switching via `/props`, `mmproj` vision projector support, read-only local GGUF scanning (Locode, LM Studio, Hugging Face cache, Ollama hints), local JSON/CSV metrics store, redacted diagnostic exports, and off-UI-thread Rust hardware monitor.

### Desktop Workspace, Context & Agent Intelligence
- **OpenCode-grade Context Inspector:** Live reconciled Session vs Setup token breakdown, treemap, added-over-time chart, cache hit %, top items, compaction dividers, raw prompt preview, and export.
- **Zero-VRAM hybrid vector search:** Pure-TypeScript incremental index (`LocalVectorIndex` + `semantic_search` tool) combining BM25, sparse hashed trigram TF-IDF, and optional pluggable embeddings with RRF fusion — **0 MB GPU VRAM**.
- **Prompt, rules & memory UI + Plan panel:** Reusable prompt templates, editable `LOCODE.md` / `AGENTS.md` rules with live token counts, `ProjectMemory` inspection/cleanup, interactive editable plan approval, verification report, and clickable Problems navigation.
- **Explorer, editor, diffs, Git & terminal:** `.gitignore`-aware file tree (CRUD, pinned files, reveal-in-Explorer, global search & replace), editable multi-tab CodeMirror (`Ctrl+S` optimistic concurrency, folding, Find & Replace, Go to line, Markdown/image preview), inline/side-by-side diffs with per-hunk accept/reject, Git panel (branches, stage/unstage, commit + AI/fallback messages, stash, log), multi-tab multi-shell terminal with listening-port chips, split panes, `Ctrl+Shift+P` palette, prompt queueing, and grouped Agent Activity timelines.
- **Agent modes & editing:** `Auto`, `Ask`, `Plan`, `Build`, `Debug`, `Review`, `Refactor`, `Test`, and `Research` modes with line-range-aware context tracking, multi-strategy edits + `/undo` snapshots, automated verification, and offline edit eval harness (`scripts/local-edit-eval.ts`).

### Security, Reliability & Packaging
- Windows Job Object cleanup (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), bounded `stderr`/PDH buffers, workspace path containment, safe `execFile` argv calls (no shell interpolation), stripped child env secrets, `extraArgs` denylist, sensitive-file blocks, secret redaction, hardened `readOnly` / destructive-command filters, SSRF defenses, aligned `0.3.0` version metadata, VC++ runtime bundling, embedded WebView2 bootstrapper, per-user NSIS upgrades preserving models/chats, and automated Ubuntu + Windows CI/Release workflows.

---

## Next (`v0.4.0` — Zero-Config Low-VRAM)

Highest-impact gaps identified from live RTX 4050 testing:

- **One-click CUDA runtime download & runtime manager:** Download, SHA-256 verify, and update `llama.cpp` CUDA (and optional Strata) runtimes independently of desktop releases so NVIDIA `<16 GB` VRAM users get CUDA hybrid MoE + lazy n-gram + MTP without manual setup.
- **GSQ-RCO catalog & shared n-gram table support:** Add `ISTA-DASLab` Qwen4-35B-A3B GSQ-RCO (`IQ3_XXS` / `IQ2_S`) with hard-linked shared `Q8_0` n-gram table downloads so each additional quant does not duplicate ~21.7 GB on disk.
- **Multi-task coding & hardware benchmark suite:** Move beyond single-task comparisons with reproducible coding benchmarks (bug fix, multi-file edit, refactor, test generation) across `4–8 GB`, `8–12 GB`, `12–16 GB` VRAM, `32 GB` RAM (including RAM-resident Strata), AMD/Intel, and CPU-only systems — compared apples-to-apples against OpenCode, Cline, and Aider.
- **Lightweight skills & plugins loader:** Keep the harness fast and minimal while accepting reusable skills/plugins without bloating the default prompt budget.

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

See also: [README](README.md) · [Hardware Guide](docs/HARDWARE_GUIDE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Privacy & Security](docs/PRIVACY.md)

# Locode Roadmap

## Our Mission

Locode's goal is to get the **best possible performance and reliability out of ANY open-weight model** — from tiny 1B dense models to large 24B–35B+ and MoE models — **with smaller hardware requirements**. We do that through smart GPU/RAM/MoE offloading, KV cache and flash-attention tuning, tight context and prompt budgeting, zero-VRAM local retrieval, and strict local-first privacy.

> Want to help shape priorities? [Open an issue on GitHub](https://github.com/octavia-23/locode/issues/new) with your GPU/VRAM, system RAM, OS, and the open-weight models or workflows you care about most.

---

## Implemented in the source tree

This inventory describes the source tree. For packaged features, see the [release notes](https://github.com/octavia-23/locode/releases). Verification varies by feature and hardware.

### What we verified

- **Automated checks** cover candidate generation, memory budgets, mixed and split GGUF layouts, recommendations, recovery and benchmark caching.
- **Hardware checks** on one RTX 4050 Laptop GPU (6 GB VRAM, `i5-13420H`, 16 GB DDR4-3200) cover LFM3 1.7B `Q4_K_M`, OLMoE 1B-7B `Q3_K_M`, and Qwen4-35B-A3B GSQ-RCO (`IQ2_S` up to **22.4 tok/s** decode at 8K `q4_0` KV; `IQ3_XXS` up to **17.9 tok/s** with built-in MTP `n=1` at **91.9%** acceptance; verified `q4_0` KV needle recall at **64K / 128K / 256K**). See [Hardware Guide](docs/HARDWARE_GUIDE.md) and [reproduction steps](docs/rtx-4050-tuning.md).
- **Experimental** configurations include larger MoEs, other accelerators and very low-bit variants. A file fitting in combined memory does not guarantee usable generation speed or coding quality.

### Local Inference & Hardware Efficiency
- **Bundled offline Windows runtime:** Pinned Vulkan `llama.cpp` (`b13598`) and Node sidecar with SHA-256 verification, bound to `127.0.0.1` (`--no-webui --offline`), plus support for custom `llama.cpp`/CUDA builds, Strata, Ollama, and OpenAI-compatible endpoints.
- **11-model GGUF catalog & split-shard downloads:** Curated models from 1.7B to 35B-A3B with multi-quant picking, resumable SHA-256 verified downloads, smoothed speed/ETA reporting, and post-download GGUF header validation before rename.
- **Memory estimation & resilient loading:** Optimization modes (`performance`, `balanced`, `low-memory`, `battery-saver`), pre-load RAM/VRAM estimation (weights, KV cache, compute buffer, OS headroom), `q8_0` → `q4_0` → `f16` KV cache fallback ladder, partial GPU offload recovery, GGUF v2/v3 inspection, and hardware-fingerprint-keyed last-known-good config recovery.
- **Adaptive thinking & vision:** Per-request `enable_thinking` and `reasoning_effort` switching via `llama-server` `/props`, automatic single-turn thinking-budget recovery, and `mmproj` vision projector support.
- **Discovery, metrics & diagnostics backends:** Deduplicated local GGUF scanning (Locode, LM Studio, Hugging Face cache, Ollama manifest hints), local-only JSON/CSV performance metrics store, and redacted JSON/Markdown diagnostic bundles.
- **Async native hardware monitor:** Off-UI-thread Rust monitor tracking CPU, RAM, system-wide GPU VRAM (Windows PDH + DXGI fallback), and per-process RAM/VRAM for `Locode`, `Agent`, and `llama-server`.

### Desktop Workspace & UX
- **Explorer & search:** `.gitignore`-aware file tree with lifted expansion state, file/folder CRUD, pinned files, reveal-in-Explorer, and global search & replace with preview-before-apply.
- **Editable code viewer & diffs:** Multi-file tabs with unsaved-close guard, editable CodeMirror (`Ctrl+S` save with optimistic concurrency), folding, Find & Replace, Go to line (`Ctrl+G`), Markdown/image preview, ask-agent-about-selection, and inline/side-by-side diffs with per-hunk accept/reject and `n`/`p` navigation.
- **Git & multi-shell terminal:** Built-in Git panel (status, init, branch switch/create, stage/unstage, commit + AI/fallback commit message generation, stash, log, diff preview) and multi-tab terminal with shell auto-detection (`powershell`, `pwsh`, `cmd`, `git-bash`, `wsl`), local listening-port chips, and send-selection-to-agent.
- **Productivity & chat controls:** Draggable persisted split panes, `Ctrl+Shift+P` command palette, atomic file-backed chat persistence, edit/resend, regenerate, fork, pin, archive, rename, Markdown/JSON export, prompt queueing while busy, `@file`/`@folder`/`/command` mentions, and grouped expandable Agent Activity timelines.
- **Warm-paper light & espresso-ink dark themes** with live context budget meter (`ContextMeter`) fed by backend token accounting.

### Agent Intelligence & Context Efficiency
- **Execution modes:** Switchable `Auto`, `Ask`, `Plan`, `Build`, `Debug`, `Review`, `Refactor`, `Test`, and `Research` modes with task-scoped tool selection.
- **Line-range-aware context engine:** Tracks slice reads and parallel batches without falsely superseding disjoint ranges, truncates oversized files cleanly on line boundaries, and enforces dynamic prompt/context budgets suited to both small and large windows.
- **Multi-strategy editing & verification:** Exact, whitespace-tolerant, contextual anchor, and unified-diff edit fallbacks (preserving CRLF), pre-edit rollback snapshots (`/undo`), automated verification (`tsc`, `npm test`, `pytest`, `py_compile`, `cargo check`), and an offline local-edit evaluation harness (`scripts/local-edit-eval.ts`).

### Security, Reliability & Packaging Hardening
- **Process & IPC hardening:** Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) to prevent orphaned `llama-server`/PTY processes, bounded/rate-limited `stderr` capture on the Rust bridge, decoupled stdin/lifecycle mutexes, async `hardware_stats`, and bounded PDH buffer allocation (`16 MiB` cap).
- **Engine & tool hardening:** Workspace path containment (case-insensitive Windows root checks), safe `execFile` argv execution (no shell interpolation), stripped child env secrets, `extraArgs` denylist on `llama-server`, unredactable sensitive-file blocks across batched reads, secret redaction in `search_code` and tool-call args, hardened `readOnly` and destructive-command filters, and SSRF hardening (IPv6 bracket/hex-mapped/NAT64 checks, DNS pinning, redirect cap, streaming timeout, 2 MB body cap).
- **Windows installer readiness:** Aligned version metadata (`0.2.1`), VC++ runtime bundling (`bundleVCRuntime: true`), embedded WebView2 bootstrapper, per-user NSIS installs preserving user models/chats on upgrade, and automated CI checks on Ubuntu + Windows.

---

## Implemented with limited hardware coverage

- **Startup autotuning.** The managed server compares up to two eligible configurations on a cache miss. Subsequent loads can reuse the last working settings. Users can cancel loading. Results depend on other workloads and the engine build.
- **Tensor-aware memory estimates.** GGUF offsets provide per-layer storage sizes for supported layouts. Runtime allocations, KV cache and headroom still require estimates. Hybrid placement depends on engine support for `--n-cpu-moe`.
- **Model recommendations.** The library, discovery and onboarding share the same fit calculations, including context, quantization, available memory and mode. Before download, architecture information may be incomplete.

- **Runtime flag probing & prefix reuse:** Probing the installed `llama-server --help` capabilities (cached by path/mtime/size) to safely enable `--n-cpu-moe`, `--cache-reuse`, flash attention, KV cache, and opt-in `draft-mtp`/`ngram-mod` speculative decoding flags only when supported, plus ranked memory-safe candidate autotuning.
- **Optional pluggable Strata adapter:** Discovers an installed `Strata` runtime (`LOCODE_STRATA_SERVER` or `<dataDir>/runtimes/strata`), enforces a RAM/commit headroom gate so tight 16 GB Windows systems stay on faster `llama.cpp` mmap, applies Turing (`sm_75`) flags automatically, supports pack preparation and managed `serve/server.py` launching with automatic fallback to `llama-server`.
- **Zero-VRAM local vector & hybrid search:** Pure-TypeScript incremental search index (`LocalVectorIndex` + `semantic_search` tool) combining BM25, sparse hashed character-trigram TF-IDF cosine similarity, and optional pluggable embeddings with RRF fusion — using **0 MB GPU VRAM** and excluding `.gitignore` and sensitive files.
- **Prompt, rules & memory management UI:** Dedicated Prompt Manager for reusable templates (with `{{file}}`, `{{selection}}`, `{{diff}}`, `{{cwd}}` variables), editable `LOCODE.md`/`AGENTS.md` rules with live token overhead counts, and `ProjectMemory` inspection/cleanup.
- **Editable plan approval & verification panel:** Interactive plan editor (edit/add/remove/reorder steps, Approve & Run / Revise / Cancel), live step progress bar, structured verification report (new vs pre-existing failures), and clickable Problems file/line navigation.

---

## Near-Term (Public Windows Beta)

- **Real-hardware benchmark sweep:** Live token speed, VRAM/RAM footprint, and task-completion benchmarks across low-VRAM (4–8 GB), mid-range (12–16 GB), high-VRAM (24 GB+), and CPU-only machines spanning 1B–35B dense and MoE models.
- **Published benchmark table:** Reproducible, apples-to-apples speed and coding-reliability numbers in the repository docs.
- **Clean-machine installer QA:** Fresh Windows 10/11 VM verification covering install, first-run onboarding, WebView2 bootstrap, VC++ runtime loading, upgrade preserving local models/chats, and clean uninstall.
- **Code signing, auto-updater & rollback:** Authenticode signing for Windows releases, signed in-app updater checks, and safe downgrade/rollback handling.

---

## Future / Under Exploration

- **Optional dense neural embeddings:** Plug-in local embedding backends for users who want neural semantic retrieval on top of the zero-VRAM hybrid index.
- **LSP integration:** Go-to-definition, references, rename, and real-time language diagnostics wired into both the editor and agent loop.
- **Git worktrees & PR workflows:** Parallel isolated agent tasks on separate worktrees, PR drafting, and review comment triage.
- **MCP management UI:** Visual server discovery, configuration, health status, and per-tool permissions for Model Context Protocol servers inside the desktop app.
- **Independent runtime updates:** Update bundled `llama.cpp` (Vulkan/CUDA/ROCm/CPU) builds independently from desktop app releases.
- **Speculative decoding & persistent prompt cache:** Draft-model acceleration and cross-restart KV/slot caching to cut TTFT further on large workspaces.
- **Cross-platform desktop builds:** Linux (Vulkan/ROCm/CUDA) and macOS (Apple Silicon Metal) desktop installers alongside Windows x64.
- **Multi-model routing:** Automatic delegation between fast local helper models, larger reasoning/coding models, and optional cloud fallbacks based on task complexity and hardware headroom.

---

## Feedback & Hardware Reports

Locode improves fastest with real-world reports. If you hit an OOM, slow prompt processing, or a quirk with a specific GGUF model, please [open an issue](https://github.com/octavia-23/locode/issues/new) and include:

- GPU model & VRAM (or CPU-only) and system RAM
- OS version & backend (`Vulkan`, `CUDA`, `CPU`, or `Ollama`)
- Model name, quantization, and context window
- Redacted diagnostic bundle export (when available)

See also: [README](README.md) · [Hardware Guide](docs/HARDWARE_GUIDE.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Privacy & Security](docs/PRIVACY.md)

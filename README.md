# Locode

Locode is a local-first AI coding agent designed for running open-weight models — from compact 1B models to larger MoE models — on modest consumer hardware (including 6 GB VRAM laptops). Available as both a **Windows desktop app** (Tauri + Rust + bundled Vulkan `llama.cpp`) and a **terminal CLI**, it pairs GPU/RAM offloading, KV cache tuning, context budgeting, and local-first privacy with multi-strategy file editing, approval gates, pre-edit rollback snapshots, automated verification, and live hardware telemetry (plus optional cloud APIs).

See **[ROADMAP.md](ROADMAP.md)** for what has shipped, what is in progress, and what is planned next.

[![Release](https://img.shields.io/github/v/release/octavia-23/locode?color=ed6231&label=Desktop)](https://github.com/octavia-23/locode/releases/tag/v0.5.0)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.0+-blue.svg)](https://www.typescriptlang.org/)
[![Rust](https://img.shields.io/badge/Tauri%20%2B%20Rust-Desktop-orange.svg)](https://tauri.app/)
[![Tests: 417 Passing](https://img.shields.io/badge/Tests-417%20Passing-brightgreen.svg)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<p align="center">
  <img src="docs/screenshots/desktop-dark-home.png" alt="Locode Desktop in espresso dark mode with Spark X2.6 4B loaded at 64K context" width="900">
</p>

---

## Screenshots

### Writing & verifying code with a local 4B model
Running `Spark X2.6 4B` locally on an RTX 4050 Laptop GPU (`Vulkan`, `64K` context) inspecting and fixing `windows/src/core/protocol.cpp` (`parseNumber()` handling `nan`, `inf`, and overflow + adding `<cerrno>` / `<cmath>`), with collapsible reasoning, approval-gated `edit_file` calls, and live prefill/generation speed metrics (**1392.9 tok/s prefill · 48.1 tok/s gen**):

<p align="center">
  <img src="docs/screenshots/desktop-dark-coding.png" alt="Locode Desktop live coding session with Spark X2.6 4B showing reasoning, tool calls, and token speeds" width="900">
</p>

### Light mode (warm paper)
<p align="center">
  <img src="docs/screenshots/desktop-light-home.png" alt="Locode Desktop in warm-paper light mode" width="900">
</p>

### Local models, native hardware monitor & custom inference engine
| Local Models & Vision (`mmproj`) | Hardware Monitor (Rust + Windows PDH) |
| :---: | :---: |
| <img src="docs/screenshots/desktop-models.png" alt="Locode Models panel with hardware detection, context switcher, and mmproj vision support" width="440"> | <img src="docs/screenshots/desktop-hardware.png" alt="Locode native Rust Hardware Monitor showing live CPU, RAM, RTX 4050 VRAM, and llama-server process VRAM" width="440"> |

<p align="center">
  <img src="docs/screenshots/desktop-engine.png" alt="Locode Inference Engine settings modal for llama.cpp, CUDA builds, Strata, KV cache, GPU layers, and extra flags" width="600">
</p>

---

## What's Inside

- **Zero-setup local desktop app (Windows x64):** Download [`Locode_0.5.0_x64-setup.exe`](https://github.com/octavia-23/locode/releases/tag/v0.5.0) — ships with Node and a pinned Vulkan `llama.cpp` (`b13598`) runtime. No Ollama required.
- **8-model GGUF catalog with multi-quant picker & split-GGUF downloads:** Verified SHA-256 resumable downloads across 8 curated models (`LFM3 1.7B`, `Spark X2.6 4B`, `Qwen3.5 4B`, `Gemma 4 E4B`, `Qwen3.5 9B`, `Inkling 2 Mini`, `Muse Glimmer 1.5 30B`, `Qwen4 35B A3B`) with hardware-aware fit labels (`Fits VRAM`, `Tight VRAM`, `RAM offload`, `Very tight`), multi-part shard support, or **Open GGUF** for any local file.
- **Vision projector support (`mmproj`):** Auto-detects matching `mmproj*.gguf` files or lets you attach one manually for multimodal prompts in chat.
- **Adaptive thinking levels:** Queries `llama-server`'s `/props` (`chat_template_caps`) and switches per-request `enable_thinking` and `reasoning_effort` (`Off`, `Min`, `Low`, `Med`, `High`, `XHigh`, `Max`) with zero server reload. Streams live reasoning cleanly and automatically disables thinking for one recovery turn if a model exhausts its output budget inside reasoning.
- **Context window, KV precision & speed telemetry:** Switch between `Auto`, `4K`, `8K`, `16K`, `32K`, `64K`, `128K`, and `256K` context windows with `Auto` / `q8_0` / `q4_0` / `f16` KV cache selection right in the Models dialog, and inspect per-turn **prefill** and **generation** speeds (`tok/s`).
- **Custom inference engines:** Swap the bundled `llama.cpp` binary for a CUDA build, **Strata**, or any OpenAI-compatible server URL, and tune device, GPU layers (`-ngl`), KV cache (`f16`/`q8_0`/`q4_0`), threads (`-t`), reasoning ceiling, and extra CLI flags.
- **Lightweight Rust hardware monitor:** Tracks host CPU, RAM, system-wide GPU dedicated VRAM (via Windows PDH), and exact per-process VRAM/RAM for `Locode`, `Agent`, and `llama-server` with a wider, cleaner layout and readable process names. Polls asynchronously off the UI thread only while open, and Windows uses a Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) to prevent orphaned worker/server processes on exit.
- **Optimization modes & resilient loading:** Choose `performance`, `balanced`, `low-memory`, or `battery-saver` presets with pre-load memory estimation (weights + KV cache + compute buffer + OS headroom), GGUF v2/v3 header & split-shard validation, partial GPU offload & automatic recovery ladder, and hardware-fingerprint-keyed last-known-good config persistence. Downloads report smoothed speed/ETA and validate GGUF headers after SHA-256 verification before renaming into place.
- **Full desktop workspace:**
  - **Explorer & Search:** `.gitignore`-aware file tree with lifted expansion state, file/folder CRUD, pinned files, reveal-in-Explorer, and global search & replace with preview-before-apply.
  - **Editable Code Viewer & Diffs:** Multi-file tabs with unsaved-close guard, editable CodeMirror (`Ctrl+S` save with optimistic concurrency), code folding, Find & Replace, Go to line (`Ctrl+G`), Markdown/image preview, ask-agent-about-selection, and inline/side-by-side diffs with per-hunk accept/reject and navigation (`n`/`p`).
  - **Git & Multi-Shell Terminal:** Built-in Git panel (status, branch switch/create, stage/unstage, commit, stash, recent log, diff preview) and multi-tab terminal with shell auto-detection (`powershell`, `pwsh`, `cmd`, `git-bash`, `wsl`), port detection, and send-selection-to-agent.
  - **Productivity & Chat Controls:** Draggable persisted split panes, `Ctrl+Shift+P` command palette, file-backed atomic chat persistence, edit/resend, regenerate, fork, pin, archive, rename, export (Markdown/JSON), prompt queue while busy, `@file` / `@folder` / `/command` mentions, and grouped expandable Agent Activity timelines.
- **Local discovery, metrics & diagnostics modules:** Backend helpers for scanning existing local GGUF folders (Locode, LM Studio, Hugging Face cache, plus Ollama manifest hints) with deduplication, local-only JSON/CSV performance metrics storage, and redacted JSON/Markdown diagnostic bundles.
- **v0.2.0 polish:** Automatically selects `q8_0` KV cache on 4–8 GB dedicated GPUs at `>=16K` context (with automatic `f16` GPU retry before CPU fallback), fixes single-file `search_code` targeting, aligns `verification_completed` journal summaries and categories with the exact run status, and refines the Hardware Monitor modal spacing and labels.
- **Warm-paper light & espresso-ink dark themes:** Respects system preference or toggles between light and dark palettes.
- **Reliable agent harness:**
  - **Multi-strategy editing:** Exact, whitespace-tolerant, contextual line-anchor, and unified-diff fallbacks while preserving CRLF line endings on Windows.
  - **Line-range-aware context engine:** Tracks snake_case `start_line`/`end_line` slices and parallel tool batches so disjoint reads are never falsely marked `[Superseded]`, and truncates oversized source files cleanly on line boundaries without collapsing middle lines.
  - **Approval gates & rollback:** Enforces `Ask first` confirmation before file edits and risky shell commands, with workspace path containment and pre-edit snapshots for `/undo`.
  - **Automated verification:** Integrates with `tsc`, `npm test`, `pytest`, `py_compile`, and `cargo check`, feeding filtered diagnostics back into the next turn.

---

## Architecture

```text
                       Locode Desktop (Tauri / Rust / React)
                        ├── Native Hardware Monitor (PDH VRAM)
                        └── Node Agent Sidecar (managed llama.cpp)
                                      │
                           ┌──────────┴──────────┐
                           │   Core Agent Loop   │   ◄── Terminal CLI (`locode`)
                           └──────────┬──────────┘
                                      │
                    ┌─────────────────┴─────────────────┐
                    │  Context Engine & Memory          │
                    │  (repo map, slice-aware pruning,  │
                    │   line-boundary file truncation)  │
                    └─────────────────┬─────────────────┘
                                      │
                    ┌─────────────────┴─────────────────┐
                    │  LLM Streaming & Thinking Control │
                    │  (llama.cpp / Groq / Gemini /     │
                    │   Claude / OpenAI / OpenRouter)   │
                    └─────────────────┬─────────────────┘
                                      │
                         Tool Calls Requested?
                          ┌───────────┴───────────┐
                        [Yes]                    [No]
                          │                       │
                          ▼                       ▼
     ┌────────────────────────────────┐  ┌──────────────────┐
     │ Stagnation & Recovery Guard    │  │ Session Memory   │
     │ (cycle detection, thinking     │  │ & Journal Saved  │
     │  budget fallback on length)    │  └──────────────────┘
     └────────────────┬───────────────┘
                      ▼
     ┌────────────────────────────────┐
     │ Permission & Sandbox Pipeline  │
     │ - Path containment check       │
     │ - Ask first / Auto approve     │
     │ - Pre-edit snapshot recorded   │
     └────────────────┬───────────────┘
                      ▼
     ┌────────────────────────────────┐
     │ Verification & Fast-Lint Gate  │
     │ (tsc, npm test, pytest, cargo) │
     └────────────────────────────────┘
```

---

## Supported Providers

Locode runs local-first with the bundled **llama.cpp** runtime (`.gguf` models with custom binary/flags, `mmproj` vision, and `/props` thinking levels) and external **Ollama** servers. Major cloud API providers (Groq, Google Gemini, Anthropic, OpenAI, OpenRouter) and custom OpenAI-compatible endpoints are also supported via API key.

---

## Getting Started

### Desktop App (Windows x64)

Download the pre-built installer from [GitHub Releases (`v0.5.0`)](https://github.com/octavia-23/locode/releases/tag/v0.5.0):

- **Installer:** `Locode_0.5.0_x64-setup.exe` (`SHA256SUMS.txt` attached to each GitHub Release)

See [desktop/README.md](desktop/README.md) for building the desktop app from source.

### CLI from Source

#### Prerequisites
- [Node.js](https://nodejs.org/) v20 or higher (v22.12+ recommended for desktop builds)
- An API key for cloud providers, or a local `.gguf` / `llama-server` / Ollama runtime

#### Install & Build
```bash
git clone https://github.com/octavia-23/locode.git
cd locode
npm install
npm run build
```

#### Configuration
Create a `.env` file in the workspace or `~/.locode/.env`:

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY="your-gemini-key"
ANTHROPIC_API_KEY="your-anthropic-key"
GROQ_API_KEY="your-groq-key"
OPENAI_API_KEY="your-openai-key"
OPENROUTER_API_KEY="your-openrouter-key"

# Optional defaults
LOCODE_PROVIDER="groq"
LOCODE_MODEL="qwen/qwen3.8-27b"
```

Environment loading order: workspace `.env` → `~/.locode/.env` → system environment variables.

---

## CLI Usage

```bash
# Interactive mode
npm start
# or:
node dist/cli.js

# Autonomous / non-interactive mode
node dist/cli.js --auto "Fix failing tests in tests/auth.test.ts"
```

### Command Line Options

```text
Usage: locode [options] [prompt...]

Arguments:
  prompt                     Initial instruction to execute

Options:
  -p, --provider <type>      Provider: gemini | anthropic | apinex | openai | openrouter | groq | nim | llamacpp | ollama
  -m, --model <name>         Model identifier
  -c, --ctx <size>           Context window override (e.g. 16k, 32k, 64k, 128k, 262k)
  -y, --yes, --auto          Auto-approve tool executions without manual confirmation
  -f, --file <path>          Read instructions from a text or markdown file
  -d, --dir <path>           Set target workspace directory (default: current working directory)
  --profile <name>           Inference profile: ultra-context | performance | large-context | balanced
  --api-base <url>           Base URL for OpenAI-compatible endpoints
  --api-key <key>            API key override
  --host <url>               Ollama host URL (default: http://127.0.0.1:11434)
  --model-path <path>        Path to local .gguf model file for llama.cpp
  -h, --help                 Display CLI help
  -V, --version              Output version number
```

### REPL Commands

| Command | Description |
| :--- | :--- |
| `/key [key]` | Configure API key with automatic provider identification & model discovery |
| `/provider [name]` | Switch provider interactively |
| `/model [name]` | Change active model |
| `/auto` | Toggle auto-approval mode |
| `/verify [cmd]` | Run project linters or test commands |
| `/undo` | Roll back workspace changes to the state before the last agent turn |
| `/diff` | Display uncommitted git changes generated by the agent |
| `/commit [msg]` | Stage changes and create a git commit |
| `/stats` | View token usage, duration, and generation speed metrics |
| `/context [size]` | Set context window limit (e.g. `16k`, `64k`, `128k`) |
| `/profile [name]` | Switch local inference profile (`ultra-context`, `performance`, `balanced`) |
| `/hardware` | Display host CPU, GPU, and VRAM telemetry |
| `/mcp` | List connected Model Context Protocol (MCP) servers and tools |
| `/tools` | List registered internal agent tools |
| `/memory` | Inspect persisted session memory for the workspace |
| `/clear` | Clear active conversation history |
| `/help` | List available commands |
| `/exit` | Exit the application |

---

## Security Model

- **Path Containment:** File tools validate paths via `resolveSafePath` and case-insensitive Windows root checks, blocking traversal, escaping symlinks, Alternate Data Streams, reserved device names, and `.git` internals.
- **Offline-Only Local Engine:** Managed `llama-server` binds exclusively to `--host 127.0.0.1` with `--no-webui --offline`, and dangerous `extraArgs` overrides (`--host`, `--port`, `--webui`, `--no-offline`, `--log-file`, etc.) are blocked.
- **Approval Gates & Safe Execution:** Mutating tools and high-risk shell commands require explicit approval unless `Auto approve` / `--auto` is enabled. Git, Explorer reveal, and port detection use `execFile` with explicit argv arrays (no shell interpolation), and spawned command environments strip sensitive API keys and tokens.
- **Pre-Execution Snapshots:** Records file states before edits so changes can be rolled back with `/undo` or per-hunk controls.
- **Secret Redaction & Command Filtering:** Blocks unredactable sensitive files (`.env`, `*.key`, credentials) across all batched read paths, redacts secrets in `search_code` and tool-call arguments, enforces `readOnly` mutator checks, and filters destructive POSIX/Windows commands.
- **SSRF & Network Validation:** Web tools normalize bracketed IPv6 hostnames, block loopback/private/hex-mapped/NAT64/metadata endpoints, pin DNS lookups, cap redirects (5), enforce streaming timeouts, and cap response bodies at 2 MB.

See **[docs/PRIVACY.md](docs/PRIVACY.md)** for the complete privacy and security breakdown.

## Documentation

- **[ROADMAP.md](ROADMAP.md)** — Mission, shipped features, active work in progress, Windows beta milestones, and future exploration.
- **[docs/HARDWARE_GUIDE.md](docs/HARDWARE_GUIDE.md)** — Hardware fit tiers, optimization modes, memory estimation & OS headroom, recovery ladder, GGUF verification, and local model discovery.
- **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)** — Fixes for OOM errors, blocked `extraArgs`, invalid/split GGUFs, download resume/checksum failures, Windows PTY issues, orphaned server cleanup, and diagnostic exports.
- **[docs/PRIVACY.md](docs/PRIVACY.md)** — Offline-only local inference defaults, desktop sandbox boundaries, workspace containment, secret redaction, SSRF protections, and diagnostic redaction rules.

---

## Security & Sandbox Limitations

- **Approval gates apply to subagents:** `SubagentRunner` inherits the parent's `autoApprove` policy and approval prompt handler and fails closed when approval is unavailable.
- **No OS shell sandbox on Windows:** On Linux/macOS, `run_command` wraps commands in `bwrap` / `sandbox-exec` when available. **On Windows, commands run unsandboxed** with your user account's permissions (with sensitive env vars stripped).
- **Command filtering is defense-in-depth, not a sandbox:** Regex and token checks block known-destructive commands (disk formatting, `rm -rf /`, `r\m -rf ~`, `find ~ -delete`, `dd ... of=/dev/...`) and prompt on high-risk operations (`git push -f`, etc.), but pattern matching cannot completely secure an arbitrary shell. **Prefer Ask-first mode** when working on important repositories or running untrusted prompts.
- **Secret redaction:** `view_file` and `run_command` redact known secret patterns (including API keys, Stripe keys, private keys, bearer tokens, and credentialed database URLs) before returning output to the model, though redaction is best-effort.

---

## Testing

```bash
# Run full unit and integration test suite (417 passed, 3 skipped live-web tests)
npm test

# Run full CI-matching verification (typecheck, build, test, sidecar, desktop, Rust)
npm run verify

# Typecheck core package
npm run typecheck

# Build CLI distribution bundle
npm run build

# Offline local-edit eval smoke check (4/4 passing)
npx tsx scripts/local-edit-eval.ts --offline
```

For desktop development and bundling:

```powershell
Set-Location desktop
npm run build                      # tsc --noEmit && vite build
npm run tauri -- build --no-bundle # builds locode-desktop.exe
Set-Location src-tauri
cargo test --locked                # 7/7 Rust tests (Job Object, stderr reader, PDH bounds)
```

---

## License

MIT License. Copyright (c) 2026 Akshat Yadav (see [LICENSE](LICENSE)).

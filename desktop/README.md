# Locode Desktop

The Tauri desktop app shares the same core agent loop as the CLI. On Windows x64 it ships with Node and a pinned Vulkan build of `llama.cpp` (`b13598`). Model weights are downloaded separately or loaded from any local `.gguf` file.

## Run from source

Requires Node 22.12+, npm, Rust with the MSVC toolchain, Visual Studio C++ build tools, WebView2, and Windows `tar`.

```powershell
npm ci
Set-Location desktop
npm ci
npm run tauri -- dev
```

For a release binary, run `npm run tauri -- build --no-bundle` inside `desktop/`. Keep `src-tauri/target/release/locode-desktop.exe` next to its generated `agent` directory. The first build downloads and verifies the pinned `llama.cpp` archive; later builds reuse the cached archive.

## Features

- **Models & Vision:** Open **Models** to see detected CPU, RAM, GPU, and recommended context size. Download from 8 verified catalog models (`LFM3 1.7B`, `Spark X2.6 4B`, `Qwen3.5 4B`, `Gemma 4 E4B`, `Qwen3.5 9B`, `Inkling 2 Mini`, `Muse Glimmer 1.5 30B`, `Qwen4 35B A3B`) with multi-quant pickers, hardware-aware fit labels, multi-part split-GGUF support, SHA-256 verification, and resume into `%LOCALAPPDATA%\dev.locode.desktop\models` — or click **Open GGUF** to load a compatible local model in place. Attach a matching `mmproj*.gguf` vision projector for multimodal prompts.
- **Context, KV Precision & Thinking Levels:** Pick `Auto`, `4K`, `8K`, `16K`, `32K`, `64K`, `128K`, or `256K` context windows alongside `Auto`, `q8_0`, `q4_0`, or `f16` KV cache precision. Thinking levels (`Off`, `Min`, `Low`, `Med`, `High`, `XHigh`, `Max`) adapt to `llama-server`'s `/props` (`chat_template_caps`) and switch per request without reloading the model.
- **Inference Engine Settings:** Click the bottom-left engine button (`llama.cpp`) to choose **Backend engine** (`Auto`, `llama.cpp`, or optional `Strata`), swap the server binary (e.g. a CUDA `llama.cpp` build), point at an external OpenAI-compatible server URL, enable opt-in **Speculative decoding** (`MTP built-in draft` or `n-gram self-draft`), or tune device, GPU layers (`-ngl`), KV cache (`f16`/`q8_0`/`q4_0`), threads (`-t`), reasoning ceiling, and extra flags.
- **Hardware Monitor:** Click **Hardware** in the sidebar to view live CPU, RAM, system-wide GPU dedicated VRAM (Windows PDH), and per-process RAM/VRAM usage for `Locode`, `Agent`, and `llama-server` in a cleaner, wider layout with readable labels (e.g. `WebView2`). Polls asynchronously off the UI thread every 1.5s only while open.
- **Optimization, Discovery & Safety:** Backend modules support `performance` / `balanced` / `low-memory` / `battery-saver` presets, pre-load memory estimation with OS headroom reservation, hardware-fingerprint-keyed last-known-good config recovery, GGUF v2/v3 header & split-shard validation, download speed/ETA reporting, read-only local model discovery (Locode, LM Studio, Hugging Face cache), local metrics history, redacted JSON/Markdown diagnostic bundles, and Windows Job Object cleanup (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).
- **v0.4.0 Highlights:** Opt-in `ngram-simple` lookup decoding (up to `58.2 tok/s` on repeated edits with `+36 MiB` VRAM), static-first KV prefix + sorted tool schemas + `id_slot: 0` pinning, `ReviewSession` read-only review mode, relaxed `balanced` defaults, `--n-cpu-moe` UI override, `Hallucination guard` (`Strict` skips `q4_0` KV fallback), and hiding standalone `ngram` tables in **Scan local**.
- **Appearance:** Supports warm-paper light mode and espresso-ink dark mode (follows system preference by default, configurable in **Settings**).

## Documentation

- **[Hardware & Optimization Guide](../docs/HARDWARE_GUIDE.md)** — fit tiers, optimization modes, memory estimation & OS headroom, recovery ladder, and local model discovery.
- **[Troubleshooting](../docs/TROUBLESHOOTING.md)** — OOM recovery, blocked `extraArgs`, invalid/split GGUFs, download resume/checksum issues, PTY errors, and diagnostic exports.
- **[Privacy & Security](../docs/PRIVACY.md)** — offline-only `llama-server`, desktop CSP/IPC boundaries, workspace containment, secret redaction, and SSRF protections.

## Quick start and edits

First launch suggests a model based on detected memory. Open **Quick start** again from the sidebar to run Pocket Cart, Daybreak or Trail Notes. Each creates a new folder under `%LOCALAPPDATA%\dev.locode.desktop\Demos` and starts a guided task with the selected provider. The first task limits tool access to viewing and editing the sample file and asks before writing. Locode compares the result with the expected file. Subsequent messages use regular chat permissions.

Proposed edits appear as inline diffs. The status reflects the tool result. Large diffs may be abbreviated, and files over 2 MB or marked sensitive skip the inline preview. Expand tool details to inspect the request.

Use the lightning button or **Settings → Fast mode** to shorten local prompts and request thinking off. Guided local demos do this automatically. Actual speed depends on model behavior and the number of tool attempts. Add `--fast` to the live check below to compare.

## Verify

Run `npm test` from the repository root for the automated suite.

For a live check on Windows, prepare the desktop agent and download the default LFM3 or Spark quantization in Models. From the repository root run either command.

```powershell
node --import tsx scripts/local-edit-eval.ts lfm
node --import tsx scripts/local-edit-eval.ts spark
```

The check starts a separate CPU server with an 8K context and thinking disabled. It asks the model to read and fix a temporary JavaScript file. The expected result is an exact one-character edit that preserves the other export. The final JSON includes the tool sequence, prompt tokens per request and elapsed time after model loading. This is a smoke test for tool use, not a measure of general coding ability.

## Desktop workspace

Open a project, then use **Files** (`Ctrl+Shift+E`) to browse, toggle `.gitignore` visibility, create/rename/move/delete entries, pin files, reveal in Explorer, or run global **Search & Replace** (with preview before apply). Opening files creates **multi-file tabs** in an editable CodeMirror editor with `Ctrl+S` save (optimistic concurrency checks), code folding, Find & Replace, Go to line (`Ctrl+G`), Markdown/image preview, and **Ask agent about selection**.

**Activity** shows grouped, expandable agent tool steps and file links scoped to the active conversation. **Changes** collects agent patches across conversations with inline and side-by-side diff views, per-hunk Accept/Reject, and hunk navigation (`n`/`p`). The **Git** panel supports status, branch switching/creation, stage/unstage, commit, stash, recent commit log, and diff preview. Use **Ctrl+Shift+P** for the command palette, drag split-pane dividers to resize panels, and manage conversations with edit/resend, regenerate, fork, pin, archive, rename, export (Markdown/JSON), prompt queueing, and `@file`/`@folder`/`/command` mentions. Chats persist atomically to the app data directory (`chats.json`) rather than `localStorage`.

Undo and Restore require a saved snapshot for the edit. Undoing a new file removes it. Locode checks the current file against the expected contents before applying a restore (with case-insensitive Windows root matching). Snapshots contain the original and edited text in the app data snapshots directory. Files flagged as sensitive are excluded. Older previews, shell commands and edits made outside Locode have no snapshots.

On Windows x64, Ctrl + backtick opens the integrated multi-tab terminal with auto-detected shells (`powershell`, `pwsh`, `cmd`, `git-bash`, `wsl`), listening dev-server port detection, and **Send to agent** / **Explain**. Hiding the panel keeps live sessions running; closing or exiting terminates PTYs cleanly. Commands run with your user permissions (with sensitive API-key/secret env vars stripped), independently of agent tool approvals.

## Automatic inference profile

After a local model loads, Locode measures prompt processing and generation with fixed synthetic code. It reuses results for up to 30 days for the same model, hardware and runtime configuration. Hardware lets you rerun the check or return to automatic mode. Below 400 prompt tokens/s or 18 generated tokens/s, automatic mode selects the lighter prompt profile. These thresholds are heuristics. The test does not sweep GPU offload settings or measure answer quality.

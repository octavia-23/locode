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

- **Models & Vision:** Open **Models** to see detected CPU, RAM, GPU, and recommended context size. Download from 11 verified catalog models (`LFM3 1.7B`, `Spark X2.6 4B`, `Qwen3.5 4B`, `Gemma 4 E4B`, `Qwen3.5 9B`, `Gemma 4 12B`, `Ministral 3 14B`, `Inkling 2 Mini`, `Muse Glimmer 1.5 30B`, `Qwen3-Coder 30B-A3B`, `Qwen4 35B A3B`) with multi-quant pickers, hardware-aware fit labels, multi-part split-GGUF support, SHA-256 verification, and resume into `%LOCALAPPDATA%\dev.locode.desktop\models` — or click **Open GGUF** to load a compatible local model in place. Attach a matching `mmproj*.gguf` vision projector for multimodal prompts.
- **Context & Thinking Levels:** Pick `Auto`, `4K`, `8K`, `16K`, `32K`, `64K`, or `128K` context windows. Thinking levels (`Off`, `Min`, `Low`, `Med`, `High`, `XHigh`, `Max`) adapt to `llama-server`'s `/props` (`chat_template_caps`) and switch per request without reloading the model.
- **Inference Engine Settings:** Click the bottom-left engine button (`llama.cpp`) to swap the server binary (e.g. a CUDA `llama.cpp` build or **Strata**), point at an external OpenAI-compatible server URL, or tune device, GPU layers (`-ngl`), KV cache (`f16`/`q8_0`/`q4_0`), threads (`-t`), reasoning ceiling, and extra flags.
- **Hardware Monitor:** Click **Hardware** in the sidebar to view live CPU, RAM, system-wide GPU dedicated VRAM (Windows PDH), and per-process RAM/VRAM usage for `Locode`, `Agent`, and `llama-server` in a cleaner, wider layout with readable labels (e.g. `WebView2`). Updates every 1.5s only while open.
- **v0.2.0 Highlights:** Auto-selects `q8_0` KV cache on 4–8 GB dedicated GPUs at `>=16K` context (with automatic `f16` GPU retry before CPU fallback), fixes single-file `search_code` calls, reports accurate verification status summaries, and improves Hardware Monitor readability.
- **Appearance:** Supports warm-paper light mode and espresso-ink dark mode (follows system preference by default, configurable in **Settings**).

## Verify

Run `npm test` from the repository root (292 tests covering agent loop, context slicing, thinking recovery, sampling defaults, tool guards, and multi-quant/split-GGUF model loading).

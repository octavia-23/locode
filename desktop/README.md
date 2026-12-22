# Locode Desktop

The Tauri app uses the same agent loop as the CLI. On Windows x64 it ships with Node and a pinned Vulkan build of llama.cpp. The model weights are downloaded separately.

## Run from source

Use Node 22.12 or later, npm, Rust with the MSVC toolchain, Visual Studio C++ build tools, WebView2 and Windows tar. From the repository root run

```powershell
npm ci
Set-Location desktop
npm ci
npm run tauri -- dev
```

For a release build run `npm run tauri -- build --no-bundle` inside this directory. Keep `src-tauri/target/release/locode-desktop.exe` next to its generated `agent` directory. The first build downloads and verifies the pinned llama.cpp archive. Later builds can reuse the cached archive.

## Run a local model

Open **Models** to see the hardware detected at startup. A machine with at least 8,000 MiB RAM and 4,608 MiB free dedicated GPU memory gets a Spark X2.6 4B recommendation. A machine with at least 12,000 MiB RAM and 6,500 MiB available RAM also qualifies. Smaller budgets favor LFM3 1.7B. These estimates do not guarantee performance or that a particular file will fit.

- **Download** fetches the Q4_K_M file from Hugging Face, verifies its SHA-256 checksum and starts the model. **Resume** continues a partial download. Files are stored in `%LOCALAPPDATA%\dev.locode.desktop\models`.
- **Open GGUF** runs a compatible local text model in place. Keep the file at that path for automatic startup. Use trusted sources. A valid GGUF header alone cannot guarantee support for its architecture, chat template or tool calls.
- **Ready** means the server reports the selected alias. Select a project and send a message. Locode uses a loopback port starting at 8081 and retries on CPU if GPU startup fails.
- **Unload** stops the server and releases memory. The selection is remembered for the next message or app launch. Closing the app stops its server. **Other providers** opens the existing provider settings.

## Verify

Run `npm test` from the repository root for the agent and model tests. The model download tests use tiny fixtures. For a live check, load each catalog model, ask for a short reply in an empty project and confirm the selection survives a restart. Check that the server exits after unloading.

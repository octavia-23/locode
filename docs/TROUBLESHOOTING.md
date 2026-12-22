# Locode Troubleshooting

Actionable fixes for common Windows and local inference issues in Locode.

## Out of Memory (OOM) or GPU Allocation Failures

Symptoms: `vk::ErrorOutOfDeviceMemory`, `CUDA_ERROR_OUT_OF_MEMORY`, `failed to allocate`, `bad_alloc`, or repeated retries during model load.

Fixes:
1. Switch **Optimization Mode** to **`low-memory`** (uses `q4_0` KV cache, `512/128` batch/ubatch, flash attention on, and larger OS headroom).
2. Lower the **context size** or leave it on **Auto** so the recovery ladder can reduce context (`16K -> 8K -> 4K`) when needed.
3. Choose a smaller **quant** (e.g. `Q4_K_M` instead of `Q8_0`, or a smaller model that rates `gpu` / `ram` instead of `heavy`).
4. If you pinned `nGpuLayers`, `cacheTypeK`/`cacheTypeV`, or `context`, clear those overrides so automatic partial GPU offload and KV fallback can run.
5. Close VRAM-heavy apps (browsers with hardware acceleration, games, other local LLM servers) and retry.
6. If a previously working setup regressed after a driver or model update, clear its saved working config (`clearLastWorkingConfig`).

## Blocked `extraArgs` Error

Symptom: `Disallowed engine flag(s) in extraArgs: ...`

Locode blocks flags that would override local-only isolation, port binding, TLS/API keys, model paths, WebUI exposure, or arbitrary log-file writes:
- Value flags: `--host`, `--port`, `--api-key`, `--api-key-file`, `--ssl-key-file`, `--ssl-cert-file`, `--cors-allow-origins`, `--webui-config`, `--webui-config-file`, `--log-file`, `--path`, `--model`, `-m`, `--alias`, `-a`, `--mmproj`, `--model-url`, `--hf-repo`, `--hf-file`
- Boolean flags: `--webui`, `--no-offline`, `--webui-mcp-proxy`

Fix: Remove the listed flag(s) from your custom `extraArgs` setting. Use Locode's dedicated model, context, device, thread, and KV cache controls instead.

## Invalid, Corrupt, or Split GGUF Errors

- **`Choose a GGUF file.`**: The file does not end with `.gguf`.
- **`Invalid or unsupported GGUF header.`**: The file is not a GGUF v2+ file, is corrupted, or is an HTML/error page saved with a `.gguf` extension. Re-download the model.
- **`Truncated GGUF header` / `Corrupt GGUF header counts`**: The file is incomplete or damaged. Check disk space and re-download.
- **`This is split GGUF shard N of M. Select shard 1...`**: Always open shard `00001-of-0000M.gguf` — `llama-server` loads the remaining shards automatically.
- **`Missing split GGUF shard(s): ...`**: All shards of a split model must live in the same folder with exact sibling filenames.
- **`That file is a vision projector (mmproj), not a standalone model.`**: Open the main text/VLM `.gguf` first, then attach the `mmproj` file as its vision projector.

## Flash Attention Errors

Symptom: `flash attention unsupported` / load fails immediately with `-fa on`.

- When flash attention fails, Locode classifies the error as `flash_attn` and automatically disables `-fa` for the remaining recovery attempts (unless `-fa`/`--flash-attn` was explicitly pinned in `extraArgs`).
- Note that quantized KV caches (`q8_0`, `q4_0`, `q5_1`, `q5_0`) require flash attention on `llama.cpp`; if your GPU driver rejects flash attention, switch KV cache to `f16` (or CPU mode).

## Download Resume, Disk Space & Checksum Failures

- **`Free up disk space before downloading (...)`**: Locode reserves a small safety margin (`min(256 MiB, 2% of remaining download bytes)`) so downloads do not fill your OS drive to zero bytes. Free space and retry — existing `.part` bytes are kept and resumed.
- **`Model verification failed. Download the file again.`**: The SHA-256 digest of the completed `.part` file did not match the catalog entry. Locode automatically deletes the corrupt `.part` file before throwing so the next attempt starts clean.
- **Interrupted download / network error**: Retry the same download. Locode resumes from the committed contiguous `.part` prefix using HTTP `Range` requests. If an older `.part` file is larger than the expected artifact size, it is automatically discarded and restarted.
- **Proxy/mirror ignoring `Range`**: If a server replies `200 OK` instead of `206 Partial Content` from offset 0, Locode falls back to a single-stream download while still verifying size, SHA-256, and GGUF magic before rename.

## Integrated Terminal (PTY) Errors on Windows

- **Unavailable shell**: `desktop/terminal.ts` auto-detects installed shells (`powershell`, `pwsh`, `cmd`, `git-bash`, `wsl`). Switch to an installed shell if your preferred one is missing.
- **Session closed immediately or exited**: Check Task Manager or any antivirus blocking `node-pty` native binaries (`conpty.node` / `pty.node`), and confirm the project directory still exists.
- **Closing or restarting**: Locode tracks in-flight terminal starts (`pendingStarts` + `shutdownEpoch`) and terminates PTY sessions cleanly on close or project switch so stray shells do not leak.

## Orphaned `llama-server.exe` Cleanup

- Managed `llama-server.exe` instances are spawned by Locode's Node worker process and stopped gracefully via `stopAndWait()` (SIGTERM, escalating to SIGKILL after timeout) before relaunching or exiting.
- On Windows, the desktop host (`desktop/src-tauri/src/bridge.rs`) assigns the Node worker process to a Windows **Job Object** with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. When the Locode desktop app exits — even unexpectedly — the OS terminates the worker and its child processes (`llama-server.exe` and PTY shells) automatically.
- Locode **never** kills unrelated `llama-server` processes that it did not spawn; if port `8081` is already occupied by another program, `autoPort` selects a free localhost port instead.
- If you suspect a stale process from a previous manual run, check Task Manager for `llama-server.exe` and verify it is not one you started separately.

## Exporting a Redacted Diagnostic Report

When filing a bug report, generate a diagnostic bundle via `exportDiagnosticBundle` (`desktop/diagnostics.ts`). It outputs both structured JSON and a copy-paste-ready Markdown summary containing:
- OS version, architecture, Node version, CPU model/threads, RAM totals
- Hardware summary and fingerprint
- Active model config (`fileName` only — full paths are stripped), memory estimate, and recovery attempt count
- Aggregated per-model performance metrics (TTFT, prompt/gen tok/s medians)
- Bounded tail of recent logs (default max 200 lines, 400 chars/line)

API keys, bearer tokens, private keys, sensitive config values, home-directory usernames, and raw environment variables are stripped automatically before export. Review the generated Markdown/JSON briefly before posting publicly if your logs contain proprietary project filenames or custom domain text.

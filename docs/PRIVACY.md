# Locode Privacy & Security Architecture

Locode is designed to be local-first: when you run a local model, your workspace files, prompts, and outputs stay on your machine. This document describes the exact protections implemented in the codebase.

## Offline-Only Local Inference

When Locode manages `llama-server.exe` (`src/runtime/manager.ts`, `desktop/local.ts`):
- Always binds exclusively to loopback (`--host 127.0.0.1`).
- Runs with **`--no-webui`** (disables the embedded web UI) and **`--offline`** (disables server-side remote fetching).
- Restricts execution to a single slot (`-np 1`) to avoid leaking or thrashing KV cache across slots.
- Blocks unsafe user/persisted `extraArgs` overrides in both `desktop/catalog.ts` (`stripBlockedExtraArgs`) and `src/runtime/manager.ts` (`sanitizeExtraArgs`), preventing flags like `--host`, `--port`, `--webui`, `--no-offline`, `--log-file`, `--alias`, `--model`, `--api-key-file`, or `--ssl-key-file` from weakening local-only defaults.
- Calibration benchmarks (`desktop/calibration.ts`) send only a fixed synthetic `function add0(a, b)...` prompt — zero workspace content is ever sent.
- Model downloads happen only when you explicitly pick a catalog model, use pinned Git commit revisions, and verify SHA-256 digests and GGUF headers before publishing files into `<dataDir>/models`.

## Desktop Sandbox & IPC Boundaries

- **Tight Content Security Policy** (`desktop/src-tauri/tauri.conf.json`): Restricts `connect-src` to `ipc: http://ipc.localhost` and `img-src` to `'self' data:`.
- **Minimal Tauri capabilities** (`desktop/src-tauri/capabilities/default.json`): No unrestricted filesystem or shell plugin exposed to the webview.
- **Process isolation & cleanup** (`desktop/src-tauri/src/bridge.rs`): Node worker stderr is captured via bounded, rate-limited background reader; on Windows the worker runs in a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.

## Workspace Containment & Safe Process Execution

Implemented across `desktop/workspace.ts`, `desktop/git.ts`, `desktop/changes.ts`, and `desktop/terminal.ts`:
- **Strict root containment**: All file CRUD, read/write, search/replace, snapshot restore, and pin operations validate relative paths against the selected workspace root (using case-insensitive root matching on Windows).
- **Escape & special-path blocking**: Rejects `..` traversal, `.git` internals, symlinks escaping the workspace root, null bytes, Windows Alternate Data Streams (`:`), and reserved device names (`CON`, `NUL`, `COM*`, `LPT*`).
- **Atomic writes & conflict detection**: `saveFile` uses temp-file + rename, checks link count (`nlink === 1`), and enforces optional optimistic concurrency (`expectedMtimeMs`/`expectedHash`) so newer external edits are not overwritten silently.
- **Zero shell interpolation**: Git commands (`desktop/git.ts`), Explorer reveal (`desktop/workspace.ts`), and listening-port checks (`desktop/terminal.ts`) use `execFile` with explicit argv arrays and `--` path separators.
- **Sanitized child environments**: Both `desktop/terminal.ts` and `src/tools/terminal.ts` strip sensitive API-key/secret/token/password/credential environment variables when spawning commands (preserving essential OS/PATH/dev vars). `src/tools/terminal.ts` also runs `git rev-parse` with `shell: false`.

## Sensitive File Blocking & Cloud Secret Redaction

When using cloud providers (or hybrid profiles with `redactSecrets: true`):
- **Unredactable sensitive files blocked** (`src/utils/secret-redactor.ts`, `src/engine/permission-engine.ts`): Blocks direct reads of `*.key` (e.g. `server.key`, `tls.key`), `*.ovpn`, `.env`/`.env.*` (excluding `.example`/`.sample`/`.template`/`.dist`), `.aws/credentials`, `.npmrc`, `.netrc`, `.dockercfg`, `.docker/config.json`, `service-account*.json`, `credentials.json`, `secrets.json`, `client_secret*`, `.gnupg/`, and `.ssh/` (excluding `.pub`). All paths in `batch_read_files` are checked — an early match cannot bypass checks on later paths.
- **Search redaction**: `search_code` (`src/tools/search.ts`) applies `isSensitiveFile` / `redactSensitiveFileContent` on both the ripgrep and JS fallback paths; sensitive single-file searches redact before matching to prevent oracle probing.
- **Token & structured secret redaction**: `redactSecrets` strips provider/cloud keys (`sk-`, `sk-ant-`, `sk-or-v1-`, `hf_`, `nvapi-`, `glpat-`, `npm_`, `pypi-`, `ghp_`/`github_pat_`, `AIza`, `AKIA`), Bearer tokens, and PEM/PGP private key blocks. `redactValue` also redacts string values under sensitive key names (e.g. `apiKey`, `password`) inside `tool_calls[].function.arguments`.
- **Command & read-only enforcement** (`src/tools/security.ts`, `src/engine/permission-engine.ts`): Detects destructive shell commands across POSIX and Windows (including flag-separated `rm -r -f /`, wrapper prefixes like `env`/`sudo`, inline `powershell`/`pwsh`/`cmd`/`node`/`python`/`deno`/`bun`/`php` scripts, and base64 decode pipes). In `readOnly` mode, mutating shell commands (`node -e`, `python -c`, `sed -i`, `git reset`/`checkout`/`restore`/`clean`, PowerShell mutators, unquoted output redirection) are blocked.

## SSRF Protections for Web Tools

`fetch_web` and `search_web` (`src/tools/web.ts`, `src/tools/security.ts`) protect against Server-Side Request Forgery:
- Normalizes hostnames by stripping IPv6 `[`/`]` brackets, zone IDs, and trailing dots.
- Blocks loopback, private, link-local, multicast, cloud metadata, canonical hex IPv4-mapped IPv6 (`::ffff:7f00:1`, `::ffff:a9fe:a9fe`), expanded loopback, NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`), and related reserved ranges.
- Uses an `undici` `Agent` with DNS-pinned `connect.lookup` to prevent DNS rebinding TOCTOU.
- Validates every redirect manually (maximum 5 hops).
- Keeps the request timeout active through the entire body stream read and enforces a **2 MB** streaming byte cap on both `fetch_web` and `search_web`.

## What Diagnostic Exports Strip

`buildDiagnosticReport` / `exportDiagnosticBundle` (`desktop/diagnostics.ts`) sets `redactionApplied: true` and explicitly strips or omits:
- API keys, OAuth/Bearer tokens, `Authorization` headers, PEM/PGP private key blocks, and sensitive key/value fields (`apiKey`, `access_token`, `auth_token`, `token`, `secret`, `password`, `authorization`, `cookie`, `credential`).
- Home directory prefixes and usernames in both Windows (`C:\Users\<user>`) and POSIX (`/home/<user>`, `/Users/<user>`) paths.
- Full model paths (`activeModel` emits only `fileName`).
- Raw `process.env` — only an explicit allowlist of non-sensitive keys (`NODE_ENV`, `TERM`, `LANG`, `PROCESSOR_ARCHITECTURE`, `OS`) is included.
- Historical logs beyond the bounded tail (default 200 lines, truncated to 400 characters per line).

### Local Telemetry & Retention

Performance metrics (`desktop/metrics.ts`) are stored strictly locally in `<dataDir>/metrics/history.json` with a bounded retention cap (default 500 entries) and are never uploaded anywhere. CSV exports neutralize spreadsheet formula prefixes (`=`, `+`, `-`, `@`, tab, CR).

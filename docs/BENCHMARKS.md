# Local Coding Benchmarks

Reproducible apples-to-apples benchmark results produced by [`scripts/coding-bench.ts`](../scripts/coding-bench.ts) using independent hidden graders.

## Locode vs. OpenCode `v2.2.7` (Qwen4 35B A3B GSQ-RCO `IQ3_XXS`)

### Environment & Server Settings
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Intel Core i5-13420H (8C / 12T), 15.65 GB RAM, Windows 11
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (shared `Q8_0` n-gram table, lazy mmap)
- **Runtime:** `llama-server.exe` (`b13598`, CUDA 12.4)
- **Key flags:** `-c 65536 -np 1 --device CUDA0 -ngl 41 --n-cpu-moe 34 -b 512 -ub 128 -fa on --cache-type-k q4_0 --cache-type-v q4_0 -t 8 --no-repack --load-mode mmap --lazy-mode on --fit off --cache-ram 0 --cache-reuse 256`
- **Thinking:** Strictly **OFF** for both harnesses (`--reasoning off --reasoning-budget 0` on OpenCode's server run; `thinkingLevel: 'off'` on Locode)
- **Isolation:** OpenCode ran with an isolated `OPENCODE_CONFIG_DIR`, `mcp.rea` disabled (`enabled: false`), `--auto`, `--standalone`, and `--archived`.

### Head-to-Head Summary

| Metric | Locode | OpenCode `v2.2.7` | Difference |
| :--- | ---: | ---: | :--- |
| **Overall Pass@1** *(hidden grader + self-tests)* | **5 / 5 (100%)** | 4 / 5 (80%) | **Locode +20%** |
| **Hidden Grader Passed** | **5 / 5** | **5 / 5** | Tied |
| **Self-Tests Passed** | **5 / 5** | 4 / 5 *(1 timeout)* | Locode +1 |
| **Total Tool Calls** | **30** | 44 | **Locode 32% fewer** |
| **Completion Tokens** | **13,431** | 17,685 | **Locode 24% fewer** |
| **Total Wall Time** | **1,032.8s (17m 13s)** | 1,507.4s (25m 07s) | **Locode 1.46× faster** |
| **Extra / Hallucinated Files** | **0** | **0** | Tied |

### Per-Task Breakdown

| Task | Locode (Grader / Self / Tools / Gen / Time) | OpenCode (Grader / Self / Tools / Gen / Time) | Faster |
| :--- | :--- | :--- | :--- |
| `retry-queue-scheduler` | **PASS** (`OK` / `OK` / `7` / `4,674` / `325.5s`) | **FAIL** (`OK` / `FAIL` / `13` / `5,412` / `420.0s` timeout) | **Locode (-94.5s)** |
| `csv-parser-edge` | **PASS** (`OK` / `OK` / `11` / `3,425` / `325.3s`) | **PASS** (`OK` / `OK` / `8` / `2,796` / `260.3s`) | OpenCode (-65.0s) |
| `lru-ttl-cache` | **PASS** (`OK` / `OK` / `4` / `2,129` / `145.4s`) | **PASS** (`OK` / `OK` / `9` / `3,059` / `277.8s`) | **Locode (-132.4s)** |
| `semver-resolver` | **PASS** (`OK` / `OK` / `4` / `1,959` / `136.5s`) | **PASS** (`OK` / `OK` / `8` / `4,979` / `365.3s`) | **Locode (-228.8s)** |
| `log-redactor` | **PASS** (`OK` / `OK` / `4` / `1,244` / `100.1s`) | **PASS** (`OK` / `OK` / `6` / `1,439` / `183.9s`) | **Locode (-83.8s)** |

### Methodology & Caveats
- **`promptTokens` are not compared directly:** Locode sums cumulative context tokens sent per turn (`273,925` total across 34 turns), whereas OpenCode's JSON event stream reports per-call uncached token deltas (`65,778`). Completion tokens and wall-clock time are directly comparable.
- **OpenCode local-server defaults observed:** Without explicit isolation, OpenCode merges global `~/.config/opencode/opencode.json` (which can pull in MCP tools and inflate Turn 1 prompt size), does not disable thinking by default against `--reasoning-budget 4096` servers, and sends a separate title-generation request that can evict single-slot (`-np 1`) KV cache on `llama-server`.
- **`csv-parser-edge` note:** Locode hit 3 failed `node --test` repair cycles (vs. OpenCode's cleaner first draft), which accounted for the `-65.0s` gap on that task. After this run, `CodeVerifier.sanitizeErrorOutput` and `src/tools/terminal.ts` were updated (commit `041212e`) to preserve `failing tests:` / `AssertionError` / `FAILURES` blocks instead of head-slicing them away.

### Reproducing

```bash
# List tasks
npx tsx scripts/coding-bench.ts --list

# Run against a local llama-server endpoint
npx tsx scripts/coding-bench.ts \
  --api-base http://127.0.0.1:8081 \
  --model locode-gguf \
  --ctx 65536 \
  --json coding-bench-results.json
```

---

## Lossless Decode Speed Sweep (Qwen4 35B A3B GSQ-RCO `IQ3_XXS`, RTX 4050 6 GB)

Two controlled single-variable sweeps (16 configs, `-c 65536`, `CUDA0`, `--lazy-mode on --no-repack --load-mode mmap`, `thinking: off`) followed by full 5-task `scripts/coding-bench.ts` validation of the top speculative candidates.

### Real 5-Task Agentic Coding Validation (`scripts/coding-bench.ts`)

| Config | Pass@1 | Hidden Grader | Tools (Fail) | Gen Tok | Wall Time | Prompt tok/s | Agg Decode tok/s | Draft Acceptance (Wasted) | Peak VRAM (Free) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (no spec)** | **5 / 5** | 5 / 5 | 30 (4) | 13,431 | **1,032.8s** | — | ~20.8 (micro) | n/a | ~4,593 MiB (1,328) |
| **`ngram-mod` (`n-match=24`)** | 4 / 5 | 5 / 5 | 52 (14) | 15,065 | 1,282.2s | 107.47 | **20.11** | 4,327 / 9,887 (43.8%, 5,560 wasted) | 4,824 MiB (1,097) |
| **`ngram-simple` (`n=12, m=48`)** | **5 / 5** | 5 / 5 | 37 (5) | 15,401 | 1,405.4s | 106.04 | **15.43** | 3,370 / 16,500 (20.4%, 13,130 wasted) | 4,894 MiB (1,027) |

> **Key takeaway:** Single-file verbatim copy microbenchmarks overstated n-gram speculation (`43.26–44.21 tok/s`, 2.1× baseline). On real multi-turn agentic coding with 34/41 MoE layers on CPU, verifying false-positive draft batches erased the gain: `ngram-simple` dropped aggregate decode by **-26%** (`15.43 tok/s`), while `ngram-mod` (`n-match=24`) broke even (`20.11 tok/s`, with acceptance inflated by a test-edit flip loop on `retry-queue-scheduler` that subsequently drove the real `CLOSED → OPEN → HALF-OPEN → LOCKED` edit circuit breaker in `src/engine/recovery-controller.ts` and `src/engine/turn-executor.ts`).

### Controlled Microbenchmark Highlights (`novel_code` / `repo_edit`, 384 gen tokens)

| Config | `novel_code` tok/s | `repo_edit` tok/s | Edit Draft Acc | Min VRAM Free |
| :--- | :---: | :---: | :---: | :---: |
| `draft-mtp,ngram-mod` (`n-max=2, n-match=24`) | 19.46 | **46.19** | 343 / 354 (96.9%) | 618 MiB |
| `ngram-simple` (`n=12, m=48`) | 20.44 | 44.21 | 326 / 326 (100%) | 1,294 MiB |
| `ngram-mod` (`n-match=12`) | 19.28 | 43.54 | 300 / 320 (93.8%) | 1,263 MiB |
| `ngram-mod` (`n-match=24`) | 20.46 | 43.26 | 284 / 284 (100%) | 1,294 MiB |
| `nc33` + `ngram-mod 24` | 20.22 | 42.05 | 284 / 284 (100%) | 994 MiB |
| `nc32` + `ngram-mod 24` | 17.90 | 41.17 | 284 / 284 (100%) | 640 MiB |
| `-t 10` / `-t 12` + `ngram-mod 24` | 18.37 / 13.81 | 43.00 / 37.35 | 284 / 284 (100%) | 1,294 / 1,268 MiB |
| `--poll 100` + `ngram-mod 24` | 18.42 | 39.18 | 284 / 284 (100%) | 1,284 MiB |
| `draft-mtp` (`n-max=2`) | 19.68 | 24.35 | 251 / 263 (95.4%) | 658 MiB |
| `draft-mtp` (`n-max=1`) | 20.06 | 23.23 | 189 / 193 (97.9%) | 658 MiB |
| **Baseline (`-t 8 --n-cpu-moe 34 q4_0` KV)** | **20.95** | 20.85 | n/a | **1,328 MiB** |
| `q8_0` KV (`-t 8 --n-cpu-moe 34`) | 19.51 | 20.58 | n/a | 928 MiB |
| `-t 6` / `-t 4` (`--cpu-strict 1 --prio 2`) | 18.72 / 17.57 | 18.66 / 16.94 | n/a | 1,328 MiB |
| `--moe-cache-fit` (forced `-cmoe`, `cpu-share=0`) | 10.56 | 7.48 | n/a | 1,758 MiB |

### Locked Defaults for RTX 4050 (6 GB VRAM) + i5-13420H
- `--n-cpu-moe 34` (strictly beats `32`, `33`, `35`, and `37`)
- `-t 8` (strictly beats `4`, `6`, `10`, and `12`)
- `--cache-type-k q4_0 --cache-type-v q4_0` (beats `q8_0` on both speed and +400 MiB VRAM)
- Default `--poll 50` (beats `100`), speculative decoding **off** by default (optional `ngram-mod` for heavy verbatim-copy sessions; avoid `--moe-cache-fit` on 6 GB + 16 GB RAM).
- Hybrid Qwen4 context note: `llama-server b13598` disables `--cache-reuse 256` automatically on this architecture (`srv load_model: cache_reuse is not supported by this context`).

---

## Native Rust Core Rewrite (`rewrite/native-rust-core` @ `b36d65b` vs. v0.5.0 TS/Node)

### 1. Workspace & Frontend Verification
| Command | Exit | Result / Counts | Wall Time |
| :--- | :---: | :--- | ---: |
| `cargo fmt --all -- --check` | `0` | Clean | `1,071 ms` |
| `cargo check --workspace --all-targets` | `0` | Clean (`dev` profile) | `693 ms` |
| `cargo clippy --workspace --all-targets -- -D warnings` | `0` | 0 warnings | `682 ms` |
| `cargo test --workspace --locked` | `0` | **436 passed**, 0 failed, 0 ignored (`locode-cli`: **36**, `locode-core`: **397**, `locode-desktop`: **3**, doc-tests: **0**) | `13,564 ms` |
| `npm --prefix desktop run build` | `0` | Frozen React frontend built cleanly (`vite` `7.89s`, chunk-size warning only) | `12,330 ms` |
| `cargo build --release -p locode-cli --locked` | `0` | Built `target\release\locode.exe` (cached rebuild `0.30s`; clean build on parent `c15ae5c` took `1m 55s`) | `354 ms` |
| `cargo build --release -p locode-desktop --locked` | `0`* | Built `target\release\locode-desktop.exe` (`1m 26s` with `RC` set to Windows Kits `10.0.26100.0\x64\rc.exe`) | `86,851 ms` |

*\*Default non-VS PowerShell lacked `rc.exe` on `PATH` (`tauri-winres` exit `101`); setting `$env:RC` / adding `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64` to `PATH` built cleanly with exit `0`.*

### 2. Before vs. After — Disk Footprint
| Component | v0.5.0 TS/Node | Native Rust (`b36d65b`) | Delta |
| :--- | ---: | ---: | :--- |
| CLI binary / bundle | `dist/` `730,082` B (0.70 MiB) + Node runtime required | `target\release\locode.exe`: **`13,146,112` B (12.54 MiB / 13.15 MB)** standalone | No Node.js required |
| Desktop binary | `10,561,536` B (10.07 MiB) *(pre-v0.5.0 wrapper)* | `target\release\locode-desktop.exe`: **`23,499,776` B (22.41 MiB / 23.50 MB)** | `+12.34 MiB` (absorbs full core) |
| Node sidecar (`node.exe` + `agent.mjs` + `node_modules/`) | `120,382,549` B (**114.81 MiB**) | **`0` B** (eliminated) | **`-114.81 MiB` (-100%)** |
| **Desktop payload total** *(excl. `llama/`)* | **`130,944,085` B (124.88 MiB)** | **`23,499,776` B (22.41 MiB)** | **`-102.47 MiB` (-82.1%)** |
| `desktop/src-tauri/agent/llama/` *(stays)* | `64,865,107` B (61.86 MiB, 33 files) | `64,865,107` B (61.86 MiB, 33 files) | Unchanged |
| **NSIS installer** (`Locode_*_x64-setup.exe`) | `51,197,709` B (**48.83 MiB**) *(v0.4.0)* | **`23,079,856` B (22.01 MiB)** *(v0.5.0)* | **`-26.82 MiB` (-54.9%)** |

### 3. Before vs. After — CLI Startup & Memory
| Metric | v0.5.0 TS/Node | Native Rust (`target\release\locode.exe`) | Speedup / Reduction |
| :--- | ---: | ---: | :--- |
| `--version` Cold* (3 runs) | median **3,152.90 ms** (min 2,957.91, max 3,491.37) | median **8.48 ms** (run 1: 808.62, run 2: 8.48, run 3: 8.21) | **~372× faster** median |
| `--version` Warm (3 runs) | median **1,075.49 ms** (min 943.92, max 1,180.26) | median **8.39 ms** (min 7.88, max 9.67) | **~128× faster** median |
| `--version` output / `--help` | `0.5.0` (exit `0`) / exit `0` | `0.5.0` (exit `0`) / exit `0` (1,980 B stdout) | Parity |
| `--help` 1-shot memory† | RSS **`112,660,480` B (107.44 MiB)** | PeakWS **`5,758,976` B (5.49 MiB)**, PeakPagefile `1,064,960` B (1.02 MiB) | **~19.6× lower** |

*\*First 3 invocations without flushing Windows standby cache; Run 1 of native `locode.exe` was 808.62 ms (AV/cold PE load), subsequent runs ~8–9 ms. †Methodology differs: Node `process.memoryUsage().rss` captured inside a `process.exit` hook vs. native Win32 `GetProcessMemoryInfo().PeakWorkingSetSize` post-exit. Neither represents long-running WebView2 desktop idle RSS.*

### Caveats & Sidecar Cleanup
- **Sidecar cleanup:** Pre-cutover untracked/gitignored artifacts under `desktop/src-tauri/agent/{node.exe,agent.mjs,node_modules}` are automatically removed by `desktop/prepare-agent.mjs` (while preserving `llama/`).
- **Still pending external validation:** Interactive manual UI walkthrough inside an installed copy on a clean offline Windows 10/11 VM (install/upgrade/uninstall).

#### Native Desktop Smoke Launch (`target/release/locode-desktop.exe`, isolated temp profile)
- **NSIS installer SHA-256:** `F55ABB249F3CAE24606EA40394C205AA37D3776803D901F682F125FB3DDFEAEC` (`23,079,856` B / `22.01 MiB`).
- **Window created:** **`1,969 ms`** (`MainWindowTitle: "Locode"`, `Alive: True`).
- **Host process memory:** **`36.94 MiB`** Working Set / **`11.52 MiB`** Private Bytes (contains full Rust agent core + Tauri shell).
- **Node sidecar processes:** **`0`** (`msedgewebview2.exe` × 1 + short-lived `llama-server.exe` probe processes).
- **Orphans after close:** **`0`**.

### 4. Post-Fix Parity Differential & Live Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS Validation

Four real parity bugs caught by running `node dist/cli.js` and `target/release/locode.exe` against an identical loopback OpenAI-compatible SSE server were fixed and verified (`399` `locode-core` + `36` `locode-cli` tests passing, `clippy -D warnings` clean):
1. `crates/locode-core/src/agent/loop_runner.rs`: passed `DiscoverSkillsOptions { include_global: false, ..Default::default() }` (matching TS `src/agent/loop.ts`, eliminating `+4,942` chars of unrelated global `~/.agents/skills/` from Turn 1: `12,203` → `7,284` chars vs TS `7,386`).
2. `crates/locode-core/src/agent/loop_runner.rs`: gated `AgentEvent::Compacted`, `[RESUMPTION DIRECTIVE]`, and stagnation-counter resets on `compaction_runs` delta (matching `src/agent/loop.ts:1043`), not lightweight `[Superseded]` dedup (`modified == true`).
3. `crates/locode-cli/src/main.rs`: matched all 4 `VerificationStatus` variants so `NotRun` no longer prints `! verification: failed`.
4. `crates/locode-cli/src/main.rs`: removed duplicate `on_execution_started` tool header and added newlines for `ToolCallStarted` / `ToolCallResult`.

#### Deterministic Loopback SSE Differential (`view_file` → `edit_file` → reply)
| Field | TS (`dist/cli.js`) | Native Rust (`locode.exe`) |
| :--- | ---: | ---: |
| Final `hello.js` bytes | Identical | **Byte-for-byte match** |
| Tools sent (exact names & order) | 12 (`7,618` B) | **Identical 12 (`7,565` B)** |
| Turn 1 `systemPromptChars` | `7,386` | **`7,284`** *(was `12,203`)* |
| HTTP requests | `GET /v1/models` + `3 × POST` | **`3 × POST`** |
| Harness wall time | `1,576.1 ms` | **`1,242.7 ms`** (`1.27×` faster) |

#### Live 2-Task Pre-Fix Head-to-Head (`llama-server b13598`, CUDA, `--reasoning off`)
| Task | TS (`node dist/cli.js`) | Rust pre-fix (`locode.exe`) |
| :--- | :--- | :--- |
| `lru-ttl-cache` | **PASS** (`7` turns, `2,813` gen tok, `19.90 tok/s`, `230.63 s`, `79.8%` cache) | **PASS** (`6` turns, `2,113` gen tok, `19.57 tok/s`, **`160.59 s`**, `84.1%` cache) |
| `log-redactor` | **PASS** (`5` turns, `1,368` gen tok, `20.06 tok/s`, **`121.36 s`**, `73.7%` cache) | **PASS** (`7` turns, `3,165` gen tok, `19.47 tok/s`, `248.65 s`, `79.1%` cache) |
| **Totals** | **2/2**, `12` turns, `4,181` gen tok, `77.6%` cache, `351.99 s` | **2/2**, `13` turns, `5,278` gen tok, `81.3%` cache, `409.24 s` |

#### Live 5-Task Post-Fix Native Rust Run (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `b13598`, `-c 65536`, `--n-cpu-moe 34`, `q4_0` KV, `--reasoning off`)
| Task | Pass@1 (Grader / Self) | LLM Turns | Prompt Tok (Cached) | Cache Hit % | Gen Tok | Decode tok/s | Turn 1 Req B (Sys Chars) | Wall Time |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `retry-queue-scheduler` | FAIL (`OK` / `FAIL` timeout) | 13 | `97,402` (`84,383`) | 86.6% | `4,669` | `19.23` | `15,902` (`7,306`) | `420.05 s` |
| `csv-parser-edge` | **PASS** (`OK` / `OK`) | 6 | `28,370` (`23,864`) | 84.1% | `1,441` | `19.60` | `15,747` (`7,385`) | **`118.44 s`** |
| `lru-ttl-cache` | **PASS** (`OK` / `OK`) | 12 | `80,537` (`72,661`) | 90.2% | `3,055` | `19.64` | `15,835` (`7,383`) | `234.49 s` |
| `semver-resolver` | **PASS** (`OK` / `OK`) | 6 | `32,512` (`27,590`) | 84.9% | `3,056` | `19.95` | `15,760` (`7,385`) | `200.49 s` |
| `log-redactor` | **PASS** (`OK` / `OK`) | 15 | `102,160` (`91,417`) | 89.5% | `3,887` | `19.71` | `15,838` (`7,382`) | `306.11 s` |
| **5-Task Total** | **4/5 (80%)** · Grader **5/5** | **52** | **`340,981` (`299,915`)** | **87.9%** | **`16,108`** | **`19.23–19.95`** | **`15,747–15,902`** | **`1,279.6 s`** |

- **Comparison vs. `v0.5.0` TS baseline (`docs/BENCHMARKS.md`):** TS **5/5** (`30` tools, `13,431` gen tok, `1,032.8 s`) · Native Rust **4/5** (`5/5` hidden grader, `0` HTTP errors, `0` extra files, `16,108` gen tok, `1,279.6 s`) · OpenCode `v2.2.7` **4/5** (`5/5` hidden grader, `44` tools, `17,685` gen tok, `1,507.4 s`).
- **Follow-up to investigate:** `retry-queue-scheduler` (`420 s` timeout, `self=false`, `grader=true`) and elevated turn counts on `lru-ttl-cache` (`12`) / `log-redactor` (`15`) vs. TS (`7` / `5`).

### 5. Full Line-for-Line Prompt Parity (`RepoMap` + Verbatim Prefix + Anti-Procrastination Nudge)

Diffing `req0-ts.json` vs. `req0-rust.json` revealed three remaining causes of the extra turns:
1. `crates/locode-core/src/agent/loop_runner.rs`: never populated `SystemPromptOptions.repo_map` (leaving Turn 1 blind to the repo map; TS `src/agent/prompt.ts:93-100` injects `RepoMapGenerator` with `75/15/45` files and `4500/700/2000` tokens). Wired cached `RepoMapGenerator` onto `AgentLoop` matching exact TS budgets and `allow_full_repo_context` privacy gating.
2. `crates/locode-core/src/security.rs`, `agent/prompt.rs`, and `crates/locode-cli/src/main.rs`: exported `strip_verbatim_prefix` and stripped Windows `\\?\` so `Workspace Root:` never leaks verbatim paths.
3. `crates/locode-core/src/agent/loop_runner.rs`: ported TS's anti-procrastination nudge (`src/agent/loop.ts:1453`).

- **Verification:** `401` `locode-core` + `36` `locode-cli` = **437 passed, 0 failed**, `clippy -D warnings` clean.
- **Deterministic Turn 1 diff:** TS `7,386` chars vs. Rust **`7,388` chars** — only differing line is the random temp folder name (zero `\\?\`, full `## Repository Codebase Map` verbatim).

#### Live 5-Task Native Rust Run After Full Prompt Parity (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `b13598`, `-c 65536`, `--n-cpu-moe 34`, `q4_0` KV, `--reasoning off`)
| Task | Pass@1 (Grader / Self) | LLM Turns | Prompt Tok (Cached) | Cache Hit % | Gen Tok | Decode tok/s | Turn 1 Req B (Sys Chars) | Wall Time |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `retry-queue-scheduler` | Timeout* (`OK` / `OK`) | 13 | `91,956` (`82,741`) | 90.0% | `4,455` | `19.40` | `16,282` (`7,671`) | `420.03 s` |
| `csv-parser-edge` | **PASS** (`OK` / `OK`) | 12 | `78,763` (`67,730`) | 86.0% | `3,016` | `19.98` | `15,907` (`7,539`) | `279.55 s` |
| `lru-ttl-cache` | **PASS** (`OK` / `OK`) | **7** | `40,155` (`31,655`) | 78.8% | `2,604` | `20.02` | `15,980` (`7,522`) | **`200.95 s`** |
| `semver-resolver` | **PASS** (`OK` / `OK`) | **5** | `25,572` (`18,066`) | 70.6% | `2,197` | `20.22` | `15,991` (`7,608`) | `171.11 s` |
| `log-redactor` | **PASS** (`OK` / `OK`) | **5** | `23,298` (`17,157`) | 73.6% | `1,402` | **`20.47`** | `15,995` (`7,533`) | **`120.52 s`** |
| **5-Task Total** | **Grader 5/5 · Self 5/5** *(4/5 before 420s cap)* | **42** | **`259,744` (`217,349`)** | **83.7%** | **`13,674`** | **`19.40–20.47`** | **`15,907–16,282`** | **`1,192.2 s`** |

*\*On `retry-queue-scheduler`, Rust passed **both** the independent hidden grader AND `node --test` self-tests (`grader=true, self=true`) using fewer tokens (`4,455`) than TS (`4,674`), hitting the external `420 s` harness wrapper timeout only while finishing its final turn (`scripts/coding-bench.ts` applies no per-task kill timer to TS `AgentLoop`).*

#### Side-by-Side Evolution (5-Task Totals)
| Harness | Hidden Grader | Self-Tests | Completed <420s | LLM Turns / Tools | Gen Tokens | Wall Time |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| OpenCode `v2.2.7` *(prior baseline)* | 5 / 5 | 4 / 5 | 4 / 5 | 44 tools | 17,685 | 1,507.4 s |
| Locode Rust pre-RepoMap (`6cbef19`) | 5 / 5 | 4 / 5 | 4 / 5 | 52 turns | 16,108 | 1,279.6 s |
| **Locode Rust full parity** | **5 / 5** | **5 / 5** | 4 / 5* | **42 turns** | **13,674** | **1,192.2 s** |
| **Locode TS (`v0.5.0`, prior baseline)** | **5 / 5** | **5 / 5** | **5 / 5** | 30 tools | **13,431** | **1,032.8 s** |

### 6. Final Release Cutover Verification (`a59ddd0` / `1fc4972`)

Three additional issues caught during end-to-end verification and live desktop testing were fixed prior to merging `rewrite/native-rust-core` → `main`:
1. **`multi_edit_file` (`a59ddd0`):** Wired `validate_syntax: true` directly to `CodeVerifier::verify_content_fast` (`oxc_parser 0.164` / `serde_json`) instead of balanced-delimiter checks for JS/TS/JSON.
2. **`TestAssertionGuard` (`a59ddd0`):** Blocked tautological Node `assert.(strictEqual|equal|deepEqual|deepStrictEqual)` and matching `expect(lit).to(Be|Equal|StrictEqual)(lit)` replacements, and gated debug-build `oxc_parser` timing test to `<250ms` (`<50ms` in release).
3. **Stale `--moe-cache-fit` migration & Reset button (`1fc4972`):** One-shot `localStorage` migration (`locode.migratedMoeCacheFitV1`) strips legacy `--moe-cache-fit` / `--moe-cache-cpu-share` / `--n-cpu-moe 41` / `-b 2048 -ub 2048` overrides while preserving unrelated flags, plus a **Reset to Auto** button in Model settings.

#### Final Automated Suite & Artifact Checksums
| Check / Artifact | Result | Details |
| :--- | :---: | :--- |
| `cargo fmt --all -- --check` | PASS | Clean |
| `cargo check --workspace --all-targets` | PASS | Clean |
| `cargo clippy --workspace --all-targets -- -D warnings` | PASS | 0 warnings |
| `cargo test --workspace --locked` | **PASS (442/442)** | `locode-core`: **403**, `locode-cli`: **36**, `locode-desktop`: **3** |
| `verify_all.mjs` (release `locode.exe`) | **PASS (36/36)** | Static RPC parity (80 ops), flags, 12 REPL cmds, tool E2E, security blocks, journal |
| `verify_deep.mjs` (release `locode.exe`) | **PASS (10/10)** | 98/98 bridge ops, 13/13 namespaces, 26/26 events, `oxc_parser` rollback, `TestAssertionGuard`, `/undo`, `--resume` completed/interrupted, approval fail-closed |
| `test_engine_migration.ts` | **PASS (6/6)** | Exact stale preset, inline `=`, all-stale, clean flags, empty, one-shot guard |
| `npm --prefix desktop run build` | PASS | `tsc --noEmit && vite build` (`5.45s`) |
| `target/release/locode.exe` | Built | `13,267,968` B (`12.65 MiB`), SHA-256 `5A39498A1BE095293E38EE1508461B2FC55CBC7D0526678BE4C144C8635922E8` |
| `target/release/locode-desktop.exe` | Built | `24,704,512` B (`23.56 MiB`), SHA-256 `8F1A57FBA3C2FFC301B9FF4CEA12594F7D5B5A5906C6C006359669C4C9C71846` |
| `target/release/bundle/nsis/Locode_0.5.0_x64-setup.exe` | Built | `23,082,967` B (`22.01 MiB`), SHA-256 `A376B27F7460DE0F14BE6D2368E268345D9BC6C854A15370E4AF77294B15A202` |
| Isolated `locode-desktop.exe` smoke launch | PASS | Window visible in `1,538 ms` (cold) / `388 ms` (warm), `37.43 MiB` WS / `13.26 MiB` private, `0` `node.exe` children, `0` orphans |

#### Live High-Reasoning Check (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `llama-server b13598`, `-c 65536`, `q4_0` KV)
| Config | Reasoning | Load | Prompt tok/s | Decode tok/s | Wall (`768` tok) | VRAM Used / Free | Free RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy `--moe-cache-fit --moe-cache-cpu-share 0.75 --n-cpu-moe 41 -b 2048 -ub 2048` | High | `7.78 s` | `16.9` | `16.89` | `48.6 s` | `4,105 / 1,816 MiB` | `0.60 GB` |
| Optimal `--n-cpu-moe 34 -b 512 -ub 128` *(cold mmap)* | Off | `7.10 s` | `11.6` | `16.55` *(537 tok)* | `37.2 s` | `4,553 / 1,368 MiB` | `0.27 GB` |
| **Optimal `--n-cpu-moe 34 -b 512 -ub 128` *(warm)*** | **High** | **`7.10 s`** | **`41.1`** | **`19.62`** | **`40.4 s`** | `4,553 / 1,368 MiB` | **`0.80 GB`** |

*Note: On `15.65 GB` RAM, the `14.8 GB` GGUF + lazy mmap brings free RAM down to `0.27–0.80 GB`; cold runs with heavy background apps open can dip toward `~13–16 tok/s` due to page faults.*

#### Remaining Manual / External Verification
- Interactive manual GUI walkthrough (chat streaming UI, CodeMirror, xterm ConPTY, Hardware tab, PromptManager, approval modal, live model switch).
- Clean offline Windows 10/11 VM install / upgrade / uninstall of `Locode_0.5.0_x64-setup.exe` without Node.js installed.
- Live cloud provider API checks (automated tests use loopback SSE mocks).

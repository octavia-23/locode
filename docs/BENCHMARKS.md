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

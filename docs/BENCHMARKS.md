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

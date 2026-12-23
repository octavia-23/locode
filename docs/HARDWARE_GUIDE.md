# Locode Hardware & Optimization Guide

This guide documents how Locode estimates memory, chooses optimization settings, verifies GGUF models, and discovers local model libraries. All figures reflect the current implementation in `desktop/catalog.ts`, `desktop/local.ts`, `desktop/gguf.ts`, `desktop/calibration.ts`, and `desktop/discovery.ts`.

## Hardware Fit Tiers

Locode classifies each model quant against detected system RAM and dedicated VRAM (integrated GPUs share system RAM and are evaluated against RAM rather than VRAM):

| Fit | Rule | Meaning |
|---|---|---|
| `gpu` | `sizeMb <= vramMb * 0.80` | Fits comfortably inside dedicated VRAM with room for KV cache and compute buffers. |
| `tight` | `sizeMb <= vramMb * 0.95` | Fits in VRAM only with tight headroom; quantized KV cache or shorter context helps stability. |
| `ram` | `sizeMb <= ramMb * 0.72` | Too large for VRAM; runs in system RAM or partial GPU offload. |
| `heavy` | Above RAM threshold | High risk of swapping or out-of-memory failures; pick a smaller quant. |

Catalog recommendations (`recommendQuant`) prefer the model's default quant if it rates `gpu`, otherwise choose the largest quant that fits `gpu`, then fall back to `tight`/`ram`, and finally the smallest available quant.

### General Hardware Guidance

- **6 GB VRAM / 16 GB RAM** (e.g. RTX 4050 / 3060 Laptop): Prefer 1.7B–4B models at `Q4_K_M` (`gpu` fit) with 8K–16K context and `q8_0` KV cache. Larger 9B–14B models spill to RAM or use partial offload.
- **8 GB VRAM / 16–32 GB RAM**: Comfortable with 4B–9B models at `Q4_K_M`; `q8_0` KV cache is automatically tried at `>= 16K` context.
- **12–24 GB VRAM / 32–64 GB RAM**: Comfortable with 9B–14B models at full offload and larger contexts; `f16` KV cache is used below 64K context.
- **CPU / Integrated Graphics**: Context in Auto mode is capped by the active optimization mode (`8192` in Balanced/Performance, `4096` in Low Memory/Battery Saver) to keep prompt processing responsive.
- **Unified Memory (Apple Silicon)**: Evaluated against system RAM without double-counting dedicated VRAM headroom.

## Optimization Mode Presets

Modes live in `OPTIMIZATION_PRESETS` (`desktop/catalog.ts`) and tune batch size, micro-batch size, flash attention, context caps, thread count, KV preference, and OS headroom reservations:

| Mode | Batch / uBatch | Flash Attn | Max Auto Ctx (CPU cap) | Threads | RAM Headroom | VRAM Headroom | Preferred KV | GPU Offload Bias |
|---|---|---|---|---|---|---|---|---|
| `performance` | `2048 / 512` | `on` | `65536` (`8192`) | 75% of cores | `max(1536 MiB, 12%)` | `512 MiB` | `f16` (auto fallback) | `0.94` |
| `balanced` | `1024 / 256` | `auto` | `32768` (`8192`) | 65% of cores | `max(2048 MiB, 15%)` | `768 MiB` | `f16` (auto fallback) | `0.88` |
| `low-memory` | `512 / 128` | `on` | `8192` (`4096`) | 50% of cores | `max(3072 MiB, 22%)` | `1024 MiB` | `q4_0` | `0.80` |
| `battery-saver` | `512 / 128` | `on` | `8192` (`4096`) | 40% (max 4) | `max(2560 MiB, 20%)` | `1024 MiB` | `q8_0` | `0.82` |

Flash attention compatibility (`resolveFlashAttnCompatibility`):
- Forced **`on`** whenever either K or V uses a quantized KV cache (`q8_0`, `q5_1`, `q5_0`, `q4_0`).
- In `auto` mode, enabled on GPU and disabled on CPU with unquantized `f16` KV cache for broader compatibility.
- Explicit `on` / `off` selections are respected for unquantized `f16` KV cache.

## Pre-Load Memory Estimation & OS Headroom

Before launching `llama-server`, `estimateLoadMemory` computes:

- **Model weights**: Exact file size on disk (or `totalShardSize` across all shards for split GGUFs).
- **Vision projector (`mmproj`)**: File size plus `192 MiB` overhead when attached.
- **KV cache**: Calculated from parsed GGUF architecture dimensions (`block_count`, `attention.head_count_kv`, `key_length`, `value_length`) when present, with a parameter-count heuristic fallback otherwise. Bytes per element: `f16`/`bf16` = `2.0`, `q8_0` = `1.0625`, `q5_1` = `0.75`, `q5_0` = `0.6875`, `q4_0` = `0.5625`, `f32` = `4.0`.
- **Compute buffer**: Scales with `batchSize`, `ubatchSize`, `embedding_length`, and flash attention (which eliminates quadratic attention scratch memory at long contexts).
- **OS headroom reservation**:
  - RAM headroom is clamped to at most `40%` of total system RAM.
  - VRAM headroom on dedicated GPUs is clamped to `[256 MiB, 25% of total VRAM]`.

Estimates classify risk as `comfortable`, `tight` (peak utilization `>= 85%` of usable budget), `high` (leaves less than reserved OS headroom), or `oom` (exceeds free VRAM or available RAM).

## KV Cache, Partial Offload & Recovery Ladder

When activating a model (`buildRecoveryLadder` in `desktop/local.ts`), Locode tries configurations in order and stops at the first healthy launch:

1. **Last-known-good configuration**: Restored from `<dataDir>/calibration/working/` when it matches the current hardware fingerprint, model size/mtime, `engineKey`, and user overrides.
2. **Primary GPU attempt with KV fallback** (`buildKvFallbackPlan`):
   - Dedicated GPUs `<= 8192 MiB` free at `>= 16384` context: `q8_0` -> `q4_0` -> `f16`.
   - Dedicated GPUs `> 8192 MiB` free at `>= 65536` context: `f16` -> `q8_0` -> `q4_0`.
   - Explicit user KV types, `nGpuLayers`, `requestedContext`, or extra CLI flags are **never** silently downgraded.
3. **Partial GPU offload**: If memory estimation predicts `oom`/`high` risk or fewer layers fit than `block_count` (and `nGpuLayers` was not pinned), tries `recommendedGpuLayers` and then half of that count with quantized KV and smaller batches.
4. **Reduced auto context**: When context is in Auto mode (`requestedContext === undefined`), steps down (`>16K -> 16K -> 8K -> 4K`) with `q4_0` KV and flash attention enabled before falling back to CPU.
5. **CPU fallback**: Runs on CPU with context capped by the mode's `cpuContextCap` in Auto mode.

Duplicate attempt signatures are automatically removed. Failures classified as `missing_file`, `invalid_binary`, or `aborted` fail immediately without wasting retries.

### Hardware-Fingerprint Calibration Cache

`computeHardwareFingerprint` hashes CPU model, thread count, total RAM, sorted GPU device IDs/names/total VRAM, and optional driver version (deliberately excluding transient free RAM/VRAM). Cached benchmark profiles and saved working configurations expire after **30 days** and are invalidated/pruned when the hardware fingerprint, model file size/mtime, or `engineKey` changes.

## GGUF Verification & Multi-Part Downloads

- **Header & metadata validation** (`desktop/gguf.ts`): Validates `GGUF` magic, version (`2`–`3` standard; warns on newer up to `10`), header counts, bounds-safe KV table scanning (skips oversized tokenizer arrays safely), and split-shard completeness (`*-00001-of-0000N.gguf`). Selecting a non-primary shard (`00002+`) or having a missing shard produces an actionable error before launching the engine.
- **Resumable downloads** (`desktop/catalog.ts`):
  - Pre-checks free disk space with a safety reserve (`min(256 MiB, 2% of remaining bytes)`).
  - Resumes `.part` files via HTTP `Range` requests (falls back cleanly to single-stream download if a server ignores `Range` and returns `200 OK`; discards oversized stale `.part` files).
  - Verifies SHA-256 checksum (for all entries with a digest) **and** validates the GGUF header on the staging `.part` file before atomically renaming it into place.
  - Reports smoothed download speed (`bytesPerSecond`), ETA (`etaSeconds`), and phase (`resuming`, `downloading`, `verifying`, `done`).

## Local Model Discovery

`discoverLocalModels` (`desktop/discovery.ts`) performs a read-only, bounded scan (default `maxDepth: 6`, `maxScannedEntries: 10000`, `maxFiles: 200`) with `realpath()` loop protection across:

- Locode's models directory (`<dataDir>/models`)
- LM Studio (`~/.lmstudio/models`)
- Hugging Face cache (`~/.cache/huggingface/hub`)
- Any custom directories passed by the user

Ollama manifests (`~/.ollama/models/manifests/registry.ollama.ai/library`) are reported separately as hints rather than treating extensionless blob files as GGUF paths. `mmproj` projectors, `clip`-architecture files, corrupt GGUFs, and secondary split shards are skipped with explicit reasons. Duplicate models across folders are grouped by `(totalSize, fastFileFingerprint)` using a 64 KiB head/middle/tail SHA-256 sample (or optional full-file hash).

## Verified RTX 4050 6 GB (`i5-13420H` / 16 GB DDR4-3200) Benchmarks

Live single-slot (`-np 1`, `mmap`, `lazy-mode on`, `--no-repack`, `--cache-ram 0`, `flash-attn on`) measurements with **Qwen4-35B-A3B GSQ-RCO** (`llama-b13598` CUDA 12.4, `5,920 MiB` free VRAM):

| Model / Config | KV | Context | VRAM used | VRAM free | Prefill | Decode | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `IQ2_S` `ncmoe=29`, `t=8` | `q4_0` | 8K | 5,145 MiB | 776 MiB | 27.1 tok/s | **22.4 tok/s** | +81% vs `ncmoe=37`, `t=6` baseline (`12.4`) |
| `IQ3_XXS` `ncmoe=31`, `t=8` | `q8_0` | 8K | 5,115 MiB | 806 MiB | 11.4 tok/s | 15.9 tok/s | Safe 8K headroom |
| `IQ3_XXS` `ncmoe=31`, `t=8` | `q4_0` | 8K | 5,065 MiB | 856 MiB | 14.6 tok/s | 16.4 tok/s | Saves 50 MiB at 8K (~704 MiB at 128K) |
| `IQ3_XXS` `ncmoe=31`, `t=8`, MTP `n=1` | `q4_0` | 8K | 5,587 MiB | 334 MiB | 13.3 tok/s | **17.9 tok/s** | `91/99` (91.9% draft acceptance) |
| `IQ3_XXS` `ncmoe=32`, `t=8`, MTP `n=3` | `q4_0` | 8K | 5,259 MiB | 662 MiB | 12.1 tok/s | 17.7 tok/s | `133/171` (77.8% accept), more headroom |
| `IQ3_XXS` `ncmoe=33`, `t=8` | `q4_0` | 64K | 4,905 MiB | 1,016 MiB | 116.5 tok/s | 21.2 tok/s* | Needle recall verified |
| `IQ3_XXS` `ncmoe=34`, `t=8` | `q4_0` | 128K | 5,217 MiB | 704 MiB | 105.4 tok/s | 20.7 tok/s* | Needle recall verified |
| `IQ3_XXS` `ncmoe=36`, `t=8` | `q4_0` | 256K | 5,781 MiB | 140 MiB | 102.8 tok/s | 19.8 tok/s* | Needle recall verified (tight VRAM) |

*\*64K–256K needle rows measure short 13–14 token recall replies; sustained 192-token generation is shown in the 8K rows.*

- **Hybrid KV accounting:** `desktop/gguf.ts` parses `*.attention.recurrent_layers` (30 recurrent + 11 full-attention layers on Qwen4-35B-A3B), reducing predicted 8K `q8_0` KV + state from `348.5 MiB` to `159.5 MiB` (actual `llama-server`: `169.34 MiB`).
- **`q4_0` KV cache:** Cuts attention KV roughly in half vs `q8_0` (saving ~`704 MiB` at 128K and ~`1.4 GiB` at 256K), freeing VRAM for additional GPU expert layers. Available directly in the **Models** dialog and Settings → Engine.
- **Speculative decoding (`draft-mtp`):** Opt-in in Settings → Engine because results are model-dependent (`IQ3_XXS` gained +9% with `n=1`, whereas `IQ2_S` dropped `22.4 → 20.4 tok/s` due to extra VRAM/verification cost).
- **Strata `0.1.89` (`sm_89`) comparison:** On this 16 GB RAM laptop with tight Windows commit, Strata fell back to SSD mmap experts (`13.3–14.0 tok/s`, `34–50 ms/round` SSD read). Its profiler measured compute at only `~25.4 ms/tok` (`~39 tok/s` base), so `selectInferenceEngine()` keeps Auto mode on `llama.cpp` when free RAM/commit cannot hold the cold expert complement, while allowing explicit user selection when Strata is installed.

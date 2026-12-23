# Startup tuning on an RTX 4050 Laptop GPU

This is a single-machine smoke test of the managed desktop backend. It uses the Vulkan runtime bundled with Locode and the same activation function as the desktop app. The Windows laptop reported 5,152 MiB of free device memory at startup. Both models used a 4,096-token context, eight CPU threads and flash attention.

## Reproduce

With the repository dependencies and the desktop runtime prepared, run the following command from the repository root. Substitute your own paths if needed. The test starts and stops local servers, requires a GPU, and uses a temporary profile so the first load will tune even if the desktop app has a cached configuration.

```powershell
$models = "$env:LOCALAPPDATA/dev.locode.desktop/models"
node --import tsx scripts/validate-tuning.ts "$models/LFM3-1.7B-Q4_K_M.gguf" "$models/OLMoE-1B-7B-0924-Instruct-Q3_K_M.gguf"
```

The dense file is the catalog LFM3 Q4_K_M. The [OLMoE Q3_K_M file](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/blob/7448e4317d367a3d6838fe367fe996758da6fc6e/OLMoE-1B-7B-0924-Instruct-Q3_K_M.gguf) was checked against SHA-256 `7e46d95ed0165b8a19b62639e3b0c964a98327b6e9fd5324bcb9e9c7fbaca89e`.

## Trial results

Each trial runs a fixed synthetic code prompt with prompt caching disabled, a three-token warm-up and a 24-token timed generation. Trial ranking uses 10 times decode speed plus 0.15 times prompt speed. Rates below are tokens per second from llama-server.

| Model | Placement | KV | Batch / microbatch | Prompt | Generation |
| --- | --- | --- | --- | ---: | ---: |
| LFM3 | Full GPU | F16 | 1024 / 256 | 4434 | 116.7 |
| LFM3 | Full GPU | F16 | 512 / 128 | 1085 | 97.3 |
| OLMoE | Full GPU | Q8_0 | 1024 / 256 | 1202 | 156.7 |
| OLMoE | Eight expert layers on CPU | Q8_0 | 1024 / 256 | 379 | 56.7 |

The final run selected full GPU placement and a 1024 / 256 batch pair for both models. The harness measured generation again on the selected server, stopped it, reloaded each model and asserted that the same settings returned with zero new tuning trials.

| Model | Selected server | Cached restart |
| --- | ---: | ---: |
| LFM3 | 112.4 | 116.8 |
| OLMoE | 150.8 | 155.0 |

An earlier run selected 512 / 128 for LFM3. Short samples vary with system load and shader initialization. The two-candidate search bounds startup work and can miss a faster configuration. Users should expect additional first-load latency.

## Memory and coverage

The GGUF reader measured 1,091,380,480 bytes of aligned tensor storage for LFM3. OLMoE had 3,342,147,584 bytes, including 3,070,230,528 bytes of routed experts. These are stored spans including alignment padding. Actual residency depends on runtime allocations, memory mapping, KV cache and other processes. Unsupported layouts fall back to estimates.

OLMoE fit fully on this GPU. The hybrid trial verified that expert offload ran, but it cannot establish whether a 30B model will fit or how fast it will be. Coding accuracy, sustained workloads, other hardware, the installer and end-to-end UI behavior were outside this check.

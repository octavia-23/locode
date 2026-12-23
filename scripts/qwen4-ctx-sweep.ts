import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { join } from 'node:path'
import {
  activeModel,
  activate,
  stopLocal,
} from '../desktop/local.js'
import { getSharedLlamaRuntime } from '../src/providers/factory.js'
import { measureSpeed } from '../desktop/calibration.js'
import { getSystemMemory } from '../desktop/sysmem.js'

const execFileAsync = promisify(execFile)
const dataDir =
  process.env.LOCODE_DATA_DIR ||
  join(process.env.LOCALAPPDATA || '', 'dev.locode.desktop')
process.env.LOCODE_DATA_DIR = dataDir

const modelPath = join(
  dataDir,
  'models',
  'Qwen4-GSQ-RCO',
  'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
)

const contexts = [32768, 65536, 131072]

async function gpuUsedMb(): Promise<number> {
  try {
    const { stdout } = await execFileAsync(
      'nvidia-smi',
      ['--query-gpu=memory.used', '--format=csv,noheader,nounits'],
      { windowsHide: true, timeout: 4000 },
    )
    return Number(stdout.trim().split(/\r?\n/)[0]) || 0
  } catch {
    return 0
  }
}

async function main() {
  for (const ctx of contexts) {
    console.log(`\n=== IQ3_XXS + q8_0 KV @ ${ctx} tokens (${ctx / 1024}K) ===`)
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(new Error('timeout')), 180000)
    const t0 = Date.now()
    try {
      const actualCtx = await activate(
        modelPath,
        controller.signal,
        (type, data) => {
          if (type === 'localProgress' && data && 'text' in data) {
            console.log(`  [${type}] ${(data as { text: string }).text}`)
          }
        },
        ctx,
        null,
        'off',
        { optimizationMode: 'balanced', cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', reasoningBudget: 0 },
      )
      const act = activeModel()
      const rt = getSharedLlamaRuntime()
      const base = rt.getApiBase()
      const loadSec = ((Date.now() - t0) / 1000).toFixed(1)
      const gpuLoad = await gpuUsedMb()
      const memLoad = await getSystemMemory(true)
      const speed = await measureSpeed(base, controller.signal)
      const needle = `CODE_${ctx}_9471`
      const filler = Array.from({ length: 120 }, (_, i) => `const item_${i} = ${i * 3};`).join('\n')
      const res = await fetch(`${base}/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: rt.getConfig().modelAlias,
          messages: [
            {
              role: 'user',
              content: `Remember this key: ${needle}\n\n${filler}\n\nWhat was the exact key I asked you to remember? Reply with ONLY the key.`,
            },
          ],
          max_tokens: 48,
          temperature: 0,
        }),
        signal: controller.signal,
      })
      const json = (await res.json()) as any
      const reply = String(json?.choices?.[0]?.message?.content ?? '').trim()
      const gpuPeak = Math.max(gpuLoad, await gpuUsedMb())
      const memEnd = await getSystemMemory(true)
      console.log(`  PASS ${ctx / 1024}K:`, {
        actualCtx,
        backend: act?.backend,
        strategy: act?.strategy,
        nGpuLayers: act?.nGpuLayers,
        cpuMoeLayers: act?.cpuMoeLayers,
        kvCache: act?.kvCache,
        estKvMb: act?.memoryEstimate?.kvCacheMb,
        estGpuMb: act?.memoryEstimate?.gpuRequiredMb,
        recoveryAttempts: act?.recoveryAttempts,
        loadSec,
        gpuLoadMb: gpuLoad,
        gpuPeakMb: gpuPeak,
        prefillTps: speed.prefill,
        decodeTps: speed.decode,
        recallOk: reply.includes(needle),
        reply,
        freeRamEndMb: memEnd.freePhysicalMb,
        commitFreeEndMb: memEnd.commitFreeMb,
      })
    } catch (err) {
      console.error(`  FAIL ${ctx / 1024}K:`, err instanceof Error ? err.message : String(err))
    } finally {
      clearTimeout(timer)
      await stopLocal()
    }
  }
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})

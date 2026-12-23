import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { join } from 'node:path'
import { validateGGUF } from '../desktop/gguf.js'
import {
  activeModel,
  activate,
  buildOptimalLaunchPlan,
  getHardwareInfo,
  probeServerCapabilities,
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

const modelDir = join(dataDir, 'models', 'Qwen4-GSQ-RCO')
const models = [
  { label: 'IQ2_S', file: 'Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf' },
  { label: 'IQ3_XXS', file: 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf' },
]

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

async function run() {
  const mode = process.argv.includes('--live') ? 'live' : 'plan'
  const filter = process.argv.find((a) => a === 'IQ2_S' || a === 'IQ3_XXS')
  const selected = filter ? models.filter((m) => m.label === filter) : models

  console.log(`=== Locode Qwen4 Verification (${mode}) ===`)
  const hw = await getHardwareInfo()
  console.log('Hardware:', {
    gpu: hw.gpu,
    device: hw.device,
    runtimeBackend: hw.runtimeBackend,
    runtimePath: hw.runtimePath,
    ramMb: hw.ram,
    availableRamMb: hw.available,
    commitFreeMb: hw.commitFreeMb,
    commitLimitMb: hw.commitLimitMb,
    vramMb: hw.vram,
    freeVramMb: hw.freeVram,
    devices: hw.devices.map((d) => `${d.id}: ${d.name} (${d.freeMb}/${d.totalMb} MiB)`),
  })
  const caps = await probeServerCapabilities(hw.runtimePath || '')
  console.log('Capabilities:', caps)

  for (const m of selected) {
    const modelPath = join(modelDir, m.file)
    console.log(`\n--- ${m.label}: ${modelPath} ---`)
    const val = await validateGGUF(modelPath, { checkShards: true })
    if (!val.valid || !val.info) {
      console.error('INVALID GGUF:', val.errors)
      continue
    }
    const size = val.info.split?.totalShardSize ?? val.info.fileSize
    const plan = buildOptimalLaunchPlan({
      hardware: {
        totalRamMb: hw.ram,
        availableRamMb: hw.available,
        commitFreeMb: hw.commitFreeMb,
        totalVramMb: hw.vram,
        freeVramMb: hw.freeVram,
        device: hw.device,
        isUnifiedMemory: hw.isUnifiedMemory,
        logicalCores: hw.threads,
      },
      modelSizeBytes: size,
      arch: val.info.arch,
      contextSize: 8192,
      capabilities: caps,
    })
    console.log('Launch plan:', {
      backend: plan.backend,
      strategy: plan.strategy,
      nGpuLayers: plan.nGpuLayers,
      cpuMoeLayers: plan.cpuMoeLayers,
      kv: plan.cacheTypeK ?? 'f16',
      batch: `${plan.batchSize}/${plan.ubatchSize}`,
      threads: plan.threads,
      flashAttn: plan.flashAttn,
      extraArgs: plan.extraArgs,
      streamedTableMb: Math.round(plan.estimate.streamedTableMb),
      weightsMb: Math.round(plan.estimate.weightsMb),
      gpuRequiredMb: Math.round(plan.estimate.gpuRequiredMb),
      cpuRequiredMb: Math.round(plan.estimate.cpuRequiredMb),
      usableVramMb: Math.round(plan.estimate.usableVramMb),
      usableRamMb: Math.round(plan.estimate.usableRamMb),
      recommendedCpuMoeLayers: plan.estimate.recommendedCpuMoeLayers,
      risk: plan.estimate.risk,
      warnings: plan.estimate.warnings,
      explanation: plan.explanation,
    })

    if (mode !== 'live') continue

    const startMs = Date.now()
    const controller = new AbortController()
    const timeout = setTimeout(() => controller.abort(new Error('load timeout')), 180000)
    try {
      const ctx = await activate(
        modelPath,
        controller.signal,
        (type, data) => {
          if (type === 'localProgress' && data && 'text' in data) {
            console.log(`  [${type}] ${(data as { text: string }).text}`)
          }
        },
        8192,
        null,
        'off',
        { optimizationMode: 'balanced', reasoningBudget: 0 },
      )
      const loadSec = ((Date.now() - startMs) / 1000).toFixed(1)
      const act = activeModel()
      const rt = getSharedLlamaRuntime()
      const base = rt.getApiBase()
      const memAfterLoad = await getSystemMemory(true)
      const gpuLoadMb = await gpuUsedMb()
      console.log(`  LOADED in ${loadSec}s`, {
        backend: act?.backend,
        strategy: act?.strategy,
        serverPath: act?.serverPath,
        ctx,
        nGpuLayers: act?.nGpuLayers,
        cpuMoeLayers: act?.cpuMoeLayers,
        kvCache: act?.kvCache,
        lazyMode: act?.lazyMode,
        loadMode: act?.loadMode,
        noRepack: act?.noRepack,
        cacheRam: act?.cacheRam,
        fitOff: act?.fitOff,
        recoveryAttempts: act?.recoveryAttempts,
        gpuLoadMb,
        freeRamMb: memAfterLoad.freePhysicalMb,
        commitFreeMb: memAfterLoad.commitFreeMb,
      })
      const speed = await measureSpeed(base, controller.signal)
      const chatRes = await fetch(`${base}/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: rt.getConfig().modelAlias,
          messages: [{ role: 'user', content: 'Reply with ONLY the number: 19 + 23' }],
          max_tokens: 64,
          temperature: 0,
        }),
        signal: controller.signal,
      })
      const chatJson = (await chatRes.json()) as any
      const answer = String(chatJson?.choices?.[0]?.message?.content ?? '').trim()
      const peakGpu = await gpuUsedMb()
      const memAfterGen = await getSystemMemory(true)
      console.log(`  RESULT ${m.label}:`, {
        prefillTps: speed.prefill,
        decodeTps: speed.decode,
        mathAnswer: answer,
        mathOk: answer.includes('42'),
        peakGpuMb: Math.max(gpuLoadMb, peakGpu),
        freeRamMb: memAfterGen.freePhysicalMb,
        commitFreeMb: memAfterGen.commitFreeMb,
      })
    } catch (err) {
      console.error(`  FAILED ${m.label}:`, err instanceof Error ? err.message : String(err))
    } finally {
      clearTimeout(timeout)
      await stopLocal()
    }
  }
}

run().catch((err) => {
  console.error(err)
  process.exit(1)
})

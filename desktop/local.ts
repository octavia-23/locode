import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { stat } from 'node:fs/promises'
import { basename, join, isAbsolute } from 'node:path'
import { cpus, freemem } from 'node:os'
import { fileURLToPath } from 'node:url'
import { HardwareDetector } from '../src/hardware/detector.js'
import { getSharedLlamaRuntime } from '../src/providers/factory.js'
import {
  clearWorkingConfig,
  computeHardwareFingerprint,
  loadWorkingConfig,
  pruneStaleCalibrations,
  saveWorkingConfig,
  type WorkingConfig,
} from './calibration.js'
import {
  buildKvFallbackPlan,
  catalog,
  checkGGUF,
  download,
  estimateLoadMemory,
  estimateSafeGpuLayers,
  findCatalogEntryByPath,
  findMmprojForModel,
  isMmprojFile,
  normalizeEngineConfig,
  OPTIMIZATION_MODES,
  quantFit,
  recommend,
  recommendQuant,
  resolveContext,
  resolveFlashAttnCompatibility,
  resolveOptimizationPreset,
  resolveOptimalThreads,
  resolveQuant,
  type EngineConfig,
  type FlashAttnMode,
  type KvType,
  type MemoryEstimate,
  type OptimizationMode,
  type ThinkingLevel,
} from './catalog.js'
import { validateGGUF, type GGUFArchitectureInfo, type GGUFValidationResult } from './gguf.js'
import { recordMetric } from './metrics.js'

export type ThinkingCaps = {
  supported: boolean
  efforts: string[]
}

export type LoadFailureKind =
  | 'aborted'
  | 'missing_file'
  | 'invalid_binary'
  | 'oom'
  | 'flash_attn'
  | 'kv_cache'
  | 'unknown'

export type RecoveryAttempt = {
  backend: string
  nGpuLayers: number
  contextSize: number
  cacheTypeK?: KvType
  cacheTypeV?: KvType
  batchSize: number
  ubatchSize: number
  threads: number
  flashAttn: boolean
  autoKv: boolean
  label: string
  source: 'last-good' | 'primary' | 'kv-fallback' | 'partial-offload' | 'context-fallback' | 'cpu-fallback'
  estimate: MemoryEstimate
}

export type HardwareDevice = {
  id: string
  name: string
  totalMb: number
  freeMb: number
}

export type HardwareInfo = {
  cpu: string
  threads: number
  ram: number
  available: number
  gpu: string
  device?: string
  devices: HardwareDevice[]
  vram: number
  freeVram: number
  isUnifiedMemory: boolean
  fingerprint: string
  recommended: string
  context: number
}

async function probeThinkingCaps(apiBase: string): Promise<ThinkingCaps> {
  try {
    const base = apiBase.replace(/\/v1\/?$/, '')
    const res = await fetch(`${base}/props`, { signal: AbortSignal.timeout(2000) })
    if (!res.ok) return { supported: true, efforts: [] }
    const props = (await res.json()) as any
    const caps = props?.chat_template_caps || {}
    const tpl = typeof props?.chat_template === 'string' ? props.chat_template : ''
    const efforts = Array.isArray(caps.reasoning_effort_levels)
      ? caps.reasoning_effort_levels.filter((x: unknown): x is string => typeof x === 'string')
      : []
    const supported =
      efforts.length > 0 ||
      Boolean(caps.supports_reasoning_effort) ||
      Boolean(caps.supports_preserve_reasoning) ||
      tpl.includes('enable_thinking') ||
      tpl.includes('<think>')
    return { supported, efforts }
  } catch {
    return { supported: true, efforts: [] }
  }
}

type Report = (type: string, data?: object) => void
const server = fileURLToPath(new URL('./llama/llama-server.exe', import.meta.url))
function getDataDir(): string {
  return process.argv[2] || process.env.LOCODE_DATA_DIR || process.cwd()
}
function getModelsDir(): string {
  return join(getDataDir(), 'models')
}
const runtime = getSharedLlamaRuntime()
let active:
  | {
      path: string
      name: string
      backend: string
      context: number
      requestedContext?: number
      mmproj?: string
      vision: boolean
      thinkingCaps: ThinkingCaps
      engineKey: string
      kvCache: string
      autoKv: boolean
      nGpuLayers?: number
      batchSize?: number
      ubatchSize?: number
      threads?: number
      flashAttn?: boolean
      optimizationMode?: OptimizationMode
      memoryEstimate?: MemoryEstimate
      hardwareFingerprint?: string
      restoredFromLastGood?: boolean
      recoveryAttempts?: number
    }
  | undefined

export function activeModel() {
  return runtime.getStatus().isRunning ? active : undefined
}

export function listOptimizationModes() {
  return OPTIMIZATION_MODES
}

export async function deviceLabel(backend: string) {
  const hw = await (detection ??= detect())
  return hw.devices.find((d) => d.id === backend)?.name || hw.cpu || backend
}

export async function getHardwareInfo(): Promise<HardwareInfo> {
  return (detection ??= detect())
}

export async function inspectModelFile(path: string): Promise<GGUFValidationResult> {
  return validateGGUF(path, { checkShards: true })
}

export async function clearLastWorkingConfig(path: string): Promise<void> {
  await clearWorkingConfig(getDataDir(), path)
}

let detection: ReturnType<typeof detect> | undefined

async function detect(): Promise<HardwareInfo> {
  const profile = await HardwareDetector.getProfile()
  const { stdout, stderr } = await promisify(execFile)(server, ['--list-devices'], {
    windowsHide: true,
    timeout: 15000,
  }).catch(() => ({ stdout: '', stderr: '' }))
  const matches = [
    ...(stdout + '\n' + stderr).matchAll(/(Vulkan\d+): (.+) \((\d+) MiB, (\d+) MiB free\)/g),
  ]
  const devices: HardwareDevice[] = matches.map((match) => ({
    id: match[1],
    name: match[2].trim(),
    totalMb: Number(match[3]),
    freeMb: Number(match[4]),
  }))
  const gpu =
    devices.find((d) => d.name === profile.deviceName) ||
    devices.find((d) => /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(d.name)) ||
    devices[0]
  const vramFree = gpu ? gpu.freeMb : 0
  const ram = profile.totalRamMb
  const available = Math.round(freemem() / 1048576)
  const dedicated =
    !!gpu && (gpu.name === profile.deviceName || /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(gpu.name))
  const totalVram = dedicated ? profile.totalVramMb || gpu?.totalMb || 0 : 0
  const freeVram = dedicated ? vramFree : 0
  const isUnifiedMemory = profile.type === 'apple-silicon'
  const threadCount = profile.cpuThreads || cpus().length
  const fingerprint = computeHardwareFingerprint({
    cpuModel: profile.cpuModel,
    cpuThreads: threadCount,
    totalRamMb: ram,
    devices: devices.map((d) => ({ id: d.id, name: d.name, totalMb: d.totalMb })),
  })
  // Fire-and-forget cleanup of stale benchmark/working configs from prior hardware.
  void pruneStaleCalibrations(getDataDir(), fingerprint).catch(() => {})
  return {
    cpu: profile.cpuModel || cpus()[0]?.model || 'CPU',
    threads: threadCount,
    ram,
    available,
    gpu: gpu?.name || 'CPU mode',
    device: gpu?.id,
    devices,
    vram: totalVram,
    freeVram,
    isUnifiedMemory,
    fingerprint,
    ...recommend(ram, available, freeVram),
  }
}

function hasFlag(args: string[], names: string[]): boolean {
  return args.some((arg) => names.some((name) => arg === name || arg.startsWith(`${name}=`)))
}

export function classifyLoadError(error: unknown, signal?: AbortSignal): LoadFailureKind {
  if (signal?.aborted) return 'aborted'
  const msg = (error instanceof Error ? error.message : String(error)).toLowerCase()
  if (msg.includes('aborted') || msg.includes('cancelled')) return 'aborted'
  if (msg.includes('not found') && msg.includes('model')) return 'missing_file'
  if (msg.includes('enoent') || msg.includes('could not be found')) return 'invalid_binary'
  if (msg.includes('invalid or unsupported gguf') || msg.includes('corrupt gguf')) return 'invalid_binary'
  if (
    msg.includes('flash') &&
    (msg.includes('unsupported') || msg.includes('not supported') || msg.includes('invalid') || msg.includes('error'))
  ) {
    return 'flash_attn'
  }
  if (
    msg.includes('out of memory') ||
    msg.includes('failed to allocate') ||
    msg.includes('cuda_error_out_of_memory') ||
    msg.includes('vk::erroroutofdevicememory') ||
    msg.includes('vk_error_out_of_device_memory') ||
    msg.includes('erroroutofdevicememory') ||
    msg.includes('insufficient memory') ||
    msg.includes('alloc') && msg.includes('buffer') ||
    msg.includes('oom') ||
    msg.includes('bad_alloc')
  ) {
    return 'oom'
  }
  if (msg.includes('cache-type') || msg.includes('cache_type') || msg.includes('kv cache')) {
    return 'kv_cache'
  }
  return 'unknown'
}

export function mergeRuntimeExtraArgs(
  userArgs: string[],
  attempt: Pick<RecoveryAttempt, 'batchSize' | 'ubatchSize' | 'flashAttn'>,
  flags: { hasExtraBatch: boolean; hasExtraUbatch: boolean; hasExtraFlashAttn: boolean },
): string[] {
  const out = [...userArgs]
  if (!flags.hasExtraBatch) out.push('-b', String(attempt.batchSize))
  if (!flags.hasExtraUbatch) out.push('-ub', String(attempt.ubatchSize))
  if (!flags.hasExtraFlashAttn) out.push('-fa', attempt.flashAttn ? 'on' : 'off')
  return out
}

export type BuildRecoveryLadderInput = {
  backends: string[]
  detectedDevice?: string
  detectedDevices: HardwareDevice[]
  detectedFreeVram: number
  detectedTotalVram: number
  totalRamMb: number
  availableRamMb: number
  isUnifiedMemory?: boolean
  logicalCores: number
  targetContext: number
  requestedContext?: number
  modelSizeBytes: number
  mmprojSizeBytes?: number
  arch?: Partial<GGUFArchitectureInfo>
  engine: ReturnType<typeof normalizeEngineConfig>
  lastKnownGood?: WorkingConfig
}

function isDedicatedName(name: string): boolean {
  return /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(name)
}

function attemptSignature(a: RecoveryAttempt): string {
  return [
    a.backend,
    a.nGpuLayers,
    a.contextSize,
    a.cacheTypeK ?? 'f16',
    a.cacheTypeV ?? 'f16',
    a.batchSize,
    a.ubatchSize,
    a.flashAttn ? 'fa1' : 'fa0',
  ].join('|')
}

export function buildRecoveryLadder(input: BuildRecoveryLadderInput): RecoveryAttempt[] {
  const { engine } = input
  const mode: OptimizationMode = engine.optimizationMode ?? 'balanced'
  const preset = resolveOptimizationPreset(mode)
  const threads = resolveOptimalThreads(input.logicalCores, mode, engine.threads)
  const baseBatch = engine.batchSize ?? preset.batchSize
  const baseUbatch = Math.min(baseBatch, engine.ubatchSize ?? preset.ubatchSize)
  const hasExtraKvFlag = hasFlag(engine.extraArgs, ['--cache-type-k', '-ctk', '--cache-type-v', '-ctv'])
  const hasExplicitKv = Boolean(engine.cacheTypeK || engine.cacheTypeV || hasExtraKvFlag)
  const hasExplicitLayers = engine.nGpuLayers !== undefined
  const requestedFa: FlashAttnMode = engine.flashAttn ?? preset.flashAttn
  const layersTotal = input.arch?.blockCount && input.arch.blockCount > 0 ? input.arch.blockCount : 32

  const attempts: RecoveryAttempt[] = []
  const seen = new Set<string>()

  const pushAttempt = (candidate: Omit<RecoveryAttempt, 'estimate'>) => {
    const dev = input.detectedDevices.find((d) => d.id === candidate.backend)
    const isCpu = candidate.backend === 'cpu'
    const isDedicated =
      !isCpu && (candidate.backend === input.detectedDevice ? input.detectedTotalVram > 0 : Boolean(dev && isDedicatedName(dev.name)))
    const freeVramMb = isCpu
      ? 0
      : candidate.backend === input.detectedDevice
        ? input.detectedFreeVram
        : dev?.freeMb ?? 0
    const totalVramMb = isCpu
      ? 0
      : candidate.backend === input.detectedDevice
        ? input.detectedTotalVram
        : dev?.totalMb ?? freeVramMb
    const estimate = estimateLoadMemory({
      modelSizeBytes: input.modelSizeBytes,
      contextSize: candidate.contextSize,
      cacheTypeK: candidate.cacheTypeK,
      cacheTypeV: candidate.cacheTypeV,
      batchSize: candidate.batchSize,
      ubatchSize: candidate.ubatchSize,
      flashAttn: candidate.flashAttn,
      mmprojSizeBytes: input.mmprojSizeBytes,
      nGpuLayers: isCpu ? 0 : candidate.nGpuLayers,
      arch: input.arch,
      hardware: {
        totalRamMb: input.totalRamMb,
        availableRamMb: input.availableRamMb,
        totalVramMb: isDedicated ? totalVramMb : 0,
        freeVramMb: isDedicated ? freeVramMb : 0,
        isUnifiedMemory: input.isUnifiedMemory,
      },
      optimizationMode: mode,
    })
    const full: RecoveryAttempt = { ...candidate, estimate }
    const sig = attemptSignature(full)
    if (seen.has(sig)) return
    seen.add(sig)
    attempts.push(full)
  }

  // 1. Promote last-known-good config when it still honors the user's backend/context choice.
  if (input.lastKnownGood) {
    const lkg = input.lastKnownGood
    const backendAllowed = input.backends.includes(lkg.backend)
    const contextAllowed =
      input.requestedContext === undefined || lkg.context === input.requestedContext
    const layersAllowed = !hasExplicitLayers || lkg.nGpuLayers === engine.nGpuLayers
    if (backendAllowed && contextAllowed && layersAllowed) {
      const fa = resolveFlashAttnCompatibility({
        backend: lkg.backend,
        cacheTypeK: lkg.cacheTypeK,
        cacheTypeV: lkg.cacheTypeV,
        requested: lkg.flashAttnMode ?? (lkg.flashAttn === false ? 'off' : requestedFa),
        arch: input.arch?.architecture,
      })
      pushAttempt({
        backend: lkg.backend,
        nGpuLayers: lkg.backend === 'cpu' ? 0 : lkg.nGpuLayers,
        contextSize: lkg.context,
        cacheTypeK: lkg.cacheTypeK,
        cacheTypeV: lkg.cacheTypeV,
        batchSize: lkg.batchSize ?? baseBatch,
        ubatchSize: Math.min(lkg.batchSize ?? baseBatch, lkg.ubatchSize ?? baseUbatch),
        threads: lkg.threads ?? threads,
        flashAttn: fa.enabled,
        autoKv: Boolean(lkg.autoKv),
        label: `Last working (${lkg.backend}, ${Math.round(lkg.context / 1024)}K, ${lkg.cacheTypeK || 'f16'})`,
        source: 'last-good',
      })
    }
  }

  for (const backend of input.backends) {
    const cpu = backend === 'cpu'
    const selectedDevice = input.detectedDevices.find((d) => d.id === backend)
    const freeDedicatedMb = cpu
      ? 0
      : backend === input.detectedDevice
        ? input.detectedFreeVram
        : selectedDevice && isDedicatedName(selectedDevice.name)
          ? selectedDevice.freeMb
          : 0
    const contextSize =
      input.requestedContext === undefined && cpu
        ? Math.min(input.targetContext, preset.cpuContextCap)
        : input.requestedContext === undefined
          ? Math.min(input.targetContext, preset.maxAutoContext)
          : input.targetContext

    if (cpu) {
      const kvK = hasExplicitKv ? engine.cacheTypeK : preset.preferQuantizedKv ? preset.defaultKv : engine.cacheTypeK
      const kvV = hasExplicitKv ? engine.cacheTypeV : preset.preferQuantizedKv ? preset.defaultKv : engine.cacheTypeV
      const fa = resolveFlashAttnCompatibility({
        backend: 'cpu',
        cacheTypeK: kvK,
        cacheTypeV: kvV,
        requested: requestedFa,
        arch: input.arch?.architecture,
      })
      pushAttempt({
        backend: 'cpu',
        nGpuLayers: 0,
        contextSize,
        cacheTypeK: kvK,
        cacheTypeV: kvV,
        batchSize: Math.min(baseBatch, 1024),
        ubatchSize: Math.min(baseUbatch, 256),
        threads,
        flashAttn: fa.enabled,
        autoKv: !hasExplicitKv && Boolean(kvK),
        label: `CPU (${Math.round(contextSize / 1024)}K)`,
        source: 'cpu-fallback',
      })
      continue
    }

    const kvAttempts = hasExplicitKv
      ? buildKvFallbackPlan(freeDedicatedMb, contextSize, engine.cacheTypeK, engine.cacheTypeV, hasExtraKvFlag)
      : preset.preferQuantizedKv && preset.defaultKv
        ? [
            { cacheTypeK: preset.defaultKv, cacheTypeV: preset.defaultKv, auto: true },
            ...buildKvFallbackPlan(freeDedicatedMb, contextSize, undefined, undefined, false),
          ]
        : buildKvFallbackPlan(freeDedicatedMb, contextSize, undefined, undefined, false)

    const primaryNgl = engine.nGpuLayers ?? 999
    for (let i = 0; i < kvAttempts.length; i++) {
      const kv = kvAttempts[i]
      const fa = resolveFlashAttnCompatibility({
        backend,
        cacheTypeK: kv.cacheTypeK,
        cacheTypeV: kv.cacheTypeV,
        requested: requestedFa,
        arch: input.arch?.architecture,
      })
      pushAttempt({
        backend,
        nGpuLayers: primaryNgl,
        contextSize,
        cacheTypeK: kv.cacheTypeK,
        cacheTypeV: kv.cacheTypeV,
        batchSize: baseBatch,
        ubatchSize: baseUbatch,
        threads,
        flashAttn: fa.enabled,
        autoKv: kv.auto,
        label: `${backend} (${Math.round(contextSize / 1024)}K, ${kv.cacheTypeK || 'f16'})`,
        source: i === 0 ? 'primary' : 'kv-fallback',
      })
    }

    // Partial GPU offload ladder when memory estimate warns full offload may OOM (only if user didn't pin nGpuLayers).
    if (!hasExplicitLayers && freeDedicatedMb > 0) {
      const safestKv = kvAttempts[kvAttempts.length - 1]
      const probeKvK = hasExplicitKv ? engine.cacheTypeK : (preset.preferQuantizedKv ? preset.defaultKv : 'q8_0')
      const probeKvV = hasExplicitKv ? engine.cacheTypeV : (preset.preferQuantizedKv ? preset.defaultKv : 'q8_0')
      const probeFa = resolveFlashAttnCompatibility({
        backend,
        cacheTypeK: probeKvK,
        cacheTypeV: probeKvV,
        requested: requestedFa,
        arch: input.arch?.architecture,
      })
      const probeEst = estimateLoadMemory({
        modelSizeBytes: input.modelSizeBytes,
        contextSize,
        cacheTypeK: probeKvK,
        cacheTypeV: probeKvV,
        batchSize: Math.min(baseBatch, 512),
        ubatchSize: Math.min(baseUbatch, 128),
        flashAttn: probeFa.enabled,
        mmprojSizeBytes: input.mmprojSizeBytes,
        nGpuLayers: layersTotal,
        arch: input.arch,
        hardware: {
          totalRamMb: input.totalRamMb,
          availableRamMb: input.availableRamMb,
          totalVramMb: input.detectedTotalVram,
          freeVramMb: freeDedicatedMb,
          isUnifiedMemory: input.isUnifiedMemory,
        },
        optimizationMode: mode,
      })
      const safeLayers = estimateSafeGpuLayers(probeEst)
      const shouldTryPartial =
        probeEst.risk === 'oom' || probeEst.risk === 'high' || safeLayers < layersTotal
      if (shouldTryPartial && safeLayers > 0 && safeLayers < layersTotal) {
        const kvK = hasExplicitKv ? safestKv.cacheTypeK : probeKvK
        const kvV = hasExplicitKv ? safestKv.cacheTypeV : probeKvV
        pushAttempt({
          backend,
          nGpuLayers: safeLayers,
          contextSize,
          cacheTypeK: kvK,
          cacheTypeV: kvV,
          batchSize: Math.min(baseBatch, 512),
          ubatchSize: Math.min(baseUbatch, 128),
          threads,
          flashAttn: probeFa.enabled,
          autoKv: !hasExplicitKv,
          label: `${backend} partial (${safeLayers}/${layersTotal} layers, ${Math.round(contextSize / 1024)}K)`,
          source: 'partial-offload',
        })
        if (safeLayers >= 8) {
          const halfLayers = Math.max(1, Math.floor(safeLayers / 2))
          pushAttempt({
            backend,
            nGpuLayers: halfLayers,
            contextSize,
            cacheTypeK: kvK,
            cacheTypeV: kvV,
            batchSize: Math.min(baseBatch, 512),
            ubatchSize: Math.min(baseUbatch, 128),
            threads,
            flashAttn: probeFa.enabled,
            autoKv: !hasExplicitKv,
            label: `${backend} partial (${halfLayers}/${layersTotal} layers, ${Math.round(contextSize / 1024)}K)`,
            source: 'partial-offload',
          })
        }
      }

      // Auto-context reduction step before giving up to CPU (only when context is auto).
      if (input.requestedContext === undefined && contextSize > 4096) {
        const reducedCtx = contextSize > 16384 ? 16384 : contextSize > 8192 ? 8192 : 4096
        const kvK = hasExplicitKv ? engine.cacheTypeK : 'q4_0'
        const kvV = hasExplicitKv ? engine.cacheTypeV : 'q4_0'
        const fa = resolveFlashAttnCompatibility({
          backend,
          cacheTypeK: kvK,
          cacheTypeV: kvV,
          requested: 'on',
          arch: input.arch?.architecture,
        })
        pushAttempt({
          backend,
          nGpuLayers: safeLayers > 0 && safeLayers < layersTotal ? safeLayers : primaryNgl,
          contextSize: reducedCtx,
          cacheTypeK: kvK,
          cacheTypeV: kvV,
          batchSize: Math.min(baseBatch, 512),
          ubatchSize: Math.min(baseUbatch, 128),
          threads,
          flashAttn: fa.enabled,
          autoKv: !hasExplicitKv,
          label: `${backend} reduced context (${Math.round(reducedCtx / 1024)}K, ${kvK || 'f16'})`,
          source: 'context-fallback',
        })
      }
    }
  }

  return attempts
}

export async function estimateModelLoad(
  path: string,
  options?: {
    context?: number
    mmproj?: string | null
    engine?: EngineConfig
  },
): Promise<{ validation: GGUFValidationResult; estimate?: MemoryEstimate; hardware: HardwareInfo }> {
  const hardware = await getHardwareInfo()
  const validation = await validateGGUF(path, { checkShards: true })
  if (!validation.valid || !validation.info) {
    return { validation, hardware }
  }
  const engine = normalizeEngineConfig(options?.engine)
  const mode = engine.optimizationMode ?? 'balanced'
  const preset = resolveOptimizationPreset(mode)
  const contextSize = resolveContext(options?.context, Math.min(hardware.context, preset.maxAutoContext))
  const mmprojPath =
    options?.mmproj === null
      ? undefined
      : typeof options?.mmproj === 'string'
        ? options.mmproj
        : await findMmprojForModel(path)
  const mmprojSizeBytes = mmprojPath ? (await stat(mmprojPath).catch(() => null))?.size : undefined
  const modelSizeBytes = validation.info.split?.totalShardSize ?? validation.info.fileSize
  const kvK = engine.cacheTypeK ?? (preset.preferQuantizedKv ? preset.defaultKv : undefined)
  const kvV = engine.cacheTypeV ?? (preset.preferQuantizedKv ? preset.defaultKv : undefined)
  const fa = resolveFlashAttnCompatibility({
    backend: engine.device || hardware.device || 'cpu',
    cacheTypeK: kvK,
    cacheTypeV: kvV,
    requested: engine.flashAttn ?? preset.flashAttn,
    arch: validation.info.arch.architecture,
  })
  const estimate = estimateLoadMemory({
    modelSizeBytes,
    contextSize,
    cacheTypeK: kvK,
    cacheTypeV: kvV,
    batchSize: engine.batchSize ?? preset.batchSize,
    ubatchSize: engine.ubatchSize ?? preset.ubatchSize,
    flashAttn: fa.enabled,
    mmprojSizeBytes,
    nGpuLayers: engine.nGpuLayers,
    arch: validation.info.arch,
    hardware: {
      totalRamMb: hardware.ram,
      availableRamMb: Math.round(freemem() / 1048576),
      totalVramMb: hardware.vram,
      freeVramMb: hardware.freeVram,
      isUnifiedMemory: hardware.isUnifiedMemory,
    },
    optimizationMode: mode,
  })
  return { validation, estimate, hardware }
}

export async function library(report: Report) {
  const dir = getModelsDir()
  detection ??= detect()
  const hardware = await detection
  const models = await Promise.all(
    catalog.map(async (m) => {
      const quants = await Promise.all(
        m.quants.map(async (q) => {
          let installedAll = true
          let partialBytes = 0
          for (const part of q.parts) {
            const pPath = join(dir, basename(part.file))
            const fullSize = (await stat(pPath).catch(() => null))?.size
            if (fullSize === part.size) {
              partialBytes += part.size
            } else {
              installedAll = false
              partialBytes += (await stat(pPath + '.part').catch(() => null))?.size || 0
            }
          }
          const primaryPath = join(dir, basename(q.parts[0].file))
          return {
            id: q.id,
            label: q.label,
            size: q.size,
            parts: q.parts.length,
            path: primaryPath,
            installed: installedAll,
            partial: installedAll ? 0 : partialBytes,
            fit: quantFit(q.size, hardware.ram, hardware.vram),
          }
        }),
      )
      const recQuantId = recommendQuant(m, hardware.ram, hardware.vram)
      const rec = quants.find((q) => q.id === recQuantId) || quants[0]
      return {
        id: m.id,
        name: m.name,
        publisher: m.publisher,
        tag: m.tag,
        defaultQuant: m.defaultQuant,
        recommendedQuant: recQuantId,
        quants,
        size: rec.size,
        path: rec.path,
        installed: rec.installed,
        partial: rec.partial,
      }
    }),
  )
  report('library', { hardware, models })
}

export async function stopLocal() {
  active = undefined
  await runtime.stopAndWait()
}

export async function activate(
  path: string,
  signal: AbortSignal,
  report: Report,
  requestedContext?: number,
  requestedMmproj?: string | null,
  _requestedThinking?: ThinkingLevel,
  requestedEngine?: EngineConfig,
) {
  if (!isAbsolute(path)) throw Error('Choose a local GGUF model.')
  if (isMmprojFile(path)) {
    throw Error(
      'That file is a vision projector (mmproj), not a standalone model. Open the main model GGUF first, then attach this file as its vision projector.',
    )
  }
  const validation = await validateGGUF(path, { checkShards: true })
  if (!validation.valid || !validation.info) {
    throw Error(validation.errors[0] || 'Invalid or unsupported GGUF file.')
  }
  const modelInfo = validation.info
  const modelStat = await stat(path)
  const engine = normalizeEngineConfig(requestedEngine)
  if (engine.blockedExtraArgs.length > 0) {
    throw Error(
      `Disallowed engine flag(s) in extraArgs: ${engine.blockedExtraArgs.join(', ')}. Locode restricts network, WebUI, offline, and file-path overrides.`,
    )
  }
  if (engine.serverPath) {
    if (!isAbsolute(engine.serverPath)) throw Error('Choose an absolute path for the engine binary.')
    const info = await stat(engine.serverPath).catch(() => null)
    if (!info?.isFile()) throw Error('Custom engine binary not found: ' + engine.serverPath)
  }
  let mmprojPath: string | undefined
  if (requestedMmproj === null) {
    mmprojPath = undefined
  } else if (typeof requestedMmproj === 'string') {
    if (!isAbsolute(requestedMmproj)) throw Error('Choose a local mmproj GGUF file.')
    await checkGGUF(requestedMmproj)
    mmprojPath = requestedMmproj
  } else {
    mmprojPath = await findMmprojForModel(path)
  }
  const mmprojSizeBytes = mmprojPath ? (await stat(mmprojPath).catch(() => null))?.size : undefined
  const knownEntry = findCatalogEntryByPath(getModelsDir(), path)
  const name = knownEntry
    ? knownEntry.model.quants.length > 1
      ? `${knownEntry.model.name} (${knownEntry.quant.label})`
      : knownEntry.model.name
    : modelInfo.arch.name || basename(path).replace(/\.gguf$/i, '')
  const modelAlias = knownEntry?.model.id || 'locode-gguf'
  detection ??= detect()
  const hw = await detection
  const liveAvailableRamMb = Math.round(freemem() / 1048576)
  const targetContext = resolveContext(requestedContext, hw.context)
  const currentActive = activeModel()
  if (
    currentActive &&
    currentActive.path === path &&
    currentActive.mmproj === mmprojPath &&
    currentActive.engineKey === engine.key &&
    (currentActive.context === targetContext ||
      (requestedContext === undefined && currentActive.requestedContext === undefined)) &&
    (await runtime.checkExistingServer())
  ) {
    signal.throwIfAborted()
    report('localReady', active)
    return runtime.getConfig().contextSize
  }
  signal.throwIfAborted()
  await stopLocal()
  const deviceChoice = engine.device
  const backends =
    deviceChoice === 'cpu'
      ? ['cpu']
      : deviceChoice && deviceChoice !== 'auto'
        ? [deviceChoice, 'cpu']
        : hw.device
          ? [hw.device, 'cpu']
          : ['cpu']

  const lastKnownGood = await loadWorkingConfig(getDataDir(), path, hw.fingerprint, {
    modelSize: modelStat.size,
    modelMtimeMs: modelStat.mtimeMs,
    engineKey: engine.key,
  })
  const hasExtraKvFlag = hasFlag(engine.extraArgs, ['--cache-type-k', '-ctk', '--cache-type-v', '-ctv'])
  const hasExtraBatch = hasFlag(engine.extraArgs, ['-b', '--batch-size'])
  const hasExtraUbatch = hasFlag(engine.extraArgs, ['-ub', '--ubatch-size'])
  const hasExtraFlashAttn = hasFlag(engine.extraArgs, ['-fa', '--flash-attn'])
  const modelSizeBytes = modelInfo.split?.totalShardSize ?? modelInfo.fileSize

  const ladder = buildRecoveryLadder({
    backends,
    detectedDevice: hw.device,
    detectedDevices: hw.devices,
    detectedFreeVram: hw.freeVram,
    detectedTotalVram: hw.vram,
    totalRamMb: hw.ram,
    availableRamMb: liveAvailableRamMb,
    isUnifiedMemory: hw.isUnifiedMemory,
    logicalCores: hw.threads,
    targetContext,
    requestedContext,
    modelSizeBytes,
    mmprojSizeBytes,
    arch: modelInfo.arch,
    engine,
    lastKnownGood,
  })

  const update = (text: string) => report('localProgress', { text })
  let lastError: unknown
  let disableFlashAttnForSession = false
  let attempted = 0

  for (let i = 0; i < ladder.length; i++) {
    const step = ladder[i]
    attempted++
    const useFlashAttn = disableFlashAttnForSession && !hasExtraFlashAttn ? false : step.flashAttn
    const effectiveAttempt = { ...step, flashAttn: useFlashAttn }
    const mergedExtraArgs = mergeRuntimeExtraArgs(engine.extraArgs, effectiveAttempt, {
      hasExtraBatch,
      hasExtraUbatch,
      hasExtraFlashAttn,
    })

    if (step.estimate.warnings.length > 0 && i === 0) {
      update(`${step.estimate.warnings[0]} Starting ${step.label}…`)
    }

    const loadStart = Date.now()
    runtime.setConfig({
      managed: true,
      serverPath: engine.serverPath || server,
      modelPath: path,
      modelAlias,
      port: 8081,
      host: '127.0.0.1',
      autoPort: true,
      device: step.backend,
      nGpuLayers: step.backend === 'cpu' ? 0 : step.nGpuLayers,
      threads: step.threads,
      cacheTypeK: step.cacheTypeK,
      cacheTypeV: step.cacheTypeV,
      extraArgs: mergedExtraArgs,
      contextSize: step.contextSize,
      mmprojPath,
      reasoning: engine.reasoningBudget === 0 ? 'off' : 'auto',
      reasoningBudget: engine.reasoningBudget,
    })

    try {
      await runtime.ensureReady(update, signal)
      signal.throwIfAborted()
      const loadMs = Date.now() - loadStart
      const thinkingCaps = await probeThinkingCaps(runtime.getApiBase())
      const kvK = step.cacheTypeK
      const kvV = step.cacheTypeV
      const kvCache = hasExtraKvFlag
        ? 'custom'
        : kvK === kvV
          ? kvK || 'f16'
          : `${kvK || 'f16'}/${kvV || 'f16'}`
      const actualCtx = runtime.getConfig().contextSize

      await saveWorkingConfig(getDataDir(), {
        modelPath: path,
        modelSize: modelStat.size,
        modelMtimeMs: modelStat.mtimeMs,
        engineKey: engine.key,
        hardwareFingerprint: hw.fingerprint,
        backend: step.backend,
        nGpuLayers: step.backend === 'cpu' ? 0 : step.nGpuLayers,
        context: actualCtx,
        cacheTypeK: step.cacheTypeK,
        cacheTypeV: step.cacheTypeV,
        batchSize: step.batchSize,
        ubatchSize: step.ubatchSize,
        threads: step.threads,
        flashAttn: useFlashAttn,
        flashAttnMode: engine.flashAttn,
        optimizationMode: engine.optimizationMode ?? 'balanced',
        autoKv: step.autoKv,
        verifiedAt: Date.now(),
        lastLoadMs: loadMs,
      }).catch(() => {})

      active = {
        path,
        name,
        backend: step.backend,
        context: actualCtx,
        requestedContext,
        mmproj: mmprojPath,
        vision: Boolean(mmprojPath),
        thinkingCaps,
        engineKey: engine.key,
        kvCache,
        autoKv: step.autoKv,
        nGpuLayers: step.backend === 'cpu' ? 0 : step.nGpuLayers,
        batchSize: step.batchSize,
        ubatchSize: step.ubatchSize,
        threads: step.threads,
        flashAttn: useFlashAttn,
        optimizationMode: engine.optimizationMode ?? 'balanced',
        memoryEstimate: step.estimate,
        hardwareFingerprint: hw.fingerprint,
        restoredFromLastGood: step.source === 'last-good',
        recoveryAttempts: attempted,
      }
      await recordMetric(getDataDir(), {
        modelId: path,
        modelName: name,
        quant: modelInfo.arch?.fileType !== undefined ? String(modelInfo.arch.fileType) : undefined,
        optimizationMode: engine.optimizationMode ?? 'balanced',
        contextSize: actualCtx,
        gpuLayers: step.backend === 'cpu' ? 0 : step.nGpuLayers,
        kvCache,
        backend: step.backend,
        loadMs,
        peakRamMb: Math.max(0, Math.round(hw.ram - liveAvailableRamMb)),
        peakVramMb: step.backend === 'cpu' ? 0 : Math.max(0, Math.round(hw.vram - hw.freeVram)),
        hardwareFingerprint: hw.fingerprint,
      }).catch(() => {})
      report('localReady', active)
      return actualCtx
    } catch (error) {
      lastError = error
      await stopLocal()
      signal.throwIfAborted()
      const kind = classifyLoadError(error, signal)
      if (kind === 'missing_file' || kind === 'invalid_binary' || kind === 'aborted') {
        throw error
      }
      if (kind === 'flash_attn' && !hasExtraFlashAttn) {
        disableFlashAttnForSession = true
      }
      if (i + 1 < ladder.length) {
        const next = ladder[i + 1]
        const reason =
          kind === 'oom'
            ? 'Out of memory'
            : kind === 'flash_attn'
              ? 'Flash attention incompatible'
              : kind === 'kv_cache'
                ? 'KV cache configuration rejected'
                : 'Load failed'
        update(`${reason} on ${step.label}. Retrying with ${next.label}…`)
        continue
      }
    }
  }
  if (lastError) throw lastError
  throw Error('Unable to load this GGUF.')
}

function formatRate(bytesPerSecond: number): string {
  if (bytesPerSecond <= 0) return ''
  if (bytesPerSecond >= 1048576) return `${(bytesPerSecond / 1048576).toFixed(1)} MB/s`
  return `${Math.round(bytesPerSecond / 1024)} KB/s`
}

function formatEta(seconds?: number): string {
  if (!seconds || !Number.isFinite(seconds) || seconds <= 0) return ''
  if (seconds < 60) return `${seconds}s left`
  const m = Math.floor(seconds / 60)
  const s = seconds % 60
  return s > 0 ? `${m}m ${s}s left` : `${m}m left`
}

export async function loadLocal(
  request: {
    modelId?: string
    quantId?: string
    path?: string
    context?: number
    mmproj?: string | null
    thinking?: ThinkingLevel
    engine?: EngineConfig
  },
  signal: AbortSignal,
  report: Report,
) {
  const item = catalog.find((m) => m.id === request.modelId)
  let path = request.path
  if (item) {
    const quant = resolveQuant(item, request.quantId)
    const partSuffix = (idx?: number, count?: number) =>
      count && count > 1 && idx !== undefined ? ` · part ${idx + 1}/${count}` : ''
    path = await download(
      getModelsDir(),
      item,
      signal,
      () => {},
      quant.parts,
      {
        validateGguf: true,
        onStats: (stats) => {
          const speed = formatRate(stats.bytesPerSecond)
          const eta = formatEta(stats.etaSeconds)
          const extras = [speed, eta].filter(Boolean).join(' · ')
          const text =
            stats.phase === 'verifying'
              ? `Verifying checksum for ${item.name} (${quant.label})…`
              : stats.phase === 'resuming'
                ? `Resuming ${item.name} (${quant.label}${partSuffix(stats.partIndex, stats.partCount)})…`
                : `Downloading ${item.name} (${quant.label}${partSuffix(stats.partIndex, stats.partCount)})${extras ? ` · ${extras}` : ''}`
          report('localProgress', {
            text,
            bytes: stats.bytes,
            total: stats.total,
            bytesPerSecond: stats.bytesPerSecond,
            etaSeconds: stats.etaSeconds,
            phase: stats.phase,
            resumedBytes: stats.resumedBytes,
          })
        },
      },
    )
    await library(report)
  }
  if (!path) throw Error('Choose a GGUF model.')
  await activate(path, signal, report, request.context, request.mmproj, request.thinking, request.engine)
}

export function serverExited() {
  if (active && !runtime.getStatus().isRunning) {
    active = undefined
    return true
  }
  return false
}

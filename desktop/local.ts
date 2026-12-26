import { evaluateFit, rankQuants, type ArchitectureMap } from './recommendations.js'
import {
  hasFlag,
  DEFAULT_AGENT_CACHE_REUSE,
  mergeRuntimeExtraArgs,
  autotuneModelConfig,
  shouldUseHybridMemoryFlags,
} from './autotune.js'
export {
  DEFAULT_AGENT_CACHE_REUSE,
  mergeRuntimeExtraArgs,
  autotuneModelConfig,
  buildOptimalLaunchPlan,
  shouldUseHybridMemoryFlags,
} from './autotune.js'
import { getSystemMemory } from './sysmem.js'
import { buildPleArgs, findStandalonePleTable, supportsPleFlag } from './ple.js'
import { measureSpeed } from './calibration.js'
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
  resolveContext,
  resolveFlashAttnCompatibility,
  resolveOptimizationPreset,
  resolveOptimalThreads,
  resolveQuant,
  type EngineConfig,
  type FlashAttnMode,
  type KvType,
  type MemoryEstimate,
  type OffloadStrategy,
  type OptimizationMode,
  type ThinkingLevel,
} from './catalog.js'
import { validateGGUF, type GGUFArchitectureInfo, type GGUFValidationResult } from './gguf.js'
import { recordMetric } from './metrics.js'
import {
  StrataServerProcess,
  buildStrataArgs,
  buildStrataEnv,
  discoverStrataRuntime,
  inspectStrataPack,
  mapKvTypeToStrataKvMode,
  prepareStrataPack,
  selectInferenceEngine,
  type InferenceEngineId,
  type StrataPackPaths,
  type StrataRuntimeInfo,
} from './strata.js'
export {
  StrataServerProcess,
  buildStrataArgs,
  buildStrataEnv,
  discoverStrataRuntime,
  inspectStrataPack,
  mapKvTypeToStrataKvMode,
  prepareStrataPack,
  selectInferenceEngine,
  type InferenceEngineId,
  type StrataPackPaths,
  type StrataRuntimeInfo,
} from './strata.js'

export type ThinkingCaps = {
  supported: boolean
  efforts: string[]
}

export type LoadFailureKind =
  'aborted' | 'missing_file' | 'invalid_binary' | 'oom' | 'flash_attn' | 'kv_cache' | 'unknown'

export type ServerCapabilities = {
  binaryPath: string
  probed: boolean
  nCpuMoe: boolean
  overrideTensor: boolean
  flashAttn: boolean
  cacheTypeK: boolean
  cacheTypeV: boolean
  cacheReuse: boolean
  slotPromptSimilarity: boolean
  mmap: boolean
  mlock: boolean
  fit: boolean
  lazyMode?: boolean
  loadMode?: boolean
  noRepack?: boolean
  cacheRam?: boolean
  moeCacheFit?: boolean
  ple?: boolean
  specType?: boolean
  ngramSimple?: boolean
  draftMtp?: boolean
  specDraftNMax?: boolean
}

export type RecoveryAttempt = {
  backend: string
  serverPath?: string
  nGpuLayers: number
  cpuMoeLayers?: number
  contextSize: number
  cacheTypeK?: KvType
  cacheTypeV?: KvType
  batchSize: number
  ubatchSize: number
  threads: number
  flashAttn: boolean
  cacheReuse?: number
  lazyMode?: 'on' | 'off'
  loadMode?: 'mmap' | 'auto'
  noRepack?: boolean
  cacheRam?: number
  fitOff?: boolean
  specType?: 'ngram-simple' | 'draft-mtp' | 'ngram-mod'
  specDraftMax?: number
  strategy?: OffloadStrategy
  autoKv: boolean
  label: string
  source:
    | 'autotuned'
    | 'last-good'
    | 'primary'
    | 'moe-hybrid'
    | 'kv-fallback'
    | 'partial-offload'
    | 'context-fallback'
    | 'cpu-fallback'
  estimate: MemoryEstimate
}

export type OptimalLaunchPlanInput = {
  hardware: {
    totalRamMb: number
    availableRamMb: number
    commitFreeMb?: number
    totalVramMb: number
    freeVramMb: number
    device?: string
    isUnifiedMemory?: boolean
    logicalCores: number
  }
  modelSizeBytes: number
  mmprojSizeBytes?: number
  arch?: Partial<GGUFArchitectureInfo>
  contextSize: number
  requestedContext?: number
  engine?: EngineConfig
  capabilities?: ServerCapabilities
  backend?: string
}

export type OptimalLaunchPlan = {
  backend: string
  nGpuLayers: number
  cpuMoeLayers: number
  contextSize: number
  cacheTypeK?: KvType
  cacheTypeV?: KvType
  batchSize: number
  ubatchSize: number
  threads: number
  flashAttn: boolean
  cacheReuse?: number
  lazyMode?: 'on' | 'off'
  loadMode?: 'mmap' | 'auto'
  noRepack?: boolean
  cacheRam?: number
  fitOff?: boolean
  specType?: 'ngram-simple' | 'draft-mtp' | 'ngram-mod'
  specDraftMax?: number
  strategy: OffloadStrategy
  estimate: MemoryEstimate
  extraArgs: string[]
  explanation: string
}

export type AutotuneCandidate = OptimalLaunchPlan & {
  id: string
  label: string
  heuristicScore: number
  measuredPrefill?: number
  measuredDecode?: number
  measuredScore?: number
}

export type AutotuneInput = OptimalLaunchPlanInput & {
  maxCandidates?: number
  maxBenchmarks?: number
  benchmark?: (candidate: AutotuneCandidate) => Promise<{ prefill: number; decode: number }>
}

export type AutotuneResult = {
  best: AutotuneCandidate
  candidates: AutotuneCandidate[]
  benchmarked: number
}

export type HardwareDevice = {
  id: string
  name: string
  totalMb: number
  freeMb: number
  serverPath?: string
}

export type HardwareInfo = {
  cpu: string
  threads: number
  ram: number
  available: number
  commitFreeMb?: number
  commitLimitMb?: number
  gpu: string
  device?: string
  runtimeBackend?: 'cuda' | 'vulkan' | 'cpu'
  runtimePath?: string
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
const server = fileURLToPath(
  new URL(
    import.meta.url.endsWith('/local.ts')
      ? './src-tauri/agent/llama/llama-server.exe'
      : './llama/llama-server.exe',
    import.meta.url,
  ),
)
function getDataDir(): string {
  if (process.env.LOCODE_DATA_DIR) return process.env.LOCODE_DATA_DIR
  if (process.argv[2] && isAbsolute(process.argv[2])) return process.argv[2]
  return process.cwd()
}
function getModelsDir(): string {
  return join(getDataDir(), 'models')
}
const runtime = getSharedLlamaRuntime()
let active:
  | {
      engine?: InferenceEngineId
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
      cpuMoeLayers?: number
      batchSize?: number
      ubatchSize?: number
      threads?: number
      flashAttn?: boolean
      cacheReuse?: number
      lazyMode?: 'on' | 'off'
      loadMode?: 'mmap' | 'auto'
      noRepack?: boolean
      cacheRam?: number
      fitOff?: boolean
      serverPath?: string
      strategy?: OffloadStrategy
      optimizationMode?: OptimizationMode
      memoryEstimate?: MemoryEstimate
      hardwareFingerprint?: string
      restoredFromLastGood?: boolean
      trialSpeed?: { prefill: number; decode: number }
      recoveryAttempts?: number
    }
  | undefined

let activeStrata: StrataServerProcess | undefined

export function activeModel() {
  if (active?.engine === 'strata') {
    return activeStrata?.isRunning() ? active : undefined
  }
  return runtime.getStatus().isRunning ? active : undefined
}

export function getActiveApiBase(): string {
  if (active?.engine === 'strata' && activeStrata?.isRunning()) {
    return activeStrata.getApiBase()
  }
  return runtime.getApiBase()
}

export function getActiveModelAlias(): string {
  if (active?.engine === 'strata' && activeStrata?.isRunning()) {
    return activeStrata.getModelAlias()
  }
  return runtime.getConfig().modelAlias
}

export async function prepareStrataPackForModel(
  modelPath: string,
  options?: { onProgress?: (text: string) => void; signal?: AbortSignal },
): Promise<StrataPackPaths> {
  if (!isAbsolute(modelPath)) throw Error('Choose a local GGUF model.')
  const dataDir = getDataDir()
  const [strata, validation] = await Promise.all([
    discoverStrataRuntime(dataDir),
    validateGGUF(modelPath, { checkShards: true }),
  ])
  if (!validation.valid || !validation.info) {
    throw Error(validation.errors[0] || 'Invalid or unsupported GGUF file.')
  }
  return prepareStrataPack({
    runtime: strata,
    dataDir,
    modelPath,
    nLayers: Math.max(1, Math.min(40, validation.info.arch.blockCount || 40)),
    nExperts: validation.info.arch.expertCount || 256,
    onProgress: options?.onProgress,
    signal: options?.signal,
  })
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

export async function listAvailableEngines(): Promise<{
  llamacpp: RuntimeBinaries
  strata: StrataRuntimeInfo
}> {
  const [llamacpp, strata] = await Promise.all([
    discoverRuntimeBinaries(getDataDir(), server),
    discoverStrataRuntime(getDataDir()),
  ])
  return { llamacpp, strata }
}

export async function clearLastWorkingConfig(path: string): Promise<void> {
  await clearWorkingConfig(getDataDir(), path)
}

let detection: ReturnType<typeof detect> | undefined

export const modelArchitectures: ArchitectureMap = new Map()
function memorySnapshot(
  hw: Pick<HardwareInfo, 'ram' | 'available' | 'vram' | 'freeVram' | 'isUnifiedMemory'>,
) {
  return {
    totalRamMb: hw.ram,
    availableRamMb: hw.available,
    totalVramMb: hw.vram,
    freeVramMb: hw.freeVram,
    isUnifiedMemory: hw.isUnifiedMemory,
  }
}
export type RuntimeBinaries = {
  cuda?: string
  vulkan?: string
}

async function isFile(filePath: string | undefined): Promise<boolean> {
  if (!filePath) return false
  return Boolean((await stat(filePath).catch(() => null))?.isFile())
}

/**
 * Discovers installed llama-server binaries without hardcoding personal user paths.
 * Prefers LOCODE_CUDA_SERVER, <dataDir>/runtimes/cuda, and <dataDir>/qwen-bench/cuda for CUDA,
 * alongside the bundled Vulkan runtime.
 */
export async function discoverRuntimeBinaries(
  dataDir = getDataDir(),
  bundledServer = server,
): Promise<RuntimeBinaries> {
  const exe = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
  const cudaCandidates = [
    process.env.LOCODE_CUDA_SERVER,
    join(dataDir, 'runtimes', 'cuda', exe),
    join(dataDir, 'qwen-bench', 'cuda', exe),
  ]
  let cuda: string | undefined
  for (const candidate of cudaCandidates) {
    if (await isFile(candidate)) {
      cuda = candidate
      break
    }
  }
  const vulkan = (await isFile(bundledServer)) ? bundledServer : undefined
  return { cuda, vulkan }
}

async function listDevicesForBinary(binaryPath: string): Promise<HardwareDevice[]> {
  const { stdout, stderr } = await promisify(execFile)(binaryPath, ['--list-devices'], {
    windowsHide: true,
    timeout: 15000,
  }).catch(() => ({ stdout: '', stderr: '' }))
  const matches = [
    ...(stdout + '\n' + stderr).matchAll(
      /((?:CUDA|Vulkan|ROCm|Metal)\d*): (.+) \((\d+) MiB, (\d+) MiB free\)/g,
    ),
  ]
  return matches.map((match) => ({
    id: match[1],
    name: match[2].trim(),
    totalMb: Number(match[3]),
    freeMb: Number(match[4]),
    serverPath: binaryPath,
  }))
}

async function detect(): Promise<HardwareInfo> {
  const [profile, sysMem, runtimes] = await Promise.all([
    HardwareDetector.getProfile(),
    getSystemMemory(),
    discoverRuntimeBinaries(),
  ])
  const [cudaDevices, vulkanDevices] = await Promise.all([
    runtimes.cuda ? listDevicesForBinary(runtimes.cuda) : Promise.resolve([]),
    runtimes.vulkan ? listDevicesForBinary(runtimes.vulkan) : Promise.resolve([]),
  ])
  const devices: HardwareDevice[] = [...cudaDevices, ...vulkanDevices]
  const pickBest = (list: HardwareDevice[]) =>
    list.find((d) => d.name === profile.deviceName) ||
    list.find((d) => /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(d.name)) ||
    list[0]
  // Prefer CUDA automatically when an NVIDIA GPU is detected and the CUDA binary exposes CUDA devices.
  const gpu = pickBest(cudaDevices) || pickBest(vulkanDevices)
  const vramFree = gpu ? gpu.freeMb : 0
  const ram = profile.totalRamMb || sysMem.totalPhysicalMb
  const available = sysMem.freePhysicalMb || Math.round(freemem() / 1048576)
  const dedicated =
    !!gpu &&
    (gpu.id.startsWith('CUDA') ||
      gpu.name === profile.deviceName ||
      /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(gpu.name))
  const totalVram = dedicated ? profile.totalVramMb || gpu?.totalMb || 0 : 0
  const freeVram = dedicated ? vramFree : 0
  const isUnifiedMemory = profile.type === 'apple-silicon'
  const threadCount = profile.cpuThreads || cpus().length
  const runtimeBackend: 'cuda' | 'vulkan' | 'cpu' = gpu?.id.startsWith('CUDA')
    ? 'cuda'
    : gpu?.id.startsWith('Vulkan')
      ? 'vulkan'
      : 'cpu'
  const runtimePath = gpu?.serverPath || runtimes.vulkan || runtimes.cuda || server
  const fingerprint = computeHardwareFingerprint({
    cpuModel: profile.cpuModel,
    cpuThreads: threadCount,
    totalRamMb: ram,
    devices: devices.map((d) => ({ id: d.id, name: d.name, totalMb: d.totalMb })),
  })
  // Fire-and-forget cleanup of stale benchmark/working configs from prior hardware.
  void pruneStaleCalibrations(getDataDir(), fingerprint).catch(() => {})
  const choice = rankQuants(
    memorySnapshot({ ram, available, vram: totalVram, freeVram, isUnifiedMemory }),
    'balanced',
    modelArchitectures,
  )[0].best
  return {
    cpu: profile.cpuModel || cpus()[0]?.model || 'CPU',
    threads: threadCount,
    ram,
    available,
    ...(sysMem.commitFreeMb !== undefined ? { commitFreeMb: sysMem.commitFreeMb } : {}),
    ...(sysMem.commitLimitMb !== undefined ? { commitLimitMb: sysMem.commitLimitMb } : {}),
    gpu: gpu?.name || 'CPU mode',
    device: gpu?.id,
    runtimeBackend,
    runtimePath,
    devices,
    vram: totalVram,
    freeVram,
    isUnifiedMemory,
    fingerprint,
    recommended: choice.modelId,
    context: choice.recommendedContext,
  }
}

function flagInHelp(helpText: string, flag: string): boolean {
  const escaped = flag.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return new RegExp(`(?:^|[\\s,\\[|(])${escaped}(?=[\\s,\\]|)=]|$)`, 'm').test(helpText)
}

export function parseServerCapabilities(
  helpText: string,
  binaryPath = '',
  probed = true,
): ServerCapabilities {
  const text = String(helpText || '')
  return {
    binaryPath,
    probed,
    nCpuMoe: flagInHelp(text, '--n-cpu-moe'),
    overrideTensor: flagInHelp(text, '--override-tensor') || flagInHelp(text, '-ot'),
    flashAttn: flagInHelp(text, '--flash-attn') || flagInHelp(text, '-fa'),
    cacheTypeK: flagInHelp(text, '--cache-type-k') || flagInHelp(text, '-ctk'),
    cacheTypeV: flagInHelp(text, '--cache-type-v') || flagInHelp(text, '-ctv'),
    cacheReuse: flagInHelp(text, '--cache-reuse'),
    slotPromptSimilarity: flagInHelp(text, '--slot-prompt-similarity'),
    mmap: flagInHelp(text, '--no-mmap') || flagInHelp(text, '--mmap'),
    mlock: flagInHelp(text, '--mlock'),
    fit: flagInHelp(text, '--fit') || flagInHelp(text, '-fit'),
    lazyMode: flagInHelp(text, '--lazy-mode') || flagInHelp(text, '-lzm'),
    loadMode: flagInHelp(text, '--load-mode') || flagInHelp(text, '-lm'),
    noRepack: flagInHelp(text, '--no-repack') || flagInHelp(text, '-nr'),
    cacheRam: flagInHelp(text, '--cache-ram') || flagInHelp(text, '-cram'),
    moeCacheFit: flagInHelp(text, '--moe-cache-fit'),
    ple: supportsPleFlag(text),
    specType: flagInHelp(text, '--spec-type'),
    ngramSimple: flagInHelp(text, '--spec-type') && /\bngram-simple\b/.test(text),
    draftMtp: flagInHelp(text, '--spec-type') && /\bdraft-mtp\b/.test(text),
    specDraftNMax: flagInHelp(text, '--spec-draft-n-max'),
  }
}

const DEFAULT_UNPROBED_CAPABILITIES: ServerCapabilities = {
  binaryPath: '',
  probed: false,
  nCpuMoe: false,
  overrideTensor: false,
  flashAttn: true,
  cacheTypeK: true,
  cacheTypeV: true,
  cacheReuse: false,
  slotPromptSimilarity: false,
  mmap: false,
  mlock: false,
  fit: false,
  lazyMode: false,
  loadMode: false,
  noRepack: false,
  cacheRam: false,
  moeCacheFit: false,
  ple: false,
  specType: false,
  ngramSimple: false,
  draftMtp: false,
  specDraftNMax: false,
}

const capabilityCache = new Map<string, ServerCapabilities>()

export async function probeServerCapabilities(binaryPath: string): Promise<ServerCapabilities> {
  if (!binaryPath) return { ...DEFAULT_UNPROBED_CAPABILITIES, binaryPath }
  try {
    const info = await stat(binaryPath)
    if (!info.isFile()) return { ...DEFAULT_UNPROBED_CAPABILITIES, binaryPath }
    const cacheKey = `${binaryPath}|${info.mtimeMs}|${info.size}`
    const cached = capabilityCache.get(cacheKey)
    if (cached) return cached
    const { stdout, stderr } = await promisify(execFile)(binaryPath, ['--help'], {
      windowsHide: true,
      timeout: 8000,
      maxBuffer: 4 * 1024 * 1024,
    }).catch((err: any) => ({
      stdout: typeof err?.stdout === 'string' ? err.stdout : '',
      stderr: typeof err?.stderr === 'string' ? err.stderr : '',
    }))
    const combined = `${stdout}\n${stderr}`
    if (!combined.trim()) {
      return { ...DEFAULT_UNPROBED_CAPABILITIES, binaryPath }
    }
    const parsed = parseServerCapabilities(combined, binaryPath, true)
    capabilityCache.set(cacheKey, parsed)
    return parsed
  } catch {
    return { ...DEFAULT_UNPROBED_CAPABILITIES, binaryPath }
  }
}

export function clearServerCapabilitiesCache(): void {
  capabilityCache.clear()
}

export function classifyLoadError(error: unknown, signal?: AbortSignal): LoadFailureKind {
  if (signal?.aborted) return 'aborted'
  const msg = (error instanceof Error ? error.message : String(error)).toLowerCase()
  if (msg.includes('aborted') || msg.includes('cancelled')) return 'aborted'
  if (msg.includes('not found') && msg.includes('model')) return 'missing_file'
  if (msg.includes('enoent') || msg.includes('could not be found')) return 'invalid_binary'
  if (msg.includes('invalid or unsupported gguf') || msg.includes('corrupt gguf'))
    return 'invalid_binary'
  if (
    msg.includes('flash') &&
    (msg.includes('unsupported') ||
      msg.includes('not supported') ||
      msg.includes('invalid') ||
      msg.includes('error'))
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
    (msg.includes('alloc') && msg.includes('buffer')) ||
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

export type BuildRecoveryLadderInput = {
  backends: string[]
  detectedDevice?: string
  detectedDevices: HardwareDevice[]
  detectedFreeVram: number
  detectedTotalVram: number
  totalRamMb: number
  availableRamMb: number
  commitFreeMb?: number
  isUnifiedMemory?: boolean
  logicalCores: number
  targetContext: number
  requestedContext?: number
  modelSizeBytes: number
  mmprojSizeBytes?: number
  arch?: Partial<GGUFArchitectureInfo>
  engine: ReturnType<typeof normalizeEngineConfig>
  lastKnownGood?: WorkingConfig
  capabilities?: ServerCapabilities
}

function isDedicatedName(name: string): boolean {
  return /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(name)
}

function attemptSignature(a: RecoveryAttempt): string {
  return [
    a.backend,
    a.nGpuLayers,
    a.cpuMoeLayers ?? 0,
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
  const hasExtraKvFlag = hasFlag(engine.extraArgs, [
    '--cache-type-k',
    '-ctk',
    '--cache-type-v',
    '-ctv',
  ])
  const hasExtraCpuMoe = hasFlag(engine.extraArgs, ['--n-cpu-moe'])
  const hasExtraCacheReuse = hasFlag(engine.extraArgs, ['--cache-reuse'])
  const hasExplicitKv = Boolean(engine.cacheTypeK || engine.cacheTypeV || hasExtraKvFlag)
  const hasExplicitLayers = engine.nGpuLayers !== undefined
  const requestedFa: FlashAttnMode = engine.flashAttn ?? preset.flashAttn
  const layersTotal =
    input.arch?.blockCount && input.arch.blockCount > 0 ? input.arch.blockCount : 32
  const caps = input.capabilities
  const cacheReuse =
    caps?.cacheReuse === true && !hasExtraCacheReuse ? DEFAULT_AGENT_CACHE_REUSE : undefined

  const attempts: RecoveryAttempt[] = []
  const seen = new Set<string>()

  const pushAttempt = (candidate: Omit<RecoveryAttempt, 'estimate'>) => {
    const dev = input.detectedDevices.find((d) => d.id === candidate.backend)
    const isCpu = candidate.backend === 'cpu'
    const isDedicated =
      !isCpu &&
      (candidate.backend === input.detectedDevice
        ? input.detectedTotalVram > 0
        : Boolean(dev && isDedicatedName(dev.name)))
    const freeVramMb = isCpu
      ? 0
      : candidate.backend === input.detectedDevice
        ? input.detectedFreeVram
        : (dev?.freeMb ?? 0)
    const totalVramMb = isCpu
      ? 0
      : candidate.backend === input.detectedDevice
        ? input.detectedTotalVram
        : (dev?.totalMb ?? freeVramMb)
    const effectiveFa = caps && !caps.flashAttn ? false : candidate.flashAttn
    const effectiveCpuMoe = caps?.nCpuMoe === true ? candidate.cpuMoeLayers : undefined
    const estimate = estimateLoadMemory({
      modelSizeBytes: input.modelSizeBytes,
      contextSize: candidate.contextSize,
      cacheTypeK: candidate.cacheTypeK,
      cacheTypeV: candidate.cacheTypeV,
      batchSize: candidate.batchSize,
      ubatchSize: candidate.ubatchSize,
      flashAttn: effectiveFa,
      mmprojSizeBytes: input.mmprojSizeBytes,
      nGpuLayers: isCpu ? 0 : candidate.nGpuLayers,
      cpuMoeLayers: effectiveCpuMoe,
      arch: input.arch,
      hardware: {
        totalRamMb: input.totalRamMb,
        availableRamMb: input.availableRamMb,
        commitFreeMb: input.commitFreeMb,
        totalVramMb: isDedicated ? totalVramMb : 0,
        freeVramMb: isDedicated ? freeVramMb : 0,
        isUnifiedMemory: input.isUnifiedMemory,
      },
      optimizationMode: mode,
    })
    const useHybridFlags = shouldUseHybridMemoryFlags({
      streamedTableMb: estimate.streamedTableMb,
      strategy: candidate.strategy ?? estimate.strategy,
      risk: estimate.risk,
      weightsMb: estimate.weightsMb,
      usableVramMb: estimate.usableVramMb,
      isDedicated,
    })
    const lazyMode =
      candidate.lazyMode ??
      (useHybridFlags && estimate.streamedTableMb > 0 && caps?.lazyMode === true ? 'on' : undefined)
    const loadMode =
      candidate.loadMode ?? (useHybridFlags && caps?.loadMode === true ? 'mmap' : undefined)
    const noRepack =
      candidate.noRepack ?? (useHybridFlags && caps?.noRepack === true ? true : undefined)
    const cacheRam =
      candidate.cacheRam ?? (useHybridFlags && caps?.cacheRam === true ? 0 : undefined)
    const fitOff =
      candidate.fitOff ??
      (useHybridFlags && (candidate.strategy ?? estimate.strategy) === 'moe-hybrid' && caps?.fit === true
        ? true
        : undefined)
    const specType =
      candidate.specType ??
      (engine.specType === 'draft-mtp' && caps?.draftMtp === true
        ? 'draft-mtp'
        : engine.specType === 'ngram-mod' && caps?.specType === true
          ? 'ngram-mod'
          : engine.specType === 'ngram-simple' && caps?.specType === true
            ? 'ngram-simple'
            : undefined)
    const specDraftMax =
      specType === 'draft-mtp'
        ? (candidate.specDraftMax ?? engine.specDraftMax ?? 1)
        : undefined
    const full: RecoveryAttempt = {
      ...candidate,
      serverPath: candidate.serverPath ?? dev?.serverPath,
      flashAttn: effectiveFa,
      cpuMoeLayers: effectiveCpuMoe,
      cacheReuse: candidate.cacheReuse ?? cacheReuse,
      lazyMode,
      loadMode,
      noRepack,
      cacheRam,
      fitOff,
      specType,
      specDraftMax,
      strategy: candidate.strategy ?? estimate.strategy,
      estimate,
    }
    const sig = attemptSignature(full)
    if (seen.has(sig)) return
    seen.add(sig)
    attempts.push(full)
  }

  // 1. Promote non-degraded last-known-good config first for fast boot.
  // Degraded fallbacks (all-CPU MoE spill, partial GPU, context reduction, CPU fallback,
  // or auto-downgraded q4_0 KV) are kept as a proven safety net AFTER fresh primary/moe-hybrid
  // estimates so transient VRAM pressure never permanently locks degraded performance.
  const isLkgDegraded = (lkg: NonNullable<typeof input.lastKnownGood>): boolean => {
    if (lkg.degraded === true) return true
    if (lkg.degraded === false) return false
    if (lkg.strategy === 'cpu-only' || lkg.strategy === 'partial-gpu') return true
    if (
      lkg.strategy === 'moe-hybrid' &&
      typeof lkg.cpuMoeLayers === 'number' &&
      layersTotal > 0 &&
      lkg.cpuMoeLayers >= layersTotal
    ) {
      return true
    }
    if (
      lkg.autoKv &&
      (lkg.cacheTypeK === 'q4_0' || lkg.cacheTypeV === 'q4_0') &&
      !hasExplicitKv &&
      !preset.preferQuantizedKv
    ) {
      return true
    }
    if (input.requestedContext === undefined && lkg.context < input.targetContext) return true
    return false
  }
  const pushLkg = () => {
    if (!input.lastKnownGood) return
    const lkg = input.lastKnownGood
    const backendAllowed = input.backends.includes(lkg.backend)
    const contextAllowed =
      input.requestedContext === undefined || lkg.context === input.requestedContext
    const layersAllowed = !hasExplicitLayers || lkg.nGpuLayers === engine.nGpuLayers
    if (!backendAllowed || !contextAllowed || !layersAllowed) return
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
      cpuMoeLayers: lkg.cpuMoeLayers,
      contextSize: lkg.context,
      cacheTypeK: lkg.cacheTypeK,
      cacheTypeV: lkg.cacheTypeV,
      batchSize: lkg.batchSize ?? baseBatch,
      ubatchSize: Math.min(lkg.batchSize ?? baseBatch, lkg.ubatchSize ?? baseUbatch),
      threads: lkg.threads ?? threads,
      flashAttn: fa.enabled,
      cacheReuse: lkg.cacheReuse ?? cacheReuse,
      lazyMode: lkg.lazyMode,
      loadMode: lkg.loadMode,
      noRepack: lkg.noRepack,
      cacheRam: lkg.cacheRam,
      fitOff: lkg.fitOff,
      serverPath: lkg.serverPath,
      strategy: lkg.strategy,
      autoKv: Boolean(lkg.autoKv),
      label: `Last working (${lkg.backend}, ${Math.round(lkg.context / 1024)}K, ${lkg.cacheTypeK || 'f16'})`,
      source: 'last-good',
    })
  }
  const lkgDeferred = Boolean(input.lastKnownGood && isLkgDegraded(input.lastKnownGood))
  if (!lkgDeferred) pushLkg()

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
      const kvK = hasExplicitKv
        ? engine.cacheTypeK
        : preset.preferQuantizedKv
          ? preset.defaultKv
          : engine.cacheTypeK
      const kvV = hasExplicitKv
        ? engine.cacheTypeV
        : preset.preferQuantizedKv
          ? preset.defaultKv
          : engine.cacheTypeV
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
      ? buildKvFallbackPlan(
          freeDedicatedMb,
          contextSize,
          engine.cacheTypeK,
          engine.cacheTypeV,
          hasExtraKvFlag,
          engine.strictAccuracy,
        )
      : preset.preferQuantizedKv && preset.defaultKv
        ? [
            {
              cacheTypeK:
                engine.strictAccuracy && preset.defaultKv === 'q4_0' ? 'q8_0' : preset.defaultKv,
              cacheTypeV:
                engine.strictAccuracy && preset.defaultKv === 'q4_0' ? 'q8_0' : preset.defaultKv,
              auto: true,
            },
            ...buildKvFallbackPlan(
              freeDedicatedMb,
              contextSize,
              undefined,
              undefined,
              false,
              engine.strictAccuracy,
            ),
          ]
        : buildKvFallbackPlan(
            freeDedicatedMb,
            contextSize,
            undefined,
            undefined,
            false,
            engine.strictAccuracy,
          )

    const primaryNgl = engine.nGpuLayers ?? 999
    // When a model is MoE and hybrid offload is viable on this GPU, try moe-hybrid first
    // so we don't burn a guaranteed-OOM full-gpu attempt before hybrid expert spill.
    const moePrimary = (() => {
      if (hasExplicitLayers || hasExtraCpuMoe || freeDedicatedMb <= 0 || caps?.nCpuMoe !== true)
        return undefined
      const probeKvK = hasExplicitKv
        ? engine.cacheTypeK
        : preset.preferQuantizedKv
          ? engine.strictAccuracy && preset.defaultKv === 'q4_0'
            ? 'q8_0'
            : preset.defaultKv
          : 'q8_0'
      const probeKvV = hasExplicitKv ? engine.cacheTypeV : preset.preferQuantizedKv ? preset.defaultKv : 'q8_0'
      const probeFa = resolveFlashAttnCompatibility({
        backend,
        cacheTypeK: probeKvK,
        cacheTypeV: probeKvV,
        requested: requestedFa,
        arch: input.arch?.architecture,
      })
      const est = estimateLoadMemory({
        modelSizeBytes: input.modelSizeBytes,
        contextSize,
        cacheTypeK: probeKvK,
        cacheTypeV: probeKvV,
        batchSize: Math.min(baseBatch, 512),
        ubatchSize: Math.min(baseUbatch, 256),
        flashAttn: probeFa.enabled,
        mmprojSizeBytes: input.mmprojSizeBytes,
        nGpuLayers: layersTotal,
        arch: input.arch,
        hardware: {
          totalRamMb: input.totalRamMb,
          availableRamMb: input.availableRamMb,
          commitFreeMb: input.commitFreeMb,
          totalVramMb: input.detectedTotalVram,
          freeVramMb: freeDedicatedMb,
          isUnifiedMemory: input.isUnifiedMemory,
        },
        optimizationMode: mode,
      })
      if (!est.isMoe || est.strategy !== 'moe-hybrid' || est.recommendedCpuMoeLayers <= 0)
        return undefined
      return { est, kvK: probeKvK, kvV: probeKvV, fa: probeFa.enabled }
    })()

    if (moePrimary) {
      const targetCpuMoe =
        engine.cpuMoeLayers !== undefined
          ? Math.min(layersTotal, Math.max(0, engine.cpuMoeLayers))
          : moePrimary.est.recommendedCpuMoeLayers
      const steps = Array.from(
        new Set(
          engine.cpuMoeLayers !== undefined
            ? [targetCpuMoe, layersTotal]
            : [targetCpuMoe, Math.min(layersTotal, targetCpuMoe + 4), layersTotal],
        ),
      )
      for (const cpuMoe of steps) {
        pushAttempt({
          backend,
          nGpuLayers: layersTotal,
          cpuMoeLayers: cpuMoe,
          contextSize,
          cacheTypeK: moePrimary.kvK,
          cacheTypeV: moePrimary.kvV,
          batchSize: Math.min(baseBatch, 512),
          ubatchSize: Math.min(baseUbatch, 256),
          threads,
          flashAttn: moePrimary.fa,
          strategy: 'moe-hybrid',
          autoKv: !hasExplicitKv,
          label: `${backend} MoE hybrid (--n-cpu-moe ${cpuMoe}, ${Math.round(contextSize / 1024)}K)`,
          source: 'moe-hybrid',
        })
      }
    }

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
      const probeKvK = hasExplicitKv
        ? engine.cacheTypeK
        : preset.preferQuantizedKv
          ? preset.defaultKv
          : 'q8_0'
      const probeKvV = hasExplicitKv
        ? engine.cacheTypeV
        : preset.preferQuantizedKv
          ? preset.defaultKv
          : 'q8_0'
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
          commitFreeMb: input.commitFreeMb,
          totalVramMb: input.detectedTotalVram,
          freeVramMb: freeDedicatedMb,
          isUnifiedMemory: input.isUnifiedMemory,
        },
        optimizationMode: mode,
      })
      const safeLayers = estimateSafeGpuLayers(probeEst)
      // For MoE models where --n-cpu-moe is supported, try hybrid expert spill before dropping attention layers off GPU.
      if (
        probeEst.isMoe &&
        caps?.nCpuMoe === true &&
        !hasExtraCpuMoe &&
        probeEst.recommendedCpuMoeLayers > 0
      ) {
        const kvK = hasExplicitKv ? safestKv.cacheTypeK : probeKvK
        const kvV = hasExplicitKv ? safestKv.cacheTypeV : probeKvV
        const moeSteps = Array.from(
          new Set([
            probeEst.recommendedCpuMoeLayers,
            Math.min(layersTotal, probeEst.recommendedCpuMoeLayers + 5),
            layersTotal,
          ]),
        )
        for (const cpuMoe of moeSteps) {
          pushAttempt({
            backend,
            nGpuLayers: layersTotal,
            cpuMoeLayers: cpuMoe,
            contextSize,
            cacheTypeK: kvK,
            cacheTypeV: kvV,
            batchSize: Math.min(baseBatch, 512),
            ubatchSize: Math.min(baseUbatch, 256),
            threads,
            flashAttn: probeFa.enabled,
            strategy: 'moe-hybrid',
            autoKv: !hasExplicitKv,
            label: `${backend} MoE hybrid (--n-cpu-moe ${cpuMoe}, ${Math.round(contextSize / 1024)}K)`,
            source: 'moe-hybrid',
          })
        }
      }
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

  if (lkgDeferred) pushLkg()

  return attempts
}

// Custom engines and explicit eager-loading flags may keep per-layer tables resident.
// Probed runtimes (CUDA or Vulkan) that advertise --lazy-mode keep disk-backed tables lazy.
function accountForTable(
  arch: GGUFArchitectureInfo,
  engine: ReturnType<typeof normalizeEngineConfig>,
  caps?: ServerCapabilities,
) {
  if (!arch.layout?.groups.ngram) return
  const explicitEager = engine.extraArgs.some(
    (a) =>
      /^(?:-lzm|--lazy-mode)=off$/i.test(a) ||
      /^(?:--no-mmap|--mlock)(?:=|$)/.test(a) ||
      /^(?:-lm|--load-mode)=(?!mmap|auto)/i.test(a),
  )
  const unsupportedCustom = Boolean(engine.serverPath && (!caps || !caps.lazyMode))
  arch.eagerTable = explicitEager || unsupportedCustom
}

export async function estimateModelLoad(
  path: string,
  options?: {
    context?: number
    mmproj?: string | null
    engine?: EngineConfig
  },
): Promise<{
  validation: GGUFValidationResult
  estimate?: MemoryEstimate
  hardware: HardwareInfo
}> {
  const hardware = await getHardwareInfo()
  const validation = await validateGGUF(path, { checkShards: true })
  if (!validation.valid || !validation.info) {
    return { validation, hardware }
  }
  const engine = normalizeEngineConfig(options?.engine)
  const activeCaps = await probeServerCapabilities(engine.serverPath || hardware.runtimePath || server)
  accountForTable(validation.info.arch, engine, activeCaps)
  const mode = engine.optimizationMode ?? 'balanced'
  const preset = resolveOptimizationPreset(mode)
  const contextSize = resolveContext(
    options?.context,
    evaluateFit(
      validation.info.split?.totalShardSize ?? validation.info.fileSize,
      memorySnapshot(hardware),
      validation.info.arch,
      mode,
    ).context,
  )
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

export async function library(report: Report, mode: OptimizationMode = 'balanced') {
  const dir = getModelsDir()
  detection ??= detect()
  const hardware = await detection
  const snapshot = memorySnapshot(hardware)
  for (const m of catalog)
    for (const q of m.quants) {
      const key = q.parts[0].file
      const path = join(dir, basename(key))
      if ((await stat(path).catch(() => null))?.size !== q.parts[0].size) {
        modelArchitectures.delete(key)
        continue
      }
      if (!modelArchitectures.has(key)) {
        const info = await validateGGUF(path, { checkShards: true }).catch(() => undefined)
        if (info?.valid && info.info) modelArchitectures.set(key, info.info.arch)
      }
    }
  const ranking = rankQuants(snapshot, mode, modelArchitectures)
  hardware.recommended = ranking[0].best.modelId
  hardware.context = ranking[0].best.recommendedContext
  const models = await Promise.all(
    catalog.map(async (m) => {
      const ranked = ranking.find((r) => r.best.modelId === m.id)!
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
            fit: ranked.variants.find((v) => v.quantId === q.id)!.fit,
            explanation: ranked.variants.find((v) => v.quantId === q.id)!.reason,
          }
        }),
      )
      const recQuantId = ranked.best.quantId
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
  const strata = activeStrata
  activeStrata = undefined
  await Promise.all([
    strata ? strata.stopAndWait() : Promise.resolve(),
    runtime.stopAndWait(),
  ])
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
    if (!isAbsolute(engine.serverPath))
      throw Error('Choose an absolute path for the engine binary.')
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
  if (requestedContext !== undefined) resolveContext(requestedContext, 8192)
  const currentActive = activeModel()
  const existingHealthy =
    currentActive?.engine === 'strata'
      ? Boolean(await activeStrata?.checkHealth())
      : await runtime.checkExistingServer()
  if (
    currentActive &&
    currentActive.path === path &&
    currentActive.mmproj === mmprojPath &&
    currentActive.engineKey === engine.key &&
    (currentActive.context === requestedContext ||
      (requestedContext === undefined && currentActive.requestedContext === undefined)) &&
    existingHealthy
  ) {
    signal.throwIfAborted()
    report('localReady', active)
    return currentActive.engine === 'strata' ? currentActive.context : runtime.getConfig().contextSize
  }
  signal.throwIfAborted()
  await stopLocal()
  // Refresh budgets after releasing the previous model, before choosing a placement.
  const hw = await (detection = detect())
  signal.throwIfAborted()
  const sysMem = await getSystemMemory(true)
  const liveAvailableRamMb = sysMem.freePhysicalMb || Math.round(freemem() / 1048576)
  const liveCommitFreeMb = sysMem.commitFreeMb
  const preferredBinary = engine.serverPath || hw.runtimePath || server
  const capabilities = await probeServerCapabilities(preferredBinary)
  accountForTable(modelInfo.arch, engine, capabilities)
  const auto = evaluateFit(
    modelInfo.split?.totalShardSize ?? modelInfo.fileSize,
    {
      ...memorySnapshot(hw),
      availableRamMb: liveAvailableRamMb,
      ...(engine.device === 'cpu' ? { freeVramMb: 0, totalVramMb: 0 } : {}),
    },
    modelInfo.arch,
    engine.optimizationMode,
  )
  const targetContext = resolveContext(requestedContext, auto.context)
  const update = (text: string) => report('localProgress', { text })

  // Optional pluggable Strata engine path (auto-falls back to llama.cpp on failure).
  const dataDir = getDataDir()
  const [strataInfo, existingPack] = await Promise.all([
    discoverStrataRuntime(dataDir),
    inspectStrataPack(dataDir, path),
  ])
  const engineSelection = selectInferenceEngine({
    preferredEngine: engine.preferredEngine,
    explicitServerPath: engine.serverPath,
    strataInstalled: strataInfo.installed,
    hasPreparedPack: existingPack.ready,
    arch: modelInfo.arch,
    totalVramMb: hw.vram,
    freeVramMb: hw.freeVram,
    totalRamMb: hw.ram,
    availableRamMb: liveAvailableRamMb,
    commitFreeMb: liveCommitFreeMb,
    optimizationMode: engine.optimizationMode,
  })
  if (engineSelection.engine === 'strata' && strataInfo.canServeOpenAI) {
    try {
      for (const w of engineSelection.warnings) update(w)
      let pack = existingPack
      if (!pack.ready) {
        if (!strataInfo.canPreparePack) {
          throw Error('Strata pack preparation scripts are not installed.')
        }
        pack = await prepareStrataPack({
          runtime: strataInfo,
          dataDir,
          modelPath: path,
          nLayers: Math.max(1, Math.min(40, modelInfo.arch.blockCount || 40)),
          nExperts: modelInfo.arch.expertCount || 256,
          onProgress: update,
          signal,
        })
      }
      const expertComplementMb = modelInfo.arch.layout?.experts
        ? Math.max(0, Math.round(modelInfo.arch.layout.experts / 1048576 - Math.max(0, hw.freeVram - 2200)))
        : undefined
      const strataKv = mapKvTypeToStrataKvMode(engine.cacheTypeK)
      const strataArgs = buildStrataArgs({
        packDir: pack.packDir,
        trunkPath: pack.trunkPath,
        plePath: pack.plePath,
        profilePath: pack.profilePath,
        contextSize: targetContext,
        kvMode: strataKv,
        optimizationMode: engine.optimizationMode,
        hasDisplayOnGpu: true,
        gpuName: hw.gpu,
        commitFreeMb: liveCommitFreeMb,
        availableRamMb: liveAvailableRamMb,
        expertComplementMb,
      })
      const strataEnv = buildStrataEnv({ gpuName: hw.gpu })
      const loadStart = Date.now()
      const proc = new StrataServerProcess()
      activeStrata = proc
      await proc.start({
        runtime: strataInfo,
        pack,
        modelAlias,
        args: strataArgs,
        env: strataEnv,
        arch: modelInfo.arch.architecture,
        signal,
        onProgress: update,
      })
      const loadMs = Date.now() - loadStart
      const thinkingCaps = await probeThinkingCaps(proc.getApiBase())
      active = {
        engine: 'strata',
        path,
        name,
        backend: 'cuda',
        context: targetContext,
        requestedContext,
        mmproj: undefined,
        vision: false,
        thinkingCaps,
        engineKey: engine.key,
        kvCache: strataKv,
        autoKv: !engine.cacheTypeK,
        nGpuLayers: modelInfo.arch.blockCount || 40,
        threads: hw.threads,
        serverPath: strataInfo.exePath,
        strategy: 'moe-hybrid',
        optimizationMode: engine.optimizationMode ?? 'balanced',
        hardwareFingerprint: hw.fingerprint,
      }
      await recordMetric(dataDir, {
        modelId: path,
        modelName: name,
        quant: modelInfo.arch?.fileType !== undefined ? String(modelInfo.arch.fileType) : undefined,
        optimizationMode: engine.optimizationMode ?? 'balanced',
        contextSize: targetContext,
        kvCache: strataKv,
        backend: 'strata',
        loadMs,
        peakRamMb: Math.max(0, Math.round(hw.ram - liveAvailableRamMb)),
        peakVramMb: Math.max(0, Math.round(hw.vram - hw.freeVram)),
        hardwareFingerprint: hw.fingerprint,
      }).catch(() => {})
      report('localReady', active)
      return targetContext
    } catch (err) {
      await stopLocal()
      signal.throwIfAborted()
      const detail = err instanceof Error ? err.message : String(err)
      update(`Strata failed to start (${detail}). Falling back to llama.cpp…`)
    }
  }
  const deviceChoice = engine.device
  const alternateDedicated = hw.devices
    .filter((d) => d.id !== hw.device && isDedicatedName(d.name))
    .map((d) => d.id)
  const backends =
    deviceChoice === 'cpu'
      ? ['cpu']
      : deviceChoice && deviceChoice !== 'auto'
        ? [deviceChoice, 'cpu']
        : hw.device
          ? [hw.device, ...alternateDedicated, 'cpu']
          : ['cpu']

  const binaryStat = await stat(preferredBinary).catch(() => undefined)
  const pleTable = await findStandalonePleTable(path)
  // Cache working config across CUDA/Vulkan binary version & settings changes.
  const configKey = JSON.stringify([
    'tune3',
    engine.key,
    preferredBinary,
    binaryStat?.mtimeMs,
    mmprojPath,
    mmprojSizeBytes,
    pleTable?.path,
    pleTable?.sizeBytes,
    modelInfo.split?.shardSizes,
    requestedContext ?? 'auto',
  ])
  const lastKnownGood = await loadWorkingConfig(getDataDir(), path, hw.fingerprint, {
    modelSize: modelStat.size,
    modelMtimeMs: modelStat.mtimeMs,
    engineKey: configKey,
  })
  const hasExtraKvFlag = hasFlag(engine.extraArgs, [
    '--cache-type-k',
    '-ctk',
    '--cache-type-v',
    '-ctv',
  ])
  const hasExtraBatch = hasFlag(engine.extraArgs, ['-b', '--batch-size'])
  const hasExtraUbatch = hasFlag(engine.extraArgs, ['-ub', '--ubatch-size'])
  const hasExtraFlashAttn = hasFlag(engine.extraArgs, ['-fa', '--flash-attn'])
  const hasExtraCpuMoe = hasFlag(engine.extraArgs, ['--n-cpu-moe'])
  const hasExtraCacheReuse = hasFlag(engine.extraArgs, ['--cache-reuse'])
  const hasExtraLazyMode = hasFlag(engine.extraArgs, ['-lzm', '--lazy-mode'])
  const hasExtraLoadMode = hasFlag(engine.extraArgs, ['-lm', '--load-mode'])
  const hasExtraNoRepack = hasFlag(engine.extraArgs, ['--no-repack', '-nr', '--repack'])
  const hasExtraCacheRam = hasFlag(engine.extraArgs, ['--cache-ram', '-cram'])
  const hasExtraFit = hasFlag(engine.extraArgs, ['--fit', '-fit'])
  const hasExtraSpecType = hasFlag(engine.extraArgs, ['--spec-type'])
  const hasExtraSpecDraftMax = hasFlag(engine.extraArgs, ['--spec-draft-n-max'])
  const modelSizeBytes = modelInfo.split?.totalShardSize ?? modelInfo.fileSize

  let ladder = buildRecoveryLadder({
    backends,
    detectedDevice: hw.device,
    detectedDevices: hw.devices,
    detectedFreeVram: hw.freeVram,
    detectedTotalVram: hw.vram,
    totalRamMb: hw.ram,
    availableRamMb: liveAvailableRamMb,
    commitFreeMb: liveCommitFreeMb,
    isUnifiedMemory: hw.isUnifiedMemory,
    logicalCores: hw.threads,
    targetContext,
    requestedContext,
    modelSizeBytes,
    mmprojSizeBytes,
    arch: modelInfo.arch,
    engine,
    lastKnownGood,
    capabilities,
  })

  async function configure(step: RecoveryAttempt) {
    const stepServer = engine.serverPath || step.serverPath || preferredBinary
    const stepCaps =
      stepServer === preferredBinary ? capabilities : await probeServerCapabilities(stepServer)
    const mergedExtraArgs = mergeRuntimeExtraArgs(
      engine.extraArgs,
      step,
      {
        hasExtraBatch,
        hasExtraUbatch,
        hasExtraFlashAttn,
        hasExtraCpuMoe,
        hasExtraCacheReuse,
        hasExtraLazyMode,
        hasExtraLoadMode,
        hasExtraNoRepack,
        hasExtraCacheRam,
        hasExtraFit,
        hasExtraSpecType,
        hasExtraSpecDraftMax,
      },
      stepCaps,
    )
    const pleArgs = buildPleArgs(pleTable?.path, mergedExtraArgs, Boolean(stepCaps.ple))
    if (pleArgs.length > 0) {
      mergedExtraArgs.push(...pleArgs)
    }

    runtime.setConfig({
      managed: true,
      serverPath: stepServer,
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
  }
  let warmId: string | undefined
  let trialNumber = 0
  const cached =
    ladder[0]?.source === 'last-good' &&
    ladder[0].backend === backends[0] &&
    ladder[0].estimate.risk !== 'oom'
  const hasLargeLazyTable = Boolean(
    !modelInfo.arch.eagerTable && (modelInfo.arch.layout?.groups.ngram ?? 0) > 4 * 1024 ** 3,
  )
  const trialBudget =
    hasLargeLazyTable && liveCommitFreeMb !== undefined && liveCommitFreeMb < 4500 ? 1 : 2
  const scores = new Map<string, { prefill: number; decode: number }>()
  if (!cached) {
    const tuned = await autotuneModelConfig({
      hardware: {
        totalRamMb: hw.ram,
        availableRamMb: liveAvailableRamMb,
        commitFreeMb: liveCommitFreeMb,
        totalVramMb: hw.vram,
        freeVramMb: hw.freeVram,
        device: hw.device,
        isUnifiedMemory: hw.isUnifiedMemory,
        logicalCores: hw.threads,
      },
      modelSizeBytes,
      mmprojSizeBytes,
      arch: modelInfo.arch,
      contextSize: targetContext,
      requestedContext,
      engine: requestedEngine,
      capabilities,
      backend: backends[0],
      maxBenchmarks: trialBudget,
      benchmark: async (c) => {
        signal.throwIfAborted()
        if (warmId) {
          await stopLocal()
          warmId = undefined
        }
        update('Testing ' + ++trialNumber + ' · ' + c.label)
        try {
          await configure({
            ...c,
            source: 'autotuned',
            autoKv: !hasExtraKvFlag && !engine.cacheTypeK && !engine.cacheTypeV,
          })
          const trial = AbortSignal.any([signal, AbortSignal.timeout(120000)])
          await runtime.ensureReady(update, trial)
          const timing = await measureSpeed(runtime.getApiBase(), trial)
          update(c.id + ' · ' + timing.prefill + ' prompt, ' + timing.decode + ' generated tok/s')
          warmId = c.id
          scores.set(c.id, timing)
          return timing
        } catch (error) {
          signal.throwIfAborted()
          update('Trial skipped: ' + String(error).slice(0, 200))
          return { prefill: 0, decode: 0 }
        } finally {
          if (!warmId || signal.aborted) await stopLocal()
        }
      },
    })
    if (signal.aborted || warmId !== tuned.best.id) {
      await stopLocal()
      warmId = undefined
    }
    signal.throwIfAborted()
    const first: RecoveryAttempt[] = tuned.candidates
      .filter((c) => c.measuredScore !== undefined)
      .map((c) => ({
        ...c,
        source: 'autotuned',
        autoKv: !hasExtraKvFlag && !engine.cacheTypeK && !engine.cacheTypeV,
      }))
    if (first.length) {
      update('Selected ' + tuned.best.label)
      const ids = new Set(first.map(attemptSignature))
      ladder = [...first, ...ladder.filter((a) => !ids.has(attemptSignature(a)))]
    }
  }
  let lastError: unknown
  let disableFlashAttnForSession = false
  let attempted = 0

  for (let i = 0; i < ladder.length; i++) {
    const step = ladder[i]
    attempted++
    const useFlashAttn = disableFlashAttnForSession && !hasExtraFlashAttn ? false : step.flashAttn
    const effectiveAttempt = { ...step, flashAttn: useFlashAttn }
    if (step.estimate.warnings.length && i === 0)
      update(step.estimate.warnings[0] + ' Starting ' + step.label)
    const loadStart = Date.now()
    try {
      if (warmId !== attemptSignature(step) || !runtime.getStatus().isReady) {
        await configure(effectiveAttempt)
        await runtime.ensureReady(update, signal)
      }
      warmId = undefined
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

      const hasExplicitKvOverride = Boolean(engine.cacheTypeK || engine.cacheTypeV || hasExtraKvFlag)
      const totalModelBlocks = modelInfo.arch?.blockCount ?? 0
      const stepWasDegraded =
        step.source === 'kv-fallback' ||
        step.source === 'partial-offload' ||
        step.source === 'context-fallback' ||
        step.source === 'cpu-fallback' ||
        (step.strategy === 'moe-hybrid' &&
          typeof step.cpuMoeLayers === 'number' &&
          totalModelBlocks > 0 &&
          step.cpuMoeLayers >= totalModelBlocks) ||
        (step.autoKv &&
          (step.cacheTypeK === 'q4_0' || step.cacheTypeV === 'q4_0') &&
          !hasExplicitKvOverride &&
          !resolveOptimizationPreset(engine.optimizationMode).preferQuantizedKv) ||
        (requestedContext === undefined && actualCtx < targetContext) ||
        (step.source === 'last-good' && Boolean(lastKnownGood?.degraded))

      await saveWorkingConfig(getDataDir(), {
        modelPath: path,
        modelSize: modelStat.size,
        modelMtimeMs: modelStat.mtimeMs,
        engineKey: configKey,
        hardwareFingerprint: hw.fingerprint,
        backend: step.backend,
        nGpuLayers: step.backend === 'cpu' ? 0 : step.nGpuLayers,
        cpuMoeLayers: step.cpuMoeLayers,
        context: actualCtx,
        cacheTypeK: step.cacheTypeK,
        cacheTypeV: step.cacheTypeV,
        batchSize: step.batchSize,
        ubatchSize: step.ubatchSize,
        threads: step.threads,
        flashAttn: useFlashAttn,
        flashAttnMode: engine.flashAttn,
        cacheReuse: step.cacheReuse,
        lazyMode: step.lazyMode,
        loadMode: step.loadMode,
        noRepack: step.noRepack,
        cacheRam: step.cacheRam,
        fitOff: step.fitOff,
        serverPath: engine.serverPath || step.serverPath || preferredBinary,
        strategy: step.strategy,
        optimizationMode: engine.optimizationMode ?? 'balanced',
        autoKv: step.autoKv,
        degraded: stepWasDegraded,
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
        cpuMoeLayers: step.cpuMoeLayers,
        batchSize: step.batchSize,
        ubatchSize: step.ubatchSize,
        threads: step.threads,
        flashAttn: useFlashAttn,
        cacheReuse: step.cacheReuse,
        lazyMode: step.lazyMode,
        loadMode: step.loadMode,
        noRepack: step.noRepack,
        cacheRam: step.cacheRam,
        fitOff: step.fitOff,
        serverPath: engine.serverPath || step.serverPath || preferredBinary,
        strategy: step.strategy,
        optimizationMode: engine.optimizationMode ?? 'balanced',
        memoryEstimate: step.estimate,
        hardwareFingerprint: hw.fingerprint,
        restoredFromLastGood: step.source === 'last-good',
        trialSpeed: scores.get(attemptSignature(step)),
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
    const quantId =
      request.quantId ??
      rankQuants(
        memorySnapshot(await getHardwareInfo()),
        request.engine?.optimizationMode,
        modelArchitectures,
      ).find((m) => m.best.modelId === item.id)?.best.quantId
    const quant = resolveQuant(item, quantId)
    const partSuffix = (idx?: number, count?: number) =>
      count && count > 1 && idx !== undefined ? ` · part ${idx + 1}/${count}` : ''
    path = await download(getModelsDir(), item, signal, () => {}, quant.parts, {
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
    })
    await library(report, request.engine?.optimizationMode)
  }
  if (!path) throw Error('Choose a GGUF model.')
  await activate(
    path,
    signal,
    report,
    request.context,
    request.mmproj,
    request.thinking,
    request.engine,
  )
}

export function serverExited() {
  if (active && !runtime.getStatus().isRunning) {
    active = undefined
    return true
  }
  return false
}

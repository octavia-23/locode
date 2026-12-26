import {
  estimateLoadMemory,
  estimateSafeGpuLayers,
  normalizeEngineConfig,
  resolveFlashAttnCompatibility,
  resolveOptimizationPreset,
  resolveOptimalThreads,
  type KvType,
  type MemoryEstimate,
  type OffloadStrategy,
  type OptimizationMode,
} from './catalog.js'
import type { GGUFArchitectureInfo } from './gguf.js'
import {
  planTensorOverrides,
  type TensorOverridePlan,
  type TensorOverridePlanInput,
} from './tensors.js'
export {
  planTensorOverrides,
  type TensorOverridePlan,
  type TensorOverridePlanInput,
} from './tensors.js'
import type {
  RecoveryAttempt,
  OptimalLaunchPlanInput,
  OptimalLaunchPlan,
  AutotuneCandidate,
  AutotuneInput,
  AutotuneResult,
  ServerCapabilities,
} from './local.js'

export type TensorSpillLaunchPlan = OptimalLaunchPlan & {
  tensorOverrides?: string[]
  spilledFfnLayers?: number
}

type TensorSpillCandidate = AutotuneCandidate & {
  tensorOverrides?: string[]
  spilledFfnLayers?: number
}

function resolveDenseTensorSpill(input: {
  fullEstimate: MemoryEstimate
  arch?: Partial<GGUFArchitectureInfo>
  gpuOffloadBias: number
  isDedicated: boolean
  caps?: ServerCapabilities
  hasExplicitLayers: boolean
  hasExtraOverrideTensor: boolean
}): TensorOverridePlan | undefined {
  if (!input.isDedicated) return undefined
  if (input.caps?.overrideTensor !== true) return undefined
  if (input.hasExplicitLayers || input.hasExtraOverrideTensor) return undefined
  if (input.fullEstimate.isMoe) return undefined
  if (input.fullEstimate.strategy !== 'partial-gpu') return undefined
  const blockCount = input.arch?.blockCount
  if (!blockCount || !Number.isInteger(blockCount) || blockCount <= 0) return undefined

  const fixedGpuMb =
    input.fullEstimate.kvCacheMb +
    input.fullEstimate.computeBufferMb +
    input.fullEstimate.mmprojMb
  const shared = {
    weightsMb: input.fullEstimate.weightsMb,
    totalLayers: blockCount,
    fixedGpuMb,
    layout: input.arch?.layout,
    embeddingLength: input.arch?.embeddingLength,
    feedForwardLength: input.arch?.feedForwardLength,
    attentionHeadCount: input.arch?.attentionHeadCount,
    attentionHeadCountKv: input.arch?.attentionHeadCountKv,
    keyLength: input.arch?.keyLength,
    valueLength: input.arch?.valueLength,
    isMoe: false,
  }
  return (
    planTensorOverrides({
      ...shared,
      vramBudgetMb: input.fullEstimate.usableVramMb * input.gpuOffloadBias,
    }) ??
    planTensorOverrides({
      ...shared,
      vramBudgetMb: input.fullEstimate.usableVramMb,
    })
  )
}

function applyTensorOverrideEstimate(
  baseFullEst: MemoryEstimate,
  spill: TensorOverridePlan,
  availableRamMb: number,
  freeVramMb: number,
): MemoryEstimate {
  const gpuWeightsMb = spill.keptGpuWeightsMb
  const cpuWeightsMb = Math.max(0, Math.round((baseFullEst.weightsMb - gpuWeightsMb) * 10) / 10)
  // Attention weights + 100% of KV cache + mmproj + compute buffer remain on GPU.
  const gpuRequiredMb =
    Math.round(
      (gpuWeightsMb + baseFullEst.kvCacheMb + baseFullEst.mmprojMb + baseFullEst.computeBufferMb) *
        10,
    ) / 10
  const cpuRequiredMb = Math.round((cpuWeightsMb + 192) * 10) / 10
  const fitsGpu = gpuRequiredMb <= baseFullEst.usableVramMb
  const fitsRam = cpuRequiredMb <= baseFullEst.usableRamMb
  let risk: MemoryEstimate['risk'] = 'comfortable'
  const warnings = baseFullEst.warnings.filter(
    (w) => !(fitsGpu && w.includes('exceeds free VRAM')),
  )
  if (gpuRequiredMb > freeVramMb || cpuRequiredMb > availableRamMb) {
    risk = 'oom'
    if (cpuRequiredMb > availableRamMb && !warnings.some((w) => w.includes('available system RAM'))) {
      warnings.push(
        `Estimated RAM usage (${Math.round(cpuRequiredMb)} MiB) exceeds available system RAM (${Math.round(availableRamMb)} MiB).`,
      )
    }
  } else if (!fitsGpu || !fitsRam) {
    risk = 'high'
  } else {
    const gpuUtil = baseFullEst.usableVramMb > 0 ? gpuRequiredMb / baseFullEst.usableVramMb : 0
    const ramUtil = baseFullEst.usableRamMb > 0 ? cpuRequiredMb / baseFullEst.usableRamMb : 0
    if (Math.max(gpuUtil, ramUtil) >= 0.85) risk = 'tight'
  }
  if (baseFullEst.commitFreeMb !== undefined && baseFullEst.commitFreeMb < 1024) {
    risk = 'oom'
  }
  const explanation = `Tensor-spill offload (-ot FFN=CPU): keeps attention + 100% KV cache (~${Math.round(baseFullEst.kvCacheMb)} MiB) on GPU (~${Math.round(gpuRequiredMb)} MiB VRAM) and spills ${spill.spilledLayers.length}/${baseFullEst.totalLayers} FFN layers (~${Math.round(cpuWeightsMb)} MiB RAM) to CPU.`
  return {
    ...baseFullEst,
    effectiveLayers: baseFullEst.totalLayers,
    gpuWeightsMb,
    cpuWeightsMb,
    gpuRequiredMb,
    cpuRequiredMb,
    fitsGpu,
    fitsRam,
    risk,
    strategy: 'partial-gpu',
    explanation,
    warnings,
  }
}

function toOverrideRules(args: string[]): string[] {
  const rules: string[] = []
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '-ot' && args[i + 1]) {
      rules.push(args[i + 1])
      i++
    }
  }
  return rules
}
export function hasFlag(args: string[], names: string[]): boolean {
  return args.some((arg) => names.some((name) => arg === name || arg.startsWith(`${name}=`)))
}

export const DEFAULT_AGENT_CACHE_REUSE = 256

export function shouldUseHybridMemoryFlags(input: {
  streamedTableMb: number
  strategy: OffloadStrategy
  risk: string
  weightsMb: number
  usableVramMb: number
  isDedicated: boolean
}): boolean {
  if (input.streamedTableMb > 0) return true
  if (input.strategy === 'moe-hybrid' && input.isDedicated) return true
  if (input.isDedicated && (input.risk === 'tight' || input.risk === 'high')) return true
  if (input.isDedicated && input.usableVramMb > 0 && input.weightsMb > input.usableVramMb) return true
  return false
}

export function mergeRuntimeExtraArgs(
  userArgs: string[],
  attempt: Pick<
    RecoveryAttempt,
    | 'batchSize'
    | 'ubatchSize'
    | 'flashAttn'
    | 'cpuMoeLayers'
    | 'cacheReuse'
    | 'lazyMode'
    | 'loadMode'
    | 'noRepack'
    | 'cacheRam'
    | 'fitOff'
    | 'specType'
    | 'specDraftMax'
  > & { tensorOverrides?: string[] },
  flags: {
    hasExtraBatch: boolean
    hasExtraUbatch: boolean
    hasExtraFlashAttn: boolean
    hasExtraCpuMoe?: boolean
    hasExtraCacheReuse?: boolean
    hasExtraLazyMode?: boolean
    hasExtraLoadMode?: boolean
    hasExtraNoRepack?: boolean
    hasExtraCacheRam?: boolean
    hasExtraFit?: boolean
    hasExtraSpecType?: boolean
    hasExtraSpecDraftMax?: boolean
    hasExtraOverrideTensor?: boolean
  },
  capabilities?: ServerCapabilities,
): string[] {
  const out = [...userArgs]
  if (!flags.hasExtraBatch) out.push('-b', String(attempt.batchSize))
  if (!flags.hasExtraUbatch) out.push('-ub', String(attempt.ubatchSize))
  if (!flags.hasExtraFlashAttn && (capabilities ? capabilities.flashAttn : true)) {
    out.push('-fa', attempt.flashAttn ? 'on' : 'off')
  }
  if (
    !flags.hasExtraCpuMoe &&
    attempt.cpuMoeLayers &&
    attempt.cpuMoeLayers > 0 &&
    capabilities?.nCpuMoe === true
  ) {
    out.push('--n-cpu-moe', String(attempt.cpuMoeLayers))
  }
  if (!flags.hasExtraNoRepack && attempt.noRepack && capabilities?.noRepack === true) {
    out.push('--no-repack')
  }
  if (!flags.hasExtraLoadMode && attempt.loadMode && capabilities?.loadMode === true) {
    out.push('--load-mode', attempt.loadMode)
  }
  if (!flags.hasExtraLazyMode && attempt.lazyMode && capabilities?.lazyMode === true) {
    out.push('--lazy-mode', attempt.lazyMode)
  }
  if (!flags.hasExtraFit && attempt.fitOff && capabilities?.fit === true) {
    out.push('--fit', 'off')
  }
  if (
    !flags.hasExtraCacheRam &&
    typeof attempt.cacheRam === 'number' &&
    capabilities?.cacheRam === true
  ) {
    out.push('--cache-ram', String(attempt.cacheRam))
  }
  if (
    !flags.hasExtraCacheReuse &&
    attempt.cacheReuse &&
    attempt.cacheReuse > 0 &&
    capabilities?.cacheReuse === true
  ) {
    out.push('--cache-reuse', String(attempt.cacheReuse))
  }
  if (!flags.hasExtraSpecType && attempt.specType) {
    const supported =
      attempt.specType === 'draft-mtp'
        ? capabilities?.draftMtp === true
        : capabilities?.specType === true
    if (supported) {
      out.push('--spec-type', attempt.specType)
      if (
        !flags.hasExtraSpecDraftMax &&
        attempt.specType === 'draft-mtp' &&
        typeof attempt.specDraftMax === 'number' &&
        attempt.specDraftMax >= 1 &&
        capabilities?.specDraftNMax === true
      ) {
        out.push('--spec-draft-n-max', String(attempt.specDraftMax))
      }
    }
  }
  if (
    !flags.hasExtraOverrideTensor &&
    !hasFlag(userArgs, ['-ot', '--override-tensor']) &&
    attempt.tensorOverrides &&
    attempt.tensorOverrides.length > 0 &&
    capabilities?.overrideTensor === true
  ) {
    const seenRules = new Set<string>()
    for (const rule of attempt.tensorOverrides) {
      if (!rule || seenRules.has(rule)) continue
      seenRules.add(rule)
      out.push('-ot', rule)
    }
  }
  return out
}

export function buildOptimalLaunchPlan(input: OptimalLaunchPlanInput): TensorSpillLaunchPlan {
  const engine = normalizeEngineConfig(input.engine)
  const mode: OptimizationMode = engine.optimizationMode ?? 'balanced'
  const preset = resolveOptimizationPreset(mode)
  const caps = input.capabilities
  const hw = input.hardware
  const backend =
    input.backend ||
    (engine.device === 'cpu'
      ? 'cpu'
      : engine.device && engine.device !== 'auto'
        ? engine.device
        : hw.device || 'cpu')
  const isCpu = backend === 'cpu'
  const isDedicated = !isCpu && !hw.isUnifiedMemory && hw.totalVramMb > 0
  const threads = resolveOptimalThreads(hw.logicalCores, mode, engine.threads)
  const hasLargeLazyTable = Boolean(
    !input.arch?.eagerTable && (input.arch?.layout?.groups.ngram ?? 0) > 4 * 1024 ** 3,
  )
  const batchSize =
    engine.batchSize ?? (hasLargeLazyTable && !isCpu ? Math.min(preset.batchSize, 512) : preset.batchSize)
  const ubatchSize = Math.min(
    batchSize,
    engine.ubatchSize ?? (hasLargeLazyTable && !isCpu ? Math.min(preset.ubatchSize, 256) : preset.ubatchSize),
  )
  const hasExtraKv = hasFlag(engine.extraArgs, ['--cache-type-k', '-ctk', '--cache-type-v', '-ctv'])
  const hasExtraCpuMoe = hasFlag(engine.extraArgs, ['--n-cpu-moe'])
  const hasExtraCacheReuse = hasFlag(engine.extraArgs, ['--cache-reuse'])
  const hasExtraBatch = hasFlag(engine.extraArgs, ['-b', '--batch-size'])
  const hasExtraUbatch = hasFlag(engine.extraArgs, ['-ub', '--ubatch-size'])
  const hasExtraFlashAttn = hasFlag(engine.extraArgs, ['-fa', '--flash-attn'])
  const hasExtraLazyMode = hasFlag(engine.extraArgs, ['-lzm', '--lazy-mode'])
  const hasExtraLoadMode = hasFlag(engine.extraArgs, ['-lm', '--load-mode'])
  const hasExtraNoRepack = hasFlag(engine.extraArgs, ['--no-repack', '-nr', '--repack'])
  const hasExtraCacheRam = hasFlag(engine.extraArgs, ['--cache-ram', '-cram'])
  const hasExtraFit = hasFlag(engine.extraArgs, ['--fit', '-fit'])
  const hasExtraSpecType = hasFlag(engine.extraArgs, ['--spec-type'])
  const hasExtraSpecDraftMax = hasFlag(engine.extraArgs, ['--spec-draft-n-max'])
  const hasExtraOverrideTensor = hasFlag(engine.extraArgs, ['-ot', '--override-tensor'])
  const hasExplicitKv = Boolean(engine.cacheTypeK || engine.cacheTypeV || hasExtraKv)
  const hasExplicitLayers = engine.nGpuLayers !== undefined
  const layersTotal =
    input.arch?.blockCount && input.arch.blockCount > 0 ? input.arch.blockCount : 32

  const contextSize =
    input.requestedContext === undefined && isCpu
      ? Math.min(input.contextSize, preset.cpuContextCap)
      : input.requestedContext === undefined
        ? Math.min(input.contextSize, preset.maxAutoContext)
        : input.contextSize

  const canUseQuantKv = caps ? caps.cacheTypeK && caps.cacheTypeV : true
  let cacheTypeK = engine.cacheTypeK
  let cacheTypeV = engine.cacheTypeV
  if (!hasExplicitKv && canUseQuantKv) {
    if (preset.preferQuantizedKv && preset.defaultKv) {
      const autoKv = engine.strictAccuracy && preset.defaultKv === 'q4_0' ? 'q8_0' : preset.defaultKv
      cacheTypeK = autoKv
      cacheTypeV = autoKv
    } else if (isDedicated && hw.freeVramMb <= 8192 && (contextSize >= 16384 || hasLargeLazyTable)) {
      cacheTypeK = 'q8_0'
      cacheTypeV = 'q8_0'
    }
  }

  const faCompat = resolveFlashAttnCompatibility({
    backend,
    cacheTypeK,
    cacheTypeV,
    requested: engine.flashAttn ?? preset.flashAttn,
    arch: input.arch?.architecture,
  })
  const flashAttn = caps && !caps.flashAttn ? false : faCompat.enabled

  const initialEst = estimateLoadMemory({
    modelSizeBytes: input.modelSizeBytes,
    contextSize,
    cacheTypeK,
    cacheTypeV,
    batchSize,
    ubatchSize,
    flashAttn,
    mmprojSizeBytes: input.mmprojSizeBytes,
    nGpuLayers: isCpu ? 0 : engine.nGpuLayers,
    arch: input.arch,
    hardware: {
      totalRamMb: hw.totalRamMb,
      availableRamMb: hw.availableRamMb,
      commitFreeMb: hw.commitFreeMb,
      totalVramMb: isDedicated ? hw.totalVramMb : 0,
      freeVramMb: isDedicated ? hw.freeVramMb : 0,
      isUnifiedMemory: hw.isUnifiedMemory,
    },
    optimizationMode: mode,
  })

  let nGpuLayers = isCpu ? 0 : (engine.nGpuLayers ?? 999)
  let cpuMoeLayers = 0
  let tensorOverrides: string[] | undefined
  let spilledFfnLayers: number | undefined
  let effectiveEstimate = initialEst
  let strategy: OffloadStrategy = initialEst.strategy

  if (isCpu) {
    nGpuLayers = 0
    strategy = 'cpu-only'
  } else if (
    !hasExtraCpuMoe &&
    engine.cpuMoeLayers !== undefined &&
    caps?.nCpuMoe === true
  ) {
    nGpuLayers = engine.nGpuLayers ?? layersTotal
    cpuMoeLayers = Math.min(layersTotal, Math.max(0, engine.cpuMoeLayers))
    strategy = cpuMoeLayers > 0 ? 'moe-hybrid' : 'full-gpu'
    effectiveEstimate = estimateLoadMemory({
      modelSizeBytes: input.modelSizeBytes,
      contextSize,
      cacheTypeK,
      cacheTypeV,
      batchSize,
      ubatchSize,
      flashAttn,
      mmprojSizeBytes: input.mmprojSizeBytes,
      nGpuLayers,
      cpuMoeLayers,
      arch: input.arch,
      hardware: {
        totalRamMb: hw.totalRamMb,
        availableRamMb: hw.availableRamMb,
        commitFreeMb: hw.commitFreeMb,
        totalVramMb: isDedicated ? hw.totalVramMb : 0,
        freeVramMb: isDedicated ? hw.freeVramMb : 0,
        isUnifiedMemory: hw.isUnifiedMemory,
      },
      optimizationMode: mode,
    })
  } else if (
    !hasExplicitLayers &&
    !hasExtraCpuMoe &&
    initialEst.strategy === 'moe-hybrid' &&
    initialEst.recommendedCpuMoeLayers > 0 &&
    caps?.nCpuMoe === true
  ) {
    nGpuLayers = layersTotal
    cpuMoeLayers = initialEst.recommendedCpuMoeLayers
    strategy = 'moe-hybrid'
    effectiveEstimate = estimateLoadMemory({
      modelSizeBytes: input.modelSizeBytes,
      contextSize,
      cacheTypeK,
      cacheTypeV,
      batchSize,
      ubatchSize,
      flashAttn,
      mmprojSizeBytes: input.mmprojSizeBytes,
      nGpuLayers,
      cpuMoeLayers,
      arch: input.arch,
      hardware: {
        totalRamMb: hw.totalRamMb,
        availableRamMb: hw.availableRamMb,
        commitFreeMb: hw.commitFreeMb,
        totalVramMb: isDedicated ? hw.totalVramMb : 0,
        freeVramMb: isDedicated ? hw.freeVramMb : 0,
        isUnifiedMemory: hw.isUnifiedMemory,
      },
      optimizationMode: mode,
    })
  } else if (
    !hasExplicitLayers &&
    (initialEst.strategy === 'partial-gpu' ||
      (initialEst.strategy === 'moe-hybrid' && caps?.nCpuMoe !== true) ||
      (!initialEst.fitsGpu &&
        initialEst.recommendedGpuLayers > 0 &&
        initialEst.recommendedGpuLayers < layersTotal))
  ) {
    const spill = resolveDenseTensorSpill({
      fullEstimate: initialEst,
      arch: input.arch,
      gpuOffloadBias: preset.gpuOffloadBias,
      isDedicated,
      caps,
      hasExplicitLayers,
      hasExtraOverrideTensor,
    })
    if (spill) {
      nGpuLayers = layersTotal
      cpuMoeLayers = 0
      tensorOverrides = toOverrideRules(spill.args)
      spilledFfnLayers = spill.spilledLayers.length
      strategy = 'partial-gpu'
      effectiveEstimate = applyTensorOverrideEstimate(
        initialEst,
        spill,
        hw.availableRamMb,
        hw.freeVramMb,
      )
    } else {
      nGpuLayers = initialEst.recommendedGpuLayers
      cpuMoeLayers = 0
      strategy = nGpuLayers > 0 ? 'partial-gpu' : 'cpu-only'
      effectiveEstimate = estimateLoadMemory({
        modelSizeBytes: input.modelSizeBytes,
        contextSize,
        cacheTypeK,
        cacheTypeV,
        batchSize,
        ubatchSize,
        flashAttn,
        mmprojSizeBytes: input.mmprojSizeBytes,
        nGpuLayers,
        arch: input.arch,
        hardware: {
          totalRamMb: hw.totalRamMb,
          availableRamMb: hw.availableRamMb,
          commitFreeMb: hw.commitFreeMb,
          totalVramMb: isDedicated ? hw.totalVramMb : 0,
          freeVramMb: isDedicated ? hw.freeVramMb : 0,
          isUnifiedMemory: hw.isUnifiedMemory,
        },
        optimizationMode: mode,
      })
    }
  }

  const useHybridFlags = shouldUseHybridMemoryFlags({
    streamedTableMb: effectiveEstimate.streamedTableMb,
    strategy,
    risk: effectiveEstimate.risk,
    weightsMb: effectiveEstimate.weightsMb,
    usableVramMb: effectiveEstimate.usableVramMb,
    isDedicated,
  })
  const lazyMode =
    useHybridFlags && effectiveEstimate.streamedTableMb > 0 && caps?.lazyMode === true
      ? 'on'
      : undefined
  const loadMode = useHybridFlags && caps?.loadMode === true ? 'mmap' : undefined
  const noRepack = useHybridFlags && caps?.noRepack === true ? true : undefined
  const cacheRam = useHybridFlags && caps?.cacheRam === true ? 0 : undefined
  const fitOff =
    useHybridFlags && strategy === 'moe-hybrid' && caps?.fit === true ? true : undefined

  const cacheReuse =
    caps?.cacheReuse === true && !hasExtraCacheReuse ? DEFAULT_AGENT_CACHE_REUSE : undefined
  const specType =
    engine.specType === 'draft-mtp' && caps?.draftMtp === true
      ? 'draft-mtp'
      : engine.specType === 'ngram-mod' && caps?.specType === true
        ? 'ngram-mod'
        : engine.specType === 'ngram-simple' && caps?.specType === true
          ? 'ngram-simple'
          : undefined
  const specDraftMax =
    specType === 'draft-mtp' ? (engine.specDraftMax ?? 1) : undefined
  const extraArgs = mergeRuntimeExtraArgs(
    engine.extraArgs,
    {
      batchSize,
      ubatchSize,
      flashAttn,
      cpuMoeLayers,
      cacheReuse,
      lazyMode,
      loadMode,
      noRepack,
      cacheRam,
      fitOff,
      specType,
      specDraftMax,
      tensorOverrides,
    },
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
      hasExtraOverrideTensor,
    },
    caps,
  )

  return {
    backend,
    nGpuLayers,
    cpuMoeLayers,
    contextSize,
    cacheTypeK,
    cacheTypeV,
    batchSize,
    ubatchSize,
    threads,
    flashAttn,
    cacheReuse,
    lazyMode,
    loadMode,
    noRepack,
    cacheRam,
    fitOff,
    specType,
    specDraftMax,
    ...(tensorOverrides?.length ? { tensorOverrides, spilledFfnLayers } : {}),
    strategy,
    estimate: effectiveEstimate,
    extraArgs,
    explanation: effectiveEstimate.explanation,
  }
}

function scoreAutotuneCandidate(plan: TensorSpillLaunchPlan): number {
  const strategyScore: Record<OffloadStrategy, number> = {
    'full-gpu': 100,
    'moe-hybrid': 78,
    'partial-gpu': 55,
    'cpu-only': 20,
  }
  const hasTensorSpill = Boolean(
    plan.strategy === 'partial-gpu' &&
      plan.tensorOverrides?.length &&
      typeof plan.spilledFfnLayers === 'number',
  )
  const riskScore = {
    comfortable: 30,
    tight: 12,
    high: -10,
    oom: -80,
  }
  const kvScore = (kv?: KvType) =>
    !kv || kv === 'f16' || kv === 'bf16'
      ? 6
      : kv === 'q8_0'
        ? 4
        : kv === 'q5_1' || kv === 'q5_0'
          ? 2
          : 1
  const layerBonus =
    plan.strategy === 'partial-gpu' && plan.estimate.totalLayers > 0
      ? hasTensorSpill
        ? ((plan.estimate.totalLayers - plan.spilledFfnLayers!) / plan.estimate.totalLayers) * 18 + 6
        : (plan.nGpuLayers / plan.estimate.totalLayers) * 18
      : plan.strategy === 'moe-hybrid' && plan.estimate.totalLayers > 0
        ? ((plan.estimate.totalLayers - plan.cpuMoeLayers) / plan.estimate.totalLayers) * 14
        : 0
  const batchBonus = Math.min(10, Math.log2(Math.max(128, plan.batchSize)) - 6)
  const headroomBonus =
    plan.backend === 'cpu'
      ? Math.min(6, Math.max(0, plan.estimate.usableRamMb - plan.estimate.cpuRequiredMb) / 1024)
      : Math.min(6, Math.max(0, plan.estimate.usableVramMb - plan.estimate.gpuRequiredMb) / 512)
  return (
    Math.round(
      ((hasTensorSpill ? 80 : strategyScore[plan.strategy]) +
        riskScore[plan.estimate.risk] +
        kvScore(plan.cacheTypeK) +
        layerBonus +
        batchBonus +
        headroomBonus) *
        10,
    ) / 10
  )
}

export async function autotuneModelConfig(input: AutotuneInput): Promise<AutotuneResult> {
  const engine = normalizeEngineConfig(input.engine)
  const mode: OptimizationMode = engine.optimizationMode ?? 'balanced'
  const preset = resolveOptimizationPreset(mode)
  const caps = input.capabilities
  const hw = input.hardware
  const backend =
    input.backend ||
    (engine.device === 'cpu'
      ? 'cpu'
      : engine.device && engine.device !== 'auto'
        ? engine.device
        : hw.device || 'cpu')
  const isCpu = backend === 'cpu'
  const isDedicated = !isCpu && !hw.isUnifiedMemory && hw.totalVramMb > 0
  const basePlan = buildOptimalLaunchPlan(input)
  const hasExtraKv = hasFlag(engine.extraArgs, ['--cache-type-k', '-ctk', '--cache-type-v', '-ctv'])
  const hasExplicitKv = Boolean(engine.cacheTypeK || engine.cacheTypeV || hasExtraKv)
  const hasExplicitLayers = engine.nGpuLayers !== undefined
  const hasExtraBatch = hasFlag(engine.extraArgs, ['-b', '--batch-size'])
  const hasExtraUbatch = hasFlag(engine.extraArgs, ['-ub', '--ubatch-size'])
  const hasExplicitBatch = engine.batchSize !== undefined || hasExtraBatch
  const hasExplicitUbatch = engine.ubatchSize !== undefined || hasExtraUbatch
  const hasExtraCpuMoe = hasFlag(engine.extraArgs, ['--n-cpu-moe'])
  const hasExtraCacheReuse = hasFlag(engine.extraArgs, ['--cache-reuse'])
  const hasExtraFlashAttn = hasFlag(engine.extraArgs, ['-fa', '--flash-attn'])
  const hasExtraLazyMode = hasFlag(engine.extraArgs, ['-lzm', '--lazy-mode'])
  const hasExtraLoadMode = hasFlag(engine.extraArgs, ['-lm', '--load-mode'])
  const hasExtraNoRepack = hasFlag(engine.extraArgs, ['--no-repack', '-nr', '--repack'])
  const hasExtraCacheRam = hasFlag(engine.extraArgs, ['--cache-ram', '-cram'])
  const hasExtraFit = hasFlag(engine.extraArgs, ['--fit', '-fit'])
  const hasExtraSpecType = hasFlag(engine.extraArgs, ['--spec-type'])
  const hasExtraSpecDraftMax = hasFlag(engine.extraArgs, ['--spec-draft-n-max'])
  const hasExtraOverrideTensor = hasFlag(engine.extraArgs, ['-ot', '--override-tensor'])
  const hasExplicitCpuMoe = engine.cpuMoeLayers !== undefined || hasExtraCpuMoe
  const specType =
    engine.specType === 'draft-mtp' && caps?.draftMtp === true
      ? 'draft-mtp'
      : engine.specType === 'ngram-mod' && caps?.specType === true
        ? 'ngram-mod'
        : engine.specType === 'ngram-simple' && caps?.specType === true
          ? 'ngram-simple'
          : undefined
  const specDraftMax =
    specType === 'draft-mtp' ? (engine.specDraftMax ?? 1) : undefined
  const hasStreamedTable = basePlan.estimate.streamedTableMb > 0
  const maxCandidates = Math.max(1, input.maxCandidates ?? 8)
  const layersTotal =
    input.arch?.blockCount && input.arch.blockCount > 0 ? input.arch.blockCount : 32
  const threads = resolveOptimalThreads(hw.logicalCores, mode, engine.threads)
  const canQuantKv = caps ? caps.cacheTypeK && caps.cacheTypeV : true
  const cacheReuse =
    caps?.cacheReuse === true && !hasExtraCacheReuse ? DEFAULT_AGENT_CACHE_REUSE : undefined

  const kvChoices: Array<KvType | undefined> = hasExplicitKv
    ? [engine.cacheTypeK]
    : canQuantKv
      ? isCpu
        ? [preset.preferQuantizedKv ? preset.defaultKv : undefined]
        : [undefined, 'q8_0', 'q4_0']
      : [undefined]

  const batchPairs: Array<[number, number]> =
    hasExplicitBatch || hasExplicitUbatch
      ? [[basePlan.batchSize, basePlan.ubatchSize]]
      : isCpu
        ? [
            [512, 128],
            [1024, 256],
          ]
        : hasStreamedTable
          ? [
              [512, 256],
              [512, 128],
            ]
          : [
              [preset.batchSize, preset.ubatchSize],
              [1024, 256],
              [512, 128],
            ]

  type OffloadChoice = {
    nGpuLayers: number
    cpuMoeLayers: number
    strategy: OffloadStrategy
    useTensorSpill?: boolean
  }
  const offloadChoices: OffloadChoice[] = []
  if (isCpu) {
    offloadChoices.push({ nGpuLayers: 0, cpuMoeLayers: 0, strategy: 'cpu-only' })
  } else if (hasExplicitLayers) {
    offloadChoices.push({
      nGpuLayers: engine.nGpuLayers!,
      cpuMoeLayers: 0,
      strategy: basePlan.strategy,
    })
  } else {
    offloadChoices.push({
      nGpuLayers: basePlan.nGpuLayers,
      cpuMoeLayers: basePlan.cpuMoeLayers,
      strategy: basePlan.strategy,
      useTensorSpill: Boolean(basePlan.tensorOverrides?.length),
    })
    if (
      !hasExplicitCpuMoe &&
      basePlan.estimate.isMoe &&
      caps?.nCpuMoe === true &&
      basePlan.estimate.recommendedCpuMoeLayers > 0
    ) {
      const baseCpuMoe = basePlan.estimate.recommendedCpuMoeLayers
      const deltas = hasStreamedTable ? [0, 5, 8, -4] : [-4, 4, 8]
      for (const delta of deltas) {
        const next = Math.max(1, Math.min(layersTotal, baseCpuMoe + delta))
        if (next !== baseCpuMoe) {
          offloadChoices.push({
            nGpuLayers: layersTotal,
            cpuMoeLayers: next,
            strategy: 'moe-hybrid',
          })
        }
      }
      if (baseCpuMoe !== layersTotal) {
        offloadChoices.push({
          nGpuLayers: layersTotal,
          cpuMoeLayers: layersTotal,
          strategy: 'moe-hybrid',
        })
      }
    }
    const partial = hasExplicitCpuMoe ? 0 : basePlan.estimate.recommendedGpuLayers
    if (partial > 0 && partial < layersTotal) {
      offloadChoices.push({ nGpuLayers: partial, cpuMoeLayers: 0, strategy: 'partial-gpu' })
      const half = Math.max(1, Math.floor(partial / 2))
      if (half !== partial) {
        offloadChoices.push({ nGpuLayers: half, cpuMoeLayers: 0, strategy: 'partial-gpu' })
      }
    }
  }

  if (
    !isCpu &&
    !hasExplicitLayers &&
    !hasExplicitCpuMoe &&
    caps?.nCpuMoe &&
    basePlan.estimate.isMoe &&
    !basePlan.cpuMoeLayers
  ) {
    offloadChoices.push({
      nGpuLayers: layersTotal,
      cpuMoeLayers: Math.ceil(layersTotal / 2),
      strategy: 'moe-hybrid',
    })
  }
  const seen = new Set<string>()
  const allCandidates: TensorSpillCandidate[] = []

  for (const offload of offloadChoices) {
    for (const kv of kvChoices) {
      const kvK = hasExplicitKv ? engine.cacheTypeK : kv
      const kvV = hasExplicitKv ? engine.cacheTypeV : kv
      const faCompat = resolveFlashAttnCompatibility({
        backend,
        cacheTypeK: kvK,
        cacheTypeV: kvV,
        requested: engine.flashAttn ?? preset.flashAttn,
        arch: input.arch?.architecture,
      })
      const flashAttn = caps && !caps.flashAttn ? false : faCompat.enabled
      for (const [batchSize, ubatchRaw] of batchPairs) {
        const ubatchSize = Math.min(batchSize, ubatchRaw)
        const baseEstimate = estimateLoadMemory({
          modelSizeBytes: input.modelSizeBytes,
          contextSize: basePlan.contextSize,
          cacheTypeK: kvK,
          cacheTypeV: kvV,
          batchSize,
          ubatchSize,
          flashAttn,
          mmprojSizeBytes: input.mmprojSizeBytes,
          nGpuLayers: offload.nGpuLayers,
          cpuMoeLayers: offload.cpuMoeLayers > 0 ? offload.cpuMoeLayers : undefined,
          arch: input.arch,
          hardware: {
            totalRamMb: hw.totalRamMb,
            availableRamMb: hw.availableRamMb,
            commitFreeMb: hw.commitFreeMb,
            totalVramMb: isDedicated ? hw.totalVramMb : 0,
            freeVramMb: isDedicated ? hw.freeVramMb : 0,
            isUnifiedMemory: hw.isUnifiedMemory,
          },
          optimizationMode: mode,
        })
        const spill = offload.useTensorSpill
          ? resolveDenseTensorSpill({
              fullEstimate: baseEstimate,
              arch: input.arch,
              gpuOffloadBias: preset.gpuOffloadBias,
              isDedicated,
              caps,
              hasExplicitLayers,
              hasExtraOverrideTensor,
            })
          : undefined
        const tensorOverrides = spill ? toOverrideRules(spill.args) : undefined
        const spilledFfnLayers = spill ? spill.spilledLayers.length : undefined
        const estimate = spill
          ? applyTensorOverrideEstimate(baseEstimate, spill, hw.availableRamMb, hw.freeVramMb)
          : baseEstimate
        const effectiveStrategy: OffloadStrategy =
          offload.useTensorSpill && !spill && baseEstimate.strategy === 'full-gpu'
            ? 'full-gpu'
            : offload.strategy
        const id = [
          backend,
          offload.nGpuLayers,
          offload.cpuMoeLayers,
          basePlan.contextSize,
          kvK ?? 'f16',
          kvV ?? 'f16',
          batchSize,
          ubatchSize,
          flashAttn ? 'fa1' : 'fa0',
          ...(tensorOverrides?.length ? [`ot:${tensorOverrides.join(',')}`] : []),
        ].join('|')
        if (seen.has(id)) continue
        seen.add(id)
        const useHybridFlags = shouldUseHybridMemoryFlags({
          streamedTableMb: estimate.streamedTableMb,
          strategy: effectiveStrategy,
          risk: estimate.risk,
          weightsMb: estimate.weightsMb,
          usableVramMb: estimate.usableVramMb,
          isDedicated,
        })
        const lazyMode =
          useHybridFlags && estimate.streamedTableMb > 0 && caps?.lazyMode === true
            ? 'on'
            : undefined
        const loadMode = useHybridFlags && caps?.loadMode === true ? 'mmap' : undefined
        const noRepack = useHybridFlags && caps?.noRepack === true ? true : undefined
        const cacheRam = useHybridFlags && caps?.cacheRam === true ? 0 : undefined
        const fitOff =
          useHybridFlags && effectiveStrategy === 'moe-hybrid' && caps?.fit === true
            ? true
            : undefined
        const extraArgs = mergeRuntimeExtraArgs(
          engine.extraArgs,
          {
            batchSize,
            ubatchSize,
            flashAttn,
            cpuMoeLayers: offload.cpuMoeLayers,
            cacheReuse,
            lazyMode,
            loadMode,
            noRepack,
            cacheRam,
            fitOff,
            specType,
            specDraftMax,
            tensorOverrides,
          },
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
            hasExtraOverrideTensor,
          },
          caps,
        )
        const plan: TensorSpillLaunchPlan = {
          backend,
          nGpuLayers: offload.nGpuLayers,
          cpuMoeLayers: offload.cpuMoeLayers,
          contextSize: basePlan.contextSize,
          cacheTypeK: kvK,
          cacheTypeV: kvV,
          batchSize,
          ubatchSize,
          threads,
          flashAttn,
          cacheReuse,
          lazyMode,
          loadMode,
          noRepack,
          cacheRam,
          fitOff,
          specType,
          specDraftMax,
          ...(tensorOverrides?.length ? { tensorOverrides, spilledFfnLayers } : {}),
          strategy: effectiveStrategy,
          estimate,
          extraArgs,
          explanation: estimate.explanation,
        }
        const label =
          effectiveStrategy === 'moe-hybrid'
            ? `${backend} MoE hybrid (cpu-moe=${offload.cpuMoeLayers}, ${kvK ?? 'f16'}, b${batchSize})`
            : tensorOverrides?.length
              ? `${backend} tensor-spill (${spilledFfnLayers}/${layersTotal} FFN→CPU, ${kvK ?? 'f16'}, b${batchSize})`
              : effectiveStrategy === 'partial-gpu'
                ? `${backend} partial (${offload.nGpuLayers}/${layersTotal} layers, ${kvK ?? 'f16'}, b${batchSize})`
                : `${backend} (${effectiveStrategy}, ${kvK ?? 'f16'}, b${batchSize})`
        allCandidates.push({
          ...plan,
          id,
          label,
          heuristicScore: scoreAutotuneCandidate(plan),
        })
      }
    }
  }

  // An estimate may recommend hybrid placement for a full-GPU request.
  // Do not benchmark it until that placement is actually applied.
  const safe = allCandidates.filter(
    (c) =>
      c.estimate.risk !== 'oom' &&
      !(c.estimate.strategy === 'moe-hybrid' && !c.cpuMoeLayers && !c.estimate.fitsGpu),
  )
  const pool = safe.length > 0 || input.benchmark ? safe : allCandidates
  pool.sort((a, b) => b.heuristicScore - a.heuristicScore)
  // Compare a different placement when possible, rather than two near-identical batches.
  if (input.benchmark && pool.length > 1) {
    const first = pool[0]
    const alternative = (c: TensorSpillCandidate) =>
      (c.cpuMoeLayers !== first.cpuMoeLayers ||
        Boolean(c.tensorOverrides?.length) !== Boolean(first.tensorOverrides?.length)) &&
      c.estimate.risk !== 'high'
    const matched = pool.findIndex(
      (c) =>
        alternative(c) &&
        c.cacheTypeK === first.cacheTypeK &&
        c.cacheTypeV === first.cacheTypeV &&
        c.batchSize === first.batchSize &&
        c.ubatchSize === first.ubatchSize,
    )
    const alternate = matched < 0 ? pool.findIndex(alternative) : matched
    if (alternate > 1) pool.splice(1, 0, ...pool.splice(alternate, 1))
  }
  const candidates = pool.slice(0, maxCandidates)

  let benchmarked = 0
  if (input.benchmark) {
    const limit = Math.max(1, input.maxBenchmarks ?? 3)
    for (let i = 0, tried = 0; i < candidates.length && tried < limit; i++) {
      const c = candidates[i]
      if (c.estimate.risk === 'oom' || c.estimate.risk === 'high') continue
      tried++
      const timing = await input.benchmark(c)
      if (!(timing.prefill > 0 && timing.decode > 0)) continue
      c.measuredPrefill = timing.prefill
      c.measuredDecode = timing.decode
      c.measuredScore = Math.round((timing.decode * 10 + timing.prefill * 0.15) * 10) / 10
      benchmarked++
    }
    candidates.sort((a, b) => {
      if (a.measuredScore !== undefined && b.measuredScore !== undefined) {
        return b.measuredScore - a.measuredScore
      }
      if (a.measuredScore !== undefined) return -1
      if (b.measuredScore !== undefined) return 1
      return b.heuristicScore - a.heuristicScore
    })
  }

  return {
    best: candidates[0] ?? {
      ...basePlan,
      id: 'default',
      label: `${basePlan.backend} (${basePlan.strategy})`,
      heuristicScore: scoreAutotuneCandidate(basePlan),
    },
    candidates,
    benchmarked,
  }
}

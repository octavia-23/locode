import {
  estimateLoadMemory,
  estimateSafeGpuLayers,
  normalizeEngineConfig,
  resolveFlashAttnCompatibility,
  resolveOptimizationPreset,
  resolveOptimalThreads,
  type KvType,
  type OffloadStrategy,
  type OptimizationMode,
} from './catalog.js'
import type {
  RecoveryAttempt,
  OptimalLaunchPlanInput,
  OptimalLaunchPlan,
  AutotuneCandidate,
  AutotuneInput,
  AutotuneResult,
  ServerCapabilities,
} from './local.js'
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
  >,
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
  return out
}

export function buildOptimalLaunchPlan(input: OptimalLaunchPlanInput): OptimalLaunchPlan {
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
    strategy,
    estimate: effectiveEstimate,
    extraArgs,
    explanation: effectiveEstimate.explanation,
  }
}

function scoreAutotuneCandidate(plan: OptimalLaunchPlan): number {
  const strategyScore: Record<OffloadStrategy, number> = {
    'full-gpu': 100,
    'moe-hybrid': 78,
    'partial-gpu': 55,
    'cpu-only': 20,
  }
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
      ? (plan.nGpuLayers / plan.estimate.totalLayers) * 18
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
      (strategyScore[plan.strategy] +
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

  type OffloadChoice = { nGpuLayers: number; cpuMoeLayers: number; strategy: OffloadStrategy }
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
  const allCandidates: AutotuneCandidate[] = []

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
        ].join('|')
        if (seen.has(id)) continue
        seen.add(id)
        const estimate = estimateLoadMemory({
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
        const useHybridFlags = shouldUseHybridMemoryFlags({
          streamedTableMb: estimate.streamedTableMb,
          strategy: offload.strategy,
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
          useHybridFlags && offload.strategy === 'moe-hybrid' && caps?.fit === true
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
          },
          caps,
        )
        const plan: OptimalLaunchPlan = {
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
          strategy: offload.strategy,
          estimate,
          extraArgs,
          explanation: estimate.explanation,
        }
        const label =
          offload.strategy === 'moe-hybrid'
            ? `${backend} MoE hybrid (cpu-moe=${offload.cpuMoeLayers}, ${kvK ?? 'f16'}, b${batchSize})`
            : offload.strategy === 'partial-gpu'
              ? `${backend} partial (${offload.nGpuLayers}/${layersTotal} layers, ${kvK ?? 'f16'}, b${batchSize})`
              : `${backend} (${offload.strategy}, ${kvK ?? 'f16'}, b${batchSize})`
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
    const alternative = (c: AutotuneCandidate) =>
      c.cpuMoeLayers !== first.cpuMoeLayers && c.estimate.risk !== 'high'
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

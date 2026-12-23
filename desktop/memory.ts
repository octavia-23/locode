import { spilledBytes } from './tensors.js'
import type { GGUFArchitectureInfo } from './gguf.js'
import type { KvType } from './catalog.js'

export type OptimizationMode = 'performance' | 'balanced' | 'low-memory' | 'battery-saver'
export type FlashAttnMode = 'auto' | 'on' | 'off'

export type OptimizationPreset = {
  id: OptimizationMode
  label: string
  description: string
  batchSize: number
  ubatchSize: number
  flashAttn: FlashAttnMode
  maxAutoContext: number
  cpuContextCap: number
  ramHeadroomRatio: number
  minRamHeadroomMb: number
  vramHeadroomMb: number
  maxThreadsRatio: number
  maxThreadsCap?: number
  preferQuantizedKv: boolean
  defaultKv?: KvType
  gpuOffloadBias: number // fraction of free VRAM budget usable before spilling layers to CPU
}

export const OPTIMIZATION_PRESETS: Record<OptimizationMode, OptimizationPreset> = {
  performance: {
    id: 'performance',
    label: 'Performance',
    description:
      'Maximizes token speed with full GPU offload, larger batches, and tight OS headroom.',
    batchSize: 2048,
    ubatchSize: 512,
    flashAttn: 'on',
    maxAutoContext: 65536,
    cpuContextCap: 8192,
    ramHeadroomRatio: 0.12,
    minRamHeadroomMb: 1536,
    vramHeadroomMb: 512,
    maxThreadsRatio: 0.75,
    preferQuantizedKv: false,
    gpuOffloadBias: 0.94,
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced',
    description: 'Reliable speed and memory headroom for everyday coding.',
    batchSize: 1024,
    ubatchSize: 256,
    flashAttn: 'auto',
    maxAutoContext: 65536,
    cpuContextCap: 8192,
    ramHeadroomRatio: 0.15,
    minRamHeadroomMb: 2048,
    vramHeadroomMb: 576,
    maxThreadsRatio: 0.65,
    preferQuantizedKv: false,
    gpuOffloadBias: 0.92,
  },
  'low-memory': {
    id: 'low-memory',
    label: 'Low Memory',
    description: 'Minimizes VRAM and RAM usage with quantized KV cache and smaller batch buffers.',
    batchSize: 512,
    ubatchSize: 128,
    flashAttn: 'on',
    maxAutoContext: 8192,
    cpuContextCap: 4096,
    ramHeadroomRatio: 0.22,
    minRamHeadroomMb: 3072,
    vramHeadroomMb: 1024,
    maxThreadsRatio: 0.5,
    preferQuantizedKv: true,
    defaultKv: 'q4_0',
    gpuOffloadBias: 0.8,
  },
  'battery-saver': {
    id: 'battery-saver',
    label: 'Battery Saver',
    description: 'Reduces power draw, heat, and fan noise with gentler thread and batch limits.',
    batchSize: 512,
    ubatchSize: 128,
    flashAttn: 'on',
    maxAutoContext: 8192,
    cpuContextCap: 4096,
    ramHeadroomRatio: 0.2,
    minRamHeadroomMb: 2560,
    vramHeadroomMb: 1024,
    maxThreadsRatio: 0.4,
    maxThreadsCap: 4,
    preferQuantizedKv: true,
    defaultKv: 'q8_0',
    gpuOffloadBias: 0.82,
  },
}

export const OPTIMIZATION_MODES = Object.values(OPTIMIZATION_PRESETS)

export function resolveOptimizationPreset(mode?: unknown): OptimizationPreset {
  if (
    typeof mode === 'string' &&
    Object.prototype.hasOwnProperty.call(OPTIMIZATION_PRESETS, mode)
  ) {
    return OPTIMIZATION_PRESETS[mode as OptimizationMode]
  }
  return OPTIMIZATION_PRESETS.balanced
}

export function resolveOptimalThreads(
  logicalCores: number,
  mode: OptimizationMode = 'balanced',
  explicitThreads?: number,
): number {
  if (
    typeof explicitThreads === 'number' &&
    Number.isInteger(explicitThreads) &&
    explicitThreads > 0
  ) {
    return explicitThreads
  }
  const cores = Math.max(1, Math.floor(logicalCores || 4))
  const preset = resolveOptimizationPreset(mode)
  const scaled = Math.max(1, Math.round(cores * preset.maxThreadsRatio))
  const capped = preset.maxThreadsCap ? Math.min(scaled, preset.maxThreadsCap) : scaled
  return Math.max(1, Math.min(cores, capped))
}

export function kvBytesPerElement(kv?: string): number {
  switch (kv) {
    case 'q8_0':
      return 34 / 32 // 1.0625 bytes/elem
    case 'q5_1':
      return 24 / 32 // 0.75 bytes/elem
    case 'q5_0':
      return 22 / 32 // 0.6875 bytes/elem
    case 'q4_0':
      return 18 / 32 // 0.5625 bytes/elem
    case 'f32':
      return 4
    case 'bf16':
    case 'f16':
    default:
      return 2
  }
}

export type MemoryRisk = 'comfortable' | 'tight' | 'high' | 'oom'
export type OffloadStrategy = 'full-gpu' | 'moe-hybrid' | 'partial-gpu' | 'cpu-only'

export type MemoryEstimateInput = {
  modelSizeBytes: number
  contextSize: number
  cacheTypeK?: KvType
  cacheTypeV?: KvType
  batchSize?: number
  ubatchSize?: number
  flashAttn?: boolean
  mmprojSizeBytes?: number
  nGpuLayers?: number // 0 = CPU only, >= totalLayers or undefined = full GPU offload
  cpuMoeLayers?: number // Number of MoE layers whose routed experts stay in CPU RAM (--n-cpu-moe)
  arch?: Partial<GGUFArchitectureInfo>
  hardware: {
    totalRamMb: number
    availableRamMb: number
    commitFreeMb?: number
    totalVramMb?: number
    freeVramMb?: number
    isUnifiedMemory?: boolean
  }
  optimizationMode?: OptimizationMode
}

export type MemoryEstimate = {
  streamedTableMb: number
  commitFreeMb?: number
  weightsMb: number
  mmprojMb: number
  kvCacheMb: number
  kvLayerCount?: number
  recurrentStateMb?: number
  computeBufferMb: number
  gpuWeightsMb: number
  cpuWeightsMb: number
  gpuRequiredMb: number
  cpuRequiredMb: number
  totalRequiredMb: number
  vramHeadroomMb: number
  ramHeadroomMb: number
  usableVramMb: number
  usableRamMb: number
  effectiveLayers: number
  totalLayers: number
  recommendedGpuLayers: number
  isMoe: boolean
  estimatedAttentionMb: number
  estimatedExpertMb: number
  recommendedCpuMoeLayers: number
  strategy: OffloadStrategy
  explanation: string
  fitsGpu: boolean
  fitsRam: boolean
  risk: MemoryRisk
  usedExactMetadata: boolean
  warnings: string[]
}

export type WeightSplit = {
  isMoe: boolean
  estimatedAttentionMb: number
  estimatedExpertMb: number
  expertRatio: number
}

// The bundled runtime lazily reads large Qwen4 per-layer embeddings from disk.
function lazyBytes(arch?:Partial<GGUFArchitectureInfo>){
  const bytes=arch?.layout?.groups.ngram??0
  return !arch?.eagerTable && arch?.architecture?.startsWith('qwen4') && bytes>4*1024**3?bytes:0
}

export function estimateWeightSplit(
  weightsMb: number,
  arch?: Partial<GGUFArchitectureInfo>,
): WeightSplit {
  const safeWeights = Math.max(0, weightsMb)
  const expertCount = arch?.expertCount ?? 0
  const isMoe = Boolean(arch?.isMoe || expertCount > 1 || arch?.layout?.experts)
  if (arch?.layout?.experts && arch.layout.routed.length) {
    const expertRatio = arch.layout.experts / (arch.layout.bytes-lazyBytes(arch))
    return {
      isMoe,
      expertRatio,
      estimatedExpertMb: safeWeights * expertRatio,
      estimatedAttentionMb: safeWeights * (1 - expertRatio),
    }
  }
  if (!isMoe || safeWeights <= 0) {
    return {
      isMoe: false,
      estimatedAttentionMb: Math.round(safeWeights * 10) / 10,
      estimatedExpertMb: 0,
      expertRatio: 0,
    }
  }

  let expertRatio: number
  const emb = arch?.embeddingLength
  const expertFfn = arch?.expertFeedForwardLength ?? arch?.feedForwardLength
  if (emb && emb > 0 && expertFfn && expertFfn > 0 && expertCount > 1) {
    const nHead = arch?.attentionHeadCount ?? 32
    const nHeadKv = arch?.attentionHeadCountKv ?? nHead
    const defaultHeadDim = Math.max(16, Math.round(emb / nHead))
    const keyDim = arch?.keyLength ?? defaultHeadDim
    const valDim = arch?.valueLength ?? keyDim
    const totalBlocks = Math.max(1, arch?.blockCount ?? 32)
    const leadingDense = Math.min(totalBlocks - 1, Math.max(0, arch?.leadingDenseBlockCount ?? 0))
    const moeBlocks = Math.max(1, totalBlocks - leadingDense)

    const attnParamsPerLayer =
      emb * (nHead * keyDim + nHeadKv * keyDim + nHeadKv * valDim + nHead * keyDim) +
      2 * emb +
      emb * expertCount
    const sharedCount = arch?.expertSharedCount ?? 0
    const sharedFfn = arch?.expertSharedFeedForwardLength ?? expertFfn
    const sharedParamsPerLayer = sharedCount > 0 ? sharedCount * 3 * emb * sharedFfn : 0
    const denseFfnParamsPerLayer =
      leadingDense > 0 && arch?.feedForwardLength ? 3 * emb * arch.feedForwardLength : 0
    const routedParamsPerLayer = expertCount * 3 * emb * expertFfn

    // Account for embeddings + output projection roughly comparable to ~4 attention blocks.
    const embedAndHeadParams = emb * Math.max(32000, emb * 16) * 2
    const totalAttentionParams =
      totalBlocks * (attnParamsPerLayer + sharedParamsPerLayer) +
      leadingDense * denseFfnParamsPerLayer +
      embedAndHeadParams
    const totalRoutedParams = moeBlocks * routedParamsPerLayer
    const rawRatio = totalRoutedParams / Math.max(1, totalAttentionParams + totalRoutedParams)
    expertRatio = Math.max(0.65, Math.min(0.94, rawRatio))
  } else {
    // Empirical fallback from open-weight MoE families when expert_feed_forward_length is absent:
    // 8x7B (~8 experts) ~ 78% routed FFN; 30B-A3B / 128-expert ~ 84%; 256+ expert ~ 88%.
    if (expertCount >= 128) expertRatio = 0.85
    else if (expertCount >= 64) expertRatio = 0.83
    else if (expertCount >= 16) expertRatio = 0.8
    else expertRatio = 0.76
  }

  const estimatedExpertMb = Math.round(safeWeights * expertRatio * 10) / 10
  const estimatedAttentionMb = Math.round((safeWeights - estimatedExpertMb) * 10) / 10
  return {
    isMoe: true,
    estimatedAttentionMb,
    estimatedExpertMb,
    expertRatio: Math.round(expertRatio * 1000) / 1000,
  }
}

function estimateFallbackLayersAndKv(
  weightsMb: number,
  contextSize: number,
  kBytes: number,
  vBytes: number,
) {
  // Parameter-size heuristic when GGUF header metadata is unavailable (~0.62 MiB/M-params at ~Q4_K_M).
  const approxBillions = Math.max(0.5, weightsMb / 620)
  const totalLayers =
    approxBillions <= 2.5
      ? 24
      : approxBillions <= 5.5
        ? 32
        : approxBillions <= 10
          ? 36
          : approxBillions <= 16
            ? 40
            : approxBillions <= 36
              ? 48
              : 64
  // Approximate hidden dim & GQA KV width per layer (most modern 1.7B-35B coding models use GQA 4-8 KV heads * 128 dim).
  const kvWidth = approxBillions <= 2.5 ? 512 : approxBillions <= 10 ? 1024 : 1024
  const kvCacheMb = (contextSize * totalLayers * kvWidth * (kBytes + vBytes)) / 1048576
  const embeddingLength = Math.round(Math.min(8192, Math.max(1536, 1536 + approxBillions * 180)))
  return { totalLayers, kvCacheMb, embeddingLength }
}

export function estimateLoadMemory(input: MemoryEstimateInput): MemoryEstimate {
  const preset = resolveOptimizationPreset(input.optimizationMode)
  const layout = input.arch?.layout
  const streamedTableMb=lazyBytes(input.arch)/1048576
  const weightsMb = (layout?.bytes ?? Math.max(0, input.modelSizeBytes)) / 1048576-streamedTableMb
  const hostEmbeddingMb=streamedTableMb ? (layout?.groups.embedding??0)/1048576 : 0
  const mmprojMb =
    input.mmprojSizeBytes && input.mmprojSizeBytes > 0
      ? Math.round((input.mmprojSizeBytes / 1048576 + 192) * 10) / 10
      : 0
  const contextSize = Math.max(512, Math.floor(input.contextSize || 4096))
  const batchSize = Math.max(32, Math.floor(input.batchSize ?? preset.batchSize))
  const ubatchSize = Math.max(
    16,
    Math.min(batchSize, Math.floor(input.ubatchSize ?? preset.ubatchSize)),
  )
  const flashAttn = input.flashAttn ?? preset.flashAttn !== 'off'
  const kBytes = kvBytesPerElement(input.cacheTypeK)
  const vBytes = kvBytesPerElement(input.cacheTypeV)

  const arch = input.arch
  const hasExactKv = Boolean(
    arch?.blockCount &&
    arch.blockCount > 0 &&
    (arch.attentionHeadCountKv || arch.attentionHeadCount) &&
    (arch.keyLength || arch.valueLength || (arch.embeddingLength && arch.attentionHeadCount)),
  )

  let totalLayers: number
  let kvCacheMb: number
  let kvLayerCount: number | undefined
  let recurrentStateMb = 0
  let embeddingLength: number
  if (hasExactKv && arch?.blockCount) {
    totalLayers = arch.blockCount
    embeddingLength = arch.embeddingLength ?? 4096
    const nHead = arch.attentionHeadCount ?? 32
    const nHeadKv = arch.attentionHeadCountKv ?? nHead
    const defaultHeadDim = arch.embeddingLength
      ? Math.max(16, Math.round(arch.embeddingLength / nHead))
      : 128
    const keyDim = arch.keyLength ?? defaultHeadDim
    const valDim = arch.valueLength ?? keyDim
    // Hybrid recurrent architectures (e.g. Qwen4, Nemotron, Jamba) only allocate growing KV cache
    // on full-attention layers; recurrent layers hold a small fixed-size state independent of context.
    const effectiveKvLayers =
      arch.attentionLayerCount && arch.attentionLayerCount > 0
        ? Math.min(totalLayers, arch.attentionLayerCount)
        : totalLayers
    kvLayerCount = effectiveKvLayers
    if (arch.recurrentLayerCount && arch.recurrentLayerCount > 0) {
      recurrentStateMb = Math.max(32, Math.round(arch.recurrentLayerCount * 2.2 * 10) / 10)
    }
    kvCacheMb =
      (contextSize * effectiveKvLayers * nHeadKv * (keyDim * kBytes + valDim * vBytes)) / 1048576
  } else {
    const fallback = estimateFallbackLayersAndKv(weightsMb, contextSize, kBytes, vBytes)
    totalLayers = arch?.blockCount && arch.blockCount > 0 ? arch.blockCount : fallback.totalLayers
    kvCacheMb = fallback.kvCacheMb
    embeddingLength = arch?.embeddingLength ?? fallback.embeddingLength
  }
  kvCacheMb = Math.max(1, Math.round((kvCacheMb + recurrentStateMb) * 10) / 10)

  // Compute buffer scales with batch/ubatch and model width; flash attention removes quadratic scratch memory.
  const baseCompute =
    (ubatchSize * embeddingLength * 4 * 4) / 1048576 + (batchSize * embeddingLength * 2) / 1048576
  const attnScratch = flashAttn
    ? (ubatchSize * 128) / 1024
    : ((ubatchSize * Math.min(contextSize, 32768) * 2) / 1048576) * 12
  const computeBufferMb = Math.max(64, Math.round((baseCompute + attnScratch + 128) * 10) / 10)

  // OS & desktop headroom reservations keep the system responsive under load.
  const totalRamMb = Math.max(0, input.hardware.totalRamMb)
  const availableRamMb = Math.max(0, input.hardware.availableRamMb)
  const commitFreeMb =
    typeof input.hardware.commitFreeMb === 'number' && Number.isFinite(input.hardware.commitFreeMb)
      ? Math.max(0, Math.round(input.hardware.commitFreeMb))
      : undefined
  const totalVramMb = Math.max(0, input.hardware.totalVramMb ?? 0)
  const freeVramMb = Math.max(0, input.hardware.freeVramMb ?? totalVramMb)
  const isDedicatedGpu = !input.hardware.isUnifiedMemory && totalVramMb > 0

  const ramHeadroomMb =
    totalRamMb > 0
      ? Math.round(
          Math.min(
            totalRamMb * 0.4,
            Math.max(preset.minRamHeadroomMb, totalRamMb * preset.ramHeadroomRatio),
          ),
        )
      : 0
  const vramHeadroomMb = isDedicatedGpu
    ? Math.round(Math.min(Math.max(256, totalVramMb * 0.25), preset.vramHeadroomMb))
    : 0

  const usableRamMb = Math.max(0, Math.min(availableRamMb, totalRamMb - ramHeadroomMb))
  const usableVramMb = isDedicatedGpu ? Math.max(0, freeVramMb - vramHeadroomMb) : 0

  const requestedLayers =
    input.nGpuLayers === undefined ? totalLayers : Math.max(0, input.nGpuLayers)
  const effectiveLayers = Math.min(totalLayers, requestedLayers)
  const gpuRatio = totalLayers > 0 ? effectiveLayers / totalLayers : 0
  const weightSplit = estimateWeightSplit(weightsMb, arch)
  const { isMoe, estimatedAttentionMb, estimatedExpertMb } = weightSplit

  const explicitCpuMoe =
    isMoe && isDedicatedGpu && effectiveLayers > 0 && input.cpuMoeLayers !== undefined
      ? Math.max(0, Math.min(effectiveLayers, Math.floor(input.cpuMoeLayers)))
      : 0

  const measured =
    layout && layout.layers.length === totalLayers && (!isMoe || layout.routed.length > 0)
      ? layout
      : undefined
  const spill = (n: number) =>
    measured ? spilledBytes(measured, n) / 1048576 : (estimatedExpertMb * n) / totalLayers
  let gpuWeightsMb: number
  let cpuWeightsMb: number
  if (!isDedicatedGpu || effectiveLayers === 0) {
    gpuWeightsMb = 0
    cpuWeightsMb = weightsMb
  } else if (measured) {
    const start = totalLayers - effectiveLayers
    const cpuBlocks = measured.layers.slice(0, start).reduce((a, b) => a + b, 0) / 1048576
    cpuWeightsMb = hostEmbeddingMb+cpuBlocks + Math.max(0, spill(explicitCpuMoe) - spill(start))
    gpuWeightsMb = weightsMb - cpuWeightsMb
  } else if (explicitCpuMoe > 0) {
    // --n-cpu-moe keeps attention, norms, embeddings, routers, and shared FFN on GPU
    // while spilling `explicitCpuMoe` layers of routed experts to CPU RAM.
    const expertPerLayer = totalLayers > 0 ? estimatedExpertMb / totalLayers : 0
    const cpuExpertMb = expertPerLayer * explicitCpuMoe
    const scaledAttn = estimatedAttentionMb * gpuRatio
    const scaledExpertGpu = Math.max(0, estimatedExpertMb * gpuRatio - cpuExpertMb)
    gpuWeightsMb = Math.round((scaledAttn + scaledExpertGpu) * 10) / 10
    cpuWeightsMb = Math.round((weightsMb - gpuWeightsMb) * 10) / 10
  } else {
    gpuWeightsMb = Math.round(weightsMb * gpuRatio * 10) / 10
    cpuWeightsMb = Math.round((weightsMb - gpuWeightsMb) * 10) / 10
  }
  const gpuKvMb = isDedicatedGpu && effectiveLayers > 0 ? kvCacheMb * gpuRatio : 0
  const cpuKvMb = kvCacheMb - gpuKvMb
  const gpuMmprojMb = isDedicatedGpu && effectiveLayers > 0 ? mmprojMb : 0
  const cpuMmprojMb = mmprojMb - gpuMmprojMb

  const gpuRequiredMb =
    isDedicatedGpu && effectiveLayers > 0
      ? Math.round((gpuWeightsMb + gpuKvMb + gpuMmprojMb + computeBufferMb) * 10) / 10
      : 0
  const cpuRequiredMb =
    Math.round(
      (cpuWeightsMb + cpuKvMb + cpuMmprojMb + (gpuRequiredMb === 0 ? computeBufferMb : 192)) * 10,
    ) / 10
  const totalRequiredMb = Math.round((weightsMb + mmprojMb + kvCacheMb + computeBufferMb) * 10) / 10

  // Compute safe partial GPU layer recommendation (-ngl) for dense models or non-MoE fallback.
  let recommendedGpuLayers = 0
  if (isDedicatedGpu && totalLayers > 0) {
    const budget = usableVramMb * preset.gpuOffloadBias
    const fixedGpuOverhead = computeBufferMb + mmprojMb
    const perLayerMb = (weightsMb + kvCacheMb) / totalLayers
    if (measured) {
      // llama.cpp offloads the last N transformer blocks. Reserve non-block tensors as well.
      let remaining = weightsMb-hostEmbeddingMb + fixedGpuOverhead + kvCacheMb
      for (let first = 0; first < totalLayers; first++) {
        if (remaining <= budget) {
          recommendedGpuLayers = totalLayers - first
          break
        }
        remaining -= (measured.layers[first] ?? 0) / 1048576 + kvCacheMb / totalLayers
      }
    } else if (budget > fixedGpuOverhead && perLayerMb > 0) {
      recommendedGpuLayers = Math.max(
        0,
        Math.min(totalLayers, Math.floor((budget - fixedGpuOverhead) / perLayerMb)),
      )
    }
  }

  // Full GPU requirement (used to check whether hybrid MoE spill is needed).
  const fullGpuRequiredMb = isDedicatedGpu
    ? Math.round((weightsMb-hostEmbeddingMb + kvCacheMb + mmprojMb + computeBufferMb) * 10) / 10
    : 0
  const fullFitsVram = !isDedicatedGpu || fullGpuRequiredMb <= usableVramMb

  // Solve minimum --n-cpu-moe layers needed to keep attention + KV + compute in GPU VRAM.
  let recommendedCpuMoeLayers = 0
  let moeHybridViable = false
  let moeHybridGpuMb = 0
  let moeHybridCpuMb = 0
  const isMmapFileBacked = streamedTableMb > 0 || (isMoe && isDedicatedGpu && totalRamMb >= 12288)
  if (isMoe && isDedicatedGpu && !fullFitsVram && totalLayers > 0) {
    const fixedKeepOnGpu = estimatedAttentionMb-hostEmbeddingMb + kvCacheMb + mmprojMb + computeBufferMb
    const targetBudget = usableVramMb * preset.gpuOffloadBias
    const fallbackBudget = usableVramMb
    const expertPerLayer = estimatedExpertMb / totalLayers
    const pickLayers = (budget: number): number | undefined => {
      if (fixedKeepOnGpu > budget) return undefined
      const maxGpuExpertMb = Math.max(0, budget - fixedKeepOnGpu)
      if (measured) {
        for (let n = 1; n <= totalLayers; n++)
          if (estimatedExpertMb - spill(n) <= maxGpuExpertMb) return n
        return undefined
      }
      const maxGpuExpertLayers =
        expertPerLayer > 0 ? Math.floor(maxGpuExpertMb / expertPerLayer) : totalLayers
      return Math.max(1, Math.min(totalLayers, totalLayers - maxGpuExpertLayers))
    }
    const chosen = pickLayers(targetBudget) ?? pickLayers(fallbackBudget)
    if (chosen !== undefined) {
      const cpuExpertMb = spill(chosen)
      const gpuExpertMb = Math.max(0, estimatedExpertMb - cpuExpertMb)
      moeHybridGpuMb =
        Math.round(
          (estimatedAttentionMb-hostEmbeddingMb + gpuExpertMb + kvCacheMb + mmprojMb + computeBufferMb) * 10,
        ) / 10
      moeHybridCpuMb = Math.round((cpuExpertMb+hostEmbeddingMb + 192) * 10) / 10
      if (moeHybridGpuMb <= usableVramMb && moeHybridCpuMb <= usableRamMb) {
        recommendedCpuMoeLayers = chosen
        moeHybridViable = true
      } else if (moeHybridGpuMb <= freeVramMb && moeHybridCpuMb <= availableRamMb) {
        recommendedCpuMoeLayers = chosen
        moeHybridViable = true
      } else if (isMmapFileBacked && moeHybridGpuMb <= usableVramMb && moeHybridCpuMb <= totalRamMb * 1.15) {
        // Routed experts are read-only mmap pages with --no-repack; OS pages them from SSD
        // so moe-hybrid beats partial-gpu even when cold file-backed size exceeds free RAM.
        recommendedCpuMoeLayers = chosen
        moeHybridViable = true
      }
    }
  }

  const fitsGpu = !isDedicatedGpu || effectiveLayers === 0 || gpuRequiredMb <= usableVramMb
  const fitsRam = cpuRequiredMb <= usableRamMb

  let strategy: OffloadStrategy
  if (!isDedicatedGpu || effectiveLayers === 0) {
    strategy = 'cpu-only'
  } else if (explicitCpuMoe > 0) {
    strategy = 'moe-hybrid'
  } else if (fullFitsVram && effectiveLayers >= totalLayers) {
    strategy = 'full-gpu'
  } else if (isMoe && moeHybridViable) {
    strategy = 'moe-hybrid'
  } else if (recommendedGpuLayers > 0 && effectiveLayers > 0) {
    strategy = 'partial-gpu'
  } else {
    strategy = 'cpu-only'
  }

  const warnings: string[] = []
  let risk: MemoryRisk = 'comfortable'
  let explanation = ''

  if (strategy === 'moe-hybrid' && explicitCpuMoe === 0 && moeHybridViable) {
    // Do NOT alarm users with a scary false OOM when an MoE model fits cleanly via --n-cpu-moe!
    const gpuUtil = usableVramMb > 0 ? moeHybridGpuMb / usableVramMb : 0
    const ramUtil = usableRamMb > 0 ? moeHybridCpuMb / usableRamMb : 0
    const withinHeadroom = moeHybridGpuMb <= usableVramMb && moeHybridCpuMb <= usableRamMb
    if (!withinHeadroom) {
      risk = 'high'
    } else if (Math.max(gpuUtil, ramUtil) >= 0.85) {
      risk = 'tight'
    } else {
      risk = 'comfortable'
    }
    const expertsNote = arch?.expertCount
      ? ` (${arch.expertCount} experts${arch.expertUsedCount ? `, ${arch.expertUsedCount} active` : ''})`
      : ''
    explanation = `MoE hybrid fits via --n-cpu-moe ${recommendedCpuMoeLayers}: keeps ~${Math.round(estimatedAttentionMb)} MiB attention/routers + KV cache on GPU (~${Math.round(moeHybridGpuMb)} MiB VRAM) and spills ${recommendedCpuMoeLayers}/${totalLayers} expert layers (~${Math.round(moeHybridCpuMb)} MiB RAM) to system memory${expertsNote}.`
    warnings.push(
      `MoE architecture detected${expertsNote}. Recommended: hybrid offload (--n-cpu-moe ${recommendedCpuMoeLayers}) or partial GPU offload (${recommendedGpuLayers}/${totalLayers} layers) if your runtime lacks --n-cpu-moe.`,
    )
  } else if (isDedicatedGpu && effectiveLayers > 0 && gpuRequiredMb > freeVramMb) {
    risk = 'oom'
    warnings.push(
      `Estimated GPU memory (${Math.round(gpuRequiredMb)} MiB) exceeds free VRAM (${Math.round(freeVramMb)} MiB).`,
    )
    explanation = `Full offload needs ~${Math.round(gpuRequiredMb)} MiB VRAM, exceeding ${Math.round(freeVramMb)} MiB free.`
  } else if (cpuRequiredMb > availableRamMb) {
    if (strategy === 'moe-hybrid' && isMmapFileBacked && cpuRequiredMb <= totalRamMb * 1.15 && fitsGpu) {
      risk = 'tight'
      warnings.push(
        `File-backed MoE experts (~${Math.round(cpuRequiredMb)} MiB) exceed currently free RAM (${Math.round(availableRamMb)} MiB) and will rely on OS mmap paging (--no-repack + --cache-ram 0).`,
      )
      explanation = `MoE hybrid (--n-cpu-moe ${explicitCpuMoe}): ~${Math.round(gpuRequiredMb)} MiB VRAM, file-backed mmap experts (~${Math.round(cpuRequiredMb)} MiB).`
    } else {
      risk = 'oom'
      warnings.push(
        `Estimated RAM usage (${Math.round(cpuRequiredMb)} MiB) exceeds available system RAM (${Math.round(availableRamMb)} MiB).`,
      )
      explanation = `Estimated RAM usage (~${Math.round(cpuRequiredMb)} MiB) exceeds ${Math.round(availableRamMb)} MiB available.`
    }
  } else if (!fitsGpu || !fitsRam) {
    risk = 'high'
    if (!fitsGpu) {
      warnings.push(
        `Model leaves less than ${vramHeadroomMb} MiB VRAM headroom (${Math.round(gpuRequiredMb)} MiB needed vs ${Math.round(usableVramMb)} MiB usable).`,
      )
    }
    if (!fitsRam) {
      warnings.push(
        `Model leaves less than ${ramHeadroomMb} MiB OS RAM headroom (${Math.round(cpuRequiredMb)} MiB needed vs ${Math.round(usableRamMb)} MiB usable).`,
      )
    }
    explanation = `Memory headroom is below target; partial offload or quantized KV cache is recommended.`
  } else {
    const gpuUtil =
      isDedicatedGpu && usableVramMb > 0 && effectiveLayers > 0 ? gpuRequiredMb / usableVramMb : 0
    const ramUtil = usableRamMb > 0 ? cpuRequiredMb / usableRamMb : 0
    const peakUtil = Math.max(gpuUtil, ramUtil)
    if (peakUtil >= 0.85) {
      risk = 'tight'
      warnings.push(
        'Memory headroom is tight; closing heavy apps or quantizing KV cache will help stability.',
      )
    }
    if (strategy === 'moe-hybrid' && explicitCpuMoe > 0) {
      explanation = `MoE hybrid (--n-cpu-moe ${explicitCpuMoe}): ~${Math.round(gpuRequiredMb)} MiB VRAM and ~${Math.round(cpuRequiredMb)} MiB RAM.`
    } else if (strategy === 'full-gpu') {
      explanation = `Full GPU offload fits with ~${Math.round(Math.max(0, usableVramMb - gpuRequiredMb))} MiB VRAM headroom above reserved OS buffer.`
    } else if (strategy === 'partial-gpu') {
      explanation = `Partial GPU offload (${effectiveLayers}/${totalLayers} layers): ~${Math.round(gpuRequiredMb)} MiB VRAM and ~${Math.round(cpuRequiredMb)} MiB RAM.`
    } else {
      explanation = `CPU-only mode: ~${Math.round(cpuRequiredMb)} MiB RAM needed vs ~${Math.round(usableRamMb)} MiB usable.`
    }
  }

  if (
    isMoe &&
    !fitsGpu &&
    isDedicatedGpu &&
    !(strategy === 'moe-hybrid' && explicitCpuMoe === 0 && moeHybridViable)
  ) {
    warnings.push(
      `MoE architecture detected (${arch?.expertCount} experts). Partial GPU offload (${recommendedGpuLayers}/${totalLayers} layers) is recommended.`,
    )
  }

  // Windows commit-charge headroom check: mmap'd file-backed pages don't always consume full commit,
  // so only warn aggressively when commit charge is critically low relative to private/CPU buffers.
  if (commitFreeMb !== undefined) {
    const reserveMb = 1024
    const commitWarnThreshold =
      streamedTableMb > 0 ? Math.max(2048, Math.round(Math.min(cpuRequiredMb * 0.6, 3072) + reserveMb)) : Math.round(cpuRequiredMb + reserveMb)
    if (commitFreeMb < reserveMb) {
      risk = 'oom'
      warnings.push(
        `Windows commit memory is critically low (${commitFreeMb} MiB free). Close other apps or increase pagefile size before loading.`,
      )
    } else if (commitFreeMb < commitWarnThreshold) {
      if (risk === 'comfortable' || risk === 'tight') risk = 'high'
      warnings.push(
        `Windows commit memory is tight (${commitFreeMb} MiB free). Enabling mmap, --no-repack, --cache-ram 0, and lazy n-gram loading helps prevent load cutoffs.`,
      )
    }
  }

  return {
    streamedTableMb,
    ...(commitFreeMb !== undefined ? { commitFreeMb } : {}),
    weightsMb,
    mmprojMb,
    kvCacheMb,
    ...(kvLayerCount !== undefined ? { kvLayerCount } : {}),
    ...(recurrentStateMb > 0 ? { recurrentStateMb } : {}),
    computeBufferMb,
    gpuWeightsMb,
    cpuWeightsMb,
    gpuRequiredMb,
    cpuRequiredMb,
    totalRequiredMb,
    vramHeadroomMb,
    ramHeadroomMb,
    usableVramMb,
    usableRamMb,
    effectiveLayers,
    totalLayers,
    recommendedGpuLayers,
    isMoe,
    estimatedAttentionMb,
    estimatedExpertMb,
    recommendedCpuMoeLayers,
    strategy,
    explanation,
    fitsGpu,
    fitsRam,
    risk,
    usedExactMetadata: hasExactKv,
    warnings,
  }
}

export function estimateSafeGpuLayers(
  estimate: Pick<MemoryEstimate, 'recommendedGpuLayers' | 'totalLayers'>,
): number {
  return Math.max(0, Math.min(estimate.totalLayers, estimate.recommendedGpuLayers))
}

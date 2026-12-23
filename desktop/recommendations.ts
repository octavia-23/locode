import {
  catalog,
  estimateLoadMemory,
  resolveOptimizationPreset,
  type OptimizationMode,
  type QuantFit,
} from './catalog.js'
import type { GGUFArchitectureInfo } from './gguf.js'
import type { DiscoveryHardware, CatalogRecommendation } from './discovery.js'
function estimateTokensPerSecond(
  sizeBytes: number,
  offload: 'gpu' | 'partial' | 'cpu',
  isMoe: boolean,
): number {
  const effectiveGb = Math.max(0.8, sizeBytes / 1073741824)
  // MoE models only activate a small subset of parameters per token.
  const activeGb = isMoe ? Math.max(1.8, effectiveGb * 0.16) : effectiveGb
  // Conservative bandwidth heuristics: ~180 GB/s mid-range laptop GPU, ~35 GB/s dual-channel DDR5.
  if (offload === 'gpu') return Math.max(6, Math.round(145 / activeGb))
  if (offload === 'partial') return Math.max(4, Math.round(52 / activeGb))
  return Math.max(2, Math.round(22 / activeGb))
}

function formatGb(mb: number): string {
  return `${(Math.max(0, mb) / 1024).toFixed(1)} GB`
}

export type ArchitectureMap = Map<string, Partial<GGUFArchitectureInfo>>
export function evaluateFit(
  size: number,
  hardware: DiscoveryHardware,
  arch?: Partial<GGUFArchitectureInfo>,
  mode: OptimizationMode = 'balanced',
) {
  const preset = resolveOptimizationPreset(mode)
  const free = hardware.isUnifiedMemory ? 0 : Math.max(0, hardware.freeVramMb)
  const cap = Math.max(
    512,
    Math.min(
      arch?.contextLength || 32768,
      preset.maxAutoContext,
      free ? 32768 : preset.cpuContextCap,
    ),
  )
  const contexts = [...new Set([cap, 16384, 8192, 4096, 2048].filter((n) => n <= cap))]
  const candidates = contexts.map((context) => {
    const kv = preset.preferQuantizedKv
      ? preset.defaultKv
      : free <= 8192 && context >= 16384
        ? 'q8_0'
        : undefined
    const input = {
      modelSizeBytes: size,
      contextSize: context,
      arch,
      hardware: { ...hardware, totalVramMb: free ? hardware.totalVramMb : 0, freeVramMb: free },
      optimizationMode: mode,
      cacheTypeK: kv,
      cacheTypeV: kv,
    }
    let estimate = estimateLoadMemory(input)
    if (estimate.strategy === 'moe-hybrid' && estimate.recommendedCpuMoeLayers)
      estimate = estimateLoadMemory({ ...input, cpuMoeLayers: estimate.recommendedCpuMoeLayers })
    else if (free && !estimate.fitsGpu)
      estimate = estimateLoadMemory({ ...input, nGpuLayers: estimate.recommendedGpuLayers })
    const gpu = free > 0 && estimate.effectiveLayers > 0
    const offload: 'gpu' | 'partial' | 'cpu' = !gpu
      ? 'cpu'
      : estimate.strategy === 'full-gpu'
        ? 'gpu'
        : 'partial'
    const risk = estimate.risk
    const fit: QuantFit =
      risk === 'oom' || risk === 'high'
        ? 'heavy'
        : offload !== 'gpu'
          ? 'ram'
          : risk === 'tight'
            ? 'tight'
            : 'gpu'
    const rank =
      { comfortable: 60, tight: 45, high: -60, oom: -300 }[risk] +
      { gpu: 35, partial: 15, cpu: 0 }[offload] +
      Math.log2(context / 2048) * (fit === 'heavy' ? -3 : 3)
    return { context, estimate, offload, fit, rank }
  })
  return candidates.sort((a, b) => b.rank - a.rank)[0]
}

export function rankQuants(
  hardware: DiscoveryHardware,
  mode: OptimizationMode = 'balanced',
  metadata?: ArchitectureMap,
) {
  return catalog
    .map((m) => {
      // Architecture is shared across quantizations, stored spans are not.
      const known = m.quants.map((q) => metadata?.get(q.parts[0].file)).find(Boolean)
      const variants = m.quants.map((quant) => {
        const hint = /a\d+b/i.test(m.name) || m.id === 'muse-glimmer-30b'
        const arch =
          metadata?.get(quant.parts[0].file) ??
          (known
            ? { ...known, layout: undefined, fileType: undefined }
            : hint
              ? { isMoe: true }
              : undefined)
        const {
          context: chosenCtx,
          estimate: chosenEst,
          offload,
          fit,
          rank,
        } = evaluateFit(quant.size, hardware, arch, mode)
        const predictedTps = estimateTokensPerSecond(quant.size, offload, chosenEst.isMoe)
        const headroomMb = Math.max(
          0,
          Math.min(
            offload === 'cpu' ? Infinity : hardware.freeVramMb - chosenEst.gpuRequiredMb,
            hardware.availableRamMb - chosenEst.cpuRequiredMb,
          ),
        )
        const score =
          fit === 'heavy'
            ? Math.round(rank - quant.size / 104857600)
            : Math.round(
                rank +
                  Math.min(16, predictedTps / 3) +
                  Math.min(16, Math.sqrt(quant.size / 1073741824) * 5) +
                  (quant.id === m.defaultQuant ? 5 : 0),
              )
        const device =
          offload === 'gpu'
            ? 'GPU VRAM'
            : offload === 'cpu'
              ? 'system RAM'
              : chosenEst.strategy === 'moe-hybrid'
                ? 'Hybrid expert offload'
                : 'Partial GPU offload'
        const reason =
          (fit === 'heavy' ? 'Memory pressure likely. ' : '') +
          device +
          ' · ' +
          formatGb(headroomMb) +
          ' headroom · ' +
          quant.label +
          ' / ' +
          chosenCtx +
          ' ctx (~' +
          predictedTps +
          ' tok/s est.)'
        return {
          modelId: m.id,
          name: m.name,
          publisher: m.publisher,
          tag: m.tag,
          quantId: quant.id,
          quantLabel: quant.label,
          sizeBytes: quant.size,
          fit,
          recommendedContext: chosenCtx,
          risk: chosenEst.risk,
          headroomMb: Math.round(headroomMb),
          predictedTps,
          offload,
          supportsToolCalling: true,
          score,
          reason,
        }
      })

      variants.sort(
        (a, b) =>
          b.score - a.score ||
          (a.fit === 'heavy' ? a.sizeBytes - b.sizeBytes : b.sizeBytes - a.sizeBytes),
      )
      return { best: variants[0], variants }
    })
    .sort((a, b) => b.best.score - a.best.score)
}

export function recommendCatalogModels(
  hardware: DiscoveryHardware,
  options: { mode?: OptimizationMode; limit?: number; metadata?: ArchitectureMap } = {},
): CatalogRecommendation[] {
  const recs = rankQuants(hardware, options.mode, options.metadata).map((m) => m.best)
  return options.limit ? recs.slice(0, options.limit) : recs
}

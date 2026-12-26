// Measure stored spans between consecutive offsets. This includes alignment
// padding and works even for mixed and newly introduced quantization types.
export type TensorLayout = {
  count: number
  bytes: number
  experts: number
  layers: number[]
  routed: number[]
  ffn?: number[]
  groups: Record<string, number>
  types: Record<string, number>
}

export type TensorOverridePlanInput = {
  weightsMb: number
  totalLayers: number
  vramBudgetMb: number
  fixedGpuMb: number
  layout?: TensorLayout
  embeddingLength?: number
  feedForwardLength?: number
  attentionHeadCount?: number
  attentionHeadCountKv?: number
  keyLength?: number
  valueLength?: number
  isMoe?: boolean
}

export type TensorOverridePlan = {
  args: string[]
  patterns: string[]
  spilledLayers: number[]
  spilledMb: number
  estimatedGpuMb: number
  keptGpuWeightsMb: number
  fitsVram: boolean
  source: 'layout' | 'estimated'
}

const DENSE_FFN_RE = /\.ffn_(?:gate|up|down|gate_up)\./
const DENSE_FFN_DEFAULT_RATIO = 0.62
const BYTES_PER_MIB = 1048576

type Reader = {
  pos: number
  readString(limit: number, capture: boolean): Promise<string | undefined>
  readBigUInt64LE(): Promise<bigint>
  readUInt32LE(): Promise<number>
}
export function mergeLayouts(parts: TensorLayout[]): TensorLayout {
  const out: TensorLayout = {
    count: 0,
    bytes: 0,
    experts: 0,
    layers: [],
    routed: [],
    groups: {},
    types: {},
  }
  for (const p of parts) {
    out.count += p.count
    out.bytes += p.bytes
    out.experts += p.experts
    for (const k of ['groups', 'types'] as const)
      for (const [key, v] of Object.entries(p[k])) out[k][key] = (out[k][key] ?? 0) + v
    for (const k of ['layers', 'routed'] as const)
      p[k].forEach((v, i) => (out[k][i] = (out[k][i] ?? 0) + v))
    if (p.ffn?.length) {
      const ffn = (out.ffn ??= [])
      p.ffn.forEach((v, i) => (ffn[i] = (ffn[i] ?? 0) + v))
    }
  }
  return out
}

export async function measureTensors(
  reader: Reader,
  count: number,
  size: number,
  alignment: number,
) {
  if (
    !count ||
    count > 150000 ||
    !Number.isInteger(alignment) ||
    alignment < 1 ||
    alignment > 65536 ||
    alignment & (alignment - 1)
  )
    return
  const entries = []
  for (let i = 0; i < count; i++) {
    const name = await reader.readString(1024, true)
    const dims = await reader.readUInt32LE()
    if (!name || dims < 1 || dims > 4) return
    let elements = 1
    for (let j = 0; j < dims; j++) elements *= Number(await reader.readBigUInt64LE())
    if (!Number.isSafeInteger(elements) || elements < 1) return
    const type = await reader.readUInt32LE()
    const offset = Number(await reader.readBigUInt64LE())
    if (!Number.isSafeInteger(offset) || offset % alignment) return
    entries.push({ name, type, offset, elements })
  }
  const bytes = size - Math.ceil(reader.pos / alignment) * alignment
  entries.sort((a, b) => a.offset - b.offset)
  if (entries[0].offset !== 0) return
  const out = mergeLayouts([])
  out.count = count
  out.bytes = bytes
  for (const [i, { name, type, offset, elements }] of entries.entries()) {
    const span = (entries[i + 1]?.offset ?? bytes) - offset
    if (span < Math.ceil(elements / 8)) return
    const layer = Number(/^blk\.(\d+)\./.exec(name)?.[1])
    const routed = /\.ffn_(?:up|down|gate|gate_up)_exps\./.test(name)
    const denseFfn = !routed && DENSE_FFN_RE.test(name)
    const group = name==='per_layer_token_embd.weight'?'ngram':routed
      ? 'experts'
      : name.includes('_shexp')
        ? 'shared'
        : name.includes('gate_inp')
          ? 'router'
          : name.includes('attn')
            ? 'attention'
            : name.startsWith('token_embd.')
              ? 'embedding'
              : name.startsWith('output.')
                ? 'output'
                : denseFfn
                  ? 'ffn'
                  : 'other'
    out.groups[group] = (out.groups[group] ?? 0) + span
    out.types[type] = (out.types[type] ?? 0) + span
    if (routed) out.experts += span
    if (layer >= 0 && layer < 8192) {
      out.layers[layer] = (out.layers[layer] ?? 0) + span
      if (routed) out.routed[layer] = (out.routed[layer] ?? 0) + span
      if (denseFfn) {
        const ffn = (out.ffn ??= [])
        ffn[layer] = (ffn[layer] ?? 0) + span
      }
    }
  }
  return out
}

export function spilledBytes(layout: TensorLayout, layers: number) {
  return layout.routed.slice(0, layers).reduce((a, b) => a + b, 0)
}

function formatDecadeRange(lo: number, hi: number): string {
  if (lo === hi) return String(lo)
  const prefix = lo >= 10 ? String(Math.floor(lo / 10)) : ''
  const dLo = lo % 10
  const dHi = hi % 10
  if (dHi === dLo + 1) return `${prefix}[${dLo}${dHi}]`
  return `${prefix}[${dLo}-${dHi}]`
}

/**
 * Formats a set of non-negative layer indices into an exact, compact ECMAScript
 * regex alternation compatible with both JS `RegExp` and llama.cpp `std::regex`.
 */
export function formatLayerAlternation(layers: number[]): string {
  const unique = Array.from(
    new Set(layers.filter((n) => Number.isInteger(n) && n >= 0)),
  ).sort((a, b) => a - b)
  if (unique.length === 0) return ''
  if (unique.length === 1) return String(unique[0])

  const alts: string[] = []
  let i = 0
  while (i < unique.length) {
    const start = unique[i]
    let end = start
    while (i + 1 < unique.length && unique[i + 1] === end + 1) {
      i++
      end = unique[i]
    }
    let cur = start
    while (cur <= end) {
      const decadeEnd = Math.min(end, Math.floor(cur / 10) * 10 + 9)
      alts.push(formatDecadeRange(cur, decadeEnd))
      cur = decadeEnd + 1
    }
    i++
  }
  return alts.length === 1 ? alts[0] : `(${alts.join('|')})`
}

function estimateDenseFfnRatio(input: TensorOverridePlanInput): number {
  const emb = input.embeddingLength
  const ffnLen = input.feedForwardLength
  if (!emb || emb <= 0 || !ffnLen || ffnLen <= 0) return DENSE_FFN_DEFAULT_RATIO
  const nHead =
    input.attentionHeadCount && input.attentionHeadCount > 0 ? input.attentionHeadCount : 32
  const nHeadKv =
    input.attentionHeadCountKv && input.attentionHeadCountKv > 0
      ? input.attentionHeadCountKv
      : nHead
  const defaultHeadDim = Math.max(16, Math.round(emb / nHead))
  const keyDim = input.keyLength && input.keyLength > 0 ? input.keyLength : defaultHeadDim
  const valDim = input.valueLength && input.valueLength > 0 ? input.valueLength : keyDim
  const attnPerLayer =
    emb * (nHead * keyDim + nHeadKv * keyDim + nHeadKv * valDim + nHead * keyDim) + 2 * emb
  const ffnPerLayer = 3 * emb * ffnLen
  const embedAndHead = emb * Math.max(32000, emb * 16) * 2
  const totalFfn = input.totalLayers * ffnPerLayer
  const totalAttnAndEmbed = input.totalLayers * attnPerLayer + embedAndHead
  const raw = totalFfn / Math.max(1, totalAttnAndEmbed + totalFfn)
  return Math.max(0.35, Math.min(0.75, raw))
}

/**
 * Selects the largest dense (non-MoE) FFN/MLP tensor slices to spill to CPU via
 * llama.cpp `-ot <regex>=CPU` so attention weights and 100% of KV cache remain on GPU.
 * Returns `undefined` when spilling is unnecessary, unsafe (MoE or KV alone overflows VRAM),
 * or insufficient to bring GPU memory within `vramBudgetMb`.
 */
export function planTensorOverrides(
  input: TensorOverridePlanInput,
): TensorOverridePlan | undefined {
  if (input.isMoe) return undefined
  if (input.layout?.experts && input.layout.experts > 0) return undefined
  if (!Number.isInteger(input.totalLayers) || input.totalLayers <= 0) return undefined
  if (!Number.isFinite(input.weightsMb) || input.weightsMb <= 0) return undefined
  if (!Number.isFinite(input.vramBudgetMb) || input.vramBudgetMb <= 0) return undefined
  if (!Number.isFinite(input.fixedGpuMb) || input.fixedGpuMb < 0) return undefined

  const overflowMb = input.weightsMb + input.fixedGpuMb - input.vramBudgetMb
  if (overflowMb <= 0) return undefined
  if (input.fixedGpuMb >= input.vramBudgetMb) return undefined

  let source: 'layout' | 'estimated' = 'estimated'
  let layerEntries: Array<{ layer: number; mb: number }> = []

  if (input.layout?.ffn?.length) {
    for (let layer = 0; layer < input.totalLayers; layer++) {
      const bytes = input.layout.ffn[layer] ?? 0
      if (bytes > 0) layerEntries.push({ layer, mb: bytes / BYTES_PER_MIB })
    }
    if (layerEntries.length > 0) {
      source = 'layout'
    }
  }

  if (layerEntries.length === 0) {
    const ffnRatio = estimateDenseFfnRatio(input)
    const perLayerMb = (input.weightsMb * ffnRatio) / input.totalLayers
    if (!(perLayerMb > 0)) return undefined
    layerEntries = Array.from({ length: input.totalLayers }, (_, layer) => ({
      layer,
      mb: perLayerMb,
    }))
  }

  // Spill largest FFN slices first (tie-break by lower layer index for contiguous prefixes).
  const ranked = [...layerEntries].sort((a, b) => b.mb - a.mb || a.layer - b.layer)
  const chosen: number[] = []
  let spilledMb = 0
  for (const entry of ranked) {
    chosen.push(entry.layer)
    spilledMb += entry.mb
    if (spilledMb >= overflowMb) break
  }

  if (chosen.length === 0) return undefined
  const keptGpuWeightsMb = Math.max(0, Math.round((input.weightsMb - spilledMb) * 10) / 10)
  const roundedSpilledMb = Math.round(Math.min(input.weightsMb, spilledMb) * 10) / 10
  const estimatedGpuMb = Math.round((keptGpuWeightsMb + input.fixedGpuMb) * 10) / 10
  const fitsVram = estimatedGpuMb <= input.vramBudgetMb
  if (!fitsVram) return undefined

  const spilledLayers = chosen.sort((a, b) => a - b)
  const layerPattern = formatLayerAlternation(spilledLayers)
  if (!layerPattern) return undefined
  const pattern = `^blk\\.${layerPattern}\\.ffn_(gate|up|down|gate_up)\\.`
  return {
    args: ['-ot', `${pattern}=CPU`],
    patterns: [pattern],
    spilledLayers,
    spilledMb: roundedSpilledMb,
    estimatedGpuMb,
    keptGpuWeightsMb,
    fitsVram,
    source,
  }
}

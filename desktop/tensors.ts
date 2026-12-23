// Measure stored spans between consecutive offsets. This includes alignment
// padding and works even for mixed and newly introduced quantization types.
export type TensorLayout = {
  count: number
  bytes: number
  experts: number
  layers: number[]
  routed: number[]
  groups: Record<string, number>
  types: Record<string, number>
}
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
                : 'other'
    out.groups[group] = (out.groups[group] ?? 0) + span
    out.types[type] = (out.types[type] ?? 0) + span
    if (routed) out.experts += span
    if (layer >= 0 && layer < 8192) {
      out.layers[layer] = (out.layers[layer] ?? 0) + span
      if (routed) out.routed[layer] = (out.routed[layer] ?? 0) + span
    }
  }
  return out
}

export function spilledBytes(layout: TensorLayout, layers: number) {
  return layout.routed.slice(0, layers).reduce((a, b) => a + b, 0)
}

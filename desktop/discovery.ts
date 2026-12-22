import { createHash } from 'node:crypto'
import { open, readdir, realpath, stat } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, join } from 'node:path'
import {
  catalog,
  estimateLoadMemory,
  isMmprojFile,
  quantFit,
  recommendQuant,
  resolveOptimizationPreset,
  type MemoryRisk,
  type OptimizationMode,
  type QuantFit,
} from './catalog.js'
import { inspectGGUF, parseSplitFileName } from './gguf.js'

export type LocalModelSource = 'locode' | 'ollama' | 'lmstudio' | 'huggingface' | 'custom'

export type DiscoveredModel = {
  path: string
  fileName: string
  source: LocalModelSource
  fileSize: number
  totalSize: number
  isSplit: boolean
  splitCount?: number
  missingShards: string[]
  architecture?: string
  name?: string
  blockCount?: number
  contextLength?: number
  expertCount?: number
  fingerprint: string
  isDuplicateOf?: string
  catalogMatch?: { modelId: string; modelName: string; quantId: string }
  fit?: QuantFit
  recommendedContext?: number
}

export type OllamaModelHint = {
  name: string
  tag: string
  manifestPath: string
}

export type SkippedModelEntry = {
  path: string
  reason: string
}

export type DuplicateModelGroup = {
  fingerprint: string
  totalSize: number
  paths: string[]
}

export type DiscoveryHardware = {
  totalRamMb: number
  availableRamMb: number
  totalVramMb: number
  freeVramMb: number
  isUnifiedMemory?: boolean
}

export type DiscoveryResult = {
  models: DiscoveredModel[]
  duplicates: DuplicateModelGroup[]
  ollamaHints: OllamaModelHint[]
  skipped: SkippedModelEntry[]
  scannedDirs: string[]
  truncated: boolean
}

export type DiscoveryScanOptions = {
  customDirs?: string[]
  includeDefaultDirs?: boolean
  locodeModelsDir?: string
  maxDepth?: number
  maxScannedEntries?: number
  maxFiles?: number
  computeFullHash?: boolean
  hardware?: DiscoveryHardware
}

export type CatalogRecommendation = {
  modelId: string
  name: string
  publisher: string
  tag?: string
  quantId: string
  quantLabel: string
  sizeBytes: number
  fit: QuantFit
  recommendedContext: number
  risk: MemoryRisk
  headroomMb: number
  predictedTps: number
  offload: 'gpu' | 'partial' | 'cpu'
  supportsToolCalling: boolean
  score: number
  reason: string
}

type SearchRoot = { dir: string; source: LocalModelSource }

const SAMPLE_BYTES = 64 * 1024

export function defaultModelSearchDirs(
  home = homedir(),
  locodeModelsDir?: string,
): SearchRoot[] {
  const roots: SearchRoot[] = []
  if (locodeModelsDir) roots.push({ dir: locodeModelsDir, source: 'locode' })
  roots.push(
    { dir: join(home, '.lmstudio', 'models'), source: 'lmstudio' },
    { dir: join(home, '.cache', 'huggingface', 'hub'), source: 'huggingface' },
  )
  return roots
}

export async function fastFileFingerprint(
  filePath: string,
  fileSize: number,
  fullHash = false,
): Promise<string> {
  const handle = await open(filePath, 'r')
  try {
    const hash = createHash('sha256')
    hash.update(String(fileSize))
    if (fullHash || fileSize <= SAMPLE_BYTES * 3) {
      const chunk = Buffer.allocUnsafe(Math.min(SAMPLE_BYTES, Math.max(1, fileSize)))
      let pos = 0
      while (pos < fileSize) {
        const { bytesRead } = await handle.read(chunk, 0, Math.min(chunk.length, fileSize - pos), pos)
        if (bytesRead <= 0) break
        hash.update(chunk.subarray(0, bytesRead))
        pos += bytesRead
      }
    } else {
      const buf = Buffer.allocUnsafe(SAMPLE_BYTES)
      const offsets = [0, Math.floor((fileSize - SAMPLE_BYTES) / 2), Math.max(0, fileSize - SAMPLE_BYTES)]
      for (const offset of offsets) {
        const { bytesRead } = await handle.read(buf, 0, SAMPLE_BYTES, offset)
        if (bytesRead > 0) hash.update(buf.subarray(0, bytesRead))
      }
    }
    return hash.digest('hex').slice(0, 32)
  } finally {
    await handle.close()
  }
}

async function scanOllamaManifestHints(
  home: string,
  maxHints = 50,
): Promise<OllamaModelHint[]> {
  const base = join(home, '.ollama', 'models', 'manifests', 'registry.ollama.ai', 'library')
  const hints: OllamaModelHint[] = []
  const libs = await readdir(base, { withFileTypes: true }).catch(() => [])
  for (const lib of libs) {
    if (!lib.isDirectory()) continue
    const libDir = join(base, lib.name)
    const tags = await readdir(libDir, { withFileTypes: true }).catch(() => [])
    for (const tag of tags) {
      if (!tag.isFile()) continue
      hints.push({
        name: lib.name,
        tag: tag.name,
        manifestPath: join(libDir, tag.name),
      })
      if (hints.length >= maxHints) return hints
    }
  }
  return hints
}

function matchCatalogByFileName(fileName: string, totalSize: number) {
  const lower = fileName.toLowerCase()
  for (const m of catalog) {
    for (const q of m.quants) {
      const expected = basename(q.parts[0].file).toLowerCase()
      if (expected === lower && (q.size === totalSize || q.parts[0].size === totalSize)) {
        return { modelId: m.id, modelName: m.name, quantId: q.id }
      }
    }
  }
  return undefined
}

function recommendContextForHardware(totalSize: number, hw?: DiscoveryHardware): number {
  if (!hw) return 8192
  const sizeMb = totalSize / 1048576
  const effectiveVram = hw.isUnifiedMemory ? 0 : hw.freeVramMb || hw.totalVramMb
  if (effectiveVram > 0 && sizeMb <= effectiveVram * 0.55) return 32768
  if (effectiveVram > 0 && sizeMb <= effectiveVram * 0.72) return 16384
  if (effectiveVram > 0 && sizeMb <= effectiveVram * 0.9) return 8192
  if (hw.availableRamMb >= sizeMb + 6144) return 8192
  return 4096
}

export async function discoverLocalModels(
  options: DiscoveryScanOptions = {},
): Promise<DiscoveryResult> {
  const maxDepth = options.maxDepth ?? 6
  const maxScannedEntries = options.maxScannedEntries ?? 10000
  const maxFiles = options.maxFiles ?? 200
  const includeDefaults = options.includeDefaultDirs ?? true
  const roots: SearchRoot[] = []
  const seenRootPaths = new Set<string>()

  const addRoot = (dir: string, source: LocalModelSource) => {
    const key = dir.toLowerCase()
    if (!dir || seenRootPaths.has(key)) return
    seenRootPaths.add(key)
    roots.push({ dir, source })
  }

  if (includeDefaults) {
    for (const r of defaultModelSearchDirs(homedir(), options.locodeModelsDir)) {
      addRoot(r.dir, r.source)
    }
  }
  for (const dir of options.customDirs ?? []) {
    addRoot(dir, 'custom')
  }

  const visitedRealDirs = new Set<string>()
  const seenRealFiles = new Set<string>()
  const models: DiscoveredModel[] = []
  const skipped: SkippedModelEntry[] = []
  const scannedDirs: string[] = []
  let scannedEntries = 0
  let truncated = false

  async function walk(dir: string, source: LocalModelSource, depth: number): Promise<void> {
    if (depth > maxDepth || truncated) return
    const info = await stat(dir).catch(() => null)
    if (!info?.isDirectory()) return
    const real = await realpath(dir).catch(() => null)
    if (!real) return
    const realKey = process.platform === 'win32' ? real.toLowerCase() : real
    if (visitedRealDirs.has(realKey)) return
    visitedRealDirs.add(realKey)
    scannedDirs.push(dir)

    const entries = await readdir(dir, { withFileTypes: true }).catch(() => [])
    for (const entry of entries) {
      if (truncated) return
      scannedEntries++
      if (scannedEntries > maxScannedEntries || models.length >= maxFiles) {
        truncated = true
        return
      }
      const full = join(dir, entry.name)
      if (entry.isDirectory()) {
        if (entry.name === 'node_modules' || entry.name === '.git') continue
        await walk(full, source, depth + 1)
        continue
      }
      if (entry.isSymbolicLink()) {
        const targetInfo = await stat(full).catch(() => null)
        if (!targetInfo) continue
        if (targetInfo.isDirectory()) {
          await walk(full, source, depth + 1)
          continue
        }
        if (!targetInfo.isFile()) continue
      } else if (!entry.isFile()) {
        continue
      }

      if (!/\.gguf$/i.test(entry.name)) continue
      if (isMmprojFile(entry.name)) {
        skipped.push({ path: full, reason: 'Vision projector (mmproj)' })
        continue
      }
      const splitName = parseSplitFileName(full)
      if (splitName && splitName.index > 1) {
        skipped.push({ path: full, reason: `Secondary split shard (${splitName.index}/${splitName.count})` })
        continue
      }
      const realFile = await realpath(full).catch(() => full)
      const realFileKey = process.platform === 'win32' ? realFile.toLowerCase() : realFile
      if (seenRealFiles.has(realFileKey)) continue
      seenRealFiles.add(realFileKey)

      try {
        const gguf = await inspectGGUF(full, { checkShards: true })
        if (gguf.arch.isMmproj) {
          skipped.push({ path: full, reason: 'Vision projector metadata (clip)' })
          continue
        }
        const totalSize = gguf.split?.totalShardSize ?? gguf.fileSize
        const fingerprint = await fastFileFingerprint(full, gguf.fileSize, options.computeFullHash)
        const catalogMatch = matchCatalogByFileName(entry.name, totalSize)
        const fit = options.hardware
          ? quantFit(totalSize, options.hardware.totalRamMb, options.hardware.isUnifiedMemory ? 0 : options.hardware.totalVramMb)
          : undefined
        models.push({
          path: full,
          fileName: entry.name,
          source,
          fileSize: gguf.fileSize,
          totalSize,
          isSplit: Boolean(gguf.split && gguf.split.count > 1),
          splitCount: gguf.split?.count,
          missingShards: gguf.split?.missingShards ?? [],
          architecture: gguf.arch.architecture,
          name: gguf.arch.name,
          blockCount: gguf.arch.blockCount,
          contextLength: gguf.arch.contextLength,
          expertCount: gguf.arch.expertCount,
          fingerprint,
          catalogMatch,
          fit,
          recommendedContext: recommendContextForHardware(totalSize, options.hardware),
        })
      } catch (err) {
        skipped.push({
          path: full,
          reason: err instanceof Error ? err.message : 'Invalid GGUF header',
        })
      }
    }
  }

  for (const root of roots) {
    await walk(root.dir, root.source, 0)
  }

  // Deduplicate by (totalSize, fingerprint).
  const byKey = new Map<string, DiscoveredModel[]>()
  for (const model of models) {
    const key = `${model.totalSize}:${model.fingerprint}`
    const group = byKey.get(key) ?? []
    group.push(model)
    byKey.set(key, group)
  }
  const duplicates: DuplicateModelGroup[] = []
  for (const group of byKey.values()) {
    if (group.length > 1) {
      const primary = group[0]
      for (let i = 1; i < group.length; i++) {
        group[i].isDuplicateOf = primary.path
      }
      duplicates.push({
        fingerprint: primary.fingerprint,
        totalSize: primary.totalSize,
        paths: group.map((m) => m.path),
      })
    }
  }

  const ollamaHints = includeDefaults ? await scanOllamaManifestHints(homedir()) : []

  return { models, duplicates, ollamaHints, skipped, scannedDirs, truncated }
}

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

export function recommendCatalogModels(
  hardware: DiscoveryHardware,
  options: { mode?: OptimizationMode; limit?: number } = {},
): CatalogRecommendation[] {
  const mode = options.mode ?? 'balanced'
  const preset = resolveOptimizationPreset(mode)
  const effectiveTotalVram = hardware.isUnifiedMemory ? 0 : Math.max(0, hardware.totalVramMb)
  const effectiveFreeVram = hardware.isUnifiedMemory ? 0 : Math.max(0, hardware.freeVramMb || effectiveTotalVram)

  const recs: CatalogRecommendation[] = catalog.map((m) => {
    const quantId = recommendQuant(m, hardware.totalRamMb, effectiveTotalVram)
    const quant = m.quants.find((q) => q.id === quantId) || m.quants[0]
    const fit = quantFit(quant.size, hardware.totalRamMb, effectiveTotalVram)
    const ctxCandidates = [32768, 16384, 8192, 4096].filter((c) => c <= preset.maxAutoContext)
    let chosenCtx = ctxCandidates[ctxCandidates.length - 1] ?? 4096
    let chosenEst = estimateLoadMemory({
      modelSizeBytes: quant.size,
      contextSize: chosenCtx,
      cacheTypeK: preset.preferQuantizedKv ? preset.defaultKv : effectiveFreeVram <= 8192 ? 'q8_0' : undefined,
      cacheTypeV: preset.preferQuantizedKv ? preset.defaultKv : effectiveFreeVram <= 8192 ? 'q8_0' : undefined,
      hardware: {
        totalRamMb: hardware.totalRamMb,
        availableRamMb: hardware.availableRamMb,
        totalVramMb: effectiveTotalVram,
        freeVramMb: effectiveFreeVram,
        isUnifiedMemory: hardware.isUnifiedMemory,
      },
      optimizationMode: mode,
    })

    for (const ctx of ctxCandidates) {
      const est = estimateLoadMemory({
        modelSizeBytes: quant.size,
        contextSize: ctx,
        cacheTypeK: preset.preferQuantizedKv ? preset.defaultKv : effectiveFreeVram <= 8192 && ctx >= 16384 ? 'q8_0' : undefined,
        cacheTypeV: preset.preferQuantizedKv ? preset.defaultKv : effectiveFreeVram <= 8192 && ctx >= 16384 ? 'q8_0' : undefined,
        hardware: {
          totalRamMb: hardware.totalRamMb,
          availableRamMb: hardware.availableRamMb,
          totalVramMb: effectiveTotalVram,
          freeVramMb: effectiveFreeVram,
          isUnifiedMemory: hardware.isUnifiedMemory,
        },
        optimizationMode: mode,
      })
      if (est.risk === 'comfortable' || est.risk === 'tight') {
        chosenCtx = ctx
        chosenEst = est
        break
      }
    }

    const offload: 'gpu' | 'partial' | 'cpu' =
      effectiveTotalVram > 0 && chosenEst.fitsGpu
        ? 'gpu'
        : effectiveTotalVram > 0 && chosenEst.recommendedGpuLayers > 0
          ? 'partial'
          : 'cpu'
    const isMoe = Boolean(m.tag?.toLowerCase().includes('moe') || /a\d+b/i.test(m.name))
    const predictedTps = estimateTokensPerSecond(quant.size, offload, isMoe)
    const headroomMb =
      offload === 'gpu'
        ? Math.max(0, effectiveFreeVram - chosenEst.gpuRequiredMb)
        : Math.max(0, hardware.availableRamMb - chosenEst.cpuRequiredMb)

    const fitWeight = fit === 'gpu' ? 100 : fit === 'tight' ? 75 : fit === 'ram' ? 50 : 10
    const riskWeight =
      chosenEst.risk === 'comfortable' ? 30 : chosenEst.risk === 'tight' ? 15 : chosenEst.risk === 'high' ? 0 : -40
    const speedWeight = Math.min(25, predictedTps * 0.6)
    const capabilityBonus = Math.min(20, Math.sqrt(quant.size / 1073741824) * 5)
    const score = Math.round(fitWeight + riskWeight + speedWeight + capabilityBonus)

    const ctxLabel = `${Math.round(chosenCtx / 1024)}K ctx`
    const reason =
      offload === 'gpu'
        ? `Fits in ${formatGb(effectiveTotalVram)} VRAM with ${formatGb(headroomMb)} headroom at ${quant.label} / ${ctxLabel} (~${predictedTps} tok/s est.)`
        : offload === 'partial'
          ? `Partial GPU offload (${chosenEst.recommendedGpuLayers}/${chosenEst.totalLayers} layers) with ${formatGb(headroomMb)} RAM headroom at ${quant.label} / ${ctxLabel} (~${predictedTps} tok/s est.)`
          : `Runs on system RAM with ${formatGb(headroomMb)} headroom at ${quant.label} / ${ctxLabel} (~${predictedTps} tok/s est.)`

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

  recs.sort((a, b) => b.score - a.score)
  return options.limit ? recs.slice(0, options.limit) : recs
}

import { evaluateFit } from './recommendations.js'
export { recommendCatalogModels } from './recommendations.js'
import { createHash } from 'node:crypto'
import { open, readdir, realpath, stat } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, join } from 'node:path'
import {
  catalog,
  isMmprojFile,
  type MemoryRisk,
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
      if (/[-_.]ngram[-_.]/i.test(entry.name)) {
        skipped.push({ path: full, reason: 'Auxiliary n-gram embedding table' })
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
        const candidate=options.hardware?evaluateFit(totalSize,options.hardware,gguf.arch):undefined
        const fit=candidate?.fit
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
          recommendedContext: candidate?.context??8192,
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

import { lstat, readdir, realpath } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { validateGGUFHeader } from './gguf.js'

export type PleTableMatch = {
  path: string
  sizeBytes: number
}

type CandidateMatch = PleTableMatch & {
  matchRank: 0 | 1 // 0 = exact model stem match, 1 = quant-stripped stem match
  locationRank: 0 | 1 // 0 = sibling directory, 1 = engram/ subdirectory
  name: string
}

const STANDALONE_PLE_PATTERN = /^(.+)-engram-(.+)\.gguf$/i
const SPLIT_SHARD_SUFFIX_PATTERN = /-\d{2,}-of-\d{2,}$/i
const QUANT_SUFFIX_PATTERN =
  /[-_.](?:UD[-_])?(?:IQ[1-4]_(?:XXS|XS|S|M|L|NL)|Q[2-8]_(?:0|1|K(?:_(?:S|M|L|XL|XXL))?)|B?F(?:16|32)|F8_E(?:4M3|5M2)|MXFP[48]|NVFP4)$/i
const TEMP_OR_PART_SEGMENT_PATTERN =
  /(?:^|\.)(?:part|tmp|temp|partial|download|incomplete|crdownload)(?:$|\.)/i

function normalizeForCompare(value: string): string {
  return process.platform === 'win32' ? value.toLowerCase() : value
}

function isSafeEntryName(name: string): boolean {
  return (
    name.length > 0 &&
    name !== '.' &&
    name !== '..' &&
    !name.includes('\0') &&
    !name.includes('/') &&
    !name.includes('\\')
  )
}

function isTempOrPartialName(name: string): boolean {
  return name.startsWith('.') || TEMP_OR_PART_SEGMENT_PATTERN.test(name)
}

function parseStandalonePlePrefix(filename: string): string | undefined {
  if (!isSafeEntryName(filename) || isTempOrPartialName(filename)) return undefined
  const match = STANDALONE_PLE_PATTERN.exec(filename)
  if (!match) return undefined
  const prefix = match[1]?.trim()
  const rest = match[2]?.trim()
  if (!prefix || !rest || prefix.startsWith('-')) return undefined
  return prefix
}

function normalizeModelStems(
  filename: string,
): { exactStem: string; baseStem: string } | undefined {
  if (!/\.gguf$/i.test(filename)) return undefined
  const exactStem = filename
    .replace(/\.gguf$/i, '')
    .replace(SPLIT_SHARD_SUFFIX_PATTERN, '')
    .toLowerCase()
  if (!exactStem) return undefined
  const stripped = exactStem.replace(QUANT_SUFFIX_PATTERN, '')
  const baseStem = stripped || exactStem
  return { exactStem, baseStem }
}

function isInsideDir(parentReal: string, childReal: string): boolean {
  const rel = relative(parentReal, childReal)
  if (!rel || isAbsolute(rel) || rel === '..') return false
  if (rel.startsWith(`..${sep}`) || rel.startsWith('../') || rel.startsWith('..\\')) return false
  return true
}

function isSamePath(a: string, b: string): boolean {
  return normalizeForCompare(resolve(a)) === normalizeForCompare(resolve(b))
}

async function scanDirectory(
  searchDir: string,
  realModelDir: string,
  realModelPath: string | undefined,
  stems: { exactStem: string; baseStem: string },
  locationRank: 0 | 1,
): Promise<CandidateMatch[]> {
  const entries = await readdir(searchDir).catch(() => [])
  const matches: CandidateMatch[] = []

  for (const entry of entries) {
    const prefix = parseStandalonePlePrefix(entry)
    if (!prefix) continue
    const prefixLower = prefix.toLowerCase()
    let matchRank: 0 | 1 | undefined
    if (prefixLower === stems.exactStem) {
      matchRank = 0
    } else if (prefixLower === stems.baseStem) {
      matchRank = 1
    } else {
      continue
    }

    const candidatePath = resolve(join(searchDir, entry))
    const entryStat = await lstat(candidatePath).catch(() => null)
    if (!entryStat || entryStat.isSymbolicLink() || !entryStat.isFile() || entryStat.size <= 0) {
      continue
    }

    const candidateReal = await realpath(candidatePath).catch(() => null)
    if (!candidateReal || !isInsideDir(realModelDir, candidateReal)) {
      continue
    }
    if (realModelPath && isSamePath(realModelPath, candidateReal)) {
      continue
    }

    try {
      await validateGGUFHeader(candidateReal)
    } catch {
      continue
    }

    matches.push({
      path: candidatePath,
      sizeBytes: entryStat.size,
      matchRank,
      locationRank,
      name: entry,
    })
  }

  return matches
}

/**
 * Searches next to `modelPath` and inside a direct non-symlink `engram/` subdirectory
 * for a matching standalone `*-engram-*.gguf` PLE table.
 */
export async function findStandalonePleTable(
  modelPath: string,
): Promise<PleTableMatch | undefined> {
  if (typeof modelPath !== 'string' || !modelPath.trim() || modelPath.includes('\0')) {
    return undefined
  }
  const modelName = basename(modelPath)
  const stems = normalizeModelStems(modelName)
  if (!stems) return undefined

  const modelDir = resolve(dirname(modelPath))
  const realModelDir = await realpath(modelDir).catch(() => null)
  if (!realModelDir) return undefined

  const realModelPath = await realpath(resolve(modelPath)).catch(() => undefined)
  const candidates: CandidateMatch[] = []

  candidates.push(...(await scanDirectory(modelDir, realModelDir, realModelPath, stems, 0)))

  const engramDir = resolve(join(modelDir, 'engram'))
  const engramStat = await lstat(engramDir).catch(() => null)
  if (engramStat && !engramStat.isSymbolicLink() && engramStat.isDirectory()) {
    const engramReal = await realpath(engramDir).catch(() => null)
    if (
      engramReal &&
      isInsideDir(realModelDir, engramReal) &&
      isSamePath(join(realModelDir, 'engram'), engramReal)
    ) {
      candidates.push(...(await scanDirectory(engramDir, realModelDir, realModelPath, stems, 1)))
    }
  }

  if (candidates.length === 0) return undefined
  candidates.sort((a, b) => {
    if (a.matchRank !== b.matchRank) return a.matchRank - b.matchRank
    if (a.locationRank !== b.locationRank) return a.locationRank - b.locationRank
    return a.name < b.name ? -1 : a.name > b.name ? 1 : 0
  })

  const best = candidates[0]
  return { path: best.path, sizeBytes: best.sizeBytes }
}

/**
 * Checks whether `llama-server --help` advertises the `--ple` flag.
 */
export function supportsPleFlag(helpText: string): boolean {
  if (typeof helpText !== 'string' || !helpText) return false
  return /(?:^|[\s,\[|(])--ple(?=[\s,\]|)=]|$)/m.test(helpText)
}

/**
 * Returns true if the user already passed `--ple` or `--ple=...` before `--`.
 */
export function hasExplicitPleFlag(extraArgs?: string[]): boolean {
  if (!extraArgs || extraArgs.length === 0) return false
  for (const arg of extraArgs) {
    if (arg === '--') break
    if (arg === '--ple' || arg.startsWith('--ple=')) return true
  }
  return false
}

/**
 * Emits `['--ple', plePath]` only when supported, non-empty/safe, and not already set.
 */
export function buildPleArgs(
  plePath: string | undefined,
  extraArgs?: string[],
  supported = true,
): string[] {
  if (!supported) return []
  if (typeof plePath !== 'string' || !plePath.trim() || plePath.includes('\0')) return []
  if (plePath.trim().startsWith('-')) return []
  if (hasExplicitPleFlag(extraArgs)) return []
  return ['--ple', plePath]
}

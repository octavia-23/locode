import { createHash, randomUUID } from 'node:crypto'
import { execFile } from 'node:child_process'
import {
  lstat,
  mkdir,
  readFile,
  readdir,
  realpath,
  rename,
  rm,
  stat,
  unlink,
  writeFile,
} from 'node:fs/promises'
import type { Stats } from 'node:fs'
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import ignoreFactory, { type Ignore } from 'ignore'
import { resolveSafePath } from '../src/tools/security.js'
import { isSensitiveFile } from '../src/utils/secret-redactor.js'

const MAX_TEXT_BYTES = 2_000_000
const MAX_IMAGE_BYTES = 8 * 1024 * 1024
const HARD_MAX_IMAGE_BYTES = 12 * 1024 * 1024
const MAX_GITIGNORE_BYTES = 512 * 1024
const MAX_SEARCH_FILE_BYTES = 1_000_000
const DEFAULT_MAX_SEARCH_RESULTS = 500
const DEFAULT_MAX_SEARCH_FILES = 2_000

const DEFAULT_IGNORED_DIRS = new Set([
  '.git',
  '.locode',
  'node_modules',
  '.venv',
  '__pycache__',
  'target',
  'dist',
  '.next',
])

const IMAGE_MIMES: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.ico': 'image/x-icon',
  '.avif': 'image/avif',
}

const WINDOWS_RESERVED_NAME = /^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?$/i

export class WorkspaceConflictError extends Error {
  readonly code = 'CONFLICT'
  readonly path: string
  readonly currentMtimeMs?: number
  readonly currentHash?: string

  constructor(
    message: string,
    path: string,
    details?: { currentMtimeMs?: number; currentHash?: string },
  ) {
    super(message)
    this.name = 'WorkspaceConflictError'
    this.path = path
    this.currentMtimeMs = details?.currentMtimeMs
    this.currentHash = details?.currentHash
  }
}

export type WorkspaceEntry = {
  name: string
  path: string
  dir: boolean
  ignored?: boolean
  size?: number
  mtimeMs?: number
}

export type ListFilesOptions = {
  includeIgnored?: boolean
  maxEntries?: number
  maxScanned?: number
}

export type FileInspection = {
  path: string
  name: string
  kind: 'text' | 'image' | 'binary' | 'large'
  size: number
  mtimeMs: number
  hash?: string
  sensitive: boolean
  mime?: string
  warning?: string
}

export type ImagePreview = {
  name: string
  path: string
  mime: string
  size: number
  mtimeMs: number
  width?: number
  height?: number
  url: string
  sensitive: boolean
}

export type SaveFileOptions = {
  expectedMtimeMs?: number
  expectedHash?: string
  createIfMissing?: boolean
}

export type SaveFileResult = {
  path: string
  size: number
  mtimeMs: number
  hash: string
  created: boolean
}

export type SearchOptions = {
  regex?: boolean
  caseSensitive?: boolean
  wholeWord?: boolean
  includeIgnored?: boolean
  maxResults?: number
  maxFiles?: number
  maxFileBytes?: number
  maxMatchesPerFile?: number
  skipSensitive?: boolean
}

export type SearchMatch = {
  path: string
  line: number
  column: number
  length: number
  lineText: string
  matchText: string
}

export type SearchResult = {
  matches: SearchMatch[]
  fileCount: number
  scannedFiles: number
  totalMatches: number
  truncated: boolean
  errors?: { path: string; error: string }[]
}

export type ReplaceFilePreview = {
  path: string
  replacements: number
  beforeHash: string
  beforeMtimeMs: number
  afterSize: number
  sensitive: boolean
  sample: { line: number; before: string; after: string }[]
}

export type ReplaceResult = {
  applied: boolean
  files: ReplaceFilePreview[]
  totalReplacements: number
  truncated: boolean
  conflicts?: { path: string; reason: string }[]
}

export type Snapshot = {
  root: string
  name: string
  before: string | null
  after: string
  taskId?: string
  chatId?: string
  createdAt?: number
}

export type SnapshotRecord = Snapshot & { id: string; sizeBytes: number }

export function hashBytes(bytes: Buffer | Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex')
}

export function hashText(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

function normalizeRel(p: string): string {
  return p.replaceAll('\\', '/').replace(/^\.\//, '').replace(/\/+$/, '')
}

function isInsideLexical(target: string, base: string): boolean {
  const isWin = process.platform === 'win32'
  const t = isWin ? target.toLowerCase() : target
  const b = isWin ? base.toLowerCase() : base
  const prefix = b.endsWith(sep) ? b : b + sep
  return t === b || t.startsWith(prefix)
}

function validateRelativeSegments(rawPath: string, allowEmptyOrDot = false): string {
  if (typeof rawPath !== 'string') throw Error('Choose a project file.')
  if (rawPath.includes('\0') || rawPath.includes(':')) throw Error('Choose a project file.')
  if (isAbsolute(rawPath)) throw Error('Choose a project file.')
  const trimmed = rawPath.replaceAll('\\', '/')
  if (!trimmed || trimmed === '.') {
    if (allowEmptyOrDot) return '.'
    throw Error('Choose a project file.')
  }
  const segments = trimmed.split('/').filter((s) => s.length > 0 && s !== '.')
  if (!segments.length) {
    if (allowEmptyOrDot) return '.'
    throw Error('Choose a project file.')
  }
  for (const seg of segments) {
    if (seg === '..') throw Error('Path escapes the project workspace.')
    if (process.platform === 'win32' && WINDOWS_RESERVED_NAME.test(seg)) {
      throw Error(`Reserved filename is not allowed: ${seg}`)
    }
  }
  return segments.join('/')
}

function fileAt(root: string, path: string, allowRoot = false): string {
  if (!isAbsolute(root) || !path || isAbsolute(path) || path.includes(':') || path.includes('\0')) {
    throw Error('Choose a project file.')
  }
  if (!allowRoot) validateRelativeSegments(path, false)
  else if (path !== '.') validateRelativeSegments(path, true)
  return resolveSafePath(path, root)
}

async function resolveSafeTarget(
  root: string,
  relPath: string,
  options: { allowRoot?: boolean; forbidSymlink?: boolean; mustExist?: boolean } = {},
): Promise<{ rootReal: string; full: string; rel: string }> {
  if (!isAbsolute(root) || root.includes('\0')) throw Error('Open a valid project folder.')
  const rootInfo = await stat(root)
  if (!rootInfo.isDirectory()) throw Error('Open a valid project folder.')
  const rootReal = await realpath(root)
  const rel = validateRelativeSegments(relPath, options.allowRoot === true)
  const full = resolveSafePath(rel, rootReal)
  if (!isInsideLexical(full, rootReal)) {
    throw Error('Path escapes the project workspace.')
  }
  if (!options.allowRoot && rootsMatch(full, rootReal)) {
    throw Error('Operation cannot target the project root.')
  }
  try {
    const info = await lstat(full)
    if (info.isSymbolicLink() && options.forbidSymlink) {
      throw Error('Symbolic links are not allowed for this operation.')
    }
    if (!info.isSymbolicLink()) {
      const targetReal = await realpath(full)
      if (!isInsideLexical(targetReal, rootReal)) {
        throw Error('Path resolves outside the project workspace.')
      }
    }
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'ENOENT') {
      if (options.mustExist) throw err
      // Verify deepest existing ancestor is inside rootReal and not an escaping symlink
      let cursor = dirname(full)
      while (cursor !== dirname(cursor)) {
        try {
          const aInfo = await lstat(cursor)
          if (aInfo.isSymbolicLink() && options.forbidSymlink) {
            throw Error('Parent directory is a symbolic link.')
          }
          const aReal = await realpath(cursor)
          if (!isInsideLexical(aReal, rootReal)) {
            throw Error('Path resolves outside the project workspace.')
          }
          break
        } catch (aErr) {
          if ((aErr as NodeJS.ErrnoException).code !== 'ENOENT') throw aErr
        }
        if (rootsMatch(cursor, rootReal)) break
        cursor = dirname(cursor)
      }
    } else {
      throw err
    }
  }
  return { rootReal, full, rel }
}

async function createIgnoreMatcher(rootReal: string): Promise<Ignore> {
  const ig = ignoreFactory()
  const gitignorePath = join(rootReal, '.gitignore')
  try {
    const info = await lstat(gitignorePath)
    if (info.isFile() && !info.isSymbolicLink() && info.size <= MAX_GITIGNORE_BYTES) {
      const content = await readFile(gitignorePath, 'utf8')
      ig.add(content)
    }
  } catch {
    // No root .gitignore or unreadable
  }
  return ig
}

async function loadNestedGitignore(ig: Ignore, rootReal: string, relDir: string): Promise<void> {
  if (!relDir || relDir === '.') return
  const nestedPath = join(rootReal, relDir, '.gitignore')
  try {
    const info = await lstat(nestedPath)
    if (info.isFile() && !info.isSymbolicLink() && info.size <= MAX_GITIGNORE_BYTES) {
      const content = await readFile(nestedPath, 'utf8')
      const prefix = normalizeRel(relDir)
      const scoped = content
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter((line) => line && !line.startsWith('#'))
        .map((line) => {
          const neg = line.startsWith('!')
          const body = neg ? line.slice(1) : line
          const anchored = body.startsWith('/') ? body.slice(1) : `**/${body}`
          return `${neg ? '!' : ''}${prefix}/${anchored}`
        })
      if (scoped.length) ig.add(scoped)
    }
  } catch {
    // No nested .gitignore
  }
}

function isIgnoredByMatcher(ig: Ignore, relPath: string, isDir: boolean): boolean {
  const normalized = normalizeRel(relPath)
  if (!normalized || normalized === '.') return false
  return ig.ignores(isDir ? `${normalized}/` : normalized)
}

function isBinaryBuffer(bytes: Buffer | Uint8Array): boolean {
  const sampleLen = Math.min(bytes.length, 8192)
  for (let i = 0; i < sampleLen; i++) {
    if (bytes[i] === 0) return true
  }
  return false
}

function detectEol(text: string): '\r\n' | '\n' {
  return text.includes('\r\n') ? '\r\n' : '\n'
}

function parseImageDimensions(
  bytes: Buffer,
  mime: string,
): { width?: number; height?: number } {
  try {
    if (mime === 'image/png' && bytes.length >= 24) {
      const width = bytes.readUInt32BE(16)
      const height = bytes.readUInt32BE(20)
      if (width > 0 && height > 0) return { width, height }
    }
    if (mime === 'image/gif' && bytes.length >= 10) {
      const width = bytes.readUInt16LE(6)
      const height = bytes.readUInt16LE(8)
      if (width > 0 && height > 0) return { width, height }
    }
    if (mime === 'image/bmp' && bytes.length >= 26) {
      const width = Math.abs(bytes.readInt32LE(18))
      const height = Math.abs(bytes.readInt32LE(22))
      if (width > 0 && height > 0) return { width, height }
    }
    if (mime === 'image/jpeg' && bytes.length >= 4) {
      let offset = 2
      while (offset + 9 < bytes.length) {
        if (bytes[offset] !== 0xff) break
        const marker = bytes[offset + 1]
        if (marker === 0xc0 || marker === 0xc1 || marker === 0xc2) {
          const height = bytes.readUInt16BE(offset + 5)
          const width = bytes.readUInt16BE(offset + 7)
          if (width > 0 && height > 0) return { width, height }
          break
        }
        const segLen = bytes.readUInt16BE(offset + 2)
        if (segLen < 2) break
        offset += 2 + segLen
      }
    }
    if (mime === 'image/webp' && bytes.length >= 30) {
      const chunk = bytes.toString('ascii', 12, 16)
      if (chunk === 'VP8X') {
        const width = 1 + bytes.readUIntLE(24, 3)
        const height = 1 + bytes.readUIntLE(27, 3)
        return { width, height }
      }
      if (chunk === 'VP8 ' && bytes.length >= 30) {
        const width = bytes.readUInt16LE(26) & 0x3fff
        const height = bytes.readUInt16LE(28) & 0x3fff
        if (width > 0 && height > 0) return { width, height }
      }
      if (chunk === 'VP8L' && bytes.length >= 25) {
        const bits = bytes.readUInt32LE(21)
        const width = (bits & 0x3fff) + 1
        const height = ((bits >> 14) & 0x3fff) + 1
        return { width, height }
      }
    }
  } catch {
    // Ignore malformed image headers
  }
  return {}
}

export async function listFiles(
  root: string,
  folder: string,
  query = '',
  options: ListFilesOptions = {},
): Promise<{ entries: WorkspaceEntry[]; limited: boolean }> {
  const includeIgnored = options.includeIgnored === true
  const maxEntries = Math.max(1, Math.min(options.maxEntries ?? 500, 5000))
  const maxScanned = Math.max(1, Math.min(options.maxScanned ?? 500, 5000))

  const startFolder = folder || '.'
  // Reject traversal on the starting folder before scanning
  const { rootReal } = await resolveSafeTarget(root, startFolder, {
    allowRoot: true,
    forbidSymlink: true,
    mustExist: true,
  })

  const ig = includeIgnored ? undefined : await createIgnoreMatcher(rootReal)
  const results: WorkspaceEntry[] = []
  const pending = [startFolder]
  let scanned = 0
  const needle = query.trim().toLowerCase()

  while (pending.length && scanned < maxScanned && results.length < maxEntries) {
    const at = pending.shift()!
    const atFull = fileAt(rootReal, at, true)
    const entries = await readdir(atFull, { withFileTypes: true }).catch((error) => {
      if (!scanned) throw error
      return []
    })
    if (ig && at !== '.') {
      await loadNestedGitignore(ig, rootReal, at)
    }
    scanned++
    for (const e of entries) {
      if (e.isSymbolicLink() || !(e.isDirectory() || e.isFile()) || e.name === '.git') continue
      const path = normalizeRel(join(at, e.name))
      const isDir = e.isDirectory()
      const isDefaultIgnored = DEFAULT_IGNORED_DIRS.has(e.name)
      const isGitIgnored = ig ? isIgnoredByMatcher(ig, path, isDir) : false
      const isIgnored = isDefaultIgnored || isGitIgnored

      if (!includeIgnored && isGitIgnored) continue

      if (needle && isDir) {
        if (includeIgnored || (!isDefaultIgnored && !isGitIgnored)) {
          pending.push(path)
        }
      }
      if (!needle || path.toLowerCase().includes(needle)) {
        results.push({
          name: e.name,
          path,
          dir: isDir,
          ...(isIgnored ? { ignored: true } : {}),
        })
      }
      if (needle && results.length >= maxEntries) break
    }
  }
  return {
    entries: results.sort(
      (a, b) =>
        Number(b.dir) - Number(a.dir) || a.path.localeCompare(b.path, undefined, { numeric: true }),
    ),
    limited: !!pending.length || (!!needle && results.length >= maxEntries),
  }
}

export async function inspectFile(root: string, path: string): Promise<FileInspection> {
  const { full, rel } = await resolveSafeTarget(root, path, {
    forbidSymlink: true,
    mustExist: true,
  })
  const info = await lstat(full)
  if (!info.isFile()) throw Error('Selected path is not a file.')
  const sensitive = isSensitiveFile(rel)
  const ext = extname(rel).toLowerCase()
  const mime = IMAGE_MIMES[ext]

  if (mime) {
    if (info.size > HARD_MAX_IMAGE_BYTES) {
      return {
        path: rel,
        name: basename(rel),
        kind: 'large',
        size: info.size,
        mtimeMs: info.mtimeMs,
        sensitive,
        mime,
        warning: `Image file is ${(info.size / (1024 * 1024)).toFixed(1)} MB (exceeds preview limit).`,
      }
    }
    return {
      path: rel,
      name: basename(rel),
      kind: 'image',
      size: info.size,
      mtimeMs: info.mtimeMs,
      sensitive,
      mime,
    }
  }

  if (info.size > MAX_TEXT_BYTES) {
    return {
      path: rel,
      name: basename(rel),
      kind: 'large',
      size: info.size,
      mtimeMs: info.mtimeMs,
      sensitive,
      warning: `File is ${(info.size / (1024 * 1024)).toFixed(1)} MB. Preview supports text files up to 2 MB.`,
    }
  }

  const bytes = await readFile(full)
  if (isBinaryBuffer(bytes)) {
    return {
      path: rel,
      name: basename(rel),
      kind: 'binary',
      size: info.size,
      mtimeMs: info.mtimeMs,
      hash: hashBytes(bytes),
      sensitive,
      warning: 'Binary file. Text preview unavailable.',
    }
  }

  try {
    new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return {
      path: rel,
      name: basename(rel),
      kind: 'binary',
      size: info.size,
      mtimeMs: info.mtimeMs,
      hash: hashBytes(bytes),
      sensitive,
      warning: 'File is not valid UTF-8 text.',
    }
  }

  return {
    path: rel,
    name: basename(rel),
    kind: 'text',
    size: info.size,
    mtimeMs: info.mtimeMs,
    hash: hashBytes(bytes),
    sensitive,
  }
}

export async function readCode(root: string, path: string) {
  const { full, rel } = await resolveSafeTarget(root, path, {
    forbidSymlink: true,
    mustExist: true,
  })
  const info = await lstat(full)
  if (!info.isFile() || info.size > MAX_TEXT_BYTES) {
    throw Error('Preview supports text files up to 2 MB.')
  }
  const bytes = await readFile(full)
  if (bytes.includes(0)) throw Error('Binary file. Text preview unavailable.')
  const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  return {
    text,
    size: info.size,
    sensitive: isSensitiveFile(rel),
    mtimeMs: info.mtimeMs,
    hash: hashBytes(bytes),
    lineCount: text.length === 0 ? 0 : text.split(/\r?\n/).length,
    eol: detectEol(text),
  }
}

export async function readImagePreview(
  root: string,
  path: string,
  options: { maxBytes?: number } = {},
): Promise<ImagePreview> {
  const maxBytes = Math.min(Math.max(1024, options.maxBytes ?? MAX_IMAGE_BYTES), HARD_MAX_IMAGE_BYTES)
  const { full, rel } = await resolveSafeTarget(root, path, {
    forbidSymlink: true,
    mustExist: true,
  })
  const mime = IMAGE_MIMES[extname(rel).toLowerCase()]
  if (!mime) throw Error('Unsupported image format.')
  const info = await lstat(full)
  if (!info.isFile()) throw Error('Image path is not a file.')
  if (info.size > maxBytes) {
    throw Error(`Image exceeds preview limit (${Math.round(maxBytes / (1024 * 1024))} MB).`)
  }
  const bytes = await readFile(full)
  const dims = parseImageDimensions(bytes, mime)
  return {
    name: basename(rel),
    path: rel,
    mime,
    size: info.size,
    mtimeMs: info.mtimeMs,
    ...dims,
    url: `data:${mime};base64,${bytes.toString('base64')}`,
    sensitive: isSensitiveFile(rel),
  }
}

const fileLocks = new Set<string>()

async function withFileLock<T>(key: string, fn: () => Promise<T>): Promise<T> {
  if (fileLocks.has(key)) throw Error('Another file operation is in progress.')
  fileLocks.add(key)
  try {
    return await fn()
  } finally {
    fileLocks.delete(key)
  }
}

async function writeAtomic(fullPath: string, content: Buffer, mode?: number): Promise<void> {
  const temp = `${fullPath}.locode-${randomUUID()}`
  try {
    await writeFile(temp, content, { flag: 'wx', ...(mode !== undefined ? { mode } : {}) })
    await rename(temp, fullPath)
  } finally {
    await rm(temp, { force: true }).catch(() => {})
  }
}

export async function saveFile(
  root: string,
  path: string,
  content: string,
  options: SaveFileOptions = {},
): Promise<SaveFileResult> {
  if (typeof content !== 'string') throw Error('File content must be a string.')
  const buf = Buffer.from(content, 'utf8')
  if (buf.length > MAX_TEXT_BYTES) {
    throw Error('Editor supports saving text files up to 2 MB.')
  }
  const { full, rel } = await resolveSafeTarget(root, path, { forbidSymlink: true })
  return withFileLock(full, async () => {
    let existingInfo: Stats | undefined
    try {
      existingInfo = await lstat(full)
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err
    }

    if (!existingInfo) {
      if (options.createIfMissing === false) {
        throw new WorkspaceConflictError('File was deleted externally.', rel)
      }
      if (options.expectedHash || options.expectedMtimeMs !== undefined) {
        throw new WorkspaceConflictError('File was deleted externally since you opened it.', rel)
      }
      await mkdir(dirname(full), { recursive: true })
      await writeFile(full, buf, { flag: 'wx' })
      const createdInfo = await lstat(full)
      return {
        path: rel,
        size: createdInfo.size,
        mtimeMs: createdInfo.mtimeMs,
        hash: hashBytes(buf),
        created: true,
      }
    }

    if (existingInfo.isSymbolicLink() || !existingInfo.isFile()) {
      throw Error('Cannot overwrite a non-regular file or symbolic link.')
    }
    if (existingInfo.nlink > 1) {
      throw Error('Refusing to overwrite a hard-linked file.')
    }

    const currentBytes = await readFile(full)
    const currentHash = hashBytes(currentBytes)

    if (options.expectedHash !== undefined && currentHash !== options.expectedHash) {
      throw new WorkspaceConflictError(
        'File changed on disk since you opened it. Reload or resolve the conflict before saving.',
        rel,
        { currentMtimeMs: existingInfo.mtimeMs, currentHash },
      )
    }

    if (
      options.expectedMtimeMs !== undefined &&
      Math.abs(existingInfo.mtimeMs - options.expectedMtimeMs) > 1
    ) {
      throw new WorkspaceConflictError(
        'File was modified externally since you opened it. Reload or resolve the conflict before saving.',
        rel,
        { currentMtimeMs: existingInfo.mtimeMs, currentHash },
      )
    }

    await writeAtomic(full, buf, existingInfo.mode)
    const afterInfo = await lstat(full)
    return {
      path: rel,
      size: afterInfo.size,
      mtimeMs: afterInfo.mtimeMs,
      hash: hashBytes(buf),
      created: false,
    }
  })
}

export async function createFile(
  root: string,
  path: string,
  content = '',
  options: { overwrite?: boolean } = {},
): Promise<SaveFileResult> {
  if (typeof content !== 'string') throw Error('File content must be a string.')
  const buf = Buffer.from(content, 'utf8')
  if (buf.length > MAX_TEXT_BYTES) throw Error('File exceeds 2 MB limit.')
  const { rootReal, full, rel } = await resolveSafeTarget(root, path, { forbidSymlink: true })
  // Block creating files inside .git
  if (rel === '.git' || rel.startsWith('.git/')) {
    throw Error('Cannot modify .git internals.')
  }
  const parentDir = dirname(full)
  await mkdir(parentDir, { recursive: true })
  // Re-verify parent stays inside rootReal after mkdir
  const parentReal = await realpath(parentDir)
  if (!isInsideLexical(parentReal, rootReal)) {
    throw Error('Target directory resolves outside the project workspace.')
  }

  return withFileLock(full, async () => {
    let created = true
    if (options.overwrite) {
      try {
        const existing = await lstat(full)
        if (existing.isDirectory()) throw Error('A folder already exists at this path.')
        if (existing.isSymbolicLink()) throw Error('Cannot overwrite a symbolic link.')
        created = false
        await writeAtomic(full, buf, existing.mode)
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
          await writeFile(full, buf, { flag: 'wx' })
        } else {
          throw err
        }
      }
    } else {
      try {
        await writeFile(full, buf, { flag: 'wx' })
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code === 'EEXIST') {
          throw Error(`File already exists: ${rel}`)
        }
        throw err
      }
    }
    const info = await lstat(full)
    return {
      path: rel,
      size: info.size,
      mtimeMs: info.mtimeMs,
      hash: hashBytes(buf),
      created,
    }
  })
}

export async function createDirectory(root: string, path: string): Promise<{ path: string }> {
  const { rootReal, full, rel } = await resolveSafeTarget(root, path, { forbidSymlink: true })
  if (rel === '.git' || rel.startsWith('.git/')) {
    throw Error('Cannot modify .git internals.')
  }
  try {
    const existing = await lstat(full)
    if (!existing.isDirectory()) throw Error(`A file already exists at: ${rel}`)
    return { path: rel }
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err
  }
  await mkdir(full, { recursive: true })
  const createdReal = await realpath(full)
  if (!isInsideLexical(createdReal, rootReal)) {
    throw Error('Created directory resolves outside the project workspace.')
  }
  return { path: rel }
}

export async function renameEntry(
  root: string,
  fromPath: string,
  newName: string,
): Promise<{ from: string; to: string }> {
  if (
    typeof newName !== 'string' ||
    !newName.trim() ||
    newName.includes('/') ||
    newName.includes('\\') ||
    newName.includes('\0') ||
    newName.includes(':') ||
    newName === '.' ||
    newName === '..'
  ) {
    throw Error('Enter a valid file or folder name.')
  }
  if (process.platform === 'win32' && WINDOWS_RESERVED_NAME.test(newName)) {
    throw Error(`Reserved filename is not allowed: ${newName}`)
  }
  const { rel } = await resolveSafeTarget(root, fromPath, {
    allowRoot: false,
    forbidSymlink: true,
    mustExist: true,
  })
  const parent = dirname(rel)
  const targetRel = parent === '.' ? newName : normalizeRel(join(parent, newName))
  return moveEntry(root, rel, targetRel, { overwrite: false })
}

export async function moveEntry(
  root: string,
  fromPath: string,
  toPath: string,
  options: { overwrite?: boolean } = {},
): Promise<{ from: string; to: string }> {
  const src = await resolveSafeTarget(root, fromPath, {
    allowRoot: false,
    forbidSymlink: true,
    mustExist: true,
  })
  if (src.rel === '.git' || src.rel.startsWith('.git/')) {
    throw Error('Cannot modify .git internals.')
  }
  const dst = await resolveSafeTarget(root, toPath, {
    allowRoot: false,
    forbidSymlink: true,
  })
  if (dst.rel === '.git' || dst.rel.startsWith('.git/')) {
    throw Error('Cannot modify .git internals.')
  }
  if (src.full === dst.full) return { from: src.rel, to: dst.rel }

  // Prevent moving a directory into its own descendant
  const srcInfo = await lstat(src.full)
  if (srcInfo.isDirectory() && isInsideLexical(dst.full, src.full)) {
    throw Error('Cannot move a folder into itself.')
  }

  // Check destination collision
  try {
    const dstInfo = await lstat(dst.full)
    if (!options.overwrite) {
      throw Error(`Destination already exists: ${dst.rel}`)
    }
    if (dstInfo.isDirectory() !== srcInfo.isDirectory()) {
      throw Error('Cannot replace a file with a folder or a folder with a file.')
    }
    if (dstInfo.isSymbolicLink()) throw Error('Cannot overwrite a symbolic link.')
    // Case-only rename on Windows/macOS targets the same inode
    const samePathCaseInsensitive =
      process.platform === 'win32' && src.full.toLowerCase() === dst.full.toLowerCase()
    if (!samePathCaseInsensitive) {
      await rm(dst.full, { recursive: true, force: true })
    }
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err
  }

  const dstParent = dirname(dst.full)
  await mkdir(dstParent, { recursive: true })
  const dstParentReal = await realpath(dstParent)
  if (!isInsideLexical(dstParentReal, dst.rootReal)) {
    throw Error('Destination resolves outside the project workspace.')
  }
  await rename(src.full, dst.full)
  return { from: src.rel, to: dst.rel }
}

export async function deleteEntry(
  root: string,
  path: string,
  options: { recursive?: boolean } = {},
): Promise<{ path: string; type: 'file' | 'directory' | 'symlink' }> {
  const { full, rel } = await resolveSafeTarget(root, path, {
    allowRoot: false,
    forbidSymlink: false,
    mustExist: true,
  })
  if (rel === '.git' || rel.startsWith('.git/')) {
    throw Error('Cannot delete .git internals.')
  }
  const info = await lstat(full)
  if (info.isSymbolicLink()) {
    await unlink(full)
    return { path: rel, type: 'symlink' }
  }
  if (info.isDirectory()) {
    if (!options.recursive) {
      const children = await readdir(full)
      if (children.length > 0) {
        throw Error('Folder is not empty. Confirm recursive deletion.')
      }
      await rm(full, { recursive: false })
    } else {
      await rm(full, { recursive: true, force: false })
    }
    return { path: rel, type: 'directory' }
  }
  await unlink(full)
  return { path: rel, type: 'file' }
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function buildSearchRegex(query: string, options: SearchOptions): RegExp {
  if (!query) throw Error('Enter a search query.')
  let pattern = options.regex ? query : escapeRegExp(query)
  if (options.wholeWord) {
    pattern = `\\b(?:${pattern})\\b`
  }
  const flags = options.caseSensitive ? 'g' : 'gi'
  try {
    return new RegExp(pattern, flags)
  } catch (err) {
    throw Error(`Invalid search pattern: ${err instanceof Error ? err.message : String(err)}`)
  }
}

async function collectSearchableFiles(
  rootReal: string,
  options: SearchOptions,
): Promise<{ files: string[]; truncated: boolean }> {
  const includeIgnored = options.includeIgnored === true
  const maxFiles = Math.max(1, Math.min(options.maxFiles ?? DEFAULT_MAX_SEARCH_FILES, 20_000))
  const ig = includeIgnored ? undefined : await createIgnoreMatcher(rootReal)
  const files: string[] = []
  const queue = ['.']
  let truncated = false

  while (queue.length > 0) {
    if (files.length >= maxFiles) {
      truncated = true
      break
    }
    const relDir = queue.shift()!
    const absDir = relDir === '.' ? rootReal : fileAt(rootReal, relDir, true)
    const entries = await readdir(absDir, { withFileTypes: true }).catch(() => [])
    if (ig && relDir !== '.') {
      await loadNestedGitignore(ig, rootReal, relDir)
    }
    for (const e of entries) {
      if (e.isSymbolicLink() || e.name === '.git') continue
      const relPath = normalizeRel(relDir === '.' ? e.name : join(relDir, e.name))
      if (e.isDirectory()) {
        if (!includeIgnored && DEFAULT_IGNORED_DIRS.has(e.name)) continue
        if (ig && isIgnoredByMatcher(ig, relPath, true)) continue
        queue.push(relPath)
      } else if (e.isFile()) {
        if (ig && isIgnoredByMatcher(ig, relPath, false)) continue
        if (options.skipSensitive && isSensitiveFile(relPath)) continue
        files.push(relPath)
        if (files.length >= maxFiles) {
          truncated = true
          break
        }
      }
    }
  }
  return { files, truncated }
}

export async function searchWorkspace(
  root: string,
  query: string,
  options: SearchOptions = {},
): Promise<SearchResult> {
  const re = buildSearchRegex(query, options)
  const maxResults = Math.max(1, Math.min(options.maxResults ?? DEFAULT_MAX_SEARCH_RESULTS, 5000))
  const maxFileBytes = Math.max(1024, Math.min(options.maxFileBytes ?? MAX_SEARCH_FILE_BYTES, MAX_TEXT_BYTES))
  const maxMatchesPerFile = Math.max(1, Math.min(options.maxMatchesPerFile ?? 100, maxResults))

  const { rootReal } = await resolveSafeTarget(root, '.', {
    allowRoot: true,
    forbidSymlink: true,
    mustExist: true,
  })
  const { files, truncated: filesTruncated } = await collectSearchableFiles(rootReal, options)

  const matches: SearchMatch[] = []
  const errors: { path: string; error: string }[] = []
  let fileCount = 0
  let scannedFiles = 0
  let truncated = filesTruncated

  for (const relPath of files) {
    if (matches.length >= maxResults) {
      truncated = true
      break
    }
    const absPath = fileAt(rootReal, relPath)
    let info
    try {
      info = await lstat(absPath)
    } catch {
      continue
    }
    if (!info.isFile() || info.isSymbolicLink() || info.size > maxFileBytes) continue

    let bytes: Buffer
    try {
      bytes = await readFile(absPath)
    } catch (err) {
      errors.push({ path: relPath, error: err instanceof Error ? err.message : String(err) })
      continue
    }
    if (isBinaryBuffer(bytes)) continue
    let text: string
    try {
      text = new TextDecoder('utf-8', { fatal: true }).decode(bytes)
    } catch {
      continue
    }
    scannedFiles++

    const lines = text.split(/\r?\n/)
    let fileMatches = 0
    for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
      const lineText = lines[lineIdx]
      re.lastIndex = 0
      let m: RegExpExecArray | null
      while ((m = re.exec(lineText)) !== null) {
        if (m[0].length === 0) {
          re.lastIndex++
          continue
        }
        matches.push({
          path: relPath,
          line: lineIdx + 1,
          column: m.index + 1,
          length: m[0].length,
          lineText: lineText.length > 500 ? lineText.slice(0, 500) + '…' : lineText,
          matchText: m[0],
        })
        fileMatches++
        if (fileMatches >= maxMatchesPerFile || matches.length >= maxResults) {
          truncated = true
          break
        }
      }
      if (fileMatches >= maxMatchesPerFile || matches.length >= maxResults) break
    }
    if (fileMatches > 0) fileCount++
  }

  return {
    matches,
    fileCount,
    scannedFiles,
    totalMatches: matches.length,
    truncated,
    ...(errors.length ? { errors } : {}),
  }
}

export async function replaceInWorkspace(
  root: string,
  query: string,
  replacement: string,
  options: SearchOptions & {
    paths?: string[]
    apply?: boolean
    expectedHashes?: Record<string, string>
  } = {},
): Promise<ReplaceResult> {
  if (typeof replacement !== 'string') throw Error('Replacement text must be a string.')
  const re = buildSearchRegex(query, options)
  const apply = options.apply === true
  const maxFileBytes = Math.max(1024, Math.min(options.maxFileBytes ?? MAX_SEARCH_FILE_BYTES, MAX_TEXT_BYTES))

  const { rootReal } = await resolveSafeTarget(root, '.', {
    allowRoot: true,
    forbidSymlink: true,
    mustExist: true,
  })

  let targetPaths: string[]
  let truncated = false
  if (options.paths && options.paths.length > 0) {
    targetPaths = []
    for (const p of options.paths) {
      const checked = await resolveSafeTarget(rootReal, p, { forbidSymlink: true, mustExist: true })
      targetPaths.push(checked.rel)
    }
  } else {
    const collected = await collectSearchableFiles(rootReal, options)
    targetPaths = collected.files
    truncated = collected.truncated
  }

  const staged: {
    rel: string
    full: string
    mode: number
    beforeHash: string
    beforeMtimeMs: number
    afterBuf: Buffer
    preview: ReplaceFilePreview
  }[] = []
  const conflicts: { path: string; reason: string }[] = []
  let totalReplacements = 0

  for (const relPath of targetPaths) {
    const absPath = fileAt(rootReal, relPath)
    let info
    try {
      info = await lstat(absPath)
    } catch {
      if (options.expectedHashes?.[relPath]) {
        conflicts.push({ path: relPath, reason: 'File was deleted externally.' })
      }
      continue
    }
    if (!info.isFile() || info.isSymbolicLink() || info.size > maxFileBytes) continue
    if (options.skipSensitive && isSensitiveFile(relPath)) continue

    const bytes = await readFile(absPath)
    if (isBinaryBuffer(bytes)) continue
    let text: string
    try {
      text = new TextDecoder('utf-8', { fatal: true }).decode(bytes)
    } catch {
      continue
    }

    const beforeHash = hashBytes(bytes)
    const expectedHash = options.expectedHashes?.[relPath]
    if (expectedHash && expectedHash !== beforeHash) {
      conflicts.push({ path: relPath, reason: 'File changed on disk since preview.' })
      continue
    }

    let replacements = 0
    const sample: { line: number; before: string; after: string }[] = []
    const eol = detectEol(text)
    const lines = text.split(/\r?\n/)
    const updatedLines = lines.map((lineText, idx) => {
      re.lastIndex = 0
      let lineCount = 0
      const nextLine = lineText.replace(re, (...args) => {
        const match = args[0] as string
        if (match.length === 0) return match
        lineCount++
        if (!options.regex) return replacement
        // Support regex replacement groups ($1, $2, $&)
        return replacement.replace(/\$(\$|&|\d{1,2})/g, (_, token: string) => {
          if (token === '$') return '$'
          if (token === '&') return match
          const gIdx = Number(token)
          return gIdx >= 1 && gIdx < args.length - 2 ? String(args[gIdx] ?? '') : ''
        })
      })
      if (lineCount > 0) {
        replacements += lineCount
        if (sample.length < 5) {
          sample.push({
            line: idx + 1,
            before: lineText.slice(0, 300),
            after: nextLine.slice(0, 300),
          })
        }
      }
      return nextLine
    })

    if (replacements === 0) continue
    const afterText = updatedLines.join(eol)
    const afterBuf = Buffer.from(afterText, 'utf8')
    if (afterBuf.length > MAX_TEXT_BYTES) {
      conflicts.push({ path: relPath, reason: 'Result exceeds 2 MB limit.' })
      continue
    }
    totalReplacements += replacements
    staged.push({
      rel: relPath,
      full: absPath,
      mode: info.mode,
      beforeHash,
      beforeMtimeMs: info.mtimeMs,
      afterBuf,
      preview: {
        path: relPath,
        replacements,
        beforeHash,
        beforeMtimeMs: info.mtimeMs,
        afterSize: afterBuf.length,
        sensitive: isSensitiveFile(relPath),
        sample,
      },
    })
  }

  if (apply && conflicts.length > 0) {
    return {
      applied: false,
      files: staged.map((s) => s.preview),
      totalReplacements,
      truncated,
      conflicts,
    }
  }

  if (apply) {
    for (const item of staged) {
      await withFileLock(item.full, async () => {
        const currentBytes = await readFile(item.full)
        if (hashBytes(currentBytes) !== item.beforeHash) {
          conflicts.push({ path: item.rel, reason: 'File changed during replace.' })
          return
        }
        await writeAtomic(item.full, item.afterBuf, item.mode)
      })
    }
  }

  return {
    applied: apply && conflicts.length === 0,
    files: staged.map((s) => s.preview),
    totalReplacements,
    truncated,
    ...(conflicts.length ? { conflicts } : {}),
  }
}

// --- Pinned files persistence ---

type PinsStore = Record<string, string[]>

function pinsStorePath(dataDir: string): string {
  return join(dataDir, 'workspace-pins.json')
}

function projectKey(root: string): string {
  const normalized = process.platform === 'win32' ? resolve(root).toLowerCase() : resolve(root)
  return createHash('sha256').update(normalized).digest('hex').slice(0, 24)
}

async function readPinsStore(dataDir: string): Promise<PinsStore> {
  try {
    const raw = await readFile(pinsStorePath(dataDir), 'utf8')
    const parsed = JSON.parse(raw)
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

async function writePinsStore(dataDir: string, store: PinsStore): Promise<void> {
  await mkdir(dataDir, { recursive: true, mode: 0o700 })
  await writeAtomic(pinsStorePath(dataDir), Buffer.from(JSON.stringify(store, null, 2), 'utf8'), 0o600)
}

export async function listPinnedFiles(dataDir: string, root: string): Promise<string[]> {
  const store = await readPinsStore(dataDir)
  const rawList = store[projectKey(root)]
  if (!Array.isArray(rawList)) return []
  return rawList.filter((item): item is string => typeof item === 'string' && item.length > 0)
}

export async function pinFile(dataDir: string, root: string, path: string): Promise<string[]> {
  const { rel } = await resolveSafeTarget(root, path, { forbidSymlink: true })
  const store = await readPinsStore(dataDir)
  const key = projectKey(root)
  const current = Array.isArray(store[key]) ? store[key] : []
  if (!current.includes(rel)) {
    store[key] = [...current, rel]
    await writePinsStore(dataDir, store)
  }
  return store[key]
}

export async function unpinFile(dataDir: string, root: string, path: string): Promise<string[]> {
  const rel = validateRelativeSegments(path, false)
  const store = await readPinsStore(dataDir)
  const key = projectKey(root)
  const current = Array.isArray(store[key]) ? store[key] : []
  store[key] = current.filter((p) => p !== rel)
  await writePinsStore(dataDir, store)
  return store[key]
}

export async function setPinnedFiles(
  dataDir: string,
  root: string,
  paths: string[],
): Promise<string[]> {
  const cleaned: string[] = []
  const seen = new Set<string>()
  for (const p of paths) {
    const { rel } = await resolveSafeTarget(root, p, { forbidSymlink: true })
    if (!seen.has(rel)) {
      seen.add(rel)
      cleaned.push(rel)
    }
  }
  const store = await readPinsStore(dataDir)
  store[projectKey(root)] = cleaned
  await writePinsStore(dataDir, store)
  return cleaned
}

// --- Reveal in OS file explorer (no shell interpolation) ---

export async function buildRevealCommand(
  root: string,
  path: string,
  platform: NodeJS.Platform = process.platform,
): Promise<{ command: string; args: string[]; target: string }> {
  const { full } = await resolveSafeTarget(root, path, {
    allowRoot: true,
    forbidSymlink: true,
    mustExist: true,
  })
  const info = await lstat(full)
  if (platform === 'win32') {
    if (info.isDirectory()) {
      return { command: 'explorer.exe', args: [full], target: full }
    }
    return { command: 'explorer.exe', args: [`/select,${full}`], target: full }
  }
  if (platform === 'darwin') {
    return {
      command: 'open',
      args: info.isDirectory() ? [full] : ['-R', full],
      target: full,
    }
  }
  return {
    command: 'xdg-open',
    args: [info.isDirectory() ? full : dirname(full)],
    target: full,
  }
}

export async function revealInExplorer(root: string, path: string): Promise<{ target: string }> {
  const { command, args, target } = await buildRevealCommand(root, path)
  await new Promise<void>((resolvePromise, rejectPromise) => {
    execFile(command, args, { windowsHide: false, timeout: 8000 }, (err) => {
      // On Windows explorer.exe frequently exits with code 1 even when opening succeeds.
      if (err && process.platform !== 'win32') {
        rejectPromise(Error(`Could not open file manager: ${err.message}`))
        return
      }
      resolvePromise()
    })
  })
  return { target }
}

// --- Snapshots (backward compatible + metadata/listing/pruning) ---

const lock = new Set<string>()

function snapshotFile(data: string, id: string) {
  if (!/^[0-9a-f-]{36}$/i.test(id)) throw Error('Invalid snapshot ID.')
  return join(data, 'snapshots', id + '.json')
}

export async function saveSnapshot(data: string, snapshot: Snapshot) {
  if (isSensitiveFile(snapshot.name) || snapshot.after.length > MAX_TEXT_BYTES) return
  const full = fileAt(snapshot.root, snapshot.name)
  if (!(await lstat(full)).isFile() || !(await readFile(full)).equals(Buffer.from(snapshot.after)))
    return
  const id = randomUUID()
  const record: Snapshot = {
    ...snapshot,
    createdAt: snapshot.createdAt ?? Date.now(),
  }
  await mkdir(join(data, 'snapshots'), { recursive: true, mode: 0o700 })
  await writeFile(snapshotFile(data, id), JSON.stringify(record), { flag: 'wx', mode: 0o600 })
  return id
}

export function rootsMatch(a: string, b: string): boolean {
  const normA = resolve(a)
  const normB = resolve(b)
  return process.platform === 'win32'
    ? normA.toLowerCase() === normB.toLowerCase()
    : normA === normB
}

export async function restoreSnapshot(data: string, root: string, id: string, redo: boolean) {
  const snapshot: Snapshot = JSON.parse(await readFile(snapshotFile(data, id), 'utf8'))
  if (!rootsMatch(snapshot.root, root) || isSensitiveFile(snapshot.name))
    throw Error('Snapshot belongs to a different project.')
  const file = fileAt(root, snapshot.name)
  if (lock.has(file)) throw Error('Another restore is in progress.')
  lock.add(file)
  const expected = redo ? snapshot.before : snapshot.after
  const target = redo ? snapshot.after : snapshot.before
  const conflict = 'File changed since this edit. Your newer work has been kept.'
  try {
    if (expected === null) {
      try {
        await mkdir(dirname(file), { recursive: true })
        await writeFile(file, target!, { flag: 'wx' })
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'EEXIST') throw Error(conflict)
        throw error
      }
    } else {
      const info = await lstat(file)
      if (!info.isFile() || info.nlink !== 1 || info.size !== Buffer.byteLength(expected))
        throw Error(conflict)
      const temp = file + '.locode-' + randomUUID()
      try {
        if (target !== null) await writeFile(temp, target, { flag: 'wx', mode: info.mode })
        if (!(await readFile(file)).equals(Buffer.from(expected))) throw Error(conflict)
        if (target === null) await rm(file)
        else await rename(temp, file)
      } finally {
        if (target !== null) await rm(temp, { force: true })
      }
    }
    return snapshot.name
  } finally {
    lock.delete(file)
  }
}

export async function listSnapshots(data: string, root?: string): Promise<SnapshotRecord[]> {
  const dir = join(data, 'snapshots')
  let names: string[]
  try {
    names = await readdir(dir)
  } catch {
    return []
  }
  const records: SnapshotRecord[] = []
  for (const name of names) {
    if (!name.endsWith('.json')) continue
    const id = name.slice(0, -5)
    if (!/^[0-9a-f-]{36}$/i.test(id)) continue
    try {
      const full = join(dir, name)
      const info = await lstat(full)
      if (!info.isFile() || info.isSymbolicLink()) continue
      const parsed = JSON.parse(await readFile(full, 'utf8')) as Snapshot
      if (root && !rootsMatch(parsed.root, root)) continue
      records.push({
        ...parsed,
        id,
        createdAt: parsed.createdAt ?? info.mtimeMs,
        sizeBytes: info.size,
      })
    } catch {
      // Skip malformed snapshot entries
    }
  }
  return records.sort((a, b) => (b.createdAt ?? 0) - (a.createdAt ?? 0))
}

export async function deleteSnapshot(data: string, id: string): Promise<boolean> {
  try {
    await unlink(snapshotFile(data, id))
    return true
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') return false
    throw err
  }
}

export async function pruneSnapshots(
  data: string,
  policy: {
    maxAgeMs?: number
    maxCount?: number
    maxTotalBytes?: number
    keepTaskIds?: string[]
  } = {},
): Promise<{ deletedIds: string[]; remainingCount: number; remainingBytes: number }> {
  const all = await listSnapshots(data)
  const keepTasks = new Set(policy.keepTaskIds ?? [])
  const now = Date.now()
  const deletedIds: string[] = []
  let remainingCount = 0
  let remainingBytes = 0

  for (let i = 0; i < all.length; i++) {
    const rec = all[i]
    const protectedByTask = rec.taskId !== undefined && keepTasks.has(rec.taskId)
    const expiredByAge =
      policy.maxAgeMs !== undefined && now - (rec.createdAt ?? 0) > policy.maxAgeMs
    const exceedsCount = policy.maxCount !== undefined && remainingCount >= policy.maxCount
    const exceedsBytes =
      policy.maxTotalBytes !== undefined && remainingBytes + rec.sizeBytes > policy.maxTotalBytes

    if (!protectedByTask && (expiredByAge || exceedsCount || exceedsBytes)) {
      const removed = await deleteSnapshot(data, rec.id)
      if (removed) deletedIds.push(rec.id)
      continue
    }
    remainingCount++
    remainingBytes += rec.sizeBytes
  }

  return { deletedIds, remainingCount, remainingBytes }
}

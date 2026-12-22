import { createHash, randomUUID } from 'node:crypto'
import { lstat, mkdir, readFile, readdir, rename, rm, stat, writeFile } from 'node:fs/promises'
import type { Stats } from 'node:fs'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { parsePatch, structuredPatch } from 'diff'
import { resolveSafePath } from '../src/tools/security.js'
import { MultiStrategyEditEngine } from '../src/tools/edit-engine.js'
import { isSensitiveFile } from '../src/utils/secret-redactor.js'
import {
  hashBytes,
  pruneSnapshots,
  restoreSnapshot,
  rootsMatch,
  saveSnapshot,
  type Snapshot,
} from './workspace.js'

type Edit = { path?: string; target_content: string; replacement_content: string }
type Input = Edit & { content?: string; edits?: Edit[]; files?: { path: string; edits: Edit[] }[] }

export type PatchRow = { old?: number; next?: number; kind: string; text: string }

export type DiffHunk = {
  id: string
  index: number
  header: string
  oldStart: number
  oldLines: number
  newStart: number
  newLines: number
  lines: string[]
  added: number
  removed: number
  rows: PatchRow[]
  filePath?: string
}

export type PatchData = {
  added: number
  removed: number
  rows: PatchRow[]
  truncated: boolean
  hunks?: DiffHunk[]
}

export type HunkDecision = 'accept' | 'reject'

export type ExternalModificationStatus = {
  status: 'unchanged' | 'modified' | 'deleted' | 'created' | 'conflict'
  currentExists: boolean
  currentHash?: string
  currentMtimeMs?: number
  message?: string
}

export type ChangeRecord = {
  changeId: string
  name: string
  taskId?: string
  chatId?: string
  status?: string
  undone?: boolean
  createdAt?: number
  kind?: 'edit' | 'create' | 'delete' | 'rename'
  origName?: string
  patch?: PatchData
  snapshotId?: string
  snapshot?: Snapshot
}

export type TaskChangeGroup = {
  taskId: string
  chatId?: string
  changes: ChangeRecord[]
  fileCount: number
  added: number
  removed: number
  created: number
  deleted: number
  renamed: number
  startedAt?: number
  updatedAt?: number
}

export type TaskCheckpoint = {
  id: string
  root: string
  taskId: string
  chatId?: string
  label?: string
  createdAt: number
  snapshotIds: string[]
  files: string[]
}

export type CheckpointRestoreResult = {
  checkpointId: string
  taskId: string
  restored: string[]
  skipped: string[]
  conflicts: { path: string; reason: string }[]
}

function hunkIdFor(
  index: number,
  oldStart: number,
  oldLines: number,
  newStart: number,
  newLines: number,
  lines: string[],
  filePath?: string,
): string {
  const hash = createHash('sha256')
    .update(`${filePath ?? ''}:${index}:${oldStart},${oldLines}:${newStart},${newLines}\n`)
    .update(lines.join('\n'))
    .digest('hex')
    .slice(0, 10)
  return `h${index}-${hash}`
}

function buildRowsForHunk(
  oldStart: number,
  newStart: number,
  lines: string[],
  maxRows = 500,
): { rows: PatchRow[]; added: number; removed: number; truncated: boolean } {
  let old = oldStart
  let next = newStart
  let added = 0
  let removed = 0
  let truncated = false
  const rows: PatchRow[] = []
  for (const line of lines) {
    const kind = line[0]
    if (kind === '+') added++
    if (kind === '-') removed++
    if (rows.length >= maxRows) {
      truncated = true
      continue
    }
    rows.push({
      kind,
      text: line.slice(1),
      old: kind === '+' || kind === '\\' ? undefined : old++,
      next: kind === '-' || kind === '\\' ? undefined : next++,
    })
  }
  return { rows, added, removed, truncated }
}

/**
 * Parses unified diff hunks either from (before, after) text strings
 * or from an existing unified diff string.
 */
export function parseUnifiedHunks(beforeOrUnifiedDiff: string, after?: string): DiffHunk[] {
  const hunks: DiffHunk[] = []

  if (after !== undefined) {
    const patch = structuredPatch(
      '',
      '',
      beforeOrUnifiedDiff.replaceAll('\r\n', '\n'),
      after.replaceAll('\r\n', '\n'),
      '',
      '',
      { context: 3, timeout: 300, maxEditLength: 4000 },
    )
    if (!patch) return []
    patch.hunks.forEach((h, index) => {
      const header = `@@ -${h.oldStart},${h.oldLines} +${h.newStart},${h.newLines} @@`
      const { rows, added, removed } = buildRowsForHunk(h.oldStart, h.newStart, h.lines, 1000)
      hunks.push({
        id: hunkIdFor(index, h.oldStart, h.oldLines, h.newStart, h.newLines, h.lines),
        index,
        header,
        oldStart: h.oldStart,
        oldLines: h.oldLines,
        newStart: h.newStart,
        newLines: h.newLines,
        lines: h.lines,
        added,
        removed,
        rows,
      })
    })
    return hunks
  }

  if (!beforeOrUnifiedDiff.trim()) return []
  const parsed = parsePatch(beforeOrUnifiedDiff)
  let globalIndex = 0
  for (const file of parsed) {
    const filePath = (file.newFileName || file.oldFileName || '')
      .replace(/^[ab]\//, '')
      .replace(/^\/dev\/null$/, '')
    for (const h of file.hunks) {
      const header = `@@ -${h.oldStart},${h.oldLines} +${h.newStart},${h.newLines} @@`
      const { rows, added, removed } = buildRowsForHunk(h.oldStart, h.newStart, h.lines, 1000)
      hunks.push({
        id: hunkIdFor(
          globalIndex,
          h.oldStart,
          h.oldLines,
          h.newStart,
          h.newLines,
          h.lines,
          filePath || undefined,
        ),
        index: globalIndex,
        header,
        oldStart: h.oldStart,
        oldLines: h.oldLines,
        newStart: h.newStart,
        newLines: h.newLines,
        lines: h.lines,
        added,
        removed,
        rows,
        ...(filePath ? { filePath } : {}),
      })
      globalIndex++
    }
  }
  return hunks
}

export function changes(before: string, after: string): PatchData | undefined {
  const patch = structuredPatch('', '', before, after, '', '', {
    context: 3,
    timeout: 300,
    maxEditLength: 4000,
  })
  if (!patch) return undefined
  let added = 0,
    removed = 0
  const rows: PatchRow[] = []
  const hunks: DiffHunk[] = []
  let truncated = false
  let remaining = 48000
  patch.hunks.forEach((hunk, index) => {
    let old = hunk.oldStart,
      next = hunk.newStart
    let hAdded = 0
    let hRemoved = 0
    const hRows: PatchRow[] = []
    for (const line of hunk.lines) {
      const kind = line[0]
      if (kind === '+') {
        added++
        hAdded++
      }
      if (kind === '-') {
        removed++
        hRemoved++
      }
      if (rows.length >= 500 || remaining <= 0) {
        truncated = true
        continue
      }
      const text = line.slice(1, remaining + 1)
      if (text.length < line.length - 1) truncated = true
      remaining -= text.length
      const row: PatchRow = {
        kind,
        text,
        old: kind === '+' || kind === '\\' ? undefined : old++,
        next: kind === '-' || kind === '\\' ? undefined : next++,
      }
      rows.push(row)
      hRows.push(row)
    }
    hunks.push({
      id: hunkIdFor(index, hunk.oldStart, hunk.oldLines, hunk.newStart, hunk.newLines, hunk.lines),
      index,
      header: `@@ -${hunk.oldStart},${hunk.oldLines} +${hunk.newStart},${hunk.newLines} @@`,
      oldStart: hunk.oldStart,
      oldLines: hunk.oldLines,
      newStart: hunk.newStart,
      newLines: hunk.newLines,
      lines: hunk.lines,
      added: hAdded,
      removed: hRemoved,
      rows: hRows,
    })
  })
  return { added, removed, rows, truncated, hunks }
}

/**
 * Splits text into lines preserving trailing-newline semantics precisely.
 */
function splitLinesExact(text: string): { lines: string[]; hasTrailingNewline: boolean } {
  if (text.length === 0) return { lines: [], hasTrailingNewline: false }
  const hasTrailingNewline = text.endsWith('\n')
  const trimmed = hasTrailingNewline ? text.slice(0, -1) : text
  return { lines: trimmed.split('\n'), hasTrailingNewline }
}

function joinLinesExact(lines: string[], hasTrailingNewline: boolean): string {
  if (lines.length === 0) return ''
  return lines.join('\n') + (hasTrailingNewline ? '\n' : '')
}

/**
 * Applies a per-hunk accept/reject selection between `before` and `after`.
 * Guarantees:
 * - Accepting all hunks produces exact `after`
 * - Rejecting all hunks produces exact `before`
 * - CRLF line endings are preserved when `before` uses CRLF
 */
export function applyHunkSelection(
  before: string,
  after: string,
  decisions:
    | Record<string, HunkDecision>
    | { acceptedIds?: string[]; rejectedIds?: string[] },
  defaultDecision: HunkDecision = 'accept',
): { content: string; hunks: DiffHunk[]; appliedCount: number; rejectedCount: number } {
  const preserveCrlf = before.includes('\r\n')
  const normBefore = before.replaceAll('\r\n', '\n')
  const normAfter = after.replaceAll('\r\n', '\n')
  const hunks = parseUnifiedHunks(normBefore, normAfter)

  if (hunks.length === 0) {
    return {
      content: defaultDecision === 'accept' ? after : before,
      hunks: [],
      appliedCount: 0,
      rejectedCount: 0,
    }
  }

  const decisionMap = new Map<string, HunkDecision>()
  if (decisions && ('acceptedIds' in decisions || 'rejectedIds' in decisions)) {
    const structured = decisions as { acceptedIds?: string[]; rejectedIds?: string[] }
    for (const id of structured.acceptedIds ?? []) decisionMap.set(id, 'accept')
    for (const id of structured.rejectedIds ?? []) decisionMap.set(id, 'reject')
  } else {
    for (const [id, d] of Object.entries(decisions as Record<string, HunkDecision>)) {
      if (d === 'accept' || d === 'reject') decisionMap.set(id, d)
    }
  }

  const beforeSplit = splitLinesExact(normBefore)
  const afterSplit = splitLinesExact(normAfter)
  const outLines: string[] = []
  let cursor = 0 // 0-based index into beforeSplit.lines
  let appliedCount = 0
  let rejectedCount = 0
  let touchedFinalLine = false
  let finalLineDecision: HunkDecision = defaultDecision

  for (const hunk of hunks) {
    const decision = decisionMap.get(hunk.id) ?? decisionMap.get(String(hunk.index)) ?? defaultDecision
    if (decision === 'accept') appliedCount++
    else rejectedCount++

    const startIdx = hunk.oldLines === 0 ? Math.max(0, hunk.oldStart) : Math.max(0, hunk.oldStart - 1)
    // Copy unchanged lines between previous hunk and this hunk
    while (cursor < startIdx && cursor < beforeSplit.lines.length) {
      outLines.push(beforeSplit.lines[cursor++])
    }

    if (startIdx + hunk.oldLines >= beforeSplit.lines.length) {
      touchedFinalLine = true
      finalLineDecision = decision
    }

    if (decision === 'reject') {
      // Emit original lines for this hunk
      for (const line of hunk.lines) {
        if (line[0] === ' ' || line[0] === '-') outLines.push(line.slice(1))
      }
    } else {
      // Emit new lines for this hunk
      for (const line of hunk.lines) {
        if (line[0] === ' ' || line[0] === '+') outLines.push(line.slice(1))
      }
    }

    cursor = startIdx + hunk.oldLines
  }

  // Copy remaining untouched lines after the last hunk
  while (cursor < beforeSplit.lines.length) {
    outLines.push(beforeSplit.lines[cursor++])
  }

  // Fast exact short-circuits preserve original EOL/trailing newline fidelity 100%
  if (appliedCount === hunks.length && rejectedCount === 0) {
    return { content: after, hunks, appliedCount, rejectedCount }
  }
  if (rejectedCount === hunks.length && appliedCount === 0) {
    return { content: before, hunks, appliedCount, rejectedCount }
  }

  const trailingNewline = touchedFinalLine
    ? finalLineDecision === 'accept'
      ? afterSplit.hasTrailingNewline
      : beforeSplit.hasTrailingNewline
    : beforeSplit.hasTrailingNewline

  let result = joinLinesExact(outLines, trailingNewline)
  if (preserveCrlf) {
    result = result.replace(/\n/g, '\r\n')
  }
  return { content: result, hunks, appliedCount, rejectedCount }
}

function isInside(target: string, base: string): boolean {
  const isWin = process.platform === 'win32'
  const t = isWin ? target.toLowerCase() : target
  const b = isWin ? base.toLowerCase() : base
  return t === b || t.startsWith(b.endsWith(sep) ? b : b + sep)
}

/**
 * Checks whether a workspace file was modified, deleted, or created externally
 * relative to an expected content/hash/mtime snapshot.
 */
export async function detectExternalModification(
  root: string,
  path: string,
  expected: { content?: string | null; hash?: string; mtimeMs?: number },
): Promise<ExternalModificationStatus> {
  if (!isAbsolute(root)) throw Error('Open a valid project folder.')
  const full = resolveSafePath(path, root)
  if (!isInside(full, resolve(root))) throw Error('Path escapes the project workspace.')

  let info: Stats | undefined
  try {
    info = await lstat(full)
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err
  }

  if (!info) {
    if (expected.content === null) {
      return { status: 'unchanged', currentExists: false }
    }
    return {
      status: 'deleted',
      currentExists: false,
      message: 'File was deleted externally.',
    }
  }

  if (info.isSymbolicLink() || !info.isFile()) {
    return {
      status: 'conflict',
      currentExists: true,
      currentMtimeMs: info.mtimeMs,
      message: 'Path is no longer a regular file.',
    }
  }

  if (expected.content === null) {
    return {
      status: 'created',
      currentExists: true,
      currentMtimeMs: info.mtimeMs,
      message: 'File was created externally.',
    }
  }

  const bytes = await readFile(full)
  const currentHash = hashBytes(bytes)
  const expectedHash =
    expected.hash ?? (expected.content !== undefined ? hashBytes(Buffer.from(expected.content, 'utf8')) : undefined)

  if (expectedHash && currentHash !== expectedHash) {
    return {
      status: 'modified',
      currentExists: true,
      currentHash,
      currentMtimeMs: info.mtimeMs,
      message: 'File was modified externally.',
    }
  }

  if (expected.mtimeMs !== undefined && Math.abs(info.mtimeMs - expected.mtimeMs) > 1) {
    return {
      status: 'modified',
      currentExists: true,
      currentHash,
      currentMtimeMs: info.mtimeMs,
      message: 'File timestamp changed externally.',
    }
  }

  return {
    status: 'unchanged',
    currentExists: true,
    currentHash,
    currentMtimeMs: info.mtimeMs,
  }
}

/**
 * Accepts or rejects a single hunk on disk safely, refusing to clobber
 * external modifications and supporting file creation/deletion hunks.
 */
export async function acceptOrRejectHunk(
  root: string,
  path: string,
  hunkId: string,
  decision: HunkDecision,
  context: {
    before: string | null
    after: string | null
    expectedCurrentHash?: string
  },
): Promise<{ path: string; decision: HunkDecision; hunkId: string; content: string | null; hash?: string }> {
  if (!isAbsolute(root)) throw Error('Open a valid project folder.')
  if (isSensitiveFile(path)) throw Error('Cannot modify sensitive files via hunk controls.')
  const full = resolveSafePath(path, root)
  if (!isInside(full, resolve(root))) throw Error('Path escapes the project workspace.')

  // Handle pure creation (before === null) or deletion (after === null)
  if (context.before === null || context.after === null) {
    const target = decision === 'accept' ? context.after : context.before
    const currentCheck = await detectExternalModification(root, path, {
      ...(context.expectedCurrentHash ? { hash: context.expectedCurrentHash } : {}),
      content: decision === 'reject' ? context.after : context.before,
    })
    if (currentCheck.status !== 'unchanged' && context.expectedCurrentHash) {
      throw Error('File changed externally. Newer work has been kept.')
    }
    if (target === null) {
      await rm(full, { force: true })
      return { path, decision, hunkId, content: null }
    }
    await mkdir(dirname(full), { recursive: true })
    const temp = `${full}.locode-${randomUUID()}`
    try {
      await writeFile(temp, target, { flag: 'wx' })
      await rename(temp, full)
    } finally {
      await rm(temp, { force: true }).catch(() => {})
    }
    return { path, decision, hunkId, content: target, hash: hashBytes(Buffer.from(target, 'utf8')) }
  }

  // If rejecting a hunk from disk where `after` is currently applied, default others to 'accept'.
  // If accepting a hunk onto `before`, default others to 'reject'.
  const expectedState =
    context.expectedCurrentHash ??
    hashBytes(Buffer.from(decision === 'reject' ? context.after : context.before, 'utf8'))

  const extCheck = await detectExternalModification(root, path, { hash: expectedState })
  if (extCheck.status !== 'unchanged') {
    throw Error('File changed externally. Your newer work has been kept.')
  }

  const selection = applyHunkSelection(
    context.before,
    context.after,
    { [hunkId]: decision },
    decision === 'reject' ? 'accept' : 'reject',
  )
  const targetHunkExists = selection.hunks.some((h) => h.id === hunkId || String(h.index) === hunkId)
  if (!targetHunkExists) {
    throw Error(`Hunk "${hunkId}" was not found in this diff.`)
  }

  const info = await lstat(full)
  if (!info.isFile() || info.isSymbolicLink() || info.nlink > 1) {
    throw Error('Refusing to overwrite a symlink or hard-linked file.')
  }
  const buf = Buffer.from(selection.content, 'utf8')
  const temp = `${full}.locode-${randomUUID()}`
  try {
    await writeFile(temp, buf, { flag: 'wx', mode: info.mode })
    const latestHash = hashBytes(await readFile(full))
    if (latestHash !== expectedState) {
      throw Error('File changed externally during hunk update.')
    }
    await rename(temp, full)
  } finally {
    await rm(temp, { force: true }).catch(() => {})
  }

  return {
    path,
    decision,
    hunkId,
    content: selection.content,
    hash: hashBytes(buf),
  }
}

/**
 * Groups change records by conversation/task ID with aggregate diff stats.
 */
export function groupChangesByTask(records: ChangeRecord[]): TaskChangeGroup[] {
  const groups = new Map<string, TaskChangeGroup>()
  for (const rec of records) {
    const key = rec.taskId || rec.chatId || 'ungrouped'
    let group = groups.get(key)
    if (!group) {
      group = {
        taskId: key,
        ...(rec.chatId ? { chatId: rec.chatId } : {}),
        changes: [],
        fileCount: 0,
        added: 0,
        removed: 0,
        created: 0,
        deleted: 0,
        renamed: 0,
        startedAt: rec.createdAt,
        updatedAt: rec.createdAt,
      }
      groups.set(key, group)
    }
    group.changes.push(rec)
    group.added += rec.patch?.added ?? 0
    group.removed += rec.patch?.removed ?? 0
    if (rec.kind === 'create' || rec.snapshot?.before === null) group.created++
    if (rec.kind === 'delete') group.deleted++
    if (rec.kind === 'rename') group.renamed++
    if (rec.createdAt !== undefined) {
      group.startedAt =
        group.startedAt === undefined ? rec.createdAt : Math.min(group.startedAt, rec.createdAt)
      group.updatedAt =
        group.updatedAt === undefined ? rec.createdAt : Math.max(group.updatedAt, rec.createdAt)
    }
  }
  const result = Array.from(groups.values())
  for (const g of result) {
    g.fileCount = new Set(g.changes.map((c) => c.name.replaceAll('\\', '/'))).size
  }
  return result.sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0))
}

// --- Task checkpoints & snapshot retention policy ---

function checkpointFile(dataDir: string, id: string): string {
  if (!/^[0-9a-f-]{36}$/i.test(id)) throw Error('Invalid checkpoint ID.')
  return join(dataDir, 'checkpoints', `${id}.json`)
}

export async function saveTaskCheckpoint(
  dataDir: string,
  root: string,
  taskId: string,
  snapshots: Snapshot[],
  meta: { chatId?: string; label?: string } = {},
): Promise<TaskCheckpoint> {
  if (!taskId || typeof taskId !== 'string') throw Error('Task ID is required.')
  const snapshotIds: string[] = []
  const files: string[] = []
  for (const snap of snapshots) {
    if (!rootsMatch(snap.root, root)) continue
    const id = await saveSnapshot(dataDir, {
      ...snap,
      taskId,
      ...(meta.chatId ? { chatId: meta.chatId } : {}),
      createdAt: snap.createdAt ?? Date.now(),
    })
    if (id) {
      snapshotIds.push(id)
      files.push(snap.name.replaceAll('\\', '/'))
    }
  }
  const checkpoint: TaskCheckpoint = {
    id: randomUUID(),
    root: resolve(root),
    taskId,
    ...(meta.chatId ? { chatId: meta.chatId } : {}),
    ...(meta.label ? { label: meta.label } : {}),
    createdAt: Date.now(),
    snapshotIds,
    files: Array.from(new Set(files)),
  }
  await mkdir(join(dataDir, 'checkpoints'), { recursive: true, mode: 0o700 })
  await writeFile(checkpointFile(dataDir, checkpoint.id), JSON.stringify(checkpoint, null, 2), {
    flag: 'wx',
    mode: 0o600,
  })
  return checkpoint
}

export async function listTaskCheckpoints(
  dataDir: string,
  root?: string,
  taskId?: string,
): Promise<TaskCheckpoint[]> {
  const dir = join(dataDir, 'checkpoints')
  let names: string[]
  try {
    names = await readdir(dir)
  } catch {
    return []
  }
  const results: TaskCheckpoint[] = []
  for (const name of names) {
    if (!name.endsWith('.json')) continue
    const id = name.slice(0, -5)
    if (!/^[0-9a-f-]{36}$/i.test(id)) continue
    try {
      const cp = JSON.parse(await readFile(join(dir, name), 'utf8')) as TaskCheckpoint
      if (root && !rootsMatch(cp.root, root)) continue
      if (taskId && cp.taskId !== taskId) continue
      results.push(cp)
    } catch {
      // Skip malformed checkpoint files
    }
  }
  return results.sort((a, b) => b.createdAt - a.createdAt)
}

export async function restoreTaskCheckpoint(
  dataDir: string,
  root: string,
  checkpointId: string,
  options: { redo?: boolean; skipConflicts?: boolean } = {},
): Promise<CheckpointRestoreResult> {
  const cp = JSON.parse(await readFile(checkpointFile(dataDir, checkpointId), 'utf8')) as TaskCheckpoint
  if (!rootsMatch(cp.root, root)) {
    throw Error('Checkpoint belongs to a different project.')
  }
  const redo = options.redo === true
  const ordered = redo ? cp.snapshotIds : [...cp.snapshotIds].reverse()
  const restored: string[] = []
  const skipped: string[] = []
  const conflicts: { path: string; reason: string }[] = []

  for (const snapshotId of ordered) {
    try {
      const file = await restoreSnapshot(dataDir, root, snapshotId, redo)
      restored.push(file.replaceAll('\\', '/'))
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err)
      if (/changed/i.test(reason)) {
        conflicts.push({ path: snapshotId, reason })
        if (!options.skipConflicts) break
      } else {
        skipped.push(snapshotId)
      }
    }
  }

  return {
    checkpointId: cp.id,
    taskId: cp.taskId,
    restored,
    skipped,
    conflicts,
  }
}

export const pruneSnapshotsPolicy = pruneSnapshots

export async function previewFiles(cwd: string, tool: string, args: Record<string, unknown>) {
  const input = args as Input
  const files = new Map<string, Edit[]>()
  function add(path: string | undefined, edits: Edit[]) {
    if (path) files.set(path, [...(files.get(path) || []), ...edits])
  }
  if (tool === 'multi_edit_file') {
    for (const file of input.files || []) add(file.path, file.edits)
    for (const edit of input.edits || []) add(edit.path || input.path, [edit])
  } else if (tool === 'edit_file' || tool === 'write_file') add(input.path, [input])
  const result = []
  for (const [path, edits] of files) {
    const full = resolveSafePath(path, cwd)
    const name = relative(cwd, full)
    if (isSensitiveFile(name)) continue
    let before = ''
    let created = false
    try {
      if ((await stat(full)).size > 2000000) continue
      const bytes = await readFile(full)
      if (bytes.includes(0)) continue
      before = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes)
    } catch (err) {
      if (tool !== 'write_file' || (err as NodeJS.ErrnoException).code !== 'ENOENT') continue
      created = true
    }
    let after = before
    if (tool === 'write_file') after = input.content!
    else
      for (const edit of edits) {
        const change = MultiStrategyEditEngine.apply(
          after,
          edit.target_content,
          edit.replacement_content,
          path,
        )
        if (!change.success) {
          after = before
          break
        }
        after = change.content
      }
    if (typeof after !== 'string' || after === before) continue
    const patch = changes(before.replaceAll('\r\n', '\n'), after.replaceAll('\r\n', '\n'))
    if (patch?.rows.length) {
      const final =
        tool !== 'write_file' && before.includes('\r\n') ? after.replace(/\r?\n/g, '\r\n') : after
      result.push({
        name,
        patch,
        snapshot: { root: cwd, name, before: created ? null : before, after: final },
      })
    }
  }
  return result
}

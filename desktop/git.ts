import { execFile } from 'node:child_process'
import { lstat, readFile, realpath, stat } from 'node:fs/promises'
import { isAbsolute, relative, resolve, sep } from 'node:path'
import { changes, parseUnifiedHunks, type DiffHunk } from './changes.js'
import { resolveSafePath } from '../src/tools/security.js'

const MAX_GIT_BUFFER = 16 * 1024 * 1024
const DEFAULT_GIT_TIMEOUT_MS = 15_000
const MAX_DIFF_BYTES = 1_500_000

export type GitFileState =
  | 'staged'
  | 'modified'
  | 'added'
  | 'deleted'
  | 'renamed'
  | 'copied'
  | 'untracked'
  | 'conflicted'

export type GitStatusEntry = {
  path: string
  origPath?: string
  indexStatus: string
  worktreeStatus: string
  state: GitFileState
  staged: boolean
  unstaged: boolean
}

export type GitRepoInfo = {
  isRepo: boolean
  root?: string
  branch: string | null
  head?: string | null
  detached: boolean
  upstream?: string | null
  ahead: number
  behind: number
  hasCommits: boolean
  isClean: boolean
}

export type GitStatus = {
  isRepo: boolean
  branch: string | null
  upstream?: string | null
  ahead: number
  behind: number
  detached: boolean
  hasCommits: boolean
  entries: GitStatusEntry[]
  staged: GitStatusEntry[]
  unstaged: GitStatusEntry[]
  untracked: GitStatusEntry[]
  conflicted: GitStatusEntry[]
  counts: {
    staged: number
    unstaged: number
    untracked: number
    conflicted: number
    total: number
  }
}

export type GitBranch = {
  name: string
  current: boolean
  remote: boolean
  upstream?: string
  commit?: string
  subject?: string
}

export type GitBranches = {
  isRepo: boolean
  current: string | null
  local: GitBranch[]
  remote: GitBranch[]
}

export type GitDiffResult = {
  path?: string
  staged: boolean
  raw: string
  added: number
  removed: number
  hunks: DiffHunk[]
  truncated: boolean
  binary?: boolean
}

export type GitCommit = {
  hash: string
  shortHash: string
  author: string
  email: string
  date: string
  subject: string
  parents: string[]
}

export type GitStash = {
  ref: string
  hash: string
  message: string
  date: string
}

type ExecResult = { stdout: string; stderr: string; exitCode: number }

function isInside(target: string, base: string): boolean {
  const isWin = process.platform === 'win32'
  const t = isWin ? target.toLowerCase() : target
  const b = isWin ? base.toLowerCase() : base
  return t === b || t.startsWith(b.endsWith(sep) ? b : b + sep)
}

async function assertDirectory(root: string): Promise<string> {
  if (typeof root !== 'string' || !isAbsolute(root) || root.includes('\0')) {
    throw Error('Open a valid project folder.')
  }
  const info = await stat(root)
  if (!info.isDirectory()) throw Error('Open a valid project folder.')
  return realpath(root)
}

function validateBranchName(name: string): string {
  const trimmed = name.trim()
  if (
    !trimmed ||
    trimmed.startsWith('-') ||
    trimmed.endsWith('/') ||
    trimmed.endsWith('.') ||
    trimmed.endsWith('.lock') ||
    trimmed.includes('..') ||
    trimmed.includes('@{') ||
    /[\x00-\x20\x7f~^:?*[\\]/.test(trimmed)
  ) {
    throw Error(`Invalid git branch name: "${name}"`)
  }
  return trimmed
}

function validateStashRef(ref: string): string {
  const trimmed = ref.trim()
  if (!/^stash@\{\d+\}$/.test(trimmed)) {
    throw Error(`Invalid stash reference: "${ref}"`)
  }
  return trimmed
}

function normalizeGitPath(rootReal: string, relOrAbs: string): string {
  if (typeof relOrAbs !== 'string' || !relOrAbs || relOrAbs.includes('\0')) {
    throw Error('Invalid file path.')
  }
  if (isAbsolute(relOrAbs) || relOrAbs.includes(':')) {
    throw Error('File path must be relative to the project.')
  }
  const full = resolveSafePath(relOrAbs, rootReal)
  if (!isInside(full, rootReal)) {
    throw Error('File path escapes the project workspace.')
  }
  const rel = relative(rootReal, full).replaceAll('\\', '/')
  if (!rel || rel === '.') throw Error('Invalid file path.')
  return rel
}

async function runGitRaw(
  cwd: string,
  args: string[],
  options: { stdin?: string; timeoutMs?: number; allowFailure?: boolean } = {},
): Promise<ExecResult> {
  const env: NodeJS.ProcessEnv = {
    ...process.env,
    GIT_TERMINAL_PROMPT: '0',
    LC_ALL: 'C',
  }
  return new Promise<ExecResult>((resolvePromise, rejectPromise) => {
    const child = execFile(
      'git',
      args,
      {
        cwd,
        env,
        windowsHide: true,
        timeout: options.timeoutMs ?? DEFAULT_GIT_TIMEOUT_MS,
        maxBuffer: MAX_GIT_BUFFER,
        encoding: 'utf8',
      },
      (err, stdout, stderr) => {
        if (!err) {
          resolvePromise({ stdout: stdout ?? '', stderr: stderr ?? '', exitCode: 0 })
          return
        }
        const exitCode =
          typeof (err as NodeJS.ErrnoException & { code?: number | string }).code === 'number'
            ? ((err as { code: number }).code ?? 1)
            : 1
        if (options.allowFailure) {
          resolvePromise({ stdout: stdout ?? '', stderr: stderr ?? err.message, exitCode })
          return
        }
        const detail = (stderr || stdout || err.message || 'Git command failed.').trim()
        rejectPromise(Error(detail))
      },
    )
    if (options.stdin !== undefined && child.stdin) {
      child.stdin.end(options.stdin, 'utf8')
    }
  })
}

async function resolveRepoRoot(root: string): Promise<string | null> {
  let rootReal: string
  try {
    rootReal = await assertDirectory(root)
  } catch {
    return null
  }
  const res = await runGitRaw(rootReal, ['rev-parse', '--show-toplevel'], {
    allowFailure: true,
  })
  if (res.exitCode !== 0) return null
  const top = res.stdout.trim()
  if (!top) return null
  try {
    return await realpath(top)
  } catch {
    return resolve(top)
  }
}

async function requireRepoRoot(root: string): Promise<string> {
  const repoRoot = await resolveRepoRoot(root)
  if (!repoRoot) throw Error('Current folder is not a Git repository.')
  return repoRoot
}

async function hasAnyCommit(repoRoot: string): Promise<boolean> {
  const res = await runGitRaw(repoRoot, ['rev-parse', '--verify', 'HEAD'], {
    allowFailure: true,
  })
  return res.exitCode === 0
}

function classifyStatusEntry(x: string, y: string): GitFileState {
  if (x === '?' && y === '?') return 'untracked'
  if (
    x === 'U' ||
    y === 'U' ||
    (x === 'A' && y === 'A') ||
    (x === 'D' && y === 'D')
  ) {
    return 'conflicted'
  }
  if (x === 'R' || y === 'R') return 'renamed'
  if (x === 'C' || y === 'C') return 'copied'
  if (x === 'D' || y === 'D') return 'deleted'
  if (x === 'A') return 'added'
  if (x !== ' ' && y === ' ') return 'staged'
  return 'modified'
}

export function parseBranchHeader(header: string): {
  branch: string | null
  upstream: string | null
  ahead: number
  behind: number
  detached: boolean
} {
  // Header comes from `git status --branch --porcelain=v1 -z`: e.g.
  // "## main...origin/main [ahead 2, behind 1]"
  // "## No commits yet on main"
  // "## HEAD (no branch)"
  const text = header.replace(/^##\s*/, '').trim()
  if (!text) return { branch: null, upstream: null, ahead: 0, behind: 0, detached: false }
  if (text.startsWith('HEAD (no branch)')) {
    return { branch: null, upstream: null, ahead: 0, behind: 0, detached: true }
  }
  const unborn = /^No commits yet on (.+)$/.exec(text)
  if (unborn) {
    return { branch: unborn[1].trim(), upstream: null, ahead: 0, behind: 0, detached: false }
  }
  let ahead = 0
  let behind = 0
  const bracketMatch = /\[([^\]]+)\]\s*$/.exec(text)
  const core = bracketMatch ? text.slice(0, bracketMatch.index).trim() : text
  if (bracketMatch) {
    const a = /ahead (\d+)/.exec(bracketMatch[1])
    const b = /behind (\d+)/.exec(bracketMatch[1])
    if (a) ahead = Number(a[1])
    if (b) behind = Number(b[1])
  }
  const parts = core.split('...')
  return {
    branch: parts[0]?.trim() || null,
    upstream: parts[1]?.trim() || null,
    ahead,
    behind,
    detached: false,
  }
}

export function parsePorcelainZ(stdout: string): {
  header: ReturnType<typeof parseBranchHeader>
  entries: GitStatusEntry[]
} {
  const tokens = stdout.split('\0')
  let header = { branch: null as string | null, upstream: null as string | null, ahead: 0, behind: 0, detached: false }
  const entries: GitStatusEntry[] = []

  let i = 0
  if (tokens[0]?.startsWith('## ')) {
    header = parseBranchHeader(tokens[0])
    i = 1
  }

  while (i < tokens.length) {
    const rec = tokens[i++]
    if (!rec || rec.length < 4) continue
    const x = rec[0]
    const y = rec[1]
    const path = rec.slice(3).replaceAll('\\', '/')
    let origPath: string | undefined
    if (x === 'R' || x === 'C' || y === 'R' || y === 'C') {
      const orig = tokens[i++]
      if (orig) origPath = orig.replaceAll('\\', '/')
    }
    const state = classifyStatusEntry(x, y)
    const staged = x !== ' ' && x !== '?'
    const unstaged = y !== ' ' && y !== '?'
    entries.push({
      path,
      ...(origPath ? { origPath } : {}),
      indexStatus: x,
      worktreeStatus: y,
      state,
      staged,
      unstaged,
    })
  }

  return { header, entries }
}

export async function getGitRepoInfo(root: string): Promise<GitRepoInfo> {
  const repoRoot = await resolveRepoRoot(root)
  if (!repoRoot) {
    return {
      isRepo: false,
      branch: null,
      detached: false,
      ahead: 0,
      behind: 0,
      hasCommits: false,
      isClean: true,
    }
  }
  const [status, commits, headRes] = await Promise.all([
    getGitStatus(repoRoot),
    hasAnyCommit(repoRoot),
    runGitRaw(repoRoot, ['rev-parse', '--short', 'HEAD'], { allowFailure: true }),
  ])
  return {
    isRepo: true,
    root: repoRoot,
    branch: status.branch,
    head: headRes.exitCode === 0 ? headRes.stdout.trim() : null,
    detached: status.detached,
    upstream: status.upstream,
    ahead: status.ahead,
    behind: status.behind,
    hasCommits: commits,
    isClean: status.counts.total === 0,
  }
}

export async function getGitStatus(root: string): Promise<GitStatus> {
  const repoRoot = await resolveRepoRoot(root)
  if (!repoRoot) {
    return {
      isRepo: false,
      branch: null,
      detached: false,
      ahead: 0,
      behind: 0,
      hasCommits: false,
      entries: [],
      staged: [],
      unstaged: [],
      untracked: [],
      conflicted: [],
      counts: { staged: 0, unstaged: 0, untracked: 0, conflicted: 0, total: 0 },
    }
  }
  const [res, commits] = await Promise.all([
    runGitRaw(repoRoot, ['status', '--porcelain=v1', '-z', '-uall', '--branch']),
    hasAnyCommit(repoRoot),
  ])
  const { header, entries } = parsePorcelainZ(res.stdout)
  const staged = entries.filter((e) => e.staged && e.state !== 'conflicted')
  const unstaged = entries.filter((e) => e.unstaged && e.state !== 'conflicted')
  const untracked = entries.filter((e) => e.state === 'untracked')
  const conflicted = entries.filter((e) => e.state === 'conflicted')
  return {
    isRepo: true,
    branch: header.branch,
    upstream: header.upstream,
    ahead: header.ahead,
    behind: header.behind,
    detached: header.detached,
    hasCommits: commits,
    entries,
    staged,
    unstaged,
    untracked,
    conflicted,
    counts: {
      staged: staged.length,
      unstaged: unstaged.length,
      untracked: untracked.length,
      conflicted: conflicted.length,
      total: entries.length,
    },
  }
}

export async function getGitBranches(root: string): Promise<GitBranches> {
  const repoRoot = await resolveRepoRoot(root)
  if (!repoRoot) return { isRepo: false, current: null, local: [], remote: [] }
  const res = await runGitRaw(
    repoRoot,
    [
      'for-each-ref',
      '--format=%(HEAD)%00%(refname)%00%(refname:short)%00%(upstream:short)%00%(objectname:short)%00%(contents:subject)',
      'refs/heads',
      'refs/remotes',
    ],
    { allowFailure: true },
  )
  const local: GitBranch[] = []
  const remote: GitBranch[] = []
  let current: string | null = null

  if (res.exitCode === 0) {
    for (const line of res.stdout.split(/\r?\n/)) {
      if (!line) continue
      const [headMark, refname, shortName, upstream, commit, subject] = line.split('\0')
      if (!refname || !shortName) continue
      if (refname.endsWith('/HEAD')) continue
      const isCurrent = headMark === '*'
      if (isCurrent) current = shortName
      const entry: GitBranch = {
        name: shortName,
        current: isCurrent,
        remote: refname.startsWith('refs/remotes/'),
        ...(upstream ? { upstream } : {}),
        ...(commit ? { commit } : {}),
        ...(subject ? { subject } : {}),
      }
      if (entry.remote) remote.push(entry)
      else local.push(entry)
    }
  }

  // Handle unborn branch (no commits yet so refs/heads is empty)
  if (!current) {
    const sym = await runGitRaw(repoRoot, ['symbolic-ref', '--short', 'HEAD'], {
      allowFailure: true,
    })
    if (sym.exitCode === 0 && sym.stdout.trim()) {
      current = sym.stdout.trim()
      if (!local.some((b) => b.name === current)) {
        local.unshift({ name: current, current: true, remote: false })
      }
    }
  }

  return { isRepo: true, current, local, remote }
}

export async function checkoutBranch(
  root: string,
  name: string,
  options: { create?: boolean; startPoint?: string } = {},
): Promise<{ branch: string; created: boolean }> {
  const repoRoot = await requireRepoRoot(root)
  const branch = validateBranchName(name)
  const args = options.create ? ['checkout', '-b', branch] : ['checkout', branch]
  if (options.create && options.startPoint) {
    args.push(validateBranchName(options.startPoint))
  }
  await runGitRaw(repoRoot, args)
  return { branch, created: options.create === true }
}

export async function getGitDiff(
  root: string,
  path?: string,
  options: { staged?: boolean; context?: number; maxBytes?: number } = {},
): Promise<GitDiffResult> {
  const repoRoot = await requireRepoRoot(root)
  const staged = options.staged === true
  const context = Math.max(0, Math.min(options.context ?? 3, 20))
  const maxBytes = Math.min(Math.max(1024, options.maxBytes ?? MAX_DIFF_BYTES), MAX_GIT_BUFFER)
  const safePath = path ? normalizeGitPath(repoRoot, path) : undefined

  const args = ['diff', '--no-color', '--no-ext-diff', `-U${context}`]
  if (staged) args.push('--cached')
  if (safePath) args.push('--', safePath)

  const res = await runGitRaw(repoRoot, args, { allowFailure: true })
  let raw = res.stdout

  // If requesting unstaged diff for a single untracked file, synthesize diff from empty
  if (!raw.trim() && !staged && safePath) {
    const status = await getGitStatus(repoRoot)
    const entry = status.entries.find((e) => e.path === safePath)
    if (entry?.state === 'untracked') {
      const full = resolveSafePath(safePath, repoRoot)
      const info = await lstat(full)
      if (info.isFile() && !info.isSymbolicLink() && info.size <= maxBytes) {
        const bytes = await readFile(full)
        if (bytes.includes(0)) {
          return {
            path: safePath,
            staged,
            raw: '',
            added: 0,
            removed: 0,
            hunks: [],
            truncated: false,
            binary: true,
          }
        }
        const text = new TextDecoder('utf-8', { fatal: false }).decode(bytes)
        const patch = changes('', text.replaceAll('\r\n', '\n'))
        const hunks = parseUnifiedHunks('', text.replaceAll('\r\n', '\n'))
        const rawLines = [
          `diff --git a/${safePath} b/${safePath}`,
          'new file mode 100644',
          '--- /dev/null',
          `+++ b/${safePath}`,
          ...hunks.flatMap((h) => [h.header, ...h.lines]),
        ]
        return {
          path: safePath,
          staged,
          raw: rawLines.join('\n'),
          added: patch?.added ?? 0,
          removed: 0,
          hunks,
          truncated: patch?.truncated ?? false,
        }
      }
    }
  }

  let truncated = false
  if (Buffer.byteLength(raw, 'utf8') > maxBytes) {
    raw = raw.slice(0, maxBytes)
    truncated = true
  }

  const hunks = parseUnifiedHunks(raw)
  const added = hunks.reduce((sum, h) => sum + h.added, 0)
  const removed = hunks.reduce((sum, h) => sum + h.removed, 0)
  const binary = /Binary files .+ differ/i.test(raw)

  return {
    ...(safePath ? { path: safePath } : {}),
    staged,
    raw,
    added,
    removed,
    hunks,
    truncated,
    ...(binary ? { binary: true } : {}),
  }
}

export async function getGitLog(
  root: string,
  options: { limit?: number; path?: string; ref?: string } = {},
): Promise<GitCommit[]> {
  const repoRoot = await resolveRepoRoot(root)
  if (!repoRoot) return []
  const limit = Math.max(1, Math.min(options.limit ?? 50, 500))
  const args = [
    'log',
    `-n`,
    String(limit),
    '--format=%H%x00%h%x00%an%x00%ae%x00%aI%x00%s%x00%P%x1e',
  ]
  if (options.ref) {
    args.push(validateBranchName(options.ref))
  }
  if (options.path) {
    args.push('--', normalizeGitPath(repoRoot, options.path))
  }
  const res = await runGitRaw(repoRoot, args, { allowFailure: true })
  if (res.exitCode !== 0 || !res.stdout.trim()) return []
  const commits: GitCommit[] = []
  for (const record of res.stdout.split('\x1e')) {
    const trimmed = record.replace(/^\r?\n/, '')
    if (!trimmed) continue
    const [hash, shortHash, author, email, date, subject, parentsRaw] = trimmed.split('\0')
    if (!hash) continue
    commits.push({
      hash,
      shortHash: shortHash || hash.slice(0, 7),
      author: author || '',
      email: email || '',
      date: date || '',
      subject: subject || '',
      parents: parentsRaw ? parentsRaw.trim().split(/\s+/).filter(Boolean) : [],
    })
  }
  return commits
}

export async function stageFiles(root: string, paths: string[]): Promise<GitStatus> {
  const repoRoot = await requireRepoRoot(root)
  if (!Array.isArray(paths) || paths.length === 0) return getGitStatus(repoRoot)
  const safePaths = paths.map((p) => normalizeGitPath(repoRoot, p))
  await runGitRaw(repoRoot, ['add', '--', ...safePaths])
  return getGitStatus(repoRoot)
}

export async function unstageFiles(root: string, paths: string[]): Promise<GitStatus> {
  const repoRoot = await requireRepoRoot(root)
  if (!Array.isArray(paths) || paths.length === 0) return getGitStatus(repoRoot)
  const safePaths = paths.map((p) => normalizeGitPath(repoRoot, p))
  const commits = await hasAnyCommit(repoRoot)
  if (commits) {
    await runGitRaw(repoRoot, ['reset', 'HEAD', '--', ...safePaths])
  } else {
    await runGitRaw(repoRoot, ['rm', '--cached', '--', ...safePaths])
  }
  return getGitStatus(repoRoot)
}

export async function stageAll(root: string): Promise<GitStatus> {
  const repoRoot = await requireRepoRoot(root)
  await runGitRaw(repoRoot, ['add', '-A'])
  return getGitStatus(repoRoot)
}

export async function unstageAll(root: string): Promise<GitStatus> {
  const repoRoot = await requireRepoRoot(root)
  const commits = await hasAnyCommit(repoRoot)
  if (commits) {
    await runGitRaw(repoRoot, ['reset', 'HEAD', '--', '.'])
  } else {
    await runGitRaw(repoRoot, ['rm', '-r', '--cached', '--', '.'], { allowFailure: true })
  }
  return getGitStatus(repoRoot)
}

export async function commitChanges(
  root: string,
  message: string,
  options: { amend?: boolean; allowEmpty?: boolean } = {},
): Promise<{ hash: string; shortHash: string; summary: string }> {
  const repoRoot = await requireRepoRoot(root)
  const trimmed = typeof message === 'string' ? message.trim() : ''
  if (!trimmed && !options.amend) {
    throw Error('Enter a commit message.')
  }
  const args = ['commit']
  if (options.amend) args.push('--amend')
  if (options.allowEmpty) args.push('--allow-empty')
  if (trimmed) args.push('-F', '-')
  else args.push('--no-edit')

  const res = await runGitRaw(repoRoot, args, { stdin: trimmed || undefined })
  const head = await runGitRaw(repoRoot, ['rev-parse', 'HEAD'])
  const hash = head.stdout.trim()
  return {
    hash,
    shortHash: hash.slice(0, 7),
    summary: res.stdout.trim().split(/\r?\n/)[0] || `Committed ${hash.slice(0, 7)}`,
  }
}

export async function discardFileChanges(root: string, paths: string[]): Promise<GitStatus> {
  const repoRoot = await requireRepoRoot(root)
  if (!Array.isArray(paths) || paths.length === 0) return getGitStatus(repoRoot)
  const safePaths = paths.map((p) => normalizeGitPath(repoRoot, p))
  await runGitRaw(repoRoot, ['checkout', '--', ...safePaths])
  return getGitStatus(repoRoot)
}

export async function listStashes(root: string): Promise<GitStash[]> {
  const repoRoot = await resolveRepoRoot(root)
  if (!repoRoot) return []
  const res = await runGitRaw(
    repoRoot,
    ['stash', 'list', '--format=%gd%x00%H%x00%gs%x00%aI%x1e'],
    { allowFailure: true },
  )
  if (res.exitCode !== 0 || !res.stdout.trim()) return []
  const stashes: GitStash[] = []
  for (const record of res.stdout.split('\x1e')) {
    const trimmed = record.replace(/^\r?\n/, '')
    if (!trimmed) continue
    const [ref, hash, message, date] = trimmed.split('\0')
    if (!ref) continue
    stashes.push({
      ref,
      hash: hash || '',
      message: message || '',
      date: date || '',
    })
  }
  return stashes
}

export async function saveStash(
  root: string,
  options: { message?: string; includeUntracked?: boolean } = {},
): Promise<{ created: boolean; stashes: GitStash[]; message: string }> {
  const repoRoot = await requireRepoRoot(root)
  const args = ['stash', 'push']
  if (options.includeUntracked) args.push('-u')
  if (options.message && options.message.trim()) {
    args.push('-m', options.message.trim())
  }
  const res = await runGitRaw(repoRoot, args)
  const out = (res.stdout + '\n' + res.stderr).trim()
  const created = !/no local changes to save/i.test(out)
  const stashes = await listStashes(repoRoot)
  return {
    created,
    stashes,
    message: created ? out.split(/\r?\n/)[0] || 'Saved stash.' : 'No local changes to save.',
  }
}

export async function popStash(
  root: string,
  ref?: string,
): Promise<{ stashes: GitStash[]; message: string }> {
  const repoRoot = await requireRepoRoot(root)
  const args = ['stash', 'pop']
  if (ref) args.push(validateStashRef(ref))
  const res = await runGitRaw(repoRoot, args)
  const stashes = await listStashes(repoRoot)
  return {
    stashes,
    message: res.stdout.trim().split(/\r?\n/)[0] || 'Popped stash.',
  }
}

export async function applyStash(
  root: string,
  ref?: string,
): Promise<{ stashes: GitStash[]; message: string }> {
  const repoRoot = await requireRepoRoot(root)
  const args = ['stash', 'apply']
  if (ref) args.push(validateStashRef(ref))
  const res = await runGitRaw(repoRoot, args)
  const stashes = await listStashes(repoRoot)
  return {
    stashes,
    message: res.stdout.trim().split(/\r?\n/)[0] || 'Applied stash.',
  }
}

export async function dropStash(
  root: string,
  ref: string,
): Promise<{ stashes: GitStash[]; message: string }> {
  const repoRoot = await requireRepoRoot(root)
  const safeRef = validateStashRef(ref)
  const res = await runGitRaw(repoRoot, ['stash', 'drop', safeRef])
  const stashes = await listStashes(repoRoot)
  return {
    stashes,
    message: res.stdout.trim().split(/\r?\n/)[0] || `Dropped ${safeRef}.`,
  }
}

export async function initGitRepo(root: string): Promise<{ initialized: boolean; path: string }> {
  const rootReal = await assertDirectory(root)
  const existing = await resolveRepoRoot(rootReal)
  if (existing && existing.toLowerCase() === rootReal.toLowerCase()) {
    return { initialized: false, path: rootReal }
  }
  await runGitRaw(rootReal, ['init'])
  return { initialized: true, path: rootReal }
}

/**
 * Deterministic conventional-commit message derived from staged git status.
 * Safe offline fallback when no local model is loaded or generation fails.
 */
export async function summarizeStagedDiffForCommit(root: string): Promise<string> {
  const status = await getGitStatus(root)
  const staged = status.staged
  if (!status.isRepo) throw Error('Current folder is not a Git repository.')
  if (!staged.length) return 'chore: update workspace files'

  const paths = staged.map((e) => e.path)
  const allAdded = staged.every((e) => e.state === 'added')
  const allDeleted = staged.every((e) => e.state === 'deleted')
  const allDocs = paths.every((p) => /\.(md|mdx|txt|rst)$/i.test(p) || /^docs\//i.test(p))
  const allTests = paths.every((p) => /(^|\/)(__tests__|tests?)\/|\.(test|spec)\.[^/]+$/i.test(p))
  const allConfig = paths.every((p) =>
    /(^|\/)(package(-lock)?\.json|tsconfig.*\.json|\.github\/|Cargo\.(toml|lock)|tauri\.conf\.json|\.gitignore)$/i.test(
      p,
    ),
  )

  let prefix = 'chore'
  if (allDocs) prefix = 'docs'
  else if (allTests) prefix = 'test'
  else if (allConfig) prefix = 'chore'
  else if (allAdded) prefix = 'feat'
  else if (allDeleted) prefix = 'chore'
  else {
    const diff = await getGitDiff(root, undefined, { staged: true, context: 0, maxBytes: 64_000 }).catch(
      () => undefined,
    )
    if (diff?.raw && /\b(fix|bug|error|crash|guard|prevent|patch|race|leak)\b/i.test(diff.raw)) {
      prefix = 'fix'
    } else if (diff && diff.added > diff.removed * 2 && diff.added >= 10) {
      prefix = 'feat'
    }
  }

  const label = (p: string) => p.split('/').pop() || p
  if (staged.length === 1) {
    const entry = staged[0]
    const verb =
      entry.state === 'added'
        ? 'add'
        : entry.state === 'deleted'
          ? 'remove'
          : entry.state === 'renamed'
            ? 'rename'
            : 'update'
    return `${prefix}: ${verb} ${label(entry.path)}`.slice(0, 72)
  }

  const shown = paths.slice(0, 3).map(label)
  const extra = paths.length > 3 ? ` +${paths.length - 3} more` : ''
  const action = allAdded ? 'add' : allDeleted ? 'remove' : 'update'
  return `${prefix}: ${action} ${shown.join(', ')}${extra}`.slice(0, 72)
}

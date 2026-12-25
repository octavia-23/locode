import test from 'node:test'
import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import {
  mkdtemp,
  mkdir,
  readFile,
  realpath,
  rm,
  stat,
  symlink,
  utimes,
  writeFile,
} from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'
import {
  WorkspaceConflictError,
  buildRevealCommand,
  createDirectory,
  createFile,
  deleteEntry,
  hashText,
  inspectFile,
  listFiles,
  listPinnedFiles,
  listSnapshots,
  moveEntry,
  pinFile,
  pruneSnapshots,
  readCode,
  readImagePreview,
  renameEntry,
  replaceInWorkspace,
  saveFile,
  saveSnapshot,
  searchWorkspace,
  setPinnedFiles,
  unpinFile,
} from '../desktop/workspace.js'
import {
  checkoutBranch,
  commitChanges,
  dropStash,
  getGitBranches,
  getGitDiff,
  getGitLog,
  getGitRepoInfo,
  getGitStatus,
  initGitRepo,
  listStashes,
  parsePorcelainZ,
  popStash,
  saveStash,
  stageAll,
  stageFiles,
  summarizeStagedDiffForCommit,
  unstageAll,
  unstageFiles,
} from '../desktop/git.js'
import {
  acceptOrRejectHunk,
  applyHunkSelection,
  detectExternalModification,
  groupChangesByTask,
  listTaskCheckpoints,
  parseUnifiedHunks,
  restoreTaskCheckpoint,
  saveTaskCheckpoint,
} from '../desktop/changes.js'
import {
  closeTerminals,
  detectShellProfiles,
  killProjectTerminals,
  killTerminalSession,
  listTerminalSessions,
  parseLsofOutput,
  parseTasklistCsv,
  parseWindowsNetstat,
  resolveShellProfile,
  terminal,
} from '../desktop/terminal.js'

const execFileAsync = promisify(execFile)

async function makeTempDir(prefix: string, t: { after: (fn: () => Promise<void>) => void }) {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  t.after(() => rm(dir, { recursive: true, force: true }))
  return dir
}

// --- Workspace CRUD & Security ---

test('workspace CRUD supports nested create, rename, move, delete and blocks traversal/root/reserved', async (t) => {
  const root = await makeTempDir('locode-crud-', t)

  const created = await createFile(root, 'src/a.ts', 'export const a = 1\n')
  assert.equal(created.path, 'src/a.ts')
  assert.equal(created.created, true)
  await assert.rejects(createFile(root, 'src/a.ts', 'dup'), /already exists/)

  const overwritten = await createFile(root, 'src/a.ts', 'export const a = 2\n', {
    overwrite: true,
  })
  assert.equal(overwritten.created, false)
  assert.equal(await readFile(join(root, 'src', 'a.ts'), 'utf8'), 'export const a = 2\n')

  await createDirectory(root, 'src/nested/sub')
  const renamed = await renameEntry(root, 'src/a.ts', 'b.ts')
  assert.deepEqual(renamed, { from: 'src/a.ts', to: 'src/b.ts' })

  const moved = await moveEntry(root, 'src/b.ts', 'src/nested/sub/b.ts')
  assert.deepEqual(moved, { from: 'src/b.ts', to: 'src/nested/sub/b.ts' })
  assert.equal(await readFile(join(root, 'src/nested/sub/b.ts'), 'utf8'), 'export const a = 2\n')

  // Moving a directory into its own descendant must be rejected
  await assert.rejects(moveEntry(root, 'src/nested', 'src/nested/sub/child'), /into itself/)

  // Non-empty directory delete requires recursive: true
  await assert.rejects(deleteEntry(root, 'src/nested'), /not empty/)
  await deleteEntry(root, 'src/nested', { recursive: true })
  await assert.rejects(stat(join(root, 'src/nested')), /ENOENT/)

  // Security rejections: traversal, root, .git, slashes in rename, ADS, null bytes
  await assert.rejects(createFile(root, '../escape.txt', 'bad'))
  await assert.rejects(createDirectory(root, '../escape-dir'))
  await assert.rejects(deleteEntry(root, '.'))
  await assert.rejects(deleteEntry(root, ''))
  await assert.rejects(deleteEntry(root, '.git'))
  await assert.rejects(renameEntry(root, 'src', '../evil'))
  await assert.rejects(renameEntry(root, 'src', 'a/b'))
  await assert.rejects(createFile(root, 'foo:stream', 'ads'))
  await assert.rejects(createFile(root, 'foo\0bar', 'nul'))
  if (process.platform === 'win32') {
    await assert.rejects(createFile(root, 'CON.txt', 'reserved'), /Reserved/)
  }
})

test('workspace rejects symlink escape outside root when symlinks are permitted', async (t) => {
  const root = await makeTempDir('locode-sym-root-', t)
  const outside = await makeTempDir('locode-sym-out-', t)
  await writeFile(join(outside, 'secret.txt'), 'top-secret')
  const linkPath = join(root, 'escape.txt')
  try {
    await symlink(join(outside, 'secret.txt'), linkPath)
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code
    if (code === 'EPERM' || code === 'EACCES') {
      t.skip('OS does not permit unprivileged symlink creation')
      return
    }
    throw err
  }
  await assert.rejects(readCode(root, 'escape.txt'))
  await assert.rejects(saveFile(root, 'escape.txt', 'pwned'))
  await assert.rejects(renameEntry(root, 'escape.txt', 'moved.txt'))
})

// --- .gitignore filtering ---

test('listFiles and searchWorkspace honor .gitignore and includeIgnored toggle', async (t) => {
  const root = await makeTempDir('locode-ignore-', t)
  await writeFile(join(root, '.gitignore'), '*.log\nbuild/\n!important.log\n')
  await mkdir(join(root, 'src'))
  await mkdir(join(root, 'build'))
  await writeFile(join(root, 'src', 'index.ts'), 'const needle = "hello"\n')
  await writeFile(join(root, 'debug.log'), 'const needle = "ignored-log"\n')
  await writeFile(join(root, 'important.log'), 'const needle = "kept-log"\n')
  await writeFile(join(root, 'build', 'out.js'), 'const needle = "ignored-build"\n')

  const filtered = await listFiles(root, '.', 'log', { includeIgnored: false })
  assert.deepEqual(
    filtered.entries.map((e) => e.path),
    ['important.log'],
  )

  const included = await listFiles(root, '.', '', { includeIgnored: true })
  const includedPaths = included.entries.map((e) => e.path)
  assert.ok(includedPaths.includes('debug.log'))
  assert.ok(includedPaths.includes('build'))

  const searchFiltered = await searchWorkspace(root, 'needle', { includeIgnored: false })
  assert.deepEqual(
    searchFiltered.matches.map((m) => m.path).sort(),
    ['important.log', 'src/index.ts'],
  )

  const searchAll = await searchWorkspace(root, 'needle', { includeIgnored: true })
  const foundPaths = Array.from(new Set(searchAll.matches.map((m) => m.path))).sort()
  assert.deepEqual(foundPaths, ['build/out.js', 'debug.log', 'important.log', 'src/index.ts'])
})

// --- Search & Replace ---

test('searchWorkspace skips binaries/large files, bounds results, handles regex and invalid patterns', async (t) => {
  const root = await makeTempDir('locode-search-', t)
  await writeFile(join(root, 'app.ts'), 'const foo = 1\nconst foobar = 2\nconst FOO = 3\n')
  await writeFile(join(root, 'bin.dat'), Buffer.from([0x66, 0x6f, 0x6f, 0x00, 0x01]))
  await writeFile(join(root, 'huge.txt'), 'foo '.repeat(2000))

  const whole = await searchWorkspace(root, 'foo', {
    wholeWord: true,
    caseSensitive: true,
    maxFileBytes: 2048,
  })
  assert.equal(whole.matches.length, 1)
  assert.equal(whole.matches[0].path, 'app.ts')
  assert.equal(whole.matches[0].line, 1)

  const bounded = await searchWorkspace(root, 'foo', { maxResults: 2, maxFileBytes: 2048 })
  assert.equal(bounded.matches.length, 2)
  assert.equal(bounded.truncated, true)

  // Zero-length regex must not hang
  const zero = await searchWorkspace(root, '^', { regex: true, maxResults: 5, maxFileBytes: 2048 })
  assert.equal(zero.matches.length, 0)

  await assert.rejects(searchWorkspace(root, '[invalid', { regex: true }), /Invalid search pattern/)
})

test('replaceInWorkspace previews atomically, rejects stale hashes, and applies regex captures', async (t) => {
  const root = await makeTempDir('locode-replace-', t)
  const filePath = join(root, 'sample.ts')
  await writeFile(filePath, 'const old_a = 1\r\nconst old_b = 2\r\n')

  const preview = await replaceInWorkspace(root, 'old_([a-z])', 'new_$1', {
    regex: true,
    apply: false,
  })
  assert.equal(preview.applied, false)
  assert.equal(preview.totalReplacements, 2)
  // Disk untouched during preview
  assert.equal(await readFile(filePath, 'utf8'), 'const old_a = 1\r\nconst old_b = 2\r\n')

  // Simulate external edit -> stale expectedHash must abort apply atomically
  const staleHashes = { 'sample.ts': preview.files[0].beforeHash }
  await writeFile(filePath, 'const old_a = 99\r\nconst old_b = 2\r\n')
  const blocked = await replaceInWorkspace(root, 'old_([a-z])', 'new_$1', {
    regex: true,
    apply: true,
    expectedHashes: staleHashes,
  })
  assert.equal(blocked.applied, false)
  assert.equal(blocked.conflicts?.length, 1)
  assert.equal(await readFile(filePath, 'utf8'), 'const old_a = 99\r\nconst old_b = 2\r\n')

  // Re-preview & apply cleanly, preserving CRLF
  const fresh = await replaceInWorkspace(root, 'old_([a-z])', 'new_$1', {
    regex: true,
    apply: false,
  })
  const applied = await replaceInWorkspace(root, 'old_([a-z])', 'new_$1', {
    regex: true,
    apply: true,
    expectedHashes: { 'sample.ts': fresh.files[0].beforeHash },
  })
  assert.equal(applied.applied, true)
  assert.equal(await readFile(filePath, 'utf8'), 'const new_a = 99\r\nconst new_b = 2\r\n')
})

// --- Optimistic concurrency save, file inspection & image preview ---

test('saveFile enforces optimistic concurrency checks on hash and mtime', async (t) => {
  const root = await makeTempDir('locode-save-', t)
  await writeFile(join(root, 'doc.txt'), 'v1\n')
  const initial = await readCode(root, 'doc.txt')
  assert.equal(initial.hash, hashText('v1\n'))
  assert.equal(initial.lineCount, 2)
  assert.equal(initial.eol, '\n')

  const saved = await saveFile(root, 'doc.txt', 'v2\n', {
    expectedHash: initial.hash,
    expectedMtimeMs: initial.mtimeMs,
  })
  assert.equal(saved.hash, hashText('v2\n'))

  // External content edit triggers WorkspaceConflictError
  await writeFile(join(root, 'doc.txt'), 'external\n')
  await assert.rejects(
    saveFile(root, 'doc.txt', 'stale\n', { expectedHash: saved.hash }),
    (err: unknown) => err instanceof WorkspaceConflictError && err.code === 'CONFLICT',
  )
  assert.equal(await readFile(join(root, 'doc.txt'), 'utf8'), 'external\n')

  // External mtime bump triggers conflict even with same content
  const extRead = await readCode(root, 'doc.txt')
  const future = new Date(Date.now() + 60_000)
  await utimes(join(root, 'doc.txt'), future, future)
  await assert.rejects(
    saveFile(root, 'doc.txt', 'overwrite\n', { expectedMtimeMs: extRead.mtimeMs }),
    (err: unknown) => err instanceof WorkspaceConflictError && err.code === 'CONFLICT',
  )

  // External deletion triggers conflict when expectedHash was provided
  await rm(join(root, 'doc.txt'))
  await assert.rejects(
    saveFile(root, 'doc.txt', 'resurrect\n', { expectedHash: extRead.hash }),
    (err: unknown) => err instanceof WorkspaceConflictError && err.code === 'CONFLICT',
  )
})

test('inspectFile and readImagePreview handle text, binary, large, and PNG dimensions', async (t) => {
  const root = await makeTempDir('locode-inspect-', t)
  // Minimal valid PNG header with width=42, height=24
  const pngHeader = Buffer.alloc(32)
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(pngHeader, 0)
  pngHeader.writeUInt32BE(13, 8)
  pngHeader.write('IHDR', 12, 'ascii')
  pngHeader.writeUInt32BE(42, 16)
  pngHeader.writeUInt32BE(24, 20)
  await writeFile(join(root, 'pic.png'), pngHeader)
  await writeFile(join(root, 'notes.md'), '# hi\n')
  await writeFile(join(root, 'raw.bin'), Buffer.from([1, 0, 2]))
  await writeFile(join(root, 'big.txt'), Buffer.alloc(2_100_000, 'a'))

  assert.equal((await inspectFile(root, 'notes.md')).kind, 'text')
  assert.equal((await inspectFile(root, 'raw.bin')).kind, 'binary')
  assert.equal((await inspectFile(root, 'big.txt')).kind, 'large')
  assert.equal((await inspectFile(root, 'pic.png')).kind, 'image')

  const preview = await readImagePreview(root, 'pic.png')
  assert.equal(preview.width, 42)
  assert.equal(preview.height, 24)
  assert.equal(preview.mime, 'image/png')
  assert.ok(preview.url.startsWith('data:image/png;base64,'))

  await assert.rejects(readImagePreview(root, 'notes.md'), /Unsupported image/)
})

test('SVG can be previewed as an image while remaining editable source', async (t) => {
  const root = await makeTempDir('locode-svg-preview-', t)
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500"/>'
  await writeFile(join(root, 'diagram.SVG'), svg)

  assert.equal((await inspectFile(root, 'diagram.SVG')).kind, 'text')
  assert.equal((await readCode(root, 'diagram.SVG')).text, svg)
  const preview = await readImagePreview(root, 'diagram.SVG')
  assert.equal(preview.mime, 'image/svg+xml')
  assert.equal(preview.url, `data:image/svg+xml;base64,${Buffer.from(svg).toString('base64')}`)
})

// --- Pinned files & reveal command ---

test('pinned files persist per project and buildRevealCommand uses safe argv without shell', async (t) => {
  const data = await makeTempDir('locode-pins-data-', t)
  const rootA = await makeTempDir('locode-pins-a-', t)
  const rootB = await makeTempDir('locode-pins-b-', t)
  const weirdName = 'a & b; $(echo hi).txt'
  await writeFile(join(rootA, weirdName), 'ok')
  await writeFile(join(rootB, 'other.txt'), 'ok')

  await pinFile(data, rootA, weirdName)
  await pinFile(data, rootB, 'other.txt')
  assert.deepEqual(await listPinnedFiles(data, rootA), [weirdName])
  assert.deepEqual(await listPinnedFiles(data, rootB), ['other.txt'])

  await setPinnedFiles(data, rootA, [weirdName, weirdName])
  assert.deepEqual(await listPinnedFiles(data, rootA), [weirdName])
  await unpinFile(data, rootA, weirdName)
  assert.deepEqual(await listPinnedFiles(data, rootA), [])
  await assert.rejects(pinFile(data, rootA, '../escape.txt'))

  const realRootA = await realpath(rootA)
  const realTargetA = join(realRootA, weirdName)

  const winCmd = await buildRevealCommand(rootA, weirdName, 'win32')
  assert.equal(winCmd.command, 'explorer.exe')
  assert.deepEqual(winCmd.args, [`/select,${realTargetA}`])

  const macCmd = await buildRevealCommand(rootA, weirdName, 'darwin')
  assert.equal(macCmd.command, 'open')
  assert.deepEqual(macCmd.args, ['-R', realTargetA])

  const linuxCmd = await buildRevealCommand(rootA, weirdName, 'linux')
  assert.equal(linuxCmd.command, 'xdg-open')
  assert.deepEqual(linuxCmd.args, [realRootA])
})

// --- Git operations ---

test('git module handles non-git directories gracefully and runs safe full lifecycle in temp repo', async (t) => {
  const nonGit = await makeTempDir('locode-nongit-', t)
  assert.equal((await getGitRepoInfo(nonGit)).isRepo, false)
  assert.equal((await getGitStatus(nonGit)).isRepo, false)
  assert.deepEqual(await getGitBranches(nonGit), { isRepo: false, current: null, local: [], remote: [] })
  assert.deepEqual(await getGitLog(nonGit), [])
  assert.deepEqual(await listStashes(nonGit), [])

  const repo = await makeTempDir('locode-git-', t)
  await execFileAsync('git', ['init', '-b', 'main'], { cwd: repo })
  await execFileAsync('git', ['config', 'user.email', 'test@locode.local'], { cwd: repo })
  await execFileAsync('git', ['config', 'user.name', 'Locode Test'], { cwd: repo })

  const info0 = await getGitRepoInfo(repo)
  assert.equal(info0.isRepo, true)
  assert.equal(info0.branch, 'main')
  assert.equal(info0.hasCommits, false)

  // Filenames with spaces must round-trip cleanly via porcelain -z
  await writeFile(join(repo, 'hello world.txt'), 'line 1\nline 2\n')
  const st0 = await getGitStatus(repo)
  assert.equal(st0.counts.untracked, 1)
  assert.equal(st0.untracked[0].path, 'hello world.txt')

  // Untracked diff synthesis
  const untrackedDiff = await getGitDiff(repo, 'hello world.txt')
  assert.equal(untrackedDiff.added, 2)
  assert.ok(untrackedDiff.hunks.length > 0)

  // Stage & unstage with unborn HEAD
  const stStaged = await stageFiles(repo, ['hello world.txt'])
  assert.equal(stStaged.counts.staged, 1)
  const stUnstaged = await unstageFiles(repo, ['hello world.txt'])
  assert.equal(stUnstaged.counts.staged, 0)
  assert.equal(stUnstaged.counts.untracked, 1)

  await stageAll(repo)
  const commit1 = await commitChanges(repo, 'Initial commit\n\nDetailed body')
  assert.ok(commit1.hash.length >= 40)

  // Modify file & inspect unstaged/staged diff
  await writeFile(join(repo, 'hello world.txt'), 'line 1\nline 2 modified\nline 3\n')
  const modStatus = await getGitStatus(repo)
  assert.equal(modStatus.counts.unstaged, 1)
  const modDiff = await getGitDiff(repo, 'hello world.txt')
  assert.equal(modDiff.added, 2)
  assert.equal(modDiff.removed, 1)

  // Stash save / list / pop
  const stashed = await saveStash(repo, { message: 'wip edits', includeUntracked: true })
  assert.equal(stashed.created, true)
  assert.equal(stashed.stashes.length, 1)
  assert.equal((await getGitStatus(repo)).counts.total, 0)

  const popped = await popStash(repo, 'stash@{0}')
  assert.equal(popped.stashes.length, 0)
  assert.equal((await getGitStatus(repo)).counts.unstaged, 1)

  // Branch create / list / switch & argument injection guards
  const createdBranch = await checkoutBranch(repo, 'feat/demo', { create: true })
  assert.equal(createdBranch.created, true)
  const branches = await getGitBranches(repo)
  assert.equal(branches.current, 'feat/demo')
  assert.ok(branches.local.some((b) => b.name === 'main'))

  await stageAll(repo)
  await unstageAll(repo)
  await stageAll(repo)
  await commitChanges(repo, 'Feature change')

  const log = await getGitLog(repo, { limit: 5 })
  assert.equal(log.length, 2)
  assert.equal(log[0].subject, 'Feature change')

  // Reject unsafe branch names, stash refs, and path traversal
  await assert.rejects(checkoutBranch(repo, '--exec=calc'), /Invalid git branch name/)
  await assert.rejects(checkoutBranch(repo, 'a..b'), /Invalid git branch name/)
  await assert.rejects(dropStash(repo, 'stash@{0};whoami'), /Invalid stash reference/)
  await assert.rejects(stageFiles(repo, ['../outside.txt']), /outside the allowed workspace|escapes/)
  await assert.rejects(getGitDiff(repo, '../outside.txt'), /outside the allowed workspace|escapes/)

  // initGitRepo on non-git folder initializes cleanly and is idempotent
  const initRes = await initGitRepo(nonGit)
  assert.equal(initRes.initialized, true)
  const initAgain = await initGitRepo(nonGit)
  assert.equal(initAgain.initialized, false)
  assert.equal((await getGitRepoInfo(nonGit)).isRepo, true)

  // summarizeStagedDiffForCommit produces deterministic conventional commit subjects
  await writeFile(join(nonGit, 'README.md'), '# hello\n')
  await stageFiles(nonGit, ['README.md'])
  const docMsg = await summarizeStagedDiffForCommit(nonGit)
  assert.match(docMsg, /^docs: add README\.md$/)
})

test('parsePorcelainZ parses renames, spaces, and branch divergence accurately', () => {
  const sample =
    '## main...origin/main [ahead 2, behind 1]\0' +
    'R  new name.ts\0old name.ts\0' +
    'MM both edited.ts\0' +
    '?? untracked file.ts\0'
  const parsed = parsePorcelainZ(sample)
  assert.equal(parsed.header.branch, 'main')
  assert.equal(parsed.header.upstream, 'origin/main')
  assert.equal(parsed.header.ahead, 2)
  assert.equal(parsed.header.behind, 1)
  assert.equal(parsed.entries.length, 3)
  assert.equal(parsed.entries[0].state, 'renamed')
  assert.equal(parsed.entries[0].origPath, 'old name.ts')
  assert.equal(parsed.entries[1].staged, true)
  assert.equal(parsed.entries[1].unstaged, true)
  assert.equal(parsed.entries[2].state, 'untracked')
})

// --- Changes hunks, external modifications, grouping, checkpoints, retention ---

test('parseUnifiedHunks and applyHunkSelection satisfy exact accept/reject/partial invariants', () => {
  const beforeLines = Array.from({ length: 40 }, (_, i) => `line ${i + 1}`)
  const afterLines = [...beforeLines]
  afterLines[1] = 'line 2 UPDATED'
  afterLines[35] = 'line 36 UPDATED'
  const before = beforeLines.join('\n') + '\n'
  const after = afterLines.join('\n') + '\n'

  const hunks = parseUnifiedHunks(before, after)
  assert.equal(hunks.length, 2)

  // Accept all === exact after; Reject all === exact before
  assert.equal(applyHunkSelection(before, after, {}, 'accept').content, after)
  assert.equal(applyHunkSelection(before, after, {}, 'reject').content, before)

  // Accept only first hunk, reject second
  const partial = applyHunkSelection(before, after, {
    [hunks[0].id]: 'accept',
    [hunks[1].id]: 'reject',
  })
  assert.ok(partial.content.includes('line 2 UPDATED'))
  assert.ok(partial.content.includes('line 36\n'))
  assert.ok(!partial.content.includes('line 36 UPDATED'))

  // Parsing raw unified diff string directly also works
  const rawDiff = [
    'diff --git a/x.ts b/x.ts',
    '--- a/x.ts',
    '+++ b/x.ts',
    hunks[0].header,
    ...hunks[0].lines,
  ].join('\n')
  const fromRaw = parseUnifiedHunks(rawDiff)
  assert.equal(fromRaw.length, 1)
  assert.equal(fromRaw[0].filePath, 'x.ts')
})

test('acceptOrRejectHunk, external edit detection, task grouping, checkpoints, and retention work safely', async (t) => {
  const root = await makeTempDir('locode-hunk-root-', t)
  const data = await makeTempDir('locode-hunk-data-', t)

  const beforeLines = Array.from({ length: 30 }, (_, i) => `row ${i + 1}`)
  const afterLines = [...beforeLines]
  afterLines[0] = 'row 1 NEW'
  afterLines[28] = 'row 29 NEW'
  const before = beforeLines.join('\r\n') + '\r\n'
  const after = afterLines.join('\r\n') + '\r\n'
  const target = join(root, 'multi.txt')
  await writeFile(target, after)

  const hunks = parseUnifiedHunks(before, after)
  assert.equal(hunks.length, 2)

  // Reject only the second hunk on disk (CRLF preserved)
  const rejected = await acceptOrRejectHunk(root, 'multi.txt', hunks[1].id, 'reject', {
    before,
    after,
  })
  const disk = await readFile(target, 'utf8')
  assert.equal(disk, rejected.content)
  assert.ok(disk.includes('row 1 NEW\r\n'))
  assert.ok(disk.includes('row 29\r\n'))
  assert.ok(!disk.includes('row 29 NEW'))

  // External modification detection
  assert.equal((await detectExternalModification(root, 'multi.txt', { content: disk })).status, 'unchanged')
  assert.equal((await detectExternalModification(root, 'multi.txt', { content: after })).status, 'modified')
  assert.equal((await detectExternalModification(root, 'missing.txt', { content: 'x' })).status, 'deleted')
  assert.equal((await detectExternalModification(root, 'multi.txt', { content: null })).status, 'created')

  // Rejecting with stale expected state throws
  await assert.rejects(
    acceptOrRejectHunk(root, 'multi.txt', hunks[0].id, 'reject', { before, after }),
    /changed externally/,
  )

  // Task grouping
  const groups = groupChangesByTask([
    { changeId: '1', name: 'a.ts', taskId: 'task-1', patch: { added: 3, removed: 1, rows: [], truncated: false }, createdAt: 100 },
    { changeId: '2', name: 'b.ts', taskId: 'task-1', kind: 'create', patch: { added: 5, removed: 0, rows: [], truncated: false }, createdAt: 200 },
    { changeId: '3', name: 'c.ts', chatId: 'chat-9', patch: { added: 1, removed: 1, rows: [], truncated: false }, createdAt: 300 },
  ])
  assert.equal(groups.length, 2)
  assert.equal(groups[0].taskId, 'chat-9')
  assert.equal(groups[1].taskId, 'task-1')
  assert.equal(groups[1].fileCount, 2)
  assert.equal(groups[1].added, 8)
  assert.equal(groups[1].created, 1)

  // Task checkpoints
  await writeFile(join(root, 'f1.ts'), 'after-1')
  await writeFile(join(root, 'f2.ts'), 'after-2')
  const cp = await saveTaskCheckpoint(
    data,
    root,
    'task-cp',
    [
      { root, name: 'f1.ts', before: 'before-1', after: 'after-1' },
      { root, name: 'f2.ts', before: null, after: 'after-2' },
    ],
    { label: 'step 1' },
  )
  assert.equal((await listTaskCheckpoints(data, root, 'task-cp')).length, 1)

  const undone = await restoreTaskCheckpoint(data, root, cp.id)
  assert.deepEqual(undone.conflicts, [])
  assert.equal(undone.restored.length, 2)
  assert.equal(await readFile(join(root, 'f1.ts'), 'utf8'), 'before-1')
  await assert.rejects(readFile(join(root, 'f2.ts')), /ENOENT/)

  const redone = await restoreTaskCheckpoint(data, root, cp.id, { redo: true })
  assert.equal(redone.restored.length, 2)
  assert.equal(await readFile(join(root, 'f1.ts'), 'utf8'), 'after-1')
  assert.equal(await readFile(join(root, 'f2.ts'), 'utf8'), 'after-2')

  // Also verify Windows case-insensitive root matching & POSIX case-sensitivity
  if (process.platform === 'win32') {
    const upperRoot = root.toUpperCase()
    const lowerRoot = root.toLowerCase()
    const cpUpper = await listTaskCheckpoints(data, upperRoot, 'task-cp')
    assert.equal(cpUpper.length, 1)
    const snapList = await listSnapshots(data, lowerRoot)
    assert.ok(snapList.length >= 2)
  }

  // Snapshot retention policy respects keepTaskIds and maxCount
  await writeFile(join(root, 'f3.ts'), 'v3')
  await saveSnapshot(data, { root, name: 'f3.ts', before: 'old', after: 'v3', taskId: 'protected', createdAt: 1 })
  await saveSnapshot(data, { root, name: 'f3.ts', before: 'old', after: 'v3', taskId: 'ephemeral', createdAt: 2 })
  const beforePrune = await listSnapshots(data, root)
  assert.ok(beforePrune.length >= 4)
  const pruned = await pruneSnapshots(data, { maxCount: 1, keepTaskIds: ['protected'] })
  assert.ok(pruned.deletedIds.length >= 1)
  const afterPrune = await listSnapshots(data, root)
  assert.ok(afterPrune.some((s) => s.taskId === 'protected'))
})

// --- Multi-shell detection & port parsers ---

test('terminal detects platform shell profiles and parses listening ports cleanly', async () => {
  const profiles = await detectShellProfiles({ forceRefresh: true })
  assert.ok(profiles.length >= 2)
  assert.ok(profiles.some((p) => p.available && p.isDefault))
  if (process.platform === 'win32') {
    const ids = profiles.map((p) => p.id)
    assert.ok(ids.includes('powershell'))
    assert.ok(ids.includes('cmd'))
    assert.ok(ids.includes('git-bash'))
    assert.ok(ids.includes('wsl'))
  }

  const fallback = await resolveShellProfile('nonexistent-shell')
  assert.ok(fallback.available)
  await assert.rejects(resolveShellProfile('nonexistent-shell', { strict: true }), /not available/)

  assert.deepEqual(listTerminalSessions(), [])
  assert.equal(killTerminalSession('missing'), false)
  assert.equal(killProjectTerminals(tmpdir()), 0)
  closeTerminals()

  // Non-string session ID must be rejected cleanly
  const sent: object[] = []
  await assert.rejects(
    terminal({ op: 'start', cwd: tmpdir(), session: 123 as unknown as string }, (_t, d) => sent.push(d)),
    /session ID/i,
  )
  // Close arriving while start is awaiting must cancel cleanly and leave zero sessions
  const raceSession = 'race-cancel-' + Date.now()
  const startPromise = terminal({ op: 'start', cwd: tmpdir(), session: raceSession }, () => {})
  const closePromise = terminal({ op: 'close', session: raceSession }, () => {})
  await Promise.all([startPromise, closePromise])
  assert.deepEqual(listTerminalSessions(), [])

  const netstatSample = [
    'Active Connections',
    '  Proto  Local Address          Foreign Address        State           PID',
    '  TCP    127.0.0.1:5173         0.0.0.0:0              LISTENING       1234',
    '  TCP    [::]:3000              [::]:0                 LISTENING       5678',
    '  TCP    127.0.0.1:5173         127.0.0.1:54321        ESTABLISHED     1234',
  ].join('\r\n')
  const parsedNetstat = parseWindowsNetstat(netstatSample)
  assert.equal(parsedNetstat.length, 2)
  assert.deepEqual(parsedNetstat[0], { address: '127.0.0.1', port: 5173, pid: 1234 })
  assert.deepEqual(parsedNetstat[1], { address: '[::]', port: 3000, pid: 5678 })

  const tasks = parseTasklistCsv('"node.exe","1234","Console","1","45,120 K"\r\n"vite.exe","5678","Console","1","12,000 K"')
  assert.equal(tasks.get(1234), 'node.exe')
  assert.equal(tasks.get(5678), 'vite.exe')

  const lsofSample = [
    'COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME',
    'node     4321 dev    21u  IPv4 12345      0t0  TCP 127.0.0.1:3000 (LISTEN)',
  ].join('\n')
  assert.deepEqual(parseLsofOutput(lsofSample), [
    { address: '127.0.0.1', port: 3000, pid: 4321, processName: 'node' },
  ])
})

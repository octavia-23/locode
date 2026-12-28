import { invoke } from '@tauri-apps/api/core'

export class BridgeError extends Error {
  readonly code?: string
  readonly path?: string
  readonly currentMtimeMs?: number
  readonly currentHash?: string

  constructor(
    message: string,
    meta?: { code?: string; path?: string; currentMtimeMs?: number; currentHash?: string },
  ) {
    super(message)
    this.name = 'BridgeError'
    this.code = meta?.code
    this.path = meta?.path
    this.currentMtimeMs = meta?.currentMtimeMs
    this.currentHash = meta?.currentHash
  }
}

type ReplyEvent<T = unknown> = {
  value?: T
  error?: string
  code?: string
  path?: string
  currentMtimeMs?: number
  currentHash?: string
}

const pending = new Map<string, (event: ReplyEvent<any>) => void>()
export const streams = new Map<string, (event: { text?: string; exitCode?: number }) => void>()

export function route(event: any) {
  if (event.type === 'terminal') {
    streams.get(event.session)?.(event)
    return true
  }
  if (event.type === 'reply') {
    pending.get(event.rid)?.(event)
    return true
  }
  if (event.type === 'exit') {
    for (const cb of pending.values()) cb({ error: 'Agent stopped.' })
    for (const cb of streams.values()) cb({ exitCode: -1 })
  }
  return false
}

const LONG_INSTALL_RPC_TIMEOUT_MS = 15 * 60_000
const DISCOVERY_SCAN_TIMEOUT_MS = 120_000
const VECTOR_INDEX_TIMEOUT_MS = 5 * 60_000

/**
 * Clean explicit RPC call without implicit type override hacks.
 */
export function call<T>(
  type: string,
  payload: Record<string, unknown> = {},
  timeoutMs = 30000,
): Promise<T> {
  const rid = crypto.randomUUID()
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => finish({ error: 'Workspace request timed out.' }), timeoutMs)
    function finish(event: ReplyEvent<T>) {
      clearTimeout(timer)
      pending.delete(rid)
      if (event.error) {
        reject(
          new BridgeError(event.error, {
            code: event.code,
            path: event.path,
            currentMtimeMs: event.currentMtimeMs,
            currentHash: event.currentHash,
          }),
        )
      } else {
        resolve(event.value!)
      }
    }
    pending.set(rid, finish)
    invoke('request', { message: { ...payload, type, rid } }).catch((error) =>
      finish({ error: String(error) }),
    )
  })
}

/**
 * Backward-compatible request helper. Uses `message.type` when provided,
 * otherwise defaults to `'workspace'`.
 */
export function request<T>(message: object): Promise<T> {
  const record = message as Record<string, unknown>
  const type = typeof record.type === 'string' ? record.type : 'workspace'
  const { type: _ignored, ...rest } = record
  return call<T>(type, rest)
}

// --- Typed API namespaces for Wave 2 UI wiring ---

export type WorkspaceEntry = {
  name: string
  path: string
  dir: boolean
  ignored?: boolean
  size?: number
  mtimeMs?: number
}

export type CodeFileResult = {
  text: string
  size: number
  sensitive: boolean
  mtimeMs: number
  hash: string
  lineCount: number
  eol: '\r\n' | '\n'
}

export type SaveFileResult = {
  path: string
  size: number
  mtimeMs: number
  hash: string
  created: boolean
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

export type ImagePreviewResult = {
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

export type ReplaceResult = {
  applied: boolean
  files: {
    path: string
    replacements: number
    beforeHash: string
    beforeMtimeMs: number
    afterSize: number
    sensitive: boolean
    sample: { line: number; before: string; after: string }[]
  }[]
  totalReplacements: number
  truncated: boolean
  conflicts?: { path: string; reason: string }[]
}

export const workspaceApi = {
  files: (
    cwd: string,
    path = '',
    query = '',
    options?: { includeIgnored?: boolean; maxEntries?: number; maxScanned?: number },
  ) =>
    call<{ entries: WorkspaceEntry[]; limited: boolean }>('workspace', {
      op: 'files',
      cwd,
      path,
      query,
      ...options,
    }),
  read: (cwd: string, path: string) =>
    call<CodeFileResult>('workspace', { op: 'read', cwd, path }),
  inspect: (cwd: string, path: string) =>
    call<FileInspection>('workspace', { op: 'inspect', cwd, path }),
  imagePreview: (cwd: string, path: string, maxBytes?: number) =>
    call<ImagePreviewResult>('workspace', { op: 'imagePreview', cwd, path, maxBytes }),
  save: (
    cwd: string,
    path: string,
    content: string,
    options?: { expectedMtimeMs?: number; expectedHash?: string; createIfMissing?: boolean },
  ) =>
    call<SaveFileResult>('workspace', {
      op: 'save',
      cwd,
      path,
      content,
      ...options,
    }),
  createFile: (cwd: string, path: string, content = '', overwrite = false) =>
    call<SaveFileResult>('workspace', { op: 'createFile', cwd, path, content, overwrite }),
  createDirectory: (cwd: string, path: string) =>
    call<{ path: string }>('workspace', { op: 'createDirectory', cwd, path }),
  rename: (cwd: string, fromPath: string, newName: string) =>
    call<{ from: string; to: string }>('workspace', { op: 'rename', cwd, fromPath, newName }),
  move: (cwd: string, fromPath: string, toPath: string, overwrite = false) =>
    call<{ from: string; to: string }>('workspace', { op: 'move', cwd, fromPath, toPath, overwrite }),
  delete: (cwd: string, path: string, recursive = false) =>
    call<{ path: string; type: 'file' | 'directory' | 'symlink' }>('workspace', {
      op: 'delete',
      cwd,
      path,
      recursive,
    }),
  search: (cwd: string, query: string, options?: Record<string, unknown>) =>
    call<SearchResult>('workspace', { op: 'search', cwd, query, options }),
  replace: (cwd: string, query: string, replacement: string, options?: Record<string, unknown>) =>
    call<ReplaceResult>('workspace', { op: 'replace', cwd, query, replacement, options }),
  pinned: (cwd: string) => call<string[]>('workspace', { op: 'pinned', cwd }),
  pin: (cwd: string, path: string) => call<string[]>('workspace', { op: 'pin', cwd, path }),
  unpin: (cwd: string, path: string) => call<string[]>('workspace', { op: 'unpin', cwd, path }),
  setPinned: (cwd: string, paths: string[]) =>
    call<string[]>('workspace', { op: 'setPinned', cwd, paths }),
  reveal: (cwd: string, path = '.') =>
    call<{ path: string }>('workspace', { op: 'reveal', cwd, path }),
  restore: (cwd: string, snapshotId: string, redo = false) =>
    call<string>('workspace', { op: 'restore', cwd, snapshotId, redo }),
  snapshots: (cwd?: string) => call<unknown[]>('workspace', { op: 'snapshots', cwd }),
  deleteSnapshot: (snapshotId: string) =>
    call<boolean>('workspace', { op: 'deleteSnapshot', snapshotId }),
  pruneSnapshots: (policy?: Record<string, unknown>) =>
    call<{ deletedIds: string[]; remainingCount: number; remainingBytes: number }>('workspace', {
      op: 'pruneSnapshots',
      policy,
    }),
}

export const gitApi = {
  info: (cwd: string) => call<any>('git', { op: 'info', cwd }),
  status: (cwd: string) => call<any>('git', { op: 'status', cwd }),
  branches: (cwd: string) => call<any>('git', { op: 'branches', cwd }),
  checkout: (cwd: string, branch: string, options?: { create?: boolean; startPoint?: string }) =>
    call<{ branch: string; created: boolean }>('git', { op: 'checkout', cwd, branch, ...options }),
  diff: (cwd: string, path?: string, options?: { staged?: boolean; context?: number; maxBytes?: number }) =>
    call<any>('git', { op: 'diff', cwd, path, ...options }),
  log: (cwd: string, options?: { limit?: number; path?: string; ref?: string }) =>
    call<any[]>('git', { op: 'log', cwd, ...options }),
  stage: (cwd: string, paths: string[]) => call<any>('git', { op: 'stage', cwd, paths }),
  unstage: (cwd: string, paths: string[]) => call<any>('git', { op: 'unstage', cwd, paths }),
  stageAll: (cwd: string) => call<any>('git', { op: 'stageAll', cwd }),
  unstageAll: (cwd: string) => call<any>('git', { op: 'unstageAll', cwd }),
  commit: (cwd: string, message: string, options?: { amend?: boolean; allowEmpty?: boolean }) =>
    call<{ hash: string; shortHash: string; summary: string }>('git', {
      op: 'commit',
      cwd,
      message,
      ...options,
    }),
  discard: (cwd: string, paths: string[]) => call<any>('git', { op: 'discard', cwd, paths }),
  stashes: (cwd: string) => call<any[]>('git', { op: 'stashes', cwd }),
  stashSave: (cwd: string, options?: { message?: string; includeUntracked?: boolean }) =>
    call<any>('git', { op: 'stashSave', cwd, ...options }),
  stashPop: (cwd: string, ref?: string) => call<any>('git', { op: 'stashPop', cwd, ref }),
  stashApply: (cwd: string, ref?: string) => call<any>('git', { op: 'stashApply', cwd, ref }),
  stashDrop: (cwd: string, ref: string) => call<any>('git', { op: 'stashDrop', cwd, ref }),
  init: (cwd: string) => call<{ initialized: boolean; path: string }>('git', { op: 'init', cwd }),
  generateCommitMessage: (cwd: string) =>
    call<{ message: string; source: 'model' | 'diff-summary' }>('git', {
      op: 'generateCommitMessage',
      cwd,
    }),
}

export const terminalApi = {
  profiles: (refresh = false) =>
    call<any[]>('terminal', { op: 'profiles', refresh }),
  list: (cwd?: string) => call<any[]>('terminal', { op: 'list', cwd }),
  start: (payload: {
    session: string
    cwd: string
    cols?: number
    rows?: number
    shell?: string
    label?: string
  }) => call<{ ok: boolean; session: string; pid: number }>('terminal', { op: 'start', ...payload }),
  write: (session: string, data: string) =>
    invoke('request', { message: { type: 'terminal', op: 'write', session, data } }),
  resize: (session: string, cols: number, rows: number) =>
    invoke('request', { message: { type: 'terminal', op: 'resize', session, cols, rows } }),
  close: (session: string) =>
    invoke('request', { message: { type: 'terminal', op: 'close', session } }),
  killProject: (cwd: string) => call<{ killed: number }>('terminal', { op: 'killProject', cwd }),
  killAll: () => call<{ killed: number }>('terminal', { op: 'killAll' }),
  ports: (options?: { pids?: number[]; timeoutMs?: number }) =>
    call<any[]>('terminal', { op: 'ports', ...options }),
}

export const changesApi = {
  parseHunks: (beforeOrDiff: string, after?: string) =>
    call<any[]>('changes', { op: 'parseHunks', beforeOrDiff, after }),
  applyHunks: (
    before: string,
    after: string,
    decisions: Record<string, 'accept' | 'reject'>,
    defaultDecision: 'accept' | 'reject' = 'accept',
  ) => call<any>('changes', { op: 'applyHunks', before, after, decisions, defaultDecision }),
  decideHunk: (
    cwd: string,
    path: string,
    hunkId: string,
    decision: 'accept' | 'reject',
    context: { before: string | null; after: string | null; expectedCurrentHash?: string },
  ) => call<any>('changes', { op: 'decideHunk', cwd, path, hunkId, decision, context }),
  detectExternal: (
    cwd: string,
    path: string,
    expected: { content?: string | null; hash?: string; mtimeMs?: number },
  ) => call<any>('changes', { op: 'detectExternal', cwd, path, expected }),
  groupByTask: (records: unknown[]) => call<any[]>('changes', { op: 'groupByTask', records }),
  saveCheckpoint: (
    cwd: string,
    taskId: string,
    snapshots: unknown[],
    meta?: { chatId?: string; label?: string },
  ) => call<any>('changes', { op: 'saveCheckpoint', cwd, taskId, snapshots, meta }),
  checkpoints: (cwd?: string, taskId?: string) =>
    call<any[]>('changes', { op: 'checkpoints', cwd, taskId }),
  restoreCheckpoint: (
    cwd: string,
    checkpointId: string,
    options?: { redo?: boolean; skipConflicts?: boolean },
  ) => call<any>('changes', { op: 'restoreCheckpoint', cwd, checkpointId, ...options }),
  prune: (policy?: Record<string, unknown>) => call<any>('changes', { op: 'prune', policy }),
}

export const inferenceApi = {
  hardware: () => call<any>('inference', { op: 'hardware' }),
  modes: () => call<any[]>('inference', { op: 'modes' }),
  active: () => call<any | null>('inference', { op: 'active' }),
  inspectModel: (path: string) => call<any>('inference', { op: 'inspectModel', path }),
  estimateLoad: (
    path: string,
    options?: { context?: number; mmproj?: string | null; engine?: Record<string, unknown> },
  ) => call<any>('inference', { op: 'estimateLoad', path, ...options }),
  clearWorkingConfig: (path: string) =>
    call<{ ok: boolean }>('inference', { op: 'clearWorkingConfig', path }),
  engines: () =>
    call<{
      llamacpp: { cuda?: string; vulkan?: string }
      strata: {
        installed: boolean
        exePath?: string
        controlDir?: string
        canPreparePack: boolean
        canServeOpenAI: boolean
      }
    }>('inference', { op: 'engines' }),
  selectEngine: (
    path: string,
    options?: { preferredEngine?: 'auto' | 'llamacpp' | 'strata'; serverPath?: string },
  ) =>
    call<{
      engine: 'llamacpp' | 'strata'
      reason: string
      warnings: string[]
      requiresPackPreparation?: boolean
    }>('inference', { op: 'selectEngine', path, ...options }),
  prepareStrataPack: (path: string) =>
    call<{
      dir: string
      packDir: string
      trunkPath: string
      plePath?: string
      profilePath: string
      ready: boolean
    }>('inference', { op: 'prepareStrataPack', path }, LONG_INSTALL_RPC_TIMEOUT_MS),
  cudaRuntimeStatus: () =>
    call<{
      supported: boolean
      installed: boolean
      version: string
      cudaVersion: string
      installDir: string
      serverPath?: string
      missingFiles: string[]
      installedBytes: number
      downloadBytes: number
      nvidiaDetected: boolean
    }>('inference', { op: 'cudaRuntimeStatus' }),
  installCudaRuntime: () =>
    call<{
      supported: boolean
      installed: boolean
      version: string
      cudaVersion: string
      installDir: string
      serverPath?: string
      missingFiles: string[]
      installedBytes: number
      downloadBytes: number
      nvidiaDetected: boolean
    }>('inference', { op: 'installCudaRuntime' }, LONG_INSTALL_RPC_TIMEOUT_MS),
  removeCudaRuntime: () =>
    call<{
      supported: boolean
      installed: boolean
      version: string
      cudaVersion: string
      installDir: string
      serverPath?: string
      missingFiles: string[]
      installedBytes: number
      downloadBytes: number
      nvidiaDetected: boolean
    }>('inference', { op: 'removeCudaRuntime' }),
}

export const chatsApi = {
  load: <T = unknown>() => call<T[]>('chats', { op: 'load' }),
  save: (chats: unknown[]) => call<{ ok: boolean; bytes: number }>('chats', { op: 'save', chats }),
}

export const discoveryApi = {
  dirs: () => call<any[]>('discovery', { op: 'dirs' }),
  scan: (options?: Record<string, unknown>) =>
    call<any>('discovery', { op: 'scan', ...options }, DISCOVERY_SCAN_TIMEOUT_MS),
  recommend: (options?: { hardware?: Record<string, unknown>; mode?: string; limit?: number }) =>
    call<any[]>('discovery', { op: 'recommend', ...options }),
}

export const metricsApi = {
  record: (metric: Record<string, unknown>, maxEntries?: number) =>
    call<any>('metrics', { op: 'record', metric, maxEntries }),
  query: (filter?: Record<string, unknown>) => call<any[]>('metrics', { op: 'query', filter }),
  summary: (filter?: Record<string, unknown>) => call<any[]>('metrics', { op: 'summary', filter }),
  compare: (
    labelA: string,
    filterA: Record<string, unknown>,
    labelB: string,
    filterB: Record<string, unknown>,
  ) => call<any>('metrics', { op: 'compare', labelA, filterA, labelB, filterB }),
  export: (format: 'json' | 'csv' = 'json', filter?: Record<string, unknown>) =>
    call<string>('metrics', { op: 'export', format, filter }),
  clear: () => call<{ ok: boolean }>('metrics', { op: 'clear' }),
}

export const diagnosticsApi = {
  export: (options?: { appVersion?: string; logs?: string[]; notes?: string }) =>
    call<{ report: any; json: string; markdown: string }>('diagnostics', {
      op: 'export',
      ...options,
    }),
}

export type PromptCategory =
  | 'Review'
  | 'Refactor'
  | 'Debug'
  | 'Test'
  | 'Architecture'
  | 'Explain'
  | 'Custom'

export type PromptTemplate = {
  id: string
  title: string
  category: PromptCategory
  description?: string
  content: string
  pinned: boolean
  builtIn: boolean
  createdAt: number
  updatedAt: number
}

export const promptsApi = {
  list: () => call<PromptTemplate[]>('prompts', { op: 'list' }),
  save: (template: {
    id?: string
    title: string
    category?: PromptCategory
    description?: string
    content: string
    pinned?: boolean
  }) => call<PromptTemplate>('prompts', { op: 'save', template }),
  delete: (id: string) => call<boolean>('prompts', { op: 'delete', id }),
  duplicate: (id: string) => call<PromptTemplate>('prompts', { op: 'duplicate', id }),
  pin: (id: string, pinned?: boolean) =>
    call<PromptTemplate>('prompts', { op: 'pin', id, pinned }),
  render: (
    content: string,
    vars: Partial<Record<'file' | 'selection' | 'diff' | 'cwd', string>>,
  ) => call<string>('prompts', { op: 'render', content, vars }),
}

export const memoryApi = {
  rules: (cwd: string) =>
    call<{
      files: {
        file: string
        path: string
        source: string
        scope: 'global' | 'project'
        content: string
        truncated: boolean
        chars: number
        estimatedTokens: number
      }[]
      editable: string[]
    }>('memory', { op: 'rules', cwd }),
  saveRule: (cwd: string, filename: 'LOCODE.md' | 'AGENTS.md', content: string) =>
    call<{ ok: boolean; filename: string; path: string }>('memory', {
      op: 'saveRule',
      cwd,
      filename,
      content,
    }),
  deleteRule: (cwd: string, filename: 'LOCODE.md' | 'AGENTS.md') =>
    call<{ ok: boolean; deleted: boolean; filename: string }>('memory', {
      op: 'deleteRule',
      cwd,
      filename,
    }),
  list: (cwd: string) => call<any>('memory', { op: 'list', cwd }),
  save: (
    cwd: string,
    entry: {
      id?: string
      kind: 'command' | 'convention' | 'note' | 'fact'
      key: string
      value: string
      source?: 'user' | 'learned' | 'auto'
    },
  ) => call<any>('memory', { op: 'save', cwd, entry }),
  delete: (cwd: string, id: string) => call<boolean>('memory', { op: 'delete', cwd, id }),
  clear: (cwd: string, keepUserEntries = false) =>
    call<{ ok: boolean }>('memory', { op: 'clear', cwd, keepUserEntries }),
}

export type VectorChunkHit = {
  path: string
  startLine: number
  endLine: number
  score: number
  lexicalScore: number
  vectorScore: number
  symbol?: string
  snippet: string
}

export type VectorIndexStatus = {
  cwd: string
  fileCount: number
  chunkCount: number
  indexBytes: number
  hasEmbeddings: boolean
  updatedAt: string | null
  vramUsageMb: 0
}

export const vectorApi = {
  status: (cwd: string) => call<VectorIndexStatus>('vector', { op: 'status', cwd }),
  index: (cwd: string, options?: { force?: boolean }) =>
    call<VectorIndexStatus>('vector', { op: 'index', cwd, ...options }, VECTOR_INDEX_TIMEOUT_MS),
  search: (cwd: string, query: string, options?: { limit?: number; pathPrefix?: string }) =>
    call<VectorChunkHit[]>('vector', { op: 'search', cwd, query, ...options }),
  clear: (cwd: string) => call<{ ok: boolean }>('vector', { op: 'clear', cwd }),
}

export type ContextCompactionEvent = {
  turn: number
  beforeTokens: number
  afterTokens: number
  timestamp: string
}

export type RawContextPreview = {
  system: string
  toolNames: string[]
  messagesCount: number
  breakdown: any
  messages: { role: string; name?: string; content: string; truncated?: boolean }[]
}

export const contextApi = {
  raw: (chatId?: string, options?: { maxCharsPerMessage?: number; maxMessages?: number }) =>
    call<RawContextPreview | null>('context', { op: 'raw', chatId, ...options }),
  compact: (
    chatId?: string,
    options?: { keepRecentMessages?: number; synthesizedFindings?: string },
  ) =>
    call<{
      beforeTokens: number
      afterTokens: number
      compacted: boolean
      event: ContextCompactionEvent | null
      breakdown: any | null
    }>('context', { op: 'compact', chatId, options }),
}

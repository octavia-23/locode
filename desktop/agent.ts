import { createInterface } from 'node:readline'
import { lstat, mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import { basename, extname, isAbsolute, join, resolve } from 'node:path'
import { randomUUID } from 'node:crypto'
import { AgentLoop } from '../src/agent/loop.js'
import { resolveSafePath } from '../src/tools/security.js'
import {
  acceptOrRejectHunk,
  applyHunkSelection,
  detectExternalModification,
  groupChangesByTask,
  listTaskCheckpoints,
  parseUnifiedHunks,
  previewFiles,
  pruneSnapshotsPolicy,
  restoreTaskCheckpoint,
  saveTaskCheckpoint,
} from './changes.js'
import {
  WorkspaceConflictError,
  createDirectory,
  createFile,
  deleteEntry,
  deleteSnapshot,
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
  restoreSnapshot,
  revealInExplorer,
  rootsMatch,
  saveFile,
  saveSnapshot,
  searchWorkspace,
  setPinnedFiles,
  unpinFile,
} from './workspace.js'
import {
  applyStash,
  checkoutBranch,
  commitChanges,
  discardFileChanges,
  dropStash,
  getGitBranches,
  getGitDiff,
  getGitLog,
  getGitRepoInfo,
  getGitStatus,
  initGitRepo,
  listStashes,
  popStash,
  saveStash,
  stageAll,
  stageFiles,
  summarizeStagedDiffForCommit,
  unstageAll,
  unstageFiles,
} from './git.js'
import { terminal, closeTerminals } from './terminal.js'
import { calibrate } from './calibration.js'
import {
  activate,
  activeModel,
  getActiveApiBase,
  getActiveModelAlias,
  prepareStrataPackForModel,
  clearLastWorkingConfig,
  deviceLabel,
  estimateModelLoad,
  getHardwareInfo,
  modelArchitectures,
  inspectModelFile,
  library,
  listAvailableEngines,
  listOptimizationModes,
  selectInferenceEngine,
  discoverStrataRuntime,
  inspectStrataPack,
  loadLocal,
  serverExited,
  stopLocal,
} from './local.js'
import { checkDemo, createDemo } from './demos.js'
import {
  getCudaRuntimeStatus,
  installCudaRuntime,
  removeCudaRuntime,
} from './cuda-runtime.js'
import {
  resolveContext,
  resolveThinking,
  type EngineConfig,
  type ThinkingLevel,
} from './catalog.js'
import {
  defaultModelSearchDirs,
  discoverLocalModels,
  recommendCatalogModels,
  type DiscoveryHardware,
} from './discovery.js'
import {
  clearMetrics,
  compareConfigs,
  exportMetrics,
  queryMetrics,
  recordMetric,
  summarizeByModel,
} from './metrics.js'
import { exportDiagnosticBundle } from './diagnostics.js'
import {
  deletePromptTemplate,
  duplicatePromptTemplate,
  listPromptTemplates,
  renderPromptTemplate,
  savePromptTemplate,
  togglePinPromptTemplate,
} from './prompts.js'
import {
  EDITABLE_INSTRUCTION_FILES,
  ProjectMemory,
  deleteInstructionFile,
  loadInstructionFiles,
  saveInstructionFile,
  type EditableInstructionFile,
} from '../src/agent/memory.js'
import { LocalVectorIndex } from '../src/agent/vector-index.js'
import { TerminalRenderer } from '../src/ui/renderer.js'
import { AGENT_TASK_MODES, type AgentTaskMode } from '../src/agent/small-model.js'
import { SUPPORTED_PROVIDERS, getSharedLlamaRuntime } from '../src/providers/factory.js'
import type {
  AgentContext,
  ChatImage,
  ProviderType,
  ThinkingLevel as CoreThinkingLevel,
} from '../src/types.js'

import { imageMimeFromPath } from './image-formats.js'
const CHAT_IMAGE_MIMES = new Set([
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/gif',
])
const MAX_IMAGE_BYTES = 8 * 1024 * 1024
const MAX_CHATS_BYTES = 32 * 1024 * 1024
const MAX_WORKER_LOGS = 200
const recentWorkerLogs: string[] = []
let cudaInstallInFlight: Promise<unknown> | null = null

function recordWorkerLog(level: string, text: string) {
  const line = `[${new Date().toISOString()}] [${level}] ${text}`.slice(0, 400)
  recentWorkerLogs.push(line)
  if (recentWorkerLogs.length > MAX_WORKER_LOGS) recentWorkerLogs.shift()
}

type Task = {
  id: string
  chat: string
  chatId?: string
  cwd: string
  prompt: string
  mode?: 'auto' | AgentTaskMode
  images?: ChatImage[]
  provider: ProviderType
  model: string
  endpoint: string
  key?: string
  auto: boolean
  fast?: boolean
  demoFile?: string
  gguf?: string
  context?: number
  mmproj?: string | null
  thinking?: ThinkingLevel
  engine?: EngineConfig
}

const dataDir = process.argv[2]
let current: { id: string; controller: AbortController } | undefined
let loading: AbortController | undefined
const approvals = new Map<string, (allowed: boolean) => void>()
const allowedImagePaths = new Set<string>()
const MAX_RETAINED_CONTEXT_AGENTS = 3
const contextAgents = new Map<string, AgentLoop>()
let lastContextChatId: string | undefined

function rememberContextAgent(chatId: string, agent: AgentLoop) {
  contextAgents.delete(chatId)
  contextAgents.set(chatId, agent)
  lastContextChatId = chatId
  while (contextAgents.size > MAX_RETAINED_CONTEXT_AGENTS) {
    const oldestKey = contextAgents.keys().next().value
    if (oldestKey !== undefined) contextAgents.delete(oldestKey)
    else break
  }
}

function getContextAgent(chatId?: string): { chatId: string; agent: AgentLoop } | undefined {
  const key = chatId && chatId.trim() ? chatId.trim() : lastContextChatId
  if (!key) return undefined
  const found = contextAgents.get(key)
  if (found) return { chatId: key, agent: found }
  return undefined
}

function requireString(value: unknown, label: string): string {
  if (typeof value !== 'string' || !value.trim()) throw Error(`Invalid ${label}.`)
  return value
}

function optionalString(value: unknown): string | undefined {
  return typeof value === 'string' ? value : undefined
}

function requireStringArray(value: unknown, label: string): string[] {
  if (!Array.isArray(value) || value.some((v) => typeof v !== 'string')) {
    throw Error(`Invalid ${label}.`)
  }
  return value
}

function validateHttpEndpoint(raw: string): string {
  const trimmed = raw.trim()
  if (!trimmed) return 'http://127.0.0.1:11434'
  let parsed: URL
  try {
    parsed = new URL(trimmed)
  } catch {
    throw Error('Invalid server URL. Enter a valid http:// or https:// address.')
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw Error('Server URL must use http:// or https://.')
  }
  if (!parsed.hostname) {
    throw Error('Server URL is missing a hostname.')
  }
  return parsed.toString()
}

function hasValidImageMagic(bytes: Buffer, mime: string): boolean {
  if (mime === 'image/png') {
    return (
      bytes.length >= 8 &&
      bytes[0] === 0x89 &&
      bytes[1] === 0x50 &&
      bytes[2] === 0x4e &&
      bytes[3] === 0x47 &&
      bytes[4] === 0x0d &&
      bytes[5] === 0x0a &&
      bytes[6] === 0x1a &&
      bytes[7] === 0x0a
    )
  }
  if (mime === 'image/jpeg') {
    return bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff
  }
  if (mime === 'image/gif') {
    const hdr = bytes.toString('ascii', 0, 6)
    return hdr === 'GIF87a' || hdr === 'GIF89a'
  }
  if (mime === 'image/webp') {
    return (
      bytes.length >= 12 &&
      bytes.toString('ascii', 0, 4) === 'RIFF' &&
      bytes.toString('ascii', 8, 12) === 'WEBP'
    )
  }
  return false
}

function send(type: string, data: object = {}) {
  if (type === 'error' || type === 'localError' || type === 'warning') {
    const text = (data as { text?: unknown }).text
    if (typeof text === 'string' && text.trim()) recordWorkerLog(type, text)
  }
  const event = { type, id: current?.id, ...data }
  process.stdout.write('\nLOCODE:' + JSON.stringify(event) + '\n')
}

function replyError(rid: string | undefined, error: unknown) {
  if (!rid) return
  if (error instanceof WorkspaceConflictError) {
    send('reply', {
      rid,
      error: error.message,
      code: error.code,
      path: error.path,
      currentMtimeMs: error.currentMtimeMs,
      currentHash: error.currentHash,
    })
    return
  }
  send('reply', {
    rid,
    error: error instanceof Error ? error.message : String(error),
  })
}

class DesktopRenderer extends TerminalRenderer {
  startSpinner(text: string) {
    send('status', { text })
  }
  stopSpinner() {}
  printAssistantMessage(text: string) {
    send('assistant', { text })
  }
  printError(text: string) {
    send('error', { text })
  }
  printWarning(text: string) {
    send('warning', { text })
  }
  printSuccess(text: string) {
    send('success', { text })
  }
  printToolCall(name: string, args: Record<string, unknown>) {
    send('status', { text: [name.replaceAll('_', ' '), args.path].filter(Boolean).join(' '), transient: true })
  }
  printToolResult(name: string, result: string, failed = false) {
    send('tool', { name, text: result.slice(0, 8000), failed })
  }
  printDiff(path: string, before: string, after: string) {
    send('diff', { name: path, text: before.slice(0, 20000), after: after.slice(0, 20000) })
  }
  printTelemetry() {}
  printMentionedFiles(files: string[]) {
    send('status', { text: 'Reading ' + files.join(', ') })
  }
}

function cancel() {
  current?.controller.abort()
  for (const resolveApproval of approvals.values()) resolveApproval(false)
  approvals.clear()
}

async function ollamaModels(endpoint: string, signal?: AbortSignal): Promise<string[]> {
  const host = validateHttpEndpoint(typeof endpoint === 'string' ? endpoint : '')
  const timeout = AbortSignal.timeout(4000)
  try {
    const response = await fetch(new URL('/api/tags', host), {
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    })
    if (!response.ok) throw new Error(response.statusText)
    const result = (await response.json()) as { models: { name: string }[] }
    return result.models.map((model) => model.name)
  } catch (err) {
    if (err instanceof Error && /Server URL|Invalid server/i.test(err.message)) throw err
    throw new Error('Could not reach Ollama. Start Ollama or choose a different server in Models.')
  }
}

async function run(task: Task) {
  if (current) return send('error', { id: task.id, text: 'Another task is running.' })
  const controller = new AbortController()
  current = { id: task.id, controller }
  let agent: AgentLoop | undefined
  const runStartMs = Date.now()
  let firstTokenAtMs: number | undefined
  let lastUsage: {
    promptTokens?: number
    completionTokens?: number
    tokensPerSecond?: number
    prefillTokensPerSecond?: number
    durationMs?: number
  } | undefined
  const targetChatId = typeof task.chatId === 'string' && task.chatId ? task.chatId : task.chat
  const emitBudget = () => {
    if (!agent) return
    try {
      send('contextBudget', { chatId: targetChatId, budget: agent.getContextBudget() })
    } catch {
      // Telemetry emission must never interrupt the task.
    }
  }
  try {
    if (
      typeof task.chat !== 'string' ||
      !/^[a-f0-9-]{36}$/.test(task.chat) ||
      typeof task.cwd !== 'string' ||
      !isAbsolute(task.cwd) ||
      !(await stat(task.cwd)).isDirectory()
    ) {
      throw new Error('Select an existing project folder.')
    }
    if (typeof task.prompt !== 'string') {
      throw new Error('Prompt must be a string.')
    }
    const endpoint = task.endpoint ? validateHttpEndpoint(task.endpoint) : ''
    const fastLocal =
      task.provider === 'llamacpp' && !endpoint && !!(task.fast || task.demoFile)
    const thinkingSpec = resolveThinking(fastLocal ? 'off' : task.thinking)
    const context: AgentContext = {
      cwd: task.cwd,
      model: task.model,
      provider: task.provider,
      ollamaHost: endpoint || 'http://127.0.0.1:11434',
      apiBase: endpoint || undefined,
      apiKey: task.key || undefined,
      autoApprove: !task.demoFile && task.auto === true,
      fastLocal,
      demoFile: task.demoFile,
      previewEdit: async (tool, args) => {
        if (
          task.demoFile &&
          (tool !== 'edit_file' ||
            typeof args.path !== 'string' ||
            !rootsMatch(resolve(task.cwd, args.path), resolve(task.cwd, task.demoFile)))
        )
          return
        const fileChanges = await previewFiles(task.cwd, tool, args)
        if (!fileChanges.length) return
        const changeId = randomUUID()
        for (const { name, patch } of fileChanges) send('patch', { changeId, name, patch })
        return async (status) => {
          for (const { name, snapshot } of fileChanges) {
            const snapshotId =
              status === 'success'
                ? await saveSnapshot(dataDir, { ...snapshot, chatId: task.chat, taskId: task.id }).catch(
                    () => undefined,
                  )
                : undefined
            send('patchStatus', { changeId, status, name, snapshotId })
          }
        }
      },
      interactive: true,
      signal: controller.signal,
      maxOutputTokens: thinkingSpec.maxOutputTokens,
      thinkingLevel: thinkingSpec.id as CoreThinkingLevel,
      ...(thinkingSpec.budget > 0 ? { reasoningBudget: thinkingSpec.budget } : {}),
      fileCheckpointsOnly: true,
      sessionDir: join(dataDir, 'chats', task.chat),
      onToken: (text) => {
        if (firstTokenAtMs === undefined) firstTokenAtMs = Date.now()
        send('token', { text })
      },
      onReasoning: (text) => {
        if (firstTokenAtMs === undefined) firstTokenAtMs = Date.now()
        send('reasoning', { text })
      },
      onUsage: (usage) => {
        lastUsage = usage
        emitBudget()
        send('usage', {
          tokens: usage.totalTokens,
          promptTokens: usage.promptTokens,
          completionTokens: usage.completionTokens,
          durationMs: usage.durationMs,
          genTps: usage.tokensPerSecond > 0 ? usage.tokensPerSecond : undefined,
          prefillTps:
            usage.prefillTokensPerSecond && usage.prefillTokensPerSecond > 0
              ? usage.prefillTokensPerSecond
              : undefined,
          promptMs: usage.promptMs,
          predictedMs: usage.predictedMs,
        })
      },
      confirmTool: (name, args, reason) =>
        new Promise((resolveApproval) => {
          if (controller.signal.aborted) return resolveApproval(false)
          const ticket = randomUUID()
          approvals.set(ticket, resolveApproval)
          send('approval', { ticket, name, reason, text: JSON.stringify(args, null, 2) })
        }),
    }
    if (task.provider === 'llamacpp') {
      if (endpoint) {
        context.apiBase = endpoint
        if (task.context !== undefined) context.numCtx = resolveContext(task.context, task.context)
      } else {
        if (!task.gguf) throw Error('Select a local file in Models before sending a message.')
        context.numCtx = await activate(
          task.gguf,
          controller.signal,
          (type, data) => {
            if (type === 'localProgress') send('status', data)
            else send(type, data)
          },
          task.context,
          task.mmproj,
          thinkingSpec.id,
          task.engine,
        )
        context.model = getActiveModelAlias()
        if (activeModel()?.engine === 'strata') {
          context.apiBase = getActiveApiBase()
        }
        if (task.images && task.images.length > 0 && !activeModel()?.vision) {
          throw Error(
            'Attach a vision projector (mmproj) in Models to send images to this local model.',
          )
        }
      }
    } else if (task.context !== undefined) {
      context.numCtx = resolveContext(task.context, task.context)
    }
    if (task.provider === 'ollama') {
      send('status', { text: 'Checking Ollama…' })
      const models = await ollamaModels(endpoint, controller.signal)
      if (!models.some((model) => model === task.model || model === task.model + ':latest')) {
        throw new Error(
          'Ollama does not have ' + task.model + '. Choose an installed model in Models.',
        )
      }
    }
    agent = new AgentLoop(context, new DesktopRenderer())
    rememberContextAgent(targetChatId, agent)
    agent.setOnCompacted((evt) => {
      send('compacted', {
        chatId: targetChatId,
        turn: evt.turn,
        beforeTokens: evt.beforeTokens,
        afterTokens: evt.afterTokens,
        timestamp: evt.timestamp,
      })
    })
    const requestedMode =
      typeof task.mode === 'string' &&
      task.mode !== 'auto' &&
      (AGENT_TASK_MODES as readonly string[]).includes(task.mode)
        ? (task.mode as AgentTaskMode)
        : undefined
    agent.setMode(requestedMode)
    send('status', { text: 'Opening workspace…' })
    await agent.init()
    emitBudget()
    const validImages = Array.isArray(task.images)
      ? task.images.filter(
          (img) =>
            typeof img?.url === 'string' &&
            /^data:image\/(png|jpeg|webp|gif);base64,/i.test(img.url),
        )
      : undefined
    if (!controller.signal.aborted) await agent.run(task.prompt, validImages)
    emitBudget()
    if (task.demoFile && !controller.signal.aborted && basename(task.demoFile) === task.demoFile) {
      const passed = checkDemo(task.demoFile, await readFile(join(task.cwd, task.demoFile), 'utf8'))
      send(passed ? 'success' : 'warning', {
        text: passed
          ? 'Demo complete. The file matches the expected edit.'
          : 'The demo file does not match the expected edit. Review the changes or try a fresh copy.',
      })
    }
  } catch (error) {
    if (!controller.signal.aborted)
      send('error', { text: error instanceof Error ? error.message : String(error) })
  } finally {
    const active = activeModel()
    if (active && task.provider === 'llamacpp' && !task.endpoint && !controller.signal.aborted) {
      try {
        const hw = await getHardwareInfo().catch(() => undefined)
        const budget = agent?.getContextBudget()
        await recordMetric(dataDir, {
          modelId: active.path,
          modelName: active.name,
          optimizationMode: active.optimizationMode ?? task.engine?.optimizationMode ?? 'balanced',
          contextSize: active.context,
          gpuLayers: active.nGpuLayers,
          kvCache: active.kvCache,
          backend: active.backend,
          ttftMs: firstTokenAtMs !== undefined ? Math.max(0, firstTokenAtMs - runStartMs) : undefined,
          promptTps:
            lastUsage?.prefillTokensPerSecond && lastUsage.prefillTokensPerSecond > 0
              ? lastUsage.prefillTokensPerSecond
              : undefined,
          genTps:
            lastUsage?.tokensPerSecond && lastUsage.tokensPerSecond > 0
              ? lastUsage.tokensPerSecond
              : undefined,
          promptTokens: lastUsage?.promptTokens,
          tokensGenerated: lastUsage?.completionTokens,
          peakRamMb: hw ? Math.max(0, Math.round(hw.ram - hw.available)) : undefined,
          peakVramMb: hw && active.backend !== 'cpu' ? Math.max(0, Math.round(hw.vram - hw.freeVram)) : undefined,
          contextUtilization: budget?.utilization,
          hardwareFingerprint: active.hardwareFingerprint ?? hw?.fingerprint,
        })
      } catch {
        // Telemetry errors must never fail or interrupt a task.
      }
    }
    await agent?.close().catch(() => {})
    send('done', { cancelled: controller.signal.aborted })
    current = undefined
    if (!measured && activeModel()) void benchmark()
  }
}

const input = createInterface({ input: process.stdin })
let measuring: AbortController | undefined
let measured = false

function pauseBenchmark() {
  if (measuring) {
    measuring.abort()
    measuring = undefined
    send('calibration', { phase: 'paused' })
  }
}

async function benchmark(force = false) {
  const model = activeModel()
  if (!model || current || measuring) return
  const task = new AbortController()
  measuring = task
  send('calibration', { phase: 'measuring' })
  try {
    const result = await calibrate(
      dataDir,
      model,
      getActiveApiBase(),
      await deviceLabel(model.backend),
      task.signal,
      force,
      {hardwareFingerprint:model.hardwareFingerprint},
    )
    if (!task.signal.aborted) {
      measured = true
      try {
        const hw = await getHardwareInfo().catch(() => undefined)
        await recordMetric(dataDir, {
          modelId: model.path,
          modelName: model.name,
          optimizationMode: model.optimizationMode ?? 'balanced',
          contextSize: model.context,
          gpuLayers: model.nGpuLayers,
          kvCache: model.kvCache,
          backend: model.backend,
          promptTps: result.prefill > 0 ? result.prefill : undefined,
          genTps: result.decode > 0 ? result.decode : undefined,
          peakRamMb: hw ? Math.max(0, Math.round(hw.ram - hw.available)) : undefined,
          peakVramMb: hw && model.backend !== 'cpu' ? Math.max(0, Math.round(hw.vram - hw.freeVram)) : undefined,
          hardwareFingerprint: model.hardwareFingerprint ?? hw?.fingerprint,
        })
      } catch {
        // Telemetry errors must never fail calibration.
      }
      send('calibration', { phase: 'ready', result })
    }
  } catch (error) {
    if (!task.signal.aborted) {
      measured = true
      send('calibration', {
        phase: 'failed',
        text: error instanceof Error ? error.message : String(error),
      })
    }
  } finally {
    if (measuring === task) measuring = undefined
  }
}

async function handleWorkspace(request: Record<string, any>) {
  const op = requireString(request.op, 'workspace operation')
  switch (op) {
    case 'files':
      return listFiles(
        requireString(request.cwd, 'project path'),
        typeof request.path === 'string' ? request.path : '',
        optionalString(request.query) ?? '',
        {
          ...(request.includeIgnored !== undefined ? { includeIgnored: request.includeIgnored === true } : {}),
          ...(typeof request.maxEntries === 'number' ? { maxEntries: request.maxEntries } : {}),
          ...(typeof request.maxScanned === 'number' ? { maxScanned: request.maxScanned } : {}),
        },
      )
    case 'read':
      return readCode(requireString(request.cwd, 'project path'), requireString(request.path, 'file path'))
    case 'inspect':
      return inspectFile(requireString(request.cwd, 'project path'), requireString(request.path, 'file path'))
    case 'imagePreview':
      return readImagePreview(
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'image path'),
        typeof request.maxBytes === 'number' ? { maxBytes: request.maxBytes } : undefined,
      )
    case 'save':
      return saveFile(
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'file path'),
        typeof request.content === 'string' ? request.content : '',
        {
          ...(typeof request.expectedMtimeMs === 'number'
            ? { expectedMtimeMs: request.expectedMtimeMs }
            : {}),
          ...(typeof request.expectedHash === 'string'
            ? { expectedHash: request.expectedHash }
            : {}),
          ...(request.createIfMissing !== undefined
            ? { createIfMissing: request.createIfMissing === true }
            : {}),
        },
      )
    case 'createFile':
      return createFile(
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'file path'),
        typeof request.content === 'string' ? request.content : '',
        { overwrite: request.overwrite === true },
      )
    case 'createDirectory':
      return createDirectory(
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'folder path'),
      )
    case 'rename':
      return renameEntry(
        requireString(request.cwd, 'project path'),
        requireString(request.fromPath ?? request.path, 'source path'),
        requireString(request.newName, 'new name'),
      )
    case 'move':
      return moveEntry(
        requireString(request.cwd, 'project path'),
        requireString(request.fromPath ?? request.path, 'source path'),
        requireString(request.toPath, 'target path'),
        { overwrite: request.overwrite === true },
      )
    case 'delete':
      return deleteEntry(
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'target path'),
        { recursive: request.recursive === true },
      )
    case 'search':
      return searchWorkspace(
        requireString(request.cwd, 'project path'),
        requireString(request.query, 'search query'),
        request.options && typeof request.options === 'object' ? request.options : {},
      )
    case 'replace':
      return replaceInWorkspace(
        requireString(request.cwd, 'project path'),
        requireString(request.query, 'search query'),
        typeof request.replacement === 'string' ? request.replacement : '',
        request.options && typeof request.options === 'object' ? request.options : {},
      )
    case 'pinned':
      return listPinnedFiles(dataDir, requireString(request.cwd, 'project path'))
    case 'pin':
      return pinFile(
        dataDir,
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'file path'),
      )
    case 'unpin':
      return unpinFile(
        dataDir,
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'file path'),
      )
    case 'setPinned':
      return setPinnedFiles(
        dataDir,
        requireString(request.cwd, 'project path'),
        requireStringArray(request.paths, 'pinned paths'),
      )
    case 'reveal':
      return revealInExplorer(
        requireString(request.cwd, 'project path'),
        typeof request.path === 'string' ? request.path : '.',
      )
    case 'restore':
      if (current) throw Error('Wait for the current task to finish.')
      return restoreSnapshot(
        dataDir,
        requireString(request.cwd, 'project path'),
        requireString(request.snapshotId, 'snapshot ID'),
        request.redo === true,
      )
    case 'snapshots':
      return listSnapshots(dataDir, optionalString(request.cwd))
    case 'deleteSnapshot':
      return deleteSnapshot(dataDir, requireString(request.snapshotId, 'snapshot ID'))
    case 'pruneSnapshots':
      return pruneSnapshots(
        dataDir,
        request.policy && typeof request.policy === 'object' ? request.policy : {},
      )
    default:
      throw Error(`Unknown workspace operation: ${op}`)
  }
}

async function handleGit(request: Record<string, any>) {
  const op = requireString(request.op, 'git operation')
  const cwd = requireString(request.cwd, 'project path')
  switch (op) {
    case 'info':
      return getGitRepoInfo(cwd)
    case 'status':
      return getGitStatus(cwd)
    case 'branches':
      return getGitBranches(cwd)
    case 'checkout':
      return checkoutBranch(cwd, requireString(request.branch ?? request.name, 'branch name'), {
        create: request.create === true,
        startPoint: optionalString(request.startPoint),
      })
    case 'diff':
      return getGitDiff(cwd, optionalString(request.path), {
        staged: request.staged === true,
        ...(typeof request.context === 'number' ? { context: request.context } : {}),
        ...(typeof request.maxBytes === 'number' ? { maxBytes: request.maxBytes } : {}),
      })
    case 'log':
      return getGitLog(cwd, {
        ...(typeof request.limit === 'number' ? { limit: request.limit } : {}),
        ...(typeof request.path === 'string' ? { path: request.path } : {}),
        ...(typeof request.ref === 'string' ? { ref: request.ref } : {}),
      })
    case 'stage':
      return stageFiles(cwd, requireStringArray(request.paths, 'paths'))
    case 'unstage':
      return unstageFiles(cwd, requireStringArray(request.paths, 'paths'))
    case 'stageAll':
      return stageAll(cwd)
    case 'unstageAll':
      return unstageAll(cwd)
    case 'commit':
      return commitChanges(cwd, typeof request.message === 'string' ? request.message : '', {
        amend: request.amend === true,
        allowEmpty: request.allowEmpty === true,
      })
    case 'discard':
      return discardFileChanges(cwd, requireStringArray(request.paths, 'paths'))
    case 'stashes':
      return listStashes(cwd)
    case 'stashSave':
      return saveStash(cwd, {
        message: optionalString(request.message),
        includeUntracked: request.includeUntracked === true,
      })
    case 'stashPop':
      return popStash(cwd, optionalString(request.ref))
    case 'stashApply':
      return applyStash(cwd, optionalString(request.ref))
    case 'stashDrop':
      return dropStash(cwd, requireString(request.ref, 'stash ref'))
    case 'init':
      return initGitRepo(cwd)
    case 'generateCommitMessage':
      return generateCommitMessage(cwd)
    default:
      throw Error(`Unknown git operation: ${op}`)
  }
}

async function generateCommitMessage(
  cwd: string,
): Promise<{ message: string; source: 'model' | 'diff-summary' }> {
  const fallback = await summarizeStagedDiffForCommit(cwd)
  const active = activeModel()
  if (!active || current || loading || measuring) {
    return { message: fallback, source: 'diff-summary' }
  }
  try {
    const diff = await getGitDiff(cwd, undefined, { staged: true, context: 2, maxBytes: 12_000 })
    if (!diff.raw.trim()) return { message: fallback, source: 'diff-summary' }
    const apiBase = getActiveApiBase()
    const modelAlias = getActiveModelAlias()
    const response = await fetch(new URL('/v1/chat/completions', apiBase), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: AbortSignal.timeout(12_000),
      body: JSON.stringify({
        model: modelAlias,
        temperature: 0.2,
        max_tokens: 48,
        stream: false,
        messages: [
          {
            role: 'system',
            content:
              'Write exactly one concise conventional commit subject line (max 72 chars, e.g. "feat: add ..."). Output only the subject line with no quotes, markdown, or extra text.',
          },
          {
            role: 'user',
            content: `Staged diff:\n${diff.raw.slice(0, 8000)}`,
          },
        ],
      }),
    })
    if (!response.ok) return { message: fallback, source: 'diff-summary' }
    const data = (await response.json()) as {
      choices?: { message?: { content?: string } }[]
    }
    const raw = data.choices?.[0]?.message?.content ?? ''
    const cleaned = raw
      .replace(/<think>[\s\S]*?<\/think>/gi, '')
      .trim()
      .split(/\r?\n/)[0]
      ?.replace(/^["'`]+|["'`]+$/g, '')
      .trim()
    if (!cleaned || cleaned.length < 4 || cleaned.length > 100) {
      return { message: fallback, source: 'diff-summary' }
    }
    return { message: cleaned.slice(0, 72), source: 'model' }
  } catch {
    return { message: fallback, source: 'diff-summary' }
  }
}

async function handleChanges(request: Record<string, any>) {
  const op = requireString(request.op, 'changes operation')
  switch (op) {
    case 'parseHunks':
      return parseUnifiedHunks(
        typeof request.beforeOrDiff === 'string' ? request.beforeOrDiff : '',
        optionalString(request.after),
      )
    case 'applyHunks':
      return applyHunkSelection(
        typeof request.before === 'string' ? request.before : '',
        typeof request.after === 'string' ? request.after : '',
        request.decisions && typeof request.decisions === 'object' ? request.decisions : {},
        request.defaultDecision === 'reject' ? 'reject' : 'accept',
      )
    case 'decideHunk':
      if (current) throw Error('Wait for the current task to finish.')
      return acceptOrRejectHunk(
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'file path'),
        requireString(request.hunkId, 'hunk ID'),
        request.decision === 'reject' ? 'reject' : 'accept',
        request.context && typeof request.context === 'object' ? request.context : { before: null, after: null },
      )
    case 'detectExternal':
      return detectExternalModification(
        requireString(request.cwd, 'project path'),
        requireString(request.path, 'file path'),
        request.expected && typeof request.expected === 'object' ? request.expected : {},
      )
    case 'groupByTask':
      return groupChangesByTask(Array.isArray(request.records) ? request.records : [])
    case 'saveCheckpoint':
      return saveTaskCheckpoint(
        dataDir,
        requireString(request.cwd, 'project path'),
        requireString(request.taskId, 'task ID'),
        Array.isArray(request.snapshots) ? request.snapshots : [],
        request.meta && typeof request.meta === 'object' ? request.meta : {},
      )
    case 'checkpoints':
      return listTaskCheckpoints(
        dataDir,
        optionalString(request.cwd),
        optionalString(request.taskId),
      )
    case 'restoreCheckpoint':
      if (current) throw Error('Wait for the current task to finish.')
      return restoreTaskCheckpoint(
        dataDir,
        requireString(request.cwd, 'project path'),
        requireString(request.checkpointId, 'checkpoint ID'),
        {
          redo: request.redo === true,
          skipConflicts: request.skipConflicts === true,
        },
      )
    case 'prune':
      return pruneSnapshotsPolicy(
        dataDir,
        request.policy && typeof request.policy === 'object' ? request.policy : {},
      )
    default:
      throw Error(`Unknown changes operation: ${op}`)
  }
}

async function handleInference(request: Record<string, any>) {
  const op = requireString(request.op, 'inference operation')
  switch (op) {
    case 'hardware':
      return getHardwareInfo()
    case 'modes':
      return listOptimizationModes()
    case 'active':
      return activeModel() ?? null
    case 'inspectModel':
      return inspectModelFile(requireString(request.path, 'model path'))
    case 'estimateLoad':
      return estimateModelLoad(requireString(request.path, 'model path'), {
        ...(typeof request.context === 'number' ? { context: request.context } : {}),
        ...(request.mmproj !== undefined ? { mmproj: request.mmproj } : {}),
        ...(request.engine && typeof request.engine === 'object' ? { engine: request.engine } : {}),
      })
    case 'clearWorkingConfig':
      await clearLastWorkingConfig(requireString(request.path, 'model path'))
      return { ok: true }
    case 'engines':
      return listAvailableEngines()
    case 'selectEngine': {
      const modelPath = requireString(request.path, 'model path')
      const [hw, strata, pack, validation] = await Promise.all([
        getHardwareInfo(),
        discoverStrataRuntime(dataDir),
        inspectStrataPack(dataDir, modelPath),
        inspectModelFile(modelPath),
      ])
      return selectInferenceEngine({
        preferredEngine:
          request.preferredEngine === 'llamacpp' || request.preferredEngine === 'strata'
            ? request.preferredEngine
            : 'auto',
        explicitServerPath: optionalString(request.serverPath),
        strataInstalled: strata.installed,
        hasPreparedPack: pack.ready,
        arch: validation.info?.arch,
        totalVramMb: hw.vram,
        freeVramMb: hw.freeVram,
        totalRamMb: hw.ram,
        availableRamMb: hw.available,
        commitFreeMb: hw.commitFreeMb,
      })
    }
    case 'prepareStrataPack': {
      const modelPath = requireString(request.path, 'model path')
      return prepareStrataPackForModel(modelPath, {
        onProgress: (text) => send('status', { text }),
      })
    }
    case 'cudaRuntimeStatus':
      return getCudaRuntimeStatus(dataDir)
    case 'installCudaRuntime': {
      if (cudaInstallInFlight) {
        throw Error('CUDA runtime installation is already in progress.')
      }
      const run = installCudaRuntime(dataDir, {
        onProgress: (progress) => send('status', { text: progress.message, cudaRuntime: progress }),
      })
      cudaInstallInFlight = run
      try {
        return await run
      } finally {
        cudaInstallInFlight = null
      }
    }
    case 'removeCudaRuntime': {
      if (cudaInstallInFlight) {
        throw Error('Cannot remove CUDA runtime while an installation is in progress.')
      }
      const currentActive = activeModel()
      if (currentActive && /cuda/i.test(currentActive.backend || '')) {
        throw Error('Unload the active CUDA model before removing the managed CUDA runtime.')
      }
      await removeCudaRuntime(dataDir)
      return getCudaRuntimeStatus(dataDir)
    }
    default:
      throw Error(`Unknown inference operation: ${op}`)
  }
}

async function resolveDiscoveryHardware(explicit?: unknown): Promise<DiscoveryHardware> {
  if (explicit && typeof explicit === 'object') {
    const obj = explicit as Record<string, unknown>
    if (typeof obj.totalRamMb === 'number' && typeof obj.availableRamMb === 'number') {
      return {
        totalRamMb: obj.totalRamMb,
        availableRamMb: obj.availableRamMb,
        totalVramMb: typeof obj.totalVramMb === 'number' ? obj.totalVramMb : 0,
        freeVramMb: typeof obj.freeVramMb === 'number' ? obj.freeVramMb : 0,
        ...(typeof obj.isUnifiedMemory === 'boolean' ? { isUnifiedMemory: obj.isUnifiedMemory } : {}),
      }
    }
  }
  const hw = await getHardwareInfo()
  return {
    totalRamMb: hw.ram,
    availableRamMb: hw.available,
    totalVramMb: hw.vram,
    freeVramMb: hw.freeVram,
    isUnifiedMemory: hw.isUnifiedMemory,
  }
}

async function handleDiscovery(request: Record<string, any>) {
  const op = requireString(request.op, 'discovery operation')
  switch (op) {
    case 'dirs':
      return defaultModelSearchDirs(undefined, join(dataDir, 'models'))
    case 'scan': {
      const hardware = await resolveDiscoveryHardware(request.hardware)
      return discoverLocalModels({
        locodeModelsDir: join(dataDir, 'models'),
        includeDefaultDirs: request.includeDefaultDirs !== false,
        ...(Array.isArray(request.customDirs)
          ? { customDirs: request.customDirs.filter((d: unknown): d is string => typeof d === 'string') }
          : {}),
        ...(typeof request.maxDepth === 'number' ? { maxDepth: request.maxDepth } : {}),
        ...(typeof request.maxScannedEntries === 'number'
          ? { maxScannedEntries: request.maxScannedEntries }
          : {}),
        ...(typeof request.maxFiles === 'number' ? { maxFiles: request.maxFiles } : {}),
        ...(request.computeFullHash === true ? { computeFullHash: true } : {}),
        hardware,
      })
    }
    case 'recommend': {
      const hardware = await resolveDiscoveryHardware(request.hardware)
      return recommendCatalogModels(hardware, {
        metadata:modelArchitectures,
        ...(typeof request.mode === 'string' ? { mode: request.mode as any } : {}),
        ...(typeof request.limit === 'number' ? { limit: request.limit } : {}),
      })
    }
    default:
      throw Error(`Unknown discovery operation: ${op}`)
  }
}

async function handleMetrics(request: Record<string, any>) {
  const op = requireString(request.op, 'metrics operation')
  switch (op) {
    case 'record':
      if (!request.metric || typeof request.metric !== 'object') {
        throw Error('Metric payload is required.')
      }
      return recordMetric(
        dataDir,
        request.metric,
        typeof request.maxEntries === 'number' ? request.maxEntries : undefined,
      )
    case 'query':
      return queryMetrics(
        dataDir,
        request.filter && typeof request.filter === 'object' ? request.filter : {},
      )
    case 'summary': {
      const entries = await queryMetrics(
        dataDir,
        request.filter && typeof request.filter === 'object' ? request.filter : {},
      )
      return summarizeByModel(entries)
    }
    case 'compare': {
      const entries = await queryMetrics(dataDir)
      return compareConfigs(
        entries,
        requireString(request.labelA, 'labelA'),
        request.filterA && typeof request.filterA === 'object' ? request.filterA : {},
        requireString(request.labelB, 'labelB'),
        request.filterB && typeof request.filterB === 'object' ? request.filterB : {},
      )
    }
    case 'export':
      return exportMetrics(
        dataDir,
        request.format === 'csv' ? 'csv' : 'json',
        request.filter && typeof request.filter === 'object' ? request.filter : {},
      )
    case 'clear':
      await clearMetrics(dataDir)
      return { ok: true }
    default:
      throw Error(`Unknown metrics operation: ${op}`)
  }
}

async function handleDiagnostics(request: Record<string, any>) {
  const op = requireString(request.op, 'diagnostics operation')
  if (op !== 'export') throw Error(`Unknown diagnostics operation: ${op}`)
  const [hw, metrics] = await Promise.all([
    getHardwareInfo().catch(() => undefined),
    queryMetrics(dataDir, { limit: 100 }).catch(() => []),
  ])
  const model = activeModel()
  const extraLogs = Array.isArray(request.logs)
    ? request.logs.filter((l: unknown): l is string => typeof l === 'string')
    : []
  return exportDiagnosticBundle({
    appVersion: optionalString(request.appVersion),
    hardware: hw
      ? {
          cpu: hw.cpu,
          threads: hw.threads,
          ramMb: hw.ram,
          availableRamMb: hw.available,
          gpu: hw.gpu,
          vramMb: hw.vram,
          freeVramMb: hw.freeVram,
          isUnifiedMemory: hw.isUnifiedMemory,
          fingerprint: hw.fingerprint,
        }
      : undefined,
    activeModel: model
      ? {
          name: model.name,
          path: model.path,
          backend: model.backend,
          context: model.context,
          kvCache: model.kvCache,
          nGpuLayers: model.nGpuLayers,
          batchSize: model.batchSize,
          ubatchSize: model.ubatchSize,
          threads: model.threads,
          flashAttn: model.flashAttn,
          optimizationMode: model.optimizationMode,
          vision: model.vision,
          restoredFromLastGood: model.restoredFromLastGood,
          recoveryAttempts: model.recoveryAttempts,
          memoryEstimate: model.memoryEstimate,
        }
      : undefined,
    metrics,
    logs: [...recentWorkerLogs, ...extraLogs],
    extraNotes: optionalString(request.notes),
  })
}

const vectorIndexes = new Map<string, LocalVectorIndex>()

async function requireWorkspaceDir(raw: unknown): Promise<string> {
  const cwd = requireString(raw, 'project path')
  if (!isAbsolute(cwd) || cwd.includes('\0')) throw Error('Open a valid project folder.')
  const info = await stat(cwd)
  if (!info.isDirectory()) throw Error('Open a valid project folder.')
  return resolve(cwd)
}

function getVectorIndex(cwd: string): LocalVectorIndex {
  const resolved = resolve(cwd)
  const key = process.platform === 'win32' ? resolved.toLowerCase() : resolved
  let index = vectorIndexes.get(key)
  if (!index) {
    index = new LocalVectorIndex(resolved)
    vectorIndexes.set(key, index)
  }
  return index
}

function assertEditableRuleFile(raw: unknown): EditableInstructionFile {
  if (
    typeof raw !== 'string' ||
    !(EDITABLE_INSTRUCTION_FILES as readonly string[]).includes(raw)
  ) {
    throw Error(`Instruction file must be one of: ${EDITABLE_INSTRUCTION_FILES.join(', ')}`)
  }
  return raw as EditableInstructionFile
}

async function handlePrompts(request: Record<string, any>) {
  const op = requireString(request.op, 'prompts operation')
  switch (op) {
    case 'list':
      return listPromptTemplates(dataDir)
    case 'save':
      return savePromptTemplate(dataDir, request.template ?? request)
    case 'delete':
      return deletePromptTemplate(dataDir, requireString(request.id, 'template ID'))
    case 'duplicate':
      return duplicatePromptTemplate(dataDir, requireString(request.id, 'template ID'))
    case 'pin':
      return togglePinPromptTemplate(
        dataDir,
        requireString(request.id, 'template ID'),
        typeof request.pinned === 'boolean' ? request.pinned : undefined,
      )
    case 'render':
      return renderPromptTemplate(
        typeof request.content === 'string' ? request.content : '',
        request.vars && typeof request.vars === 'object' ? request.vars : {},
      )
    default:
      throw Error(`Unknown prompts operation: ${op}`)
  }
}

async function handleMemory(request: Record<string, any>) {
  const op = requireString(request.op, 'memory operation')
  const cwd = await requireWorkspaceDir(request.cwd)
  switch (op) {
    case 'rules': {
      const loaded = await loadInstructionFiles(cwd, { includeGlobal: true })
      const files = loaded.map((f) => ({
        file: f.filename,
        path: f.path,
        source: f.source,
        scope: f.scope,
        content: f.content,
        truncated: f.truncated,
        chars: f.content.length,
        estimatedTokens: Math.ceil(f.content.length / 3.5),
      }))
      return { files, editable: [...EDITABLE_INSTRUCTION_FILES] }
    }
    case 'saveRule': {
      const filename = assertEditableRuleFile(request.filename ?? request.file)
      if (typeof request.content !== 'string') throw Error('Rule content must be a string.')
      if (Buffer.byteLength(request.content, 'utf8') > 256 * 1024) {
        throw Error('Instruction file exceeds 256 KB limit.')
      }
      const savedPath = await saveInstructionFile(cwd, filename, request.content)
      return { ok: true, filename, path: savedPath }
    }
    case 'deleteRule': {
      const filename = assertEditableRuleFile(request.filename ?? request.file)
      const deleted = await deleteInstructionFile(cwd, filename)
      return { ok: true, deleted, filename }
    }
    case 'list':
      return new ProjectMemory(cwd).load()
    case 'save': {
      const entry = request.entry && typeof request.entry === 'object' ? request.entry : request
      return new ProjectMemory(cwd).saveEntry({
        id: optionalString(entry.id),
        kind: requireString(entry.kind, 'memory kind') as any,
        key: requireString(entry.key, 'memory key'),
        value: requireString(entry.value, 'memory value'),
        source:
          entry.source === 'learned' || entry.source === 'auto' || entry.source === 'user'
            ? entry.source
            : 'user',
      })
    }
    case 'delete':
      return new ProjectMemory(cwd).deleteEntry(requireString(request.id, 'memory entry ID'))
    case 'clear':
      await new ProjectMemory(cwd).clear(
        request.keepUserEntries === true ? { keepUserEntries: true } : undefined,
      )
      return { ok: true }
    default:
      throw Error(`Unknown memory operation: ${op}`)
  }
}

async function handleVector(request: Record<string, any>) {
  const op = requireString(request.op, 'vector operation')
  const cwd = await requireWorkspaceDir(request.cwd)
  const index = getVectorIndex(cwd)
  switch (op) {
    case 'status':
      await index.load()
      return index.getStatus()
    case 'index':
      await index.load()
      return index.indexWorkspace({
        force: request.force === true || request.options?.force === true,
      })
    case 'search':
      await index.load()
      return index.search(requireString(request.query, 'search query'), {
        ...(typeof request.limit === 'number'
          ? { limit: request.limit }
          : typeof request.options?.limit === 'number'
            ? { limit: request.options.limit }
            : {}),
        ...(typeof request.pathPrefix === 'string'
          ? { pathPrefix: request.pathPrefix }
          : typeof request.options?.pathPrefix === 'string'
            ? { pathPrefix: request.options.pathPrefix }
            : {}),
      })
    case 'clear':
      await index.clear()
      return { ok: true }
    default:
      throw Error(`Unknown vector operation: ${op}`)
  }
}

async function handleContext(request: Record<string, any>) {
  const op = requireString(request.op, 'context operation')
  const chatId = optionalString(request.chatId)
  const entry = getContextAgent(chatId)
  switch (op) {
    case 'raw':
      if (!entry) return null
      return entry.agent.getRawContextPreview(
        typeof request.maxCharsPerMessage === 'number' ? request.maxCharsPerMessage : undefined,
        typeof request.maxMessages === 'number' ? request.maxMessages : undefined,
      )
    case 'compact': {
      if (!entry) {
        return {
          beforeTokens: 0,
          afterTokens: 0,
          compacted: false,
          event: null,
          breakdown: null,
        }
      }
      const result = entry.agent.forceCompact(
        request.options && typeof request.options === 'object' ? request.options : undefined,
      )
      send('contextBudget', { chatId: entry.chatId, budget: result.breakdown })
      return result
    }
    default:
      throw Error(`Unknown context operation: ${op}`)
  }
}

async function handleChats(request: Record<string, any>) {
  const op = requireString(request.op, 'chats operation')
  const file = join(dataDir, 'chats.json')
  switch (op) {
    case 'load':
      try {
        const info = await lstat(file)
        if (!info.isFile() || info.isSymbolicLink() || info.size > MAX_CHATS_BYTES) return []
        const parsed = JSON.parse(await readFile(file, 'utf8'))
        return Array.isArray(parsed) ? parsed : []
      } catch {
        return []
      }
    case 'save': {
      if (!Array.isArray(request.chats)) throw Error('Chats payload must be an array.')
      const serialized = JSON.stringify(request.chats)
      const buf = Buffer.from(serialized, 'utf8')
      if (buf.length > MAX_CHATS_BYTES) {
        throw Error('Chat history exceeds maximum storage limit (32 MB).')
      }
      await mkdir(dataDir, { recursive: true, mode: 0o700 })
      const temp = `${file}.tmp-${randomUUID()}`
      try {
        await writeFile(temp, buf, { flag: 'wx', mode: 0o600 })
        await rename(temp, file)
      } finally {
        await rm(temp, { force: true }).catch(() => {})
      }
      return { ok: true, bytes: buf.length }
    }
    default:
      throw Error(`Unknown chats operation: ${op}`)
  }
}

async function load(request: {
  modelId?: string
  quantId?: string
  path?: string
  context?: number
  mmproj?: string | null
  thinking?: ThinkingLevel
  engine?: EngineConfig
}) {
  if (loading || current) {
    send('localError', {
      ...activeModel(),
      busy: true,
      text: loading
        ? 'A model is already loading. Wait or cancel it first.'
        : 'Wait for the current task to finish before loading a model.',
    })
    return
  }
  pauseBenchmark()
  measured = false
  loading = new AbortController()
  send('localProgress', { text: 'Preparing model…' })
  try {
    await loadLocal(request, loading.signal, send)
    void benchmark()
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    await library(send,request.engine?.optimizationMode).catch(() => {})
    send('localError', {
      ...activeModel(),
      text: loading.signal.aborted ? 'Cancelled. Partial downloads can be resumed.' : message,
    })
  } finally {
    loading = undefined
  }
}

setInterval(() => {
  if (serverExited())
    send('localError', { text: 'Local server stopped. Send a message to restart it.' })
}, 3000).unref()

input.on('line', (line) => {
  let request: Record<string, any>
  try {
    const parsed = JSON.parse(line)
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      send('error', { text: 'Malformed IPC request payload.' })
      return
    }
    request = parsed
  } catch {
    send('error', { text: 'Malformed JSON message received by agent.' })
    return
  }

  const rpcHandlers: Record<string, (req: Record<string, any>) => Promise<unknown>> = {
    workspace: handleWorkspace,
    git: handleGit,
    changes: handleChanges,
    terminal: (req) => terminal(req as any, send),
    inference: handleInference,
    discovery: handleDiscovery,
    metrics: handleMetrics,
    diagnostics: handleDiagnostics,
    prompts: handlePrompts,
    memory: handleMemory,
    vector: handleVector,
    context: handleContext,
    chats: handleChats,
  }

  const handler = typeof request.type === 'string' ? rpcHandlers[request.type] : undefined
  if (handler) {
    const rid = typeof request.rid === 'string' ? request.rid : undefined
    void handler(request)
      .then((value) => {
        if (rid) send('reply', { rid, value })
      })
      .catch((error) => replyError(rid, error))
    return
  }

  if (request.type === 'benchmark' && !loading && !current) void benchmark(true)
  if (request.type === 'cancelBenchmark') {
    pauseBenchmark()
    measured = true
  }
  if (request.type === 'demo') {
    void createDemo(dataDir, request.demo)
      .then((demo) => send('demoReady', demo))
      .catch((error) => send('demoError', { text: error instanceof Error ? error.message : String(error) }))
  }
  if (request.type === 'init'||request.type==='refreshLibrary') {
    void library(send,request.optimizationMode).catch((error) =>
      send('localError', { text: error instanceof Error ? error.message : String(error) }),
    )
    if(request.type==='refreshLibrary')return
    send('ready', {
      providers: [
        ...SUPPORTED_PROVIDERS,
        { name: 'lmstudio', defaultModel: 'local-model', type: 'local' },
        { name: 'vllm', defaultModel: 'local-model', type: 'local' },
      ],
    })
  }
  if (request.type === 'load') void load(request)
  if (request.type === 'cancelLoad') loading?.abort()
  if (request.type === 'unload' && !current && !loading) {
    pauseBenchmark()
    void stopLocal().then(() => send('unloaded'))
  }
  if (request.type === 'run') {
    pauseBenchmark()
    if (loading) {
      send('error', { id: request.id, text: 'Wait for the model to finish loading.' })
      send('done', { id: request.id })
    } else void run(request as Task)
  }
  if (request.type === 'models') {
    void ollamaModels(typeof request.endpoint === 'string' ? request.endpoint : '')
      .then((models) => send('models', { models, endpoint: request.endpoint }))
      .catch((error) =>
        send('models', {
          models: [],
          endpoint: request.endpoint,
          text: error instanceof Error ? error.message : String(error),
        }),
      )
  }
  if (request.type === 'cancel') cancel()
  if (request.type === 'answer') {
    if (typeof request.ticket === 'string') {
      approvals.get(request.ticket)?.(request.allow === true)
      approvals.delete(request.ticket)
    }
  }
  if (
    request.type === 'allowImage' &&
    typeof request.path === 'string' &&
    isAbsolute(request.path) &&
    !request.path.includes('\0')
  ) {
    allowedImagePaths.add(
      process.platform === 'win32' ? resolve(request.path).toLowerCase() : resolve(request.path),
    )
  }
  if (request.type === 'readImage') {
    void (async () => {
      try {
        if (typeof request.path !== 'string' || !isAbsolute(request.path) || request.path.includes('\0')) {
          throw Error('Choose a local image file.')
        }
        const resolvedPath = resolve(request.path)
        const detectedMime = imageMimeFromPath(resolvedPath)
        const mime = detectedMime && CHAT_IMAGE_MIMES.has(detectedMime) ? detectedMime : undefined
        if (!mime) throw Error('Unsupported image format. Choose PNG, JPEG, WebP, or GIF.')
        const key = process.platform === 'win32' ? resolvedPath.toLowerCase() : resolvedPath
        if (typeof request.cwd === 'string' && isAbsolute(request.cwd)) {
          // Enforce strict workspace containment when a project cwd is provided.
          resolveSafePath(resolvedPath, request.cwd)
        } else if (!allowedImagePaths.has(key)) {
          // Default-secure: reject arbitrary absolute paths not authorized via native file picker.
          throw Error('Image path was not authorized. Select it with the file picker.')
        }
        const info = await lstat(resolvedPath)
        if (info.isSymbolicLink() || !info.isFile() || info.size > MAX_IMAGE_BYTES) {
          throw Error('Image must be a regular file under 8 MB.')
        }
        const bytes = await readFile(resolvedPath)
        if (!hasValidImageMagic(bytes, mime)) {
          throw Error('Selected file is not a valid image.')
        }
        send('imageData', {
          name: basename(resolvedPath),
          url: `data:${mime};base64,${bytes.toString('base64')}`,
        })
      } catch (error) {
        send('imageError', { text: error instanceof Error ? error.message : String(error) })
      }
    })()
  }
})

input.on('close', () => {
  pauseBenchmark()
  closeTerminals()
  loading?.abort()
  cancel()
  void stopLocal().finally(() => process.exit(0))
})

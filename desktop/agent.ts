import { createInterface } from 'node:readline'
import { readFile, stat } from 'node:fs/promises'
import { basename, extname, isAbsolute, join } from 'node:path'
import { randomUUID } from 'node:crypto'
import { AgentLoop } from '../src/agent/loop.js'
import {
  resolveContext,
  resolveThinking,
  type EngineConfig,
  type ThinkingLevel,
} from './catalog.js'
import { activate, activeModel, library, loadLocal, stopLocal, serverExited } from './local.js'
import { TerminalRenderer } from '../src/ui/renderer.js'
import { SUPPORTED_PROVIDERS, getSharedLlamaRuntime } from '../src/providers/factory.js'
import type { AgentContext, ChatImage, ProviderType, ThinkingLevel as CoreThinkingLevel } from '../src/types.js'

const IMAGE_MIMES: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
}
const MAX_IMAGE_BYTES = 8 * 1024 * 1024

type Task = {
  id: string
  chat: string
  cwd: string
  prompt: string
  images?: ChatImage[]
  provider: ProviderType
  model: string
  endpoint: string
  key?: string
  auto: boolean
  gguf?: string
  context?: number
  mmproj?: string | null
  thinking?: ThinkingLevel
  engine?: EngineConfig
}

let current: { id: string; controller: AbortController } | undefined
let loading: AbortController | undefined
const approvals = new Map<string, (allowed: boolean) => void>()

function send(type: string, data: object = {}) {
  const event = { type, id: current?.id, ...data }
  process.stdout.write('\nLOCODE:' + JSON.stringify(event) + '\n')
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
    send('status', { text: name + ' ' + (args.path || '') })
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
  for (const resolve of approvals.values()) resolve(false)
  approvals.clear()
}

async function ollamaModels(endpoint: string, signal?: AbortSignal): Promise<string[]> {
  const host = endpoint.trim() || 'http://127.0.0.1:11434'
  const timeout = AbortSignal.timeout(4000)
  try {
    const response = await fetch(new URL('/api/tags', host), {
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    })
    if (!response.ok) throw new Error(response.statusText)
    const result = (await response.json()) as { models: { name: string }[] }
    return result.models.map((model) => model.name)
  } catch {
    throw new Error('Could not reach Ollama. Start Ollama or choose a different server in Models.')
  }
}

async function run(task: Task) {
  if (current) return send('error', { id: task.id, text: 'Another task is running.' })
  const controller = new AbortController()
  current = { id: task.id, controller }
  let agent: AgentLoop | undefined
  try {
    if (
      !/^[a-f0-9-]{36}$/.test(task.chat) ||
      !isAbsolute(task.cwd) ||
      !(await stat(task.cwd)).isDirectory()
    ) {
      throw new Error('Select an existing project folder.')
    }
    const thinkingSpec = resolveThinking(task.thinking)
    const context: AgentContext = {
      cwd: task.cwd,
      model: task.model,
      provider: task.provider,
      ollamaHost: task.endpoint || 'http://127.0.0.1:11434',
      apiBase: task.endpoint || undefined,
      apiKey: task.key || undefined,
      autoApprove: task.auto === true,
      interactive: true,
      signal: controller.signal,
      maxOutputTokens: thinkingSpec.maxOutputTokens,
      thinkingLevel: (task.thinking || 'medium') as CoreThinkingLevel,
      ...(thinkingSpec.budget > 0 ? { reasoningBudget: thinkingSpec.budget } : {}),
      fileCheckpointsOnly: true,
      sessionDir: join(process.argv[2], 'chats', task.chat),
      onToken: (text) => send('token', { text }),
      onReasoning: (text) => send('reasoning', { text }),
      onUsage: (usage) =>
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
        }),
      confirmTool: (name, args, reason) =>
        new Promise((resolve) => {
          if (controller.signal.aborted) return resolve(false)
          const ticket = randomUUID()
          approvals.set(ticket, resolve)
          send('approval', { ticket, name, reason, text: JSON.stringify(args, null, 2) })
        }),
    }
    if (task.provider === 'llamacpp') {
      if (task.endpoint && task.endpoint.trim()) {
        // User pointed at an external llama-server / Strata / OpenAI-compatible engine.
        context.apiBase = task.endpoint.trim()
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
        context.model = getSharedLlamaRuntime().getConfig().modelAlias
        if (task.images && task.images.length > 0 && !activeModel()?.vision) {
          throw Error('Attach a vision projector (mmproj) in Models to send images to this local model.')
        }
      }
    } else if (task.context !== undefined) {
      context.numCtx = resolveContext(task.context, task.context)
    }
    if (task.provider === 'ollama') {
      send('status', { text: 'Checking Ollama…' })
      const models = await ollamaModels(task.endpoint, controller.signal)
      if (!models.some((model) => model === task.model || model === task.model + ':latest')) {
        throw new Error(
          'Ollama does not have ' + task.model + '. Choose an installed model in Models.',
        )
      }
    }
    agent = new AgentLoop(context, new DesktopRenderer())
    send('status', { text: 'Opening workspace…' })
    await agent.init()
    const validImages = Array.isArray(task.images)
      ? task.images.filter(
          (img) =>
            typeof img?.url === 'string' &&
            /^data:image\/(png|jpeg|webp|gif);base64,/i.test(img.url),
        )
      : undefined
    if (!controller.signal.aborted) await agent.run(task.prompt, validImages)
  } catch (error) {
    if (!controller.signal.aborted)
      send('error', { text: error instanceof Error ? error.message : String(error) })
  } finally {
    await agent?.close().catch(() => {})
    send('done', { cancelled: controller.signal.aborted })
    current = undefined
  }
}

const input = createInterface({ input: process.stdin })
async function load(request: {
  modelId?: string
  quantId?: string
  path?: string
  context?: number
  mmproj?: string | null
  thinking?: ThinkingLevel
  engine?: EngineConfig
}) {
  if (loading || current) return
  loading = new AbortController()
  send('localProgress', { text: 'Preparing model…' })
  try {
    await loadLocal(request, loading.signal, send)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    // Refresh partial file sizes before notifying clients they can retry.
    await library(send).catch(() => {})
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
  const request = JSON.parse(line)
  if (request.type === 'init') {
    void library(send).catch((error) => send('localError', { text: error.message }))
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
    void stopLocal().then(() => send('unloaded'))
  }
  if (request.type === 'run') {
    if (loading) {
      send('error', { id: request.id, text: 'Wait for the model to finish loading.' })
      send('done', { id: request.id })
    } else void run(request)
  }
  if (request.type === 'models') {
    void ollamaModels(request.endpoint)
      .then((models) => send('models', { models, endpoint: request.endpoint }))
      .catch((error) =>
        send('models', { models: [], endpoint: request.endpoint, text: error.message }),
      )
  }
  if (request.type === 'cancel') cancel()
  if (request.type === 'answer') {
    approvals.get(request.ticket)?.(request.allow === true)
    approvals.delete(request.ticket)
  }
  if (request.type === 'readImage') {
    void (async () => {
      try {
        if (typeof request.path !== 'string' || !isAbsolute(request.path)) {
          throw Error('Choose a local image file.')
        }
        const mime = IMAGE_MIMES[extname(request.path).toLowerCase()]
        if (!mime) throw Error('Unsupported image format. Choose PNG, JPEG, WebP, or GIF.')
        const info = await stat(request.path)
        if (!info.isFile() || info.size > MAX_IMAGE_BYTES) {
          throw Error('Image must be a file under 8 MB.')
        }
        const bytes = await readFile(request.path)
        send('imageData', {
          name: basename(request.path),
          url: `data:${mime};base64,${bytes.toString('base64')}`,
        })
      } catch (error) {
        send('imageError', { text: error instanceof Error ? error.message : String(error) })
      }
    })()
  }
})
input.on('close', () => {
  loading?.abort()
  cancel()
  void stopLocal().finally(() => process.exit(0))
})

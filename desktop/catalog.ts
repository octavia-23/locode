import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream } from 'node:fs'
import { mkdir, open, readdir, rename, rm, stat, statfs } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'
import { pipeline } from 'node:stream/promises'
import { setTimeout as delay } from 'node:timers/promises'

export const catalog = [
  {
    id: 'lfm',
    name: 'LFM3 1.7B',
    publisher: 'Liquid AI',
    repo: 'LiquidAI/LFM3-1.7B-GGUF',
    revision: 'cd0c74c575b5c416f3011b5b4c298077f26ca8c2',
    file: 'LFM3-1.7B-Q4_K_M.gguf',
    size: 1099627808,
    digest: '3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4',
  },
  {
    id: 'spark',
    name: 'Spark X2.6 4B',
    publisher: 'XHToken',
    repo: 'XHToken/Spark-X2.6-4B-GGUF',
    revision: '0e4e6b12549606d1612300293597d7ed7bb285c4',
    file: 'Spark-X2.6-4B-Q4_K_M.gguf',
    size: 3543441312,
    digest: '91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9',
  },
  {
    id: 'qwen35-4b',
    name: 'Qwen3.5 4B',
    publisher: 'Qwen · unsloth',
    repo: 'unsloth/Qwen3.5-4B-GGUF',
    revision: 'e87f176479d0855a907a41277aca2f8ee7a09523',
    file: 'Qwen3.5-4B-Q4_K_M.gguf',
    size: 2740937888,
    digest: '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4',
  },
  {
    id: 'gemma4-e4b',
    name: 'Gemma 4 E4B',
    publisher: 'Google · unsloth',
    repo: 'unsloth/gemma-4-E4B-it-GGUF',
    revision: 'bfc15c382204943c3a8fff0c750b94ae2364d7a3',
    file: 'gemma-4-E4B-it-Q4_K_M.gguf',
    size: 4977171584,
    digest: '85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87',
  },
  {
    id: 'qwen35-9b',
    name: 'Qwen3.5 9B',
    publisher: 'Qwen · unsloth',
    repo: 'unsloth/Qwen3.5-9B-GGUF',
    revision: '3885219b6810b007914f3a7950a8d1b469d598a5',
    file: 'Qwen3.5-9B-Q4_K_M.gguf',
    size: 5680522464,
    digest: '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8',
  },
  {
    id: 'gemma4-12b',
    name: 'Gemma 4 12B',
    publisher: 'Google · bartowski',
    repo: 'bartowski/gemma-4-12B-it-GGUF',
    revision: '2ae7d41be21ca62de00a2d320ee9cec50daa3aa6',
    file: 'gemma-4-12B-it-Q4_K_M.gguf',
    size: 7662533088,
    digest: '3962624dcd25b947d889dc9ae1bf275b61db6cd4dbe694057f34fffef1671509',
  },
  {
    id: 'ministral-14b',
    name: 'Ministral 3 14B',
    publisher: 'Mistral · bartowski',
    repo: 'bartowski/mistralai_Ministral-3-14B-Instruct-2512-GGUF',
    revision: '9289ba93995b2a15fd72b1a9fe4f85697199ed1f',
    file: 'mistralai_Ministral-3-14B-Instruct-2512-Q4_K_M.gguf',
    size: 8239068576,
    digest: 'a95aea79c3043039306f9c3957aa091baf24d428507eb7596c59ddc54ff75b80',
  },
  {
    id: 'qwen3-coder-30b',
    name: 'Qwen3-Coder 30B-A3B',
    publisher: 'Qwen · unsloth',
    repo: 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF',
    revision: 'b17cb02dd882d5b6ab62fc777ad2995f19668350',
    file: 'Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf',
    size: 18556689568,
    digest: 'fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad',
  },
]

export const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072] as const
export const MIN_CONTEXT = 2048
export const MAX_CONTEXT = 262144

export type EngineConfig = {
  serverPath?: string
  device?: string
  nGpuLayers?: number
  threads?: number
  cacheTypeK?: string
  cacheTypeV?: string
  reasoningBudget?: number
  extraArgs?: string
}

const VALID_KV_TYPES = new Set(['f16', 'q8_0', 'q4_0', 'q5_1', 'q5_0', 'bf16'])

export function parseExtraArgs(raw?: string): string[] {
  if (!raw || !raw.trim()) return []
  const args: string[] = []
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g
  let m: RegExpExecArray | null
  while ((m = re.exec(raw)) !== null) {
    const token = m[1] ?? m[2] ?? m[3]
    if (token) args.push(token)
  }
  return args
}

export function normalizeEngineConfig(raw?: EngineConfig): {
  serverPath?: string
  device?: string
  nGpuLayers?: number
  threads?: number
  cacheTypeK?: string
  cacheTypeV?: string
  reasoningBudget: number
  extraArgs: string[]
  key: string
} {
  const serverPath = raw?.serverPath?.trim() || undefined
  const device = raw?.device?.trim() || undefined
  const nGpuLayers =
    typeof raw?.nGpuLayers === 'number' && Number.isInteger(raw.nGpuLayers) && raw.nGpuLayers >= 0
      ? raw.nGpuLayers
      : undefined
  const threads =
    typeof raw?.threads === 'number' && Number.isInteger(raw.threads) && raw.threads > 0
      ? raw.threads
      : undefined
  const cacheTypeK = raw?.cacheTypeK && VALID_KV_TYPES.has(raw.cacheTypeK) ? raw.cacheTypeK : undefined
  const cacheTypeV = raw?.cacheTypeV && VALID_KV_TYPES.has(raw.cacheTypeV) ? raw.cacheTypeV : undefined
  const reasoningBudget =
    typeof raw?.reasoningBudget === 'number' &&
    Number.isInteger(raw.reasoningBudget) &&
    raw.reasoningBudget >= -1
      ? raw.reasoningBudget
      : 4096
  const extraArgs = parseExtraArgs(raw?.extraArgs)
  const key = JSON.stringify({
    serverPath,
    device,
    nGpuLayers,
    threads,
    cacheTypeK,
    cacheTypeV,
    reasoningBudget,
    extraArgs,
  })
  return { serverPath, device, nGpuLayers, threads, cacheTypeK, cacheTypeV, reasoningBudget, extraArgs, key }
}

export type ThinkingLevel = 'off' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max' | 'on'
export const THINKING_PRESETS: ReadonlyArray<{
  id: ThinkingLevel
  label: string
  short: string
  detail: string
  reasoning: 'on' | 'off' | 'auto'
  budget: number
  maxOutputTokens: number
}> = [
  { id: 'off', label: 'Off', short: 'Off', detail: 'No internal reasoning', reasoning: 'off', budget: 0, maxOutputTokens: 4096 },
  { id: 'on', label: 'On', short: 'On', detail: 'Model reasoning enabled', reasoning: 'auto', budget: 4096, maxOutputTokens: 8192 },
  { id: 'minimal', label: 'Minimal', short: 'Min', detail: 'Light reasoning', reasoning: 'auto', budget: 256, maxOutputTokens: 4096 },
  { id: 'low', label: 'Low', short: 'Low', detail: 'Brief reasoning', reasoning: 'auto', budget: 512, maxOutputTokens: 4096 },
  { id: 'medium', label: 'Medium', short: 'Med', detail: 'Balanced reasoning', reasoning: 'auto', budget: 1024, maxOutputTokens: 4096 },
  { id: 'high', label: 'High', short: 'High', detail: 'Deeper reasoning', reasoning: 'auto', budget: 4096, maxOutputTokens: 8192 },
  { id: 'xhigh', label: 'Extra High', short: 'XHigh', detail: 'Extended reasoning', reasoning: 'auto', budget: 8192, maxOutputTokens: 12288 },
  { id: 'max', label: 'Max', short: 'Max', detail: 'Highest reasoning', reasoning: 'on', budget: -1, maxOutputTokens: 16384 },
]

export function resolveThinking(level: unknown) {
  return THINKING_PRESETS.find((p) => p.id === level) || THINKING_PRESETS[4]
}

export function resolveContext(requested: unknown, recommended: number): number {
  if (requested === undefined || requested === null) return recommended
  if (
    typeof requested !== 'number' ||
    !Number.isInteger(requested) ||
    requested < MIN_CONTEXT ||
    requested > MAX_CONTEXT
  ) {
    throw Error('Context size must be an integer between 2048 and 262144 tokens.')
  }
  return requested
}

// Memory in MiB. Integrated GPUs share the system RAM budget.
export function recommend(ram: number, available: number, freeDedicated: number) {
  const fitsSpark = (freeDedicated >= 4608 && ram >= 8000) || (ram >= 12000 && available >= 6500)
  return {
    recommended: fitsSpark ? 'spark' : 'lfm',
    context: fitsSpark && freeDedicated >= 4608 ? 16384 : 8192,
  }
}

// Automatically quantize KV cache on constrained dedicated GPUs (<= 8 GiB free)
// at long contexts (>= 16K) to prevent VRAM exhaustion; leave spacious GPUs and
// small contexts on llama.cpp's default f16.
export function recommendedKvCache(freeDedicatedMb: number, contextSize: number): 'q8_0' | undefined {
  if (
    !Number.isFinite(freeDedicatedMb) ||
    !Number.isFinite(contextSize) ||
    freeDedicatedMb <= 0 ||
    freeDedicatedMb > 8192 ||
    contextSize < 16384
  ) {
    return undefined
  }
  return 'q8_0'
}

export function isMmprojFile(path: string): boolean {
  const name = basename(path)
  return /\.gguf$/i.test(name) && /(?:^|[-_.])mmproj(?:[-_.]|$)/i.test(name)
}

function modelTokens(fileName: string): Set<string> {
  return new Set(
    fileName
      .replace(/\.gguf$/i, '')
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter((t) => t.length >= 2 && !/^(mmproj|gguf|q\d.*|iq\d.*|f16|f32|bf16|fp16|instruct|chat|it)$/.test(t)),
  )
}

export async function findMmprojForModel(modelPath: string): Promise<string | undefined> {
  const dir = dirname(modelPath)
  const selfName = basename(modelPath).toLowerCase()
  const entries = await readdir(dir).catch(() => [])
  const candidates: string[] = []
  for (const entry of entries) {
    if (entry.toLowerCase() === selfName) continue
    if (!isMmprojFile(entry)) continue
    const full = join(dir, entry)
    try {
      await checkGGUF(full)
      candidates.push(full)
    } catch {
      // Ignore unreadable or non-GGUF files.
    }
  }
  if (candidates.length === 0) return undefined
  if (candidates.length === 1) return candidates[0]
  const target = modelTokens(basename(modelPath))
  let best: { path: string; score: number } | undefined
  let tied = false
  for (const candidate of candidates) {
    let score = 0
    for (const token of modelTokens(basename(candidate))) {
      if (target.has(token)) score++
    }
    if (!best || score > best.score) {
      best = { path: candidate, score }
      tied = false
    } else if (score === best.score) {
      tied = true
    }
  }
  return best && best.score > 0 && !tied ? best.path : undefined
}

export async function checkGGUF(path: string) {
  if (!/\.gguf$/i.test(path)) throw Error('Choose a GGUF file.')
  const handle = await open(path, 'r')
  try {
    const header = Buffer.alloc(8)
    await handle.read(header, 0, 8, 0)
    if (header.toString('ascii', 0, 4) !== 'GGUF' || header.readUInt32LE(4) < 2)
      throw Error('Invalid or unsupported GGUF header.')
  } finally {
    await handle.close()
  }
}

export async function download(
  dir: string,
  model: (typeof catalog)[number],
  signal: AbortSignal,
  progress: (bytes: number) => void,
) {
  await mkdir(dir, { recursive: true })
  const target = join(dir, model.file)
  const partial = target + '.part'
  if ((await stat(target).catch(() => null))?.size === model.size) return target
  const start = (await stat(partial).catch(() => null))?.size || 0
  const disk = await statfs(dir)
  if (disk.bavail * disk.bsize < model.size - start)
    throw Error('Free up disk space before downloading.')
  const url =
    'https://huggingface.co/' + model.repo + '/resolve/' + model.revision + '/' + model.file
  // Fetch bounded ranges concurrently, but only commit a contiguous prefix for resume.
  const chunkSize = 8 * 1024 * 1024
  const batch = new AbortController()
  async function chunk(offset: number) {
    const end = Math.min(offset + chunkSize, model.size) - 1
    for (let attempt = 0; ; attempt++) {
      const timeout = AbortSignal.timeout(90000)
      const requestSignal = AbortSignal.any([signal, batch.signal, timeout])
      try {
        const response = await fetch(url, {
          signal: requestSignal,
          headers: { Range: 'bytes=' + offset + '-' + end },
        })
        if (
          response.status !== 206 ||
          response.headers.get('content-range') !== 'bytes ' + offset + '-' + end + '/' + model.size
        ) {
          await response.body?.cancel()
          throw Error('Unexpected download range (HTTP ' + response.status + ').')
        }
        const bytes = Buffer.from(await response.arrayBuffer())
        if (bytes.length !== end - offset + 1) throw Error('Incomplete model download.')
        return bytes
      } catch (error) {
        if (attempt >= 3 || signal.aborted || batch.signal.aborted) throw error
        await delay(1000 * 2 ** attempt, undefined, { signal })
      }
    }
  }
  async function* parts() {
    const queue: Promise<Buffer>[] = []
    let offset = start
    let completed = start
    progress(start)
    while (completed < model.size) {
      while (queue.length < 6 && offset < model.size) {
        const pending = chunk(offset)
        pending.catch(() => {}) // Observed in order below, even when later ranges fail first.
        queue.push(pending)
        offset += chunkSize
      }
      const data = await queue.shift()!
      yield data
      completed += data.length
      progress(completed)
    }
  }
  try {
    await pipeline(parts(), createWriteStream(partial, { flags: 'a' }), { signal })
  } finally {
    batch.abort()
  }
  if ((await stat(partial)).size < model.size) throw Error('Download interrupted. Retry to resume.')
  progress(model.size)
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(partial, { signal })) hash.update(chunk)
  if (hash.digest('hex') !== model.digest) {
    await rm(partial)
    throw Error('Model verification failed. Download the file again.')
  }
  signal.throwIfAborted()
  await rename(partial, target)
  return target
}

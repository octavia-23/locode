import { execFile, spawn, type ChildProcess } from 'node:child_process'
import { mkdir, stat, writeFile } from 'node:fs/promises'
import { createServer } from 'node:net'
import { basename, dirname, join } from 'node:path'
import { promisify } from 'node:util'
import type { GGUFArchitectureInfo } from './gguf.js'
import type { OptimizationMode } from './memory.js'

const execFileAsync = promisify(execFile)

export type InferenceEngineId = 'llamacpp' | 'strata'
export type PreferredInferenceEngine = 'auto' | InferenceEngineId
export type StrataKvMode = 'fp16' | 'int8' | 'fp8' | 'k8v4' | 'q4_0'

export type StrataRuntimeInfo = {
  installed: boolean
  exePath?: string
  controlDir?: string
  pythonPath?: string
  splitScript?: string
  packScript?: string
  serveScript?: string
  canPreparePack: boolean
  canServeOpenAI: boolean
}

export type StrataPackPaths = {
  dir: string
  packDir: string
  trunkPath: string
  plePath?: string
  profilePath: string
  ready: boolean
}

export type StrataSelectionInput = {
  preferredEngine?: PreferredInferenceEngine
  explicitServerPath?: string
  strataInstalled: boolean
  hasPreparedPack: boolean
  arch?: Partial<GGUFArchitectureInfo>
  totalVramMb: number
  freeVramMb: number
  totalRamMb: number
  availableRamMb: number
  commitFreeMb?: number
  expertComplementMb?: number
  optimizationMode?: OptimizationMode
}

export type StrataSelectionResult = {
  engine: InferenceEngineId
  reason: string
  warnings: string[]
  requiresPackPreparation?: boolean
}

export type StrataLaunchConfigInput = {
  packDir: string
  trunkPath: string
  plePath?: string
  profilePath?: string
  contextSize: number
  kvMode?: StrataKvMode
  optimizationMode?: OptimizationMode
  hasDisplayOnGpu?: boolean
  computeCap?: string
  gpuName?: string
  commitFreeMb?: number
  availableRamMb?: number
  expertComplementMb?: number
  spec?: number
  kvGrow?: boolean
  gpuIndex?: number
}

const DEFAULT_VRAM_RESERVE_MIB: Record<OptimizationMode, number> = {
  performance: 256,
  balanced: 512,
  'low-memory': 768,
  'battery-saver': 768,
}

const DEFAULT_RAM_KEEP_GIB: Record<OptimizationMode, number> = {
  performance: 2,
  balanced: 4,
  'low-memory': 6,
  'battery-saver': 5,
}

async function isFile(filePath: string | undefined): Promise<boolean> {
  if (!filePath) return false
  return Boolean((await stat(filePath).catch(() => null))?.isFile())
}

async function isDir(dirPath: string | undefined): Promise<boolean> {
  if (!dirPath) return false
  return Boolean((await stat(dirPath).catch(() => null))?.isDirectory())
}

/**
 * Discovers an installed Strata runtime without hardcoding personal user paths.
 * Supports LOCODE_STRATA_SERVER, <dataDir>/runtimes/strata, and <dataDir>/strata-bench.
 */
export async function discoverStrataRuntime(dataDir: string): Promise<StrataRuntimeInfo> {
  const exe = process.platform === 'win32' ? 'strata.exe' : 'strata'
  const candidates = [
    process.env.LOCODE_STRATA_SERVER,
    join(dataDir, 'runtimes', 'strata', 'engine', exe),
    join(dataDir, 'runtimes', 'strata', exe),
    join(dataDir, 'strata-bench', 'engine', exe),
  ]
  let exePath: string | undefined
  for (const candidate of candidates) {
    if (await isFile(candidate)) {
      exePath = candidate
      break
    }
  }
  if (!exePath) {
    return {
      installed: false,
      canPreparePack: false,
      canServeOpenAI: false,
    }
  }

  const rootDir = dirname(dirname(exePath))
  const controlCandidates = [
    process.env.LOCODE_STRATA_CONTROL,
    join(dataDir, 'runtimes', 'strata', 'control'),
    join(rootDir, 'control'),
    join(dataDir, 'strata-bench', 'control'),
  ]
  let controlDir: string | undefined
  for (const candidate of controlCandidates) {
    if (await isDir(candidate)) {
      controlDir = candidate
      break
    }
  }

  const pyExe = process.platform === 'win32' ? join('python', 'python.exe') : join('python', 'bin', 'python3')
  const pythonPath = controlDir && (await isFile(join(controlDir, pyExe)))
    ? join(controlDir, pyExe)
    : undefined
  const splitScript = controlDir && (await isFile(join(controlDir, 'tools', 'qwen4_split_gguf.py')))
    ? join(controlDir, 'tools', 'qwen4_split_gguf.py')
    : undefined
  const packScript = controlDir && (await isFile(join(controlDir, 'tools', 'iq_pack.py')))
    ? join(controlDir, 'tools', 'iq_pack.py')
    : undefined
  const serveScript = controlDir && (await isFile(join(controlDir, 'serve', 'server.py')))
    ? join(controlDir, 'serve', 'server.py')
    : undefined

  return {
    installed: true,
    exePath,
    controlDir,
    pythonPath,
    splitScript,
    packScript,
    serveScript,
    canPreparePack: Boolean(splitScript && packScript),
    canServeOpenAI: Boolean(serveScript && pythonPath),
  }
}

export function isStrataSupportedArchitecture(arch?: Partial<GGUFArchitectureInfo>): boolean {
  if (!arch) return false
  const name = (arch.architecture || '').toLowerCase()
  const isMoe = Boolean(arch.isMoe || (arch.expertCount ?? 0) > 1 || arch.layout?.experts)
  return isMoe && name.startsWith('qwen4')
}

/**
 * Resolves the sibling shard holding per_layer_token_embd.weight for split Qwen4 GGUFs.
 */
export function resolvePleShardPath(modelPath: string): string | undefined {
  const match = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(modelPath)
  if (!match) return undefined
  const total = Number(match[3])
  if (total < 2) return undefined
  return `${match[1]}-00002-of-${String(total).padStart(5, '0')}.gguf`
}

export async function inspectStrataPack(dataDir: string, modelPath: string): Promise<StrataPackPaths> {
  const stem = basename(modelPath).replace(/-\d{5}-of-\d{5}\.gguf$/i, '').replace(/\.gguf$/i, '')
  const safeStem = stem.replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 80)
  const dir = join(dataDir, 'strata-packs', safeStem)
  const packDir = join(dir, 'pack')
  const trunkPath = join(dir, 'qwen4-trunk40.gguf')
  const profilePath = join(dir, 'profile.bin')
  const pleCandidate = resolvePleShardPath(modelPath)
  const plePath = pleCandidate && (await isFile(pleCandidate)) ? pleCandidate : undefined
  const marker = join(packDir, 'native_experts.txt')
  const ready = (await isFile(marker)) && (await isFile(trunkPath))
  return { dir, packDir, trunkPath, plePath, profilePath, ready }
}

/**
 * Pure, benchmark-grounded engine selection between llama.cpp and Strata.
 * On RTX 4050 6GB + 16GB RAM with tight Windows commit, Strata falls back to SSD mmap
 * and loses to llama-server (~14 vs ~19 tok/s). When RAM/commit can hold the cold expert
 * complement, Strata's hot-expert VRAM pool wins decisively.
 */
export function selectInferenceEngine(input: StrataSelectionInput): StrataSelectionResult {
  const preferred = input.preferredEngine ?? 'auto'
  const warnings: string[] = []

  if (input.explicitServerPath) {
    return {
      engine: 'llamacpp',
      reason: 'Using explicit custom llama-server binary.',
      warnings,
    }
  }
  if (preferred === 'llamacpp') {
    return {
      engine: 'llamacpp',
      reason: 'llama.cpp selected by user preference.',
      warnings,
    }
  }
  if (!input.strataInstalled) {
    if (preferred === 'strata') {
      warnings.push('Strata runtime is not installed; falling back to llama.cpp.')
    }
    return {
      engine: 'llamacpp',
      reason: 'Strata runtime not installed.',
      warnings,
    }
  }
  if (!isStrataSupportedArchitecture(input.arch)) {
    if (preferred === 'strata') {
      warnings.push('Model architecture is not currently supported by the Strata adapter; using llama.cpp.')
    }
    return {
      engine: 'llamacpp',
      reason: 'Dense or non-Qwen4 MoE architecture uses llama.cpp.',
      warnings,
    }
  }

  const expertComplementMb = Math.max(
    0,
    Math.round(
      input.expertComplementMb ??
        (input.arch?.layout?.experts
          ? input.arch.layout.experts / 1048576 - Math.max(0, input.freeVramMb - 2200)
          : 0),
    ),
  )
  const commitTight =
    input.commitFreeMb !== undefined &&
    expertComplementMb > 0 &&
    input.commitFreeMb < expertComplementMb + 2048
  const ramTight =
    expertComplementMb > 0 && input.availableRamMb < expertComplementMb + 1536

  if (preferred === 'strata') {
    if (commitTight || ramTight) {
      warnings.push(
        `System memory/commit is tight for Strata's ~${expertComplementMb} MiB expert complement; Strata will fall back to disk mmap and may be slower than llama.cpp.`,
      )
    }
    return {
      engine: 'strata',
      reason: 'Strata selected by user preference.',
      warnings,
      requiresPackPreparation: !input.hasPreparedPack,
    }
  }

  // Automatic selection: prefer llama.cpp when full GPU fits comfortably or pack isn't ready yet.
  if (input.totalVramMb >= 20480 && (input.arch?.layout?.bytes ?? 0) / 1048576 < input.freeVramMb) {
    return {
      engine: 'llamacpp',
      reason: 'Model fits fully in VRAM; llama.cpp gives lowest overhead.',
      warnings,
    }
  }
  if (!input.hasPreparedPack) {
    return {
      engine: 'llamacpp',
      reason: 'Strata pack not prepared yet; using llama.cpp immediately.',
      warnings,
      requiresPackPreparation: true,
    }
  }
  if (commitTight || ramTight) {
    return {
      engine: 'llamacpp',
      reason: `Tight free RAM/commit for Strata's ~${expertComplementMb} MiB expert complement; llama.cpp mmap outperforms disk-paged Strata on this machine.`,
      warnings,
    }
  }
  return {
    engine: 'strata',
    reason: 'Strata expert-caching runtime selected for large MoE on constrained VRAM with sufficient RAM/commit headroom.',
    warnings,
  }
}

/**
 * Generates Strata's binary uniform expert profile (STRP v1, interleaved across layers).
 */
export function buildUniformStrataProfileBuffer(nLayers = 40, nExperts = 256): Buffer {
  const total = nLayers * nExperts
  const header = Buffer.alloc(24)
  header.write('STRP', 0, 'ascii')
  header.writeUInt32LE(1, 4) // version
  header.writeUInt32LE(nLayers, 8)
  header.writeUInt32LE(nExperts, 12)
  header.writeUInt32LE(total, 16)
  header.writeUInt32LE(total, 20)
  const pairs = Buffer.alloc(total * 4)
  let offset = 0
  for (let expert = 0; expert < nExperts; expert++) {
    for (let layer = 0; layer < nLayers; layer++) {
      pairs.writeUInt16LE(layer, offset)
      pairs.writeUInt16LE(expert, offset + 2)
      offset += 4
    }
  }
  return Buffer.concat([header, pairs])
}

export async function writeUniformStrataProfile(
  filePath: string,
  nLayers = 40,
  nExperts = 256,
): Promise<string> {
  await mkdir(dirname(filePath), { recursive: true })
  await writeFile(filePath, buildUniformStrataProfileBuffer(nLayers, nExperts))
  return filePath
}

/**
 * Builds architecture-aware Strata environment variables.
 * Automatically configures Turing (sm_75) tuning flags without forcing manual user setup.
 */
export function buildStrataEnv(
  input: Pick<StrataLaunchConfigInput, 'computeCap' | 'gpuName'>,
): Record<string, string> {
  const env: Record<string, string> = {}
  const cc = (input.computeCap || '').trim()
  if (cc === '7.5') {
    env.STRATA_SM75_PERF = '1'
    env.STRATA_SELECT_SIMT = '1'
    const noTensorCores = /\bGTX\s*16\d\d\b/i.test(input.gpuName || '')
    env.STRATA_BF16_TC = noTensorCores ? '0' : '1'
  }
  return env
}

/**
 * Builds safe argv for strata.exe using our RTX 4050 empirical safety defaults.
 * Never sets --vram-reserve-mib 0 on a GPU that drives the display.
 */
export function buildStrataArgs(input: StrataLaunchConfigInput): string[] {
  const mode: OptimizationMode = input.optimizationMode ?? 'balanced'
  const baseReserve = DEFAULT_VRAM_RESERVE_MIB[mode]
  // Only relax VRAM reserve below 256 MiB when the user has a separate display GPU.
  const vramReserveMib =
    input.hasDisplayOnGpu === false && mode === 'performance' ? 64 : baseReserve
  const ramKeepGib = DEFAULT_RAM_KEEP_GIB[mode]
  const kvMode: StrataKvMode = input.kvMode ?? 'int8'
  const spec = Math.max(2, Math.floor(input.spec ?? 2))

  const args = [
    '--pack',
    input.packDir,
    '--native',
    input.trunkPath,
    '--native-dense-gguf',
    input.trunkPath,
  ]
  if (input.plePath) {
    args.push('--ple-gguf', input.plePath, '--ple-io', 'direct')
  }
  args.push(
    '--kv',
    kvMode,
    ...(input.kvGrow !== false ? ['--kv-grow'] : []),
    '--spec',
    String(spec),
    '--prefill',
    'auto',
    '--pool-affinity',
    'auto',
    '--vram-reserve-mib',
    String(vramReserveMib),
    '--ram-keep-gib',
    String(ramKeepGib),
    '--max-context',
    String(Math.max(4096, Math.floor(input.contextSize || 8192))),
  )
  if (input.profilePath) {
    args.push('--expert-profile', input.profilePath, '--expert-cache', 'auto')
  }
  if (typeof input.gpuIndex === 'number' && Number.isInteger(input.gpuIndex) && input.gpuIndex >= 0) {
    args.push('--gpu', String(input.gpuIndex))
  }

  const tightCommit =
    input.commitFreeMb !== undefined &&
    input.expertComplementMb !== undefined &&
    input.commitFreeMb < input.expertComplementMb + 2048
  const tightRam =
    input.availableRamMb !== undefined &&
    input.expertComplementMb !== undefined &&
    input.availableRamMb < input.expertComplementMb + 1536
  if (tightCommit || tightRam) {
    args.push('--mmap-experts')
  }
  return args
}

/**
 * Prepares a Strata pack from an existing Qwen4 GGUF using Strata's bundled private Python.
 * Uses safe execFile argv arrays — zero shell interpolation.
 */
export async function prepareStrataPack(options: {
  runtime: StrataRuntimeInfo
  dataDir: string
  modelPath: string
  nLayers?: number
  nExperts?: number
  onProgress?: (text: string) => void
  signal?: AbortSignal
}): Promise<StrataPackPaths> {
  const { runtime, dataDir, modelPath, onProgress, signal } = options
  if (!runtime.installed || !runtime.splitScript || !runtime.packScript) {
    throw new Error('Strata pack preparation tools are not installed.')
  }
  const paths = await inspectStrataPack(dataDir, modelPath)
  if (paths.ready) {
    return paths
  }
  const python = runtime.pythonPath || (process.platform === 'win32' ? 'python.exe' : 'python3')
  await mkdir(paths.dir, { recursive: true })

  onProgress?.('Preparing Strata 40-layer trunk view…')
  await execFileAsync(
    python,
    [runtime.splitScript, '--gguf', modelPath, '--out', paths.trunkPath],
    { windowsHide: true, timeout: 600_000, signal },
  )

  onProgress?.('Packing dense weights & tokenizer for Strata…')
  await execFileAsync(
    python,
    [runtime.packScript, '--gguf', paths.trunkPath, '--out', paths.packDir, '--compat-bf16'],
    { windowsHide: true, timeout: 600_000, signal },
  )

  onProgress?.('Writing uniform Strata expert profile…')
  await writeUniformStrataProfile(paths.profilePath, options.nLayers ?? 40, options.nExperts ?? 256)

  const verified = await inspectStrataPack(dataDir, modelPath)
  if (!verified.ready) {
    throw new Error('Strata pack preparation did not produce native_experts.txt.')
  }
  return verified
}

export function mapKvTypeToStrataKvMode(kvType?: string): StrataKvMode {
  switch (kvType) {
    case 'f16':
    case 'bf16':
      return 'fp16'
    case 'q4_0':
      return 'q4_0'
    case 'q8_0':
    default:
      return 'int8'
  }
}

export type StrataServerConfigInput = {
  runtime: StrataRuntimeInfo
  pack: StrataPackPaths
  modelAlias: string
  args: string[]
  env?: Record<string, string>
  arch?: string
}

export function buildStrataServerConfig(input: StrataServerConfigInput): Record<string, unknown> {
  if (!input.runtime.exePath) {
    throw new Error('Strata engine executable path is missing.')
  }
  return {
    exe: input.runtime.exePath,
    args: input.args,
    cwd: input.pack.dir,
    tokenizer: join(input.pack.packDir, 'tokenizer'),
    model_name: input.modelAlias,
    arch: input.arch || 'qwen4exp',
    parallel: 1,
    offline: true,
    ...(input.env && Object.keys(input.env).length > 0 ? { env: input.env } : {}),
  }
}

async function allocateLoopbackPort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = createServer()
    srv.unref()
    srv.on('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      const port = typeof addr === 'object' && addr ? addr.port : 0
      srv.close((err) => {
        if (err) reject(err)
        else resolve(port)
      })
    })
  })
}

async function terminateProcessTree(proc: ChildProcess): Promise<void> {
  if (proc.exitCode !== null || proc.killed) return
  const pid = proc.pid
  if (process.platform === 'win32' && pid) {
    await execFileAsync('taskkill', ['/pid', String(pid), '/T', '/F'], {
      windowsHide: true,
      timeout: 5000,
    }).catch(() => {
      try {
        proc.kill('SIGTERM')
      } catch {
        // already exited
      }
    })
  } else {
    try {
      proc.kill('SIGTERM')
    } catch {
      // already exited
    }
  }
  await new Promise<void>((resolve) => {
    if (proc.exitCode !== null) return resolve()
    const timer = setTimeout(() => {
      try {
        proc.kill('SIGKILL')
      } catch {
        // already exited
      }
      resolve()
    }, 3000)
    proc.once('exit', () => {
      clearTimeout(timer)
      resolve()
    })
  })
}

export class StrataServerProcess {
  private proc: ChildProcess | undefined
  private port = 0
  private modelAlias = 'strata-local'
  private apiBase = ''

  isRunning(): boolean {
    return Boolean(this.proc && this.proc.exitCode === null && this.port > 0)
  }

  getApiBase(): string {
    return this.apiBase
  }

  getModelAlias(): string {
    return this.modelAlias
  }

  getPort(): number {
    return this.port
  }

  async checkHealth(timeoutMs = 2000): Promise<boolean> {
    if (!this.isRunning() || !this.apiBase) return false
    try {
      const res = await fetch(`${this.apiBase}/health`, {
        signal: AbortSignal.timeout(timeoutMs),
      })
      return res.ok
    } catch {
      return false
    }
  }

  async start(options: {
    runtime: StrataRuntimeInfo
    pack: StrataPackPaths
    modelAlias: string
    args: string[]
    env?: Record<string, string>
    arch?: string
    timeoutMs?: number
    signal?: AbortSignal
    onProgress?: (text: string) => void
  }): Promise<{ apiBase: string; port: number; configPath: string }> {
    const { runtime, pack, modelAlias, args, env, arch, signal, onProgress } = options
    if (!runtime.installed || !runtime.exePath || !runtime.pythonPath || !runtime.serveScript) {
      throw new Error('Strata OpenAI server runtime (python + serve/server.py + strata.exe) is incomplete.')
    }
    if (!pack.ready) {
      throw new Error('Strata pack is not prepared for this model.')
    }
    await this.stopAndWait()
    signal?.throwIfAborted()

    const port = await allocateLoopbackPort()
    const configPath = join(pack.dir, 'strata-locode.json')
    const cfg = buildStrataServerConfig({ runtime, pack, modelAlias, args, env, arch })
    await mkdir(pack.dir, { recursive: true })
    await writeFile(configPath, JSON.stringify(cfg, null, 2), 'utf8')

    onProgress?.(`Starting Strata server on 127.0.0.1:${port}…`)
    const childEnv: NodeJS.ProcessEnv = { ...process.env, ...env }
    const proc = spawn(
      runtime.pythonPath,
      [
        runtime.serveScript,
        '--engine',
        'strata',
        '--config',
        configPath,
        '--host',
        '127.0.0.1',
        '--port',
        String(port),
        '--offline',
        '--any-model',
      ],
      {
        cwd: runtime.controlDir || pack.dir,
        env: childEnv,
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    )
    this.proc = proc
    this.port = port
    this.modelAlias = modelAlias
    this.apiBase = `http://127.0.0.1:${port}`

    let stderrTail = ''
    const appendLog = (chunk: Buffer) => {
      stderrTail = (stderrTail + chunk.toString('utf8')).slice(-2048)
    }
    proc.stderr?.on('data', appendLog)
    proc.stdout?.on('data', appendLog)

    const timeoutMs = options.timeoutMs ?? 120_000
    const startMs = Date.now()
    try {
      while (Date.now() - startMs < timeoutMs) {
        signal?.throwIfAborted()
        if (proc.exitCode !== null) {
          throw new Error(
            `Strata server exited early (code ${proc.exitCode}): ${stderrTail.trim().slice(-400)}`,
          )
        }
        if (await this.checkHealth(1500)) {
          return { apiBase: this.apiBase, port, configPath }
        }
        await new Promise((r) => setTimeout(r, 400))
      }
      throw new Error(`Strata server timed out waiting for /health after ${Math.round(timeoutMs / 1000)}s.`)
    } catch (err) {
      await this.stopAndWait()
      throw err
    }
  }

  async stopAndWait(): Promise<void> {
    const proc = this.proc
    this.proc = undefined
    this.port = 0
    this.apiBase = ''
    if (proc) {
      await terminateProcessTree(proc)
    }
  }
}

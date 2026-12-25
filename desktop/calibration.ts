import { createHash } from 'node:crypto'
import { cpus, totalmem } from 'node:os'
import { mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import { join, normalize } from 'node:path'
import type { FlashAttnMode, KvType, OptimizationMode } from './catalog.js'

export type HardwareDeviceIdentity = {
  id: string
  name: string
  totalMb?: number
}

export type HardwareFingerprintInput = {
  cpuModel?: string
  cpuThreads?: number
  totalRamMb?: number
  devices?: HardwareDeviceIdentity[]
  driverVersion?: string
}

export type Profile = {
  prefill: number
  decode: number
  fast: boolean
  tested: number
  device: string
  model: string
  hardwareFingerprint?: string
}

export type WorkingConfig = {
  modelPath: string
  modelSize: number
  modelMtimeMs: number
  engineKey: string
  hardwareFingerprint: string
  backend: string
  nGpuLayers: number
  cpuMoeLayers?: number
  context: number
  cacheTypeK?: KvType
  cacheTypeV?: KvType
  batchSize?: number
  ubatchSize?: number
  threads?: number
  flashAttn?: boolean
  flashAttnMode?: FlashAttnMode
  cacheReuse?: number
  lazyMode?: 'on' | 'off'
  loadMode?: 'mmap' | 'auto'
  noRepack?: boolean
  cacheRam?: number
  fitOff?: boolean
  serverPath?: string
  strategy?: 'full-gpu' | 'moe-hybrid' | 'partial-gpu' | 'cpu-only'
  optimizationMode?: OptimizationMode
  autoKv?: boolean
  degraded?: boolean
  verifiedAt: number
  lastLoadMs?: number
  lastError?: string
}

const MAX_CACHE_AGE_MS = 30 * 86400000
const WORKING_CONFIG_SCHEMA_VERSION = 1

export function computeHardwareFingerprint(input: HardwareFingerprintInput = {}): string {
  const cpuList = cpus()
  const cpuModel = (input.cpuModel ?? cpuList[0]?.model ?? 'unknown').trim()
  const cpuThreads = input.cpuThreads ?? cpuList.length
  const totalRamMb = input.totalRamMb ?? Math.round(totalmem() / 1048576)
  // Deliberately exclude free/available memory so normal OS activity never invalidates benchmarks.
  const devices = [...(input.devices ?? [])]
    .map((d) => ({ id: d.id, name: d.name.trim(), totalMb: d.totalMb ?? 0 }))
    .sort((a, b) => a.id.localeCompare(b.id) || a.name.localeCompare(b.name))
  return createHash('sha256')
    .update(
      JSON.stringify([1, cpuModel, cpuThreads, totalRamMb, devices, input.driverVersion ?? '']),
    )
    .digest('hex')
    .slice(0, 32)
}

async function writeJsonAtomic(file: string, value: unknown): Promise<void> {
  const tmp = `${file}.${process.pid}.${Date.now()}.tmp`
  await writeFile(tmp, JSON.stringify(value, null, 2), 'utf8')
  await rename(tmp, file)
}

export function workingConfigKey(modelPath: string): string {
  return createHash('sha256').update(normalize(modelPath)).digest('hex').slice(0, 32)
}

function workingConfigPath(dataDir: string, modelPath: string): string {
  return join(dataDir, 'calibration', 'working', `${workingConfigKey(modelPath)}.json`)
}

export async function saveWorkingConfig(dataDir: string, config: WorkingConfig): Promise<string> {
  const file = workingConfigPath(dataDir, config.modelPath)
  await mkdir(join(dataDir, 'calibration', 'working'), { recursive: true })
  await writeJsonAtomic(file, { schema: WORKING_CONFIG_SCHEMA_VERSION, ...config })
  return file
}

export async function loadWorkingConfig(
  dataDir: string,
  modelPath: string,
  currentFingerprint: string,
  expected: { modelSize: number; modelMtimeMs: number; engineKey: string },
): Promise<WorkingConfig | undefined> {
  const file = workingConfigPath(dataDir, modelPath)
  const raw = await readFile(file, 'utf8')
    .then((text) => JSON.parse(text) as Partial<WorkingConfig> & { schema?: number })
    .catch(() => undefined)
  if (!raw || raw.schema !== WORKING_CONFIG_SCHEMA_VERSION) return undefined
  const stale =
    raw.hardwareFingerprint !== currentFingerprint ||
    raw.modelSize !== expected.modelSize ||
    raw.modelMtimeMs !== expected.modelMtimeMs ||
    raw.engineKey !== expected.engineKey ||
    typeof raw.verifiedAt !== 'number' ||
    Date.now() - raw.verifiedAt > MAX_CACHE_AGE_MS ||
    typeof raw.backend !== 'string' ||
    typeof raw.nGpuLayers !== 'number' ||
    typeof raw.context !== 'number'
  if (stale) {
    await rm(file, { force: true }).catch(() => {})
    return undefined
  }
  return raw as WorkingConfig
}

export async function clearWorkingConfig(dataDir: string, modelPath: string): Promise<void> {
  const file = workingConfigPath(dataDir, modelPath)
  await rm(file, { force: true }).catch(() => {})
}

export async function pruneStaleCalibrations(
  dataDir: string,
  currentFingerprint: string,
): Promise<number> {
  let removed = 0
  const calDir = join(dataDir, 'calibration')
  const entries = await readdir(calDir, { withFileTypes: true }).catch(() => [])
  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith('.json')) continue
    const file = join(calDir, entry.name)
    const parsed = await readFile(file, 'utf8')
      .then((text) => JSON.parse(text) as Partial<Profile>)
      .catch(() => undefined)
    const expired =
      !parsed ||
      typeof parsed.tested !== 'number' ||
      Date.now() - parsed.tested >= MAX_CACHE_AGE_MS ||
      (parsed.hardwareFingerprint !== undefined &&
        parsed.hardwareFingerprint !== currentFingerprint)
    if (expired) {
      await rm(file, { force: true }).catch(() => {})
      removed++
    }
  }
  const workingDir = join(calDir, 'working')
  const workingEntries = await readdir(workingDir, { withFileTypes: true }).catch(() => [])
  for (const entry of workingEntries) {
    if (!entry.isFile() || !entry.name.endsWith('.json')) continue
    const file = join(workingDir, entry.name)
    const parsed = await readFile(file, 'utf8')
      .then((text) => JSON.parse(text) as Partial<WorkingConfig>)
      .catch(() => undefined)
    const expired =
      !parsed ||
      parsed.hardwareFingerprint !== currentFingerprint ||
      typeof parsed.verifiedAt !== 'number' ||
      Date.now() - parsed.verifiedAt >= MAX_CACHE_AGE_MS
    if (expired) {
      await rm(file, { force: true }).catch(() => {})
      removed++
    }
  }
  return removed
}

export function tune(prefill: number, decode: number) {
  if (![prefill, decode].every((n) => Number.isFinite(n) && n > 0))
    throw Error('No usable timings reported by this engine.')
  // Keep the initial prompt under roughly 4 seconds of prefill on slower devices.
  return {
    prefill: Math.round(prefill),
    decode: Math.round(decode * 10) / 10,
    fast: prefill < 400 || decode < 18,
  }
}

export async function calibrate(
  data: string,
  model: {
    path: string
    name: string
    context: number
    backend: string
    kvCache: string
    trialSpeed?: { prefill: number; decode: number }
    nGpuLayers?: number
    cpuMoeLayers?: number
    batchSize?: number
    ubatchSize?: number
    engineKey: string
  },
  base: string,
  device: string,
  signal: AbortSignal,
  force = false,
  options?: { hardwareFingerprint?: string },
) {
  const info = await stat(model.path)
  const hwFingerprint =
    options?.hardwareFingerprint ??
    computeHardwareFingerprint({
      cpuModel: cpus()[0]?.model,
      cpuThreads: cpus().length,
      totalRamMb: Math.round(totalmem() / 1048576),
    })
  const key = createHash('sha256')
    .update(
      JSON.stringify([
        4,
        model.path,
        info.size,
        info.mtimeMs,
        model.engineKey,
        model.backend,
        model.kvCache,
        model.nGpuLayers,
        model.cpuMoeLayers,
        model.batchSize,
        model.ubatchSize,
        model.context,
        hwFingerprint,
        device,
      ]),
    )
    .digest('hex')
  const dir = join(data, 'calibration')
  const file = join(dir, key + '.json')
  if (!force && !model.trialSpeed) {
    const cached: Profile | undefined = await readFile(file, 'utf8')
      .then(JSON.parse)
      .catch(() => undefined)
    if (
      cached &&
      Date.now() - cached.tested < MAX_CACHE_AGE_MS &&
      cached.prefill > 0 &&
      cached.decode > 0 &&
      (!cached.hardwareFingerprint || cached.hardwareFingerprint === hwFingerprint)
    )
      return cached
  }
  signal.throwIfAborted()
  const result: Profile = {
    ...(!force && model.trialSpeed
      ? tune(model.trialSpeed.prefill, model.trialSpeed.decode)
      : await measureSpeed(base, signal)),
    tested: Date.now(),
    device,
    model: model.name,
    hardwareFingerprint: hwFingerprint,
  }
  signal.throwIfAborted()
  await mkdir(dir, { recursive: true })
  await writeJsonAtomic(file, result)
  return result
}

export async function measureSpeed(base: string, signal: AbortSignal) {
  // A fixed synthetic input exercises the actual loaded quant, device and KV configuration.
  // No workspace data is sent. Bypass prefix reuse to measure fresh prompt processing.
  async function sample(tokens: number) {
    signal.throwIfAborted()
    const res = await fetch(new URL('/completion', base), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: AbortSignal.any([signal, AbortSignal.timeout(90000)]),
      body: JSON.stringify({
        prompt:
          'Read the following functions.\n' +
          Array.from(
            { length: 14 },
            (_, i) => 'function add' + i + '(a, b) { return a + b + ' + i + '; }',
          ).join('\n') +
          '\nContinue the sequence.\nfunction add',
        temperature: 0,
        seed: 17,
        n_predict: tokens,
        ignore_eos: true,
        stream: false,
        cache_prompt: false,
      }),
    })
    if (!res.ok) throw Error('Benchmark unavailable on this engine (' + res.status + ').')
    const { timings } = (await res.json()) as {
      timings?: { prompt_per_second: number; predicted_per_second: number }
    }
    return tune(timings?.prompt_per_second ?? 0, timings?.predicted_per_second ?? 0)
  }
  // The first prefill and decode can include GPU pipeline compilation.
  await sample(3)
  return sample(24)
}

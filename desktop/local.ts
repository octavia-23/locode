import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { stat } from 'node:fs/promises'
import { basename, join, isAbsolute } from 'node:path'
import { freemem } from 'node:os'
import { fileURLToPath } from 'node:url'
import { HardwareDetector } from '../src/hardware/detector.js'
import { getSharedLlamaRuntime } from '../src/providers/factory.js'
import {
  buildKvFallbackPlan,
  catalog,
  download,
  checkGGUF,
  findCatalogEntryByPath,
  findMmprojForModel,
  isMmprojFile,
  normalizeEngineConfig,
  quantFit,
  recommend,
  recommendQuant,
  resolveContext,
  resolveQuant,
  type EngineConfig,
  type ThinkingLevel,
} from './catalog.js'

export type ThinkingCaps = {
  supported: boolean
  efforts: string[]
}

async function probeThinkingCaps(apiBase: string): Promise<ThinkingCaps> {
  try {
    const base = apiBase.replace(/\/v1\/?$/, '')
    const res = await fetch(`${base}/props`, { signal: AbortSignal.timeout(2000) })
    if (!res.ok) return { supported: true, efforts: [] }
    const props = (await res.json()) as any
    const caps = props?.chat_template_caps || {}
    const tpl = typeof props?.chat_template === 'string' ? props.chat_template : ''
    const efforts = Array.isArray(caps.reasoning_effort_levels)
      ? caps.reasoning_effort_levels.filter((x: unknown): x is string => typeof x === 'string')
      : []
    const supported =
      efforts.length > 0 ||
      Boolean(caps.supports_reasoning_effort) ||
      Boolean(caps.supports_preserve_reasoning) ||
      tpl.includes('enable_thinking') ||
      tpl.includes('<think>')
    return { supported, efforts }
  } catch {
    return { supported: true, efforts: [] }
  }
}

type Report = (type: string, data?: object) => void
const server = fileURLToPath(new URL('./llama/llama-server.exe', import.meta.url))
const directory = join(process.argv[2], 'models')
const runtime = getSharedLlamaRuntime()
let active:
  | {
      path: string
      name: string
      backend: string
      context: number
      requestedContext?: number
      mmproj?: string
      vision: boolean
      thinkingCaps: ThinkingCaps
      engineKey: string
      kvCache: string
      autoKv: boolean
    }
  | undefined
export function activeModel() {
  return runtime.getStatus().isRunning ? active : undefined
}
let detection: ReturnType<typeof detect> | undefined

async function detect() {
  const profile = await HardwareDetector.getProfile()
  const { stdout, stderr } = await promisify(execFile)(server, ['--list-devices'], {
    windowsHide: true,
    timeout: 15000,
  }).catch(() => ({ stdout: '', stderr: '' }))
  const devices = [
    ...(stdout + '\n' + stderr).matchAll(/(Vulkan\d+): (.+) \((\d+) MiB, (\d+) MiB free\)/g),
  ]
  const gpu =
    devices.find((match) => match[2] === profile.deviceName) ||
    devices.find((match) => /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(match[2])) ||
    devices[0]
  const vram = gpu ? Number(gpu[4]) : 0
  const ram = profile.totalRamMb
  const available = Math.round(freemem() / 1048576)
  const dedicated =
    !!gpu && (gpu[2] === profile.deviceName || /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(gpu[2]))
  return {
    cpu: profile.cpuModel,
    ram,
    available,
    gpu: gpu?.[2] || 'CPU mode',
    device: gpu?.[1],
    devices: devices.map((match) => ({ id: match[1], name: match[2], freeMb: Number(match[4]) })),
    vram: dedicated ? profile.totalVramMb || Number(gpu?.[3]) : 0,
    freeVram: dedicated ? vram : 0,
    ...recommend(ram, available, dedicated ? vram : 0),
  }
}

export async function library(report: Report) {
  detection ??= detect()
  const hardware = await detection
  const models = await Promise.all(
    catalog.map(async (m) => {
      const quants = await Promise.all(
        m.quants.map(async (q) => {
          let installedAll = true
          let partialBytes = 0
          for (const part of q.parts) {
            const pPath = join(directory, basename(part.file))
            const fullSize = (await stat(pPath).catch(() => null))?.size
            if (fullSize === part.size) {
              partialBytes += part.size
            } else {
              installedAll = false
              partialBytes += (await stat(pPath + '.part').catch(() => null))?.size || 0
            }
          }
          const primaryPath = join(directory, basename(q.parts[0].file))
          return {
            id: q.id,
            label: q.label,
            size: q.size,
            parts: q.parts.length,
            path: primaryPath,
            installed: installedAll,
            partial: installedAll ? 0 : partialBytes,
            fit: quantFit(q.size, hardware.ram, hardware.vram),
          }
        }),
      )
      const recQuantId = recommendQuant(m, hardware.ram, hardware.vram)
      const rec = quants.find((q) => q.id === recQuantId) || quants[0]
      return {
        id: m.id,
        name: m.name,
        publisher: m.publisher,
        tag: m.tag,
        defaultQuant: m.defaultQuant,
        recommendedQuant: recQuantId,
        quants,
        size: rec.size,
        path: rec.path,
        installed: rec.installed,
        partial: rec.partial,
      }
    }),
  )
  report('library', { hardware, models })
}

export async function stopLocal() {
  active = undefined
  await runtime.stopAndWait()
}

export async function activate(
  path: string,
  signal: AbortSignal,
  report: Report,
  requestedContext?: number,
  requestedMmproj?: string | null,
  _requestedThinking?: ThinkingLevel,
  requestedEngine?: EngineConfig,
) {
  if (!isAbsolute(path)) throw Error('Choose a local GGUF model.')
  if (isMmprojFile(path)) {
    throw Error(
      'That file is a vision projector (mmproj), not a standalone model. Open the main model GGUF first, then attach this file as its vision projector.',
    )
  }
  await checkGGUF(path)
  const engine = normalizeEngineConfig(requestedEngine)
  if (engine.serverPath) {
    if (!isAbsolute(engine.serverPath)) throw Error('Choose an absolute path for the engine binary.')
    const info = await stat(engine.serverPath).catch(() => null)
    if (!info?.isFile()) throw Error('Custom engine binary not found: ' + engine.serverPath)
  }
  let mmprojPath: string | undefined
  if (requestedMmproj === null) {
    mmprojPath = undefined
  } else if (typeof requestedMmproj === 'string') {
    if (!isAbsolute(requestedMmproj)) throw Error('Choose a local mmproj GGUF file.')
    await checkGGUF(requestedMmproj)
    mmprojPath = requestedMmproj
  } else {
    mmprojPath = await findMmprojForModel(path)
  }
  const knownEntry = findCatalogEntryByPath(directory, path)
  const name = knownEntry
    ? knownEntry.model.quants.length > 1
      ? `${knownEntry.model.name} (${knownEntry.quant.label})`
      : knownEntry.model.name
    : basename(path).replace(/\.gguf$/i, '')
  const modelAlias = knownEntry?.model.id || 'locode-gguf'
  detection ??= detect()
  const {
    device: detectedDevice,
    devices: detectedDevices,
    freeVram: detectedFreeVram,
    context: recommended,
  } = await detection
  const targetContext = resolveContext(requestedContext, recommended)
  const currentActive = activeModel()
  if (
    currentActive &&
    currentActive.path === path &&
    currentActive.mmproj === mmprojPath &&
    currentActive.engineKey === engine.key &&
    (currentActive.context === targetContext ||
      (requestedContext === undefined && currentActive.requestedContext === undefined)) &&
    (await runtime.checkExistingServer())
  ) {
    signal.throwIfAborted()
    report('localReady', active)
    return runtime.getConfig().contextSize
  }
  signal.throwIfAborted()
  await stopLocal()
  const deviceChoice = engine.device
  const backends =
    deviceChoice === 'cpu'
      ? ['cpu']
      : deviceChoice && deviceChoice !== 'auto'
        ? [deviceChoice, 'cpu']
        : detectedDevice
          ? [detectedDevice, 'cpu']
          : ['cpu']
  const hasExtraKvFlag = engine.extraArgs.some(
    (arg) =>
      arg === '--cache-type-k' ||
      arg === '-ctk' ||
      arg === '--cache-type-v' ||
      arg === '-ctv' ||
      arg.startsWith('--cache-type-k=') ||
      arg.startsWith('--cache-type-v=') ||
      arg.startsWith('-ctk=') ||
      arg.startsWith('-ctv='),
  )
  const hasExplicitKv = Boolean(engine.cacheTypeK || engine.cacheTypeV || hasExtraKvFlag)
  for (const backend of backends) {
    const cpu = backend === 'cpu'
    const contextSize =
      requestedContext === undefined && cpu ? Math.min(targetContext, 8192) : targetContext
    const selectedDevice = detectedDevices.find((d) => d.id === backend)
    const freeDedicatedMb = cpu
      ? 0
      : backend === detectedDevice
        ? detectedFreeVram
        : selectedDevice && /GeForce|Radeon RX|Arc\(TM\) [AB]\d/i.test(selectedDevice.name)
          ? selectedDevice.freeMb
          : 0
    const kvAttempts = cpu
      ? [{ cacheTypeK: engine.cacheTypeK, cacheTypeV: engine.cacheTypeV, auto: false }]
      : buildKvFallbackPlan(
          freeDedicatedMb,
          contextSize,
          engine.cacheTypeK,
          engine.cacheTypeV,
          hasExtraKvFlag,
        )
    const update = (text: string) => report('localProgress', { text })
    for (let i = 0; i < kvAttempts.length; i++) {
      const kvAttempt = kvAttempts[i]
      runtime.setConfig({
        managed: true,
        serverPath: engine.serverPath || server,
        modelPath: path,
        modelAlias,
        port: 8081,
        host: '127.0.0.1',
        autoPort: true,
        device: backend,
        nGpuLayers: cpu ? 0 : (engine.nGpuLayers ?? 999),
        threads: engine.threads,
        cacheTypeK: kvAttempt.cacheTypeK,
        cacheTypeV: kvAttempt.cacheTypeV,
        extraArgs: engine.extraArgs,
        contextSize,
        mmprojPath,
        reasoning: engine.reasoningBudget === 0 ? 'off' : 'auto',
        reasoningBudget: engine.reasoningBudget,
      })
      try {
        await runtime.ensureReady(update, signal)
        signal.throwIfAborted()
        const thinkingCaps = await probeThinkingCaps(runtime.getApiBase())
        const kvK = kvAttempt.cacheTypeK
        const kvV = kvAttempt.cacheTypeV
        const kvCache = hasExtraKvFlag
          ? 'custom'
          : kvK === kvV
            ? kvK || 'f16'
            : `${kvK || 'f16'}/${kvV || 'f16'}`
        active = {
          path,
          name,
          backend,
          context: runtime.getConfig().contextSize,
          requestedContext,
          mmproj: mmprojPath,
          vision: Boolean(mmprojPath),
          thinkingCaps,
          engineKey: engine.key,
          kvCache,
          autoKv: kvAttempt.auto,
        }
        report('localReady', active)
        return runtime.getConfig().contextSize
      } catch (error) {
        await stopLocal()
        signal.throwIfAborted()
        if (i + 1 < kvAttempts.length) {
          const nextAttempt = kvAttempts[i + 1]
          const triedLabel = kvAttempt.cacheTypeK || 'f16'
          const nextLabel = nextAttempt.cacheTypeK || 'f16'
          update(
            `GPU load with ${triedLabel} KV cache failed at ${Math.round(contextSize / 1024)}K. Retrying with ${nextLabel}…`,
          )
          continue
        }
        if (cpu) throw error
        update('GPU load failed. Trying CPU…')
      }
    }
  }
  throw Error('Unable to load this GGUF.')
}

export async function loadLocal(
  request: {
    modelId?: string
    quantId?: string
    path?: string
    context?: number
    mmproj?: string | null
    thinking?: ThinkingLevel
    engine?: EngineConfig
  },
  signal: AbortSignal,
  report: Report,
) {
  const item = catalog.find((m) => m.id === request.modelId)
  let path = request.path
  if (item) {
    const quant = resolveQuant(item, request.quantId)
    const partSuffix = (idx?: number, count?: number) =>
      count && count > 1 && idx !== undefined ? ` · part ${idx + 1}/${count}` : ''
    path = await download(
      directory,
      item,
      signal,
      (bytes, partIdx, partCount) => {
        const text =
          bytes >= quant.size
            ? 'Verifying checksum…'
            : `Downloading ${item.name} (${quant.label}${partSuffix(partIdx, partCount)})`
        report('localProgress', { text, bytes, total: quant.size })
      },
      quant.parts,
    )
    await library(report)
  }
  if (!path) throw Error('Choose a GGUF model.')
  await activate(path, signal, report, request.context, request.mmproj, request.thinking, request.engine)
}

export function serverExited() {
  if (active && !runtime.getStatus().isRunning) {
    active = undefined
    return true
  }
  return false
}

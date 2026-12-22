import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { stat } from 'node:fs/promises'
import { basename, join, isAbsolute } from 'node:path'
import { freemem } from 'node:os'
import { fileURLToPath } from 'node:url'
import { HardwareDetector } from '../src/hardware/detector.js'
import { getSharedLlamaRuntime } from '../src/providers/factory.js'
import {
  catalog,
  download,
  checkGGUF,
  findMmprojForModel,
  isMmprojFile,
  recommend,
  resolveContext,
} from './catalog.js'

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
    vram: dedicated ? profile.totalVramMb || Number(gpu?.[3]) : 0,
    ...recommend(ram, available, dedicated ? vram : 0),
  }
}

export async function library(report: Report) {
  detection ??= detect()
  const hardware = await detection
  const models = await Promise.all(
    catalog.map(async (m) => {
      const path = join(directory, m.file)
      const installed = (await stat(path).catch(() => null))?.size === m.size
      const partial = (await stat(path + '.part').catch(() => null))?.size || 0
      return {
        id: m.id,
        name: m.name,
        publisher: m.publisher,
        size: m.size,
        path,
        installed,
        partial,
      }
    }),
  )
  report('library', { hardware, models })
}

export function stopLocal() {
  active = undefined
  runtime.stop()
}

export async function activate(
  path: string,
  signal: AbortSignal,
  report: Report,
  requestedContext?: number,
  requestedMmproj?: string | null,
) {
  if (!isAbsolute(path)) throw Error('Choose a local GGUF model.')
  if (isMmprojFile(path)) {
    throw Error(
      'That file is a vision projector (mmproj), not a standalone model. Open the main model GGUF first, then attach this file as its vision projector.',
    )
  }
  await checkGGUF(path)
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
  const known = catalog.find((m) => join(directory, m.file) === path)
  const name = known?.name || basename(path).replace(/\.gguf$/i, '')
  const modelAlias = known?.id || 'locode-gguf'
  detection ??= detect()
  const { device, context: recommended } = await detection
  const targetContext = resolveContext(requestedContext, recommended)
  const currentActive = activeModel()
  if (
    currentActive &&
    currentActive.path === path &&
    currentActive.mmproj === mmprojPath &&
    (currentActive.context === targetContext ||
      (requestedContext === undefined && currentActive.requestedContext === undefined)) &&
    (await runtime.checkExistingServer())
  ) {
    signal.throwIfAborted()
    report('localReady', active)
    return runtime.getConfig().contextSize
  }
  signal.throwIfAborted()
  stopLocal()
  for (const backend of device ? [device, 'cpu'] : ['cpu']) {
    const cpu = backend === 'cpu'
    const contextSize =
      requestedContext === undefined && cpu ? Math.min(targetContext, 8192) : targetContext
    runtime.setConfig({
      managed: true,
      serverPath: server,
      modelPath: path,
      modelAlias,
      port: 8081,
      host: '127.0.0.1',
      autoPort: true,
      device: backend,
      nGpuLayers: cpu ? 0 : 999,
      contextSize,
      mmprojPath,
    })
    const update = (text: string) => report('localProgress', { text })
    try {
      await runtime.ensureReady(update, signal)
      signal.throwIfAborted()
      active = {
        path,
        name,
        backend,
        context: runtime.getConfig().contextSize,
        requestedContext,
        mmproj: mmprojPath,
        vision: Boolean(mmprojPath),
      }
      report('localReady', active)
      return runtime.getConfig().contextSize
    } catch (error) {
      stopLocal()
      signal.throwIfAborted()
      if (cpu) throw error
      update('GPU load failed. Trying CPU…')
    }
  }
  throw Error('Unable to load this GGUF.')
}

export async function loadLocal(
  request: { modelId?: string; path?: string; context?: number; mmproj?: string | null },
  signal: AbortSignal,
  report: Report,
) {
  const item = catalog.find((m) => m.id === request.modelId)
  let path = request.path
  if (item) {
    path = await download(directory, item, signal, (bytes) => {
      const text = bytes === item.size ? 'Verifying checksum…' : 'Downloading ' + item.name
      report('localProgress', { text, bytes, total: item.size })
    })
    await library(report)
  }
  if (!path) throw Error('Choose a GGUF model.')
  await activate(path, signal, report, request.context, request.mmproj)
}

export function serverExited() {
  if (active && !runtime.getStatus().isRunning) {
    active = undefined
    return true
  }
  return false
}

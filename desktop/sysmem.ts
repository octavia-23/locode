import { execFile } from 'node:child_process'
import { freemem, platform, totalmem } from 'node:os'
import { promisify } from 'node:util'

export type SystemMemorySnapshot = {
  totalPhysicalMb: number
  freePhysicalMb: number
  commitLimitMb?: number
  commitFreeMb?: number
}

const CACHE_TTL_MS = 2000
let cached: { at: number; value: SystemMemorySnapshot } | undefined

const execFileAsync = promisify(execFile)

/**
 * Pure parser for PowerShell JSON output from Win32_OperatingSystem.
 * Values from CIM are reported in KiB.
 */
export function parseWindowsCimMemory(raw: string): Partial<SystemMemorySnapshot> {
  const trimmed = String(raw || '').trim()
  if (!trimmed) return {}
  try {
    const parsed = JSON.parse(trimmed) as {
      TotalVisibleMemorySize?: number | string
      FreePhysicalMemory?: number | string
      TotalVirtualMemorySize?: number | string
      FreeVirtualMemory?: number | string
    }
    const toMb = (value: number | string | undefined) => {
      const n = Number(value)
      return Number.isFinite(n) && n >= 0 ? Math.round(n / 1024) : undefined
    }
    const totalPhysicalMb = toMb(parsed.TotalVisibleMemorySize)
    const freePhysicalMb = toMb(parsed.FreePhysicalMemory)
    const commitLimitMb = toMb(parsed.TotalVirtualMemorySize)
    const commitFreeMb = toMb(parsed.FreeVirtualMemory)
    return {
      ...(totalPhysicalMb !== undefined ? { totalPhysicalMb } : {}),
      ...(freePhysicalMb !== undefined ? { freePhysicalMb } : {}),
      ...(commitLimitMb !== undefined ? { commitLimitMb } : {}),
      ...(commitFreeMb !== undefined ? { commitFreeMb } : {}),
    }
  } catch {
    return {}
  }
}

/**
 * Returns live physical RAM and (on Windows) commit-charge headroom.
 * Never throws; falls back to Node's os.totalmem() / os.freemem().
 */
export async function getSystemMemory(force = false): Promise<SystemMemorySnapshot> {
  const now = Date.now()
  if (!force && cached && now - cached.at < CACHE_TTL_MS) {
    return cached.value
  }
  const fallback: SystemMemorySnapshot = {
    totalPhysicalMb: Math.round(totalmem() / 1048576),
    freePhysicalMb: Math.round(freemem() / 1048576),
  }
  if (platform() !== 'win32') {
    cached = { at: now, value: fallback }
    return fallback
  }
  try {
    const { stdout } = await execFileAsync(
      'powershell.exe',
      [
        '-NoProfile',
        '-NonInteractive',
        '-Command',
        'Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory,TotalVirtualMemorySize,FreeVirtualMemory | ConvertTo-Json -Compress',
      ],
      { windowsHide: true, timeout: 4000, maxBuffer: 64 * 1024 },
    )
    const parsed = parseWindowsCimMemory(stdout)
    const value: SystemMemorySnapshot = {
      totalPhysicalMb: parsed.totalPhysicalMb ?? fallback.totalPhysicalMb,
      freePhysicalMb: parsed.freePhysicalMb ?? fallback.freePhysicalMb,
      ...(parsed.commitLimitMb !== undefined ? { commitLimitMb: parsed.commitLimitMb } : {}),
      ...(parsed.commitFreeMb !== undefined ? { commitFreeMb: parsed.commitFreeMb } : {}),
    }
    cached = { at: now, value }
    return value
  } catch {
    cached = { at: now, value: fallback }
    return fallback
  }
}

export function clearSystemMemoryCache(): void {
  cached = undefined
}

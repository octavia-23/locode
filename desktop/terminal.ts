import { execFile } from 'node:child_process'
import { access, stat } from 'node:fs/promises'
import { constants as fsConstants } from 'node:fs'
import { isAbsolute, join, resolve } from 'node:path'
import type { IPty } from 'node-pty'

export type ShellProfileId =
  | 'powershell'
  | 'pwsh'
  | 'cmd'
  | 'git-bash'
  | 'wsl'
  | 'bash'
  | 'zsh'
  | 'sh'

export type ShellProfile = {
  id: ShellProfileId
  label: string
  command: string
  args: string[]
  available: boolean
  isDefault?: boolean
}

export type TerminalSessionInfo = {
  session: string
  cwd: string
  shell: ShellProfileId
  shellLabel: string
  label: string
  pid: number
  createdAt: number
  lastActivityAt: number
}

export type ListeningPort = {
  port: number
  address: string
  pid: number
  processName?: string
  protocol: 'tcp'
  isLikelyDevServer: boolean
  url: string
}

type Command = {
  op: string
  cwd?: string
  session?: string
  data?: string
  rows?: number
  cols?: number
  shell?: ShellProfileId | string
  label?: string
}

type SessionEntry = {
  pty: IPty
  info: TerminalSessionInfo
}

type PendingStart = {
  cwd?: string
  cancelled: boolean
}

const MAX_SESSIONS_TOTAL = 16
const MAX_SESSIONS_PER_PROJECT = 8
const COMMON_DEV_PORTS = new Set([
  1420, 3000, 3001, 3002, 3333, 4000, 4173, 4200, 4321, 5000, 5001, 5173, 5174, 5500, 6006, 8000,
  8008, 8080, 8081, 8443, 8787, 8888, 9000, 9229,
])

const sessions = new Map<string, SessionEntry>()
const pendingStarts = new Map<string, PendingStart>()
let shutdownEpoch = 0
let cachedProfiles: { at: number; platform: NodeJS.Platform; profiles: ShellProfile[] } | undefined

const clampSize = (n: number | undefined, fallback: number) =>
  Math.min(1000, Math.max(2, Math.floor(n || 0) || fallback))

function normalizeCwdKey(cwd: string): string {
  const r = resolve(cwd)
  return process.platform === 'win32' ? r.toLowerCase() : r
}

async function isExecutable(filePath: string): Promise<boolean> {
  try {
    await access(filePath, process.platform === 'win32' ? fsConstants.F_OK : fsConstants.X_OK)
    const info = await stat(filePath)
    return info.isFile()
  } catch {
    return false
  }
}

async function findFirstExisting(candidates: string[]): Promise<string | undefined> {
  for (const candidate of candidates) {
    if (!candidate) continue
    if (await isExecutable(candidate)) return candidate
  }
  return undefined
}

function buildSanitizedEnv(): Record<string, string> {
  const env: Record<string, string> = {}
  for (const [key, value] of Object.entries(process.env)) {
    if (
      value &&
      !/(API_?KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|PRIVATE_KEY|^NODE_OPTIONS$)/i.test(key)
    ) {
      env[key] = value
    }
  }
  return env
}

/**
 * Auto-detects available shell profiles on the host platform without invoking a shell.
 */
export async function detectShellProfiles(
  options: { platform?: NodeJS.Platform; forceRefresh?: boolean } = {},
): Promise<ShellProfile[]> {
  const platform = options.platform ?? process.platform
  if (
    !options.forceRefresh &&
    cachedProfiles &&
    cachedProfiles.platform === platform &&
    Date.now() - cachedProfiles.at < 30_000
  ) {
    return cachedProfiles.profiles
  }

  const profiles: ShellProfile[] = []

  if (platform === 'win32') {
    const sysRoot = process.env.SystemRoot || 'C:\\Windows'
    const programFiles = process.env.ProgramFiles || 'C:\\Program Files'
    const programFilesX86 = process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)'
    const localAppData = process.env.LOCALAPPDATA || ''

    const ps5 = join(sysRoot, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
    const ps5Avail = await isExecutable(ps5)
    profiles.push({
      id: 'powershell',
      label: 'PowerShell',
      command: ps5,
      args: ['-NoLogo', '-NoProfile'],
      available: ps5Avail,
    })

    const pwsh = await findFirstExisting([
      join(programFiles, 'PowerShell', '7', 'pwsh.exe'),
      join(programFiles, 'PowerShell', '7-preview', 'pwsh.exe'),
      localAppData ? join(localAppData, 'Microsoft', 'WindowsApps', 'pwsh.exe') : '',
    ])
    profiles.push({
      id: 'pwsh',
      label: 'PowerShell 7',
      command: pwsh ?? 'pwsh.exe',
      args: ['-NoLogo', '-NoProfile'],
      available: !!pwsh,
    })

    const cmd = process.env.ComSpec || join(sysRoot, 'System32', 'cmd.exe')
    const cmdAvail = await isExecutable(cmd)
    profiles.push({
      id: 'cmd',
      label: 'Command Prompt',
      command: cmd,
      args: [],
      available: cmdAvail,
    })

    const gitBash = await findFirstExisting([
      join(programFiles, 'Git', 'bin', 'bash.exe'),
      join(programFiles, 'Git', 'usr', 'bin', 'bash.exe'),
      join(programFilesX86, 'Git', 'bin', 'bash.exe'),
      localAppData ? join(localAppData, 'Programs', 'Git', 'bin', 'bash.exe') : '',
    ])
    profiles.push({
      id: 'git-bash',
      label: 'Git Bash',
      command: gitBash ?? 'bash.exe',
      args: ['--login', '-i'],
      available: !!gitBash,
    })

    const wsl = await findFirstExisting([join(sysRoot, 'System32', 'wsl.exe')])
    profiles.push({
      id: 'wsl',
      label: 'WSL',
      command: wsl ?? 'wsl.exe',
      args: [],
      available: !!wsl,
    })

    // Mark preferred default
    const defaultProfile =
      profiles.find((p) => p.id === 'powershell' && p.available) ||
      profiles.find((p) => p.id === 'pwsh' && p.available) ||
      profiles.find((p) => p.available)
    if (defaultProfile) defaultProfile.isDefault = true
  } else {
    const zsh = await findFirstExisting(['/bin/zsh', '/usr/bin/zsh', '/usr/local/bin/zsh'])
    const bash = await findFirstExisting(['/bin/bash', '/usr/bin/bash', '/usr/local/bin/bash'])
    const sh = await findFirstExisting(['/bin/sh', '/usr/bin/sh'])
    const userShell = process.env.SHELL || ''

    profiles.push({
      id: 'zsh',
      label: 'Zsh',
      command: zsh ?? '/bin/zsh',
      args: ['-l'],
      available: !!zsh,
      isDefault: !!zsh && userShell.endsWith('zsh'),
    })
    profiles.push({
      id: 'bash',
      label: 'Bash',
      command: bash ?? '/bin/bash',
      args: ['-l'],
      available: !!bash,
      isDefault: !!bash && (!profiles.some((p) => p.isDefault) || userShell.endsWith('bash')),
    })
    profiles.push({
      id: 'sh',
      label: 'Shell',
      command: sh ?? '/bin/sh',
      args: [],
      available: !!sh,
      isDefault: !profiles.some((p) => p.isDefault) && !!sh,
    })
  }

  cachedProfiles = { at: Date.now(), platform, profiles }
  return profiles
}

export async function resolveShellProfile(
  profileId?: string,
  options: { strict?: boolean } = {},
): Promise<ShellProfile> {
  const profiles = await detectShellProfiles()
  if (profileId) {
    const match = profiles.find((p) => p.id === profileId)
    if (match && match.available) return match
    if (options.strict) {
      throw Error(`Shell profile "${profileId}" is not available on this machine.`)
    }
  }
  const fallback = profiles.find((p) => p.isDefault && p.available) || profiles.find((p) => p.available)
  if (!fallback) throw Error('No supported shell was found on this machine.')
  return fallback
}

export function listTerminalSessions(cwd?: string): TerminalSessionInfo[] {
  const key = cwd ? normalizeCwdKey(cwd) : undefined
  const list: TerminalSessionInfo[] = []
  for (const entry of sessions.values()) {
    if (key && normalizeCwdKey(entry.info.cwd) !== key) continue
    list.push({ ...entry.info })
  }
  return list.sort((a, b) => a.createdAt - b.createdAt)
}

export function killTerminalSession(sessionId: string): boolean {
  const pending = pendingStarts.get(sessionId)
  if (pending) pending.cancelled = true
  const entry = sessions.get(sessionId)
  if (!entry) return !!pending
  sessions.delete(sessionId)
  try {
    entry.pty.kill()
  } catch {
    // Already exited
  }
  return true
}

export function killProjectTerminals(cwd: string): number {
  const key = normalizeCwdKey(cwd)
  let killed = 0
  for (const pending of pendingStarts.values()) {
    if (pending.cwd && normalizeCwdKey(pending.cwd) === key) {
      pending.cancelled = true
      killed++
    }
  }
  for (const [id, entry] of sessions.entries()) {
    if (normalizeCwdKey(entry.info.cwd) === key) {
      sessions.delete(id)
      try {
        entry.pty.kill()
      } catch {
        // Already exited
      }
      killed++
    }
  }
  return killed
}

export function closeTerminals() {
  shutdownEpoch++
  for (const pending of pendingStarts.values()) {
    pending.cancelled = true
  }
  pendingStarts.clear()
  for (const entry of sessions.values()) {
    try {
      entry.pty.kill()
    } catch {
      // Already exited
    }
  }
  sessions.clear()
}

export async function terminal(command: Command, send: (type: string, data: object) => void) {
  const { op, data, rows, cols } = command
  const session = typeof command.session === 'string' ? command.session : ''
  const cwd = typeof command.cwd === 'string' ? command.cwd : ''

  if (op === 'profiles') {
    return detectShellProfiles({ forceRefresh: command.data === 'refresh' })
  }
  if (op === 'list') {
    return listTerminalSessions(cwd || undefined)
  }
  if (op === 'killProject') {
    if (!cwd || !isAbsolute(cwd)) throw Error('Open a project first.')
    return { killed: killProjectTerminals(cwd) }
  }
  if (op === 'killAll') {
    const count = sessions.size + pendingStarts.size
    closeTerminals()
    return { killed: count }
  }
  if (op === 'ports') {
    return detectListeningPorts({ cwd: cwd || undefined })
  }

  if (op === 'close') {
    if (!session) return
    killTerminalSession(session)
    return
  }

  const existing = session ? sessions.get(session) : undefined
  if (op === 'start') {
    if (!session || session.length > 128) throw Error('Terminal session ID is required.')
    if (existing || pendingStarts.has(session)) throw Error('Terminal session already exists.')
    if (sessions.size + pendingStarts.size >= MAX_SESSIONS_TOTAL) {
      throw Error('Close an existing terminal first.')
    }
    if (!isAbsolute(cwd)) {
      throw Error('Open a project first.')
    }

    const token: PendingStart = { cwd, cancelled: false }
    const myEpoch = shutdownEpoch
    pendingStarts.set(session, token)
    try {
      const infoStat = await stat(cwd)
      if (!infoStat.isDirectory()) throw Error('Open a project first.')
      if (token.cancelled || shutdownEpoch !== myEpoch) return

      const projectCount = listTerminalSessions(cwd).length
      if (projectCount >= MAX_SESSIONS_PER_PROJECT) {
        throw Error(`Too many terminals open for this project (max ${MAX_SESSIONS_PER_PROJECT}).`)
      }

      const profile = await resolveShellProfile(command.shell ? String(command.shell) : undefined)
      if (token.cancelled || shutdownEpoch !== myEpoch) return

      const { spawn } = await import('node-pty')
      if (token.cancelled || shutdownEpoch !== myEpoch) return

      const env = buildSanitizedEnv()
      const proc = spawn(profile.command, profile.args, {
        cwd,
        env,
        cols: clampSize(cols, 80),
        rows: clampSize(rows, 24),
        name: 'xterm-256color',
      })

      if (token.cancelled || shutdownEpoch !== myEpoch) {
        try {
          proc.kill()
        } catch {
          // Already exited
        }
        return
      }

      const now = Date.now()
      const label =
        (typeof command.label === 'string' && command.label.trim()) ||
        `${profile.label} ${projectCount + 1}`
      const info: TerminalSessionInfo = {
        session,
        cwd,
        shell: profile.id,
        shellLabel: profile.label,
        label,
        pid: proc.pid,
        createdAt: now,
        lastActivityAt: now,
      }
      sessions.set(session, { pty: proc, info })

      proc.onData((text) => {
        const current = sessions.get(session)
        if (current) current.info.lastActivityAt = Date.now()
        send('terminal', { session, text })
      })
      proc.onExit(({ exitCode }) => {
        sessions.delete(session)
        send('terminal', { session, exitCode })
      })
      return proc.pid
    } finally {
      pendingStarts.delete(session)
    }
  }

  if (!existing) return
  if (op === 'resize') {
    existing.pty.resize(clampSize(cols, 80), clampSize(rows, 24))
    return
  }
  if (op === 'write' && typeof data === 'string') {
    existing.info.lastActivityAt = Date.now()
    existing.pty.write(data)
  }
}

// --- Safe listening dev-server port detection (no shell interpolation) ---

function isLikelyDevPort(port: number, processName?: string): boolean {
  if (COMMON_DEV_PORTS.has(port)) return true
  if (processName && /^(node|deno|bun|python|python3|vite|next|nuxt|uvicorn|ruby|go|cargo|java)(\.exe)?$/i.test(processName)) {
    return port >= 1024 && port <= 65535
  }
  return false
}

function formatPortUrl(address: string, port: number): string {
  const host =
    address === '0.0.0.0' || address === '[::]' || address === '::' || address === '*'
      ? 'localhost'
      : address.includes(':') && !address.startsWith('[')
        ? `[${address}]`
        : address
  return `http://${host}:${port}`
}

export function parseWindowsNetstat(output: string): { address: string; port: number; pid: number }[] {
  const seen = new Set<string>()
  const results: { address: string; port: number; pid: number }[] = []
  for (const rawLine of output.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line.startsWith('TCP')) continue
    const parts = line.split(/\s+/)
    if (parts.length < 5) continue
    const localAddr = parts[1]
    const state = parts[3]
    const pid = Number(parts[4])
    if (state !== 'LISTENING' || !Number.isInteger(pid) || pid <= 0) continue
    const colonIdx = localAddr.lastIndexOf(':')
    if (colonIdx === -1) continue
    const address = localAddr.slice(0, colonIdx)
    const port = Number(localAddr.slice(colonIdx + 1))
    if (!Number.isInteger(port) || port <= 0 || port > 65535) continue
    const key = `${address}:${port}:${pid}`
    if (seen.has(key)) continue
    seen.add(key)
    results.push({ address, port, pid })
  }
  return results
}

export function parseTasklistCsv(output: string): Map<number, string> {
  const map = new Map<number, string>()
  for (const rawLine of output.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line.startsWith('"')) continue
    const cols = line.split('","').map((c) => c.replace(/^"|"$/g, ''))
    const name = cols[0]
    const pid = Number(cols[1])
    if (name && Number.isInteger(pid) && pid > 0) {
      map.set(pid, name)
    }
  }
  return map
}

export function parseLsofOutput(output: string): { address: string; port: number; pid: number; processName?: string }[] {
  const results: { address: string; port: number; pid: number; processName?: string }[] = []
  const seen = new Set<string>()
  const lines = output.split(/\r?\n/)
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i].trim()
    if (!line) continue
    const parts = line.split(/\s+/)
    if (parts.length < 9) continue
    const processName = parts[0]
    const pid = Number(parts[1])
    const nameCol = parts[8]
    const colonIdx = nameCol.lastIndexOf(':')
    if (colonIdx === -1 || !Number.isInteger(pid) || pid <= 0) continue
    const address = nameCol.slice(0, colonIdx)
    const port = Number(nameCol.slice(colonIdx + 1))
    if (!Number.isInteger(port) || port <= 0 || port > 65535) continue
    const key = `${address}:${port}:${pid}`
    if (seen.has(key)) continue
    seen.add(key)
    results.push({ address, port, pid, processName })
  }
  return results
}

function runExecFile(command: string, args: string[], timeoutMs: number): Promise<string> {
  return new Promise((resolvePromise, rejectPromise) => {
    execFile(
      command,
      args,
      { windowsHide: true, timeout: timeoutMs, maxBuffer: 4 * 1024 * 1024, encoding: 'utf8' },
      (err, stdout) => {
        if (err) rejectPromise(err)
        else resolvePromise(stdout ?? '')
      },
    )
  })
}

export async function detectListeningPorts(
  options: { cwd?: string; pids?: number[]; timeoutMs?: number } = {},
): Promise<ListeningPort[]> {
  const timeoutMs = options.timeoutMs ?? 5000
  const pidFilter = options.pids && options.pids.length > 0 ? new Set(options.pids) : undefined

  const ports: ListeningPort[] = []

  if (process.platform === 'win32') {
    let rawNetstat = ''
    try {
      rawNetstat = await runExecFile('netstat.exe', ['-ano', '-p', 'TCP'], timeoutMs)
    } catch {
      return []
    }
    const entries = parseWindowsNetstat(rawNetstat)
    let procNames = new Map<number, string>()
    if (entries.length > 0) {
      try {
        const rawTasks = await runExecFile('tasklist.exe', ['/FO', 'CSV', '/NH'], timeoutMs)
        procNames = parseTasklistCsv(rawTasks)
      } catch {
        // Process names are optional metadata
      }
    }
    for (const e of entries) {
      if (pidFilter && !pidFilter.has(e.pid)) continue
      const processName = procNames.get(e.pid)
      ports.push({
        port: e.port,
        address: e.address,
        pid: e.pid,
        ...(processName ? { processName } : {}),
        protocol: 'tcp',
        isLikelyDevServer: isLikelyDevPort(e.port, processName),
        url: formatPortUrl(e.address, e.port),
      })
    }
  } else {
    try {
      const raw = await runExecFile('lsof', ['-iTCP', '-sTCP:LISTEN', '-n', '-P'], timeoutMs)
      for (const e of parseLsofOutput(raw)) {
        if (pidFilter && !pidFilter.has(e.pid)) continue
        ports.push({
          port: e.port,
          address: e.address,
          pid: e.pid,
          ...(e.processName ? { processName: e.processName } : {}),
          protocol: 'tcp',
          isLikelyDevServer: isLikelyDevPort(e.port, e.processName),
          url: formatPortUrl(e.address, e.port),
        })
      }
    } catch {
      return []
    }
  }

  return ports.sort(
    (a, b) => Number(b.isLikelyDevServer) - Number(a.isLikelyDevServer) || a.port - b.port,
  )
}

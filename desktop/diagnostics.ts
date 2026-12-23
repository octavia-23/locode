import { arch, cpus, freemem, homedir, platform, release, totalmem } from 'node:os'
import { posix } from 'node:path'
import type { MemoryEstimate, OptimizationMode } from './catalog.js'
import { summarizeByModel, type InferenceMetric, type ModelMetricSummary } from './metrics.js'

export type DiagnosticHardware = {
  cpu?: string
  threads?: number
  ramMb?: number
  availableRamMb?: number
  gpu?: string
  vramMb?: number
  freeVramMb?: number
  isUnifiedMemory?: boolean
  fingerprint?: string
}

export type DiagnosticActiveModel = {
  name?: string
  path?: string
  backend?: string
  context?: number
  kvCache?: string
  nGpuLayers?: number
  batchSize?: number
  ubatchSize?: number
  threads?: number
  flashAttn?: boolean
  optimizationMode?: OptimizationMode
  vision?: boolean
  restoredFromLastGood?: boolean
  recoveryAttempts?: number
  memoryEstimate?: MemoryEstimate
}

export type DiagnosticInput = {
  appVersion?: string
  hardware?: DiagnosticHardware
  activeModel?: DiagnosticActiveModel
  metrics?: InferenceMetric[]
  logs?: string[]
  extraNotes?: string
  maxLogLines?: number
}

export type DiagnosticReport = {
  generatedAt: string
  redactionApplied: true
  appVersion: string
  system: {
    platform: string
    release: string
    arch: string
    nodeVersion: string
    cpuModel: string
    cpuThreads: number
    totalRamMb: number
    freeRamMb: number
  }
  hardware: DiagnosticHardware
  activeModel?: Omit<DiagnosticActiveModel, 'path'> & { fileName?: string }
  metricsSummary: ModelMetricSummary[]
  envSummary: Record<string, string>
  logs: string[]
  notes?: string
}

const SECRET_PATTERNS: ReadonlyArray<{ re: RegExp; replacement: string }> = [
  { re: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g, replacement: '[REDACTED_PRIVATE_KEY]' },
  { re: /\b(Authorization\s*:\s*Bearer\s+)[^\s'",;]+/gi, replacement: '$1[REDACTED]' },
  { re: /\b(Bearer\s+)[A-Za-z0-9._~+/=-]{16,}/gi, replacement: '$1[REDACTED]' },
  { re: /\b(sk-ant-[A-Za-z0-9_-]{12,}|sk-or-v1-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{16,})\b/g, replacement: '[REDACTED_KEY]' },
  { re: /\b(hf_[A-Za-z0-9]{16,}|nvapi-[A-Za-z0-9_-]{16,}|glpat-[A-Za-z0-9_-]{16,}|npm_[A-Za-z0-9]{16,}|pypi-[A-Za-z0-9_-]{16,})\b/g, replacement: '[REDACTED_TOKEN]' },
  { re: /\b(gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,})\b/g, replacement: '[REDACTED_GITHUB_TOKEN]' },
  { re: /\b(AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})\b/g, replacement: '[REDACTED_CLOUD_KEY]' },
  { re: /(["']?(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|authorization)["']?\s*[:=]\s*["']?)([^\s"',;}\]]+)/gi, replacement: '$1[REDACTED]' },
]

const SENSITIVE_KEY_RE = /^(api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|authorization|cookie|credential)$/i

const SAFE_ENV_KEYS = ['NODE_ENV', 'TERM', 'LANG', 'PROCESSOR_ARCHITECTURE', 'OS'] as const

const MAX_LOG_LINES_DEFAULT = 200
const MAX_LINE_CHARS = 400

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

export function extractFileName(filePath: string): string {
  return posix.basename(filePath.replace(/\\/g, '/'))
}

export function sanitizeDiagnosticPath(raw: string, home = homedir()): string {
  let out = raw
  if (home && home.length > 2) {
    const homePosix = home.replace(/\\/g, '/')
    const homeWin = home.replace(/\//g, '\\')
    out = out.replace(new RegExp(escapeRegExp(homePosix), 'gi'), '~')
    out = out.replace(new RegExp(escapeRegExp(homeWin), 'gi'), '~')
  }
  out = out.replace(/([A-Za-z]:\\Users\\)[^\\/\s'"]+/gi, '$1<user>')
  out = out.replace(/(\/(?:Users|home)\/)[^/\s'"]+/g, '$1<user>')
  return out
}

export function redactDiagnosticText(raw: string, home = homedir()): string {
  let out = String(raw)
  for (const { re, replacement } of SECRET_PATTERNS) {
    out = out.replace(re, replacement)
  }
  out = sanitizeDiagnosticPath(out, home)
  return out
}

export function redactDiagnosticObject<T>(value: T, depth = 0, home = homedir()): T {
  if (depth > 8 || value === null || value === undefined) return value
  if (typeof value === 'string') return redactDiagnosticText(value, home) as T
  if (typeof value !== 'object') return value
  if (Array.isArray(value)) {
    return value.map((item) => redactDiagnosticObject(item, depth + 1, home)) as T
  }
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (SENSITIVE_KEY_RE.test(k)) {
      out[k] = '[REDACTED]'
    } else {
      out[k] = redactDiagnosticObject(v, depth + 1, home)
    }
  }
  return out as T
}

function safeEnvSummary(): Record<string, string> {
  const out: Record<string, string> = {}
  for (const key of SAFE_ENV_KEYS) {
    const val = process.env[key]
    if (val) out[key] = redactDiagnosticText(val)
  }
  return out
}

export function buildDiagnosticReport(input: DiagnosticInput = {}): DiagnosticReport {
  const cpuList = cpus()
  const maxLogLines = Math.max(0, input.maxLogLines ?? MAX_LOG_LINES_DEFAULT)
  const rawLogs = input.logs ?? []
  const tailLogs = maxLogLines > 0 ? rawLogs.slice(-maxLogLines) : []
  const sanitizedLogs = tailLogs.map((line) =>
    redactDiagnosticText(line).slice(0, MAX_LINE_CHARS),
  )

  const activeModel = input.activeModel
    ? {
        name: input.activeModel.name ? redactDiagnosticText(input.activeModel.name) : undefined,
        fileName: input.activeModel.path ? extractFileName(input.activeModel.path) : undefined,
        backend: input.activeModel.backend,
        context: input.activeModel.context,
        kvCache: input.activeModel.kvCache,
        nGpuLayers: input.activeModel.nGpuLayers,
        batchSize: input.activeModel.batchSize,
        ubatchSize: input.activeModel.ubatchSize,
        threads: input.activeModel.threads,
        flashAttn: input.activeModel.flashAttn,
        optimizationMode: input.activeModel.optimizationMode,
        vision: input.activeModel.vision,
        restoredFromLastGood: input.activeModel.restoredFromLastGood,
        recoveryAttempts: input.activeModel.recoveryAttempts,
        memoryEstimate: input.activeModel.memoryEstimate
          ? redactDiagnosticObject(input.activeModel.memoryEstimate)
          : undefined,
      }
    : undefined

  return {
    generatedAt: new Date().toISOString(),
    redactionApplied: true,
    appVersion: input.appVersion ?? 'unknown',
    system: {
      platform: platform(),
      release: release(),
      arch: arch(),
      nodeVersion: process.version,
      cpuModel: (cpuList[0]?.model ?? 'unknown').trim(),
      cpuThreads: cpuList.length,
      totalRamMb: Math.round(totalmem() / 1048576),
      freeRamMb: Math.round(freemem() / 1048576),
    },
    hardware: redactDiagnosticObject(input.hardware ?? {}),
    activeModel,
    metricsSummary: input.metrics ? summarizeByModel(input.metrics) : [],
    envSummary: safeEnvSummary(),
    logs: sanitizedLogs,
    notes: input.extraNotes ? redactDiagnosticText(input.extraNotes).slice(0, 2000) : undefined,
  }
}

export function formatDiagnosticMarkdown(report: DiagnosticReport): string {
  const lines: string[] = [
    '## Locode Diagnostic Report',
    '',
    `- **Generated**: ${report.generatedAt}`,
    `- **Version**: ${report.appVersion}`,
    `- **OS**: ${report.system.platform} ${report.system.release} (${report.system.arch})`,
    `- **Node**: ${report.system.nodeVersion}`,
    `- **CPU**: ${report.system.cpuModel} (${report.system.cpuThreads} threads)`,
    `- **RAM**: ${report.system.freeRamMb} / ${report.system.totalRamMb} MiB free`,
  ]
  if (report.hardware.gpu) {
    lines.push(
      `- **GPU**: ${report.hardware.gpu}${report.hardware.vramMb ? ` (${report.hardware.freeVramMb ?? '?'} / ${report.hardware.vramMb} MiB free)` : ''}`,
    )
  }
  if (report.hardware.fingerprint) {
    lines.push(`- **Hardware fingerprint**: \`${report.hardware.fingerprint}\``)
  }
  if (report.activeModel) {
    const m = report.activeModel
    lines.push('', '### Active Model', '')
    lines.push(`- **Model**: ${m.name ?? m.fileName ?? 'unknown'}`)
    lines.push(`- **Backend**: ${m.backend ?? 'unknown'} · **Layers**: ${m.nGpuLayers ?? 'auto'} · **Mode**: ${m.optimizationMode ?? 'balanced'}`)
    lines.push(`- **Context**: ${m.context ?? 'unknown'} · **KV**: ${m.kvCache ?? 'f16'} · **Flash Attn**: ${m.flashAttn ?? 'auto'}`)
    if (m.batchSize || m.ubatchSize) {
      lines.push(`- **Batch**: ${m.batchSize ?? '-'} / ubatch ${m.ubatchSize ?? '-'}`)
    }
    if (m.memoryEstimate) {
      lines.push(`- **Memory Estimate**: risk=${m.memoryEstimate.risk}, total=${Math.round(m.memoryEstimate.totalRequiredMb)} MiB, GPU=${Math.round(m.memoryEstimate.gpuRequiredMb)} MiB`)
    }
  }
  if (report.metricsSummary.length > 0) {
    lines.push('', '### Recent Performance', '', '| Model | Runs | Gen tok/s (med) | Prompt tok/s (med) | TTFT ms (med) |', '|---|---:|---:|---:|---:|')
    for (const s of report.metricsSummary) {
      lines.push(
        `| ${s.modelName} | ${s.runs} | ${s.genTps?.median ?? '-'} | ${s.promptTps?.median ?? '-'} | ${s.ttftMs?.median ?? '-'} |`,
      )
    }
  }
  if (report.notes) {
    lines.push('', '### Notes', '', report.notes)
  }
  if (report.logs.length > 0) {
    lines.push('', '### Redacted Logs', '', '```text', ...report.logs, '```')
  }
  return lines.join('\n')
}

export function exportDiagnosticBundle(input: DiagnosticInput = {}): {
  report: DiagnosticReport
  json: string
  markdown: string
} {
  const report = buildDiagnosticReport(input)
  return {
    report,
    json: JSON.stringify(report, null, 2),
    markdown: formatDiagnosticMarkdown(report),
  }
}

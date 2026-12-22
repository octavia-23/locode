import { randomUUID } from 'node:crypto'
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { OptimizationMode } from './catalog.js'

export type InferenceMetricInput = {
  modelId: string
  modelName: string
  quant?: string
  optimizationMode?: OptimizationMode
  contextSize: number
  gpuLayers?: number
  kvCache?: string
  backend?: string
  ttftMs?: number
  promptTps?: number
  genTps?: number
  loadMs?: number
  peakRamMb?: number
  peakVramMb?: number
  contextUtilization?: number
  cacheHitRate?: number
  tokensGenerated?: number
  promptTokens?: number
  hardwareFingerprint?: string
  timestamp?: number
}

export type InferenceMetric = InferenceMetricInput & {
  id: string
  timestamp: number
}

export type MetricFilter = {
  modelId?: string
  optimizationMode?: OptimizationMode
  backend?: string
  hardwareFingerprint?: string
  sinceMs?: number
  untilMs?: number
  limit?: number
}

export type StatSummary = {
  count: number
  mean: number
  median: number
  p95: number
  min: number
  max: number
}

export type MetricAggregate = {
  runs: number
  ttftMs?: StatSummary
  promptTps?: StatSummary
  genTps?: StatSummary
  loadMs?: StatSummary
  peakRamMb?: StatSummary
  peakVramMb?: StatSummary
  contextUtilization?: StatSummary
  cacheHitRate?: StatSummary
}

export type ModelMetricSummary = MetricAggregate & {
  modelId: string
  modelName: string
  lastTimestamp: number
}

export type MetricComparison = {
  labelA: string
  labelB: string
  a: MetricAggregate
  b: MetricAggregate
  genTpsDeltaPct?: number
  promptTpsDeltaPct?: number
  ttftDeltaMs?: number
  loadMsDeltaMs?: number
  peakVramDeltaMb?: number
  summary: string
}

export const DEFAULT_MAX_METRICS = 500
const METRICS_SCHEMA_VERSION = 1

type StoredMetricsFile = {
  schema: number
  entries: InferenceMetric[]
}

function metricsFilePath(dataDir: string): string {
  return join(dataDir, 'metrics', 'history.json')
}

function cleanNumber(value: unknown, min = 0, max = Number.MAX_SAFE_INTEGER): number | undefined {
  if (typeof value !== 'number' || !Number.isFinite(value)) return undefined
  if (value < min || value > max) return undefined
  return Math.round(value * 100) / 100
}

function normalizeEntry(input: InferenceMetricInput): InferenceMetric {
  return {
    id: randomUUID(),
    timestamp:
      typeof input.timestamp === 'number' && Number.isFinite(input.timestamp) && input.timestamp > 0
        ? Math.floor(input.timestamp)
        : Date.now(),
    modelId: String(input.modelId || 'unknown').slice(0, 128),
    modelName: String(input.modelName || input.modelId || 'Unknown').slice(0, 160),
    quant: input.quant ? String(input.quant).slice(0, 64) : undefined,
    optimizationMode: input.optimizationMode,
    contextSize: Math.max(0, Math.floor(input.contextSize || 0)),
    gpuLayers: cleanNumber(input.gpuLayers, 0, 10000),
    kvCache: input.kvCache ? String(input.kvCache).slice(0, 32) : undefined,
    backend: input.backend ? String(input.backend).slice(0, 64) : undefined,
    ttftMs: cleanNumber(input.ttftMs),
    promptTps: cleanNumber(input.promptTps),
    genTps: cleanNumber(input.genTps),
    loadMs: cleanNumber(input.loadMs),
    peakRamMb: cleanNumber(input.peakRamMb),
    peakVramMb: cleanNumber(input.peakVramMb),
    contextUtilization: cleanNumber(input.contextUtilization, 0, 1),
    cacheHitRate: cleanNumber(input.cacheHitRate, 0, 1),
    tokensGenerated: cleanNumber(input.tokensGenerated),
    promptTokens: cleanNumber(input.promptTokens),
    hardwareFingerprint: input.hardwareFingerprint ? String(input.hardwareFingerprint).slice(0, 64) : undefined,
  }
}

async function readStored(dataDir: string): Promise<InferenceMetric[]> {
  const file = metricsFilePath(dataDir)
  const parsed = await readFile(file, 'utf8')
    .then((text) => JSON.parse(text) as Partial<StoredMetricsFile>)
    .catch(() => undefined)
  if (!parsed || parsed.schema !== METRICS_SCHEMA_VERSION || !Array.isArray(parsed.entries)) {
    return []
  }
  return parsed.entries.filter(
    (e): e is InferenceMetric =>
      Boolean(e) && typeof e.id === 'string' && typeof e.timestamp === 'number' && typeof e.modelId === 'string',
  )
}

async function writeStoredAtomic(dataDir: string, entries: InferenceMetric[]): Promise<void> {
  const dir = join(dataDir, 'metrics')
  await mkdir(dir, { recursive: true })
  const file = metricsFilePath(dataDir)
  const tmp = `${file}.${process.pid}.${Date.now()}.tmp`
  const payload: StoredMetricsFile = { schema: METRICS_SCHEMA_VERSION, entries }
  await writeFile(tmp, JSON.stringify(payload, null, 2), 'utf8')
  await rename(tmp, file)
}

export async function recordMetric(
  dataDir: string,
  input: InferenceMetricInput,
  maxEntries = DEFAULT_MAX_METRICS,
): Promise<InferenceMetric> {
  const cap = Math.max(1, Math.floor(maxEntries))
  const entry = normalizeEntry(input)
  const existing = await readStored(dataDir)
  existing.push(entry)
  // Enforce bounded retention (keep newest `cap` entries).
  const trimmed = existing.length > cap ? existing.slice(existing.length - cap) : existing
  await writeStoredAtomic(dataDir, trimmed)
  return entry
}

export function filterMetrics(entries: InferenceMetric[], filter: MetricFilter = {}): InferenceMetric[] {
  const filtered = entries.filter((e) => {
    if (filter.modelId && e.modelId !== filter.modelId) return false
    if (filter.optimizationMode && e.optimizationMode !== filter.optimizationMode) return false
    if (filter.backend && e.backend !== filter.backend) return false
    if (filter.hardwareFingerprint && e.hardwareFingerprint !== filter.hardwareFingerprint) return false
    if (filter.sinceMs !== undefined && e.timestamp < filter.sinceMs) return false
    if (filter.untilMs !== undefined && e.timestamp > filter.untilMs) return false
    return true
  })
  filtered.sort((a, b) => b.timestamp - a.timestamp)
  if (filter.limit !== undefined && filter.limit > 0) {
    return filtered.slice(0, filter.limit)
  }
  return filtered
}

export async function queryMetrics(dataDir: string, filter?: MetricFilter): Promise<InferenceMetric[]> {
  const entries = await readStored(dataDir)
  return filterMetrics(entries, filter)
}

export async function clearMetrics(dataDir: string): Promise<void> {
  await rm(metricsFilePath(dataDir), { force: true }).catch(() => {})
}

export function computePercentiles(values: number[]): StatSummary | undefined {
  const valid = values.filter((n) => Number.isFinite(n)).sort((a, b) => a - b)
  if (valid.length === 0) return undefined
  const sum = valid.reduce((acc, n) => acc + n, 0)
  const mid = Math.floor(valid.length / 2)
  const median = valid.length % 2 === 0 ? (valid[mid - 1] + valid[mid]) / 2 : valid[mid]
  const p95Idx = Math.min(valid.length - 1, Math.ceil(valid.length * 0.95) - 1)
  const round = (n: number) => Math.round(n * 100) / 100
  return {
    count: valid.length,
    mean: round(sum / valid.length),
    median: round(median),
    p95: round(valid[p95Idx]),
    min: round(valid[0]),
    max: round(valid[valid.length - 1]),
  }
}

export function aggregateMetricStats(entries: InferenceMetric[]): MetricAggregate {
  const pick = (fn: (e: InferenceMetric) => number | undefined) =>
    entries.map(fn).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  return {
    runs: entries.length,
    ttftMs: computePercentiles(pick((e) => e.ttftMs)),
    promptTps: computePercentiles(pick((e) => e.promptTps)),
    genTps: computePercentiles(pick((e) => e.genTps)),
    loadMs: computePercentiles(pick((e) => e.loadMs)),
    peakRamMb: computePercentiles(pick((e) => e.peakRamMb)),
    peakVramMb: computePercentiles(pick((e) => e.peakVramMb)),
    contextUtilization: computePercentiles(pick((e) => e.contextUtilization)),
    cacheHitRate: computePercentiles(pick((e) => e.cacheHitRate)),
  }
}

export function summarizeByModel(entries: InferenceMetric[]): ModelMetricSummary[] {
  const groups = new Map<string, InferenceMetric[]>()
  for (const e of entries) {
    const list = groups.get(e.modelId) ?? []
    list.push(e)
    groups.set(e.modelId, list)
  }
  const summaries: ModelMetricSummary[] = []
  for (const [modelId, list] of groups.entries()) {
    const newest = list.reduce((a, b) => (a.timestamp >= b.timestamp ? a : b))
    summaries.push({
      modelId,
      modelName: newest.modelName,
      lastTimestamp: newest.timestamp,
      ...aggregateMetricStats(list),
    })
  }
  return summaries.sort((a, b) => b.lastTimestamp - a.lastTimestamp)
}

function deltaPct(base?: number, next?: number): number | undefined {
  if (base === undefined || next === undefined || base === 0) return undefined
  return Math.round(((next - base) / base) * 1000) / 10
}

function deltaAbs(base?: number, next?: number): number | undefined {
  if (base === undefined || next === undefined) return undefined
  return Math.round((next - base) * 100) / 100
}

export function compareConfigs(
  entries: InferenceMetric[],
  labelA: string,
  filterA: MetricFilter,
  labelB: string,
  filterB: MetricFilter,
): MetricComparison {
  const a = aggregateMetricStats(filterMetrics(entries, filterA))
  const b = aggregateMetricStats(filterMetrics(entries, filterB))
  const genTpsDeltaPct = deltaPct(a.genTps?.median, b.genTps?.median)
  const promptTpsDeltaPct = deltaPct(a.promptTps?.median, b.promptTps?.median)
  const ttftDeltaMs = deltaAbs(a.ttftMs?.median, b.ttftMs?.median)
  const loadMsDeltaMs = deltaAbs(a.loadMs?.median, b.loadMs?.median)
  const peakVramDeltaMb = deltaAbs(a.peakVramMb?.median, b.peakVramMb?.median)

  const parts: string[] = []
  if (genTpsDeltaPct !== undefined) {
    parts.push(`${labelB} decode ${genTpsDeltaPct >= 0 ? '+' : ''}${genTpsDeltaPct}% vs ${labelA}`)
  }
  if (ttftDeltaMs !== undefined) {
    parts.push(`TTFT ${ttftDeltaMs >= 0 ? '+' : ''}${ttftDeltaMs} ms`)
  }
  if (peakVramDeltaMb !== undefined) {
    parts.push(`VRAM ${peakVramDeltaMb >= 0 ? '+' : ''}${peakVramDeltaMb} MiB`)
  }
  return {
    labelA,
    labelB,
    a,
    b,
    genTpsDeltaPct,
    promptTpsDeltaPct,
    ttftDeltaMs,
    loadMsDeltaMs,
    peakVramDeltaMb,
    summary: parts.length > 0 ? parts.join(' · ') : 'Insufficient overlapping metrics to compare.',
  }
}

function escapeCsvCell(value: unknown): string {
  const raw = value === undefined || value === null ? '' : String(value)
  // Guard against spreadsheet formula injection when opened in Excel/Sheets.
  const neutralized = /^[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw
  if (/[",\n\r]/.test(neutralized)) {
    return `"${neutralized.replace(/"/g, '""')}"`
  }
  return neutralized
}

export async function exportMetrics(
  dataDir: string,
  format: 'json' | 'csv' = 'json',
  filter?: MetricFilter,
): Promise<string> {
  const entries = await queryMetrics(dataDir, filter)
  if (format === 'json') {
    return JSON.stringify({ schema: METRICS_SCHEMA_VERSION, count: entries.length, entries }, null, 2)
  }
  const cols: Array<keyof InferenceMetric> = [
    'timestamp',
    'modelId',
    'modelName',
    'quant',
    'optimizationMode',
    'contextSize',
    'gpuLayers',
    'kvCache',
    'backend',
    'ttftMs',
    'promptTps',
    'genTps',
    'loadMs',
    'peakRamMb',
    'peakVramMb',
    'contextUtilization',
    'cacheHitRate',
    'promptTokens',
    'tokensGenerated',
    'hardwareFingerprint',
  ]
  const lines = [cols.join(',')]
  for (const e of entries) {
    lines.push(cols.map((c) => escapeCsvCell(e[c])).join(','))
  }
  return lines.join('\n')
}

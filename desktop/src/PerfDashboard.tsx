import { useMemo, useState } from 'react'
import {
  AlertTriangle,
  Download,
  Gauge,
  Trash2,
} from 'lucide-react'

export type OptimizationModeId = 'performance' | 'balanced' | 'low-memory' | 'battery-saver'

export type PerfMemoryEstimate = {
  streamedTableMb?: number
  weightsMb: number
  mmprojMb?: number
  kvCacheMb: number
  computeBufferMb: number
  osHeadroomMb?: number
  totalMb?: number
  availableMb?: number
  recommendedGpuLayers?: number
  isMoe?: boolean
  estimatedAttentionMb?: number
  estimatedExpertMb?: number
  recommendedCpuMoeLayers?: number
  strategy?: 'full-gpu' | 'moe-hybrid' | 'partial-gpu' | 'cpu-only'
  explanation?: string
  risk: 'comfortable' | 'tight' | 'high' | 'oom'
  warnings?: string[]
}

export type PerfMetricRun = {
  id?: string
  modelId: string
  modelName?: string
  quant?: string
  optimizationMode?: OptimizationModeId | string
  contextSize?: number
  gpuLayers?: number
  kvCache?: string
  ttftMs?: number
  promptTps?: number
  genTps?: number
  loadMs?: number
  peakRamMb?: number
  peakVramMb?: number
  contextUtilization?: number
  cacheHitRate?: number
  timestamp: number
  hardwareFingerprint?: string
}

export type PerfModelSummary = {
  key?: string
  modelId: string
  modelName?: string
  quant?: string
  optimizationMode?: string
  contextSize?: number
  gpuLayers?: number
  kvCache?: string
  runs: number
  medianGenTps?: number
  meanGenTps?: number
  p95GenTps?: number
  medianPromptTps?: number
}

export type PerfDashboardProps = {
  mode?: OptimizationModeId
  onSelectMode?: (mode: OptimizationModeId) => void
  memoryEstimate?: PerfMemoryEstimate | null
  latestRun?: PerfMetricRun | null
  history?: PerfMetricRun[]
  summaries?: PerfModelSummary[]
  busy?: boolean
  onExportDiagnostics?: () => void | Promise<void>
  onClearMetrics?: () => void | Promise<void>
}

const MODES: { id: OptimizationModeId; label: string; desc: string }[] = [
  {
    id: 'performance',
    label: 'Performance',
    desc: 'Max GPU offload, larger batches, and higher throughput.',
  },
  {
    id: 'balanced',
    label: 'Balanced',
    desc: 'Steady speed and context headroom for daily coding.',
  },
  {
    id: 'low-memory',
    label: 'Low Memory',
    desc: 'Smaller batches, quantized KV cache, and conservative context.',
  },
  {
    id: 'battery-saver',
    label: 'Battery Saver',
    desc: 'Fewer CPU threads and lighter compute bursts on laptops.',
  },
]

const RISK_LABELS: Record<PerfMemoryEstimate['risk'], string> = {
  comfortable: 'Comfortable',
  tight: 'Tight fit',
  high: 'High pressure',
  oom: 'Likely OOM',
}

function strategyLabel(est: PerfMemoryEstimate): string | undefined {
  if (!est.strategy) return undefined
  if (est.strategy === 'moe-hybrid') {
    return est.recommendedCpuMoeLayers && est.recommendedCpuMoeLayers > 0
      ? `MoE hybrid (${est.recommendedCpuMoeLayers} expert layers in RAM)`
      : 'MoE hybrid'
  }
  if (est.strategy === 'full-gpu') return 'Full GPU'
  if (est.strategy === 'partial-gpu') return 'Partial GPU'
  return 'CPU only'
}

function fmtMb(mb?: number) {
  if (mb === undefined || !Number.isFinite(mb)) return '—'
  if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`
  return `${Math.round(mb)} MB`
}

function fmtMs(ms?: number) {
  if (ms === undefined || !Number.isFinite(ms)) return '—'
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`
  return `${Math.round(ms)}ms`
}

function fmtTps(val?: number) {
  if (val === undefined || !Number.isFinite(val)) return '—'
  return `${val.toFixed(1)}`
}

function fmtPct(val?: number) {
  if (val === undefined || !Number.isFinite(val)) return '—'
  const scaled = val > 1 ? val : val * 100
  return `${Math.round(Math.max(0, Math.min(100, scaled)))}%`
}

function percentile(sorted: number[], p: number) {
  if (!sorted.length) return undefined
  const idx = (sorted.length - 1) * p
  const lo = Math.floor(idx)
  const hi = Math.ceil(idx)
  if (lo === hi) return sorted[lo]
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo)
}

function aggregateRuns(runs: PerfMetricRun[]): PerfModelSummary[] {
  const buckets = new Map<string, PerfMetricRun[]>()
  for (const r of runs) {
    const key = [
      r.modelId,
      r.quant || '',
      r.optimizationMode || '',
      r.contextSize || '',
      r.kvCache || '',
      r.gpuLayers ?? '',
    ].join('|')
    const list = buckets.get(key) || []
    list.push(r)
    buckets.set(key, list)
  }
  const out: PerfModelSummary[] = []
  for (const [key, list] of buckets.entries()) {
    const first = list[list.length - 1]
    const gens = list
      .map((r) => r.genTps)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
      .sort((a, b) => a - b)
    const prompts = list
      .map((r) => r.promptTps)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
      .sort((a, b) => a - b)
    out.push({
      key,
      modelId: first.modelId,
      modelName: first.modelName,
      quant: first.quant,
      optimizationMode: first.optimizationMode,
      contextSize: first.contextSize,
      gpuLayers: first.gpuLayers,
      kvCache: first.kvCache,
      runs: list.length,
      medianGenTps: percentile(gens, 0.5),
      meanGenTps: gens.length ? gens.reduce((a, b) => a + b, 0) / gens.length : undefined,
      p95GenTps: percentile(gens, 0.95),
      medianPromptTps: percentile(prompts, 0.5),
    })
  }
  return out.sort((a, b) => (b.medianGenTps || 0) - (a.medianGenTps || 0))
}

function TrendChart({ runs }: { runs: PerfMetricRun[] }) {
  const points = useMemo(
    () =>
      runs
        .slice(-30)
        .filter((r) => r.genTps !== undefined || r.promptTps !== undefined),
    [runs],
  )

  if (!points.length) {
    return (
      <div className="perfChartEmpty">
        Run a prompt or benchmark to plot generation and prompt speed trends.
      </div>
    )
  }

  const width = 520
  const height = 148
  const padL = 38
  const padR = 12
  const padT = 12
  const padB = 22
  const plotW = width - padL - padR
  const plotH = height - padT - padB

  const maxVal = Math.max(
    10,
    ...points.map((p) => Math.max(p.genTps || 0, p.promptTps || 0)),
  )
  const niceMax = Math.ceil(maxVal / 10) * 10
  const xFor = (i: number) =>
    points.length === 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW
  const yFor = (val: number) => padT + plotH - (Math.max(0, val) / niceMax) * plotH

  const pathFor = (getter: (p: PerfMetricRun) => number | undefined) => {
    const segs: string[] = []
    let open = false
    points.forEach((p, i) => {
      const v = getter(p)
      if (v === undefined || !Number.isFinite(v)) {
        open = false
        return
      }
      segs.push(`${open ? 'L' : 'M'}${xFor(i).toFixed(1)},${yFor(v).toFixed(1)}`)
      open = true
    })
    return segs.join(' ')
  }

  const genPath = pathFor((p) => p.genTps)
  const promptPath = pathFor((p) => p.promptTps)
  const yTicks = [0, niceMax / 2, niceMax]

  return (
    <div className="perfChartWrap">
      <div className="perfLegend">
        <span>
          <i className="gen" />
          Generation (tok/s)
        </span>
        <span>
          <i className="prompt" />
          Prompt (tok/s)
        </span>
        <small>{points.length} runs</small>
      </div>
      <svg
        className="perfChart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Generation and prompt tokens per second trend"
      >
        {yTicks.map((t) => {
          const y = yFor(t)
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} className="perfGridLine" />
              <text x={padL - 6} y={y + 3.5} textAnchor="end" className="perfAxisText">
                {Math.round(t)}
              </text>
            </g>
          )
        })}

        {promptPath && <path d={promptPath} className="perfLinePrompt" fill="none" />}
        {genPath && <path d={genPath} className="perfLineGen" fill="none" />}

        {points.map((p, i) => {
          const x = xFor(i)
          const date = new Date(p.timestamp).toLocaleString()
          return (
            <g key={p.id || `${p.timestamp}-${i}`}>
              {p.promptTps !== undefined && (
                <circle cx={x} cy={yFor(p.promptTps)} r="2.6" className="perfDotPrompt">
                  <title>{`${p.modelName || p.modelId} · Prompt ${p.promptTps.toFixed(1)} tok/s · ${date}`}</title>
                </circle>
              )}
              {p.genTps !== undefined && (
                <circle cx={x} cy={yFor(p.genTps)} r="2.8" className="perfDotGen">
                  <title>{`${p.modelName || p.modelId} · Gen ${p.genTps.toFixed(1)} tok/s · ${date}`}</title>
                </circle>
              )}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export default function PerfDashboard({
  mode = 'balanced',
  onSelectMode,
  memoryEstimate,
  latestRun,
  history = [],
  summaries,
  busy = false,
  onExportDiagnostics,
  onClearMetrics,
}: PerfDashboardProps) {
  const [confirmClear, setConfirmClear] = useState(false)

  const sortedHistory = useMemo(
    () => [...history].sort((a, b) => (a.timestamp ?? 0) - (b.timestamp ?? 0)),
    [history],
  )
  const currentRun = latestRun ?? (sortedHistory.length ? sortedHistory[sortedHistory.length - 1] : null)
  const tableRows = useMemo(
    () => (summaries?.length ? summaries : aggregateRuns(sortedHistory)),
    [summaries, sortedHistory],
  )

  const memTotal = memoryEstimate
    ? memoryEstimate.availableMb ||
      Math.max(
        1,
        (memoryEstimate.totalMb ??
          memoryEstimate.weightsMb +
            (memoryEstimate.mmprojMb || 0) +
            memoryEstimate.kvCacheMb +
            memoryEstimate.computeBufferMb +
            (memoryEstimate.osHeadroomMb || 0)),
      )
    : 1
  const memSeg = (val?: number) => `${Math.max(0, Math.min(100, ((val || 0) / memTotal) * 100))}%`

  async function handleClear() {
    if (!onClearMetrics) return
    if (!confirmClear) {
      setConfirmClear(true)
      return
    }
    setConfirmClear(false)
    await onClearMetrics()
  }

  return (
    <div className="perfDash">
      <div className="perfHead">
        <div className="perfTitle">
          <Gauge />
          <strong>Performance &amp; Optimization</strong>
        </div>
        <div className="perfHeadActions">
          {onExportDiagnostics && (
            <button
              type="button"
              disabled={busy}
              onClick={() => void onExportDiagnostics()}
            >
              <Download />
              <span>Export diagnostics</span>
            </button>
          )}
          {onClearMetrics && history.length > 0 && (
            <>
              {confirmClear && (
                <button type="button" onClick={() => setConfirmClear(false)}>
                  Cancel
                </button>
              )}
              <button
                type="button"
                className={confirmClear ? 'perfDanger' : ''}
                disabled={busy}
                onClick={() => void handleClear()}
              >
                <Trash2 />
                <span>{confirmClear ? 'Confirm clear' : 'Clear history'}</span>
              </button>
            </>
          )}
        </div>
      </div>

      {/* Optimization mode selector */}
      <section className="perfCard">
        <div className="perfSectionHead">Optimization mode</div>
        <div className="perfModes" role="radiogroup" aria-label="Optimization mode">
          {MODES.map((m) => {
            const active = m.id === mode
            return (
              <button
                key={m.id}
                type="button"
                role="radio"
                aria-checked={active}
                disabled={!onSelectMode || busy}
                className={'perfMode' + (active ? ' active' : '')}
                onClick={() => onSelectMode?.(m.id)}
              >
                <strong>{m.label}</strong>
                <small>{m.desc}</small>
              </button>
            )
          })}
        </div>
      </section>

      {/* Pre-load memory estimate */}
      {memoryEstimate && (
        <section className="perfCard">
          <div className="perfSectionHead">
            <span>
              Pre-load memory estimate
              {strategyLabel(memoryEstimate) ? ` · ${strategyLabel(memoryEstimate)}` : ''}
            </span>
            <em className={'perfRisk ' + memoryEstimate.risk}>
              {RISK_LABELS[memoryEstimate.risk]}
            </em>
          </div>
          <div className="perfMemBar" aria-hidden="true">
            <i className="memWeights" style={{ width: memSeg(memoryEstimate.weightsMb) }} />
            <i className="memMmproj" style={{ width: memSeg(memoryEstimate.mmprojMb) }} />
            <i className="memKv" style={{ width: memSeg(memoryEstimate.kvCacheMb) }} />
            <i className="memCompute" style={{ width: memSeg(memoryEstimate.computeBufferMb) }} />
            <i className="memOs" style={{ width: memSeg(memoryEstimate.osHeadroomMb) }} />
          </div>
          <div className="perfMemLegend">
            <span>
              <em className="memWeights" />
              Weights {fmtMb(memoryEstimate.weightsMb)}
            </span>
            {memoryEstimate.streamedTableMb ? (
              <span title="Read from disk on demand. Cached pages may still use RAM.">N-gram table · {fmtMb(memoryEstimate.streamedTableMb)} on disk</span>
            ) : null}
            {memoryEstimate.mmprojMb ? (
              <span>
                <em className="memMmproj" />
                Vision {fmtMb(memoryEstimate.mmprojMb)}
              </span>
            ) : null}
            <span>
              <em className="memKv" />
              KV cache {fmtMb(memoryEstimate.kvCacheMb)}
            </span>
            <span>
              <em className="memCompute" />
              Compute {fmtMb(memoryEstimate.computeBufferMb)}
            </span>
            {memoryEstimate.osHeadroomMb ? (
              <span>
                <em className="memOs" />
                OS headroom {fmtMb(memoryEstimate.osHeadroomMb)}
              </span>
            ) : null}
            {memoryEstimate.isMoe &&
              (memoryEstimate.estimatedAttentionMb !== undefined ||
                memoryEstimate.estimatedExpertMb !== undefined) && (
                <span>
                  Attention {fmtMb(memoryEstimate.estimatedAttentionMb)} · Experts{' '}
                  {fmtMb(memoryEstimate.estimatedExpertMb)}
                </span>
              )}
            {memoryEstimate.recommendedGpuLayers !== undefined && (
              <span className="perfGpuRec">
                Recommended GPU layers: <b>{memoryEstimate.recommendedGpuLayers}</b>
              </span>
            )}
          </div>
          {memoryEstimate.explanation && (
            <div className="perfRunModel" style={{ marginTop: 6 }}>
              {memoryEstimate.explanation}
            </div>
          )}
          {memoryEstimate.warnings && memoryEstimate.warnings.length > 0 && (
            <div className="perfWarnings">
              {memoryEstimate.warnings.map((w, i) => (
                <div key={i} className="perfWarnRow">
                  <AlertTriangle />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Latest run KPI row */}
      <section className="perfCard">
        <div className="perfSectionHead">
          <span>Latest run</span>
          {currentRun && (
            <small className="perfRunModel">
              {currentRun.modelName || currentRun.modelId}
              {currentRun.quant ? ` · ${currentRun.quant}` : ''}
            </small>
          )}
        </div>
        <div className="perfKpis">
          <div className="perfKpi">
            <span>TTFT</span>
            <strong>{fmtMs(currentRun?.ttftMs)}</strong>
          </div>
          <div className="perfKpi">
            <span>Prompt</span>
            <strong>
              {fmtTps(currentRun?.promptTps)}
              {currentRun?.promptTps !== undefined && <small> tok/s</small>}
            </strong>
          </div>
          <div className="perfKpi">
            <span>Generation</span>
            <strong>
              {fmtTps(currentRun?.genTps)}
              {currentRun?.genTps !== undefined && <small> tok/s</small>}
            </strong>
          </div>
          <div className="perfKpi">
            <span>Load time</span>
            <strong>{fmtMs(currentRun?.loadMs)}</strong>
          </div>
          <div className="perfKpi">
            <span>Peak RAM</span>
            <strong>{fmtMb(currentRun?.peakRamMb)}</strong>
          </div>
          <div className="perfKpi">
            <span>Peak VRAM</span>
            <strong>{fmtMb(currentRun?.peakVramMb)}</strong>
          </div>
          <div className="perfKpi">
            <span>Context used</span>
            <strong>{fmtPct(currentRun?.contextUtilization)}</strong>
          </div>
          <div className="perfKpi">
            <span>Cache hit</span>
            <strong>{fmtPct(currentRun?.cacheHitRate)}</strong>
          </div>
        </div>
      </section>

      {/* Historical trend chart */}
      <section className="perfCard">
        <div className="perfSectionHead">Speed history</div>
        <TrendChart runs={sortedHistory} />
      </section>

      {/* Comparison table */}
      {tableRows.length > 0 && (
        <section className="perfCard">
          <div className="perfSectionHead">Model &amp; config comparison</div>
          <div className="perfTableWrap">
            <table className="perfTable">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Mode</th>
                  <th>Ctx</th>
                  <th>KV</th>
                  <th>GPU</th>
                  <th>Runs</th>
                  <th>Med gen</th>
                  <th>Mean</th>
                  <th>P95</th>
                  <th>Prompt</th>
                </tr>
              </thead>
              <tbody>
                {tableRows.map((row) => (
                  <tr key={row.key || `${row.modelId}-${row.optimizationMode}-${row.contextSize}`}>
                    <td className="perfModelCell" title={row.modelId}>
                      <span>{row.modelName || row.modelId}</span>
                      {row.quant && <small>{row.quant}</small>}
                    </td>
                    <td>{row.optimizationMode || '—'}</td>
                    <td className="num">
                      {row.contextSize ? `${Math.round(row.contextSize / 1024)}k` : '—'}
                    </td>
                    <td>{row.kvCache || '—'}</td>
                    <td className="num">{row.gpuLayers ?? '—'}</td>
                    <td className="num">{row.runs}</td>
                    <td className="num strong">{fmtTps(row.medianGenTps)}</td>
                    <td className="num">{fmtTps(row.meanGenTps)}</td>
                    <td className="num">{fmtTps(row.p95GenTps)}</td>
                    <td className="num">{fmtTps(row.medianPromptTps)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}

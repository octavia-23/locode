import { useCallback, useEffect, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { Cpu, MemoryStick, Monitor } from 'lucide-react'
import { diagnosticsApi, inferenceApi, metricsApi } from './bridge'
import PerfDashboard, {
  type OptimizationModeId,
  type PerfMemoryEstimate,
  type PerfMetricRun,
  type PerfModelSummary,
} from './PerfDashboard'
import './hardware.css'

type GpuInfo = {
  name: string
  used_bytes: number
  budget_bytes: number
  dedicated_bytes: number
  shared: boolean
}
type ProcInfo = {
  pid: number
  name: string
  memory_bytes: number
  vram_bytes: number
  cpu_percent: number
}
type SystemSnapshot = {
  cpu_percent: number
  cpu_cores: number
  ram_used_bytes: number
  ram_total_bytes: number
  gpus: GpuInfo[]
  processes: ProcInfo[]
  locode_memory_bytes: number
  locode_vram_bytes: number
}

export type HardwareProps = {
  optimizationMode?: OptimizationModeId
  onOptimizationModeChange?: (mode: OptimizationModeId) => void
}

const formatBytes = (bytes: number) => {
  const gb = bytes / 1073741824
  if (gb >= 1) return gb.toFixed(1) + ' GB'
  return Math.max(1, Math.round(bytes / 1048576)) + ' MB'
}
const pct = (used: number, total: number) =>
  total > 0 ? Math.min(100, Math.max(0, (used / total) * 100)) : 0
const PROC_LABELS: Record<string, string> = {
  msedgewebview2: 'WebView2',
}
const displayProcName = (name: string) => {
  const key = name.trim().toLowerCase().replace(/\.exe$/, '')
  return PROC_LABELS[key] ?? name
}

export function Hardware({ optimizationMode, onOptimizationModeChange }: HardwareProps = {}) {
  const [tab, setTab] = useState<'live' | 'perf'>('live')
  const [snap, setSnap] = useState<SystemSnapshot>()
  const [error, setError] = useState('')

  const [history, setHistory] = useState<PerfMetricRun[]>([])
  const [summaries, setSummaries] = useState<PerfModelSummary[]>([])
  const [memoryEstimate, setMemoryEstimate] = useState<PerfMemoryEstimate | null>(null)
  const [localMode, setLocalMode] = useState<OptimizationModeId>(optimizationMode || 'balanced')
  const [perfBusy, setPerfBusy] = useState(false)
  const [perfNotice, setPerfNotice] = useState('')

  const activeMode = optimizationMode ?? localMode

  useEffect(() => {
    if (optimizationMode) setLocalMode(optimizationMode)
  }, [optimizationMode])

  useEffect(() => {
    if (tab !== 'live') return
    if (!isTauri()) {
      setError('Hardware stats are available in the desktop app.')
      return
    }
    let alive = true
    const poll = () => {
      invoke<SystemSnapshot>('hardware_stats')
        .then((next) => {
          if (alive) {
            setSnap(next)
            setError('')
          }
        })
        .catch((err) => {
          if (alive) setError(String(err))
        })
    }
    poll()
    const timer = window.setInterval(poll, 1500)
    return () => {
      alive = false
      window.clearInterval(timer)
    }
  }, [tab])

  const loadPerf = useCallback(async () => {
    if (!isTauri()) return
    try {
      const [rawHistory, rawSummaries, active] = await Promise.all([
        metricsApi.query().catch(() => []),
        metricsApi.summary().catch(() => []),
        inferenceApi.active().catch(() => null),
      ])
      if (Array.isArray(rawHistory)) {
        setHistory(rawHistory as PerfMetricRun[])
      }
      if (Array.isArray(rawSummaries)) {
        setSummaries(
          rawSummaries.map((s: any) => ({
            key: s.key || `${s.modelId}-${s.optimizationMode}-${s.contextSize}`,
            modelId: String(s.modelId || ''),
            modelName: s.modelName,
            quant: s.quant,
            optimizationMode: s.optimizationMode,
            contextSize: s.contextSize,
            gpuLayers: s.gpuLayers,
            kvCache: s.kvCache,
            runs: Number(s.count ?? s.runs ?? 0),
            medianGenTps: s.genTps?.median ?? s.medianGenTps,
            meanGenTps: s.genTps?.mean ?? s.meanGenTps,
            p95GenTps: s.genTps?.p95 ?? s.p95GenTps,
            medianPromptTps: s.promptTps?.median ?? s.medianPromptTps,
          })),
        )
      }
      if (active?.memoryEstimate) {
        setMemoryEstimate(active.memoryEstimate as PerfMemoryEstimate)
      } else {
        setMemoryEstimate(null)
      }
      if (!optimizationMode && active?.optimizationMode) {
        setLocalMode(active.optimizationMode as OptimizationModeId)
      }
    } catch {
      // Leave graceful empty dashboard state
    }
  }, [optimizationMode])

  useEffect(() => {
    if (tab === 'perf') void loadPerf()
  }, [tab, loadPerf])

  async function handleExportDiagnostics() {
    setPerfBusy(true)
    setPerfNotice('')
    try {
      const bundle = await diagnosticsApi.export({
        notes: `Exported from Hardware dialog (${activeMode} mode)`,
      })
      const blob = new Blob([bundle.json], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `locode-diagnostics-${new Date().toISOString().slice(0, 10)}.json`
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
      setPerfNotice('Redacted diagnostic report exported.')
    } catch (err) {
      setPerfNotice(err instanceof Error ? err.message : String(err))
    } finally {
      setPerfBusy(false)
    }
  }

  async function handleClearMetrics() {
    setPerfBusy(true)
    setPerfNotice('')
    try {
      await metricsApi.clear()
      setHistory([])
      setSummaries([])
      setPerfNotice('Performance history cleared.')
    } catch (err) {
      setPerfNotice(err instanceof Error ? err.message : String(err))
    } finally {
      setPerfBusy(false)
    }
  }

  function handleSelectMode(next: OptimizationModeId) {
    setLocalMode(next)
    onOptimizationModeChange?.(next)
  }

  const ramPct = snap ? pct(snap.ram_used_bytes, snap.ram_total_bytes) : 0

  return (
    <div className="hwPanel">
      <div className="hwTabs" role="tablist" aria-label="Hardware views">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'live'}
          className={tab === 'live' ? 'active' : ''}
          onClick={() => setTab('live')}
        >
          Live resources
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'perf'}
          className={tab === 'perf' ? 'active' : ''}
          onClick={() => setTab('perf')}
        >
          Performance
        </button>
      </div>

      {tab === 'live' ? (
        error ? (
          <p className="hwError">{error}</p>
        ) : !snap ? (
          <p className="hwNote">Reading hardware metrics…</p>
        ) : (
          <>
            <div className="hwCard">
              <div className="hwRow">
                <Cpu />
                <span>CPU</span>
                <small>{snap.cpu_cores} threads</small>
                <b>{snap.cpu_percent.toFixed(1)}%</b>
              </div>
              <div className="hwBar">
                <div style={{ width: snap.cpu_percent.toFixed(1) + '%' }} />
              </div>
            </div>

            <div className="hwCard">
              <div className="hwRow">
                <MemoryStick />
                <span>Memory</span>
                <small>
                  {formatBytes(snap.ram_used_bytes)} / {formatBytes(snap.ram_total_bytes)}
                </small>
                <b>{Math.round(ramPct)}%</b>
              </div>
              <div className="hwBar">
                <div style={{ width: ramPct.toFixed(1) + '%' }} />
              </div>
            </div>

            {snap.gpus.map((gpu) => {
              const denom = gpu.budget_bytes || gpu.dedicated_bytes
              const gpuPct = pct(gpu.used_bytes, denom)
              return (
                <div className="hwCard" key={gpu.name}>
                  <div className="hwRow">
                    <Monitor />
                    <span title={gpu.name}>{gpu.name}</span>
                    <small>
                      {gpu.shared
                        ? 'Shared memory'
                        : formatBytes(gpu.used_bytes) + ' / ' + formatBytes(denom)}
                    </small>
                    {!gpu.shared && <b>{Math.round(gpuPct)}%</b>}
                  </div>
                  {!gpu.shared && (
                    <div className="hwBar gpu">
                      <div style={{ width: gpuPct.toFixed(1) + '%' }} />
                    </div>
                  )}
                </div>
              )
            })}

            <div className="hwProcsHeader">
              <span>Processes</span>
              <b>
                {formatBytes(snap.locode_memory_bytes)} RAM
                {snap.locode_vram_bytes > 0
                  ? ' · ' + formatBytes(snap.locode_vram_bytes) + ' VRAM'
                  : ''}
              </b>
            </div>
            <div className="hwProcs">
              {snap.processes.map((proc) => (
                <div className="hwProc" key={proc.pid}>
                  <span title={proc.name}>{displayProcName(proc.name)}</span>
                  <small>PID {proc.pid}</small>
                  <small>{proc.cpu_percent.toFixed(1)}%</small>
                  <small>{proc.vram_bytes > 0 ? formatBytes(proc.vram_bytes) + ' VRAM' : '—'}</small>
                  <b>{formatBytes(proc.memory_bytes)}</b>
                </div>
              ))}
            </div>
            <p className="hwNote">Updates every 1.5s while open.</p>
          </>
        )
      ) : (
        <div className="hwPerfWrap">
          {perfNotice && (
            <p className="hwNote" role="status">
              {perfNotice}
            </p>
          )}
          <PerfDashboard
            mode={activeMode}
            onSelectMode={handleSelectMode}
            memoryEstimate={memoryEstimate}
            history={history}
            summaries={summaries}
            busy={perfBusy}
            onExportDiagnostics={() => void handleExportDiagnostics()}
            onClearMetrics={() => void handleClearMetrics()}
          />
        </div>
      )}
    </div>
  )
}

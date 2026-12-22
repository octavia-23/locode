import { useEffect, useState } from 'react'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { Cpu, MemoryStick, Monitor } from 'lucide-react'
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

export function Hardware() {
  const [snap, setSnap] = useState<SystemSnapshot>()
  const [error, setError] = useState('')

  useEffect(() => {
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
  }, [])

  if (error) return <p className="hwError">{error}</p>
  if (!snap) return <p className="hwNote">Reading hardware metrics…</p>

  const ramPct = pct(snap.ram_used_bytes, snap.ram_total_bytes)

  return (
    <div className="hwPanel">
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
          {snap.locode_vram_bytes > 0 ? ' · ' + formatBytes(snap.locode_vram_bytes) + ' VRAM' : ''}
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
    </div>
  )
}

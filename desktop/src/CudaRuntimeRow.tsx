import { useCallback, useEffect, useState } from 'react'
import { inferenceApi } from './bridge'

type CudaStatus = Awaited<ReturnType<typeof inferenceApi.cudaRuntimeStatus>>

function formatMb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB'
  const mb = bytes / (1024 * 1024)
  return mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${Math.round(mb)} MB`
}

function samePath(a?: string, b?: string): boolean {
  if (!a || !b) return false
  return a.replace(/\\/g, '/').toLowerCase() === b.replace(/\\/g, '/').toLowerCase()
}

export function CudaRuntimeRow({
  activeServerPath,
  onUseServerPath,
  onClearServerPath,
}: {
  activeServerPath?: string
  onUseServerPath: (serverPath: string) => void
  onClearServerPath: () => void
}) {
  const [status, setStatus] = useState<CudaStatus | null>(null)
  const [busy, setBusy] = useState<'install' | 'remove' | null>(null)
  const [error, setError] = useState('')

  const refresh = useCallback(async () => {
    try {
      const next = await inferenceApi.cudaRuntimeStatus()
      setStatus(next)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  if (!status || !status.supported) return null

  const isSelected = samePath(activeServerPath, status.serverPath)

  const handleInstall = async () => {
    setError('')
    setBusy('install')
    try {
      const next = await inferenceApi.installCudaRuntime()
      setStatus(next)
      if (next.installed && next.serverPath) {
        onUseServerPath(next.serverPath)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      await refresh()
    } finally {
      setBusy(null)
    }
  }

  const handleRemove = async () => {
    setError('')
    setBusy('remove')
    try {
      const next = await inferenceApi.removeCudaRuntime()
      setStatus(next)
      if (isSelected) onClearServerPath()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      await refresh()
    } finally {
      setBusy(null)
    }
  }

  const label = status.installed
    ? `CUDA ${status.cudaVersion} (${status.version}) · ${formatMb(status.installedBytes)}${isSelected ? ' · active' : ''}`
    : `CUDA ${status.cudaVersion} (${status.version}) · ${status.nvidiaDetected ? 'NVIDIA detected' : 'optional'} · ~${formatMb(status.downloadBytes)}`

  return (
    <div style={{ marginTop: 8 }}>
      <div className="engineBinary">
        <span title={status.installDir}>{label}</span>
        {status.installed ? (
          <>
            {!isSelected && status.serverPath && (
              <button
                type="button"
                disabled={busy !== null}
                onClick={() => status.serverPath && onUseServerPath(status.serverPath)}
              >
                Use CUDA
              </button>
            )}
            <button type="button" disabled={busy !== null} onClick={() => void handleRemove()}>
              {busy === 'remove' ? 'Removing…' : 'Remove'}
            </button>
          </>
        ) : (
          <button type="button" disabled={busy !== null} onClick={() => void handleInstall()}>
            {busy === 'install' ? 'Installing…' : 'Install CUDA'}
          </button>
        )}
      </div>
      {busy === 'install' && (
        <div className="choiceHint" style={{ marginTop: 4 }}>
          Downloading and verifying SHA-256 digests…
        </div>
      )}
      {error && (
        <div className="choiceHint" style={{ marginTop: 4, color: 'var(--danger, #c64545)' }}>
          {error}
        </div>
      )}
    </div>
  )
}

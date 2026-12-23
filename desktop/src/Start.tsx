import {
  ArrowRight,
  Check,
  Cpu,
  Download,
  FolderOpen,
  HardDrive,
  Play,
  ShieldCheck,
  X,
} from 'lucide-react'
import type { LibraryData, LocalState } from './Library'
import Landscape from './Landscape'

const demos = [
  {
    id: 'cart',
    title: 'Pocket Cart',
    tag: 'JavaScript',
    text: 'Fix a checkout total',
    art: 'M3 5h4v2H3zM6 7h2v4H6zM8 9h15v2H8zM9 11h2v5H9zM14 11h2v5h-2zM20 11h2v5h-2zM10 16h11v2H10zM10 20h3v3h-3zM18 20h3v3h-3z',
  },
  {
    id: 'theme',
    title: 'Daybreak',
    tag: 'CSS',
    text: 'Refresh a color palette',
    art: 'M12 2h2v4h-2zM4 6h3v3H4zM19 6h3v3h-3zM2 13h4v2H2zM20 13h4v2h-4zM8 12h2v-2h6v2h2v5H8zM3 18h20v2H3zM7 22h12v2H7z',
  },
  {
    id: 'labels',
    title: 'Trail Notes',
    tag: 'Python',
    text: 'Clean up trail names',
    art: 'M2 20h2v-4h2v-4h2V8h2V4h2v4h2v4h2v3h2v-4h2v4h2v4h2v3H2zM8 15h2v-2h2v2h2v-3h-2v-2h-2v2H8z',
  },
]
type Props = {
  dark: boolean
  library?: LibraryData
  local: LocalState
  connected: boolean
  model: string
  configured: boolean
  creating: boolean
  open: () => void
  models: () => void
  skip: () => void
  demo: (id: string) => void
  command: (request: { type: string; modelId?: string; quantId?: string; path?: string }) => void
}
export function Start({
  dark,
  library,
  local,
  connected,
  model,
  configured,
  creating,
  open,
  models,
  skip,
  demo,
  command,
}: Props) {
  const hw = library?.hardware
  const rec = library?.models.find((m) => m.id === hw?.recommended)
  const quant =
    rec?.quants?.find((q) => q.id === rec.recommendedQuant) || rec?.quants?.find((q) => q.installed)
  const installed = quant?.installed ?? rec?.installed
  const percent = local.total ? Math.floor(((local.bytes || 0) * 100) / local.total) : undefined
  const loading = local.loading
  const ready = connected && configured && !loading
  return (
    <section className="start">
      <Landscape dark={dark} />
      <h1>{ready ? 'Make your first edit' : 'Welcome to Locode'}</h1>
      <p>
        {ready
          ? 'Try a guided task in a fresh folder, or open your own project.'
          : loading
            ? 'Getting your model ready. You can open a project while you wait.'
            : 'Choose a model to start coding on your computer.'}
      </p>
      <div className={'setupStrip' + (ready ? ' loaded' : '')}>
        <div className="setupBadge">{ready ? <Check /> : <Cpu />}</div>
        <div className="setupInfo">
          <strong>
            {loading
              ? local.text
              : ready
                ? model
                : rec?.name || (connected ? 'Checking hardware…' : 'Connecting…')}
          </strong>
          <small>
            {loading
              ? percent !== undefined
                ? percent + '% downloaded'
                : 'Preparing local inference'
              : ready
                ? 'Ready to use'
                : quant?.fit==='heavy' ? 'Memory may be insufficient. Close other apps before loading.' : hw
                  ? 'Recommended for ' +
                    (hw.ram / 1024).toFixed(0) +
                    ' GB RAM' +
                    (hw.vram ? ' · ' + (hw.vram / 1024).toFixed(0) + ' GB VRAM' : ' · ' + hw.gpu)
                  : 'Detecting memory and graphics'}
          </small>
          {loading && <progress max={100} value={percent} />}
        </div>
        {loading ? (
          <button onClick={() => command({ type: 'cancelLoad' })}>
            <X />
            Cancel
          </button>
        ) : ready ? (
          <button onClick={models}>Change model</button>
        ) : (
          rec && (
            <button
              className="primary"
              disabled={!connected}
              onClick={() => command({ type: 'load', modelId: rec.id, quantId: quant?.id })}
            >
              {installed ? (
                <>
                  <Play />
                  Load model
                </>
              ) : (
                <>
                  <Download />
                  {quant?.partial ? 'Resume' : 'Download'} ·{' '}
                  {((quant?.size ?? rec.size) / 1e9).toFixed(2)} GB
                </>
              )}
            </button>
          )
        )}
      </div>
      {!loading && local.text && (
        <p className="startError" role="alert">
          {local.text}
        </p>
      )}
      {ready ? (
        <>
          <div className="samples">
            {demos.map((d) => (
              <button
                key={d.id}
                className={'sample ' + d.id}
                disabled={creating}
                onClick={() => demo(d.id)}
              >
                <span className="tile">
                  <svg viewBox="0 0 26 26" aria-hidden="true">
                    <path fill="currentColor" fillRule="evenodd" stroke="none" d={d.art} />
                  </svg>
                </span>
                <small>{d.tag}</small>
                <strong>{d.title}</strong>
                <span>{d.text}</span>
                <ArrowRight />
              </button>
            ))}
          </div>
          <div className="startHint">
            <ShieldCheck />
            Review the diff before any edit is applied.
          </div>
        </>
      ) : (
        <div className="startOptions">
          <button disabled={loading} onClick={models}>
            <HardDrive />
            Other models or GGUF
          </button>
          <button onClick={skip}>
            Skip setup
            <ArrowRight />
          </button>
        </div>
      )}
      <button className="openOwn" onClick={open}>
        <FolderOpen />
        Open a project
      </button>
    </section>
  )
}

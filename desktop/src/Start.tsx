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
  hasProject: boolean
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
  hasProject,
  creating,
  open,
  models,
  skip,
  demo,
  command,
}: Props) {
  const hw = library?.hardware
  const rec = library?.models.find((m) => m.id === hw?.recommended)
  const recommendedQuant = rec?.quants?.find((q) => q.id === rec.recommendedQuant)
  const quant =
    (recommendedQuant?.installed ? recommendedQuant : rec?.quants?.find((q) => q.installed)) ||
    recommendedQuant || rec?.quants?.find((q) => q.id === rec.defaultQuant)
  const installed = quant?.installed ?? rec?.installed
  const percent = local.total && local.total > 0
    ? Math.min(100, Math.max(0, Math.floor(((local.bytes || 0) * 100) / local.total)))
    : undefined
  const loading = local.loading
  const ready = connected && configured && !loading
  let modelTitle = 'Connecting to the engine…'
  if (loading) modelTitle = local.text || 'Preparing model…'
  else if (ready) modelTitle = model
  else if (connected) modelTitle = rec?.name ?? (library ? 'Find a model' : 'Checking hardware…')
  const hardware = hw && [
    hw.ram > 0 ? Math.round(hw.ram / 1024) + ' GB RAM' : '',
    hw.vram > 0 ? Math.round(hw.vram / 1024) + ' GB VRAM' : hw.gpu,
  ].filter(Boolean).join(' · ')
  const partial = quant?.partial ?? rec?.partial
  const showRecommendedAction = connected && !ready && !loading && Boolean(rec)
  const downloadSize = ((quant?.size ?? rec?.size ?? 0) / 1e9).toFixed(2) + ' GB'
  const downloadLabel = (partial ? 'Resume' : 'Download') + ' · ' + downloadSize
  let detail = library ? 'Browse local models or import a GGUF file.' : 'Detecting memory and graphics'
  if (loading) detail = percent === undefined ? 'Preparing local inference' : 'Downloading model'
  else if (ready) detail = 'Ready to use'
  else if (quant?.fit === 'heavy') detail = 'This model may need more memory than your system has available.'
  else if (rec && hardware) detail = hardware

  function modelAction() {
    if (loading) command({ type: 'cancelLoad' })
    else if (!ready && connected && rec) command({ type: 'load', modelId: rec.id, quantId: quant?.id })
    else models()
  }

  return (
    <section className="start" aria-labelledby="start-title">
      <div className="startHero">
        <div className="startIntro">
          <h1 id="start-title">{ready ? 'Ready to code' : 'Welcome to Locode'}</h1>
          <p>
            {ready
              ? 'Open your own project or try a guided edit in a sample folder.'
              : 'Choose a model to start coding on your computer.'}
          </p>
          <div className="startActions">
            <button className={ready ? 'primary' : 'startSecondary'} onClick={open} disabled={creating}>
              <FolderOpen />
              Open a project
            </button>
            <button onClick={skip} disabled={creating}>
              {hasProject ? 'Back to chat' : ready ? 'Continue to chat' : 'Skip setup'}
              <ArrowRight />
            </button>
          </div>
        </div>
        <div className="startArtwork">
          <Landscape dark={dark} />
        </div>
      </div>
      <div className={'setupStrip' + (ready ? ' loaded' : '')}>
        <div className="setupBadge" aria-hidden="true">
          {loading ? <span className="runSignal" /> : ready ? <Check /> : <Cpu />}
        </div>
        <div className="setupInfo">
          <strong role="status">{modelTitle}</strong>
          <div className="setupDetail">
            {detail}
            {loading && percent !== undefined && <span>{percent}%</span>}
          </div>
          {loading && <progress aria-label="Model setup progress" max={100} value={percent} />}
        </div>
        <div className="setupActions">
          <button onClick={modelAction} className={showRecommendedAction ? 'primary' : 'startSecondary'} disabled={creating}>
            {loading ? <><X />Cancel</> : ready ? 'Change model' : showRecommendedAction
              ? installed ? <><Play />Load model</>
                : <><Download />{downloadLabel}</>
              : <><HardDrive />Browse models</>}
          </button>
          {showRecommendedAction && <button onClick={models}>Browse models</button>}
        </div>
      </div>
      {!loading && local.text && (
        <p className="startError" role="alert">
          {local.text}
        </p>
      )}
      {ready && (
        <section className="startSamples" aria-labelledby="samples-title">
          <div className="startSamplesHead">
            <h2 id="samples-title">Guided projects</h2>
            <div className="startHint"><ShieldCheck /> Review changes before applying them</div>
          </div>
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
                <span className="sampleInfo">
                  <small>{d.tag}</small>
                  <strong>{d.title}</strong>
                  <span>{d.text}</span>
                </span>
                <ArrowRight className="sampleArrow" aria-hidden="true" />
              </button>
            ))}
          </div>
          {creating && <p className="startHint" role="status">Preparing the sample project…</p>}
        </section>
      )}
    </section>
  )
}

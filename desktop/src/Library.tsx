import { open } from '@tauri-apps/plugin-dialog'
import {
  ArrowRight,
  Check,
  Cpu,
  Download,
  FilePlus2,
  HardDrive,
  ImagePlus,
  Monitor,
  Square,
  X,
} from 'lucide-react'
import './library.css'

type Model = {
  id: string
  name: string
  publisher: string
  size: number
  path: string
  installed: boolean
  partial: number
}
export type LibraryData = {
  hardware: {
    cpu: string
    ram: number
    available: number
    gpu: string
    device?: string
    devices?: Array<{ id: string; name: string; freeMb: number }>
    vram: number
    recommended: string
    context: number
  }
  models: Model[]
}
export type LocalState = {
  text?: string
  bytes?: number
  total?: number
  path?: string
  name?: string
  backend?: string
  context?: number
  thinking?: string
  thinkingCaps?: { supported: boolean; efforts: string[] }
  mmproj?: string
  vision?: boolean
  loading?: boolean
}
export const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072] as const
export type ThinkingLevel = 'off' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max' | 'on'
export const THINKING_LEVELS: ReadonlyArray<{
  id: ThinkingLevel
  label: string
  short: string
  detail: string
}> = [
  { id: 'off', label: 'Off', short: 'Off', detail: 'No internal reasoning' },
  { id: 'on', label: 'On', short: 'On', detail: 'Model reasoning enabled' },
  { id: 'minimal', label: 'Minimal', short: 'Min', detail: 'Light reasoning' },
  { id: 'low', label: 'Low', short: 'Low', detail: 'Brief reasoning' },
  { id: 'medium', label: 'Medium', short: 'Med', detail: 'Balanced reasoning' },
  { id: 'high', label: 'High', short: 'High', detail: 'Deeper reasoning' },
  { id: 'xhigh', label: 'Extra High', short: 'XHigh', detail: 'Extended reasoning' },
  { id: 'max', label: 'Max', short: 'Max', detail: 'Highest reasoning' },
]
type Props = {
  library?: LibraryData
  state: LocalState
  selected?: string
  contextPref?: number
  onContextChange: (value?: number) => void
  onMmprojChange: (modelPath: string, mmproj: string | null) => void
  command: (message: {
    type: string
    path?: string
    modelId?: string
    context?: number
    mmproj?: string | null
    thinking?: ThinkingLevel
  }) => void
  providers: () => void
}
const gb = (mb: number) => (mb / 1024).toFixed(1) + ' GB'
export function Library({
  library,
  state,
  selected,
  contextPref,
  onContextChange,
  onMmprojChange,
  command,
  providers,
}: Props) {
  const pc = library?.hardware
  const loading = state.loading
  const loaded = loading ? undefined : state.path
  const file = loaded || selected
  async function browse() {
    const path = await open({
      title: 'Choose a local model',
      filters: [{ name: 'GGUF model', extensions: ['gguf'] }],
    })
    if (path) command({ type: 'load', path, context: contextPref })
  }
  async function browseMmproj() {
    if (!loaded) return
    const path = await open({
      title: 'Choose a vision projector (mmproj GGUF)',
      filters: [{ name: 'Vision projector (GGUF)', extensions: ['gguf'] }],
    })
    if (path) onMmprojChange(loaded, path)
  }
  return (
    <div className="catalog">
      <div className="device">
        <div>
          <Cpu />
          <span>{pc?.cpu || 'Checking hardware…'}</span>
          <b>{pc && gb(pc.ram) + ' RAM'}</b>
        </div>
        {pc && (
          <div>
            <Monitor />
            <span>{pc.gpu}</span>
            <b>{pc.vram ? gb(pc.vram) + ' VRAM' : pc.device ? 'Shared memory' : 'CPU'}</b>
          </div>
        )}
      </div>
      {pc && (
        <p className="hint">
          {gb(pc.available)} RAM available at startup · {pc.context / 1024}K recommended context
        </p>
      )}
      <div className="ctxRow" role="group" aria-label="Context window">
        <span>Context</span>
        <div>
          <button
            type="button"
            disabled={loading}
            className={contextPref === undefined ? 'selected' : ''}
            onClick={() => onContextChange(undefined)}
          >
            Auto
          </button>
          {CONTEXT_PRESETS.map((size) => (
            <button
              type="button"
              key={size}
              disabled={loading}
              className={contextPref === size ? 'selected' : ''}
              onClick={() => onContextChange(size)}
            >
              {size / 1024}K
            </button>
          ))}
        </div>
      </div>
      <div className="groupTitle">
        Local models
        <button onClick={browse} disabled={loading}>
          <FilePlus2 />
          Open GGUF
        </button>
      </div>
      <div className="modelList">
        {file && !library?.models.some((m) => m.path === file) && (
          <div className="entry">
            <HardDrive />
            <div>
              <strong title={file}>{file.split(/[\\/]/).pop()}</strong>
              <small>Local GGUF</small>
            </div>
            {loaded ? (
              <span className="ready">
                <Check />
                Ready
              </span>
            ) : (
              <button
                disabled={loading}
                onClick={() => command({ type: 'load', path: file, context: contextPref })}
              >
                Load
              </button>
            )}
          </div>
        )}
        {library?.models.map((m) => {
          const family = m.id.startsWith('qwen')
            ? 'qwen'
            : m.id.startsWith('gemma')
              ? 'gemma'
              : m.id.startsWith('ministral')
                ? 'ministral'
                : m.id
          return (
            <div className="entry" key={m.id}>
              <div className={'emblem ' + family}>{m.name[0]}</div>
              <div>
                <strong>
                  {m.name}
                  {m.id === pc?.recommended && <em>Recommended</em>}
                </strong>
                <small>
                  {m.publisher} · Q4_K_M · {(m.size / 1e9).toFixed(2)} GB
                </small>
              </div>
              {loaded === m.path ? (
                <span className="ready">
                  <Check />
                  Ready
                </span>
              ) : (
                <button
                  className={m.id === pc?.recommended ? 'primary' : ''}
                  disabled={loading}
                  onClick={() => command({ type: 'load', modelId: m.id, context: contextPref })}
                >
                  {!m.installed && <Download />}
                  {m.installed ? 'Load' : m.partial ? 'Resume' : 'Download'}
                </button>
              )}
            </div>
          )
        })}
      </div>
      {!loading && state.text && <div className="localError">{state.text}</div>}
      {loading ? (
        <div className="localStatus">
          <div>
            <span>{state.text}</span>
            {!!state.total && <b>{Math.floor((100 * (state.bytes || 0)) / state.total)}%</b>}
            <button onClick={() => command({ type: 'cancelLoad' })}>Cancel</button>
          </div>
          <progress value={state.total ? state.bytes : undefined} max={state.total || 1} />
        </div>
      ) : loaded ? (
        <div className="localStatus">
          <div>
            <i className="live" />
            <span>
              {state.backend === 'cpu' ? 'CPU' : 'Vulkan'} · {Number(state.context) / 1024}K context
              {state.vision ? ' · Vision' : ''}
            </span>
            <button onClick={() => command({ type: 'unload' })}>
              <Square />
              Unload
            </button>
          </div>
          <div className="visionRow">
            {state.mmproj ? (
              <>
                <ImagePlus />
                <span title={state.mmproj}>{state.mmproj.split(/[\\/]/).pop()}</span>
                <button disabled={loading} onClick={browseMmproj}>
                  Change
                </button>
                <button
                  aria-label="Remove vision projector"
                  title="Remove vision projector"
                  disabled={loading}
                  onClick={() => onMmprojChange(loaded, null)}
                >
                  <X />
                </button>
              </>
            ) : (
              <button className="attachVision" disabled={loading} onClick={browseMmproj}>
                <ImagePlus />
                Attach vision projector (mmproj)
              </button>
            )}
          </div>
        </div>
      ) : (
        <p>
          Downloads from Hugging Face are verified and started locally with llama.cpp. You can also
          open a compatible GGUF from disk.
        </p>
      )}
      <button className="other" disabled={loading} onClick={providers}>
        Other providers <ArrowRight />
      </button>
    </div>
  )
}

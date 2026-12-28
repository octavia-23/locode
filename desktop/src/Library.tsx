import { useState } from 'react'
import { open } from '@tauri-apps/plugin-dialog'
import {
  ArrowRight,
  Check,
  Cpu,
  Download,
  FilePlus2,
  FolderSearch,
  HardDrive,
  ImagePlus,
  Monitor,
  Square,
  X,
} from 'lucide-react'
import { discoveryApi } from './bridge'
import './library.css'

export type QuantFit = 'gpu' | 'tight' | 'ram' | 'heavy'

type ModelQuantOption = {
  id: string
  label: string
  size: number
  parts: number
  path: string
  installed: boolean
  partial: number
  fit: QuantFit
  explanation?: string
}

type Model = {
  id: string
  name: string
  publisher: string
  tag?: string
  defaultQuant?: string
  recommendedQuant?: string
  quants?: ModelQuantOption[]
  size: number
  path: string
  installed: boolean
  partial: number
  license?: string
  tools?: boolean
}

type DiscoveredItem = {
  path: string
  fileName: string
  source: string
  totalSize: number
  architecture?: string
  name?: string
  contextLength?: number
  isDuplicateOf?: string
  missingShards?: string[]
  fit?: QuantFit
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
  engine?: 'llamacpp' | 'strata'
  text?: string
  bytes?: number
  total?: number
  path?: string
  name?: string
  backend?: string
  context?: number
  kvCache?: string
  autoKv?: boolean
  thinking?: string
  thinkingCaps?: { supported: boolean; efforts: string[] }
  mmproj?: string
  vision?: boolean
  loading?: boolean
}

export const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144] as const
export const KV_CACHE_PRESETS: ReadonlyArray<{ id: string | undefined; label: string; title: string }> = [
  { id: undefined, label: 'Auto', title: 'Automatically choose q8_0 → q4_0 → f16 based on VRAM and context' },
  { id: 'q8_0', label: 'q8_0', title: '8-bit KV cache (~2x smaller than f16, virtually lossless)' },
  { id: 'q4_0', label: 'q4_0', title: '4-bit KV cache (~4x smaller than f16, frees VRAM for more GPU layers or 256K context)' },
  { id: 'f16', label: 'f16', title: 'Full 16-bit KV cache' },
]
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
  kvPref?: string
  onKvChange?: (value?: string) => void
  onMmprojChange: (modelPath: string, mmproj: string | null) => void
  command: (message: {
    type: string
    path?: string
    modelId?: string
    quantId?: string
    context?: number
    mmproj?: string | null
    thinking?: ThinkingLevel
  }) => void
  providers: () => void
}

const gb = (mb: number) => (mb / 1024).toFixed(1) + ' GB'
const gbBytes = (bytes: number) => (bytes / 1e9).toFixed(bytes >= 10e9 ? 1 : 2) + ' GB'

const FIT_LABELS: Record<QuantFit, string> = {
  gpu: 'Likely fits VRAM',
  tight: 'Tight VRAM',
  ram: 'RAM offload',
  heavy: 'May exceed memory',
}

const EMBLEMS: Record<string, string> = {
  lfm: 'L',
  spark: 'S',
  'inkling-2-mini': 'I',
  'muse-glimmer-30b': 'M',
  'qwen4-35b-a3b': 'Q',
}

const SOURCE_LABELS: Record<string, string> = {
  locode: 'Locode',
  lmstudio: 'LM Studio',
  huggingface: 'Hugging Face',
  ollama: 'Ollama',
  custom: 'Custom',
}

export function Library({
  library,
  state,
  selected,
  contextPref,
  onContextChange,
  kvPref,
  onKvChange,
  onMmprojChange,
  command,
  providers,
}: Props) {
  const [chosenQuants, setChosenQuants] = useState<Record<string, string>>({})
  const [scanning, setScanning] = useState(false)
  const [scanError, setScanError] = useState('')
  const [discovered, setDiscovered] = useState<{
    models: DiscoveredItem[]
    skippedCount: number
    ollamaCount: number
  } | null>(null)
  const pc = library?.hardware
  const loading = state.loading
  const loaded = loading ? undefined : state.path
  const file = loaded || selected

  const isCatalogPath = (target?: string) =>
    Boolean(
      target &&
        library?.models.some(
          (m) => m.path === target || m.quants?.some((q) => q.path === target),
        ),
    )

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

  async function scanLocalModels() {
    if (scanning) return
    setScanning(true)
    setScanError('')
    try {
      const res = await discoveryApi.scan()
      setDiscovered({
        models: Array.isArray(res?.models) ? res.models : [],
        skippedCount: Array.isArray(res?.skipped) ? res.skipped.length : 0,
        ollamaCount: Array.isArray(res?.ollamaHints) ? res.ollamaHints.length : 0,
      })
    } catch (err) {
      setScanError(err instanceof Error ? err.message : String(err))
    } finally {
      setScanning(false)
    }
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
            aria-pressed={contextPref === undefined}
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
              aria-pressed={contextPref === size}
              className={contextPref === size ? 'selected' : ''}
              onClick={() => onContextChange(size)}
            >
              {size / 1024}K
            </button>
          ))}
        </div>
      </div>
      {onKvChange && (
        <div className="ctxRow" role="group" aria-label="KV cache precision">
          <span>KV cache</span>
          <div>
            {KV_CACHE_PRESETS.map((opt) => (
              <button
                type="button"
                key={opt.id ?? 'auto'}
                title={opt.title}
                disabled={loading}
                aria-pressed={kvPref === opt.id}
                className={kvPref === opt.id ? 'selected' : ''}
                onClick={() => onKvChange(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}
      <div className="groupTitle">
        Local models
        <div className="groupActions">
          <button type="button" onClick={() => void scanLocalModels()} disabled={loading || scanning}>
            <FolderSearch />
            {scanning ? 'Scanning…' : 'Scan local'}
          </button>
          <button onClick={browse} disabled={loading}>
            <FilePlus2 />
            Open GGUF
          </button>
        </div>
      </div>
      {scanError && <div className="localError">{scanError}</div>}
      {discovered && (
        <div className="discoveredBox">
          <div className="discoveredHead">
            <span>
              Found {discovered.models.length} local model{discovered.models.length === 1 ? '' : 's'}
              {discovered.skippedCount ? ` · ${discovered.skippedCount} skipped` : ''}
              {discovered.ollamaCount ? ` · ${discovered.ollamaCount} Ollama manifest${discovered.ollamaCount === 1 ? '' : 's'}` : ''}
            </span>
            <button type="button" title="Dismiss scan results" onClick={() => setDiscovered(null)}>
              <X />
            </button>
          </div>
          {discovered.models.length > 0 ? (
            discovered.models.map((d) => {
              const isReady = loaded === d.path
              const missing = Boolean(d.missingShards && d.missingShards.length > 0)
              return (
                <div className="entry discoveredEntry" key={d.path}>
                  <HardDrive className="discIcon" />
                  <div className="entryMeta">
                    <strong title={d.path}>
                      {d.name || d.fileName}
                      <span className="modelTag">{SOURCE_LABELS[d.source] || d.source}</span>
                      {d.isDuplicateOf && <span className="modelTag">Duplicate</span>}
                    </strong>
                    <small>
                      {d.architecture ? `${d.architecture} · ` : ''}
                      {gbBytes(d.totalSize)}
                      {d.fit ? ' · ' : ''}
                      {d.fit && <span className={'fit ' + d.fit}>{FIT_LABELS[d.fit]}</span>}
                      {missing ? ` · Missing ${d.missingShards!.length} shard(s)` : ''}
                    </small>
                  </div>
                  <div className="entryActions">
                    {isReady ? (
                      <span className="ready">
                        <Check />
                        Ready
                      </span>
                    ) : (
                      <button
                        type="button"
                        disabled={loading || missing}
                        onClick={() => command({ type: 'load', path: d.path, context: contextPref })}
                      >
                        Load
                      </button>
                    )}
                  </div>
                </div>
              )
            })
          ) : (
            <p className="discoveredEmpty">
              No compatible GGUF models found in Locode, LM Studio, or Hugging Face caches.
            </p>
          )}
        </div>
      )}
      <div className="modelList">
        {file && !isCatalogPath(file) && (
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
          const quants = m.quants || []
          const loadedQuant = quants.find((q) => q.path === loaded)
          const installedQuant = quants.find((q) => q.installed)
          const activeQuantId =
            chosenQuants[m.id] ||
            loadedQuant?.id ||
            installedQuant?.id ||
            m.recommendedQuant ||
            m.defaultQuant ||
            quants[0]?.id
          const activeQuant = quants.find((q) => q.id === activeQuantId) || quants[0]
          const size = activeQuant?.size ?? m.size
          const targetPath = activeQuant?.path ?? m.path
          const installed = activeQuant?.installed ?? m.installed
          const partial = activeQuant?.partial ?? m.partial
          const fit = activeQuant?.fit
          const partsCount = activeQuant?.parts ?? 1
          const isReady = loaded === targetPath

          const family = m.id.startsWith('qwen')
            ? 'qwen'
            : m.id.startsWith('gemma')
              ? 'gemma'
              : m.id

          return (
            <div className="entry" key={m.id}>
              <div className={'emblem ' + family}>{EMBLEMS[m.id] || m.name[0]}</div>
              <div className="entryMeta">
                <strong>
                  {m.name}
                  {m.id === pc?.recommended && activeQuant?.id===m.recommendedQuant && fit!=='heavy' && <em>Recommended</em>}
                  {m.tag && <span className="modelTag">{m.tag}</span>}
                </strong>
                <small>
                  {m.publisher}
                  {quants.length === 1 && activeQuant ? ` · ${activeQuant.label}` : ''}
                  {` · ${gbBytes(size)}`}
                  {partsCount > 1 ? ` · ${partsCount} parts` : ''}
                  {m.license ? ` · ${m.license}` : ''}
                  {m.tools ? ' · Tools' : ''}
                  {fit ? ` · ` : ''}
                  {fit && <span title={activeQuant?.explanation} className={'fit ' + fit}>{FIT_LABELS[fit]}</span>}
                </small>
              </div>
              <div className="entryActions">
                {quants.length > 1 && (
                  <select
                    className="quantSelect"
                    aria-label={`Quantization for ${m.name}`}
                    disabled={loading}
                    value={activeQuant?.id || ''}
                    onChange={(e) =>
                      setChosenQuants((prev) => ({ ...prev, [m.id]: e.target.value }))
                    }
                  >
                    {quants.map((q) => (
                      <option key={q.id} value={q.id}>
                        {q.label} · {gbBytes(q.size)}
                        {q.id === m.recommendedQuant && q.fit !== 'heavy' ? ' · Recommended' : ''}
                        {q.installed ? ' ✓' : ''}
                      </option>
                    ))}
                  </select>
                )}
                {isReady ? (
                  <span className="ready">
                    <Check />
                    Ready
                  </span>
                ) : (
                  <button
                    className={m.id === pc?.recommended ? 'primary' : ''}
                    disabled={loading}
                    onClick={() =>
                      command({
                        type: 'load',
                        modelId: m.id,
                        quantId: activeQuant?.id,
                        context: contextPref,
                      })
                    }
                  >
                    {!installed && <Download />}
                    {installed ? 'Load' : partial ? 'Resume' : 'Download'}
                  </button>
                )}
              </div>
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
              {state.engine === 'strata'
                ? 'Strata'
                : state.backend === 'cpu'
                  ? 'CPU'
                  : /^cuda/i.test(state.backend || '')
                    ? 'CUDA'
                    : /metal/i.test(state.backend || '')
                      ? 'Metal'
                      : 'Vulkan'}{' '}
              ·{' '}
              {Number.isFinite(Number(state.context)) && Number(state.context) > 0
                ? `${Number(state.context) / 1024}K context`
                : '— context'}
              {state.kvCache && state.kvCache !== 'custom' ? ` · ${state.kvCache} KV` : ''}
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
          Downloads from Hugging Face are SHA-256 verified and started locally with llama.cpp. Larger
          models include smaller quants you can try with RAM offload.
        </p>
      )}
      <button className="other" disabled={loading} onClick={providers}>
        Other providers <ArrowRight />
      </button>
    </div>
  )
}

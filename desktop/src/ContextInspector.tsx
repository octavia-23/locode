import { type KeyboardEvent, useMemo, useRef, useState } from 'react'
import {
  Archive,
  BookOpen,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  Database,
  Download,
  FileCode2,
  FileText,
  Layers,
  Map as MapIcon,
  MessageSquare,
  Minimize2,
  Plug,
  Terminal,
  Wrench,
} from 'lucide-react'

export type ContextSessionTokens = {
  files: number
  shell: number
  thinking: number
  checkpoint: number
  chat: number
}

export type ContextSetupTokens = {
  toolCatalog: number
  repoMap: number
  rules: number
  memory: number
  system: number
  mcp: number
}

export type ContextTurnPoint = {
  turn: number
  addedTokens: number
  totalTokens: number
  cachedTokens?: number
  byCategory: ContextSessionTokens
}

export type ContextTopItem = {
  kind: 'file' | 'shell' | 'rule' | 'tool'
  label: string
  tokens: number
}

export type ContextCompactionEvent = {
  turn: number
  beforeTokens: number
  afterTokens: number
  timestamp: string
}

export type ContextInspectorData = {
  systemTokens: number
  toolsTokens: number
  historyTokens: number
  workingSetTokens: number
  usedTokens: number
  freeBudgetTokens: number
  availableForConversation?: number
  utilization: number
  overBudget?: boolean
  shouldCompact?: boolean
  maxTokens?: number
  cacheHitRate?: number
  cachedTokens?: number
  sessionTokens?: ContextSessionTokens
  setupTokens?: ContextSetupTokens
  turnHistory?: ContextTurnPoint[]
  topItems?: ContextTopItem[]
  compactionEvents?: ContextCompactionEvent[]
  kvCacheMb?: number
  estimatedKvMbPerK?: number
}

export type ContextInspectorProps = {
  data: ContextInspectorData
  rawPreview?: unknown
  onLoadRaw?: () => Promise<unknown> | unknown
  onCompact?: () => Promise<void> | void
  compacting?: boolean
  onOpenFile?: (path: string) => void
  onExport?: (data: ContextInspectorData) => void
}

type CategoryKey = keyof ContextSessionTokens | 'setup'

const SESSION_META: Array<{
  key: keyof ContextSessionTokens
  label: string
  colorVar: string
  Icon: typeof FileCode2
}> = [
  { key: 'files', label: 'Files', colorVar: 'var(--ctx-files)', Icon: FileCode2 },
  { key: 'shell', label: 'Shell', colorVar: 'var(--ctx-shell)', Icon: Terminal },
  { key: 'thinking', label: 'Thinking', colorVar: 'var(--ctx-thinking)', Icon: Brain },
  { key: 'checkpoint', label: 'Checkpoint', colorVar: 'var(--ctx-checkpoint)', Icon: Archive },
  { key: 'chat', label: 'Chat', colorVar: 'var(--ctx-chat)', Icon: MessageSquare },
]

const SETUP_META: Array<{
  key: keyof ContextSetupTokens
  label: string
  Icon: typeof Wrench
}> = [
  { key: 'toolCatalog', label: 'Tool catalog', Icon: Wrench },
  { key: 'repoMap', label: 'Repo map', Icon: MapIcon },
  { key: 'rules', label: 'Project rules', Icon: BookOpen },
  { key: 'memory', label: 'Project memory', Icon: Database },
  { key: 'system', label: 'System prompt', Icon: FileText },
  { key: 'mcp', label: 'MCP instructions', Icon: Plug },
]

export function formatTokensCompact(tokens: number): string {
  const n = Math.max(0, Math.round(tokens))
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}m`
  if (n >= 10_000) return `${Math.round(n / 1000)}k`
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`
  return String(n)
}

function pctLabel(value: number, total: number): string {
  if (total <= 0 || value <= 0) return '0%'
  const p = (value / total) * 100
  if (p < 1) return '<1%'
  return `${Math.round(p)}%`
}

function deriveSession(data: ContextInspectorData): ContextSessionTokens {
  if (data.sessionTokens) return data.sessionTokens
  return {
    files: Math.max(0, data.workingSetTokens || 0),
    shell: 0,
    thinking: 0,
    checkpoint: 0,
    chat: Math.max(0, data.historyTokens || 0),
  }
}

function deriveSetup(data: ContextInspectorData): ContextSetupTokens {
  if (data.setupTokens) return data.setupTokens
  return {
    toolCatalog: Math.max(0, data.toolsTokens || 0),
    repoMap: 0,
    rules: 0,
    memory: 0,
    system: Math.max(0, data.systemTokens || 0),
    mcp: 0,
  }
}

type RingProps = {
  ratio: number
  size?: number
  stroke?: number
  warn?: boolean
}

function RingGauge({ ratio, size = 28, stroke = 3, warn = false }: RingProps) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(ratio) ? ratio : 0))
  const r = (size - stroke) / 2
  const circ = 2 * Math.PI * r
  const dashOffset = circ * (1 - clamped)
  return (
    <svg
      className={'cxiRing' + (warn ? ' warn' : '')}
      width={size}
      height={size}
      viewBox={`0 0 ${size} ${size}`}
      aria-hidden="true"
    >
      <circle
        className="cxiRingTrack"
        cx={size / 2}
        cy={size / 2}
        r={r}
        strokeWidth={stroke}
        fill="none"
      />
      <circle
        className="cxiRingFill"
        cx={size / 2}
        cy={size / 2}
        r={r}
        strokeWidth={stroke}
        strokeLinecap="round"
        strokeDasharray={circ}
        strokeDashoffset={dashOffset}
        transform={`rotate(-90 ${size / 2} ${size / 2})`}
        fill="none"
      />
    </svg>
  )
}

export function ContextRingButton({
  usedTokens,
  maxTokens,
  utilization,
  labelMode = 'tokens',
  onClick,
  active = false,
}: {
  usedTokens: number
  maxTokens?: number
  utilization: number
  labelMode?: 'tokens' | 'percent'
  onClick?: () => void
  active?: boolean
}) {
  const pct = Math.max(0, Math.min(100, Math.round(utilization * 100)))
  const warn = pct >= 85
  const text = labelMode === 'percent' ? `${pct}%` : formatTokensCompact(usedTokens)
  const title = maxTokens
    ? `Context: ${formatTokensCompact(usedTokens)} / ${formatTokensCompact(maxTokens)} (${pct}%)`
    : `Context: ${formatTokensCompact(usedTokens)} (${pct}%)`

  return (
    <button
      type="button"
      className={'cxiRingBtn' + (active ? ' active' : '') + (warn ? ' warn' : '')}
      onClick={onClick}
      aria-pressed={active}
      title={title}
    >
      <RingGauge ratio={utilization} size={18} stroke={2.4} warn={warn} />
      <span>{text}</span>
    </button>
  )
}

export function CompactionDivider({
  beforeTokens,
  afterTokens,
  timestamp,
}: {
  beforeTokens: number
  afterTokens: number
  timestamp?: string
}) {
  return (
    <div
      className="cxiCompactDiv"
      role="status"
      title={timestamp ? new Date(timestamp).toLocaleString() : undefined}
    >
      <span className="cxiCompactLine" />
      <span className="cxiCompactLabel">
        Compacted {formatTokensCompact(beforeTokens)} → {formatTokensCompact(afterTokens)}
      </span>
      <span className="cxiCompactLine" />
    </div>
  )
}

export function ActivitySummaryBar({
  summary,
  items,
  defaultOpen = false,
  onOpenFile,
}: {
  summary: string
  items: Array<{ id?: string; label: string; detail?: string; file?: string }>
  defaultOpen?: boolean
  onOpenFile?: (path: string) => void
}) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className="cxiActBar">
      <button
        type="button"
        className="cxiActToggle"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        {open ? <ChevronDown /> : <ChevronRight />}
        <span>{summary}</span>
      </button>
      {open && items.length > 0 && (
        <div className="cxiActList">
          {items.map((item, idx) => (
            <div key={item.id || `${item.label}-${idx}`} className="cxiActRow">
              {item.file && onOpenFile ? (
                <button
                  type="button"
                  className="cxiActFileBtn"
                  onClick={() => onOpenFile(item.file!)}
                  title={item.file}
                >
                  <FileCode2 />
                  <span>{item.label}</span>
                </button>
              ) : (
                <span>{item.label}</span>
              )}
              {item.detail && <small>{item.detail}</small>}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

type TreemapTile = {
  key: CategoryKey
  label: string
  tokens: number
  colorVar: string
}

/**
 * Pure CSS proportional treemap layout (two-column split for clean readability
 * without external charting dependencies).
 */
function buildTreemapLayout(tiles: TreemapTile[]): { primary: TreemapTile[]; secondary: TreemapTile[] } {
  const active = tiles.filter((t) => t.tokens > 0).sort((a, b) => b.tokens - a.tokens)
  if (active.length <= 2) return { primary: active, secondary: [] }
  const total = active.reduce((sum, t) => sum + t.tokens, 0)
  const primary: TreemapTile[] = []
  const secondary: TreemapTile[] = []
  let primarySum = 0
  for (const tile of active) {
    if (primary.length === 0 || (primarySum < total * 0.56 && secondary.length === 0 && primary.length < 2)) {
      primary.push(tile)
      primarySum += tile.tokens
    } else {
      secondary.push(tile)
    }
  }
  return { primary, secondary }
}

export default function ContextInspector({
  data,
  rawPreview,
  onLoadRaw,
  onCompact,
  compacting = false,
  onOpenFile,
  onExport,
}: ContextInspectorProps) {
  const [rawOpen, setRawOpen] = useState(false)
  const [rawLoading, setRawLoading] = useState(false)
  const [loadedRaw, setLoadedRaw] = useState<unknown>(undefined)
  const [copiedRaw, setCopiedRaw] = useState(false)
  const [chartMode, setChartMode] = useState<'added' | 'total' | 'cache'>('added')
  const chartTabRefs = useRef<Partial<Record<'added' | 'total' | 'cache', HTMLButtonElement | null>>>({})

  const handleChartTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    const order: Array<'added' | 'total' | 'cache'> = ['added', 'total', 'cache']
    const current = order.indexOf(chartMode)
    if (event.key === 'ArrowRight') {
      event.preventDefault()
      const next = order[(current + 1) % order.length]
      setChartMode(next)
      chartTabRefs.current[next]?.focus()
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault()
      const next = order[(current - 1 + order.length) % order.length]
      setChartMode(next)
      chartTabRefs.current[next]?.focus()
    } else if (event.key === 'Home') {
      event.preventDefault()
      setChartMode('added')
      chartTabRefs.current.added?.focus()
    } else if (event.key === 'End') {
      event.preventDefault()
      setChartMode('cache')
      chartTabRefs.current.cache?.focus()
    }
  }

  const session = useMemo(() => deriveSession(data), [data])
  const setup = useMemo(() => deriveSetup(data), [data])

  const sessionTotal = useMemo(
    () => session.files + session.shell + session.thinking + session.checkpoint + session.chat,
    [session],
  )
  const setupTotal = useMemo(
    () =>
      setup.toolCatalog + setup.repoMap + setup.rules + setup.memory + setup.system + setup.mcp,
    [setup],
  )

  const totalBudget =
    data.maxTokens ||
    Math.max(1, data.usedTokens + Math.max(0, data.freeBudgetTokens))
  const usedDisplay = data.usedTokens || sessionTotal + setupTotal
  const pct = Math.max(0, Math.min(100, Math.round(data.utilization * 100)))
  const warn = Boolean(data.overBudget || data.shouldCompact || pct >= 85)

  const treemapTiles = useMemo<TreemapTile[]>(
    () => [
      { key: 'files', label: 'Files', tokens: session.files, colorVar: 'var(--ctx-files)' },
      { key: 'shell', label: 'Shell', tokens: session.shell, colorVar: 'var(--ctx-shell)' },
      { key: 'thinking', label: 'Thinking', tokens: session.thinking, colorVar: 'var(--ctx-thinking)' },
      { key: 'checkpoint', label: 'Checkpoint', tokens: session.checkpoint, colorVar: 'var(--ctx-checkpoint)' },
      { key: 'chat', label: 'Chat', tokens: session.chat, colorVar: 'var(--ctx-chat)' },
      { key: 'setup', label: 'Setup', tokens: setupTotal, colorVar: 'var(--ctx-setup)' },
    ],
    [session, setupTotal],
  )

  const treemap = useMemo(() => buildTreemapLayout(treemapTiles), [treemapTiles])
  const primarySum = treemap.primary.reduce((s, t) => s + t.tokens, 0)
  const secondarySum = treemap.secondary.reduce((s, t) => s + t.tokens, 0)

  const turns = useMemo(() => (data.turnHistory || []).slice(-24), [data.turnHistory])
  const peakAdded = useMemo(
    () => turns.reduce((m, t) => Math.max(m, t.addedTokens), 0),
    [turns],
  )
  const maxBarValue = useMemo(() => {
    if (!turns.length) return 1
    if (chartMode === 'added') return Math.max(1, ...turns.map((t) => t.addedTokens))
    if (chartMode === 'cache') {
      return Math.max(1, ...turns.map((t) => Math.max(t.totalTokens, t.cachedTokens || 0)))
    }
    return Math.max(1, ...turns.map((t) => t.totalTokens))
  }, [turns, chartMode])

  const kvNote = useMemo(() => {
    if (data.kvCacheMb !== undefined && Number.isFinite(data.kvCacheMb)) {
      return `~${Math.round(data.kvCacheMb)} MB KV cache allocated`
    }
    if (data.estimatedKvMbPerK !== undefined && Number.isFinite(data.estimatedKvMbPerK)) {
      const est = (usedDisplay / 1000) * data.estimatedKvMbPerK
      return `~${Math.round(est)} MB KV cache est.`
    }
    return ''
  }, [data.kvCacheMb, data.estimatedKvMbPerK, usedDisplay])

  const effectiveRaw = rawPreview ?? loadedRaw
  const rawText = useMemo(() => {
    if (effectiveRaw === undefined || effectiveRaw === null) return ''
    if (typeof effectiveRaw === 'string') return effectiveRaw
    try {
      return JSON.stringify(effectiveRaw, null, 2)
    } catch {
      return String(effectiveRaw)
    }
  }, [effectiveRaw])

  async function toggleRaw() {
    const next = !rawOpen
    setRawOpen(next)
    if (next && effectiveRaw === undefined && onLoadRaw) {
      setRawLoading(true)
      try {
        const res = await onLoadRaw()
        setLoadedRaw(res)
      } catch (err) {
        setLoadedRaw(`Failed to load raw snapshot: ${err instanceof Error ? err.message : String(err)}`)
      } finally {
        setRawLoading(false)
      }
    }
  }

  async function copyRaw() {
    if (!rawText) return
    try {
      await navigator.clipboard.writeText(rawText)
      setCopiedRaw(true)
      window.setTimeout(() => setCopiedRaw(false), 1400)
    } catch {
      // Ignore clipboard failure
    }
  }

  function handleExport() {
    if (onExport) {
      onExport(data)
      return
    }
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `locode-context-${new Date().toISOString().slice(0, 10)}.json`
    document.body.appendChild(a)
    a.click()
    a.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const segWidth = (tokens: number) => `${Math.max(0, (tokens / totalBudget) * 100)}%`

  const renderTile = (tile: TreemapTile, groupSum: number) => {
    const grow = Math.max(1, tile.tokens)
    const shareOfUsed = usedDisplay > 0 ? Math.round((tile.tokens / usedDisplay) * 100) : 0
    const showSub = groupSum > 0 && tile.tokens / groupSum >= 0.14
    return (
      <div
        key={tile.key}
        className="cxiTile"
        style={{
          flex: `${grow} 1 0`,
          background: `color-mix(in srgb, ${tile.colorVar} 20%, var(--surface))`,
          borderColor: `color-mix(in srgb, ${tile.colorVar} 42%, var(--line))`,
        }}
        title={`${tile.label}: ${tile.tokens.toLocaleString()} tok (${shareOfUsed}% of used)`}
      >
        <div className="cxiTileTop">
          <i className="cxiTileSwatch" style={{ background: tile.colorVar }} />
          <span>{tile.label}</span>
        </div>
        {showSub && (
          <div className="cxiTileVal">
            <strong>{formatTokensCompact(tile.tokens)}</strong>
            <small>{shareOfUsed}%</small>
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="cxi">
      {/* Header */}
      <div className="cxiHead">
        <div className="cxiHeadStat">
          <RingGauge ratio={data.utilization} size={30} stroke={3.2} warn={warn} />
          <div className="cxiHeadText">
            <strong>
              {pct}% · {formatTokensCompact(usedDisplay)} / {formatTokensCompact(totalBudget)}
            </strong>
            <div className="cxiHeadSub">
              {data.cacheHitRate !== undefined && (
                <span>Cache hit {(Math.max(0, Math.min(1, data.cacheHitRate)) * 100).toFixed(1)}%</span>
              )}
              {kvNote && <span>{kvNote}</span>}
              {!kvNote && data.cacheHitRate === undefined && (
                <span>{formatTokensCompact(Math.max(0, data.freeBudgetTokens))} free</span>
              )}
            </div>
          </div>
        </div>

        <div className="cxiHeadActions">
          {onCompact && (
            <button
              type="button"
              disabled={compacting}
              onClick={() => void onCompact()}
              title="Compact older conversation history"
            >
              <Minimize2 />
              <span>{compacting ? 'Compacting…' : 'Compact'}</span>
            </button>
          )}
          <button
            type="button"
            aria-pressed={rawOpen}
            className={rawOpen ? 'active' : ''}
            onClick={() => void toggleRaw()}
            title="Toggle raw redacted context snapshot"
          >
            <Code2 />
            <span>Raw</span>
          </button>
          <button type="button" onClick={handleExport} title="Export context JSON">
            <Download />
            <span>Export</span>
          </button>
        </div>
      </div>

      {/* Thin multi-segment bar */}
      <div className="cxiStripBar" aria-hidden="true">
        {treemapTiles.map((t) =>
          t.tokens > 0 ? (
            <i
              key={t.key}
              style={{ width: segWidth(t.tokens), background: t.colorVar }}
              title={`${t.label}: ${t.tokens.toLocaleString()} tok`}
            />
          ) : null,
        )}
      </div>

      {rawOpen ? (
        <div className="cxiRawBox">
          <div className="cxiRawHead">
            <span>Redacted context snapshot</span>
            <button type="button" disabled={!rawText} onClick={() => void copyRaw()}>
              {copiedRaw ? <Check /> : <Copy />}
              <span>{copiedRaw ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
          {rawLoading ? (
            <div className="cxiEmpty">Loading raw snapshot…</div>
          ) : (
            <pre className="cxiRawPre">{rawText || JSON.stringify(data, null, 2)}</pre>
          )}
        </div>
      ) : (
        <>
          {/* Treemap */}
          <section className="cxiSection">
            <div className="cxiSectionHead">
              <span>Context used</span>
              <small>{formatTokensCompact(usedDisplay)} tok</small>
            </div>
            {usedDisplay <= 0 ? (
              <div className="cxiEmpty">No tokens measured yet.</div>
            ) : (
              <div className="cxiTreemap">
                <div
                  className="cxiTreeCol"
                  style={{ flex: `${Math.max(1, primarySum)} 1 0` }}
                >
                  {treemap.primary.map((t) => renderTile(t, primarySum))}
                </div>
                {treemap.secondary.length > 0 && (
                  <div
                    className="cxiTreeCol"
                    style={{ flex: `${Math.max(1, secondarySum)} 1 0` }}
                  >
                    {treemap.secondary.map((t) => renderTile(t, secondarySum))}
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Added over time chart */}
          <section className="cxiSection">
            <div className="cxiSectionHead">
              <span>Added over time</span>
              <div className="cxiSeg" role="tablist" aria-label="Chart mode">
                {(['added', 'total', 'cache'] as const).map((m) => (
                  <button
                    key={m}
                    ref={(el) => {
                      chartTabRefs.current[m] = el
                    }}
                    type="button"
                    role="tab"
                    aria-selected={chartMode === m}
                    tabIndex={chartMode === m ? 0 : -1}
                    className={chartMode === m ? 'active' : ''}
                    onClick={() => setChartMode(m)}
                    onKeyDown={handleChartTabKeyDown}
                  >
                    {m === 'added' ? 'Added' : m === 'total' ? 'Total' : 'Cache'}
                  </button>
                ))}
              </div>
            </div>

            {!turns.length ? (
              <div className="cxiEmpty">
                Send a message to track per-turn token growth and KV cache reuse.
              </div>
            ) : (
              <>
                <div className="cxiBars" role="img" aria-label="Per-turn token chart">
                  {turns.map((turn) => {
                    const catSum =
                      turn.byCategory.files +
                      turn.byCategory.shell +
                      turn.byCategory.thinking +
                      turn.byCategory.checkpoint +
                      turn.byCategory.chat
                    const val =
                      chartMode === 'added'
                        ? turn.addedTokens
                        : chartMode === 'cache'
                          ? turn.totalTokens
                          : turn.totalTokens
                    const barHeightPct = Math.max(4, Math.min(100, (val / maxBarValue) * 100))
                    const cachedPct =
                      turn.totalTokens > 0 && turn.cachedTokens
                        ? Math.min(100, (turn.cachedTokens / turn.totalTokens) * 100)
                        : 0
                    const tip = `Turn #${turn.turn} · +${turn.addedTokens.toLocaleString()} · Total ${turn.totalTokens.toLocaleString()}${turn.cachedTokens !== undefined ? ` · Cached ${turn.cachedTokens.toLocaleString()}` : ''}`
                    return (
                      <div key={turn.turn} className="cxiBarSlot" title={tip}>
                        <div className="cxiBarStack" style={{ height: `${barHeightPct}%` }}>
                          {chartMode === 'cache' ? (
                            <>
                              <i
                                className="cxiCacheMiss"
                                style={{ flex: `${Math.max(0, 100 - cachedPct)} 0 0` }}
                              />
                              <i
                                className="cxiCacheHit"
                                style={{ flex: `${Math.max(0, cachedPct)} 0 0` }}
                              />
                            </>
                          ) : (
                            SESSION_META.map((m) => {
                              const cVal = turn.byCategory[m.key]
                              if (!cVal) return null
                              return (
                                <i
                                  key={m.key}
                                  style={{
                                    flex: `${cVal / Math.max(1, catSum)} 0 0`,
                                    background: m.colorVar,
                                  }}
                                />
                              )
                            })
                          )}
                        </div>
                      </div>
                    )
                  })}
                </div>
                <div className="cxiChartFoot">
                  <span>
                    #{turns[0].turn} · {formatTokensCompact(turns[0].totalTokens)}
                  </span>
                  <span>peak +{formatTokensCompact(peakAdded)}</span>
                  <span>
                    #{turns[turns.length - 1].turn} ·{' '}
                    {formatTokensCompact(turns[turns.length - 1].totalTokens)}
                  </span>
                </div>
              </>
            )}
          </section>

          {/* Session breakdown */}
          <section className="cxiSection">
            <div className="cxiSectionHead">
              <span>Session</span>
              <small>{sessionTotal.toLocaleString()} tok</small>
            </div>
            <div className="cxiTable">
              {SESSION_META.map(({ key, label, colorVar, Icon }) => {
                const value = session[key]
                const barPct = sessionTotal > 0 ? (value / sessionTotal) * 100 : 0
                return (
                  <div key={key} className="cxiRow">
                    <Icon className="cxiRowIcon" />
                    <span className="cxiRowLabel">{label}</span>
                    <div className="cxiMicroBar" aria-hidden="true">
                      <i style={{ width: `${barPct}%`, background: colorVar }} />
                    </div>
                    <b className="cxiRowVal">{value.toLocaleString()}</b>
                    <small className="cxiRowPct">{pctLabel(value, usedDisplay)}</small>
                  </div>
                )
              })}
            </div>
          </section>

          {/* Setup & rules breakdown */}
          <section className="cxiSection">
            <div className="cxiSectionHead">
              <span>Setup &amp; rules</span>
              <small>{setupTotal.toLocaleString()} tok</small>
            </div>
            <div className="cxiTable">
              {SETUP_META.map(({ key, label, Icon }) => {
                const value = setup[key]
                const barPct = setupTotal > 0 ? (value / setupTotal) * 100 : 0
                return (
                  <div key={key} className="cxiRow">
                    <Icon className="cxiRowIcon" />
                    <span className="cxiRowLabel">{label}</span>
                    <div className="cxiMicroBar" aria-hidden="true">
                      <i style={{ width: `${barPct}%`, background: 'var(--ctx-setup)' }} />
                    </div>
                    <b className="cxiRowVal">{value.toLocaleString()}</b>
                    <small className="cxiRowPct">{pctLabel(value, usedDisplay)}</small>
                  </div>
                )
              })}
            </div>
          </section>

          {/* Largest items */}
          {data.topItems && data.topItems.length > 0 && (
            <section className="cxiSection">
              <div className="cxiSectionHead">
                <span>Largest items</span>
                <small>{data.topItems.length}</small>
              </div>
              <div className="cxiTopList">
                {data.topItems.map((item, idx) => {
                  const clickable = Boolean(
                    onOpenFile && (item.kind === 'file' || item.kind === 'rule'),
                  )
                  const Icon =
                    item.kind === 'file'
                      ? FileCode2
                      : item.kind === 'shell'
                        ? Terminal
                        : item.kind === 'rule'
                          ? BookOpen
                          : Layers
                  return (
                    <button
                      key={`${item.kind}:${item.label}:${idx}`}
                      type="button"
                      className="cxiTopRow"
                      disabled={!clickable}
                      title={item.label}
                      onClick={() => clickable && onOpenFile?.(item.label)}
                    >
                      <Icon />
                      <span className="cxiTopLabel">{item.label}</span>
                      <span className="cxiTopKind">{item.kind}</span>
                      <b>{formatTokensCompact(item.tokens)}</b>
                    </button>
                  )
                })}
              </div>
            </section>
          )}

          {/* Compaction history */}
          {data.compactionEvents && data.compactionEvents.length > 0 && (
            <section className="cxiSection">
              <div className="cxiSectionHead">
                <span>Compactions</span>
                <small>{data.compactionEvents.length}</small>
              </div>
              <div className="cxiCompList">
                {data.compactionEvents.map((evt, idx) => (
                  <CompactionDivider
                    key={`${evt.turn}-${evt.timestamp}-${idx}`}
                    beforeTokens={evt.beforeTokens}
                    afterTokens={evt.afterTokens}
                    timestamp={evt.timestamp}
                  />
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  )
}

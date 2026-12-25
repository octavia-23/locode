import { memo, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Circle,
  Copy,
  FileCode2,
  FilePenLine,
  RotateCw,
  Search,
  Square,
  Timer,
  X,
} from 'lucide-react'

export type ActivityStep = {
  id?: string
  at: number
  text: string
  kind: string
  tool?: string
  args?: unknown
  output?: string
  error?: string
  durationMs?: number
  tokens?: number
  retryCount?: number
  recovered?: boolean
  file?: string
  fileOp?: 'read' | 'edit' | 'write' | 'delete'
}

export type ActivityChecklistItem = {
  id: string
  title: string
  status: 'pending' | 'in_progress' | 'done' | 'failed'
}

export type ActivityTimelineProps = {
  steps: ActivityStep[]
  busy?: boolean
  checklist?: ActivityChecklistItem[]
  stuckReason?: string
  phaseLabel?: string
  onOpenFile?: (path: string) => void
  onRetry?: () => void
  onStop?: () => void
  maxOutputPreview?: number
}

const READ_TOOL_RE = /^(view_file|read_file|list_dir|search_code|find_files|batch_read_files)$/i

function isReadOrSearch(step: ActivityStep) {
  if (step.kind === 'error') return false
  if (step.kind === 'read' || step.kind === 'search') return true
  const tool = step.tool || /^(\w+) completed$/.exec(step.text)?.[1] || ''
  return READ_TOOL_RE.test(tool)
}

function formatDuration(ms: number) {
  if (ms < 1000) return `${Math.round(ms)}ms`
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`
  const mins = Math.floor(ms / 60_000)
  const secs = Math.round((ms % 60_000) / 1000)
  return `${mins}m ${secs}s`
}

function formatArgs(args: unknown) {
  if (args === undefined || args === null) return ''
  if (typeof args === 'string') return args
  try {
    return JSON.stringify(args, null, 2)
  } catch {
    return String(args)
  }
}

function basename(filePath: string) {
  return filePath.split(/[\\/]/).pop() || filePath
}

type TimelineNode =
  | { type: 'single'; key: string; step: ActivityStep }
  | { type: 'group'; key: string; steps: ActivityStep[]; durationMs: number; tokens: number }

function ActivityTimeline({
  steps,
  busy = false,
  checklist,
  stuckReason,
  phaseLabel,
  onOpenFile,
  onRetry,
  onStop,
  maxOutputPreview = 1600,
}: ActivityTimelineProps) {
  const [now, setNow] = useState(Date.now)
  const [expandedSteps, setExpandedSteps] = useState<Set<string>>(() => new Set())
  const [expandedGroups, setExpandedGroups] = useState<Set<string>>(() => new Set())
  const [fullOutputs, setFullOutputs] = useState<Set<string>>(() => new Set())
  const [copiedKey, setCopiedKey] = useState('')

  useEffect(() => {
    if (!busy) return
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [busy])

  const nodes = useMemo<TimelineNode[]>(() => {
    const out: TimelineNode[] = []
    let i = 0
    while (i < steps.length) {
      const step = steps[i]
      if (isReadOrSearch(step)) {
        const run: ActivityStep[] = [step]
        let j = i + 1
        while (j < steps.length && isReadOrSearch(steps[j])) {
          run.push(steps[j])
          j++
        }
        if (run.length >= 2) {
          const durationMs = run.reduce((sum, s) => sum + (s.durationMs || 0), 0)
          const tokens = run.reduce((sum, s) => sum + (s.tokens || 0), 0)
          out.push({
            type: 'group',
            key: `grp-${step.id || `${i}-${step.at}`}`,
            steps: run,
            durationMs,
            tokens,
          })
          i = j
          continue
        }
      }
      out.push({ type: 'single', key: step.id || `step-${i}-${step.at}`, step })
      i++
    }
    // Display newest first to match existing Activity dock convention
    return out.reverse()
  }, [steps])

  const touchedFiles = useMemo(() => {
    const map = new Map<string, 'read' | 'modified'>()
    for (const s of steps) {
      if (!s.file) continue
      const isMod = s.fileOp === 'edit' || s.fileOp === 'write' || s.fileOp === 'delete' || s.kind === 'patch'
      const prev = map.get(s.file)
      if (!prev || isMod) {
        map.set(s.file, isMod ? 'modified' : 'read')
      }
    }
    return Array.from(map.entries()).map(([path, mode]) => ({ path, mode }))
  }, [steps])

  const totalTokens = useMemo(
    () => steps.reduce((sum, s) => sum + (s.tokens || 0), 0),
    [steps],
  )

  const elapsedMs = steps.length
    ? Math.max(0, (busy ? now : steps[steps.length - 1].at) - steps[0].at)
    : 0

  function toggleSet(setter: React.Dispatch<React.SetStateAction<Set<string>>>, key: string) {
    setter((prev) => {
      const next = new Set(prev)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
  }

  async function copyDetail(key: string, step: ActivityStep) {
    const parts = [step.text]
    const formattedArgs = formatArgs(step.args)
    if (formattedArgs) parts.push(`Args:\n${formattedArgs}`)
    if (step.output) parts.push(`Output:\n${step.output}`)
    if (step.error) parts.push(`Error:\n${step.error}`)
    try {
      await navigator.clipboard.writeText(parts.join('\n\n'))
      setCopiedKey(key)
      window.setTimeout(() => setCopiedKey((c) => (c === key ? '' : c)), 1400)
    } catch {
      // Ignore clipboard failure
    }
  }

  function renderStep(step: ActivityStep, key: string, nested = false) {
    const hasDetails = Boolean(
      step.args !== undefined || step.output || step.error || step.tool || step.file,
    )
    const isOpen = expandedSteps.has(key)
    const formattedArgs = isOpen ? formatArgs(step.args) : ''
    const rawOutput = step.output || ''
    const isLongOutput = rawOutput.length > maxOutputPreview
    const showFull = fullOutputs.has(key)
    const displayOutput =
      isLongOutput && !showFull ? rawOutput.slice(0, maxOutputPreview) + '…' : rawOutput

    return (
      <div
        key={key}
        className={'actItem ' + step.kind + (nested ? ' nested' : '') + (isOpen ? ' open' : '')}
      >
        {!nested && <b className="actDot" aria-hidden="true" />}
        <div className="actMain">
          <div className="actHeadRow">
            {hasDetails ? (
              <button
                type="button"
                className="actToggle"
                aria-expanded={isOpen}
                onClick={() => toggleSet(setExpandedSteps, key)}
              >
                {isOpen ? <ChevronDown /> : <ChevronRight />}
                <span className="actText">{step.text}</span>
              </button>
            ) : (
              <span className="actText">{step.text}</span>
            )}

            <div className="actBadges">
              {step.retryCount && step.retryCount > 0 ? (
                <span className="actBadge warn">Retry {step.retryCount}</span>
              ) : null}
              {step.recovered && <span className="actBadge ok">Recovered</span>}
              {step.durationMs !== undefined && (
                <span className="actMetric">{formatDuration(step.durationMs)}</span>
              )}
              {step.tokens !== undefined && step.tokens > 0 && (
                <span className="actMetric">{step.tokens} tok</span>
              )}
            </div>
          </div>

          <small className="actMeta">
            {new Date(step.at).toLocaleTimeString()}
            {step.tool ? ` · ${step.tool}` : ''}
          </small>

          {isOpen && hasDetails && (
            <div className="actDetail">
              <div className="actDetailBar">
                <span>{step.tool || 'Details'}</span>
                <button type="button" onClick={() => void copyDetail(key, step)}>
                  {copiedKey === key ? <Check /> : <Copy />}
                  <span>{copiedKey === key ? 'Copied' : 'Copy'}</span>
                </button>
              </div>
              {formattedArgs && (
                <div className="actBlock">
                  <em>Input</em>
                  <pre>{formattedArgs}</pre>
                </div>
              )}
              {step.error && (
                <div className="actBlock error">
                  <em>Error</em>
                  <pre>{step.error}</pre>
                </div>
              )}
              {rawOutput && (
                <div className="actBlock">
                  <em>Output</em>
                  <pre>{displayOutput}</pre>
                  {isLongOutput && (
                    <button
                      type="button"
                      className="actExpandOut"
                      onClick={() => toggleSet(setFullOutputs, key)}
                    >
                      {showFull ? 'Show less' : `Show full output (${rawOutput.length} chars)`}
                    </button>
                  )}
                </div>
              )}
              {step.file && onOpenFile && (
                <button
                  type="button"
                  className="actFileLink"
                  onClick={() => onOpenFile(step.file!)}
                >
                  <FileCode2 />
                  <span>{step.file}</span>
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="actWrap">
      <div className="dockStats actStats">
        <Timer />
        <span>{formatDuration(elapsedMs)}</span>
        {totalTokens > 0 && <span>· {totalTokens.toLocaleString()} tok</span>}
        <span className="actCount">{steps.length} events</span>
      </div>

      {busy && phaseLabel && !stuckReason && (
        <div className="actPhase" role="status">
          <span className="runSignal" aria-hidden="true" />
          <span className="actPhaseLabel">{phaseLabel}</span>
        </div>
      )}

      {stuckReason && (
        <div className="actStuck" role="alert">
          <div className="actStuckHead">
            <AlertTriangle />
            <strong>Agent appears paused</strong>
          </div>
          <p>{stuckReason}</p>
          {(onStop || onRetry) && (
            <div className="actStuckActions">
              {onStop && (
                <button type="button" onClick={onStop}>
                  <Square />
                  <span>Stop</span>
                </button>
              )}
              {onRetry && (
                <button type="button" className="actRetryBtn" onClick={onRetry}>
                  <RotateCw />
                  <span>Retry</span>
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {checklist && checklist.length > 0 && (
        <div className="actChecklist" aria-label="Task checklist">
          <div className="actSectionTitle">Plan progress</div>
          {checklist.map((item) => (
            <div key={item.id} className={'actCheckItem ' + item.status}>
              {item.status === 'done' ? (
                <Check />
              ) : item.status === 'failed' ? (
                <X />
              ) : (
                <Circle />
              )}
              <span>{item.title}</span>
            </div>
          ))}
        </div>
      )}

      {touchedFiles.length > 0 && (
        <div className="actFiles" aria-label="Files touched">
          <div className="actSectionTitle">Files touched</div>
          <div className="actFileChips">
            {touchedFiles.map((f) => (
              <button
                key={f.path}
                type="button"
                className={'actChip ' + f.mode}
                title={f.path}
                onClick={() => onOpenFile?.(f.path)}
                disabled={!onOpenFile}
              >
                {f.mode === 'modified' ? <FilePenLine /> : <FileCode2 />}
                <span>{basename(f.path)}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {!steps.length ? (
        <p className="dockNote">Send a message to see the agent’s progress here.</p>
      ) : (
        <div className="actTimeline">
          {nodes.map((node) => {
            if (node.type === 'single') return renderStep(node.step, node.key)
            const isOpen = expandedGroups.has(node.key)
            return (
              <div key={node.key} className="actItem read group">
                <b className="actDot" aria-hidden="true" />
                <div className="actMain">
                  <button
                    type="button"
                    className="actGroupToggle"
                    aria-expanded={isOpen}
                    onClick={() => toggleSet(setExpandedGroups, node.key)}
                  >
                    {isOpen ? <ChevronDown /> : <ChevronRight />}
                    <Search />
                    <span>Read &amp; searched ({node.steps.length})</span>
                    {node.durationMs > 0 && (
                      <span className="actMetric">{formatDuration(node.durationMs)}</span>
                    )}
                    {node.tokens > 0 && <span className="actMetric">{node.tokens} tok</span>}
                  </button>
                  {isOpen && (
                    <div className="actGroupBody">
                      {node.steps.map((s, idx) =>
                        renderStep(s, `${node.key}-${s.id || idx}`, true),
                      )}
                    </div>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export default memo(ActivityTimeline)

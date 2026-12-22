import { useEffect, useRef, useState } from 'react'
import {
  ArrowUp,
  Check,
  Copy,
  CornerUpRight,
  FileCode2,
  Folder,
  GitBranch,
  GitFork,
  Minimize2,
  Pencil,
  RotateCw,
  Terminal,
  X,
} from 'lucide-react'

/* -------------------------------------------------------------------------- */
/* ContextMeter                                                               */
/* -------------------------------------------------------------------------- */

export type ContextBudget = {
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
}

export type ContextMeterProps = {
  budget: ContextBudget
  visibleFiles?: string[]
  onOpenFile?: (path: string) => void
  onCompact?: () => void
  compacting?: boolean
}

function formatK(tokens: number) {
  if (tokens >= 1000) return `${(tokens / 1000).toFixed(tokens >= 10_000 ? 0 : 1)}k`
  return String(Math.round(tokens))
}

function basename(filePath: string) {
  return filePath.split(/[\\/]/).pop() || filePath
}

export function ContextMeter({
  budget,
  visibleFiles,
  onOpenFile,
  onCompact,
  compacting = false,
}: ContextMeterProps) {
  const [open, setOpen] = useState(false)
  const wrapRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    function onDocDown(e: MouseEvent) {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false)
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDocDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDocDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const total =
    budget.maxTokens ||
    Math.max(1, budget.usedTokens + Math.max(0, budget.freeBudgetTokens))
  const pct = Math.max(0, Math.min(100, Math.round(budget.utilization * 100)))
  const seg = (val: number) => `${Math.max(0, (val / total) * 100)}%`
  const warn = Boolean(budget.overBudget || budget.shouldCompact || pct >= 85)

  return (
    <div className="ctxMeter" ref={wrapRef}>
      <button
        type="button"
        className={'ctxMeterBtn' + (warn ? ' warn' : '')}
        aria-expanded={open}
        aria-label={`Context usage ${pct}%`}
        title="Inspect context token budget"
        onClick={() => setOpen((v) => !v)}
      >
        <span className="ctxBar" aria-hidden="true">
          <i className="segSystem" style={{ width: seg(budget.systemTokens) }} />
          <i className="segTools" style={{ width: seg(budget.toolsTokens) }} />
          <i className="segHistory" style={{ width: seg(budget.historyTokens) }} />
          <i className="segWorking" style={{ width: seg(budget.workingSetTokens) }} />
        </span>
        <span className="ctxPct">{pct}%</span>
      </button>

      {open && (
        <div className="ctxPopover" role="dialog" aria-label="Context token breakdown">
          <div className="ctxPopHead">
            <strong>Context budget</strong>
            <span>
              {formatK(budget.usedTokens)} / {formatK(total)} tok
            </span>
          </div>

          <div className="ctxPopBar" aria-hidden="true">
            <i className="segSystem" style={{ width: seg(budget.systemTokens) }} />
            <i className="segTools" style={{ width: seg(budget.toolsTokens) }} />
            <i className="segHistory" style={{ width: seg(budget.historyTokens) }} />
            <i className="segWorking" style={{ width: seg(budget.workingSetTokens) }} />
          </div>

          <div className="ctxRows">
            <div className="ctxRow">
              <em className="segSystem" />
              <span>System prompt</span>
              <b>{budget.systemTokens.toLocaleString()}</b>
            </div>
            <div className="ctxRow">
              <em className="segTools" />
              <span>Tool schemas</span>
              <b>{budget.toolsTokens.toLocaleString()}</b>
            </div>
            <div className="ctxRow">
              <em className="segHistory" />
              <span>Conversation</span>
              <b>{budget.historyTokens.toLocaleString()}</b>
            </div>
            <div className="ctxRow">
              <em className="segWorking" />
              <span>Working set</span>
              <b>{budget.workingSetTokens.toLocaleString()}</b>
            </div>
            <div className="ctxRow free">
              <em />
              <span>Free budget</span>
              <b>{Math.max(0, budget.freeBudgetTokens).toLocaleString()}</b>
            </div>
          </div>

          {warn && (
            <div className="ctxWarn">
              <span>
                {budget.overBudget
                  ? 'Over budget · compaction recommended.'
                  : 'Approaching context limit.'}
              </span>
              {onCompact && (
                <button
                  type="button"
                  disabled={compacting}
                  onClick={() => onCompact()}
                >
                  <Minimize2 />
                  <span>{compacting ? 'Compacting…' : 'Compact'}</span>
                </button>
              )}
            </div>
          )}

          {visibleFiles && visibleFiles.length > 0 && (
            <div className="ctxFiles">
              <div className="ctxFilesTitle">Visible files ({visibleFiles.length})</div>
              <div className="ctxFileList">
                {visibleFiles.map((f) => (
                  <button
                    key={f}
                    type="button"
                    title={f}
                    disabled={!onOpenFile}
                    onClick={() => onOpenFile?.(f)}
                  >
                    <FileCode2 />
                    <span>{basename(f)}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

/* -------------------------------------------------------------------------- */
/* MentionPopover                                                             */
/* -------------------------------------------------------------------------- */

export type MentionCategory = 'file' | 'folder' | 'git' | 'command'

export type MentionItem = {
  id: string
  label: string
  value: string
  category: MentionCategory
  detail?: string
}

export type MentionPopoverProps = {
  open: boolean
  items: MentionItem[]
  activeIndex: number
  query?: string
  onSelect: (item: MentionItem) => void
  onHover?: (index: number) => void
  onClose?: () => void
  emptyText?: string
}

function highlightMatch(label: string, query?: string) {
  if (!query) return label
  const idx = label.toLowerCase().indexOf(query.toLowerCase())
  if (idx === -1) return label
  return (
    <>
      {label.slice(0, idx)}
      <mark>{label.slice(idx, idx + query.length)}</mark>
      {label.slice(idx + query.length)}
    </>
  )
}

function CategoryIcon({ category }: { category: MentionCategory }) {
  if (category === 'folder') return <Folder />
  if (category === 'git') return <GitBranch />
  if (category === 'command') return <Terminal />
  return <FileCode2 />
}

export function MentionPopover({
  open,
  items,
  activeIndex,
  query,
  onSelect,
  onHover,
  emptyText = 'No matches',
}: MentionPopoverProps) {
  const activeRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (open) activeRef.current?.scrollIntoView({ block: 'nearest' })
  }, [open, activeIndex])

  if (!open) return null

  return (
    <div className="mentionPop" role="listbox" aria-label="Suggestions">
      {!items.length ? (
        <div className="mentionEmpty">{emptyText}</div>
      ) : (
        items.map((item, idx) => {
          const isActive = idx === activeIndex
          return (
            <button
              key={item.id}
              type="button"
              role="option"
              aria-selected={isActive}
              className={'mentionRow' + (isActive ? ' active' : '')}
              ref={isActive ? activeRef : undefined}
              onMouseEnter={() => onHover?.(idx)}
              onMouseDown={(e) => {
                // Keep textarea focused when clicking suggestion
                e.preventDefault()
                onSelect(item)
              }}
            >
              <CategoryIcon category={item.category} />
              <span className="mentionLabel">{highlightMatch(item.label, query)}</span>
              {item.detail && <small className="mentionDetail">{item.detail}</small>}
              <em className="mentionTag">{item.category}</em>
            </button>
          )
        })
      )}
    </div>
  )
}

/* -------------------------------------------------------------------------- */
/* PromptQueueBar                                                             */
/* -------------------------------------------------------------------------- */

export type QueuedPrompt = {
  id: string
  text: string
  createdAt?: number
}

export type PromptQueueBarProps = {
  items: QueuedPrompt[]
  onRemove: (id: string) => void
  onMoveUp?: (id: string) => void
  onSendNext?: (id: string) => void
  onClearAll?: () => void
}

export function PromptQueueBar({
  items,
  onRemove,
  onMoveUp,
  onSendNext,
  onClearAll,
}: PromptQueueBarProps) {
  if (!items.length) return null

  return (
    <div className="queueBar" aria-label="Queued prompts">
      <div className="queueHead">
        <span>Queued ({items.length})</span>
        {onClearAll && items.length > 1 && (
          <button type="button" onClick={onClearAll}>
            Clear all
          </button>
        )}
      </div>
      <div className="queueList">
        {items.map((item, idx) => (
          <div key={item.id} className="queueItem">
            <span className="queueIdx">{idx + 1}</span>
            <span className="queueText" title={item.text}>
              {item.text}
            </span>
            <div className="queueActions">
              {onMoveUp && idx > 0 && (
                <button
                  type="button"
                  title="Move up"
                  aria-label="Move queued prompt up"
                  onClick={() => onMoveUp(item.id)}
                >
                  <ArrowUp />
                </button>
              )}
              {onSendNext && (
                <button
                  type="button"
                  title="Send next"
                  aria-label="Steer next"
                  onClick={() => onSendNext(item.id)}
                >
                  <CornerUpRight />
                </button>
              )}
              <button
                type="button"
                title="Remove from queue"
                aria-label="Remove queued prompt"
                onClick={() => onRemove(item.id)}
              >
                <X />
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

/* -------------------------------------------------------------------------- */
/* MessageActionBar                                                           */
/* -------------------------------------------------------------------------- */

export type MessageActionBarProps = {
  role: 'user' | 'assistant'
  text: string
  onEdit?: () => void
  onFork?: () => void
  onRegenerate?: () => void
  onCopy?: (text: string) => void
  busy?: boolean
  className?: string
}

export function MessageActionBar({
  role,
  text,
  onEdit,
  onFork,
  onRegenerate,
  onCopy,
  busy = false,
  className,
}: MessageActionBarProps) {
  const [copied, setCopied] = useState(false)

  async function handleCopy() {
    if (onCopy) {
      onCopy(text)
    } else {
      try {
        await navigator.clipboard.writeText(text)
      } catch {
        return
      }
    }
    setCopied(true)
    window.setTimeout(() => setCopied(false), 1400)
  }

  return (
    <div className={'msgActions' + (className ? ' ' + className : '')} role="toolbar" aria-label="Message actions">
      <button type="button" title="Copy message" aria-label="Copy message" onClick={() => void handleCopy()}>
        {copied ? <Check /> : <Copy />}
      </button>
      {role === 'user' && onEdit && (
        <button
          type="button"
          title="Edit and resend"
          aria-label="Edit message"
          disabled={busy}
          onClick={onEdit}
        >
          <Pencil />
        </button>
      )}
      {role === 'assistant' && onRegenerate && (
        <button
          type="button"
          title="Regenerate response"
          aria-label="Regenerate response"
          disabled={busy}
          onClick={onRegenerate}
        >
          <RotateCw />
        </button>
      )}
      {onFork && (
        <button
          type="button"
          title="Fork conversation from here"
          aria-label="Fork conversation"
          disabled={busy}
          onClick={onFork}
        >
          <GitFork />
        </button>
      )}
    </div>
  )
}

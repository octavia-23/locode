import { memo, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  AlignJustify,
  Check,
  ChevronDown,
  ChevronUp,
  Columns2,
  FileCode2,
  X,
} from 'lucide-react'

export type PatchRow = { old?: number; next?: number; kind: string; text: string }

export type PatchData = {
  added: number
  removed: number
  truncated: boolean
  rows: PatchRow[]
  hunks?: Omit<PatchHunk, 'startRow' | 'endRow'>[]
}

export type PatchHunk = {
  index: number
  startRow: number
  endRow: number
  oldStart?: number
  newStart?: number
  added: number
  removed: number
  rows: PatchRow[]
}

export type PatchViewMode = 'unified' | 'split'

export type PatchProps = {
  name?: string
  patch: PatchData
  status?: string
  defaultOpen?: boolean
  defaultView?: PatchViewMode
  onAcceptHunk?: (hunkIndex: number, hunk: PatchHunk) => void | Promise<void>
  onRejectHunk?: (hunkIndex: number, hunk: PatchHunk) => void | Promise<void>
  onAcceptAll?: () => void | Promise<void>
  onRejectAll?: () => void | Promise<void>
  hunkStatuses?: Record<number, 'accepted' | 'rejected' | 'pending'>
  busy?: boolean
}

type SplitRow = {
  left?: PatchRow
  right?: PatchRow
  leftPair?: string
  rightPair?: string
}

function highlight(text: string, pair?: string) {
  if (!pair || pair === text) return text
  let start = 0,
    tail = 0
  const length = Math.min(text.length, pair.length)
  while (start < length && text[start] === pair[start]) start++
  while (tail < length - start && text.at(-tail - 1) === pair.at(-tail - 1)) tail++
  if (start + tail < 3) return text
  return (
    <>
      {text.slice(0, start)}
      <mark>{text.slice(start, text.length - tail)}</mark>
      {text.slice(text.length - tail)}
    </>
  )
}

export function parseHunks(rows: PatchRow[], structured?: PatchData['hunks']): PatchHunk[] {
  if (structured?.length) {
    let startRow = 0
    return structured.filter((hunk) => hunk.rows.length > 0).map((hunk) => {
      const current = { ...hunk, startRow, endRow: startRow + hunk.rows.length - 1 }
      startRow += hunk.rows.length
      return current
    })
  }
  if (!rows.length) return []
  const hunks: PatchHunk[] = []
  let start = 0
  const push = (from: number, to: number) => {
    const slice = rows.slice(from, to)
    if (!slice.length) return
    let oldStart: number | undefined
    let newStart: number | undefined
    let added = 0
    let removed = 0
    for (const r of slice) {
      if (oldStart === undefined && r.old !== undefined) oldStart = r.old
      if (newStart === undefined && r.next !== undefined) newStart = r.next
      if (r.kind === '+') added++
      else if (r.kind === '-') removed++
    }
    hunks.push({
      index: hunks.length,
      startRow: from,
      endRow: to - 1,
      oldStart,
      newStart,
      added,
      removed,
      rows: slice,
    })
  }
  let lastOld: number | undefined
  let lastNew: number | undefined
  for (let i = 0; i < rows.length; i++) {
    const { old, next } = rows[i]
    if ((old !== undefined && lastOld !== undefined && old > lastOld + 1) ||
        (next !== undefined && lastNew !== undefined && next > lastNew + 1)) {
      push(start, i)
      start = i
      lastOld = undefined
      lastNew = undefined
    }
    lastOld = old ?? lastOld
    lastNew = next ?? lastNew
  }
  push(start, rows.length)
  return hunks
}

function pairRows(rows: PatchRow[]): SplitRow[] {
  const out: SplitRow[] = []
  let i = 0
  while (i < rows.length) {
    const row = rows[i]
    if (row.kind === '-') {
      const removed: PatchRow[] = []
      const added: PatchRow[] = []
      while (i < rows.length && rows[i].kind === '-') {
        removed.push(rows[i])
        i++
      }
      while (i < rows.length && rows[i].kind === '+') {
        added.push(rows[i])
        i++
      }
      const max = Math.max(removed.length, added.length)
      for (let k = 0; k < max; k++) {
        const left = removed[k]
        const right = added[k]
        out.push({
          left,
          right,
          leftPair: right?.text,
          rightPair: left?.text,
        })
      }
    } else if (row.kind === '+') {
      out.push({ right: row })
      i++
    } else {
      out.push({ left: row, right: row })
      i++
    }
  }
  return out
}

function hunkScrollTop(scroll: HTMLDivElement, hunk: HTMLDivElement) {
  const labels = scroll.querySelector<HTMLElement>('.patchSplitLabels')
  return Math.max(0, hunk.offsetTop - (labels?.offsetHeight ?? 0))
}

export const Patch = memo(function Patch({
  name,
  patch,
  status,
  defaultOpen = true,
  defaultView = 'unified',
  onAcceptHunk,
  onRejectHunk,
  onAcceptAll,
  onRejectAll,
  hunkStatuses,
  busy = false,
}: PatchProps) {
  const [open, setOpen] = useState(defaultOpen)
  const [view, setView] = useState<PatchViewMode>(defaultView)
  const [activeHunk, setActiveHunk] = useState(0)
  const scrollRef = useRef<HTMLDivElement>(null)
  const hunkRefs = useRef<Map<number, HTMLDivElement>>(new Map())

  const hunks = useMemo(() => open ? parseHunks(patch.rows, patch.hunks) : [], [open, patch.rows, patch.hunks])
  const hasHunkControls = Boolean(onAcceptHunk || onRejectHunk || hunkStatuses)
  const hasBulkControls = Boolean(onAcceptAll || onRejectAll)
  const showHunkHeaders = hunks.length > 1 || hasHunkControls

  const currentHunk = Math.min(activeHunk, Math.max(0, hunks.length - 1))
  const restoreHunk = useRef<number | null>(null)
  const normalizedName = name?.replaceAll('\\', '/') || 'File changes'
  const lastSlash = normalizedName.lastIndexOf('/')
  const fileName = normalizedName.slice(lastSlash + 1)
  const fileLocation = lastSlash > 0 ? normalizedName.slice(0, lastSlash) : ''

  useLayoutEffect(() => {
    if (!open || restoreHunk.current === null) return
    const scroll = scrollRef.current
    const hunk = hunkRefs.current.get(restoreHunk.current)
    if (scroll && hunk) scroll.scrollTop = hunkScrollTop(scroll, hunk)
    restoreHunk.current = null
  }, [open, view])

  function jumpToHunk(nextIndex: number, smooth = false) {
    if (!hunks.length) return
    const clamped = (nextIndex + hunks.length) % hunks.length
    setActiveHunk(clamped)
    const scroll = scrollRef.current
    const hunk = hunkRefs.current.get(clamped)
    if (!scroll || !hunk) return
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    scroll.scrollTo({
      top: hunkScrollTop(scroll, hunk),
      behavior: smooth && !reduceMotion ? 'smooth' : 'instant',
    })
  }

  function switchView(next: PatchViewMode) {
    if (next === view) return
    const scroll = scrollRef.current
    let visibleHunk = currentHunk
    if (scroll) {
      const active = hunkRefs.current.get(currentHunk)
      const top = scroll.scrollTop
      const activeInView = active && active.offsetTop + active.offsetHeight > top &&
        active.offsetTop < top + scroll.clientHeight
      if (!activeInView) {
        for (const [index, hunk] of hunkRefs.current) {
          if (hunkScrollTop(scroll, hunk) <= top + 1) visibleHunk = index
          else break
        }
      }
    }
    restoreHunk.current = visibleHunk
    setActiveHunk(visibleHunk)
    setView(next)
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
    const tag = (e.target as HTMLElement | null)?.tagName
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') return
    if (hunks.length <= 1 || e.ctrlKey || e.metaKey || e.shiftKey) return
    if (e.key === 'n' || e.key === 'j' || e.key === ']' || (e.altKey && e.key === 'ArrowDown')) {
      e.preventDefault()
      jumpToHunk(currentHunk + 1)
    } else if (
      e.key === 'p' ||
      e.key === 'k' ||
      e.key === '[' ||
      (e.altKey && e.key === 'ArrowUp')
    ) {
      e.preventDefault()
      jumpToHunk(currentHunk - 1)
    }
  }

  const state =
    status === 'staged' ? 'Staged' : status === 'working_tree' ? 'Working tree' : status === 'undone'
      ? 'Undone'
      : status === 'success'
        ? 'Applied'
        : status === 'permission_denied'
          ? 'Declined'
          : status
            ? 'Not applied'
            : 'Proposed'

  function renderHunkHeader(hunk: PatchHunk, hunkState?: 'accepted' | 'rejected' | 'pending') {
    return (
      <div className="patchHunkHead">
        <span className="patchHunkRange">
          @@ {hunk.oldStart !== undefined ? `-${hunk.oldStart}` : ''}
          {hunk.oldStart !== undefined && hunk.newStart !== undefined ? ' ' : ''}
          {hunk.newStart !== undefined ? `+${hunk.newStart}` : ''} @@
        </span>
        <span className="patchHunkStat">
          <b className="plus">+{hunk.added}</b>
          <b className="minus">−{hunk.removed}</b>
        </span>
        {hunkState && hunkState !== 'pending' && (
          <em className={'patchHunkBadge ' + hunkState}>
            {hunkState === 'accepted' ? 'Accepted' : 'Rejected'}
          </em>
        )}
        {(onAcceptHunk || onRejectHunk) && (
          <div className="patchHunkActions">
            {onRejectHunk && (
              <button
                type="button"
                className="patchRejectBtn"
                disabled={busy || hunkState === 'rejected'}
                title="Reject hunk"
                onClick={(e) => {
                  e.stopPropagation()
                  void onRejectHunk(hunk.index, hunk)
                }}
              >
                <X />
                <span>Reject</span>
              </button>
            )}
            {onAcceptHunk && (
              <button
                type="button"
                className="patchAcceptBtn"
                disabled={busy || hunkState === 'accepted'}
                title="Accept hunk"
                onClick={(e) => {
                  e.stopPropagation()
                  void onAcceptHunk(hunk.index, hunk)
                }}
              >
                <Check />
                <span>Accept</span>
              </button>
            )}
          </div>
        )}
      </div>
    )
  }

  return (
    <details
      className={'patch' + (view === 'split' ? ' isSplit' : '')}
      open={open}
      onToggle={(event) => {
        if (!event.currentTarget.open) restoreHunk.current = currentHunk
        setOpen(event.currentTarget.open)
      }}
    >
      <summary>
        <ChevronDown />
        <FileCode2 />
        <span className="patchFile" title={name}>
          <strong>{fileName}</strong>
          {fileLocation && <small>{fileLocation}</small>}
        </span>
        <span className="patchTotals">
          {patch.added > 0 && <b className="plus">+{patch.added}</b>}
          {patch.removed > 0 && <b className="minus">−{patch.removed}</b>}
        </span>
        <em className="patchState" data-status={status}>{state}</em>
      </summary>

      {open && (
        <div className="patchBody">
          <div className="patchBar" role="group" aria-label="Diff controls">
            <div className="patchSeg" role="group" aria-label="Diff view mode">
              <button
                type="button"
                title="Unified diff"
                aria-pressed={view === 'unified'}
                onClick={() => switchView('unified')}
              >
                <AlignJustify />
                <span>Inline</span>
              </button>
              <button
                type="button"
                title="Side-by-side diff"
                aria-pressed={view === 'split'}
                onClick={() => switchView('split')}
              >
                <Columns2 />
                <span>Split</span>
              </button>
            </div>

        {hunks.length > 1 && (
              <div className="patchNav" role="group" aria-label="Hunk navigation">
                <button
                  type="button"
                  title="Previous hunk (p)"
                  aria-label="Previous hunk"
                  onClick={(event) => jumpToHunk(currentHunk - 1, event.detail > 0)}
                >
                  <ChevronUp />
                </button>
                <span className="patchNavCount" aria-live="polite">
                  {currentHunk + 1} / {hunks.length}
                </span>
                <button
                  type="button"
                  title="Next hunk (n)"
                  aria-label="Next hunk"
                  onClick={(event) => jumpToHunk(currentHunk + 1, event.detail > 0)}
                >
                  <ChevronDown />
                </button>
              </div>
            )}

        {hasBulkControls && (
              <div className="patchBulk" role="group" aria-label="Bulk diff actions">
                {onRejectAll && (
                  <button
                    type="button"
                    className="patchRejectBtn"
                    disabled={busy}
                    onClick={() => void onRejectAll()}
                  >
                    <X />
                    <span>Reject all</span>
                  </button>
                )}
                {onAcceptAll && (
                  <button
                    type="button"
                    className="patchAcceptBtn"
                    disabled={busy}
                    onClick={() => void onAcceptAll()}
                  >
                    <Check />
                    <span>Accept all</span>
                  </button>
                )}
              </div>
            )}
          </div>

          <div
            className="patchScroll"
            ref={scrollRef}
            tabIndex={0}
            onKeyDown={handleKeyDown}
            aria-label={`Diff for ${name || 'file'}. Press n or p to jump between hunks.`}
          >
            {view === 'split' && (
              <div className="patchSplitLabels" aria-hidden="true">
                <span>Before</span>
                <span>After</span>
              </div>
            )}
            <div className={view === 'split' ? 'patchSplit' : 'patchCode'}>
              {hunks.map((hunk) => {
                const hunkState = hunkStatuses?.[hunk.index]
                const isActive = hunks.length > 1 && currentHunk === hunk.index
                return (
                  <div
                    key={hunk.index}
                    className={'patchHunk' + (isActive ? ' active' : '') + (hunkState ? ' ' + hunkState : '')}
                    aria-current={isActive || undefined}
                    onFocusCapture={() => setActiveHunk(hunk.index)}
                    ref={(el) => {
                      if (el) hunkRefs.current.set(hunk.index, el)
                      else hunkRefs.current.delete(hunk.index)
                    }}
                  >
                    {showHunkHeaders && renderHunkHeader(hunk, hunkState)}
                    {view === 'split'
                      ? pairRows(hunk.rows).map((pair, index) => (
                          <div className="patchSplitRow" key={index}>
                            <div className={'patchSplitCell' + (!pair.left ? ' empty' : pair.left.kind === '-' ? ' removed' : '')}>
                              <span className="patchLineNo">{pair.left?.old}</span>
                              <code>{pair.left && highlight(pair.left.text, pair.leftPair)}</code>
                            </div>
                            <div className={'patchSplitCell' + (!pair.right ? ' empty' : pair.right.kind === '+' ? ' added' : '')}>
                              <span className="patchLineNo">{pair.right?.next}</span>
                              <code>{pair.right && highlight(pair.right.text, pair.rightPair)}</code>
                            </div>
                          </div>
                        ))
                      : hunk.rows.map((row, index) => {
                          const previous = hunk.rows[index - 1]
                          const next = hunk.rows[index + 1]
                          let pair: string | undefined
                          if (row.kind === '-' && next?.kind === '+') pair = next.text
                          if (row.kind === '+' && previous?.kind === '-') pair = previous.text
                          return (
                            <div className={'patchLine ' + (row.kind === '+' ? 'added' : row.kind === '-' ? 'removed' : '')} key={hunk.startRow + index}>
                              <span>{row.old}</span>
                              <span>{row.next}</span>
                              <b>{row.kind}</b>
                              <code>{highlight(row.text, pair)}</code>
                            </div>
                          )
                        })}
                  </div>
                )
              })}
            </div>
          </div>
          {patch.truncated && <div className="patchGap">Large diff · partial preview</div>}
        </div>
      )}
    </details>
  )
})

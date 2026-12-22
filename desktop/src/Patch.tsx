import { Fragment, memo, useEffect, useMemo, useRef, useState } from 'react'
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

function isGap(prev: PatchRow | undefined, row: PatchRow) {
  if (!prev) return false
  if (row.old && prev.old && row.old > prev.old + 1) return true
  if (!row.old && !prev.old && row.next && prev.next && row.next > prev.next + 1) return true
  return false
}

export function parseHunks(rows: PatchRow[]): PatchHunk[] {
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
  for (let i = 1; i < rows.length; i++) {
    if (isGap(rows[i - 1], rows[i])) {
      push(start, i)
      start = i
    }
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

  const hunks = useMemo(() => parseHunks(patch.rows), [patch.rows])
  const hasHunkControls = Boolean(onAcceptHunk || onRejectHunk || hunkStatuses)
  const hasBulkControls = Boolean(onAcceptAll || onRejectAll)
  const showHunkHeaders = hunks.length > 1 || hasHunkControls

  useEffect(() => {
    setActiveHunk((idx) => (hunks.length ? Math.min(idx, hunks.length - 1) : 0))
  }, [hunks.length])

  function jumpToHunk(nextIndex: number) {
    if (!hunks.length) return
    const clamped = (nextIndex + hunks.length) % hunks.length
    setActiveHunk(clamped)
    const el = hunkRefs.current.get(clamped)
    if (el) {
      el.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
    const tag = (e.target as HTMLElement | null)?.tagName
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') return
    if (hunks.length <= 1) return
    if (e.key === 'n' || e.key === 'j' || e.key === ']' || (e.altKey && e.key === 'ArrowDown')) {
      e.preventDefault()
      jumpToHunk(activeHunk + 1)
    } else if (
      e.key === 'p' ||
      e.key === 'k' ||
      e.key === '[' ||
      (e.altKey && e.key === 'ArrowUp')
    ) {
      e.preventDefault()
      jumpToHunk(activeHunk - 1)
    }
  }

  const state =
    status === 'undone'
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
      <div className="patchHunkHead" onClick={() => setActiveHunk(hunk.index)}>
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
      onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}
    >
      <summary>
        <ChevronDown />
        <FileCode2 />
        <span title={name}>{name}</span>
        <b className="plus">+{patch.added}</b>
        <b className="minus">−{patch.removed}</b>
        <em>{state}</em>
      </summary>

      <div className="patchBar" role="toolbar" aria-label="Diff controls">
        <div className="patchSeg" role="group" aria-label="Diff view mode">
          <button
            type="button"
            title="Unified diff"
            aria-pressed={view === 'unified'}
            onClick={() => setView('unified')}
          >
            <AlignJustify />
            <span>Inline</span>
          </button>
          <button
            type="button"
            title="Side-by-side diff"
            aria-pressed={view === 'split'}
            onClick={() => setView('split')}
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
              onClick={() => jumpToHunk(activeHunk - 1)}
            >
              <ChevronUp />
            </button>
            <span className="patchNavCount">
              {activeHunk + 1}/{hunks.length}
            </span>
            <button
              type="button"
              title="Next hunk (n)"
              aria-label="Next hunk"
              onClick={() => jumpToHunk(activeHunk + 1)}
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
        {view === 'unified' ? (
          <div className="patchCode">
            {hunks.map((hunk) => {
              const hunkState = hunkStatuses?.[hunk.index]
              const isActive = hunks.length > 1 && activeHunk === hunk.index
              return (
                <div
                  key={hunk.index}
                  className={
                    'patchHunk' +
                    (isActive ? ' active' : '') +
                    (hunkState === 'accepted'
                      ? ' accepted'
                      : hunkState === 'rejected'
                        ? ' rejected'
                        : '')
                  }
                  ref={(el) => {
                    if (el) hunkRefs.current.set(hunk.index, el)
                    else hunkRefs.current.delete(hunk.index)
                  }}
                >
                  {showHunkHeaders
                    ? renderHunkHeader(hunk, hunkState)
                    : hunk.index > 0 && <div className="patchGap">···</div>}
                  {hunk.rows.map((row, i) => {
                    const prev = hunk.rows[i - 1]
                    const next = hunk.rows[i + 1]
                    const pair =
                      row.kind === '-' && next?.kind === '+'
                        ? next.text
                        : row.kind === '+' && prev?.kind === '-'
                          ? prev.text
                          : undefined
                    return (
                      <div
                        key={hunk.startRow + i}
                        className={
                          'patchLine ' +
                          (row.kind === '+' ? 'added' : row.kind === '-' ? 'removed' : '')
                        }
                      >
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
        ) : (
          <div className="patchSplit">
            {hunks.map((hunk) => {
              const hunkState = hunkStatuses?.[hunk.index]
              const isActive = hunks.length > 1 && activeHunk === hunk.index
              const pairs = pairRows(hunk.rows)
              return (
                <div
                  key={hunk.index}
                  className={
                    'patchHunk' +
                    (isActive ? ' active' : '') +
                    (hunkState === 'accepted'
                      ? ' accepted'
                      : hunkState === 'rejected'
                        ? ' rejected'
                        : '')
                  }
                  ref={(el) => {
                    if (el) hunkRefs.current.set(hunk.index, el)
                    else hunkRefs.current.delete(hunk.index)
                  }}
                >
                  {showHunkHeaders
                    ? renderHunkHeader(hunk, hunkState)
                    : hunk.index > 0 && <div className="patchGap">···</div>}
                  {pairs.map((p, idx) => (
                    <Fragment key={idx}>
                      <div className="patchSplitRow">
                        <div
                          className={
                            'patchSplitCell' +
                            (!p.left ? ' empty' : p.left.kind === '-' ? ' removed' : '')
                          }
                        >
                          <span className="patchLineNo">{p.left?.old ?? ''}</span>
                          <code>
                            {p.left ? highlight(p.left.text, p.leftPair) : ''}
                          </code>
                        </div>
                        <div
                          className={
                            'patchSplitCell' +
                            (!p.right ? ' empty' : p.right.kind === '+' ? ' added' : '')
                          }
                        >
                          <span className="patchLineNo">{p.right?.next ?? ''}</span>
                          <code>
                            {p.right ? highlight(p.right.text, p.rightPair) : ''}
                          </code>
                        </div>
                      </div>
                    </Fragment>
                  ))}
                </div>
              )
            })}
          </div>
        )}
      </div>

      {patch.truncated && <div className="patchGap">Large diff · partial preview</div>}
    </details>
  )
})

import { useEffect, useMemo, useRef, useState } from 'react'
import { CornerDownLeft, Search } from 'lucide-react'

export type PaletteGroup =
  | 'Workspace'
  | 'Editor'
  | 'Git'
  | 'Terminal'
  | 'Chat'
  | 'Model'
  | 'View'
  | (string & {})

export type PaletteCommand = {
  id: string
  label: string
  group: PaletteGroup
  description?: string
  shortcut?: string
  keywords?: string[]
  disabled?: boolean
  run?: () => void
}

export type CommandPaletteProps = {
  open: boolean
  commands: PaletteCommand[]
  onClose: () => void
  onRun?: (id: string) => void
  placeholder?: string
  recentIds?: string[]
}

const GROUP_ORDER = ['Recent', 'Workspace', 'Editor', 'Git', 'Terminal', 'Chat', 'Model', 'View']

type MatchResult = {
  score: number
  positions: number[]
}

function fuzzyScore(text: string, query: string): MatchResult | null {
  const haystack = text.toLowerCase()
  const needle = query.toLowerCase()
  if (!needle) return { score: 0, positions: [] }

  // Direct substring bonus
  const subIdx = haystack.indexOf(needle)
  if (subIdx !== -1) {
    const positions: number[] = []
    for (let i = 0; i < needle.length; i++) positions.push(subIdx + i)
    const boundaryBonus = subIdx === 0 || /[\s\-_/.:]/.test(haystack[subIdx - 1]) ? 40 : 15
    const exactBonus = haystack === needle ? 50 : 0
    return { score: 100 + boundaryBonus + exactBonus - subIdx, positions }
  }

  // Ordered subsequence match
  let qi = 0
  let score = 0
  let prev = -2
  const positions: number[] = []
  for (let hi = 0; hi < haystack.length && qi < needle.length; hi++) {
    if (haystack[hi] === needle[qi]) {
      positions.push(hi)
      if (hi === prev + 1) score += 14
      else if (hi === 0 || /[\s\-_/.:]/.test(haystack[hi - 1])) score += 10
      else score += 3
      prev = hi
      qi++
    }
  }
  if (qi < needle.length) return null
  return { score: score - Math.max(0, haystack.length - needle.length) * 0.15, positions }
}

function renderHighlighted(text: string, positions: number[]) {
  if (!positions.length) return text
  const set = new Set(positions)
  const parts: React.ReactNode[] = []
  let i = 0
  while (i < text.length) {
    const hit = set.has(i)
    let j = i + 1
    while (j < text.length && set.has(j) === hit) j++
    const slice = text.slice(i, j)
    parts.push(hit ? <mark key={i}>{slice}</mark> : slice)
    i = j
  }
  return parts
}

function groupRank(group: string) {
  const idx = GROUP_ORDER.indexOf(group)
  return idx === -1 ? GROUP_ORDER.length : idx
}

export default function CommandPalette({
  open,
  commands,
  onClose,
  onRun,
  placeholder = 'Type a command…',
  recentIds,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('')
  const [activeIndex, setActiveIndex] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const itemRefs = useRef<Map<number, HTMLButtonElement>>(new Map())
  const previousFocusRef = useRef<HTMLElement | null>(null)

  const recentRank = useMemo(() => {
    const map = new Map<string, number>()
    recentIds?.forEach((id, i) => {
      if (!map.has(id)) map.set(id, i)
    })
    return map
  }, [recentIds])

  type Entry = {
    command: PaletteCommand
    displayGroup: string
    score: number
    positions: number[]
    recentPos: number
  }

  const entries = useMemo<Entry[]>(() => {
    const trimmed = query.trim()
    const out: Entry[] = []

    for (const command of commands) {
      const recentPos = recentRank.has(command.id) ? recentRank.get(command.id)! : Infinity
      if (!trimmed) {
        out.push({
          command,
          displayGroup: recentPos !== Infinity ? 'Recent' : command.group,
          score: 0,
          positions: [],
          recentPos,
        })
        continue
      }

      const labelMatch = fuzzyScore(command.label, trimmed)
      const groupMatch = fuzzyScore(command.group, trimmed)
      const descMatch = command.description ? fuzzyScore(command.description, trimmed) : null
      const kwMatch = command.keywords?.length
        ? command.keywords
            .map((k) => fuzzyScore(k, trimmed))
            .filter((m): m is MatchResult => m !== null)
            .sort((a, b) => b.score - a.score)[0] || null
        : null

      const best = Math.max(
        labelMatch ? labelMatch.score + 25 : -Infinity,
        groupMatch ? groupMatch.score : -Infinity,
        descMatch ? descMatch.score - 5 : -Infinity,
        kwMatch ? kwMatch.score + 5 : -Infinity,
      )
      if (best === -Infinity) continue

      out.push({
        command,
        displayGroup: command.group,
        score: best + (recentPos !== Infinity ? 4 : 0),
        positions: labelMatch?.positions || [],
        recentPos,
      })
    }

    if (!trimmed) {
      out.sort((a, b) => {
        if (a.displayGroup === 'Recent' && b.displayGroup === 'Recent') {
          return a.recentPos - b.recentPos
        }
        const gr = groupRank(a.displayGroup) - groupRank(b.displayGroup)
        if (gr !== 0) return gr
        if (a.displayGroup !== b.displayGroup) return a.displayGroup.localeCompare(b.displayGroup)
        return a.command.label.localeCompare(b.command.label)
      })
    } else {
      out.sort((a, b) => b.score - a.score || a.command.label.localeCompare(b.command.label))
    }

    return out
  }, [commands, query, recentRank])

  useEffect(() => {
    if (open) {
      previousFocusRef.current = document.activeElement as HTMLElement | null
      setQuery('')
      const firstEnabled = entries.findIndex((e) => !e.command.disabled)
      setActiveIndex(firstEnabled === -1 ? 0 : firstEnabled)
      requestAnimationFrame(() => inputRef.current?.focus())
    } else if (previousFocusRef.current) {
      previousFocusRef.current.focus?.()
      previousFocusRef.current = null
    }
    // Only run on open transition
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  useEffect(() => {
    if (!open) return
    const firstEnabled = entries.findIndex((e) => !e.command.disabled)
    setActiveIndex(firstEnabled === -1 ? 0 : firstEnabled)
  }, [query, entries.length, open])

  useEffect(() => {
    if (!open) return
    itemRefs.current.get(activeIndex)?.scrollIntoView({ block: 'nearest' })
  }, [activeIndex, open])

  if (!open) return null

  function findNextEnabled(start: number, delta: number) {
    if (!entries.length) return -1
    for (let step = 1; step <= entries.length; step++) {
      const idx = (start + delta * step + entries.length) % entries.length
      if (!entries[idx].command.disabled) return idx
    }
    return -1
  }

  function findEdgeEnabled(fromEnd: boolean) {
    if (fromEnd) {
      for (let i = entries.length - 1; i >= 0; i--) {
        if (!entries[i].command.disabled) return i
      }
    } else {
      for (let i = 0; i < entries.length; i++) {
        if (!entries[i].command.disabled) return i
      }
    }
    return -1
  }

  function execute(entry?: Entry) {
    if (!entry || entry.command.disabled) return
    const cmd = entry.command
    onClose()
    onRun?.(cmd.id)
    cmd.run?.()
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (e.key === 'Escape') {
      e.preventDefault()
      onClose()
    } else if (e.key === 'ArrowDown') {
      e.preventDefault()
      const next = findNextEnabled(activeIndex, 1)
      if (next !== -1) setActiveIndex(next)
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      const prev = findNextEnabled(activeIndex, -1)
      if (prev !== -1) setActiveIndex(prev)
    } else if (e.key === 'Home') {
      e.preventDefault()
      const first = findEdgeEnabled(false)
      if (first !== -1) setActiveIndex(first)
    } else if (e.key === 'End') {
      e.preventDefault()
      const last = findEdgeEnabled(true)
      if (last !== -1) setActiveIndex(last)
    } else if (e.key === 'Enter') {
      e.preventDefault()
      execute(entries[activeIndex])
    }
  }

  const trimmed = query.trim()
  const activeEntry = entries[activeIndex]
  const activeOptionId = activeEntry ? `cmd-opt-${activeEntry.command.id}` : undefined

  return (
    <div
      className="paletteOverlay"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div
        className="paletteDialog"
        role="dialog"
        aria-modal="true"
        aria-label="Command palette"
        onKeyDown={handleKeyDown}
      >
        <div className="paletteSearch">
          <Search />
          <input
            ref={inputRef}
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-autocomplete="list"
            aria-controls="palette-listbox"
            aria-activedescendant={activeOptionId}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={placeholder}
            spellCheck={false}
            autoComplete="off"
          />
          <kbd>Esc</kbd>
        </div>

        <div className="paletteList" id="palette-listbox" role="listbox" aria-label="Commands">
          {!entries.length ? (
            <div className="paletteEmpty">
              {trimmed ? `No commands matching “${trimmed}”` : 'No commands available.'}
            </div>
          ) : (
            entries.map((entry, idx) => {
              const showHeader =
                !trimmed && (idx === 0 || entries[idx - 1].displayGroup !== entry.displayGroup)
              const isActive = idx === activeIndex && !entry.command.disabled
              return (
                <div key={entry.command.id}>
                  {showHeader && <div className="paletteGroup">{entry.displayGroup}</div>}
                  <button
                    type="button"
                    id={`cmd-opt-${entry.command.id}`}
                    role="option"
                    aria-selected={isActive}
                    disabled={entry.command.disabled}
                    className={'paletteItem' + (isActive ? ' active' : '')}
                    ref={(el) => {
                      if (el) itemRefs.current.set(idx, el)
                      else itemRefs.current.delete(idx)
                    }}
                    onMouseEnter={() => {
                      if (!entry.command.disabled) setActiveIndex(idx)
                    }}
                    onClick={() => execute(entry)}
                  >
                    <span className="paletteItemMain">
                      <span className="paletteItemLabel">
                        {renderHighlighted(entry.command.label, entry.positions)}
                      </span>
                      {entry.command.description && (
                        <small className="paletteItemDesc">{entry.command.description}</small>
                      )}
                    </span>
                    <span className="paletteItemMeta">
                      {trimmed && <em className="paletteItemGroup">{entry.command.group}</em>}
                      {entry.command.shortcut && <kbd>{entry.command.shortcut}</kbd>}
                      {isActive && <CornerDownLeft className="paletteEnter" />}
                    </span>
                  </button>
                </div>
              )
            })
          )}
        </div>
      </div>
    </div>
  )
}

import { useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { MessageSquare, Pin, Search } from 'lucide-react'

type SearchableChat = {
  id: string
  title: string
  pinned?: boolean
  archived?: boolean
  messages: { text: string }[]
}

export default function ChatSearch<T extends SearchableChat>({
  chats,
  busy,
  onSelect,
}: {
  chats: T[]
  busy: boolean
  onSelect: (chat: T) => void
}) {
  const listId = useId()
  const activeRow = useRef<HTMLButtonElement>(null)
  const [query, setQuery] = useState('')
  const [highlightedId, setHighlightedId] = useState('')
  const matches = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (!needle) return chats
    return chats.filter((chat) =>
      (typeof chat.title === 'string' && chat.title.toLowerCase().includes(needle)) ||
      chat.messages.some(({ text }) => typeof text === 'string' && text.toLowerCase().includes(needle)),
    )
  }, [chats, query])
  const activeIndex = Math.max(0, matches.findIndex(({ id }) => id === highlightedId))
  const selected = busy ? undefined : matches[activeIndex]
  const optionId = (id: string) => listId + '-' + id

  useLayoutEffect(() => {
    activeRow.current?.scrollIntoView({ block: 'nearest' })
  }, [selected?.id])

  function navigate(event: KeyboardEvent<HTMLInputElement>) {
    if (!selected || event.nativeEvent.isComposing) return
    if (event.key === 'Enter') {
      event.preventDefault()
      onSelect(selected)
      return
    }
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    const delta = event.key === 'ArrowDown' ? 1 : -1
    setHighlightedId(matches[(activeIndex + delta + matches.length) % matches.length].id)
  }

  return (
    <>
      {busy && (
        <p className="busySearchHint">Agent is running — stop it before switching conversations.</p>
      )}
      <div className="chatSearchField">
        <Search size={16} aria-hidden="true" />
        <input
          data-dialog-focus
          role="combobox"
          aria-label="Search chats"
          aria-autocomplete="list"
          aria-expanded="true"
          aria-controls={listId}
          aria-activedescendant={selected && optionId(selected.id)}
          placeholder="Search by title or message…"
          value={query}
          onChange={(event) => {
            setQuery(event.target.value)
            setHighlightedId('')
          }}
          onKeyDown={navigate}
        />
      </div>
      <div className="chatSearchResults" id={listId} role="listbox" aria-label="Matching chats">
        {matches.map((chat) => {
          const active = selected?.id === chat.id
          return (
            <button
              key={chat.id}
              ref={active ? activeRow : undefined}
              id={optionId(chat.id)}
              type="button"
              role="option"
              aria-selected={active}
              className="searchResultRow"
              disabled={busy}
              tabIndex={-1}
              onPointerMove={(event) => {
                if (event.pointerType === 'mouse' && !busy && !active) setHighlightedId(chat.id)
              }}
              onClick={() => onSelect(chat)}
            >
              {chat.pinned ? <Pin size={14} /> : <MessageSquare size={14} />}
              <span>{chat.title}</span>
              {chat.archived && <small>Archived</small>}
            </button>
          )
        })}
      </div>
      {matches.length === 0 && <p className="chatSearchEmpty" role="status">No matching chats.</p>}
    </>
  )
}

import {
  type KeyboardEvent,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  forwardRef,
} from 'react'
import { Terminal } from '@xterm/xterm'
import { FitAddon } from '@xterm/addon-fit'
import { invoke } from '@tauri-apps/api/core'
import {
  AlertCircle,
  Eraser,
  Maximize2,
  MessageSquarePlus,
  Minimize2,
  Minus,
  Plus,
  RotateCw,
  SquareTerminal,
  X,
} from 'lucide-react'
import { request, streams } from './bridge'
import '@xterm/xterm/css/xterm.css'

export type ShellProfile = {
  id: string
  label: string
  available?: boolean
}

export type TerminalTab = {
  id: string
  title: string
  shell?: string
  status?: string
}

export type ShellProps = {
  cwd: string
  visible: boolean
  hide: () => void
  close: () => void
  terminals?: TerminalTab[]
  activeTerminalId?: string
  onNewTerminal?: (shell?: string) => void
  onCloseTerminal?: (id: string) => void
  onSelectTerminal?: (id: string) => void
  shells?: ShellProfile[]
  selectedShell?: string
  onSelectShell?: (shellId: string) => void
  onSendToAgent?: (text: string, mode?: 'selection' | 'error') => void
}

const DEFAULT_SHELLS: ShellProfile[] = [
  { id: 'powershell', label: 'PowerShell', available: true },
]

type PaneHandle = {
  clear: () => void
  focus: () => void
  fit: () => void
  restart: () => void
  getSelection: () => string
  getTail: (maxLines?: number) => string
}

type PaneProps = {
  id: string
  cwd: string
  shell?: string
  active: boolean
  visible: boolean
  large: boolean
  onStatus: (id: string, status: string) => void
  onSelection: (id: string, hasSelection: boolean) => void
}

function readTail(term: Terminal, maxLines = 40) {
  const buf = term.buffer.active
  const lines: string[] = []
  const end = buf.baseY + buf.cursorY
  for (let i = end; i >= 0 && lines.length < maxLines; i--) {
    const line = buf.getLine(i)?.translateToString(true) ?? ''
    if (line.trim().length > 0 || lines.length > 0) {
      lines.unshift(line)
    }
  }
  while (lines.length && !lines[0].trim()) lines.shift()
  return lines.join('\n').trim()
}

const TerminalPane = forwardRef<PaneHandle, PaneProps>(function TerminalPane(
  { id, cwd, shell, active, visible, large, onStatus, onSelection },
  ref,
) {
  const mount = useRef<HTMLDivElement>(null)
  const instance = useRef<Terminal | undefined>(undefined)
  const fitRef = useRef<FitAddon | undefined>(undefined)
  const [generation, setGeneration] = useState(0)

  const onStatusRef = useRef(onStatus)
  const onSelectionRef = useRef(onSelection)
  const activeRef = useRef(active)
  const visibleRef = useRef(visible)
  onStatusRef.current = onStatus
  onSelectionRef.current = onSelection
  activeRef.current = active
  visibleRef.current = visible

  useImperativeHandle(
    ref,
    () => ({
      clear: () => {
        instance.current?.clear()
        instance.current?.focus()
      },
      focus: () => {
        instance.current?.focus()
      },
      fit: () => {
        if (mount.current?.clientWidth) fitRef.current?.fit()
      },
      restart: () => {
        setGeneration((g) => g + 1)
      },
      getSelection: () => instance.current?.getSelection() ?? '',
      getTail: (maxLines = 40) => (instance.current ? readTail(instance.current, maxLines) : ''),
    }),
    [],
  )

  useEffect(() => {
    const session = crypto.randomUUID()
    const term = new Terminal({
      cursorBlink: true,
      fontSize: 13,
      fontFamily: 'Cascadia Mono, Consolas, monospace',
      lineHeight: 1.24,
      scrollback: 5000,
      theme: {
        background: '#171619',
        foreground: '#e8e5df',
        cursor: '#ff8854',
        selectionBackground: '#51423b',
        blue: '#89b8ff',
        green: '#83d6a0',
        red: '#ff9284',
        yellow: '#ffc681',
      },
    })
    instance.current = term
    const fit = new FitAddon()
    fitRef.current = fit
    term.loadAddon(fit)
    term.open(mount.current!)
    if (mount.current?.clientWidth) fit.fit()

    let alive = true,
      ready = false
    const post = (op: string, data?: string) =>
      invoke('request', {
        message: { type: 'terminal', op, session, data, cols: term.cols, rows: term.rows },
      }).catch(() => {
        if (alive) onStatusRef.current(id, 'Disconnected')
      })

    const observer = new ResizeObserver(() => {
      if (mount.current?.clientWidth) fit.fit()
    })
    observer.observe(mount.current!)

    const selDisposable = term.onSelectionChange(() => {
      onSelectionRef.current(id, term.hasSelection())
    })
    term.onResize(() => {
      if (ready) void post('resize')
    })
    term.onData((data) => {
      if (ready) void post('write', data)
    })
    term.attachCustomKeyEventHandler((e) => {
      if (e.type === 'keydown' && e.ctrlKey && e.key.toLowerCase() === 'c' && term.hasSelection()) {
        void navigator.clipboard.writeText(term.getSelection()).catch(() => {})
        return false
      }
      return true
    })

    streams.set(session, (event) => {
      if (event.text) term.write(event.text)
      if (event.exitCode !== undefined) {
        ready = false
        onStatusRef.current(id, 'Exited · ' + event.exitCode)
      }
    })

    onStatusRef.current(id, 'Starting…')
    const startPayload: Record<string, unknown> = {
      type: 'terminal',
      op: 'start',
      session,
      cwd,
      cols: term.cols,
      rows: term.rows,
    }
    if (shell) startPayload.shell = shell

    void request<{ ok: boolean; session: string; pid: number }>(startPayload)
      .then((res) => {
        if (!alive) {
          void post('close')
          return
        }
        if (!res || res.ok === false) {
          onStatusRef.current(id, 'Failed')
          term.writeln('Failed to start terminal session.')
          return
        }
        ready = true
        void post('resize')
        onStatusRef.current(id, 'Running')
        if (activeRef.current && visibleRef.current) term.focus()
      })
      .catch((e) => {
        if (alive) {
          onStatusRef.current(id, 'Failed')
          term.writeln(String(e))
        }
      })

    return () => {
      alive = false
      selDisposable.dispose()
      observer.disconnect()
      streams.delete(session)
      fitRef.current = undefined
      instance.current = undefined
      void post('close')
      term.dispose()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, cwd, shell, generation])

  useEffect(() => {
    if (!active || !visible) return
    const frame = requestAnimationFrame(() => {
      if (mount.current?.clientWidth) fitRef.current?.fit()
      instance.current?.focus()
    })
    return () => cancelAnimationFrame(frame)
  }, [active, visible, large])

  return <div className="shellPane" ref={mount} hidden={!active} />
})

export default function Shell({
  cwd,
  visible,
  hide,
  close,
  terminals,
  activeTerminalId,
  onNewTerminal,
  onCloseTerminal,
  onSelectTerminal,
  shells,
  selectedShell,
  onSelectShell,
  onSendToAgent,
}: ShellProps) {
  const [large, expand] = useState(false)
  const [statuses, setStatuses] = useState<Record<string, string>>({})
  const [selections, setSelections] = useState<Record<string, boolean>>({})
  const [localShell, setLocalShell] = useState<string>(selectedShell || 'powershell')
  const paneRefs = useRef<Map<string, PaneHandle>>(new Map())
  const tabButtonRefs = useRef<Map<string, HTMLButtonElement>>(new Map())

  useEffect(() => {
    if (selectedShell) setLocalShell(selectedShell)
  }, [selectedShell])

  const shellOptions = useMemo(() => {
    if (shells && shells.length > 0) return shells
    return DEFAULT_SHELLS
  }, [shells])

  const effectiveShell = selectedShell || localShell || shellOptions[0]?.id || 'powershell'

  const effectiveTabs: TerminalTab[] = useMemo(() => {
    if (terminals && terminals.length > 0) return terminals
    return [{ id: 'default', title: shellOptions.find((s) => s.id === effectiveShell)?.label || 'PowerShell', shell: effectiveShell }]
  }, [terminals, shellOptions, effectiveShell])

  const activeId = useMemo(() => {
    if (activeTerminalId && effectiveTabs.some((t) => t.id === activeTerminalId)) {
      return activeTerminalId
    }
    return effectiveTabs[0].id
  }, [activeTerminalId, effectiveTabs])

  const activeTab = effectiveTabs.find((t) => t.id === activeId) || effectiveTabs[0]
  const activeStatus = statuses[activeId] || activeTab?.status || 'Starting…'
  const activeHasSelection = Boolean(selections[activeId])
  const showTabBar = Boolean(terminals && terminals.length > 0)
  const showShellSelect = shellOptions.length > 1 || Boolean(onSelectShell)

  const handleStatus = useCallback((id: string, status: string) => {
    setStatuses((prev) => (prev[id] === status ? prev : { ...prev, [id]: status }))
  }, [])

  const handleSelection = useCallback((id: string, hasSel: boolean) => {
    setSelections((prev) => (prev[id] === hasSel ? prev : { ...prev, [id]: hasSel }))
  }, [])

  function handleShellChange(nextShell: string) {
    setLocalShell(nextShell)
    onSelectShell?.(nextShell)
  }

  function sendSelection() {
    if (!onSendToAgent) return
    const text = paneRefs.current.get(activeId)?.getSelection().trim()
    if (text) onSendToAgent(text, 'selection')
  }

  function explainError() {
    if (!onSendToAgent) return
    const pane = paneRefs.current.get(activeId)
    if (!pane) return
    const text = pane.getSelection().trim() || pane.getTail(40)
    if (text) onSendToAgent(text, 'error')
  }

  function handleTabKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (
      event.key !== 'ArrowLeft' &&
      event.key !== 'ArrowRight' &&
      event.key !== 'Home' &&
      event.key !== 'End'
    ) {
      return
    }
    event.preventDefault()
    const last = effectiveTabs.length - 1
    const nextIdx =
      event.key === 'Home'
        ? 0
        : event.key === 'End'
          ? last
          : event.key === 'ArrowRight'
            ? (index + 1) % effectiveTabs.length
            : (index - 1 + effectiveTabs.length) % effectiveTabs.length
    const nextTab = effectiveTabs[nextIdx]
    if (!nextTab) return
    onSelectTerminal?.(nextTab.id)
    tabButtonRefs.current.get(nextTab.id)?.focus()
  }

  return (
    <div
      className={'shellDock' + (large ? ' large' : '') + (showTabBar ? ' hasTabs' : '')}
      hidden={!visible}
    >
      <div className="shellBar">
        <SquareTerminal />
        {showShellSelect ? (
          <select
            className="shellSelect"
            aria-label="Shell profile"
            value={effectiveShell}
            onChange={(e) => handleShellChange(e.target.value)}
          >
            {shellOptions.map((s) => (
              <option key={s.id} value={s.id} disabled={s.available === false}>
                {s.label}
                {s.available === false ? ' (unavailable)' : ''}
              </option>
            ))}
          </select>
        ) : (
          <strong className="shellLabel">{shellOptions[0]?.label || 'PowerShell'}</strong>
        )}

        <span title={cwd}>{cwd}</span>
        <small>{activeStatus}</small>

        {onSendToAgent && (
          <>
            {activeHasSelection && (
              <button
                type="button"
                className="shellActionBtn"
                title="Send selection to agent"
                onClick={sendSelection}
              >
                <MessageSquarePlus />
                <span>Send to agent</span>
              </button>
            )}
            <button
              type="button"
              className="shellActionBtn"
              title="Explain recent terminal output or error"
              onClick={explainError}
            >
              <AlertCircle />
              <span>Explain</span>
            </button>
          </>
        )}

        {activeStatus !== 'Running' && activeStatus !== 'Starting…' && (
          <button
            type="button"
            title="Restart terminal"
            onClick={() => paneRefs.current.get(activeId)?.restart()}
          >
            <RotateCw />
          </button>
        )}
        <button
          type="button"
          title="Clear terminal"
          onClick={() => paneRefs.current.get(activeId)?.clear()}
        >
          <Eraser />
        </button>
        {onNewTerminal && (
          <button
            type="button"
            title="New terminal tab"
            onClick={() => onNewTerminal(effectiveShell)}
          >
            <Plus />
          </button>
        )}
        <button
          type="button"
          title={large ? 'Restore size' : 'Expand terminal'}
          onClick={() => expand(!large)}
        >
          {large ? <Minimize2 /> : <Maximize2 />}
        </button>
        <button type="button" title="Hide terminal" onClick={hide}>
          <Minus />
        </button>
        <button type="button" title="End terminal session" onClick={close}>
          <X />
        </button>
      </div>

      {showTabBar && (
        <div className="shellTabs" role="tablist" aria-label="Terminal sessions">
          {effectiveTabs.map((t, index) => {
            const isActive = t.id === activeId
            const tabStatus = statuses[t.id] || t.status
            return (
              <div
                key={t.id}
                className={'shellTab' + (isActive ? ' active' : '')}
              >
                <button
                  ref={(el) => {
                    if (el) tabButtonRefs.current.set(t.id, el)
                    else tabButtonRefs.current.delete(t.id)
                  }}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  tabIndex={isActive ? 0 : -1}
                  className="shellTabLabel"
                  onClick={() => onSelectTerminal?.(t.id)}
                  onKeyDown={(e) => handleTabKeyDown(e, index)}
                  title={tabStatus ? `${t.title} · ${tabStatus}` : t.title}
                >
                  <SquareTerminal />
                  <span>{t.title}</span>
                  {tabStatus && tabStatus !== 'Running' && tabStatus !== 'Starting…' && (
                    <small>{tabStatus}</small>
                  )}
                </button>
                {onCloseTerminal && effectiveTabs.length > 1 && (
                  <button
                    type="button"
                    className="shellTabClose"
                    title={`Close ${t.title}`}
                    aria-label={`Close ${t.title}`}
                    onClick={(e) => {
                      e.stopPropagation()
                      onCloseTerminal(t.id)
                    }}
                  >
                    <X />
                  </button>
                )}
              </div>
            )
          })}
          {onNewTerminal && (
            <button
              type="button"
              className="shellNewBtn"
              title="New terminal"
              aria-label="New terminal"
              onClick={() => onNewTerminal(effectiveShell)}
            >
              <Plus />
            </button>
          )}
        </div>
      )}

      <div className="shellBody">
        {effectiveTabs.map((t) => (
          <TerminalPane
            key={t.id}
            id={t.id}
            cwd={cwd}
            shell={t.shell}
            active={t.id === activeId}
            visible={visible}
            large={large}
            onStatus={handleStatus}
            onSelection={handleSelection}
            ref={(handle) => {
              if (handle) paneRefs.current.set(t.id, handle)
              else paneRefs.current.delete(t.id)
            }}
          />
        ))}
      </div>
    </div>
  )
}

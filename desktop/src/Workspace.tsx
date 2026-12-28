import { lazy, memo, Suspense, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft,
  ChevronRight,
  ExternalLink,
  Eye,
  EyeOff,
  File,
  FileCode2,
  FilePlus,
  Files,
  Folder,
  FolderOpen,
  FolderPlus,
  Gauge,
  GitBranch,
  GitCompare,
  Maximize2,
  Minimize2,
  Pencil,
  Pin,
  PinOff,
  Redo2,
  RefreshCw,
  Replace,
  Search,
  SquareTerminal,
  Trash2,
  Undo2,
  X,
  Zap,
  Check,
  Activity,
} from 'lucide-react'
import {
  BridgeError,
  changesApi,
  contextApi,
  gitApi,
  terminalApi,
  vectorApi,
  workspaceApi,
  type ReplaceResult,
  type SearchResult,
  type VectorChunkHit,
  type VectorIndexStatus,
  type WorkspaceEntry,
} from './bridge'
import { Patch, parseHunks, type PatchData, type PatchHunk } from './Patch'
import type { CodeImageData, CodeProps, CodeSaveMeta } from './Code'
import type { ShellProfile, ShellProps, TerminalTab } from './Shell'
import GitPanel, {
  type GitBranchItem,
  type GitCommitItem,
  type GitStashItem,
  type GitStatusData,
} from './GitPanel'
import ActivityTimeline, { type ActivityChecklistItem, type ActivityStep } from './ActivityTimeline'
import ContextInspector, { type ContextInspectorData } from './ContextInspector'
import './workspace.css'

const Code = lazy(() => import('./Code'))
const LazyShell = lazy(() => import('./Shell'))

/**
 * Backward-compatible Shell wrapper that automatically fetches available
 * shell profiles via `terminalApi.profiles()`, manages live multi-terminal tabs
 * when uncontrolled, and surfaces detected listening dev-server ports.
 */
export function Shell(props: ShellProps) {
  const [detected, setDetected] = useState<ShellProfile[] | undefined>(undefined)
  const [selectedShell, setSelectedShell] = useState<string>(props.selectedShell || 'powershell')
  const [localTabs, setLocalTabs] = useState<TerminalTab[]>(() => [
    { id: 'term-1', title: 'Terminal 1', shell: props.selectedShell },
  ])
  const [localActiveId, setLocalActiveId] = useState('term-1')
  const nextTabNumRef = useRef(2)
  const [ports, setPorts] = useState<Array<{ port: number; process?: string; pid?: number }>>([])
  const [checkingPorts, setCheckingPorts] = useState(false)

  useEffect(() => {
    if (props.selectedShell) setSelectedShell(props.selectedShell)
  }, [props.selectedShell])

  useEffect(() => {
    if (props.shells || !props.visible) return
    let live = true
    terminalApi
      .profiles()
      .then((list) => {
        if (!live || !Array.isArray(list)) return
        const mapped: ShellProfile[] = list.map((p: any) => ({
          id: String(p.id || p.name || 'powershell'),
          label: String(p.label || p.name || p.id || 'Shell'),
          available: p.available !== false,
        }))
        if (mapped.length) {
          setDetected(mapped)
          setSelectedShell((curr) =>
            mapped.some((m) => m.id === curr && m.available !== false)
              ? curr
              : mapped.find((m) => m.available !== false)?.id || curr,
          )
        }
      })
      .catch(() => {})
    return () => {
      live = false
    }
  }, [props.shells, props.visible])

  const refreshPorts = useCallback(async () => {
    if (!props.visible) return
    setCheckingPorts(true)
    try {
      const list = await terminalApi.ports()
      if (!Array.isArray(list)) {
        setPorts([])
        return
      }
      const seen = new Set<number>()
      const out: Array<{ port: number; process?: string; pid?: number }> = []
      for (const item of list as any[]) {
        const port = Number(item?.port)
        if (!Number.isFinite(port) || port <= 0 || seen.has(port)) continue
        seen.add(port)
        out.push({
          port,
          process: typeof item?.process === 'string' ? item.process : typeof item?.name === 'string' ? item.name : undefined,
          pid: typeof item?.pid === 'number' ? item.pid : undefined,
        })
      }
      out.sort((a, b) => a.port - b.port)
      setPorts(out.slice(0, 8))
    } catch {
      // Ignore port scan failures silently
    } finally {
      setCheckingPorts(false)
    }
  }, [props.cwd, props.visible])

  useEffect(() => {
    if (!props.visible) return
    void refreshPorts()
    const timer = window.setInterval(() => void refreshPorts(), 15000)
    return () => window.clearInterval(timer)
  }, [props.visible, refreshPorts])

  const availableShells = props.shells ?? detected
  const shellLabel = (shellId?: string) =>
    availableShells?.find((s) => s.id === shellId)?.label || shellId || 'Shell'

  const isControlledTabs = Boolean(props.terminals)
  const effectiveTabs = props.terminals ?? localTabs
  const effectiveActiveId = props.activeTerminalId ?? localActiveId
  const effectiveSelectedShell = props.selectedShell ?? selectedShell

  const handleNewTerminal = useCallback(
    (shell?: string) => {
      if (props.onNewTerminal) {
        props.onNewTerminal(shell)
        return
      }
      const nextNum = nextTabNumRef.current++
      const id = `term-${nextNum}`
      const targetShell = shell || effectiveSelectedShell
      const tab: TerminalTab = {
        id,
        title: `${shellLabel(targetShell)} ${nextNum}`,
        shell: targetShell,
      }
      setLocalTabs((prev) => [...prev, tab])
      setLocalActiveId(id)
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [props.onNewTerminal, effectiveSelectedShell, availableShells],
  )

  const handleCloseTerminal = useCallback(
    (id: string) => {
      if (props.onCloseTerminal) {
        props.onCloseTerminal(id)
        return
      }
      setLocalTabs((prev) => {
        if (prev.length <= 1) return prev
        const idx = prev.findIndex((t) => t.id === id)
        const next = prev.filter((t) => t.id !== id)
        setLocalActiveId((curr) =>
          curr === id ? next[Math.min(idx, next.length - 1)]?.id || next[0].id : curr,
        )
        return next
      })
    },
    [props.onCloseTerminal],
  )

  const handleSelectTerminal = useCallback(
    (id: string) => {
      if (props.onSelectTerminal) props.onSelectTerminal(id)
      else setLocalActiveId(id)
    },
    [props.onSelectTerminal],
  )

  const handleSelectShell = useCallback(
    (shellId: string) => {
      if (props.onSelectShell) props.onSelectShell(shellId)
      else setSelectedShell(shellId)
    },
    [props.onSelectShell],
  )

  return (
    <div className="shellWrap" hidden={!props.visible}>
      <div className="shellPortStrip" aria-label="Listening local ports">
        <span className="shellPortTitle">Ports</span>
        {ports.length ? (
          ports.map((p) => (
            <span
              key={p.port}
              className="shellPortChip"
              title={p.process ? `${p.process}${p.pid ? ` (PID ${p.pid})` : ''}` : `Port ${p.port}`}
            >
              :{p.port}
              {p.process ? <small>{p.process}</small> : null}
            </span>
          ))
        ) : (
          <small className="shellPortEmpty">No active listeners</small>
        )}
        <button
          type="button"
          className="shellPortRefresh"
          title="Refresh listening ports"
          disabled={checkingPorts}
          onClick={() => void refreshPorts()}
        >
          <RefreshCw />
        </button>
      </div>
      <Suspense fallback={<div className="shellDock shellLoading" role="status">Starting terminal…</div>}>
        <LazyShell
          {...props}
          shells={availableShells}
          selectedShell={effectiveSelectedShell}
          onSelectShell={handleSelectShell}
          terminals={effectiveTabs}
          activeTerminalId={isControlledTabs ? props.activeTerminalId : effectiveActiveId}
          onNewTerminal={handleNewTerminal}
          onCloseTerminal={handleCloseTerminal}
          onSelectTerminal={handleSelectTerminal}
        />
      </Suspense>
    </div>
  )
}

export type Panel = 'Files' | 'Activity' | 'Changes' | 'Git' | 'Context' | ''
export type Step = ActivityStep
export type Calibration = {
  phase: string
  text?: string
  result?: {
    prefill: number
    decode: number
    device: string
    model: string
    tested: number
    fast: boolean
  }
}
export type Change = {
  patch?: PatchData
  name?: string
  status?: string
  changeId?: string
  snapshotId?: string
  undone?: boolean
  before?: string | null
  after?: string | null
}

type TreeProps = {
  cwd: string
  revision: number
  path: string
  open: (path: string) => void
  includeIgnored: boolean
  expanded: string[]
  onToggleDir: (dirPath: string) => void
  pinnedSet: Set<string>
  onTogglePin: (filePath: string) => void
  onStartRename: (entry: WorkspaceEntry) => void
  onConfirmDelete: (entry: WorkspaceEntry) => void
  onReveal: (filePath: string) => void
  renamingPath: string
  renameDraft: string
  onRenameDraft: (val: string) => void
  onCommitRename: () => void
  onCancelRename: () => void
  deletingPath: string
  onCancelDelete: () => void
  onExecuteDelete: (entry: WorkspaceEntry) => void
  busyOp: boolean
}

const IMAGE_BINARY_EXT = /\.(png|jpe?g|gif|webp|bmp|ico)$/i

export const tabs = [
  ['Files', Files],
  ['Git', GitBranch],
  ['Activity', Activity],
  ['Changes', GitCompare],
  ['Context', Gauge],
  ['Terminal', SquareTerminal],
] as const

function basename(filePath: string) {
  return filePath.split(/[\\/]/).pop() || filePath
}

function parentDir(filePath: string) {
  const norm = filePath.replaceAll('\\', '/')
  const idx = norm.lastIndexOf('/')
  return idx === -1 ? '' : norm.slice(0, idx)
}

function Tree({
  folder,
  query,
  level = 0,
  ...props
}: TreeProps & { folder: string; query: string; level?: number }) {
  const [data, setData] = useState<{ entries: WorkspaceEntry[]; limited: boolean }>()
  const [error, setError] = useState('')

  useEffect(() => {
    let live = true
    const t = setTimeout(
      () => {
        setError('')
        workspaceApi
          .files(props.cwd, folder, query, { includeIgnored: props.includeIgnored })
          .then((d) => {
            if (live) setData(d)
          })
          .catch((e) => {
            if (live) setError(e instanceof Error ? e.message : String(e))
          })
      },
      query ? 170 : 0,
    )
    return () => {
      live = false
      clearTimeout(t)
    }
  }, [folder, query, props.cwd, props.revision, props.includeIgnored])

  if (error || !data || !data.entries.length)
    return (
      <div className="dockNote">
        {error || (!data ? 'Loading…' : query ? 'No matches' : 'Empty folder')}
      </div>
    )

  return (
    <>
      {data.entries.map((e) => {
        const opened = props.expanded.includes(e.path)
        const isRenaming = props.renamingPath === e.path
        const isDeleting = props.deletingPath === e.path
        const isPinned = props.pinnedSet.has(e.path)
        const Icon = e.dir
          ? opened
            ? FolderOpen
            : Folder
          : /\.(js|tsx?|jsx|json|html|css|rs|py|cpp|md|toml|ya?ml)$/i.test(e.name)
            ? FileCode2
            : File

        return (
          <div key={e.path}>
            <div
              className={
                'treeItem' +
                (props.path === e.path ? ' current' : '') +
                (e.ignored ? ' ignored' : '')
              }
              style={{ paddingLeft: 8 + level * 12 }}
            >
              {isRenaming ? (
                <form
                  className="treeInlineForm"
                  onSubmit={(ev) => {
                    ev.preventDefault()
                    props.onCommitRename()
                  }}
                >
                  <input
                    type="text"
                    value={props.renameDraft}
                    autoFocus
                    disabled={props.busyOp}
                    aria-label={`Rename ${e.name}`}
                    onChange={(ev) => props.onRenameDraft(ev.target.value)}
                    onKeyDown={(ev) => {
                      if (ev.key === 'Escape') props.onCancelRename()
                    }}
                  />
                  <button type="submit" title="Save name" disabled={props.busyOp || !props.renameDraft.trim()}>
                    <Check />
                  </button>
                  <button type="button" title="Cancel rename" onClick={props.onCancelRename}>
                    <X />
                  </button>
                </form>
              ) : (
                <>
                  <button
                    type="button"
                    className={'treeRow ' + (props.path === e.path ? 'current' : '')}
                    title={e.path}
                    onClick={() =>
                      e.dir ? props.onToggleDir(e.path) : props.open(e.path)
                    }
                  >
                    {e.dir ? (
                      <ChevronRight style={{ transform: opened ? 'rotate(90deg)' : '' }} />
                    ) : (
                      <b />
                    )}
                    <Icon className={e.dir ? 'folderIcon' : 'fileIcon'} />
                    <span>{query ? e.path : e.name}</span>
                  </button>

                  {isDeleting ? (
                    <div className="treeConfirm">
                      <button
                        type="button"
                        className="danger"
                        title={`Confirm delete ${e.name}`}
                        disabled={props.busyOp}
                        onClick={() => props.onExecuteDelete(e)}
                      >
                        Del
                      </button>
                      <button type="button" title="Cancel" onClick={props.onCancelDelete}>
                        <X />
                      </button>
                    </div>
                  ) : (
                    <div className="treeActions">
                      {!e.dir && (
                        <button
                          type="button"
                          title={isPinned ? 'Unpin file' : 'Pin file'}
                          aria-label={isPinned ? `Unpin ${e.name}` : `Pin ${e.name}`}
                          onClick={() => props.onTogglePin(e.path)}
                        >
                          {isPinned ? <PinOff /> : <Pin />}
                        </button>
                      )}
                      <button
                        type="button"
                        title="Rename"
                        aria-label={`Rename ${e.name}`}
                        onClick={() => props.onStartRename(e)}
                      >
                        <Pencil />
                      </button>
                      <button
                        type="button"
                        title="Reveal in Explorer"
                        aria-label={`Reveal ${e.name}`}
                        onClick={() => props.onReveal(e.path)}
                      >
                        <ExternalLink />
                      </button>
                      <button
                        type="button"
                        title="Delete"
                        aria-label={`Delete ${e.name}`}
                        onClick={() => props.onConfirmDelete(e)}
                      >
                        <Trash2 />
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>
            {opened && <Tree {...props} query="" folder={e.path} level={level + 1} />}
          </div>
        )
      })}
      {data.limited && <div className="dockNote">Partial results · narrow your search</div>}
    </>
  )
}

export type ExplorerProps = {
  cwd: string
  revision: number
  path: string
  open: (path: string) => void
  back: () => void
  refresh: () => void
  expanded?: string[]
  onExpandedChange?: (expanded: string[]) => void
  onFileChanged?: () => void
}

export function Explorer({
  back,
  refresh,
  expanded: controlledExpanded,
  onExpandedChange,
  onFileChanged,
  ...props
}: ExplorerProps) {
  const [mode, setMode] = useState<'files' | 'search'>('files')
  const [query, setQuery] = useState('')
  const [includeIgnored, setIncludeIgnored] = useState(false)
  const [localExpandedByCwd, setLocalExpandedByCwd] = useState<Record<string, string[]>>({})
  const [pinned, setPinned] = useState<string[]>([])
  const [actionError, setActionError] = useState('')
  const [busyOp, setBusyOp] = useState(false)

  // CRUD state
  const [createKind, setCreateKind] = useState<'file' | 'folder' | null>(null)
  const [createDraft, setCreateDraft] = useState('')
  const [renamingEntry, setRenamingEntry] = useState<WorkspaceEntry | null>(null)
  const [renameDraft, setRenameDraft] = useState('')
  const [deletingPath, setDeletingPath] = useState('')

  // Global search & replace state
  const [srchMode, setSrchMode] = useState<'text' | 'semantic'>('text')
  const [srchQuery, setSrchQuery] = useState('')
  const [srchReplace, setSrchReplace] = useState('')
  const [srchCase, setSrchCase] = useState(false)
  const [srchRegex, setSrchRegex] = useState(false)
  const [srchResult, setSrchResult] = useState<SearchResult | null>(null)
  const [srchPreview, setSrchPreview] = useState<ReplaceResult | null>(null)
  const [srchLoading, setSrchLoading] = useState(false)

  // Zero-VRAM hybrid/vector semantic search state
  const [vecStatus, setVecStatus] = useState<VectorIndexStatus | null>(null)
  const [vecHits, setVecHits] = useState<VectorChunkHit[]>([])
  const [vecLoading, setVecLoading] = useState(false)
  const [vecIndexing, setVecIndexing] = useState(false)

  const expanded = controlledExpanded ?? localExpandedByCwd[props.cwd] ?? []
  const pinnedSet = useMemo(() => new Set(pinned), [pinned])

  const loadPinned = useCallback(() => {
    workspaceApi
      .pinned(props.cwd)
      .then((list) => setPinned(Array.isArray(list) ? list : []))
      .catch(() => {})
  }, [props.cwd])

  useEffect(() => {
    loadPinned()
  }, [loadPinned, props.revision])

  function setExpanded(next: string[]) {
    if (onExpandedChange) onExpandedChange(next)
    else setLocalExpandedByCwd((prev) => ({ ...prev, [props.cwd]: next }))
  }

  function handleToggleDir(dirPath: string) {
    setExpanded(
      expanded.includes(dirPath)
        ? expanded.filter((p) => p !== dirPath)
        : [...expanded, dirPath],
    )
  }

  async function handleTogglePin(filePath: string) {
    setActionError('')
    try {
      const next = pinnedSet.has(filePath)
        ? await workspaceApi.unpin(props.cwd, filePath)
        : await workspaceApi.pin(props.cwd, filePath)
      setPinned(next)
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e))
    }
  }

  async function handleCreateSubmit(e: React.FormEvent) {
    e.preventDefault()
    const raw = createDraft.trim().replaceAll('\\', '/').replace(/^\/+/, '')
    if (!raw || !createKind || busyOp) return
    setBusyOp(true)
    setActionError('')
    try {
      if (createKind === 'file') {
        const res = await workspaceApi.createFile(props.cwd, raw, '')
        props.open(res.path)
      } else {
        await workspaceApi.createDirectory(props.cwd, raw)
      }
      setCreateKind(null)
      setCreateDraft('')
      refresh()
      onFileChanged?.()
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusyOp(false)
    }
  }

  async function handleCommitRename() {
    if (!renamingEntry || busyOp) return
    const newName = renameDraft.trim()
    if (!newName || newName === renamingEntry.name) {
      setRenamingEntry(null)
      return
    }
    setBusyOp(true)
    setActionError('')
    try {
      const res = await workspaceApi.rename(props.cwd, renamingEntry.path, newName)
      setRenamingEntry(null)
      setRenameDraft('')
      if (props.path === res.from) props.open(res.to)
      refresh()
      onFileChanged?.()
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusyOp(false)
    }
  }

  async function handleExecuteDelete(entry: WorkspaceEntry) {
    if (busyOp) return
    setBusyOp(true)
    setActionError('')
    try {
      await workspaceApi.delete(props.cwd, entry.path, entry.dir)
      setDeletingPath('')
      loadPinned()
      refresh()
      onFileChanged?.()
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusyOp(false)
    }
  }

  async function handleReveal(filePath: string) {
    setActionError('')
    try {
      await workspaceApi.reveal(props.cwd, filePath)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    }
  }

  // Load vector index status when entering Semantic search
  useEffect(() => {
    if (mode !== 'search' || srchMode !== 'semantic') return
    let live = true
    vectorApi
      .status(props.cwd)
      .then((st) => {
        if (live) setVecStatus(st)
      })
      .catch(() => {})
    return () => {
      live = false
    }
  }, [mode, srchMode, props.cwd])

  // Debounced semantic search
  useEffect(() => {
    if (mode !== 'search' || srchMode !== 'semantic') return
    const q = srchQuery.trim()
    if (!q) {
      setVecHits([])
      return
    }
    let live = true
    const t = setTimeout(() => {
      setVecLoading(true)
      setActionError('')
      vectorApi
        .search(props.cwd, q, { limit: 20 })
        .then((hits) => {
          if (live) setVecHits(Array.isArray(hits) ? hits : [])
        })
        .catch((err) => {
          if (live) setActionError(err instanceof Error ? err.message : String(err))
        })
        .finally(() => {
          if (live) setVecLoading(false)
        })
    }, 240)
    return () => {
      live = false
      clearTimeout(t)
    }
  }, [mode, srchMode, srchQuery, props.cwd, vecStatus?.updatedAt])

  async function handleVectorIndex(force = false) {
    if (vecIndexing) return
    setVecIndexing(true)
    setActionError('')
    try {
      const next = await vectorApi.index(props.cwd, { force })
      setVecStatus(next)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setVecIndexing(false)
    }
  }

  async function handleVectorClear() {
    if (vecIndexing) return
    setVecIndexing(true)
    setActionError('')
    try {
      await vectorApi.clear(props.cwd)
      setVecHits([])
      const st = await vectorApi.status(props.cwd).catch(() => null)
      setVecStatus(st)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setVecIndexing(false)
    }
  }

  // Global search effect
  useEffect(() => {
    if (mode !== 'search' || srchMode !== 'text') return
    const q = srchQuery.trim()
    setSrchPreview(null)
    if (!q) {
      setSrchResult(null)
      return
    }
    let live = true
    const t = setTimeout(() => {
      setSrchLoading(true)
      setActionError('')
      workspaceApi
        .search(props.cwd, q, {
          caseSensitive: srchCase,
          regex: srchRegex,
          includeIgnored,
          maxResults: 200,
        })
        .then((res) => {
          if (live) setSrchResult(res)
        })
        .catch((err) => {
          if (live) setActionError(err instanceof Error ? err.message : String(err))
        })
        .finally(() => {
          if (live) setSrchLoading(false)
        })
    }, 240)
    return () => {
      live = false
      clearTimeout(t)
    }
  }, [mode, srchMode, srchQuery, srchCase, srchRegex, includeIgnored, props.cwd, props.revision])

  async function handlePreviewReplace() {
    const q = srchQuery.trim()
    if (!q || busyOp) return
    setBusyOp(true)
    setActionError('')
    try {
      const res = await workspaceApi.replace(props.cwd, q, srchReplace, {
        caseSensitive: srchCase,
        regex: srchRegex,
        includeIgnored,
        apply: false,
      })
      setSrchPreview(res)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusyOp(false)
    }
  }

  async function handleApplyReplace() {
    const q = srchQuery.trim()
    if (!q || !srchPreview || busyOp) return
    setBusyOp(true)
    setActionError('')
    try {
      const expectedHashes: Record<string, string> = {}
      for (const f of srchPreview.files) expectedHashes[f.path] = f.beforeHash
      const res = await workspaceApi.replace(props.cwd, q, srchReplace, {
        caseSensitive: srchCase,
        regex: srchRegex,
        includeIgnored,
        apply: true,
        expectedHashes,
      })
      setSrchPreview(null)
      if (res.conflicts?.length) {
        setActionError(`${res.conflicts.length} file(s) changed on disk and were skipped.`)
      }
      refresh()
      onFileChanged?.()
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusyOp(false)
    }
  }

  const groupedMatches = useMemo(() => {
    if (!srchResult) return []
    const map = new Map<string, SearchResult['matches']>()
    for (const m of srchResult.matches) {
      const list = map.get(m.path) || []
      list.push(m)
      map.set(m.path, list)
    }
    return Array.from(map.entries())
  }, [srchResult])

  const defaultCreatePrefix = props.path && parentDir(props.path) ? parentDir(props.path) + '/' : ''

  return (
    <aside className="explorer">
      <div className="dockHead" data-tauri-drag-region>
        <button title="Back to chats" onClick={back}>
          <ArrowLeft />
        </button>
        Files
        <button
          title={includeIgnored ? 'Hide ignored files' : 'Show ignored files'}
          aria-pressed={includeIgnored}
          onClick={() => setIncludeIgnored((v) => !v)}
        >
          {includeIgnored ? <Eye /> : <EyeOff />}
        </button>
        <button title="Refresh files" onClick={refresh}>
          <RefreshCw />
        </button>
      </div>

      <div className="expSubTabs" role="tablist" aria-label="Explorer mode">
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'files'}
          className={mode === 'files' ? 'active' : ''}
          onClick={() => setMode('files')}
        >
          Files
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'search'}
          className={mode === 'search' ? 'active' : ''}
          onClick={() => setMode('search')}
        >
          Search
        </button>
      </div>

      {actionError && (
        <div className="expError" role="alert">
          <span>{actionError}</span>
          <button type="button" onClick={() => setActionError('')} aria-label="Dismiss">
            <X />
          </button>
        </div>
      )}

      {mode === 'files' ? (
        <>
          <div className="expToolbar">
            <label className="fileSearch">
              <Search />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Find a file…"
                aria-label="Find a file"
              />
            </label>
            <button
              type="button"
              title="New file"
              aria-label="New file"
              onClick={() => {
                setCreateKind('file')
                setCreateDraft(defaultCreatePrefix)
              }}
            >
              <FilePlus />
            </button>
            <button
              type="button"
              title="New folder"
              aria-label="New folder"
              onClick={() => {
                setCreateKind('folder')
                setCreateDraft(defaultCreatePrefix)
              }}
            >
              <FolderPlus />
            </button>
          </div>

          {createKind && (
            <form className="expCreateForm" onSubmit={(e) => void handleCreateSubmit(e)}>
              <input
                type="text"
                autoFocus
                disabled={busyOp}
                placeholder={createKind === 'file' ? 'path/to/file.ts' : 'path/to/folder'}
                value={createDraft}
                onChange={(e) => setCreateDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') {
                    setCreateKind(null)
                    setCreateDraft('')
                  }
                }}
              />
              <button type="submit" disabled={busyOp || !createDraft.trim()} title="Create">
                <Check />
              </button>
              <button
                type="button"
                title="Cancel"
                onClick={() => {
                  setCreateKind(null)
                  setCreateDraft('')
                }}
              >
                <X />
              </button>
            </form>
          )}

          {pinned.length > 0 && !query && (
            <div className="expPinned">
              <div className="expPinnedHead">Pinned</div>
              {pinned.map((p) => (
                <div key={p} className="expPinnedRow">
                  <button
                    type="button"
                    className={'treeRow' + (props.path === p ? ' current' : '')}
                    title={p}
                    onClick={() => props.open(p)}
                  >
                    <Pin className="fileIcon" />
                    <span>{basename(p)}</span>
                  </button>
                  <button
                    type="button"
                    className="expUnpin"
                    title="Unpin"
                    onClick={() => void handleTogglePin(p)}
                  >
                    <X />
                  </button>
                </div>
              ))}
            </div>
          )}

          <h3 title={props.cwd}>{props.cwd.split(/[\\/]/).pop()}</h3>
          <div className="tree">
            <Tree
              {...props}
              folder=""
              query={query}
              includeIgnored={includeIgnored}
              expanded={expanded}
              onToggleDir={handleToggleDir}
              pinnedSet={pinnedSet}
              onTogglePin={(p) => void handleTogglePin(p)}
              onStartRename={(entry) => {
                setDeletingPath('')
                setRenamingEntry(entry)
                setRenameDraft(entry.name)
              }}
              onConfirmDelete={(entry) => {
                setRenamingEntry(null)
                setDeletingPath(entry.path)
              }}
              onReveal={(p) => void handleReveal(p)}
              renamingPath={renamingEntry?.path || ''}
              renameDraft={renameDraft}
              onRenameDraft={setRenameDraft}
              onCommitRename={() => void handleCommitRename()}
              onCancelRename={() => {
                setRenamingEntry(null)
                setRenameDraft('')
              }}
              deletingPath={deletingPath}
              onCancelDelete={() => setDeletingPath('')}
              onExecuteDelete={(entry) => void handleExecuteDelete(entry)}
              busyOp={busyOp}
            />
          </div>
        </>
      ) : (
        <div className="srchPane">
          <div className="srchModeRow" role="tablist" aria-label="Search mode">
            <button
              type="button"
              role="tab"
              aria-selected={srchMode === 'text'}
              className={srchMode === 'text' ? 'active' : ''}
              onClick={() => setSrchMode('text')}
            >
              Text
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={srchMode === 'semantic'}
              className={srchMode === 'semantic' ? 'active' : ''}
              onClick={() => setSrchMode('semantic')}
            >
              Semantic
            </button>
            {srchMode === 'semantic' && (
              <span className="vecVramPill" title="Hybrid BM25 + sparse vector search uses zero GPU VRAM">
                0 MB VRAM
              </span>
            )}
          </div>

          <div className="srchInputs">
            <label className="fileSearch">
              <Search />
              <input
                value={srchQuery}
                onChange={(e) => setSrchQuery(e.target.value)}
                placeholder={
                  srchMode === 'semantic' ? 'Search by concept or symbol…' : 'Search text in files…'
                }
                aria-label={srchMode === 'semantic' ? 'Semantic search query' : 'Search text'}
              />
            </label>
            {srchMode === 'text' ? (
              <>
                <label className="fileSearch">
                  <Replace />
                  <input
                    value={srchReplace}
                    onChange={(e) => setSrchReplace(e.target.value)}
                    placeholder="Replace with…"
                    aria-label="Replace text"
                  />
                </label>
                <div className="srchOpts">
                  <button
                    type="button"
                    aria-pressed={srchCase}
                    title="Match case"
                    onClick={() => setSrchCase((v) => !v)}
                  >
                    Aa
                  </button>
                  <button
                    type="button"
                    aria-pressed={srchRegex}
                    title="Regular expression"
                    onClick={() => setSrchRegex((v) => !v)}
                  >
                    .*
                  </button>
                  <button
                    type="button"
                    className="srchPreviewBtn"
                    disabled={busyOp || !srchQuery.trim()}
                    onClick={() => void handlePreviewReplace()}
                  >
                    Preview replace
                  </button>
                </div>
              </>
            ) : (
              <div className="vecStatusBar">
                <span className="vecCounts">
                  {vecStatus
                    ? `${vecStatus.fileCount} files · ${vecStatus.chunkCount} chunks`
                    : 'Not indexed'}
                </span>
                <div className="vecBtns">
                  <button
                    type="button"
                    disabled={vecIndexing}
                    onClick={() =>
                      void handleVectorIndex(Boolean(vecStatus && vecStatus.chunkCount > 0))
                    }
                  >
                    {vecIndexing
                      ? 'Indexing…'
                      : vecStatus && vecStatus.chunkCount > 0
                        ? 'Rebuild'
                        : 'Index'}
                  </button>
                  {vecStatus && vecStatus.chunkCount > 0 && (
                    <button
                      type="button"
                      title="Clear search index"
                      disabled={vecIndexing}
                      onClick={() => void handleVectorClear()}
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          {srchMode === 'text' ? (
            <>
              {srchPreview && (
                <div className="srchConfirm">
                  <span>
                    {srchPreview.totalReplacements} replacement(s) in {srchPreview.files.length}{' '}
                    file(s)
                  </span>
                  <div className="srchConfirmBtns">
                    <button type="button" onClick={() => setSrchPreview(null)}>
                      Cancel
                    </button>
                    <button
                      type="button"
                      className="apply"
                      disabled={busyOp || !srchPreview.totalReplacements}
                      onClick={() => void handleApplyReplace()}
                    >
                      Apply
                    </button>
                  </div>
                </div>
              )}

              <div className="srchResults">
                {srchLoading && <div className="dockNote">Searching…</div>}
                {!srchLoading && srchQuery.trim() && srchResult && !srchResult.matches.length && (
                  <div className="dockNote">No matches found.</div>
                )}
                {!srchLoading && !srchQuery.trim() && (
                  <div className="dockNote">Search across project files (respects .gitignore).</div>
                )}
                {groupedMatches.map(([filePath, matches]) => (
                  <div key={filePath} className="srchGroup">
                    <div className="srchFileHead" title={filePath}>
                      <span>{basename(filePath)}</span>
                      <b>{matches.length}</b>
                    </div>
                    {matches.map((m) => (
                      <button
                        key={`${m.path}:${m.line}:${m.column}`}
                        type="button"
                        className="srchMatch"
                        title={`${m.path}:${m.line}`}
                        onClick={() => props.open(m.path)}
                      >
                        <span className="srchLineNo">{m.line}</span>
                        <code>{m.lineText.trim()}</code>
                      </button>
                    ))}
                  </div>
                ))}
                {srchResult?.truncated && (
                  <div className="dockNote">Results truncated · narrow your query.</div>
                )}
              </div>
            </>
          ) : (
            <div className="srchResults vecResults">
              {vecLoading && <div className="dockNote">Searching index…</div>}
              {!vecLoading && !srchQuery.trim() && (
                <div className="dockNote">
                  {vecStatus && vecStatus.chunkCount > 0
                    ? 'Ask for a concept, function, or behavior. Runs locally on CPU with 0 MB VRAM.'
                    : 'Click Index to build a local hybrid search index (BM25 + sparse trigram vectors, 0 MB VRAM).'}
                </div>
              )}
              {!vecLoading && srchQuery.trim() && !vecHits.length && (
                <div className="dockNote">No semantic hits found. Try rebuilding the index.</div>
              )}
              {vecHits.map((hit) => (
                <button
                  key={`${hit.path}:${hit.startLine}-${hit.endLine}`}
                  type="button"
                  className="vecHit"
                  title={`${hit.path} (L${hit.startLine}–L${hit.endLine})`}
                  onClick={() => props.open(hit.path)}
                >
                  <div className="vecHitHead">
                    <span className="vecHitFile">{basename(hit.path)}</span>
                    <span className="vecHitRange">
                      L{hit.startLine}–{hit.endLine}
                    </span>
                    <small className="vecHitScore">{hit.score.toFixed(2)}</small>
                  </div>
                  {hit.symbol && <span className="vecHitSymbol">{hit.symbol}</span>}
                  <code className="vecHitSnippet">{hit.snippet.trim()}</code>
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </aside>
  )
}

export type GitViewProps = {
  cwd: string
  revision?: number
  openFile?: (path: string) => void
}

export function GitView({ cwd, revision = 0, openFile }: GitViewProps) {
  const [status, setStatus] = useState<GitStatusData | null>(null)
  const [branches, setBranches] = useState<GitBranchItem[]>([])
  const [commits, setCommits] = useState<GitCommitItem[]>([])
  const [stashes, setStashes] = useState<GitStashItem[]>([])
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [diffView, setDiffView] = useState<{ path: string; staged: boolean; patch: PatchData } | null>(null)

  const refreshAll = useCallback(async () => {
    if (!cwd) return
    setLoading(true)
    setError('')
    try {
      const [rawStatus, rawBranches, rawStashes, rawLog] = await Promise.all([
        gitApi.status(cwd),
        gitApi.branches(cwd).catch(() => ({ local: [], remote: [] })),
        gitApi.stashes(cwd).catch(() => []),
        gitApi.log(cwd, { limit: 20 }).catch(() => []),
      ])

      const isRepo = Boolean(rawStatus?.isRepo)
      setStatus(
        isRepo
          ? {
              isRepo: true,
              branch: rawStatus.branch || undefined,
              ahead: rawStatus.ahead || 0,
              behind: rawStatus.behind || 0,
              staged: (rawStatus.staged || []).map((e: any) => ({
                path: e.path,
                status: e.state || e.indexStatus || 'M',
                oldPath: e.origPath,
              })),
              unstaged: (rawStatus.unstaged || []).map((e: any) => ({
                path: e.path,
                status: e.state || e.worktreeStatus || 'M',
                oldPath: e.origPath,
              })),
              untracked: (rawStatus.untracked || []).map((e: any) => ({
                path: e.path,
                status: '??',
              })),
            }
          : { isRepo: false, staged: [], unstaged: [], untracked: [] },
      )

      const localBranches: GitBranchItem[] = (rawBranches?.local || []).map((b: any) => ({
        name: b.name,
        current: Boolean(b.current),
        upstream: b.upstream,
      }))
      setBranches(localBranches)
      setStashes(
        (Array.isArray(rawStashes) ? rawStashes : []).map((s: any) => ({
          ref: s.ref,
          message: s.message || s.ref,
          date: s.date,
        })),
      )
      setCommits(
        (Array.isArray(rawLog) ? rawLog : []).map((c: any) => ({
          hash: c.hash,
          shortHash: c.shortHash,
          message: c.subject || c.message || '',
          author: c.author,
          date: c.date,
        })),
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }, [cwd])

  useEffect(() => {
    void refreshAll()
  }, [refreshAll, revision])

  async function runAction(fn: () => Promise<unknown>): Promise<boolean> {
    setBusy(true)
    setError('')
    try {
      await fn()
      await refreshAll()
      return true
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      return false
    } finally {
      setBusy(false)
    }
  }

  async function handleOpenDiff(filePath: string, staged: boolean) {
    setError('')
    try {
      const diff = await gitApi.diff(cwd, filePath, { staged })
      const rows = Array.isArray(diff?.hunks)
        ? diff.hunks.flatMap((h: any) => h.rows || [])
        : []
      setDiffView({
        path: filePath,
        staged,
        patch: {
          added: diff?.added ?? 0,
          removed: diff?.removed ?? 0,
          truncated: Boolean(diff?.truncated),
          rows,
        },
      })
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  return (
    <div className="gitViewWrap">
      <GitPanel
        status={status}
        branches={branches}
        commits={commits}
        stashes={stashes}
        loading={loading}
        busy={busy}
        error={error}
        onRefresh={() => void refreshAll()}
        onCheckoutBranch={(b) => runAction(() => gitApi.checkout(cwd, b))}
        onCreateBranch={(b) => runAction(() => gitApi.checkout(cwd, b, { create: true }))}
        onStage={(p) => runAction(() => gitApi.stage(cwd, [p]))}
        onUnstage={(p) => runAction(() => gitApi.unstage(cwd, [p]))}
        onStageAll={() => runAction(() => gitApi.stageAll(cwd))}
        onUnstageAll={() => runAction(() => gitApi.unstageAll(cwd))}
        onCommit={(msg) => runAction(() => gitApi.commit(cwd, msg))}
        onStashSave={(msg) => runAction(() => gitApi.stashSave(cwd, { message: msg }))}
        onStashPop={(ref) => runAction(() => gitApi.stashPop(cwd, ref))}
        onOpenDiff={(p, staged) => void handleOpenDiff(p, staged)}
        onInitRepo={() => runAction(() => gitApi.init(cwd))}
        onGenerateCommitMessage={async () => {
          setError('')
          try {
            const res = await gitApi.generateCommitMessage(cwd)
            return res?.message || ''
          } catch (e) {
            setError(e instanceof Error ? e.message : String(e))
            return ''
          }
        }}
      />

      {diffView && (
        <div className="gitDiffDrawer">
          <div className="gitDiffHead">
            <strong title={diffView.path}>
              {basename(diffView.path)}
              <small>{diffView.staged ? 'staged' : 'working tree'}</small>
            </strong>
            {openFile && (
              <button type="button" onClick={() => openFile(diffView.path)}>
                <FileCode2 />
                Open
              </button>
            )}
            <button type="button" title="Close diff" onClick={() => setDiffView(null)}>
              <X />
            </button>
          </div>
          <Patch
            key={diffView.path + ':' + diffView.staged}
            name={diffView.path}
            patch={diffView.patch}
            status={diffView.staged ? 'staged' : 'working_tree'}
            defaultOpen
            defaultView="unified"
          />
        </div>
      )}
    </div>
  )
}

export type DockProps = {
  panel: Panel
  cwd: string
  path: string
  revision: number
  dark: boolean
  steps: Step[]
  changes: Change[]
  busy: boolean
  close: () => void
  open: (path: string) => void
  attach: (path: string) => void
  restored: (id: string) => void
  wide: boolean
  toggle: () => void
  tabs: { path: string; dirty: boolean }[]
  onCloseTab: (path: string) => boolean
  onAskSelection?: (path: string, selection: string, startLine: number, endLine: number) => void
  onDirtyChange?: (path: string, dirty: boolean) => void
  onFileSaved?: (path: string) => void
  checklist?: ActivityChecklistItem[]
  stuckReason?: string
  phaseLabel?: string
  onRetry?: () => void
  onStop?: () => void
  contextData?: ContextInspectorData
  chatId?: string
  onContextUpdated?: (budget: ContextInspectorData) => void
}

const DockFile = memo(function DockFile({ id, ...props }: Omit<CodeProps, 'imageData'> & { id: string }) {
  const { cwd, path, revision, visible } = props
  const isBinaryImage = IMAGE_BINARY_EXT.test(path)
  const [image, setImage] = useState<{
    revision: number
    data?: CodeImageData
    error?: string
  }>()

  useEffect(() => {
    if (!visible || !isBinaryImage || image?.revision === revision) return
    let live = true
    workspaceApi.imagePreview(cwd, path).then(
      (result) => {
        if (live) setImage({ revision, data: result })
      },
      (error: unknown) => {
        if (live) setImage({ revision, error: error instanceof Error ? error.message : String(error) })
      },
    )
    return () => { live = false }
  }, [cwd, path, revision, visible, isBinaryImage, image?.revision])

  return (
    <div className="editorFile" role="tabpanel" id={id} aria-labelledby={id + '-tab'} hidden={!visible}>
      {isBinaryImage && !image ? (
        <p className="dockNote" role="status">Loading image…</p>
      ) : image?.error ? (
        <p className="dockNote" role="alert">{image.error}</p>
      ) : (
        <Suspense fallback={<p className="dockNote" role="status">Loading editor…</p>}>
          <Code {...props} imageData={image?.data} />
        </Suspense>
      )}
    </div>
  )
})

export function Dock({
  panel,
  cwd,
  path,
  revision,
  dark,
  steps,
  changes,
  busy,
  close,
  open,
  attach,
  restored,
  wide,
  toggle,
  tabs: editorTabs,
  onCloseTab,
  onAskSelection,
  onDirtyChange,
  onFileSaved,
  checklist,
  stuckReason,
  phaseLabel,
  onRetry,
  onStop,
  contextData,
  chatId,
  onContextUpdated,
}: DockProps) {
  const [confirm, setConfirm] = useState('')
  const [saving, save] = useState(false)
  const [error, setError] = useState('')
  const [compactingCtx, setCompactingCtx] = useState(false)
  const [hasOpenedChanges, setHasOpenedChanges] = useState(false)
  const [hunkStateByChange, setHunkStateByChange] = useState<
    Record<string, Record<number, 'accepted' | 'rejected' | 'pending'>>
  >({})
  const [currentHashByChange, setCurrentHashByChange] = useState<Record<string, string | null>>({})
  const editorId = useId()
  const filePanelId = (file: string) => editorId + '-' + encodeURIComponent(file)

  useEffect(() => {
    if (panel === 'Changes') setHasOpenedChanges(true)
  }, [panel])

  useEffect(() => {
    setCurrentHashByChange({})
    setHunkStateByChange({})
  }, [cwd])

  function closeEditorTab(file: string, restoreFocus: boolean) {
    if (!onCloseTab(file) || !restoreFocus) return
    const index = editorTabs.findIndex((tab) => tab.path === file)
    const next = file === path ? editorTabs[index + 1] ?? editorTabs[index - 1] : { path }
    if (next) document.getElementById(filePanelId(next.path) + '-tab')?.focus()
  }

  const handleSave = useCallback(
    async (filePath: string, content: string, meta?: CodeSaveMeta): Promise<CodeSaveMeta> => {
      try {
        const res = await workspaceApi.save(cwd, filePath, content, {
          expectedMtimeMs: meta?.mtimeMs,
          expectedHash: meta?.hash,
        })
        onFileSaved?.(filePath)
        return { mtimeMs: res.mtimeMs, hash: res.hash }
      } catch (err) {
        if (err instanceof BridgeError && err.code === 'CONFLICT') {
          throw new Error('File changed on disk since you opened it. Reload to review external edits.')
        }
        throw err
      }
    },
    [cwd, onFileSaved],
  )

  async function restore(m: Change, changeKey?: string) {
    if (!m.snapshotId) return
    if (confirm !== m.snapshotId) {
      setConfirm(m.snapshotId)
      setError('')
      return
    }
    save(true)
    try {
      await workspaceApi.restore(cwd, m.snapshotId, Boolean(m.undone))
      if (changeKey) {
        setCurrentHashByChange((prev) => {
          if (!Object.prototype.hasOwnProperty.call(prev, changeKey)) return prev
          const next = { ...prev }
          delete next[changeKey]
          return next
        })
        setHunkStateByChange((prev) => {
          if (!Object.prototype.hasOwnProperty.call(prev, changeKey)) return prev
          const next = { ...prev }
          delete next[changeKey]
          return next
        })
      }
      restored(m.snapshotId)
    } catch (e) {
      setError(String(e))
    } finally {
      save(false)
      setConfirm('')
    }
  }

  function changeKeyFor(m: Change, index: number) {
    return m.changeId ? `${m.changeId}:${m.name}` : m.snapshotId || `${m.name || 'edit'}-${index}`
  }

  async function sha256Hex(text: string): Promise<string> {
    const bytes = new TextEncoder().encode(text)
    const digest = await crypto.subtle.digest('SHA-256', bytes)
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('')
  }

  async function decideChangeHunk(
    m: Change,
    changeKey: string,
    hunkIndex: number,
    _hunk: PatchHunk,
    decision: 'accept' | 'reject',
  ) {
    if (!m.name || (m.before === undefined && m.after === undefined)) return
    save(true)
    setError('')
    try {
      const normalizedPath = m.name.replaceAll('\\', '/')
      const beforeText = typeof m.before === 'string' ? m.before : ''
      const afterText = typeof m.after === 'string' ? m.after : ''
      const parsed = await changesApi.parseHunks(beforeText, afterText)
      const targetHunk = Array.isArray(parsed) ? parsed[hunkIndex] : undefined
      const hunkId = targetHunk?.id || `hunk-${hunkIndex}`
      let expectedCurrentHash: string | undefined
      if (Object.prototype.hasOwnProperty.call(currentHashByChange, changeKey)) {
        expectedCurrentHash = currentHashByChange[changeKey] ?? undefined
      } else if (m.before === null && typeof m.after === 'string') {
        if (decision === 'reject') {
          expectedCurrentHash = await sha256Hex(m.after)
        }
      } else if (typeof m.before === 'string' && m.after === null) {
        if (decision === 'accept') {
          expectedCurrentHash = await sha256Hex(m.before)
        }
      } else if (typeof m.before === 'string' && typeof m.after === 'string') {
        expectedCurrentHash = await sha256Hex(decision === 'reject' ? m.after : m.before)
      }
      const res = await changesApi.decideHunk(cwd, normalizedPath, hunkId, decision, {
        before: m.before ?? null,
        after: m.after ?? null,
        ...(expectedCurrentHash !== undefined ? { expectedCurrentHash } : {}),
      })
      if (res) {
        // `HunkActionResult.hash` uses `skip_serializing_if = "Option::is_none"`,
        // so an omitted key means the file no longer exists on disk (null).
        setCurrentHashByChange((prev) => ({
          ...prev,
          [changeKey]: typeof res.hash === 'string' ? res.hash : null,
        }))
      }
      setHunkStateByChange((prev) => ({
        ...prev,
        [changeKey]: {
          ...(prev[changeKey] || {}),
          [hunkIndex]: decision === 'accept' ? 'accepted' : 'rejected',
        },
      }))
      onFileSaved?.(normalizedPath)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      save(false)
    }
  }

  async function decideAllChangeHunks(
    m: Change,
    changeKey: string,
    decision: 'accept' | 'reject',
  ) {
    if (!m.name) return
    save(true)
    setError('')
    try {
      const normalizedPath = m.name.replaceAll('\\', '/')
      if (m.snapshotId && decision === 'reject' && !m.undone) {
        await workspaceApi.restore(cwd, m.snapshotId, false)
        restored(m.snapshotId)
      } else if (m.snapshotId && decision === 'accept' && m.undone) {
        await workspaceApi.restore(cwd, m.snapshotId, true)
        restored(m.snapshotId)
      } else if (m.before !== undefined || m.after !== undefined) {
        const target = decision === 'accept' ? m.after : m.before
        if (target !== undefined && target !== null) {
          await workspaceApi.save(cwd, normalizedPath, target)
        } else if (target === null && decision === 'reject') {
          await workspaceApi.delete(cwd, normalizedPath, false)
        }
        onFileSaved?.(normalizedPath)
      } else {
        return
      }
      const nextStatus: 'accepted' | 'rejected' = decision === 'accept' ? 'accepted' : 'rejected'
      const hunkCount = m.patch ? parseHunks(m.patch.rows, m.patch.hunks).length : 0
      setHunkStateByChange((prev) => {
        const count = Math.max(hunkCount, Object.keys(prev[changeKey] || {}).length)
        const map: Record<number, 'accepted' | 'rejected' | 'pending'> = {}
        for (let idx = 0; idx < count; idx++) map[idx] = nextStatus
        return { ...prev, [changeKey]: map }
      })
      setCurrentHashByChange((prev) => {
        if (!Object.prototype.hasOwnProperty.call(prev, changeKey)) return prev
        const next = { ...prev }
        delete next[changeKey]
        return next
      })
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      save(false)
    }
  }

  return (
    <div className="sideDock">
      <div className="dockHead">
        <strong>{panel === 'Files' ? 'Code' : panel}</strong>
        <button title={wide ? 'Split view' : 'Expand panel'} onClick={toggle}>
          {wide ? <Minimize2 /> : <Maximize2 />}
        </button>
        <button title="Close panel" onClick={close}>
          <X />
        </button>
      </div>

      {path && (
        <div className="dockEditor" hidden={panel !== 'Files'}>
          <div className="editorTabs" role="tablist" aria-label="Open files">
            {editorTabs.map((tab, index) => {
              const active = tab.path === path
              const id = filePanelId(tab.path)
              return (
                <div key={tab.path} role="presentation" className={'editorTab' + (active ? ' active' : '')}
                  title={tab.path}
                  onMouseDown={(event) => {
                    if (event.button !== 1) return
                    event.preventDefault()
                    closeEditorTab(tab.path, event.currentTarget.contains(document.activeElement))
                  }}
                >
                  <button
                    type="button"
                    id={id + '-tab'}
                    className="editorTabLabel"
                    role="tab"
                    aria-selected={active}
                    aria-controls={id}
                    tabIndex={active ? 0 : -1}
                    onClick={() => open(tab.path)}
                    onFocus={(event) => event.currentTarget.scrollIntoView({ block: 'nearest', inline: 'nearest' })}
                    onKeyDown={(event) => {
                      const last = editorTabs.length - 1
                      const nextIndex = event.key === 'ArrowLeft' ? (index === 0 ? last : index - 1)
                        : event.key === 'ArrowRight' ? (index === last ? 0 : index + 1)
                          : event.key === 'Home' ? 0 : event.key === 'End' ? last : -1
                      if (event.key === 'Delete') {
                        event.preventDefault()
                        closeEditorTab(tab.path, true)
                      } else if (nextIndex >= 0) {
                        event.preventDefault()
                        const next = editorTabs[nextIndex].path
                        open(next)
                        document.getElementById(filePanelId(next) + '-tab')?.focus()
                      }
                    }}
                  >
                    {tab.dirty && <span className="unsavedDot" aria-label="Unsaved changes" />}
                    <span className="editorTabName">{basename(tab.path)}</span>
                  </button>
                  <button
                    type="button"
                    className="editorTabClose"
                    title={`Close ${basename(tab.path)}`}
                    tabIndex={active ? 0 : -1}
                    onClick={() => closeEditorTab(tab.path, true)}
                  >
                    <X />
                  </button>
                </div>
              )
            })}
          </div>
          {editorTabs.map((tab) => (
            <DockFile
              key={tab.path}
              id={filePanelId(tab.path)}
              cwd={cwd}
              path={tab.path}
              dark={dark}
              revision={revision}
              visible={panel === 'Files' && tab.path === path}
              attach={attach}
              onSave={handleSave}
              onDirtyChange={onDirtyChange}
              onAskSelection={onAskSelection}
            />
          ))}
        </div>
      )}

      {panel === 'Git' && (
        <GitView cwd={cwd} revision={revision} openFile={open} />
      )}

      {panel === 'Context' && (
        <div className="dockScroll">
          {contextData ? (
            <ContextInspector
              data={contextData}
              compacting={compactingCtx}
              onLoadRaw={() => contextApi.raw(chatId)}
              onCompact={async () => {
                setCompactingCtx(true)
                setError('')
                try {
                  const res = await contextApi.compact(chatId)
                  if (res?.breakdown) onContextUpdated?.(res.breakdown)
                } catch (e) {
                  setError(e instanceof Error ? e.message : String(e))
                } finally {
                  setCompactingCtx(false)
                }
              }}
              onOpenFile={open}
              onExport={(snapshot) => {
                const blob = new Blob([JSON.stringify(snapshot, null, 2)], {
                  type: 'application/json',
                })
                const url = URL.createObjectURL(blob)
                const a = document.createElement('a')
                a.href = url
                a.download = `locode-context-${chatId || 'session'}.json`
                a.click()
                URL.revokeObjectURL(url)
              }}
            />
          ) : (
            <p className="dockNote">Open or start a conversation to inspect context usage.</p>
          )}
        </div>
      )}

      {panel === 'Activity' && (
        <div className="dockScroll">
          <ActivityTimeline
            steps={steps}
            busy={busy}
            checklist={checklist}
            stuckReason={stuckReason}
            phaseLabel={phaseLabel}
            onOpenFile={open}
            onRetry={onRetry}
            onStop={onStop}
          />
        </div>
      )}

      {(panel === 'Changes' || hasOpenedChanges) && (
        <div className="dockScroll" hidden={panel !== 'Changes'}>
          <div className="dockStats">
            <GitCompare />
            {changes.length} {changes.length === 1 ? 'change' : 'changes'} <span>Current project</span>
          </div>
          {error && <p role="alert">{error}</p>}
          {!changes.length && (
            <p className="dockNote">File edits from project chats will appear here.</p>
          )}
          {changes.map((m, i) => {
            const cKey = changeKeyFor(m, i)
            const hasHunkData = Boolean(
              m.name && (m.before !== undefined || m.after !== undefined),
            )
            return (
              <div className="changeItem" key={cKey}>
                <Patch
                  name={m.name}
                  patch={m.patch!}
                  status={m.undone ? 'undone' : m.status}
                  defaultOpen={i === 0}
                  defaultView="unified"
                  busy={busy || saving}
                  hunkStatuses={hunkStateByChange[cKey]}
                  onAcceptHunk={
                    hasHunkData
                      ? (idx, hunk) => decideChangeHunk(m, cKey, idx, hunk, 'accept')
                      : undefined
                  }
                  onRejectHunk={
                    hasHunkData
                      ? (idx, hunk) => decideChangeHunk(m, cKey, idx, hunk, 'reject')
                      : undefined
                  }
                  onAcceptAll={
                    hasHunkData ? () => decideAllChangeHunks(m, cKey, 'accept') : undefined
                  }
                  onRejectAll={
                    hasHunkData ? () => decideAllChangeHunks(m, cKey, 'reject') : undefined
                  }
                />
                <div className="changeActions">
                  {m.name && (
                    <button onClick={() => open(m.name!.replaceAll('\\', '/'))}>
                      <FileCode2 />
                      Open file
                    </button>
                  )}
                  {m.snapshotId && (
                    <>
                      {confirm === m.snapshotId && (
                        <button onClick={() => setConfirm('')}>Cancel</button>
                      )}
                      <button disabled={busy || saving} onClick={() => void restore(m, cKey)}>
                        {m.undone ? <Redo2 /> : <Undo2 />}
                        {confirm === m.snapshotId ? 'Confirm ' : ''}
                        {m.undone ? 'Restore' : 'Undo'}
                      </button>
                    </>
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

export function Benchmark({
  cal,
  mode,
  disabled,
  command,
  auto,
}: {
  cal?: Calibration
  mode?: boolean
  disabled: boolean
  command: (type: string) => void
  auto: () => void
}) {
  const result = cal?.result
  const pending = cal?.phase === 'measuring'
  return (
    <div className="cal">
      <div className="dockHead">
        <Zap />
        Inference benchmark
        <button
          disabled={disabled}
          onClick={() => command(pending ? 'cancelBenchmark' : 'benchmark')}
        >
          {pending ? 'Stop' : 'Run benchmark'}
        </button>
      </div>
      {result ? (
        <>
          <div className="calValues">
            <strong>
              {result.prefill} tok/s <small>Prefill</small>
            </strong>
            <strong>
              {result.decode} tok/s <small>Generation</small>
            </strong>
          </div>
          <p>
            {result.model} · {result.device} · {new Date(result.tested).toLocaleString()}
          </p>
        </>
      ) : (
        <p>
          {pending
            ? 'Measuring local speed with a short synthetic prompt…'
            : cal?.text ||
              (cal?.phase === 'paused'
                ? 'Benchmark paused.'
                : 'Load a local model to measure this device.')}
        </p>
      )}
      <div className="calMode">
        <Check />
        {mode === undefined ? 'Auto' : 'Manual'} · {(mode ?? result?.fast) ? 'Fast' : 'Standard'}
        {mode !== undefined && <button onClick={auto}>Use auto</button>}
      </div>
    </div>
  )
}

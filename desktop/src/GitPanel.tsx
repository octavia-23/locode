import { useState } from 'react'
import {
  Archive,
  ArchiveRestore,
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronRight,
  FileDiff,
  GitBranch,
  GitCommitHorizontal,
  Minus,
  Plus,
  RefreshCw,
  Sparkles,
  X,
} from 'lucide-react'

export type GitFileStatus = {
  path: string
  status: string
  oldPath?: string
}

export type GitStatusData = {
  isRepo: boolean
  branch?: string
  ahead?: number
  behind?: number
  staged: GitFileStatus[]
  unstaged: GitFileStatus[]
  untracked: GitFileStatus[]
}

export type GitBranchItem = {
  name: string
  current?: boolean
  upstream?: string
}

export type GitCommitItem = {
  hash: string
  shortHash?: string
  message: string
  author?: string
  date?: string
}

export type GitStashItem = {
  ref: string
  message: string
  date?: string
}

export type GitPanelProps = {
  status?: GitStatusData | null
  branches?: GitBranchItem[]
  commits?: GitCommitItem[]
  stashes?: GitStashItem[]
  loading?: boolean
  busy?: boolean
  error?: string
  onRefresh?: () => void
  onCheckoutBranch?: (branch: string) => boolean | void | Promise<boolean | void>
  onCreateBranch?: (name: string) => boolean | void | Promise<boolean | void>
  onStage?: (path: string) => boolean | void | Promise<boolean | void>
  onUnstage?: (path: string) => boolean | void | Promise<boolean | void>
  onStageAll?: () => boolean | void | Promise<boolean | void>
  onUnstageAll?: () => boolean | void | Promise<boolean | void>
  onOpenDiff?: (path: string, staged: boolean) => void
  onCommit?: (message: string) => boolean | void | Promise<boolean | void>
  onGenerateCommitMessage?: () => string | void | Promise<string | void>
  onStashSave?: (message?: string) => boolean | void | Promise<boolean | void>
  onStashPop?: (ref: string) => boolean | void | Promise<boolean | void>
  onInitRepo?: () => boolean | void | Promise<boolean | void>
}

function statusBadge(raw: string): { code: string; tone: string } {
  const s = raw.toLowerCase()
  if (s.includes('untrack') || s === '??' || s === '?') return { code: 'U', tone: 'untracked' }
  if (s.includes('add') || s === 'a') return { code: 'A', tone: 'added' }
  if (s.includes('del') || s === 'd') return { code: 'D', tone: 'deleted' }
  if (s.includes('renam') || s === 'r') return { code: 'R', tone: 'renamed' }
  if (s.includes('conflict') || s === 'u') return { code: 'C', tone: 'deleted' }
  return { code: 'M', tone: 'modified' }
}

function splitPath(filePath: string) {
  const normalized = filePath.replaceAll('\\', '/')
  const idx = normalized.lastIndexOf('/')
  if (idx === -1) return { name: normalized, dir: '' }
  return { name: normalized.slice(idx + 1), dir: normalized.slice(0, idx) }
}

function formatCommitDate(date?: string) {
  if (!date) return ''
  const parsed = new Date(date)
  if (Number.isNaN(parsed.getTime())) return date
  return parsed.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
}

export default function GitPanel({
  status,
  branches = [],
  commits = [],
  stashes = [],
  loading = false,
  busy = false,
  error,
  onRefresh,
  onCheckoutBranch,
  onCreateBranch,
  onStage,
  onUnstage,
  onStageAll,
  onUnstageAll,
  onOpenDiff,
  onCommit,
  onGenerateCommitMessage,
  onStashSave,
  onStashPop,
  onInitRepo,
}: GitPanelProps) {
  const [commitMsg, setCommitMsg] = useState('')
  const [generating, setGenerating] = useState(false)
  const [creatingBranch, setCreatingBranch] = useState(false)
  const [newBranch, setNewBranch] = useState('')
  const [stashMsg, setStashMsg] = useState('')
  const [openGroups, setOpenGroups] = useState({
    staged: true,
    unstaged: true,
    untracked: true,
    stashes: false,
    commits: false,
  })

  function toggleGroup(key: keyof typeof openGroups) {
    setOpenGroups((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  async function handleCommit() {
    const trimmed = commitMsg.trim()
    if (!trimmed || !onCommit || busy || !status?.staged.length) return
    const ok = await onCommit(trimmed)
    if (ok !== false) setCommitMsg('')
  }

  async function handleGenerate() {
    if (!onGenerateCommitMessage || generating || busy) return
    setGenerating(true)
    try {
      const result = await onGenerateCommitMessage()
      if (typeof result === 'string' && result.trim()) {
        setCommitMsg(result.trim())
      }
    } finally {
      setGenerating(false)
    }
  }

  async function handleCreateBranch(e: React.FormEvent) {
    e.preventDefault()
    const name = newBranch.trim()
    if (!name || !onCreateBranch || busy) return
    const ok = await onCreateBranch(name)
    if (ok !== false) {
      setNewBranch('')
      setCreatingBranch(false)
    }
  }

  async function handleStashSave() {
    if (!onStashSave || busy) return
    const ok = await onStashSave(stashMsg.trim() || undefined)
    if (ok !== false) setStashMsg('')
  }

  if (loading && !status) {
    return (
      <div className="gitPanel">
        <p className="dockNote">Loading repository status…</p>
      </div>
    )
  }

  if (!status || !status.isRepo) {
    return (
      <div className="gitPanel">
        {error && (
          <div className="gitError" role="alert">
            {error}
          </div>
        )}
        <div className="gitEmpty">
          <GitBranch />
          <strong>Not a Git repository</strong>
          <p>Open a folder initialized with Git to inspect changes, branches, and commits.</p>
          <div className="gitEmptyActions">
            {onInitRepo && (
              <button type="button" className="gitPrimaryBtn" disabled={busy} onClick={() => void onInitRepo()}>
                Initialize repository
              </button>
            )}
            {onRefresh && (
              <button type="button" disabled={loading || busy} onClick={onRefresh}>
                <RefreshCw />
                Refresh
              </button>
            )}
          </div>
        </div>
      </div>
    )
  }

  const branchOptions = branches.length
    ? branches
    : status.branch
      ? [{ name: status.branch, current: true }]
      : []
  const currentBranch =
    status.branch || branchOptions.find((b) => b.current)?.name || 'HEAD'

  const renderFileRow = (file: GitFileStatus, staged: boolean) => {
    const { name, dir } = splitPath(file.path)
    const badge = statusBadge(file.status)
    return (
      <div key={`${staged ? 's' : 'u'}:${file.path}`} className="gitFileRow">
        <button
          type="button"
          className="gitFileMain"
          title={file.oldPath ? `${file.oldPath} → ${file.path}` : file.path}
          onClick={() => onOpenDiff?.(file.path, staged)}
          disabled={!onOpenDiff}
        >
          <span className="gitFileName">{name}</span>
          {dir && <span className="gitFileDir">{dir}</span>}
        </button>
        <div className="gitFileActions">
          {onOpenDiff && (
            <button
              type="button"
              title="Open diff"
              aria-label={`Open diff for ${file.path}`}
              onClick={() => onOpenDiff(file.path, staged)}
            >
              <FileDiff />
            </button>
          )}
          {staged && onUnstage && (
            <button
              type="button"
              title="Unstage file"
              aria-label={`Unstage ${file.path}`}
              disabled={busy}
              onClick={() => void onUnstage(file.path)}
            >
              <Minus />
            </button>
          )}
          {!staged && onStage && (
            <button
              type="button"
              title="Stage file"
              aria-label={`Stage ${file.path}`}
              disabled={busy}
              onClick={() => void onStage(file.path)}
            >
              <Plus />
            </button>
          )}
        </div>
        <span className={'gitBadge ' + badge.tone} title={file.status}>
          {badge.code}
        </span>
      </div>
    )
  }

  return (
    <div className="gitPanel">
      <div className="gitHead">
        <div className="gitBranchRow">
          <GitBranch />
          {onCheckoutBranch && branchOptions.length > 0 ? (
            <select
              className="gitBranchSelect"
              aria-label="Current branch"
              value={currentBranch}
              disabled={busy}
              onChange={(e) => void onCheckoutBranch(e.target.value)}
            >
              {branchOptions.map((b) => (
                <option key={b.name} value={b.name}>
                  {b.name}
                </option>
              ))}
            </select>
          ) : (
            <strong className="gitBranchName">{currentBranch}</strong>
          )}

          {Boolean(status.ahead || status.behind) && (
            <span className="gitSyncMeta" title="Commits ahead / behind upstream">
              {status.ahead ? (
                <span>
                  <ArrowUp />
                  {status.ahead}
                </span>
              ) : null}
              {status.behind ? (
                <span>
                  <ArrowDown />
                  {status.behind}
                </span>
              ) : null}
            </span>
          )}

          <div className="gitHeadBtns">
            {onCreateBranch && (
              <button
                type="button"
                title={creatingBranch ? 'Cancel new branch' : 'Create branch'}
                aria-label="Create branch"
                disabled={busy}
                onClick={() => setCreatingBranch((v) => !v)}
              >
                {creatingBranch ? <X /> : <Plus />}
              </button>
            )}
            {onRefresh && (
              <button
                type="button"
                title="Refresh Git status"
                aria-label="Refresh Git status"
                disabled={loading || busy}
                onClick={onRefresh}
              >
                <RefreshCw />
              </button>
            )}
          </div>
        </div>

        {creatingBranch && onCreateBranch && (
          <form className="gitNewBranch" onSubmit={(e) => void handleCreateBranch(e)}>
            <input
              type="text"
              value={newBranch}
              onChange={(e) => setNewBranch(e.target.value)}
              placeholder="New branch name…"
              aria-label="New branch name"
              autoFocus
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  setCreatingBranch(false)
                  setNewBranch('')
                }
              }}
            />
            <button type="submit" disabled={busy || !newBranch.trim()}>
              Create
            </button>
          </form>
        )}
      </div>

      {error && (
        <div className="gitError" role="alert">
          {error}
        </div>
      )}

      {onCommit && (
        <div className="gitCommitBox">
          <textarea
            rows={2}
            value={commitMsg}
            onChange={(e) => setCommitMsg(e.target.value)}
            placeholder="Commit message (Ctrl+Enter to commit)"
            aria-label="Commit message"
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault()
                void handleCommit()
              }
            }}
          />
          <div className="gitCommitActions">
            {onGenerateCommitMessage && (
              <button
                type="button"
                className="gitGenBtn"
                disabled={busy || generating || !status.staged.length}
                onClick={() => void handleGenerate()}
                title="Generate commit message"
              >
                <Sparkles />
                <span>{generating ? 'Drafting…' : 'Draft message'}</span>
              </button>
            )}
            <button
              type="button"
              className="gitPrimaryBtn"
              disabled={busy || !commitMsg.trim() || !status.staged.length}
              onClick={() => void handleCommit()}
            >
              Commit{status.staged.length ? ` (${status.staged.length})` : ''}
            </button>
          </div>
        </div>
      )}

      <div className="gitScroll">
        {/* Staged */}
        <section className="gitGroup">
          <div className="gitGroupHead">
            <button type="button" className="gitGroupToggle" aria-expanded={openGroups.staged} onClick={() => toggleGroup('staged')}>
              {openGroups.staged ? <ChevronDown /> : <ChevronRight />}
              <span>Staged</span>
              <b className="gitCount">{status.staged.length}</b>
            </button>
            {onUnstageAll && status.staged.length > 0 && (
              <button
                type="button"
                className="gitGroupAction"
                disabled={busy}
                onClick={() => void onUnstageAll()}
                title="Unstage all files"
              >
                Unstage all
              </button>
            )}
          </div>
          {openGroups.staged && (
            <div className="gitGroupBody">
              {status.staged.length ? (
                status.staged.map((f) => renderFileRow(f, true))
              ) : (
                <div className="gitGroupEmpty">No staged changes</div>
              )}
            </div>
          )}
        </section>

        {/* Unstaged Changes */}
        <section className="gitGroup">
          <div className="gitGroupHead">
            <button type="button" className="gitGroupToggle" aria-expanded={openGroups.unstaged} onClick={() => toggleGroup('unstaged')}>
              {openGroups.unstaged ? <ChevronDown /> : <ChevronRight />}
              <span>Changes</span>
              <b className="gitCount">{status.unstaged.length}</b>
            </button>
            {onStageAll && (status.unstaged.length > 0 || status.untracked.length > 0) && (
              <button
                type="button"
                className="gitGroupAction"
                disabled={busy}
                onClick={() => void onStageAll()}
                title="Stage all changes"
              >
                Stage all
              </button>
            )}
          </div>
          {openGroups.unstaged && (
            <div className="gitGroupBody">
              {status.unstaged.length ? (
                status.unstaged.map((f) => renderFileRow(f, false))
              ) : (
                <div className="gitGroupEmpty">Working tree clean</div>
              )}
            </div>
          )}
        </section>

        {/* Untracked */}
        {status.untracked.length > 0 && (
          <section className="gitGroup">
            <div className="gitGroupHead">
              <button
                type="button"
                className="gitGroupToggle"
                aria-expanded={openGroups.untracked}
                onClick={() => toggleGroup('untracked')}
              >
                {openGroups.untracked ? <ChevronDown /> : <ChevronRight />}
                <span>Untracked</span>
                <b className="gitCount">{status.untracked.length}</b>
              </button>
            </div>
            {openGroups.untracked && (
              <div className="gitGroupBody">
                {status.untracked.map((f) => renderFileRow(f, false))}
              </div>
            )}
          </section>
        )}

        {/* Stashes */}
        {(onStashSave || stashes.length > 0) && (
          <section className="gitGroup">
            <div className="gitGroupHead">
              <button
                type="button"
                className="gitGroupToggle"
                aria-expanded={openGroups.stashes}
                onClick={() => toggleGroup('stashes')}
              >
                {openGroups.stashes ? <ChevronDown /> : <ChevronRight />}
                <Archive />
                <span>Stashes</span>
                <b className="gitCount">{stashes.length}</b>
              </button>
            </div>
            {openGroups.stashes && (
              <div className="gitGroupBody">
                {onStashSave && (
                  <div className="gitStashForm">
                    <input
                      type="text"
                      value={stashMsg}
                      onChange={(e) => setStashMsg(e.target.value)}
                      placeholder="Stash label (optional)"
                      aria-label="Stash label"
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault()
                          void handleStashSave()
                        }
                      }}
                    />
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleStashSave()}
                    >
                      Save
                    </button>
                  </div>
                )}
                {stashes.length ? (
                  stashes.map((s) => (
                    <div key={s.ref} className="gitStashRow">
                      <div className="gitStashMeta">
                        <strong title={s.message}>{s.message || s.ref}</strong>
                        <small>
                          {s.ref}
                          {s.date ? ` · ${formatCommitDate(s.date)}` : ''}
                        </small>
                      </div>
                      {onStashPop && (
                        <button
                          type="button"
                          title={`Pop ${s.ref}`}
                          disabled={busy}
                          onClick={() => void onStashPop(s.ref)}
                        >
                          <ArchiveRestore />
                          <span>Pop</span>
                        </button>
                      )}
                    </div>
                  ))
                ) : (
                  <div className="gitGroupEmpty">No stashes</div>
                )}
              </div>
            )}
          </section>
        )}

        {/* Recent Commits */}
        {commits.length > 0 && (
          <section className="gitGroup">
            <div className="gitGroupHead">
              <button
                type="button"
                className="gitGroupToggle"
                aria-expanded={openGroups.commits}
                onClick={() => toggleGroup('commits')}
              >
                {openGroups.commits ? <ChevronDown /> : <ChevronRight />}
                <GitCommitHorizontal />
                <span>Recent commits</span>
                <b className="gitCount">{commits.length}</b>
              </button>
            </div>
            {openGroups.commits && (
              <div className="gitGroupBody">
                {commits.map((c) => (
                  <div key={c.hash} className="gitCommitRow" title={c.message}>
                    <div className="gitCommitTitle">{c.message.split('\n')[0]}</div>
                    <div className="gitCommitMeta">
                      <code>{c.shortHash || c.hash.slice(0, 7)}</code>
                      {c.author && <span>{c.author}</span>}
                      {c.date && <span>{formatCommitDate(c.date)}</span>}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  )
}

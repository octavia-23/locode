import { useMemo, useState } from 'react'
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Check,
  Circle,
  FileCode2,
  ListChecks,
  MinusCircle,
  Play,
  Plus,
  RotateCw,
  ShieldCheck,
  Trash2,
  X,
} from 'lucide-react'

export type PlanStepStatus = 'pending' | 'in_progress' | 'done' | 'failed' | 'skipped'

export type PlanStepItem = {
  id: string
  title: string
  detail?: string
  status: PlanStepStatus
}

export type VerificationCheckStatus = 'pass' | 'fail' | 'skipped' | 'running'

export type VerificationCheckItem = {
  id: string
  kind: 'tests' | 'typecheck' | 'build' | 'lint' | string
  label: string
  status: VerificationCheckStatus
  durationMs?: number
  summary?: string
  newFailures?: number
  preExistingFailures?: number
}

export type ProblemItem = {
  id?: string
  file: string
  line?: number
  column?: number
  severity: 'error' | 'warning' | 'info'
  message: string
  source?: string
  preExisting?: boolean
}

export type PlanPanelProps = {
  title: string
  steps: PlanStepItem[]
  editable?: boolean
  busy?: boolean
  approved?: boolean
  verification?: VerificationCheckItem[]
  problems?: ProblemItem[]
  onChangeTitle?: (title: string) => void
  onChangeSteps?: (steps: PlanStepItem[]) => void
  onApprove?: (title: string, steps: PlanStepItem[]) => void | Promise<void>
  onRevise?: (note?: string) => void | Promise<void>
  onCancel?: () => void
  onOpenFile?: (path: string, line?: number) => void
  onRunVerification?: () => void | Promise<void>
}

function formatDuration(ms?: number) {
  if (ms === undefined || !Number.isFinite(ms)) return ''
  if (ms < 1000) return `${Math.round(ms)}ms`
  return `${(ms / 1000).toFixed(1)}s`
}

function StepIcon({ status }: { status: PlanStepStatus }) {
  if (status === 'done') return <Check />
  if (status === 'failed') return <X />
  if (status === 'skipped') return <MinusCircle />
  return <Circle />
}

export default function PlanPanel({
  title,
  steps,
  editable = true,
  busy = false,
  approved = false,
  verification = [],
  problems = [],
  onChangeTitle,
  onChangeSteps,
  onApprove,
  onRevise,
  onCancel,
  onOpenFile,
  onRunVerification,
}: PlanPanelProps) {
  const [newStep, setNewStep] = useState('')
  const [reviseOpen, setReviseOpen] = useState(false)
  const [reviseNote, setReviseNote] = useState('')

  const counts = useMemo(() => {
    const done = steps.filter((s) => s.status === 'done').length
    const failed = steps.filter((s) => s.status === 'failed').length
    const skipped = steps.filter((s) => s.status === 'skipped').length
    const total = steps.length
    const pct = total > 0 ? Math.round(((done + skipped) / total) * 100) : 0
    return { done, failed, skipped, total, pct }
  }, [steps])

  const failureBreakdown = useMemo(() => {
    let added = 0
    let preExisting = 0
    for (const c of verification) {
      added += c.newFailures || 0
      preExisting += c.preExistingFailures || 0
    }
    return { added, preExisting }
  }, [verification])

  function updateStep(id: string, patch: Partial<PlanStepItem>) {
    if (!onChangeSteps) return
    onChangeSteps(steps.map((s) => (s.id === id ? { ...s, ...patch } : s)))
  }

  function removeStep(id: string) {
    if (!onChangeSteps) return
    onChangeSteps(steps.filter((s) => s.id !== id))
  }

  function moveStep(index: number, delta: -1 | 1) {
    if (!onChangeSteps) return
    const target = index + delta
    if (target < 0 || target >= steps.length) return
    const next = steps.slice()
    const [moved] = next.splice(index, 1)
    next.splice(target, 0, moved)
    onChangeSteps(next)
  }

  function addStep(e: React.FormEvent) {
    e.preventDefault()
    if (!onChangeSteps) return
    const trimmed = newStep.trim()
    if (!trimmed) return
    const id = `step-${Date.now()}-${steps.length}`
    onChangeSteps([...steps, { id, title: trimmed, status: 'pending' }])
    setNewStep('')
  }

  async function submitRevise(e: React.FormEvent) {
    e.preventDefault()
    if (!onRevise || busy) return
    await onRevise(reviseNote.trim() || undefined)
    setReviseNote('')
    setReviseOpen(false)
  }

  const canEdit = editable && !busy && Boolean(onChangeSteps)

  return (
    <div className="planPanel">
      <div className="planCard">
        <div className="planHead">
          <ListChecks />
          {editable && onChangeTitle && !busy ? (
            <input
              type="text"
              className="planTitleInput"
              value={title}
              aria-label="Plan title"
              onChange={(e) => onChangeTitle(e.target.value)}
            />
          ) : (
            <strong className="planTitle">{title}</strong>
          )}
          <span className="planProgressText">
            {counts.done}/{counts.total} done
          </span>
        </div>

        <div className="planBar" aria-label={`Plan progress ${counts.pct}%`}>
          <div className="planBarFill" style={{ width: `${counts.pct}%` }} />
        </div>

        <div className="planSteps">
          {steps.length === 0 ? (
            <div className="planEmpty">No steps in this plan yet.</div>
          ) : (
            steps.map((step, idx) => (
              <div key={step.id} className={'planStep ' + step.status}>
                <span className="planStepIcon" title={step.status.replace('_', ' ')}>
                  <StepIcon status={step.status} />
                </span>
                <div className="planStepMain">
                  {canEdit ? (
                    <input
                      type="text"
                      className="planStepInput"
                      value={step.title}
                      aria-label={`Step ${idx + 1}`}
                      onChange={(e) => updateStep(step.id, { title: e.target.value })}
                    />
                  ) : (
                    <span className="planStepTitle">{step.title}</span>
                  )}
                  {step.detail && <small className="planStepDetail">{step.detail}</small>}
                </div>
                {canEdit && (
                  <div className="planStepActions">
                    <button
                      type="button"
                      title="Move up"
                      aria-label="Move step up"
                      disabled={idx === 0}
                      onClick={() => moveStep(idx, -1)}
                    >
                      <ArrowUp />
                    </button>
                    <button
                      type="button"
                      title="Move down"
                      aria-label="Move step down"
                      disabled={idx === steps.length - 1}
                      onClick={() => moveStep(idx, 1)}
                    >
                      <ArrowDown />
                    </button>
                    <button
                      type="button"
                      title="Remove step"
                      aria-label="Remove step"
                      onClick={() => removeStep(step.id)}
                    >
                      <Trash2 />
                    </button>
                  </div>
                )}
              </div>
            ))
          )}
        </div>

        {canEdit && (
          <form className="planAddForm" onSubmit={addStep}>
            <input
              type="text"
              value={newStep}
              onChange={(e) => setNewStep(e.target.value)}
              placeholder="Add a plan step…"
              aria-label="New plan step"
            />
            <button type="submit" disabled={!newStep.trim()}>
              <Plus />
              <span>Add step</span>
            </button>
          </form>
        )}

        {(onApprove || onRevise || onCancel) && (
          <div className="planActions">
            {onCancel && (
              <button type="button" disabled={busy} onClick={onCancel}>
                Cancel
              </button>
            )}
            {onRevise && (
              <button type="button" disabled={busy} onClick={() => setReviseOpen((v) => !v)}>
                <RotateCw />
                <span>Revise</span>
              </button>
            )}
            {onApprove && !approved && (
              <button
                type="button"
                className="planApproveBtn"
                disabled={busy || steps.length === 0}
                onClick={() => void onApprove(title, steps)}
              >
                <Play />
                <span>Approve &amp; Run</span>
              </button>
            )}
          </div>
        )}

        {reviseOpen && onRevise && (
          <form className="planReviseForm" onSubmit={(e) => void submitRevise(e)}>
            <input
              type="text"
              autoFocus
              value={reviseNote}
              onChange={(e) => setReviseNote(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  e.preventDefault()
                  setReviseOpen(false)
                  setReviseNote('')
                }
              }}
              placeholder="What should change in the plan?"
              aria-label="Revision notes"
            />
            <button type="submit" disabled={busy}>
              Send revision
            </button>
          </form>
        )}
      </div>

      {/* Verification Report */}
      {(verification.length > 0 || onRunVerification) && (
        <div className="planCard">
          <div className="planHead">
            <ShieldCheck />
            <strong className="planTitle">Verification report</strong>
            {(failureBreakdown.added > 0 || failureBreakdown.preExisting > 0) && (
              <span className="planFailMeta">
                {failureBreakdown.added > 0 && (
                  <b className="newFail">{failureBreakdown.added} new</b>
                )}
                {failureBreakdown.preExisting > 0 && (
                  <b className="preFail">{failureBreakdown.preExisting} pre-existing</b>
                )}
              </span>
            )}
            {onRunVerification && (
              <button
                type="button"
                className="planVerifyBtn"
                disabled={busy}
                onClick={() => void onRunVerification()}
              >
                <RotateCw />
                <span>Re-run</span>
              </button>
            )}
          </div>

          {!verification.length ? (
            <div className="planEmpty">No verification checks recorded yet.</div>
          ) : (
            <div className="verList">
              {verification.map((c) => (
                <div key={c.id} className={'verRow ' + c.status}>
                  <span className={'verBadge ' + c.status}>
                    {c.status === 'pass'
                      ? 'Pass'
                      : c.status === 'fail'
                        ? 'Fail'
                        : c.status === 'running'
                          ? 'Running'
                          : 'Skipped'}
                  </span>
                  <div className="verMain">
                    <strong>{c.label}</strong>
                    {c.summary && <small>{c.summary}</small>}
                  </div>
                  <div className="verMeta">
                    {c.newFailures ? <span className="newFail">{c.newFailures} new</span> : null}
                    {c.preExistingFailures ? (
                      <span className="preFail">{c.preExistingFailures} pre-existing</span>
                    ) : null}
                    {c.durationMs !== undefined && <small>{formatDuration(c.durationMs)}</small>}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Problems List */}
      {problems.length > 0 && (
        <div className="planCard">
          <div className="planHead">
            <AlertTriangle />
            <strong className="planTitle">Problems</strong>
            <span className="planProgressText">{problems.length}</span>
          </div>
          <div className="probList">
            {problems.map((p, idx) => (
              <button
                key={p.id || `${p.file}:${p.line ?? 0}:${idx}`}
                type="button"
                className={'probRow ' + p.severity}
                disabled={!onOpenFile}
                onClick={() => onOpenFile?.(p.file, p.line)}
                title={`${p.file}${p.line ? `:${p.line}` : ''}`}
              >
                <span className={'probSev ' + p.severity}>{p.severity}</span>
                <span className="probMsg">{p.message}</span>
                <span className="probLoc">
                  <FileCode2 />
                  <code>
                    {p.file.split(/[\\/]/).pop()}
                    {p.line ? `:${p.line}` : ''}
                  </code>
                </span>
                {p.preExisting && <em className="probPre">pre-existing</em>}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

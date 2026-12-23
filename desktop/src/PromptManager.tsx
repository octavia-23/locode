import { useMemo, useState } from 'react'
import {
  BookOpen,
  Check,
  Copy,
  Database,
  FileText,
  Pin,
  PinOff,
  Plus,
  Save,
  Search,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react'

export type PromptCategory =
  | 'Review'
  | 'Refactor'
  | 'Debug'
  | 'Test'
  | 'Architecture'
  | 'Explain'
  | 'Custom'

export type PromptTemplateItem = {
  id: string
  title: string
  category: PromptCategory
  content: string
  description?: string
  pinned?: boolean
  builtin?: boolean
  updatedAt?: string
}

export type ProjectRuleItem = {
  file: string
  path?: string
  content: string
  chars: number
  estimatedTokens: number
  exists?: boolean
}

export type ProjectMemoryItem = {
  id: string
  kind: 'command' | 'convention' | 'note' | string
  key?: string
  value: string
  source?: string
  updatedAt?: string
}

export type PromptManagerTab = 'templates' | 'rules' | 'memory'

export type PromptManagerProps = {
  open?: boolean
  onClose?: () => void
  initialTab?: PromptManagerTab
  templates: PromptTemplateItem[]
  rules?: ProjectRuleItem[]
  editableRuleFiles?: string[]
  memory?: ProjectMemoryItem[]
  busy?: boolean
  error?: string
  onUseTemplate?: (template: PromptTemplateItem) => void
  onSaveTemplate?: (template: {
    id?: string
    title: string
    category: PromptCategory
    content: string
    description?: string
    pinned?: boolean
  }) => void | Promise<void>
  onDeleteTemplate?: (id: string) => void | Promise<void>
  onDuplicateTemplate?: (id: string) => void | Promise<void>
  onPinTemplate?: (id: string, pinned: boolean) => void | Promise<void>
  onSaveRule?: (filename: string, content: string) => void | Promise<void>
  onDeleteRule?: (filename: string) => void | Promise<void>
  onSaveMemory?: (entry: {
    kind: string
    key?: string
    value: string
  }) => void | Promise<void>
  onDeleteMemory?: (id: string) => void | Promise<void>
  onClearMemory?: () => void | Promise<void>
}

const CATEGORIES: Array<'All' | PromptCategory> = [
  'All',
  'Review',
  'Refactor',
  'Debug',
  'Test',
  'Architecture',
  'Explain',
  'Custom',
]

const TEMPLATE_VARS = ['{{file}}', '{{selection}}', '{{diff}}', '{{cwd}}'] as const

function estimateTokens(text: string) {
  if (!text) return 0
  return Math.max(1, Math.ceil(text.length / 3.6))
}

export default function PromptManager({
  open = true,
  onClose,
  initialTab = 'templates',
  templates,
  rules = [],
  editableRuleFiles = ['LOCODE.md', 'AGENTS.md'],
  memory = [],
  busy = false,
  error,
  onUseTemplate,
  onSaveTemplate,
  onDeleteTemplate,
  onDuplicateTemplate,
  onPinTemplate,
  onSaveRule,
  onDeleteRule,
  onSaveMemory,
  onDeleteMemory,
  onClearMemory,
}: PromptManagerProps) {
  const [tab, setTab] = useState<PromptManagerTab>(initialTab)
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState<'All' | PromptCategory>('All')
  const [editingTpl, setEditingTpl] = useState<{
    id?: string
    title: string
    category: PromptCategory
    description: string
    content: string
    pinned: boolean
  } | null>(null)
  const [confirmDeleteTpl, setConfirmDeleteTpl] = useState('')

  // Rules tab state
  const [selectedRuleFile, setSelectedRuleFile] = useState<string>(editableRuleFiles[0] || 'LOCODE.md')
  const [ruleDrafts, setRuleDrafts] = useState<Record<string, string>>({})
  const [savingRule, setSavingRule] = useState(false)
  const [confirmDeleteRule, setConfirmDeleteRule] = useState('')

  // Memory tab state
  const [memKind, setMemKind] = useState<'command' | 'convention' | 'note'>('convention')
  const [memKey, setMemKey] = useState('')
  const [memValue, setMemValue] = useState('')
  const [confirmClearMem, setConfirmClearMem] = useState(false)

  const filteredTemplates = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return templates
      .filter((t) => {
        if (category !== 'All' && t.category !== category) return false
        if (!needle) return true
        return (
          t.title.toLowerCase().includes(needle) ||
          t.content.toLowerCase().includes(needle) ||
          t.category.toLowerCase().includes(needle) ||
          (t.description || '').toLowerCase().includes(needle)
        )
      })
      .slice()
      .sort((a, b) => Number(Boolean(b.pinned)) - Number(Boolean(a.pinned)) || a.title.localeCompare(b.title))
  }, [templates, query, category])

  const ruleMap = useMemo(() => {
    const map = new Map<string, ProjectRuleItem>()
    for (const r of rules) map.set(r.file, r)
    return map
  }, [rules])

  const totalRuleTokens = useMemo(
    () => rules.reduce((sum, r) => sum + (r.estimatedTokens || estimateTokens(r.content)), 0),
    [rules],
  )

  if (!open) return null

  const currentRule = ruleMap.get(selectedRuleFile)
  const ruleBaseline = currentRule?.content ?? ''
  const ruleContent = ruleDrafts[selectedRuleFile] ?? ruleBaseline
  const ruleDirty = ruleContent !== ruleBaseline

  async function handleSaveTemplate(e: React.FormEvent) {
    e.preventDefault()
    if (!editingTpl || !onSaveTemplate || busy) return
    const title = editingTpl.title.trim()
    const content = editingTpl.content.trim()
    if (!title || !content) return
    await onSaveTemplate({
      id: editingTpl.id,
      title,
      category: editingTpl.category,
      description: editingTpl.description.trim() || undefined,
      content,
      pinned: editingTpl.pinned,
    })
    setEditingTpl(null)
  }

  function insertVar(token: string) {
    setEditingTpl((prev) =>
      prev
        ? {
            ...prev,
            content: prev.content
              ? `${prev.content}${prev.content.endsWith(' ') || prev.content.endsWith('\n') ? '' : ' '}${token}`
              : token,
          }
        : prev,
    )
  }

  async function handleSaveRule() {
    if (!onSaveRule || busy || savingRule) return
    setSavingRule(true)
    try {
      await onSaveRule(selectedRuleFile, ruleContent)
      setRuleDrafts((prev) => {
        const next = { ...prev }
        delete next[selectedRuleFile]
        return next
      })
    } finally {
      setSavingRule(false)
    }
  }

  async function handleDeleteRule() {
    if (!onDeleteRule || busy) return
    if (confirmDeleteRule !== selectedRuleFile) {
      setConfirmDeleteRule(selectedRuleFile)
      return
    }
    setConfirmDeleteRule('')
    await onDeleteRule(selectedRuleFile)
    setRuleDrafts((prev) => {
      const next = { ...prev }
      delete next[selectedRuleFile]
      return next
    })
  }

  async function handleAddMemory(e: React.FormEvent) {
    e.preventDefault()
    if (!onSaveMemory || busy) return
    const value = memValue.trim()
    if (!value) return
    await onSaveMemory({
      kind: memKind,
      key: memKey.trim() || undefined,
      value,
    })
    setMemKey('')
    setMemValue('')
  }

  async function handleClearMemory() {
    if (!onClearMemory || busy) return
    if (!confirmClearMem) {
      setConfirmClearMem(true)
      return
    }
    setConfirmClearMem(false)
    await onClearMemory()
  }

  const content = (
    <div className="pmPanel" role="region" aria-label="Prompt and project memory manager">
      <div className="pmHead">
        <div className="pmTitle">
          <Sparkles />
          <strong>Prompts, Rules &amp; Memory</strong>
        </div>
        <div className="pmTabs" role="tablist" aria-label="Prompt manager tabs">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'templates'}
            className={tab === 'templates' ? 'active' : ''}
            onClick={() => setTab('templates')}
          >
            <BookOpen />
            <span>Templates</span>
            <b>{templates.length}</b>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'rules'}
            className={tab === 'rules' ? 'active' : ''}
            onClick={() => setTab('rules')}
          >
            <FileText />
            <span>Project rules</span>
            {totalRuleTokens > 0 && <b>{totalRuleTokens}t</b>}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'memory'}
            className={tab === 'memory' ? 'active' : ''}
            onClick={() => setTab('memory')}
          >
            <Database />
            <span>Memory</span>
            <b>{memory.length}</b>
          </button>
        </div>
        {onClose && (
          <button type="button" className="pmClose" title="Close" aria-label="Close" onClick={onClose}>
            <X />
          </button>
        )}
      </div>

      {error && (
        <div className="pmError" role="alert">
          {error}
        </div>
      )}

      {tab === 'templates' && (
        <div className="pmBody">
          {editingTpl ? (
            <form className="pmForm" onSubmit={(e) => void handleSaveTemplate(e)}>
              <div className="pmFormRow">
                <input
                  type="text"
                  value={editingTpl.title}
                  onChange={(e) => setEditingTpl({ ...editingTpl, title: e.target.value })}
                  placeholder="Template title"
                  aria-label="Template title"
                  autoFocus
                  required
                />
                <select
                  value={editingTpl.category}
                  aria-label="Template category"
                  onChange={(e) =>
                    setEditingTpl({ ...editingTpl, category: e.target.value as PromptCategory })
                  }
                >
                  {CATEGORIES.filter((c): c is PromptCategory => c !== 'All').map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
              <input
                type="text"
                value={editingTpl.description}
                onChange={(e) => setEditingTpl({ ...editingTpl, description: e.target.value })}
                placeholder="Short description (optional)"
                aria-label="Template description"
              />
              <div className="pmVarChips" role="group" aria-label="Insert template variable">
                <span>Insert variable:</span>
                {TEMPLATE_VARS.map((v) => (
                  <button key={v} type="button" onClick={() => insertVar(v)}>
                    {v}
                  </button>
                ))}
                <small className="pmTokenBadge">{estimateTokens(editingTpl.content)} tok</small>
              </div>
              <textarea
                rows={6}
                value={editingTpl.content}
                onChange={(e) => setEditingTpl({ ...editingTpl, content: e.target.value })}
                placeholder="Write reusable prompt instructions…"
                aria-label="Template content"
                required
              />
              <div className="pmFormActions">
                <label className="pmCheck">
                  <input
                    type="checkbox"
                    checked={editingTpl.pinned}
                    onChange={(e) => setEditingTpl({ ...editingTpl, pinned: e.target.checked })}
                  />
                  Pin to top
                </label>
                <button type="button" onClick={() => setEditingTpl(null)}>
                  Cancel
                </button>
                <button
                  type="submit"
                  className="pmPrimary"
                  disabled={busy || !editingTpl.title.trim() || !editingTpl.content.trim()}
                >
                  <Check />
                  <span>{editingTpl.id ? 'Save changes' : 'Create template'}</span>
                </button>
              </div>
            </form>
          ) : (
            <>
              <div className="pmToolbar">
                <label className="pmSearch">
                  <Search />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Search templates…"
                    aria-label="Search templates"
                  />
                </label>
                <select
                  value={category}
                  aria-label="Filter category"
                  onChange={(e) => setCategory(e.target.value as 'All' | PromptCategory)}
                >
                  {CATEGORIES.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
                {onSaveTemplate && (
                  <button
                    type="button"
                    className="pmPrimary"
                    disabled={busy}
                    onClick={() =>
                      setEditingTpl({
                        title: '',
                        category: category === 'All' ? 'Custom' : category,
                        description: '',
                        content: '',
                        pinned: false,
                      })
                    }
                  >
                    <Plus />
                    <span>New</span>
                  </button>
                )}
              </div>

              <div className="pmList">
                {!filteredTemplates.length ? (
                  <div className="pmEmpty">No prompt templates match your filter.</div>
                ) : (
                  filteredTemplates.map((tpl) => (
                    <article key={tpl.id} className={'pmCard' + (tpl.pinned ? ' pinned' : '')}>
                      <div className="pmCardHead">
                        <div className="pmCardMeta">
                          <strong>{tpl.title}</strong>
                          <span className="pmCat">{tpl.category}</span>
                          {tpl.builtin && <span className="pmBuiltin">Built-in</span>}
                          <small className="pmTokenBadge">{estimateTokens(tpl.content)} tok</small>
                        </div>
                        <div className="pmCardActions">
                          {onPinTemplate && (
                            <button
                              type="button"
                              title={tpl.pinned ? 'Unpin' : 'Pin'}
                              disabled={busy}
                              onClick={() => void onPinTemplate(tpl.id, !tpl.pinned)}
                            >
                              {tpl.pinned ? <PinOff /> : <Pin />}
                            </button>
                          )}
                          {onDuplicateTemplate && (
                            <button
                              type="button"
                              title="Duplicate template"
                              disabled={busy}
                              onClick={() => void onDuplicateTemplate(tpl.id)}
                            >
                              <Copy />
                            </button>
                          )}
                          {!tpl.builtin && onSaveTemplate && (
                            <button
                              type="button"
                              title="Edit template"
                              disabled={busy}
                              onClick={() =>
                                setEditingTpl({
                                  id: tpl.id,
                                  title: tpl.title,
                                  category: tpl.category,
                                  description: tpl.description || '',
                                  content: tpl.content,
                                  pinned: Boolean(tpl.pinned),
                                })
                              }
                            >
                              Edit
                            </button>
                          )}
                          {!tpl.builtin && onDeleteTemplate && (
                            confirmDeleteTpl === tpl.id ? (
                              <>
                                <button type="button" onClick={() => setConfirmDeleteTpl('')}>
                                  Cancel
                                </button>
                                <button
                                  type="button"
                                  className="pmDanger"
                                  disabled={busy}
                                  onClick={() => {
                                    setConfirmDeleteTpl('')
                                    void onDeleteTemplate(tpl.id)
                                  }}
                                >
                                  Confirm
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                title="Delete template"
                                disabled={busy}
                                onClick={() => setConfirmDeleteTpl(tpl.id)}
                              >
                                <Trash2 />
                              </button>
                            )
                          )}
                          {onUseTemplate && (
                            <button
                              type="button"
                              className="pmUseBtn"
                              onClick={() => onUseTemplate(tpl)}
                            >
                              Insert
                            </button>
                          )}
                        </div>
                      </div>
                      {tpl.description && <p className="pmDesc">{tpl.description}</p>}
                      <pre className="pmPreview">{tpl.content}</pre>
                    </article>
                  ))
                )}
              </div>
            </>
          )}
        </div>
      )}

      {tab === 'rules' && (
        <div className="pmBody">
          <div className="pmRuleBar">
            <div className="pmRuleFiles" role="group" aria-label="Rule files">
              {editableRuleFiles.map((file) => {
                const info = ruleMap.get(file)
                const draft = ruleDrafts[file]
                const dirty = draft !== undefined && draft !== (info?.content ?? '')
                return (
                  <button
                    key={file}
                    type="button"
                    aria-pressed={selectedRuleFile === file}
                    className={selectedRuleFile === file ? 'active' : ''}
                    onClick={() => {
                      setConfirmDeleteRule('')
                      setSelectedRuleFile(file)
                    }}
                  >
                    {dirty && <span className="unsavedDot" aria-label="Unsaved changes" />}
                    <span>{file}</span>
                    {info?.exists !== false && info?.content && (
                      <small>{info.estimatedTokens || estimateTokens(info.content)}t</small>
                    )}
                  </button>
                )
              })}
            </div>
            <div className="pmRuleStats">
              <span>{ruleContent.length.toLocaleString()} chars</span>
              <span>~{estimateTokens(ruleContent).toLocaleString()} tok</span>
              {totalRuleTokens > 0 && (
                <span className="pmTotalTok">Total overhead: ~{totalRuleTokens.toLocaleString()} tok</span>
              )}
            </div>
          </div>

          <textarea
            className="pmRuleEditor"
            rows={12}
            value={ruleContent}
            onChange={(e) =>
              setRuleDrafts((prev) => ({ ...prev, [selectedRuleFile]: e.target.value }))
            }
            placeholder={`Add project conventions, build/test commands, and guardrails for ${selectedRuleFile}…`}
            aria-label={`Edit ${selectedRuleFile}`}
            disabled={!onSaveRule}
          />

          <div className="pmFormActions">
            {onDeleteRule && (currentRule?.content || currentRule?.exists) && (
              <>
                {confirmDeleteRule === selectedRuleFile && (
                  <button type="button" onClick={() => setConfirmDeleteRule('')}>
                    Cancel
                  </button>
                )}
                <button
                  type="button"
                  className="pmDanger"
                  disabled={busy || savingRule}
                  onClick={() => void handleDeleteRule()}
                >
                  <Trash2 />
                  <span>{confirmDeleteRule === selectedRuleFile ? 'Confirm delete' : 'Delete file'}</span>
                </button>
              </>
            )}
            <span className="pmRuleState">
              {savingRule ? 'Saving…' : ruleDirty ? 'Unsaved changes' : currentRule?.content ? 'Saved' : 'Not created'}
            </span>
            {onSaveRule && (
              <button
                type="button"
                className="pmPrimary"
                disabled={busy || savingRule || !ruleDirty}
                onClick={() => void handleSaveRule()}
              >
                <Save />
                <span>Save {selectedRuleFile}</span>
              </button>
            )}
          </div>
        </div>
      )}

      {tab === 'memory' && (
        <div className="pmBody">
          {onSaveMemory && (
            <form className="pmMemForm" onSubmit={(e) => void handleAddMemory(e)}>
              <select
                value={memKind}
                aria-label="Memory kind"
                onChange={(e) => setMemKind(e.target.value as 'command' | 'convention' | 'note')}
              >
                <option value="convention">Convention</option>
                <option value="command">Command</option>
                <option value="note">Note</option>
              </select>
              <input
                type="text"
                value={memKey}
                onChange={(e) => setMemKey(e.target.value)}
                placeholder="Label (optional)"
                aria-label="Memory label"
              />
              <input
                type="text"
                className="pmMemValInput"
                value={memValue}
                onChange={(e) => setMemValue(e.target.value)}
                placeholder="e.g. npm run typecheck before committing"
                aria-label="Memory value"
                required
              />
              <button type="submit" className="pmPrimary" disabled={busy || !memValue.trim()}>
                <Plus />
                <span>Add</span>
              </button>
            </form>
          )}

          <div className="pmList">
            {!memory.length ? (
              <div className="pmEmpty">
                No learned project memories yet. Verified build/test commands and conventions appear here.
              </div>
            ) : (
              memory.map((item) => (
                <div key={item.id} className="pmMemRow">
                  <span className={'pmMemKind ' + item.kind}>{item.kind}</span>
                  <div className="pmMemText">
                    {item.key && <strong>{item.key}</strong>}
                    <span>{item.value}</span>
                    {item.source && <small>Source: {item.source}</small>}
                  </div>
                  {onDeleteMemory && (
                    <button
                      type="button"
                      title="Delete memory"
                      aria-label="Delete memory"
                      disabled={busy}
                      onClick={() => void onDeleteMemory(item.id)}
                    >
                      <Trash2 />
                    </button>
                  )}
                </div>
              ))
            )}
          </div>

          {onClearMemory && memory.length > 0 && (
            <div className="pmFormActions">
              {confirmClearMem && (
                <button type="button" onClick={() => setConfirmClearMem(false)}>
                  Cancel
                </button>
              )}
              <button
                type="button"
                className={confirmClearMem ? 'pmDanger' : ''}
                disabled={busy}
                onClick={() => void handleClearMemory()}
              >
                <Trash2 />
                <span>{confirmClearMem ? 'Confirm clear all' : 'Clear project memory'}</span>
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  )

  if (!onClose) return content

  return (
    <div
      className="pmOverlay"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div className="pmDialog" role="dialog" aria-modal="true" aria-label="Prompt manager">
        {content}
      </div>
    </div>
  )
}

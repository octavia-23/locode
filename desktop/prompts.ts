import { randomUUID } from 'node:crypto'
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

export type PromptCategory =
  | 'Review'
  | 'Refactor'
  | 'Debug'
  | 'Test'
  | 'Architecture'
  | 'Explain'
  | 'Custom'

export const PROMPT_CATEGORIES: readonly PromptCategory[] = [
  'Review',
  'Refactor',
  'Debug',
  'Test',
  'Architecture',
  'Explain',
  'Custom',
] as const

export const PROMPT_VARIABLES = ['file', 'selection', 'diff', 'cwd'] as const
export type PromptVariable = (typeof PROMPT_VARIABLES)[number]

export type PromptTemplate = {
  id: string
  title: string
  category: PromptCategory
  description?: string
  content: string
  pinned: boolean
  builtIn: boolean
  createdAt: number
  updatedAt: number
}

export type SavePromptTemplateInput = {
  id?: string
  title: string
  category?: PromptCategory
  description?: string
  content: string
  pinned?: boolean
}

export type RenderPromptVars = Partial<Record<PromptVariable, string>>

const MAX_USER_TEMPLATES = 200
const MAX_TITLE_LEN = 120
const MAX_DESCRIPTION_LEN = 300
const MAX_CONTENT_LEN = 32_000
const MAX_STORE_BYTES = 4 * 1024 * 1024

const BUILT_IN_TEMPLATES: readonly PromptTemplate[] = [
  {
    id: 'builtin-explain-code',
    title: 'Explain code',
    category: 'Explain',
    description: 'Walk through how the active file or selection works and highlight edge cases.',
    content:
      'Explain clearly how {{file}} works. Focus on data flow, invariants, and any subtle edge cases.\n\n{{selection}}',
    pinned: true,
    builtIn: true,
    createdAt: 0,
    updatedAt: 0,
  },
  {
    id: 'builtin-review-bugs',
    title: 'Review for bugs',
    category: 'Review',
    description: 'Check the selection or diff for correctness, security, and regression risks.',
    content:
      'Review {{file}} for concrete bugs, race conditions, security flaws, and missing edge-case checks. Cite exact lines and propose minimal root-cause fixes.\n\n{{diff}}\n{{selection}}',
    pinned: true,
    builtIn: true,
    createdAt: 0,
    updatedAt: 0,
  },
  {
    id: 'builtin-write-tests',
    title: 'Write tests',
    category: 'Test',
    description: 'Add focused invariant and edge-case tests matching repository conventions.',
    content:
      'Write thorough tests for {{file}} covering happy paths, error handling, boundary cases, and regressions. Match the test runner and conventions in {{cwd}}.\n\n{{selection}}',
    pinned: false,
    builtIn: true,
    createdAt: 0,
    updatedAt: 0,
  },
  {
    id: 'builtin-refactor-cleanly',
    title: 'Refactor cleanly',
    category: 'Refactor',
    description: 'Improve readability and modularity without changing external behavior.',
    content:
      'Refactor {{file}} to simplify structure and remove duplication while preserving public behavior and types. Run relevant checks after editing.\n\n{{selection}}',
    pinned: false,
    builtIn: true,
    createdAt: 0,
    updatedAt: 0,
  },
  {
    id: 'builtin-debug-failure',
    title: 'Debug failure',
    category: 'Debug',
    description: 'Diagnose root cause of a crash, test failure, or wrong output before editing.',
    content:
      'Diagnose the root cause of the failure involving {{file}}. Trace state transitions from first principles, propose the fix, and verify with tests.\n\n{{selection}}',
    pinned: false,
    builtIn: true,
    createdAt: 0,
    updatedAt: 0,
  },
  {
    id: 'builtin-summarize-diff',
    title: 'Summarize diff',
    category: 'Architecture',
    description: 'Produce a crisp summary of the current changes, risks, and follow-up checks.',
    content:
      'Summarize the current diff in {{cwd}} grouped by behavior change, risk level, and recommended verification steps.\n\n{{diff}}',
    pinned: false,
    builtIn: true,
    createdAt: 0,
    updatedAt: 0,
  },
] as const

type PersistedStore = {
  version: 1
  templates: PromptTemplate[]
  pinnedBuiltIns?: string[]
}

function storeFile(dataDir: string): string {
  return join(dataDir, 'prompts', 'templates.json')
}

function normalizeCategory(value: unknown): PromptCategory {
  if (typeof value === 'string' && (PROMPT_CATEGORIES as readonly string[]).includes(value)) {
    return value as PromptCategory
  }
  return 'Custom'
}

function validateText(raw: unknown, label: string, maxLen: number, allowEmpty = false): string {
  if (typeof raw !== 'string') throw Error(`${label} must be a string.`)
  const trimmed = raw.trim()
  if (!allowEmpty && !trimmed) throw Error(`${label} is required.`)
  if (raw.length > maxLen) throw Error(`${label} exceeds maximum length (${maxLen} chars).`)
  return allowEmpty ? raw.trim() : trimmed
}

function sanitizeStoredTemplate(raw: unknown): PromptTemplate | null {
  if (!raw || typeof raw !== 'object') return null
  const t = raw as Record<string, unknown>
  if (typeof t.id !== 'string' || !t.id.trim() || t.id.startsWith('builtin-')) return null
  if (typeof t.title !== 'string' || !t.title.trim()) return null
  if (typeof t.content !== 'string' || !t.content.trim()) return null
  if (t.title.length > MAX_TITLE_LEN || t.content.length > MAX_CONTENT_LEN) return null
  const now = Date.now()
  return {
    id: t.id.trim().slice(0, 80),
    title: t.title.trim(),
    category: normalizeCategory(t.category),
    ...(typeof t.description === 'string' && t.description.trim()
      ? { description: t.description.trim().slice(0, MAX_DESCRIPTION_LEN) }
      : {}),
    content: t.content,
    pinned: t.pinned === true,
    builtIn: false,
    createdAt: typeof t.createdAt === 'number' && Number.isFinite(t.createdAt) ? t.createdAt : now,
    updatedAt: typeof t.updatedAt === 'number' && Number.isFinite(t.updatedAt) ? t.updatedAt : now,
  }
}

async function readStore(dataDir: string): Promise<PersistedStore> {
  try {
    const raw = await readFile(storeFile(dataDir), 'utf8')
    if (Buffer.byteLength(raw, 'utf8') > MAX_STORE_BYTES) {
      return { version: 1, templates: [] }
    }
    const parsed = JSON.parse(raw) as Partial<PersistedStore>
    if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.templates)) {
      return { version: 1, templates: [] }
    }
    const templates: PromptTemplate[] = []
    const seen = new Set<string>()
    for (const item of parsed.templates) {
      const clean = sanitizeStoredTemplate(item)
      if (!clean || seen.has(clean.id)) continue
      seen.add(clean.id)
      templates.push(clean)
      if (templates.length >= MAX_USER_TEMPLATES) break
    }
    const pinnedBuiltIns = Array.isArray(parsed.pinnedBuiltIns)
      ? parsed.pinnedBuiltIns.filter((id): id is string => typeof id === 'string')
      : undefined
    return {
      version: 1,
      templates,
      ...(pinnedBuiltIns ? { pinnedBuiltIns } : {}),
    }
  } catch {
    return { version: 1, templates: [] }
  }
}

async function writeStore(dataDir: string, store: PersistedStore): Promise<void> {
  const dir = join(dataDir, 'prompts')
  await mkdir(dir, { recursive: true, mode: 0o700 })
  const buf = Buffer.from(JSON.stringify(store, null, 2), 'utf8')
  if (buf.length > MAX_STORE_BYTES) {
    throw Error('Prompt templates storage limit exceeded.')
  }
  const target = storeFile(dataDir)
  const temp = `${target}.tmp-${randomUUID()}`
  try {
    await writeFile(temp, buf, { flag: 'wx', mode: 0o600 })
    await rename(temp, target)
  } finally {
    await rm(temp, { force: true }).catch(() => {})
  }
}

function buildEffectiveList(store: PersistedStore): PromptTemplate[] {
  const pinnedOverride = store.pinnedBuiltIns ? new Set(store.pinnedBuiltIns) : undefined
  const builtIns = BUILT_IN_TEMPLATES.map((tpl) => ({
    ...tpl,
    pinned: pinnedOverride ? pinnedOverride.has(tpl.id) : tpl.pinned,
  }))
  const combined = [...builtIns, ...store.templates]
  return combined.sort(
    (a, b) =>
      Number(b.pinned) - Number(a.pinned) ||
      Number(b.builtIn) - Number(a.builtIn) ||
      b.updatedAt - a.updatedAt ||
      a.title.localeCompare(b.title),
  )
}

export async function listPromptTemplates(dataDir: string): Promise<PromptTemplate[]> {
  const store = await readStore(dataDir)
  return buildEffectiveList(store)
}

export async function savePromptTemplate(
  dataDir: string,
  input: SavePromptTemplateInput,
): Promise<PromptTemplate> {
  if (!input || typeof input !== 'object') throw Error('Prompt template payload is required.')
  const title = validateText(input.title, 'Template title', MAX_TITLE_LEN)
  const content = validateText(input.content, 'Template content', MAX_CONTENT_LEN)
  const description =
    input.description !== undefined
      ? validateText(input.description, 'Template description', MAX_DESCRIPTION_LEN, true)
      : undefined
  const category = normalizeCategory(input.category)

  const store = await readStore(dataDir)
  const now = Date.now()

  if (typeof input.id === 'string' && input.id.startsWith('builtin-')) {
    throw Error('Built-in templates are read-only. Duplicate it to customize.')
  }

  const existingIdx =
    typeof input.id === 'string' && input.id.trim()
      ? store.templates.findIndex((t) => t.id === input.id!.trim())
      : -1

  if (existingIdx >= 0) {
    const current = store.templates[existingIdx]
    const updated: PromptTemplate = {
      ...current,
      title,
      category,
      ...(description !== undefined ? (description ? { description } : { description: undefined }) : {}),
      content,
      pinned: input.pinned !== undefined ? input.pinned === true : current.pinned,
      builtIn: false,
      updatedAt: now,
    }
    if (!updated.description) delete updated.description
    store.templates[existingIdx] = updated
    await writeStore(dataDir, store)
    return updated
  }

  if (store.templates.length >= MAX_USER_TEMPLATES) {
    throw Error(`Maximum number of custom templates reached (${MAX_USER_TEMPLATES}).`)
  }

  const id =
    typeof input.id === 'string' && /^[a-zA-Z0-9_-]{4,80}$/.test(input.id.trim())
      ? input.id.trim()
      : `tpl-${randomUUID()}`

  const created: PromptTemplate = {
    id,
    title,
    category,
    ...(description ? { description } : {}),
    content,
    pinned: input.pinned === true,
    builtIn: false,
    createdAt: now,
    updatedAt: now,
  }
  store.templates.push(created)
  await writeStore(dataDir, store)
  return created
}

export async function deletePromptTemplate(dataDir: string, id: string): Promise<boolean> {
  if (typeof id !== 'string' || !id.trim()) throw Error('Template ID is required.')
  if (id.startsWith('builtin-')) {
    throw Error('Built-in templates cannot be deleted.')
  }
  const store = await readStore(dataDir)
  const before = store.templates.length
  store.templates = store.templates.filter((t) => t.id !== id.trim())
  if (store.templates.length === before) return false
  await writeStore(dataDir, store)
  return true
}

export async function duplicatePromptTemplate(
  dataDir: string,
  id: string,
): Promise<PromptTemplate> {
  if (typeof id !== 'string' || !id.trim()) throw Error('Template ID is required.')
  const store = await readStore(dataDir)
  const all = buildEffectiveList(store)
  const source = all.find((t) => t.id === id.trim())
  if (!source) throw Error('Template not found.')
  return savePromptTemplate(dataDir, {
    title: `${source.title} (Copy)`.slice(0, MAX_TITLE_LEN),
    category: source.category,
    description: source.description,
    content: source.content,
    pinned: false,
  })
}

export async function togglePinPromptTemplate(
  dataDir: string,
  id: string,
  pinned?: boolean,
): Promise<PromptTemplate> {
  if (typeof id !== 'string' || !id.trim()) throw Error('Template ID is required.')
  const targetId = id.trim()
  const store = await readStore(dataDir)

  const builtIn = BUILT_IN_TEMPLATES.find((t) => t.id === targetId)
  if (builtIn) {
    const currentSet = new Set(
      store.pinnedBuiltIns ?? BUILT_IN_TEMPLATES.filter((t) => t.pinned).map((t) => t.id),
    )
    const nextPinned = pinned !== undefined ? pinned === true : !currentSet.has(targetId)
    if (nextPinned) currentSet.add(targetId)
    else currentSet.delete(targetId)
    store.pinnedBuiltIns = Array.from(currentSet)
    await writeStore(dataDir, store)
    return { ...builtIn, pinned: nextPinned }
  }

  const idx = store.templates.findIndex((t) => t.id === targetId)
  if (idx < 0) throw Error('Template not found.')
  const nextPinned = pinned !== undefined ? pinned === true : !store.templates[idx].pinned
  const updated: PromptTemplate = {
    ...store.templates[idx],
    pinned: nextPinned,
    updatedAt: Date.now(),
  }
  store.templates[idx] = updated
  await writeStore(dataDir, store)
  return updated
}

/**
 * Safely substitutes `{{file}}`, `{{selection}}`, `{{diff}}`, and `{{cwd}}`
 * placeholders without executing code or recursively expanding values.
 */
export function renderPromptTemplate(content: string, vars: RenderPromptVars = {}): string {
  if (typeof content !== 'string') return ''
  return content.replace(/\{\{\s*(file|selection|diff|cwd)\s*\}\}/g, (_match, key: PromptVariable) => {
    const val = vars[key]
    return typeof val === 'string' ? val : ''
  })
}

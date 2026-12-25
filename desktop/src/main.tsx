import { lazy, memo, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  chatsApi,
  inferenceApi,
  memoryApi,
  promptsApi,
  route,
  workspaceApi,
  type PromptCategory,
  type PromptTemplate,
  type WorkspaceEntry,
} from './bridge'
import {
  Benchmark,
  Dock,
  Explorer,
  Shell,
  tabs,
  type Calibration,
  type Panel,
  type Step,
} from './Workspace'
import { createRoot } from 'react-dom/client'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { open } from '@tauri-apps/plugin-dialog'
import { imageMimeFromPath } from '../image-formats'
import {
  Activity,
  Archive,
  ArchiveRestore,
  ArrowLeft,
  ArrowUp,
  BookOpen,
  Box,
  Brain,
  Bug,
  Check,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  Cpu,
  Download,
  FileCode2,
  Folder,
  FolderOpen,
  FolderPlus,
  GitBranch,
  ImagePlus,
  Layers,
  ListChecks,
  ListPlus,
  MessageSquare,
  Minus,
  PanelLeft,
  Paperclip,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Rocket,
  Search,
  Settings2,
  ShieldCheck,
  Square,
  SquarePen,
  Trash2,
  X,
  Zap,
} from 'lucide-react'
import '@fontsource-variable/inter/index.css'
import Landscape from './Landscape'
import type { LibraryData, LocalState, ThinkingLevel } from './Library'
import type {
  ProjectMemoryItem,
  ProjectRuleItem,
  PromptTemplateItem,
} from './PromptManager'
import type { OptimizationModeId } from './PerfDashboard'
import mark from '../mark.svg'
import './style.css'
import { Patch, type PatchData } from './Patch'
import CommandPalette, { type PaletteCommand } from './CommandPalette'
import ChatSearch from './ChatSearch'
import { AssistantContent, AssistantFrame, WorkspaceChatImage } from './ChatImages'
import SplitPane, { usePersistedSize } from './SplitPane'
import ModalLayer from './ModalLayer'
import SettingsPanel, { type ThemePref } from './SettingsPanel'
import ComposerPicker, { type ComposerChoice } from './ComposerPicker'
import ConversationScroll from './ConversationScroll'
import { ErrorBoundary } from './ErrorBoundary'
import {
  ContextMeter,
  MentionPopover,
  MessageActionBar,
  PromptQueueBar,
  type ContextBudget,
  type MentionItem,
  type QueuedPrompt,
} from './ChatEnhancements'
import {
  CompactionDivider,
  ContextRingButton,
  type ContextInspectorData,
} from './ContextInspector'
import './experience.css'
import './motion.css'

const LazyLibrary = lazy(() => import('./Library').then((m) => ({ default: m.Library })))
const LazyHardware = lazy(() => import('./Hardware').then((m) => ({ default: m.Hardware })))
const LazyStart = lazy(() => import('./Start').then((m) => ({ default: m.Start })))
const LazyPromptManager = lazy(() => import('./PromptManager'))

const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144] as const
const THINKING_LEVELS: ReadonlyArray<{
  id: ThinkingLevel
  label: string
  short: string
  detail: string
}> = [
  { id: 'off', label: 'Off', short: 'Off', detail: 'No internal reasoning' },
  { id: 'on', label: 'On', short: 'On', detail: 'Model reasoning enabled' },
  { id: 'minimal', label: 'Minimal', short: 'Min', detail: 'Light reasoning' },
  { id: 'low', label: 'Low', short: 'Low', detail: 'Brief reasoning' },
  { id: 'medium', label: 'Medium', short: 'Med', detail: 'Balanced reasoning' },
  { id: 'high', label: 'High', short: 'High', detail: 'Deeper reasoning' },
  { id: 'xhigh', label: 'Extra High', short: 'XHigh', detail: 'Extended reasoning' },
  { id: 'max', label: 'Max', short: 'Max', detail: 'Highest reasoning' },
]

type EngineConfig = {
  preferredEngine?: 'auto' | 'llamacpp' | 'strata'
  serverPath?: string
  device?: string
  nGpuLayers?: number
  cpuMoeLayers?: number
  threads?: number
  cacheTypeK?: string
  cacheTypeV?: string
  strictAccuracy?: boolean
  specType?: 'off' | 'ngram-simple' | 'draft-mtp' | 'ngram-mod'
  specDraftMax?: number
  reasoningBudget?: number
  extraArgs?: string
  optimizationMode?: OptimizationModeId
}
type AgentMode =
  | 'auto'
  | 'ask'
  | 'plan'
  | 'build'
  | 'debug'
  | 'review'
  | 'refactor'
  | 'test'
  | 'research'
const AGENT_MODES: Array<{ id: AgentMode; label: string; detail: string }> = [
  { id: 'auto', label: 'Auto', detail: 'Infer mode from prompt' },
  { id: 'ask', label: 'Ask', detail: 'Read-only Q&A' },
  { id: 'plan', label: 'Plan', detail: 'Draft plan without edits' },
  { id: 'build', label: 'Build', detail: 'Implement features & edits' },
  { id: 'debug', label: 'Debug', detail: 'Diagnose & fix bugs' },
  { id: 'review', label: 'Review', detail: 'Read-only code review' },
  { id: 'refactor', label: 'Refactor', detail: 'Restructure safely' },
  { id: 'test', label: 'Test', detail: 'Write & run tests' },
  { id: 'research', label: 'Research', detail: 'Read-only exploration' },
]
const OPTIMIZATION_MODES: OptimizationModeId[] = [
  'performance',
  'balanced',
  'low-memory',
  'battery-saver',
]
type Provider = { name: string; defaultModel: string; type: string }
type Config = { provider: string; model: string; endpoint: string; gguf?: string }
type ChatImage = { url?: string; name?: string }
type Message = {
  snapshotId?: string
  undone?: boolean
  patch?: PatchData
  status?: string
  changeId?: string
  type: string
  text: string
  images?: ChatImage[]
  name?: string
  after?: string
  failed?: boolean
  beforeTokens?: number
  afterTokens?: number
  turn?: number
}
type Chat = {
  id: string
  cwd: string
  title: string
  messages: Message[]
  steps?: Step[]
  pinned?: boolean
  archived?: boolean
  updatedAt?: number
}
type Demo = { cwd: string; prompt: string; file: string; title: string; summary: string }
type Metrics = { tokens: number; prefillTps?: number; genTps?: number; liveGenTps?: number }
type AgentEvent = Message & {
  id?: string
  chatId?: string
  transient?: boolean
  budget?: ContextInspectorData
  beforeTokens?: number
  afterTokens?: number
  turn?: number
  providers: Provider[]
  ticket: string
  reason: string
  cancelled: boolean
  tokens: number
  prefillTps?: number
  genTps?: number
  url?: string
  models: string[]
  endpoint: string
}
type TriggerState = {
  kind: 'at' | 'slash'
  start: number
  end: number
  query: string
}
type EditingTarget = {
  chatId: string
  index: number
  originalText: string
}

const emptyMetrics: Metrics = { tokens: 0 }
const emptyStreamTiming = { start: 0, chunks: 0, lastUpdate: 0 }
const emptySteps: Step[] = []
const MAX_STORED_IMAGE_LEN = 500_000
const CHAT_SAVE_DEBOUNCE_MS = 450
const MAX_RECENT_COMMANDS = 8
const DEFAULT_CONTEXT_BUDGET = 32768

const MAIN_UI_STYLES = `
.splitSidebarWrap,
.splitExplorerWrap,
.splitDockWrap {
  display: flex;
  flex: 1;
  width: 100%;
  height: 100%;
  min-width: 0;
  min-height: 0;
}
.splitSidebarWrap > aside,
.splitExplorerWrap > .explorer,
.splitDockWrap > .sideDock {
  flex: 1 1 auto;
  width: 100%;
  min-width: 0;
}
.chatRow {
  display: flex;
  align-items: center;
  position: relative;
  border-radius: 8px;
  min-width: 0;
}
.chatRow:hover,
.chatRow:focus-within {
  background: var(--hover);
}
.chatRow.active {
  background: var(--active);
  color: var(--text-strong);
}
.chatRowMain {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  justify-content: flex-start;
  padding: 9px 10px 9px 12px;
  gap: 9px;
  font-weight: 480;
  font-size: 13.5px;
  background: transparent;
  text-align: left;
}
.chatRowMain:hover:enabled {
  background: transparent;
}
.chatRowMain svg {
  width: 15px;
  height: 15px;
  flex: none;
}
.chatRowMain .pinBadge {
  width: 12px;
  height: 12px;
  color: var(--accent-ink);
}
.chatRowMain span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.chatRowMain em.archTag {
  font-style: normal;
  font-size: 10px;
  color: var(--muted);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 1px 4px;
  margin-left: auto;
  flex: none;
}
.chatRowActions {
  display: none;
  align-items: center;
  gap: 1px;
  padding-right: 4px;
  flex: none;
}
.chatRow:hover .chatRowActions,
.chatRow:focus-within .chatRowActions {
  display: inline-flex;
}
.chatRowActions button {
  padding: 4px;
  border-radius: 5px;
  color: var(--muted);
}
.chatRowActions button:hover:enabled {
  color: var(--text-strong);
  background: var(--surface);
}
.chatRowActions svg {
  width: 13px;
  height: 13px;
}
.chatRenameForm {
  flex: 1;
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 4px 6px;
}
.chatRenameForm input {
  flex: 1;
  min-width: 0;
  padding: 4px 7px;
  border-radius: 6px;
  border: 1px solid var(--accent-ring);
  background: var(--surface);
  font-size: 12.5px;
  color: var(--text-strong);
}
.chatRenameForm button {
  padding: 4px;
  color: var(--text-control);
}
.chatRenameForm svg {
  width: 13px;
  height: 13px;
}
.archiveToggle {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  font-weight: 500;
  padding: 2px 6px;
  border-radius: 6px;
  color: var(--muted);
}
.archiveToggle[aria-pressed='true'] {
  background: var(--accent-soft);
  color: var(--accent-ink);
}
.archiveToggle svg {
  width: 12px;
  height: 12px;
}
.chatTopBar {
  display: flex;
  align-self: stretch;
  align-items: center;
  justify-content: flex-end;
  flex-wrap: wrap;
  gap: 4px;
  padding: 6px 14px 0;
  flex: none;
}
.chatTopBar button {
  flex: none;
  font-size: 11.5px;
  color: var(--muted);
  padding: 4px 7px;
  gap: 5px;
  border-radius: 6px;
}
.chatTopBar button:hover:enabled {
  color: var(--text-strong);
  background: var(--hover-soft);
}
.chatTopBar svg {
  width: 13px;
  height: 13px;
}
.chatTopTitle {
  flex: 1 1 12ch;
  min-width: 0;
  font-size: 12.5px;
  font-weight: 550;
  color: var(--text-soft);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.msgItem {
  display: flex;
  flex-direction: column;
  gap: 4px;
  position: relative;
}
.msgItem.isUser {
  align-items: flex-end;
}
.msgItem.isAssistant {
  align-items: flex-start;
}
.msgItem > .user,
.msgItem > .assistant {
  align-self: auto;
  max-width: 88%;
}
.msgItem.isAssistant > .assistant {
  max-width: 100%;
  width: 100%;
}
.msgItem .msgActions {
  opacity: 0;
  transition: opacity 0.14s;
}
.msgItem:hover .msgActions,
.msgItem:focus-within .msgActions {
  opacity: 1;
}
.msgItem.isAssistant .msgActions {
  margin-left: 35px;
}
.composerArea {
  position: relative;
  display: flex;
  flex-direction: column;
}
.mentionDock {
  position: absolute;
  left: 0;
  right: 0;
  bottom: calc(100% + 6px);
  z-index: 35;
}
.editBanner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
  padding: 6px 10px;
  border-radius: 10px;
  border: 1px solid var(--line-card);
  background: var(--accent-soft);
  color: var(--accent-ink);
  font-size: 12px;
}
.editBanner button {
  padding: 2px 7px;
  font-size: 11.5px;
  color: inherit;
  border: 1px solid color-mix(in srgb, var(--accent) 30%, transparent);
  background: var(--surface);
  border-radius: 6px;
}
.busySearchHint {
  font-size: 12px;
  color: var(--accent-ink);
  background: var(--accent-soft);
  border: 1px solid color-mix(in srgb, var(--accent) 28%, transparent);
  border-radius: 8px;
  padding: 6px 10px;
  margin: 0 0 8px;
}
.queueToggleBtn {
  font-size: 11.5px;
  color: var(--accent-ink);
  background: var(--accent-soft);
  padding: 5px 9px;
  border-radius: 8px;
  gap: 5px;
}
.queueToggleBtn:disabled {
  opacity: 0.45;
}
`

const SLASH_COMMANDS: Array<{ id: string; label: string; detail: string; value: string }> = [
  {
    id: '/explain',
    label: '/explain',
    detail: 'Explain how the selected code or project works',
    value: 'Explain how this works step by step: ',
  },
  {
    id: '/fix',
    label: '/fix',
    detail: 'Diagnose and fix a bug or failing test',
    value: 'Diagnose and fix the following issue: ',
  },
  {
    id: '/test',
    label: '/test',
    detail: 'Write targeted unit or regression tests',
    value: 'Write thorough unit and edge-case tests for ',
  },
  {
    id: '/review',
    label: '/review',
    detail: 'Review code for bugs, edge cases, and security issues',
    value: 'Review the following code for bugs, edge cases, and security risks: ',
  },
  {
    id: '/refactor',
    label: '/refactor',
    detail: 'Refactor cleanly without altering behavior',
    value: 'Refactor the following cleanly while preserving behavior: ',
  },
  {
    id: '/plan',
    label: '/plan',
    detail: 'Draft an implementation plan before editing',
    value: 'Create a concise implementation plan (do not edit files yet) for: ',
  },
]

function persistChats(chats: Chat[]) {
  return chats.map((c) => ({
    ...c,
    messages: c.messages.map((m) =>
      m.images
        ? {
            ...m,
            images: m.images.map((img) =>
              img.url && img.url.length <= MAX_STORED_IMAGE_LEN ? img : { name: img.name },
            ),
          }
        : m,
    ),
  }))
}

function savedContext(): number | undefined {
  const value = saved<unknown>('context', undefined)
  return typeof value === 'number' && Number.isInteger(value) && value >= 2048 && value <= 262144
    ? value
    : undefined
}

function savedThinking(): ThinkingLevel {
  const value = saved<unknown>('thinking', 'medium')
  return THINKING_LEVELS.some((t) => t.id === value) ? (value as ThinkingLevel) : 'medium'
}
function savedTheme(): ThemePref {
  const value = saved<unknown>('theme', 'system')
  return value === 'light' || value === 'dark' ? value : 'system'
}
function savedOptimizationMode(): OptimizationModeId {
  try {
    const raw = localStorage.getItem('locode.optimizationMode')
    if (raw && OPTIMIZATION_MODES.includes(raw as OptimizationModeId)) {
      return raw as OptimizationModeId
    }
    const parsed = raw ? JSON.parse(raw) : null
    if (typeof parsed === 'string' && OPTIMIZATION_MODES.includes(parsed as OptimizationModeId)) {
      return parsed as OptimizationModeId
    }
  } catch {
    // Ignore storage errors
  }
  return 'balanced'
}
function savedAgentMode(): AgentMode {
  try {
    const raw = localStorage.getItem('locode.agentMode')
    if (raw && AGENT_MODES.some((m) => m.id === raw)) {
      return raw as AgentMode
    }
    const parsed = raw ? JSON.parse(raw) : null
    if (typeof parsed === 'string' && AGENT_MODES.some((m) => m.id === parsed)) {
      return parsed as AgentMode
    }
  } catch {
    // Ignore storage errors
  }
  return 'auto'
}
function resolvedDark(pref: ThemePref): boolean {
  return (
    pref === 'dark' ||
    (pref === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches)
  )
}
const formatCtx = (value?: number) => (value ? Math.round(value / 1024) + 'K' : 'Auto')
const defaults: Config = { provider: 'llamacpp', model: 'Choose model', endpoint: '' }
const labels: Record<string, string> = {
  lmstudio: 'LM Studio',
  ollama: 'Ollama',
  llamacpp: 'llama.cpp',
  nim: 'NVIDIA NIM',
  openai: 'OpenAI',
  openrouter: 'OpenRouter',
  vllm: 'vLLM',
}
const label = (name: string) => labels[name] || name[0].toUpperCase() + name.slice(1)
const basename = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() || path
const native = isTauri()
const send = (message: object) => invoke<void>('request', { message })
const suggestions = [
  {
    icon: GitBranch,
    title: 'Explore codebase',
    prompt: 'Walk me through the architecture of this project and its main entry points.',
  },
  { icon: Bug, title: 'Fix a bug', prompt: 'Help me diagnose and fix this bug: ' },
  {
    icon: ListChecks,
    title: 'Write tests',
    prompt: 'Find gaps in test coverage and write tests for ',
  },
]

function saved<T>(key: string, fallback: T): T {
  try {
    return JSON.parse(localStorage.getItem(key) || 'null') ?? fallback
  } catch {
    return fallback
  }
}

function windowButton(action: 'close' | 'toggleMaximize' | 'minimize') {
  if (native) void getCurrentWindow()[action]()
}

function sortChats(list: Chat[]): Chat[] {
  return [...list].sort((a, b) => {
    const pinDiff = Number(Boolean(b.pinned)) - Number(Boolean(a.pinned))
    if (pinDiff !== 0) return pinDiff
    return (b.updatedAt || 0) - (a.updatedAt || 0)
  })
}

function safeFileSlug(title: string): string {
  const cleaned = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48)
  return cleaned || 'conversation'
}

function formatChatMarkdown(chat: Chat): string {
  const lines: string[] = [
    `# ${chat.title}`,
    '',
    `- Project: \`${chat.cwd}\``,
    `- Exported: ${new Date().toISOString()}`,
    '',
    '---',
    '',
  ]
  for (const m of chat.messages) {
    if (m.type === 'user') {
      lines.push('## User', '', m.text || '', '')
    } else if (m.type === 'assistant') {
      lines.push('## Assistant', '', m.text || '', '')
    } else if (m.type === 'reasoning') {
      lines.push(`<details><summary>${m.name || 'Reasoning'}</summary>`, '', '```', m.text || '', '```', '</details>', '')
    } else if (m.type === 'tool' || m.type === 'diff') {
      lines.push(`### ${m.type === 'diff' ? 'Diff' : 'Tool'}: ${m.name || ''}`, '', '```', m.text || '', '```', '')
      if (m.after !== undefined) {
        lines.push('After:', '', '```', m.after, '```', '')
      }
    } else if (m.type === 'patch' && m.patch) {
      lines.push(`### Patch: ${m.name || ''}`, '', `Status: ${m.undone ? 'undone' : m.status || 'proposed'}`, '')
    } else if (m.text) {
      lines.push(`> **${m.type}**: ${m.text}`, '')
    }
  }
  return lines.join('\n')
}

function downloadText(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function parseComposerTrigger(text: string, cursor: number): TriggerState | null {
  const safeCursor = Math.max(0, Math.min(text.length, cursor))
  const before = text.slice(0, safeCursor)
  // Slash command only at the very start of the prompt (no spaces yet)
  const slashMatch = /^\/([^\s]*)$/.exec(before)
  if (slashMatch) {
    return { kind: 'slash', start: 0, end: safeCursor, query: slashMatch[1] }
  }
  // @mention preceded by start-of-string or whitespace (not inside emails like a@b.com)
  const atMatch = /(^|\s)@([^\s"]*)$/.exec(before)
  if (atMatch) {
    const start = safeCursor - atMatch[2].length - 1
    return { kind: 'at', start, end: safeCursor, query: atMatch[2] }
  }
  return null
}

function extractMentionedFiles(text: string): string[] {
  const found: string[] = []
  const quoted = /@"([^"]+)"/g
  let match: RegExpExecArray | null
  while ((match = quoted.exec(text)) !== null) {
    found.push(match[1])
  }
  const bare = /(?:^|\s)@([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+)(?=\s|$)/g
  while ((match = bare.exec(text)) !== null) {
    found.push(match[1])
  }
  return found
}

function estimateTokens(text: string): number {
  if (!text) return 0
  return Math.max(1, Math.ceil(text.length / 4))
}

function computeContextBudget(
  chat: Chat | undefined,
  prompt: string,
  maxTokens: number,
  fastMode: boolean,
): { budget: ContextBudget; visibleFiles: string[] } {
  const systemTokens = fastMode ? 480 : 1200
  const toolsTokens = fastMode ? 650 : 2100
  let historyTokens = 0
  const fileSet = new Set<string>()
  if (chat) {
    for (const m of chat.messages) {
      if (typeof m.text === 'string') {
        historyTokens += estimateTokens(m.text)
        if (m.type === 'user') {
          for (const f of extractMentionedFiles(m.text)) fileSet.add(f)
        }
      }
      if (m.type === 'patch' && m.name) fileSet.add(m.name)
    }
  }
  historyTokens += estimateTokens(prompt)
  for (const f of extractMentionedFiles(prompt)) fileSet.add(f)
  const visibleFiles = Array.from(fileSet).slice(0, 16)
  const workingSetTokens = visibleFiles.length * 180
  const usedTokens = systemTokens + toolsTokens + historyTokens + workingSetTokens
  const freeBudgetTokens = Math.max(0, maxTokens - usedTokens)
  const utilization = maxTokens > 0 ? usedTokens / maxTokens : 0
  return {
    budget: {
      systemTokens,
      toolsTokens,
      historyTokens,
      workingSetTokens,
      usedTokens,
      freeBudgetTokens,
      maxTokens,
      utilization,
      overBudget: usedTokens > maxTokens,
      shouldCompact: utilization >= 0.8,
    },
    visibleFiles,
  }
}

function App() {
  const [projects, setProjects] = useState(() => saved<string[]>('projects', []))
  const [cwd, setCwd] = useState(projects[0] || '')
  const [chats, setChats] = useState<Chat[]>(() => saved<Chat[]>('chats', []))
  const [starting, setStarting] = useState(
    () => !projects.length && !chats.length && !saved('onboarded', false),
  )
  const [creating, setCreating] = useState(false)
  const [demo, setDemo] = useState<Demo>()
  const [override, setFast] = useState<boolean | undefined>(() => saved('fastLocal', undefined))
  const [cal, setCal] = useState<Calibration>()
  const fast = override ?? cal?.result?.fast ?? false
  const [panel, setPanel] = useState<Panel>('')
  const [closingPanel, setClosingPanel] = useState<Panel>('')
  const [path, setPath] = useState('')
  const [revision, revise] = useState(0)
  const [wide, widen] = useState(false)
  const [shells, setShells] = useState<string[]>([])
  const [shell, showShell] = useState(false)
  const [selected, setSelected] = useState('')
  const [followRequest, requestFollow] = useState(0)
  const [collapsed, collapse] = useState(false)
  const [modal, setModal] = useState('')
  const [settingsFocus, setSettingsFocus] = useState<'' | 'Models' | 'Model settings'>('')
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [promptManagerOpen, setPromptManagerOpen] = useState(false)
  const [promptTemplates, setPromptTemplates] = useState<PromptTemplateItem[]>([])
  const [projectRules, setProjectRules] = useState<ProjectRuleItem[]>([])
  const [editableRuleFiles, setEditableRuleFiles] = useState<string[]>(['LOCODE.md', 'AGENTS.md'])
  const [projectMemoryItems, setProjectMemoryItems] = useState<ProjectMemoryItem[]>([])
  const [promptManagerBusy, setPromptManagerBusy] = useState(false)
  const [promptManagerError, setPromptManagerError] = useState('')
  const [recentCommandIds, setRecentCommandIds] = useState<string[]>(() =>
    saved<string[]>('recentCommands', []).slice(0, MAX_RECENT_COMMANDS),
  )
  const [showArchived, setShowArchived] = useState(false)
  const [editingChatId, setEditingChatId] = useState('')
  const [editingTitle, setEditingTitle] = useState('')
  const [editingMessage, setEditingMessage] = useState<EditingTarget | null>(null)
  const [queuedPrompts, setQueuedPrompts] = useState<QueuedPrompt[]>([])
  const [workspaceFiles, setWorkspaceFiles] = useState<WorkspaceEntry[]>([])
  const [mentionTrigger, setMentionTrigger] = useState<TriggerState | null>(null)
  const [mentionActiveIdx, setMentionActiveIdx] = useState(0)
  const [config, setConfig] = useState(() => saved('model', defaults))
  const [engine, setEngine] = useState<EngineConfig>(() => saved<EngineConfig>('engine', {}))
  const [optimizationMode, setOptimizationMode] = useState<OptimizationModeId>(() =>
    savedOptimizationMode(),
  )
  const [agentMode, setAgentMode] = useState<AgentMode>(() => savedAgentMode())
  const [backendBudgets, setBackendBudgets] = useState<Record<string, ContextInspectorData>>({})
  const [engineDraft, setEngineDraft] = useState<EngineConfig>({})
  const [strataStatus, setStrataStatus] = useState<{
    installed: boolean
    canPreparePack: boolean
    canServeOpenAI: boolean
  } | null>(null)
  const [strataBusy, setStrataBusy] = useState(false)
  const [strataNote, setStrataNote] = useState('')
  const [library, setLibrary] = useState<LibraryData>()
  const [local, setLocal] = useState<LocalState>({})
  const [draft, setDraft] = useState(config)
  const [secret, setSecret] = useState('')
  const [credential, setCredential] = useState('')
  const [providers, setProviders] = useState<Provider[]>([])
  const [discovery, setDiscovery] = useState<AgentEvent>()
  const [prompt, setPrompt] = useState('')
  const [auto, setAuto] = useState(false)
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('')
  const [stream, setStream] = useState('')
  const [notice, setNotice] = useState('')
  const [approval, setApproval] = useState<AgentEvent>()
  const [metrics, setMetrics] = useState<Metrics>(emptyMetrics)
  const [reasoningStream, setReasoningStream] = useState('')
  const [reasoningSec, setReasoningSec] = useState(0)
  const [contextPref, setContextPref] = useState<number | undefined>(() => savedContext())
  const [thinkingPref, setThinkingPref] = useState<ThinkingLevel>(() => savedThinking())
  const [themePref, setThemePref] = useState<ThemePref>(() => savedTheme())
  const [dark, setDark] = useState(() => resolvedDark(savedTheme()))
  const [mmprojMap, setMmprojMap] = useState<Record<string, string | null>>(() =>
    saved<Record<string, string | null>>('mmprojByModel', {}),
  )
  const [pendingImages, setPendingImages] = useState<Array<{ url: string; name: string }>>([])

  const [sidebarSize, setSidebarSize] = usePersistedSize('locode.split.sidebar', 244, 180, 420)
  const [dockSize, setDockSize] = usePersistedSize('locode.split.dock', 540, 320, 960)
  const [expandedByCwd, setExpandedByCwd] = useState<Record<string, string[]>>({})
  const [editorTabsByCwd, setEditorTabsByCwd] = useState<Record<string, string[]>>({})
  const [dirtyPathsByCwd, setDirtyPathsByCwd] = useState<Record<string, string[]>>({})

  const input = useRef<HTMLTextAreaElement>(null)
  const dockRef = useRef<HTMLDivElement>(null)
  const running = useRef({ id: '', chat: '' })
  const contextRef = useRef(contextPref)
  const thinkingRef = useRef(thinkingPref)
  const engineRef = useRef(engine)
  const optimizationModeRef = useRef(optimizationMode)
  const mmprojRef = useRef(mmprojMap)
  const streamTiming = useRef({ ...emptyStreamTiming })
  const reasoningTiming = useRef({ start: 0, text: '' })
  const chatsHydratedRef = useRef(false)
  const chatsLoadStartedRef = useRef(false)
  const chatsLatestRef = useRef(chats)
  const lastRunCancelledRef = useRef(false)
  const cancelRenameRef = useRef(false)
  const saveTimerRef = useRef<number | null>(null)
  const saveErrorShownRef = useRef(false)

  chatsLatestRef.current = chats

  const selectedChat = chats.find((c) => c.id === selected)
  const edits = useMemo(
    () => chats
      .filter((c) => c.cwd === cwd)
      .flatMap((c) => c.messages.filter((m) => m.type === 'patch' && m.patch).reverse()),
    [chats, cwd],
  )
  const docked = panel !== '' && (panel !== 'Files' || !!path)
  const exitingDock = !docked && closingPanel !== ''
  const visibleDockPanel = docked ? panel : closingPanel
  const ready = providers.length > 0
  const managed = config.provider === 'llamacpp' && !config.endpoint
  const [guided, setGuided] = useState(false)
  const fastMode = managed && (fast || guided)

  const archivedCount = useMemo(() => chats.filter((c) => Boolean(c.archived)).length, [chats])
  const visibleChats = useMemo(
    () => sortChats(chats.filter((c) => (showArchived ? true : !c.archived))),
    [chats, showArchived],
  )
  const searchableChats = useMemo(() => modal === 'Search chats' ? sortChats(chats) : [], [chats, modal])

  const localCaps =
    config.provider === 'llamacpp' && !local.loading ? local.thinkingCaps : undefined
  const availableThinking = (() => {
    if (localCaps) {
      if (!localCaps.supported) return []
      if (localCaps.efforts.length > 0) {
        return THINKING_LEVELS.filter((l) => l.id === 'off' || localCaps.efforts.includes(l.id))
      }
      return THINKING_LEVELS.filter((l) => l.id === 'off' || l.id === 'on')
    }
    return THINKING_LEVELS.filter((l) => ['off', 'low', 'medium', 'high', 'max'].includes(l.id))
  })()
  const effectiveThinking =
    availableThinking.length === 0
      ? undefined
      : availableThinking.find((t) => t.id === thinkingPref) ||
        availableThinking.find((t) => t.id === 'medium') ||
        availableThinking[availableThinking.length - 1]
  const thinkingSpec = effectiveThinking || THINKING_LEVELS[0]
  const activeContext =
    !local.loading && local.path && local.context
      ? local.context
      : (contextPref ?? (config.provider === 'llamacpp' ? library?.hardware.context : undefined))
  contextRef.current = contextPref
  thinkingRef.current = thinkingSpec.id
  engineRef.current = engine
  optimizationModeRef.current = optimizationMode
  mmprojRef.current = mmprojMap

  const contextMeterData = useMemo(() => {
    if (!selectedChat) return null
    const estimated = computeContextBudget(
      selectedChat,
      prompt,
      activeContext || DEFAULT_CONTEXT_BUDGET,
      fastMode,
    )
    const live = backendBudgets[selectedChat.id]
    if (!live) return estimated
    const totalMax =
      live.maxTokens ||
      activeContext ||
      Math.max(1, live.usedTokens + Math.max(0, live.freeBudgetTokens))
    return {
      budget: { ...live, maxTokens: totalMax },
      visibleFiles: estimated.visibleFiles,
    }
  }, [selectedChat, prompt, activeContext, fastMode, backendBudgets])

  const mentionItems = useMemo<MentionItem[]>(() => {
    if (!mentionTrigger) return []
    const q = mentionTrigger.query.toLowerCase()
    if (mentionTrigger.kind === 'slash') {
      return SLASH_COMMANDS.filter(
        (cmd) =>
          !q ||
          cmd.label.toLowerCase().includes(q) ||
          cmd.detail.toLowerCase().includes(q),
      ).map((cmd) => ({
        id: cmd.id,
        label: cmd.label,
        value: cmd.value,
        category: 'command' as const,
        detail: cmd.detail,
      }))
    }
    const items: MentionItem[] = []
    const seenFolders = new Set<string>()
    for (const entry of workspaceFiles) {
      if (entry.dir) {
        if (!seenFolders.has(entry.path)) {
          seenFolders.add(entry.path)
          items.push({
            id: 'dir:' + entry.path,
            label: entry.path,
            value: `@"${entry.path}" `,
            category: 'folder',
            detail: basename(entry.path),
          })
        }
        continue
      }
      const norm = entry.path.replace(/\\/g, '/')
      const slashIdx = norm.lastIndexOf('/')
      if (slashIdx > 0) {
        const dirPath = norm.slice(0, slashIdx)
        if (!seenFolders.has(dirPath)) {
          seenFolders.add(dirPath)
          items.push({
            id: 'dir:' + dirPath,
            label: dirPath,
            value: `@"${dirPath}" `,
            category: 'folder',
          })
        }
      }
      items.push({
        id: 'file:' + entry.path,
        label: basename(entry.path),
        value: `@"${entry.path}" `,
        category: 'file',
        detail: entry.path,
      })
    }
    const filtered = q
      ? items.filter(
          (item) =>
            item.label.toLowerCase().includes(q) ||
            (item.detail && item.detail.toLowerCase().includes(q)),
        )
      : items
    filtered.sort((a, b) => {
      if (q) {
        const aStarts = a.label.toLowerCase().startsWith(q) ? 0 : 1
        const bStarts = b.label.toLowerCase().startsWith(q) ? 0 : 1
        if (aStarts !== bStarts) return aStarts - bStarts
      }
      if (a.category !== b.category) return a.category === 'file' ? -1 : 1
      return a.label.localeCompare(b.label)
    })
    return filtered.slice(0, 24)
  }, [mentionTrigger, workspaceFiles])

  useEffect(() => {
    setMentionActiveIdx(0)
  }, [mentionTrigger?.kind, mentionTrigger?.query])

  const hydrateChatsOnce = useCallback(async () => {
    if (!native || chatsLoadStartedRef.current) return
    chatsLoadStartedRef.current = true
    try {
      const loaded = await chatsApi.load<Chat>()
      if (Array.isArray(loaded) && loaded.length > 0) {
        setChats((current) => {
          if (!current.length) return loaded
          const ids = new Set(loaded.map((c) => c.id))
          return [...current.filter((c) => !ids.has(c.id)), ...loaded]
        })
        try {
          localStorage.removeItem('chats')
        } catch {
          // Ignore storage cleanup failures
        }
      } else {
        // One-time migration from legacy localStorage 'chats' key
        let legacy: Chat[] = []
        try {
          const raw = localStorage.getItem('chats')
          if (raw) {
            const parsed = JSON.parse(raw)
            if (Array.isArray(parsed)) legacy = parsed
          }
        } catch {
          legacy = []
        }
        if (legacy.length > 0) {
          setChats((current) => {
            const ids = new Set(legacy.map((c) => c.id))
            return current.length ? [...current.filter((c) => !ids.has(c.id)), ...legacy] : legacy
          })
          try {
            const res = await chatsApi.save(persistChats(legacy))
            if (res?.ok) {
              try {
                localStorage.removeItem('chats')
              } catch {
                // Ignore cleanup failures
              }
            }
          } catch {
            // Will retry on next debounced save
          }
        }
      }
    } catch {
      // Keep current in-memory state if load fails transiently
    } finally {
      chatsHydratedRef.current = true
    }
  }, [])

  const loadPromptManagerData = useCallback(async () => {
    if (!native) return
    setPromptManagerBusy(true)
    setPromptManagerError('')
    try {
      const tpls = await promptsApi.list()
      setPromptTemplates(
        tpls.map((t: PromptTemplate) => ({
          id: t.id,
          title: t.title,
          category: t.category,
          content: t.content,
          description: t.description,
          pinned: t.pinned,
          builtin: t.builtIn,
          updatedAt: t.updatedAt ? new Date(t.updatedAt).toISOString() : undefined,
        })),
      )
      if (cwd) {
        const [rulesRes, memRes] = await Promise.all([
          memoryApi.rules(cwd).catch(() => ({ files: [], editable: ['LOCODE.md', 'AGENTS.md'] })),
          memoryApi.list(cwd).catch(() => null),
        ])
        setProjectRules(
          (rulesRes?.files || []).map((r) => ({
            file: r.file,
            path: r.path,
            content: r.content,
            chars: r.chars,
            estimatedTokens: r.estimatedTokens,
            exists: true,
          })),
        )
        if (Array.isArray(rulesRes?.editable) && rulesRes.editable.length > 0) {
          setEditableRuleFiles(rulesRes.editable)
        }
        const entries = Array.isArray(memRes)
          ? memRes
          : Array.isArray(memRes?.entries)
            ? memRes.entries
            : []
        setProjectMemoryItems(
          entries.map((m: any) => ({
            id: String(m.id || ''),
            kind: String(m.kind || 'note'),
            key: typeof m.key === 'string' ? m.key : undefined,
            value: String(m.value || ''),
            source: typeof m.source === 'string' ? m.source : undefined,
            updatedAt: m.updatedAt ? String(m.updatedAt) : undefined,
          })),
        )
      } else {
        setProjectRules([])
        setProjectMemoryItems([])
      }
    } catch (e) {
      setPromptManagerError(e instanceof Error ? e.message : String(e))
    } finally {
      setPromptManagerBusy(false)
    }
  }, [cwd])

  useEffect(() => {
    if (promptManagerOpen) void loadPromptManagerData()
  }, [promptManagerOpen, loadPromptManagerData])

  // Cache workspace file list for @file / @folder autocomplete
  useEffect(() => {
    if (!native || !ready || !cwd) {
      setWorkspaceFiles([])
      return
    }
    let alive = true
    const timer = window.setTimeout(() => {
      void workspaceApi
        .files(cwd, '', '', { maxEntries: 500, maxScanned: 2000 })
        .then((res) => {
          if (alive && Array.isArray(res?.entries)) {
            setWorkspaceFiles(res.entries)
          }
        })
        .catch(() => {
          if (alive) setWorkspaceFiles([])
        })
    }, 220)
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [cwd, ready, revision])

  const refresh = useCallback(() => {
    revise((n) => n + 1)
  }, [])
  function restored(snapshotId: string) {
    setChats((prev) =>
      prev.map((c) => ({
        ...c,
        updatedAt: Date.now(),
        messages: c.messages.map((m) =>
          m.snapshotId === snapshotId ? { ...m, undone: !m.undone } : m,
        ),
      })),
    )
    refresh()
  }
  const openFile = useCallback((file: string) => {
    if (cwd) {
      setEditorTabsByCwd((prev) => {
        const list = prev[cwd] || []
        if (list.includes(file)) return prev
        return { ...prev, [cwd]: [...list, file] }
      })
    }
    setPath(file)
    setPanel('Files')
  }, [cwd])
  function handleCloseTab(file: string) {
    if (!cwd) return false
    const dirtyList = dirtyPathsByCwd[cwd] || []
    if (dirtyList.includes(file)) {
      if (!window.confirm(`Discard unsaved changes in ${basename(file)}?`)) return false
    }
    const list = editorTabsByCwd[cwd] || []
    const idx = list.indexOf(file)
    const nextList = list.filter((p) => p !== file)
    setEditorTabsByCwd((prev) => ({ ...prev, [cwd]: nextList }))
    setDirtyPathsByCwd((prev) => ({
      ...prev,
      [cwd]: (prev[cwd] || []).filter((p) => p !== file),
    }))
    if (path === file) {
      const nextActive = nextList[Math.min(idx, nextList.length - 1)] || ''
      setPath(nextActive)
    }
    return true
  }
  const handleDirtyChange = useCallback((file: string, dirty: boolean) => {
    if (!cwd) return
    setDirtyPathsByCwd((prev) => {
      const list = prev[cwd] || []
      const has = list.includes(file)
      if (dirty === has) return prev
      return {
        ...prev,
        [cwd]: dirty ? [...list, file] : list.filter((p) => p !== file),
      }
    })
  }, [cwd])
  const closeDock = useCallback(() => {
    if (docked) {
      if (dockRef.current?.contains(document.activeElement)) {
        requestAnimationFrame(() => input.current?.focus({ preventScroll: true }))
      }
      setClosingPanel(wide ? '' : panel)
    }
    setPanel('')
    widen(false)
  }, [docked, wide, panel])
  const focusComposerFromDock = useCallback(() => {
    setMentionTrigger(null)
    widen(false)
    if (window.innerWidth <= 980) closeDock()
    requestAnimationFrame(() => input.current?.focus())
  }, [closeDock])
  const attachFromDock = useCallback((file: string) => {
    setPrompt((prev) => prev + '@"' + file + '" ')
    focusComposerFromDock()
  }, [focusComposerFromDock])
  const insertIntoComposer = useCallback((snippet: string) => {
    setPrompt((prev) => (prev.trim() ? `${prev.trimEnd()}\n\n${snippet}` : snippet))
    focusComposerFromDock()
  }, [focusComposerFromDock])
  const handleAskSelection = useCallback((file: string, selection: string, startLine: number, endLine: number) => {
    const range = startLine === endLine ? `L${startLine}` : `L${startLine}-L${endLine}`
    insertIntoComposer(`About @\"${file}\" (${range}):\n\`\`\`\n${selection}\n\`\`\`\n`)
  }, [insertIntoComposer])
  const handleTerminalToAgent = useCallback((text: string, mode?: 'selection' | 'error') => {
    const trimmed = text.trim()
    if (!trimmed) return
    const prefix =
      mode === 'error'
        ? 'Explain and help fix this terminal output:\n```\n'
        : 'Regarding this terminal output:\n```\n'
    insertIntoComposer(`${prefix}${trimmed}\n\`\`\`\n`)
  }, [insertIntoComposer])
  function toggleShell() {
    if (!cwd) return
    if (!shells.includes(cwd)) setShells((s) => [...s, cwd])
    showShell((prev) => !prev)
  }
  function toggleDock(next: Panel) {
    if (panel === next) closeDock()
    else {
      setClosingPanel('')
      widen(false)
      setPanel(next)
    }
  }
  function trace(chat: string, kind: string, text: string, detail?: Pick<Step, 'tool' | 'output' | 'error'>) {
    const at = Date.now()
    const step = { id: crypto.randomUUID(), at, kind, text, ...detail }
    setChats((prev) =>
      prev.map((c) => {
        if (c.id !== chat) return c
        const steps = c.steps || []
        if (!detail && steps.at(-1)?.text === text) return c
        return { ...c, steps: [...steps.slice(-249), step] }
      }),
    )
  }
  function selectRoot(folder: string) {
    if (cwd !== folder) {
      setPath('')
      setClosingPanel('')
      setPanel('')
      widen(false)
      showShell(false)
    }
    setCwd(folder)
  }
  function toggleFast() {
    setFast(!fast)
    try {
      localStorage.setItem('fastLocal', JSON.stringify(!fast))
    } catch {
      // Ignore storage errors
    }
  }
  function leaveStart() {
    setStarting(false)
    try {
      localStorage.setItem('onboarded', 'true')
    } catch {
      // Ignore storage errors
    }
  }
  function launchDemo(id: string) {
    if (busy || creating) return
    setCreating(true)
    void send({ type: 'demo', demo: id }).catch((error) => {
      setCreating(false)
      setNotice(String(error))
    })
  }

  function finish(cancelled = false) {
    lastRunCancelledRef.current = cancelled
    setGuided(false)
    running.current = { id: '', chat: '' }
    streamTiming.current = { ...emptyStreamTiming }
    reasoningTiming.current = { start: 0, text: '' }
    setBusy(false)
    setStream('')
    setReasoningStream('')
    setReasoningSec(0)
    setApproval(undefined)
    setStatus('')
  }
  function append(id: string, message: Message) {
    setChats((prev) =>
      prev.map((c) =>
        c.id === id ? { ...c, updatedAt: Date.now(), messages: [...c.messages, message] } : c,
      ),
    )
  }
  function handle(event: AgentEvent) {
    if (route(event)) return
    if (event.type === 'calibration') {
      setCal(event as unknown as Calibration)
      return
    }
    if (['localProgress', 'unloaded', 'exit'].includes(event.type)) setCal(undefined)
    if (event.type === 'demoReady') {
      setDemo(event as unknown as Demo)
      return
    }
    if (event.type === 'demoError') {
      setCreating(false)
      setNotice(event.text)
      return
    }
    if (event.type === 'library') {
      setLibrary(event as unknown as LibraryData)
      return
    }
    if (event.type === 'localProgress') {
      setLocal({ ...event, loading: true })
      return
    }
    if (event.type === 'localReady') {
      const loaded = event as LocalState
      const next = { ...defaults, model: loaded.name!, gguf: loaded.path }
      setLocal(loaded)
      setConfig(next)
      setSecret('')
      setCredential('')
      try {
        localStorage.setItem('model', JSON.stringify(next))
      } catch {
        // Ignore storage errors
      }
      return
    }
    if (event.type === 'localError' || event.type === 'unloaded') {
      setLocal({ ...event, loading: false })
      return
    }
    if (event.type === 'models') {
      setDiscovery(event)
      return
    }
    if (event.type === 'imageData' && event.url) {
      setPendingImages((prev) => [...prev, { url: event.url!, name: event.name || 'image' }])
      setNotice('')
      return
    }
    if (event.type === 'imageError') {
      setNotice(event.text)
      return
    }
    if (event.type === 'contextBudget' && event.budget) {
      const targetChatId =
        (typeof event.chatId === 'string' && event.chatId) || running.current.chat
      if (targetChatId) {
        const nextBudget = event.budget
        setBackendBudgets((prev) => ({ ...prev, [targetChatId]: nextBudget }))
      }
      return
    }
    if (event.type === 'compacted') {
      const targetChatId =
        (typeof event.chatId === 'string' && event.chatId) || running.current.chat
      if (targetChatId) {
        setChats((prev) =>
          prev.map((c) =>
            c.id === targetChatId
              ? {
                  ...c,
                  messages: [
                    ...c.messages,
                    {
                      type: 'compacted',
                      text: 'Compacted',
                      beforeTokens: event.beforeTokens,
                      afterTokens: event.afterTokens,
                      turn: event.turn,
                    },
                  ],
                }
              : c,
          ),
        )
      }
      return
    }
    if (event.type === 'ready') {
      setProviders(event.providers)
      void hydrateChatsOnce()
      if (config.provider === 'llamacpp' && config.gguf && !config.endpoint)
        command({
          type: 'load',
          path: config.gguf,
          context: contextRef.current,
          mmproj: mmprojRef.current[config.gguf],
          thinking: thinkingRef.current,
          engine: { ...engineRef.current, optimizationMode: optimizationModeRef.current },
        })
      setNotice('')
      return
    }
    if (event.type === 'exit') {
      setCreating(false)
      setLocal({})
      setNotice('Engine stopped. Restart Locode to reconnect.')
      setProviders([])
      finish(true)
      return
    }
    const run = running.current
    if (event.id !== run.id || !run.id) return
    if (event.type === 'status' && !event.transient && !/^(thinking|generating|executing)\b/i.test(event.text))
      trace(run.chat, 'status', event.text)
    if (event.type === 'tool') {
      const tool = event.name || 'Tool'
      trace(
        run.chat,
        event.failed ? 'error' : 'ok',
        tool.replaceAll('_', ' ') + (event.failed ? ' failed' : ' completed'),
        { tool, [event.failed ? 'error' : 'output']: event.text.slice(0, 1600) },
      )
    }
    if (event.type === 'warning' || event.type === 'error' || event.type === 'success')
      trace(run.chat, event.type, event.text.slice(0, 240))
    if (event.type === 'approval') {
      trace(run.chat, 'approval', 'Awaiting approval · ' + event.name)
      widen(false)
      if (window.innerWidth <= 980) closeDock()
    }
    if (event.type === 'patch') trace(run.chat, 'patch', 'Proposed edit · ' + event.name)
    if (event.type === 'patchStatus') {
      trace(
        run.chat,
        event.status === 'success' ? 'ok' : 'warning',
        (event.status === 'success' ? 'Applied · ' : 'Not applied · ') + event.name,
      )
      refresh()
    }
    if (event.type === 'done') {
      trace(run.chat, 'end', event.cancelled ? 'Stopped' : 'Run ended')
      refresh()
    }
    switch (event.type) {
      case 'patch':
        append(run.chat, {
          type: 'patch',
          text: '',
          name: event.name,
          patch: event.patch,
          changeId: event.changeId,
        })
        return
      case 'patchStatus':
        setChats((prev) =>
          prev.map((c) =>
            c.id === run.chat
              ? {
                  ...c,
                  updatedAt: Date.now(),
                  messages: c.messages.map((m) =>
                    m.changeId === event.changeId && m.name === event.name
                      ? { ...m, status: event.status, snapshotId: event.snapshotId }
                      : m,
                  ),
                }
              : c,
          ),
        )
        return
      case 'status':
        setStatus(event.text)
        return
      case 'reasoning': {
        const now = performance.now()
        if (!reasoningTiming.current.start) reasoningTiming.current.start = now
        reasoningTiming.current.text += event.text
        setReasoningStream(reasoningTiming.current.text)
        setReasoningSec(Math.max(0.1, (now - reasoningTiming.current.start) / 1000))
        return
      }
      case 'token': {
        const now = performance.now()
        const timing = streamTiming.current
        if (!timing.start) timing.start = timing.lastUpdate = now
        timing.chunks += 1
        if (timing.chunks >= 3 && now - timing.lastUpdate >= 250) {
          timing.lastUpdate = now
          const liveGenTps = Math.round((timing.chunks * 10_000) / (now - timing.start)) / 10
          setMetrics((prev) => ({ ...prev, liveGenTps }))
        }
        setStream((old) => old + event.text)
        return
      }
      case 'approval':
        setApproval(event)
        return
      case 'usage':
        streamTiming.current = { ...emptyStreamTiming }
        setMetrics({
          tokens: event.tokens,
          prefillTps: event.prefillTps,
          genTps: event.genTps,
        })
        return
      case 'done':
        if (event.cancelled) append(run.chat, { type: 'warning', text: 'Stopped by user.' })
        finish(Boolean(event.cancelled))
        return
    }
    if (reasoningTiming.current.text && (event.type === 'assistant' || event.type === 'tool')) {
      const elapsed = reasoningTiming.current.start
        ? Math.max(0.1, (performance.now() - reasoningTiming.current.start) / 1000)
        : 0
      append(run.chat, {
        type: 'reasoning',
        text: reasoningTiming.current.text,
        name: 'Thought for ' + elapsed.toFixed(1) + 's',
      })
    }
    reasoningTiming.current = { start: 0, text: '' }
    setReasoningStream('')
    setReasoningSec(0)
    streamTiming.current = { ...emptyStreamTiming }
    setStream('')
    const { type, name, text, after, failed } = event
    append(run.chat, { type, name, text, after, failed })
  }

  useEffect(() => {
    if (!native) {
      setNotice('Open the desktop app to connect to the agent.')
      return
    }
    const subscription = listen<AgentEvent>('agent', (e) => handle(e.payload))
    subscription.then(() => send({ type: 'init', optimizationMode: optimizationModeRef.current })).catch((e) => setNotice(String(e)))
    return () => {
      void subscription.then((unlisten) => unlisten())
    }
  }, [])

  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const apply = () => {
      const isDark = themePref === 'dark' || (themePref === 'system' && mq.matches)
      setDark(isDark)
      document.documentElement.dataset.theme = isDark ? 'dark' : 'light'
    }
    apply()
    try {
      localStorage.setItem('theme', JSON.stringify(themePref))
    } catch {
      // Ignore storage errors
    }
    mq.addEventListener('change', apply)
    return () => mq.removeEventListener('change', apply)
  }, [themePref])

  // Persist optimizationMode & agentMode safely
  useEffect(() => {
    try {
      localStorage.setItem('locode.optimizationMode', optimizationMode)
    } catch {
      // Ignore storage errors
    }
  }, [optimizationMode])
  useEffect(() => {
    try {
      localStorage.setItem('locode.agentMode', agentMode)
    } catch {
      // Ignore storage errors
    }
  }, [agentMode])

  // Persist projects list in localStorage (tiny array)
  useEffect(() => {
    try {
      localStorage.setItem('projects', JSON.stringify(projects))
    } catch {
      // Ignore storage errors
    }
  }, [projects])

  // Debounced file-backed chats persistence via chatsApi (no synchronous localStorage writes)
  useEffect(() => {
    if (!native || !chatsHydratedRef.current) return
    if (saveTimerRef.current !== null) window.clearTimeout(saveTimerRef.current)
    saveTimerRef.current = window.setTimeout(() => {
      saveTimerRef.current = null
      void chatsApi
        .save(persistChats(chats))
        .then(() => {
          saveErrorShownRef.current = false
        })
        .catch(() => {
          if (!saveErrorShownRef.current) {
            saveErrorShownRef.current = true
            setNotice(
              'Could not save chat history to disk. Recent changes remain in memory until retry succeeds.',
            )
          }
        })
    }, CHAT_SAVE_DEBOUNCE_MS)
    return () => {
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current)
        saveTimerRef.current = null
      }
    }
  }, [chats])

  // Best-effort flush on window close / unload
  useEffect(() => {
    if (!native) return
    function flushChats() {
      if (!chatsHydratedRef.current) return
      void chatsApi.save(persistChats(chatsLatestRef.current)).catch(() => {})
    }
    window.addEventListener('beforeunload', flushChats)
    return () => window.removeEventListener('beforeunload', flushChats)
  }, [])

  useEffect(() => {
    if (docked) setClosingPanel('')
  }, [docked])

  // Auto-dispatch next queued prompt after a run finishes cleanly
  useEffect(() => {
    if (busy || !ready || queuedPrompts.length === 0 || lastRunCancelledRef.current) return
    if (local.loading || (config.provider === 'llamacpp' && !config.gguf && !config.endpoint)) return
    const nextItem = queuedPrompts[0]
    const timer = window.setTimeout(() => {
      if (running.current.id) return
      setQueuedPrompts((prev) => prev.filter((q) => q.id !== nextItem.id))
      void startRun({ promptText: nextItem.text })
    }, 60)
    return () => window.clearTimeout(timer)
  }, [busy, ready, queuedPrompts, local.loading, config.provider, config.gguf, config.endpoint])

  // Keyboard shortcuts (case-insensitive for Caps Lock safety)
  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if (promptManagerOpen) return
      const mod = e.ctrlKey || e.metaKey
      const key = e.key.toLowerCase()

      if (e.key === 'Escape') {
        if (modal || paletteOpen) return
        if (editingChatId) {
          e.preventDefault()
          setEditingChatId('')
          return
        }
      }

      if (mod && e.shiftKey && key === 'p') {
        e.preventDefault()
        setModal('')
        setPaletteOpen((open) => !open)
        return
      }

      if (mod && e.code === 'Backquote' && cwd && !modal && !paletteOpen) {
        e.preventDefault()
        toggleShell()
        return
      }

      if (modal || (e.target as HTMLElement)?.closest('.shellDock,.codeMount')) return

      if (mod && e.shiftKey && key === 'e' && cwd && !modal && !paletteOpen) {
        e.preventDefault()
        toggleDock('Files')
        return
      }

      if (mod && !e.shiftKey && key === 'k' && !paletteOpen) {
        e.preventDefault()
        if (busy) {
          setNotice('Agent is running — stop it before switching conversations.')
          return
        }
        setModal('Search chats')
        return
      }

      if (mod && !e.shiftKey && key === 'n' && !paletteOpen) {
        e.preventDefault()
        if (busy) {
          setNotice('Agent is running — stop it before starting a new chat.')
          return
        }
        newChat(cwd)
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [busy, cwd, modal, paletteOpen, promptManagerOpen, editingChatId, shell, shells, panel, docked, wide])

  useEffect(() => {
    if (!modal) setSettingsFocus('')
  }, [modal])

  function newChat(path: string) {
    if (busy) {
      setNotice('Agent is running — stop it before switching chats or projects.')
      return
    }
    leaveStart()
    selectRoot(path)
    setSelected('')
    setPrompt('')
    setPendingImages([])
    setEditingMessage(null)
    setMentionTrigger(null)
    setModal('')
    setMetrics(emptyMetrics)
    setAuto(false)
    requestAnimationFrame(() => input.current?.focus({ preventScroll: true }))
  }

  function visit(chat: Chat) {
    if (busy) {
      setNotice('Agent is running — stop it before switching conversations.')
      return
    }
    leaveStart()
    selectRoot(chat.cwd)
    setSelected(chat.id)
    setPrompt('')
    setPendingImages([])
    setEditingMessage(null)
    setMentionTrigger(null)
    setModal('')
    setMetrics(emptyMetrics)
    setAuto(false)
    requestAnimationFrame(() => input.current?.focus({ preventScroll: true }))
  }

  async function chooseProject() {
    if (busy) {
      setNotice('Agent is running — stop it before switching projects.')
      return
    }
    const path = await open({ directory: true, title: 'Open project folder' })
    if (!path) return
    setProjects((prev) => [path, ...prev.filter((p) => p !== path)])
    leaveStart()
    selectRoot(path)
    setSelected('')
    setEditingMessage(null)
    setMentionTrigger(null)
    setModal('')
    setAuto(false)
    setMetrics(emptyMetrics)
    return path
  }

  async function attach() {
    const folder = cwd || (await chooseProject())
    if (!folder) return
    const file = await open({ defaultPath: folder, title: 'Attach a project file' })
    if (file) {
      setPrompt((p) => p + '@"' + file + '" ')
      setMentionTrigger(null)
    }
    input.current?.focus()
  }

  async function attachImage() {
    const file = await open({
      defaultPath: cwd || undefined,
      title: 'Attach an image',
      filters: [{ name: 'Images', extensions: ['png', 'jpg', 'jpeg', 'webp', 'gif'] }],
    })
    if (file) {
      void send({ type: 'allowImage', path: file })
        .then(() => send({ type: 'readImage', path: file, requireAllowlist: true }))
        .catch((e) => setNotice(String(e)))
    }
    input.current?.focus()
  }

  function addImageFile(file: File) {
    if (!/^image\/(png|jpeg|webp|gif)$/i.test(file.type)) {
      setNotice('Unsupported image format. Choose PNG, JPEG, WebP, or GIF.')
      return
    }
    if (file.size > 8 * 1024 * 1024) {
      setNotice('Image must be under 8 MB.')
      return
    }
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setPendingImages((prev) => [
          ...prev,
          { url: reader.result as string, name: file.name || 'image' },
        ])
        setNotice('')
      }
    }
    reader.readAsDataURL(file)
  }

  function settings() {
    setModal('Models')
  }

  function command(message: {
    type: string
    path?: string
    modelId?: string
    quantId?: string
    context?: number
    mmproj?: string | null
    thinking?: ThinkingLevel
    engine?: EngineConfig
  }) {
    if (message.type === 'load') {
      const mmproj =
        message.mmproj !== undefined
          ? message.mmproj
          : message.path
            ? mmprojRef.current[message.path]
            : undefined
      const thinking = message.thinking ?? thinkingRef.current
      const engineCfg = {
        ...(message.engine ?? engineRef.current),
        optimizationMode: message.engine?.optimizationMode ?? optimizationModeRef.current,
      }
      setLocal({ loading: true, text: 'Preparing model…' })
      void send({
        ...message,
        thinking,
        optimizationMode: engineCfg.optimizationMode,
        engine: engineCfg,
        ...(mmproj !== undefined ? { mmproj } : {}),
      }).catch((error) => setLocal({ text: String(error) }))
      return
    }
    void send(message).catch((error) => setLocal({ text: String(error) }))
  }

  function changeThinking(next: ThinkingLevel) {
    thinkingRef.current = next
    setThinkingPref(next)
    try {
      localStorage.setItem('thinking', JSON.stringify(next))
    } catch {
      // Ignore storage errors
    }
  }

  function changeMmproj(modelPath: string, mmproj: string | null) {
    const next = { ...mmprojRef.current, [modelPath]: mmproj }
    mmprojRef.current = next
    setMmprojMap(next)
    try {
      localStorage.setItem('mmprojByModel', JSON.stringify(next))
    } catch {
      // Ignore storage errors
    }
    if (!busy && !local.loading && local.path === modelPath) {
      command({ type: 'load', path: modelPath, context: contextRef.current, mmproj })
    }
  }

  function changeContext(next?: number) {
    setContextPref(next)
    contextRef.current = next
    try {
      if (next === undefined) localStorage.removeItem('context')
      else localStorage.setItem('context', JSON.stringify(next))
    } catch {
      // Ignore storage errors
    }
    const target = next ?? library?.hardware.context
    if (
      !busy &&
      !local.loading &&
      local.path &&
      config.provider === 'llamacpp' &&
      target !== undefined &&
      local.context !== target
    ) {
      command({ type: 'load', path: local.path, context: next })
    }
  }

  function changeKvCache(next?: string) {
    const nextEngine: EngineConfig = {
      ...engineRef.current,
      cacheTypeK: next,
      cacheTypeV: next,
    }
    setEngine(nextEngine)
    engineRef.current = nextEngine
    try {
      localStorage.setItem('engine', JSON.stringify(nextEngine))
    } catch {
      // Ignore storage errors
    }
    if (!busy && !local.loading && local.path && config.provider === 'llamacpp') {
      command({
        type: 'load',
        path: local.path,
        context: contextRef.current,
        engine: { ...nextEngine, optimizationMode: optimizationModeRef.current },
      })
    }
  }

  function providerSettings() {
    setDiscovery(undefined)
    setDraft(config)
    setEngineDraft(engineRef.current)
    setSecret(credential)
    setStrataNote('')
    setModal('Model settings')
    void inferenceApi
      .engines()
      .then((res) => setStrataStatus(res?.strata ?? null))
      .catch(() => setStrataStatus(null))
  }

  const returnsToSettings = Boolean(settingsFocus && (modal === 'Models' || modal === 'Model settings'))

  async function browseEngine() {
    const path = await open({
      title: 'Choose inference engine binary (e.g. llama-server.exe)',
      filters: [{ name: 'Executable', extensions: ['exe', 'bin'] }],
    })
    if (path) setEngineDraft((prev) => ({ ...prev, serverPath: path }))
  }

  // Chat management actions
  function togglePinChat(chatId: string) {
    setChats((prev) =>
      prev.map((c) => (c.id === chatId ? { ...c, pinned: !c.pinned } : c)),
    )
  }
  function toggleArchiveChat(chatId: string) {
    setChats((prev) =>
      prev.map((c) => (c.id === chatId ? { ...c, archived: !c.archived } : c)),
    )
  }
  function startRenameChat(chat: Chat) {
    cancelRenameRef.current = false
    setEditingChatId(chat.id)
    setEditingTitle(chat.title)
  }
  function commitRenameChat() {
    if (cancelRenameRef.current) {
      cancelRenameRef.current = false
      setEditingChatId('')
      setEditingTitle('')
      return
    }
    const trimmed = editingTitle.trim()
    if (editingChatId && trimmed) {
      setChats((prev) =>
        prev.map((c) =>
          c.id === editingChatId ? { ...c, title: trimmed, updatedAt: Date.now() } : c,
        ),
      )
    }
    setEditingChatId('')
    setEditingTitle('')
  }
  function deleteChat(chatId: string) {
    if (busy && running.current.chat === chatId) {
      setNotice('Stop the running task before deleting this conversation.')
      return
    }
    setChats((prev) => prev.filter((c) => c.id !== chatId))
    if (selected === chatId) setSelected('')
  }
  function exportChat(chat: Chat, format: 'md' | 'json') {
    const slug = safeFileSlug(chat.title)
    if (format === 'md') {
      downloadText(`${slug}.md`, formatChatMarkdown(chat), 'text/markdown;charset=utf-8')
    } else {
      downloadText(`${slug}.json`, JSON.stringify(chat, null, 2), 'application/json;charset=utf-8')
    }
    setNotice(`Exported "${chat.title}" as ${format.toUpperCase()}.`)
  }
  function forkChatFrom(chat: Chat, msgIndex: number) {
    if (busy) {
      setNotice('Stop the current run before forking a conversation.')
      return
    }
    const forked: Chat = {
      id: crypto.randomUUID(),
      cwd: chat.cwd,
      title: `${chat.title.replace(/\s*\(fork\)$/i, '')} (fork)`.slice(0, 80),
      messages: chat.messages.slice(0, msgIndex + 1),
      updatedAt: Date.now(),
    }
    setChats((prev) => [forked, ...prev])
    setSelected(forked.id)
    setCwd(forked.cwd)
    setEditingMessage(null)
    setNotice('Forked conversation.')
    input.current?.focus()
  }
  function startEditUserMessage(chat: Chat, msgIndex: number) {
    if (busy) return
    const msg = chat.messages[msgIndex]
    if (!msg || msg.type !== 'user') return
    setEditingMessage({ chatId: chat.id, index: msgIndex, originalText: msg.text })
    setPrompt(msg.text)
    setMentionTrigger(null)
    requestAnimationFrame(() => input.current?.focus())
  }
  function regenerateAssistantMessage(chat: Chat, msgIndex: number) {
    if (busy || !ready) return
    let userIndex = -1
    for (let i = msgIndex - 1; i >= 0; i--) {
      if (chat.messages[i].type === 'user') {
        userIndex = i
        break
      }
    }
    if (userIndex === -1) {
      setNotice('No preceding user message found to regenerate.')
      return
    }
    const userMsg = chat.messages[userIndex]
    const baseMessages = chat.messages.slice(0, userIndex)
    void startRun({
      promptText: userMsg.text,
      targetChat: { ...chat, messages: baseMessages },
      images: userMsg.images?.filter((img): img is { url: string; name: string } => Boolean(img.url && img.name)),
    })
  }

  // Prompt queue controls
  function enqueuePrompt(text: string) {
    const trimmed = text.trim()
    if (!trimmed) return
    setQueuedPrompts((prev) => [
      ...prev,
      { id: crypto.randomUUID(), text: trimmed, createdAt: Date.now() },
    ])
    setPrompt('')
    setMentionTrigger(null)
  }
  function removeQueuedPrompt(id: string) {
    setQueuedPrompts((prev) => prev.filter((q) => q.id !== id))
  }
  function moveQueuedPromptUp(id: string) {
    setQueuedPrompts((prev) => {
      const idx = prev.findIndex((q) => q.id === id)
      if (idx <= 0) return prev
      const next = [...prev]
      ;[next[idx - 1], next[idx]] = [next[idx], next[idx - 1]]
      return next
    })
  }
  function sendQueuedPromptNext(id: string) {
    lastRunCancelledRef.current = false
    setQueuedPrompts((prev) => {
      const idx = prev.findIndex((q) => q.id === id)
      if (idx <= 0) return prev
      const item = prev[idx]
      return [item, ...prev.slice(0, idx), ...prev.slice(idx + 1)]
    })
  }

  function applyMentionSelection(item: MentionItem) {
    if (!mentionTrigger) return
    const nextPrompt =
      prompt.slice(0, mentionTrigger.start) + item.value + prompt.slice(mentionTrigger.end)
    const nextCursor = mentionTrigger.start + item.value.length
    setPrompt(nextPrompt)
    setMentionTrigger(null)
    requestAnimationFrame(() => {
      const el = input.current
      if (el) {
        el.focus()
        el.setSelectionRange(nextCursor, nextCursor)
      }
    })
  }

  function handleComposerChange(e: React.ChangeEvent<HTMLTextAreaElement>) {
    const val = e.target.value
    setPrompt(val)
    const trigger = parseComposerTrigger(val, e.target.selectionStart ?? val.length)
    setMentionTrigger(trigger)
  }

  const orderedProviders = [...providers].sort((a, b) => {
    const rank = (p: Provider) => {
      if (p.name === 'llamacpp') return 0
      if (p.name === 'lmstudio') return 1
      if (p.name === 'vllm') return 2
      if (p.name === 'ollama') return 9
      return p.type === 'local' ? 3 : 5
    }
    return rank(a) - rank(b)
  })

  useEffect(() => {
    if (!demo) return
    setDemo(undefined)
    setCreating(false)
    newChat(demo.cwd)
    setProjects((prev) => [demo.cwd, ...prev.filter((p) => p !== demo.cwd)])
    if (!ready || busy || local.loading) {
      setPrompt(demo.prompt)
      return
    }
    void submit(demo)
  }, [demo])

  async function startRun(opts: {
    promptText: string
    sample?: Demo
    targetChat?: Chat
    images?: Array<{ url: string; name: string }>
    follow?: boolean
  }) {
    const text = opts.promptText.trim()
    if (!text || !ready || running.current.id) return
    if (local.loading || (config.provider === 'llamacpp' && !config.gguf && !config.endpoint)) {
      return settings()
    }
    const imagesToSend = opts.images && opts.images.length > 0 ? opts.images : undefined
    if (!opts.sample && imagesToSend && config.provider === 'llamacpp' && !local.vision) {
      setNotice('Attach a vision projector (mmproj) in Models to send images to this local model.')
      return settings()
    }
    const folder = opts.sample?.cwd || opts.targetChat?.cwd || cwd || (await chooseProject())
    if (!folder) return
    const chat: Chat =
      opts.targetChat ||
      (!opts.sample && selectedChat
        ? selectedChat
        : {
            id: crypto.randomUUID(),
            cwd: folder,
            title: opts.sample ? opts.sample.title + ' demo' : text.slice(0, 64),
            messages: [],
            updatedAt: Date.now(),
          })
    const id = crypto.randomUUID()
    lastRunCancelledRef.current = false
    running.current = { id, chat: chat.id }
    setChats((prev) => [
      { ...chat, updatedAt: Date.now() },
      ...prev.filter((c) => c.id !== chat.id),
    ])
    trace(chat.id, 'start', text.slice(0, 128))
    append(chat.id, {
      type: 'user',
      text: opts.sample?.summary ?? text,
      ...(imagesToSend ? { images: imagesToSend } : {}),
    })
    setSelected(chat.id)
    if (opts.follow) requestFollow((request) => request + 1)
    setGuided(Boolean(opts.sample))
    setBusy(true)
    setPrompt('')
    setPendingImages([])
    setEditingMessage(null)
    setMentionTrigger(null)
    setNotice('')
    setMetrics(emptyMetrics)
    streamTiming.current = { ...emptyStreamTiming }
    setStatus('Starting agent…')
    reasoningTiming.current = { start: 0, text: '' }
    setReasoningStream('')
    setReasoningSec(0)
    try {
      await send({
        type: 'run',
        id,
        chat: chat.id,
        chatId: chat.id,
        cwd: folder,
        prompt: text,
        ...(imagesToSend ? { images: imagesToSend } : {}),
        ...config,
        context: contextPref,
        thinking: thinkingSpec.id,
        mode: agentMode,
        engine: { ...engine, optimizationMode },
        optimizationMode,
        ...(config.gguf && mmprojRef.current[config.gguf] !== undefined
          ? { mmproj: mmprojRef.current[config.gguf] }
          : {}),
        key: credential,
        auto: opts.sample ? false : auto,
        fast: fastMode,
        demoFile: opts.sample?.file,
      })
    } catch (error) {
      append(chat.id, { type: 'error', text: String(error) })
      finish(true)
    }
  }

  async function submit(sample?: Demo) {
    if (sample) {
      await startRun({ promptText: sample.prompt, sample })
      return
    }
    const text = prompt.trim()
    if (!text) return
    if (busy) {
      enqueuePrompt(text)
      return
    }
    const imagesToSend = pendingImages.length > 0 ? pendingImages : undefined
    if (editingMessage && selectedChat && editingMessage.chatId === selectedChat.id) {
      const baseMessages = selectedChat.messages.slice(0, editingMessage.index)
      await startRun({
        promptText: text,
        targetChat: { ...selectedChat, messages: baseMessages },
        images: imagesToSend,
        follow: true,
      })
      return
    }
    await startRun({ promptText: text, images: imagesToSend, follow: true })
  }

  function answer(allow: boolean) {
    trace(running.current.chat, allow ? 'ok' : 'warning', allow ? 'Approved once' : 'Declined')
    void send({ type: 'answer', ticket: approval?.ticket, allow }).catch((e) =>
      setNotice(String(e)),
    )
    setApproval(undefined)
  }

  function recordCommandRun(id: string) {
    setRecentCommandIds((prev) => {
      const next = [id, ...prev.filter((item) => item !== id)].slice(0, MAX_RECENT_COMMANDS)
      try {
        localStorage.setItem('recentCommands', JSON.stringify(next))
      } catch {
        // Ignore storage errors
      }
      return next
    })
  }

  const paletteCommands = useMemo<PaletteCommand[]>(() => {
    const cmds: PaletteCommand[] = [
      // Workspace
      {
        id: 'ws.open-project',
        label: 'Open project folder…',
        group: 'Workspace',
        disabled: busy,
        keywords: ['folder', 'repo'],
        run: () => void chooseProject(),
      },
      {
        id: 'ws.switch-project',
        label: 'Switch project',
        group: 'Workspace',
        disabled: busy || projects.length === 0,
        keywords: ['recent', 'folder'],
        run: () => setModal('Switch project'),
      },
      {
        id: 'ws.files',
        label: panel === 'Files' ? 'Close file explorer' : 'Open file explorer',
        group: 'Workspace',
        shortcut: 'Ctrl+Shift+E',
        disabled: !cwd,
        keywords: ['tree', 'code'],
        run: () => toggleDock('Files'),
      },
      {
        id: 'ws.changes',
        label: 'Show Changes panel',
        group: 'Workspace',
        disabled: !cwd,
        keywords: ['diff', 'patch'],
        run: () => {
          widen(false)
          setPanel('Changes')
        },
      },
      {
        id: 'ws.activity',
        label: 'Show Activity panel',
        group: 'Workspace',
        disabled: !cwd,
        keywords: ['steps', 'log'],
        run: () => {
          widen(false)
          setPanel('Activity')
        },
      },
      {
        id: 'ws.context',
        label: 'Open Context Inspector',
        group: 'Workspace',
        disabled: !cwd,
        keywords: ['tokens', 'kv', 'cache', 'treemap', 'compact', 'budget'],
        run: () => {
          widen(false)
          setPanel('Context')
        },
      },
      {
        id: 'ws.refresh',
        label: 'Refresh workspace files',
        group: 'Workspace',
        disabled: !cwd,
        run: refresh,
      },
      // Git
      {
        id: 'git.panel',
        label: 'Open Git panel',
        group: 'Git',
        disabled: !cwd,
        keywords: ['source control', 'diff', 'commit', 'branch'],
        run: () => {
          widen(false)
          setPanel('Git')
        },
      },
      // Editor
      {
        id: 'ed.close-dock',
        label: 'Close side panel',
        group: 'Editor',
        disabled: !docked,
        run: closeDock,
      },
      {
        id: 'ed.toggle-wide',
        label: wide ? 'Split editor view' : 'Expand side panel',
        group: 'Editor',
        disabled: !docked,
        run: () => widen((w) => !w),
      },
      // Terminal
      {
        id: 'term.toggle',
        label: shell ? 'Hide terminal' : 'Show terminal',
        group: 'Terminal',
        shortcut: 'Ctrl+`',
        disabled: !cwd,
        keywords: ['shell', 'console'],
        run: toggleShell,
      },
      // Chat
      {
        id: 'chat.new',
        label: 'New chat',
        group: 'Chat',
        shortcut: 'Ctrl+N',
        disabled: busy,
        run: () => newChat(cwd),
      },
      {
        id: 'chat.search',
        label: 'Search chats',
        group: 'Chat',
        shortcut: 'Ctrl+K',
        disabled: busy,
        run: () => setModal('Search chats'),
      },
      {
        id: 'chat.stop',
        label: 'Stop running agent',
        group: 'Chat',
        disabled: !busy,
        keywords: ['cancel', 'abort'],
        run: () => {
          setStatus('Stopping…')
          void send({ type: 'cancel' })
        },
      },
      {
        id: 'chat.clear-queue',
        label: 'Clear prompt queue',
        group: 'Chat',
        disabled: queuedPrompts.length === 0,
        run: () => setQueuedPrompts([]),
      },
      {
        id: 'chat.toggle-archived',
        label: showArchived ? 'Hide archived chats' : 'Show archived chats',
        group: 'Chat',
        description: archivedCount ? `${archivedCount} archived` : undefined,
        run: () => setShowArchived((v) => !v),
      },
      {
        id: 'chat.prompts',
        label: 'Manage prompts, rules & memory',
        group: 'Chat',
        keywords: ['template', 'rules', 'locode.md', 'agents.md', 'memory'],
        run: () => setPromptManagerOpen(true),
      },
      ...(selectedChat
        ? [
            {
              id: 'chat.rename',
              label: 'Rename current chat',
              group: 'Chat',
              run: () => startRenameChat(selectedChat),
            },
            {
              id: 'chat.pin',
              label: selectedChat.pinned ? 'Unpin current chat' : 'Pin current chat',
              group: 'Chat',
              run: () => togglePinChat(selectedChat.id),
            },
            {
              id: 'chat.archive',
              label: selectedChat.archived ? 'Unarchive current chat' : 'Archive current chat',
              group: 'Chat',
              run: () => toggleArchiveChat(selectedChat.id),
            },
            {
              id: 'chat.export-md',
              label: 'Export chat as Markdown',
              group: 'Chat',
              run: () => exportChat(selectedChat, 'md'),
            },
            {
              id: 'chat.export-json',
              label: 'Export chat as JSON',
              group: 'Chat',
              run: () => exportChat(selectedChat, 'json'),
            },
            {
              id: 'chat.fork',
              label: 'Fork current chat',
              group: 'Chat',
              disabled: busy || selectedChat.messages.length === 0,
              run: () => forkChatFrom(selectedChat, selectedChat.messages.length - 1),
            },
          ]
        : []),
      // Model
      {
        id: 'model.library',
        label: 'Open Models library',
        group: 'Model',
        disabled: busy,
        run: settings,
      },
      {
        id: 'model.engine',
        label: 'Inference engine settings',
        group: 'Model',
        disabled: busy,
        run: providerSettings,
      },
      {
        id: 'model.context',
        label: 'Set context window',
        group: 'Model',
        description: `Current: ${formatCtx(activeContext)}`,
        disabled: busy || Boolean(local.loading),
        run: () => setModal('Context window'),
      },
      {
        id: 'model.thinking',
        label: 'Set thinking level',
        group: 'Model',
        description: `Current: ${thinkingSpec.label}`,
        disabled: busy || availableThinking.length === 0,
        run: () => setModal('Thinking level'),
      },
      {
        id: 'model.fast',
        label: fast ? 'Disable Fast mode' : 'Enable Fast mode',
        group: 'Model',
        disabled: busy,
        run: toggleFast,
      },
      {
        id: 'model.auto-approve',
        label: auto ? 'Switch to Ask first approvals' : 'Switch to Auto approve',
        group: 'Model',
        disabled: busy,
        run: () => setAuto((v) => !v),
      },
      // View
      {
        id: 'view.sidebar',
        label: collapsed ? 'Show sidebar' : 'Collapse sidebar',
        group: 'View',
        run: () => collapse((c) => !c),
      },
      {
        id: 'view.theme-system',
        label: 'Theme: System',
        group: 'View',
        run: () => setThemePref('system'),
      },
      {
        id: 'view.theme-light',
        label: 'Theme: Light',
        group: 'View',
        run: () => setThemePref('light'),
      },
      {
        id: 'view.theme-dark',
        label: 'Theme: Dark',
        group: 'View',
        run: () => setThemePref('dark'),
      },
      {
        id: 'view.hardware',
        label: 'Open Hardware monitor',
        group: 'View',
        run: () => setModal('Hardware'),
      },
      {
        id: 'view.settings',
        label: 'Open Settings',
        group: 'View',
        run: () => setModal('Settings'),
      },
      {
        id: 'view.quickstart',
        label: 'Open Quick start',
        group: 'View',
        disabled: busy || creating,
        run: () => {
          setStarting(true)
          setModal('')
        },
      },
    ]
    return cmds
  }, [
    busy,
    projects.length,
    panel,
    docked,
    wide,
    cwd,
    shell,
    queuedPrompts.length,
    showArchived,
    archivedCount,
    selectedChat,
    activeContext,
    local.loading,
    thinkingSpec.label,
    availableThinking.length,
    fast,
    auto,
    collapsed,
    creating,
  ])

  function renderSidebarChat(chat: Chat) {
    if (editingChatId === chat.id) {
      return (
        <form
          key={chat.id}
          className="chatRenameForm"
          onSubmit={(e) => {
            e.preventDefault()
            commitRenameChat()
          }}
        >
          <input
            autoFocus
            value={editingTitle}
            aria-label="Rename chat"
            onChange={(e) => setEditingTitle(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault()
                cancelRenameRef.current = true
                setEditingChatId('')
                setEditingTitle('')
              }
            }}
            onBlur={commitRenameChat}
          />
          <button type="submit" title="Save title" aria-label="Save title">
            <Check />
          </button>
        </form>
      )
    }
    return (
      <div
        key={chat.id}
        className={'chatRow' + (selected === chat.id ? ' active' : '')}
      >
        <button
          type="button"
          className="chatRowMain"
          disabled={busy}
          title={chat.title}
          onClick={() => visit(chat)}
        >
          {chat.pinned ? <Pin className="pinBadge" /> : <MessageSquare />}
          <span>{chat.title}</span>
          {chat.archived && <em className="archTag">Archived</em>}
        </button>
        <div className="chatRowActions">
          <button
            type="button"
            title={chat.pinned ? 'Unpin' : 'Pin'}
            aria-label={chat.pinned ? 'Unpin chat' : 'Pin chat'}
            onClick={() => togglePinChat(chat.id)}
          >
            {chat.pinned ? <PinOff /> : <Pin />}
          </button>
          <button
            type="button"
            title="Rename"
            aria-label="Rename chat"
            onClick={() => startRenameChat(chat)}
          >
            <Pencil />
          </button>
          <button
            type="button"
            title={chat.archived ? 'Unarchive' : 'Archive'}
            aria-label={chat.archived ? 'Unarchive chat' : 'Archive chat'}
            onClick={() => toggleArchiveChat(chat.id)}
          >
            {chat.archived ? <ArchiveRestore /> : <Archive />}
          </button>
          <button
            type="button"
            title="Delete"
            aria-label="Delete chat"
            disabled={busy && running.current.chat === chat.id}
            onClick={() => deleteChat(chat.id)}
          >
            <Trash2 />
          </button>
        </div>
      </div>
    )
  }

  const sidebarNode =
    panel === 'Files' && cwd ? (
      <div className="splitExplorerWrap">
        <ErrorBoundary label="Explorer" compact>
          <Explorer
            key={cwd}
            cwd={cwd}
            path={path}
            open={openFile}
            back={closeDock}
            revision={revision}
            refresh={refresh}
            expanded={expandedByCwd[cwd] || []}
            onExpandedChange={(next) =>
              setExpandedByCwd((prev) => ({ ...prev, [cwd]: next }))
            }
            onFileChanged={refresh}
          />
        </ErrorBoundary>
      </div>
    ) : (
      <div className="splitSidebarWrap">
        <aside>
          <div className="brand" data-tauri-drag-region>
            <img src={mark} alt="" />
            Locode
            <button title="Collapse sidebar" onClick={() => collapse(true)}>
              <PanelLeft />
            </button>
          </div>
          <button disabled={busy} className="new" onClick={() => newChat(cwd)}>
            <SquarePen />
            New chat<kbd>Ctrl N</kbd>
          </button>
          <button
            disabled={busy}
            onClick={() => setModal('Search chats')}
          >
            <Search />
            Search<kbd>Ctrl K</kbd>
          </button>
          <button
            disabled={busy || creating}
            className={starting ? 'active' : ''}
            onClick={() => {
              setStarting(true)
              setModal('')
            }}
          >
            <Rocket />
            Quick start
          </button>
          <section className="scroll">
            <h3>
              Projects
              <button disabled={busy} title="Open project" onClick={() => void chooseProject()}>
                <Plus />
              </button>
            </h3>
            {projects.map((p) => (
              <button
                key={p}
                disabled={busy}
                title={p}
                className={p === cwd ? 'active' : ''}
                onClick={() => newChat(p)}
              >
                <Folder />
                <span>{basename(p)}</span>
              </button>
            ))}
            {!projects.length && (
              <button disabled={busy} onClick={() => void chooseProject()}>
                <FolderPlus />
                Open project
              </button>
            )}
            <h3>
              Recent
              {archivedCount > 0 && (
                <button
                  type="button"
                  className="archiveToggle"
                  aria-pressed={showArchived}
                  title={showArchived ? 'Hide archived chats' : 'Show archived chats'}
                  onClick={() => setShowArchived((v) => !v)}
                >
                  <Archive />
                  {archivedCount}
                </button>
              )}
            </h3>
            {visibleChats.map(renderSidebarChat)}
            {!visibleChats.length && (
              <p className="empty">
                {archivedCount > 0 && !showArchived ? 'All chats archived' : 'No chats yet'}
              </p>
            )}
          </section>
          <button disabled={busy} onClick={settings}>
            <Box />
            Models
          </button>
          <button onClick={() => setModal('Hardware')}>
            <Activity />
            Hardware
          </button>
          <button onClick={() => setModal('Settings')}>
            <Settings2 />
            Settings
          </button>
          <button
            className="engine"
            disabled={busy}
            onClick={providerSettings}
            title="Inference engine settings"
          >
            <Cpu />
            <span>
              {!ready
                ? 'Connecting…'
                : local.loading
                  ? 'Preparing model…'
                  : config.provider === 'llamacpp' && config.endpoint
                    ? 'External engine'
                    : label(config.provider)}
            </span>
            <ChevronRight />
          </button>
        </aside>
      </div>
    )

  const activeEditorTabs = useMemo(() => {
    const list = cwd ? editorTabsByCwd[cwd] || [] : []
    const dirtySet = new Set(cwd ? dirtyPathsByCwd[cwd] || [] : [])
    const combined = path && !list.includes(path) ? [...list, path] : list
    return combined.map((p) => ({ path: p, dirty: dirtySet.has(p) }))
  }, [cwd, editorTabsByCwd, dirtyPathsByCwd, path])

  const installedModels = useMemo(() => (library?.models ?? []).flatMap((model) => {
    const quant = model.quants?.find((option) => option.installed && option.path === local.path)
      ?? model.quants?.find((option) => option.installed)
    return quant || model.installed ? [{ model, quant }] : []
  }), [library, local.path])
  const modelChoices: ComposerChoice[] = [
    ...(!managed || busy || local.loading ? [] : installedModels.map(({ model, quant }) => ({
      label: model.name,
      detail: quant?.label,
      checked: local.path === (quant?.path ?? model.path),
      run: () => {
        if (local.path !== (quant?.path ?? model.path)) {
          command({ type: 'load', modelId: model.id, quantId: quant?.id, context: contextPref })
        }
      },
    }))),
    { label: 'Model library…', run: settings },
    { label: 'Inference settings…', run: providerSettings },
  ]
  const contextChoices: ComposerChoice[] = [undefined, ...CONTEXT_PRESETS].map((size) => ({
    label: size === undefined ? 'Auto' : formatCtx(size),
    detail: size === undefined
      ? library?.hardware.context ? formatCtx(library.hardware.context) + ' recommended' : undefined
      : size.toLocaleString() + ' tokens',
    checked: contextPref === size,
    run: () => changeContext(size),
  }))
  const thinkingChoices: ComposerChoice[] = availableThinking.map((level) => ({
    label: level.label,
    detail: level.detail,
    checked: thinkingSpec.id === level.id,
    run: () => changeThinking(level.id),
  }))

  const runPhase = approval ? 'Waiting for approval'
    : /^generating\b/i.test(status) ? 'Generating response'
      : /^thinking\b/i.test(status) ? 'Thinking'
        : status || 'Starting agent…'
  const generationSpeed = busy && stream && metrics.liveGenTps
    ? metrics.liveGenTps
    : metrics.genTps || (busy ? metrics.liveGenTps : undefined)
  const generationLabel = generationSpeed && generationSpeed > 0 ? generationSpeed.toFixed(1) + ' tok/s gen' : ''

  const dockNode = (
    <div
      ref={dockRef}
      className="splitDockWrap"
      onAnimationEnd={(event) => {
        if (exitingDock && event.target === event.currentTarget) setClosingPanel('')
      }}
    >
      <ErrorBoundary label={visibleDockPanel || 'Side panel'} compact>
        <Dock
          key={cwd}
          panel={visibleDockPanel}
          {...{ cwd, path, revision, dark, busy, wide, restored }}
          toggle={() => widen(!wide)}
          changes={edits}
          steps={selectedChat?.steps || emptySteps}
          phaseLabel={busy ? runPhase : undefined}
          close={closeDock}
          open={openFile}
          tabs={activeEditorTabs}
          onCloseTab={handleCloseTab}
          onDirtyChange={handleDirtyChange}
          onFileSaved={refresh}
          onAskSelection={handleAskSelection}
          contextData={contextMeterData?.budget}
          chatId={selectedChat?.id}
          onContextUpdated={(nextBudget) => {
            if (selectedChat?.id) {
              setBackendBudgets((prev) => ({ ...prev, [selectedChat.id]: nextBudget }))
            }
          }}
          attach={attachFromDock}
        />
      </ErrorBoundary>
    </div>
  )

  const chatPaneNode = (
    <div className="chatPane">
      {starting ? (
        <div className="startWrap">
          <Suspense fallback={<p className="startLoading" role="status">Opening Quick start…</p>}>
            <LazyStart
              dark={dark}
              library={library}
              local={local}
              connected={ready}
              creating={creating}
              model={managed ? local.name || config.model : config.model}
              configured={managed ? Boolean(local.path) : Boolean(config.model)}
              hasProject={Boolean(cwd)}
              open={chooseProject}
              models={settings}
              skip={() => {
                leaveStart()
                requestAnimationFrame(() => input.current?.focus({ preventScroll: true }))
              }}
              demo={launchDemo}
              command={(msg) => command({ ...msg, context: contextPref })}
            />
          </Suspense>
        </div>
      ) : (
        <div className={'workspace ' + (selectedChat ? 'conversation' : 'welcome')}>
          {!selectedChat && (
            <>
              <Landscape dark={dark} />
              <h1>What should we build?</h1>
            </>
          )}
          {selectedChat && (
            <>
              <div className="chatTopBar">
                <span className="chatTopTitle" title={selectedChat.title}>
                  {selectedChat.title}
                </span>
                {contextMeterData && (
                  <ContextRingButton
                    usedTokens={contextMeterData.budget.usedTokens}
                    maxTokens={
                      contextMeterData.budget.maxTokens ||
                      activeContext ||
                      Math.max(
                        1,
                        contextMeterData.budget.usedTokens +
                          Math.max(0, contextMeterData.budget.freeBudgetTokens),
                      )
                    }
                    utilization={contextMeterData.budget.utilization}
                    active={panel === 'Context'}
                    onClick={() => toggleDock('Context')}
                  />
                )}
                <button
                  type="button"
                  title={selectedChat.pinned ? 'Unpin chat' : 'Pin chat'}
                  onClick={() => togglePinChat(selectedChat.id)}
                >
                  {selectedChat.pinned ? <PinOff /> : <Pin />}
                </button>
                <button
                  type="button"
                  title="Rename chat"
                  onClick={() => startRenameChat(selectedChat)}
                >
                  <Pencil />
                </button>
                <button
                  type="button"
                  title={selectedChat.archived ? 'Unarchive chat' : 'Archive chat'}
                  onClick={() => toggleArchiveChat(selectedChat.id)}
                >
                  {selectedChat.archived ? <ArchiveRestore /> : <Archive />}
                </button>
                <button
                  type="button"
                  title="Export as Markdown"
                  onClick={() => exportChat(selectedChat, 'md')}
                >
                  <Download />
                  MD
                </button>
                <button
                  type="button"
                  title="Export as JSON"
                  onClick={() => exportChat(selectedChat, 'json')}
                >
                  <Download />
                  JSON
                </button>
              </div>
              <ConversationScroll chatId={selectedChat.id} followRequest={followRequest}>
                {selectedChat.messages.map((m, i) => {
                  const isUser = m.type === 'user'
                  const isAssistant = m.type === 'assistant'
                  if (isUser || isAssistant) {
                    return (
                      <div
                        key={`${selectedChat.id}-${i}`}
                        className={'msgItem ' + (isUser ? 'isUser' : 'isAssistant')}
                      >
                        <MessageRow message={m} cwd={selectedChat.cwd} />
                        <MessageActionBar
                          role={isUser ? 'user' : 'assistant'}
                          text={m.text || ''}
                          busy={busy}
                          onEdit={isUser ? () => startEditUserMessage(selectedChat, i) : undefined}
                          onRegenerate={
                            isAssistant
                              ? () => regenerateAssistantMessage(selectedChat, i)
                              : undefined
                          }
                          onFork={() => forkChatFrom(selectedChat, i)}
                        />
                      </div>
                    )
                  }
                  if (m.type === 'compacted') {
                    return (
                      <CompactionDivider
                        key={`${selectedChat.id}-${i}`}
                        beforeTokens={m.beforeTokens ?? 0}
                        afterTokens={m.afterTokens ?? 0}
                      />
                    )
                  }
                  return <MessageRow message={m} cwd={selectedChat.cwd} key={`${selectedChat.id}-${i}`} />
                })}
                {reasoningStream && (
                  <details className="thinking">
                    <summary>
                      <Brain />
                      {stream
                        ? 'Thought for ' + reasoningSec.toFixed(1) + 's'
                        : 'Thinking… ' + reasoningSec.toFixed(1) + 's'}
                    </summary>
                    <pre>{reasoningStream}</pre>
                  </details>
                )}
                {stream && (
                  <div className="msgItem isAssistant">
                    <AssistantFrame streaming>
                      <div className="response">{stream}</div>
                    </AssistantFrame>
                  </div>
                )}
                {approval && (
                  <div className="approval">
                    {selectedChat.messages.at(-1)?.type === 'patch' &&
                    ['edit_file', 'write_file', 'multi_edit_file'].includes(
                      approval.name || '',
                    ) ? (
                      <>
                        <strong>Apply these changes?</strong>
                        <details>
                          <summary>Tool details</summary>
                          <pre>{approval.text}</pre>
                        </details>
                      </>
                    ) : (
                      <>
                        <strong>Allow {approval.name}?</strong>
                        <p>{approval.reason}</p>
                        <pre>{approval.text}</pre>
                      </>
                    )}
                    <div className="actions">
                      <button onClick={() => answer(false)}>Deny</button>
                      <button className="primary" onClick={() => answer(true)}>
                        Allow once
                      </button>
                    </div>
                  </div>
                )}
                {(() => {
                  if (busy) return null
                  const parts: string[] = []
                  if (metrics.tokens > 0) parts.push(metrics.tokens.toLocaleString() + ' tokens')
                  if (metrics.prefillTps && metrics.prefillTps > 0)
                    parts.push(metrics.prefillTps.toFixed(1) + ' tok/s prefill')
                  if (generationLabel) parts.push(generationLabel)
                  return parts.length > 0 ? (
                    <small className="metrics">{parts.join(' · ')}</small>
                  ) : null
                })()}
              </ConversationScroll>
            </>
          )}
          <div className="composerColumn">
            <div className="composerArea">
              {mentionTrigger && (
                <div className="mentionDock">
                  <MentionPopover
                    open={true}
                    items={mentionItems}
                    activeIndex={mentionActiveIdx}
                    query={mentionTrigger.query}
                    onHover={setMentionActiveIdx}
                    onSelect={applyMentionSelection}
                    emptyText={
                      mentionTrigger.kind === 'slash'
                        ? 'No matching commands'
                        : cwd
                          ? 'No matching files or folders'
                          : 'Open a project folder to mention files'
                    }
                  />
                </div>
              )}
              {editingMessage && (
                <div className="editBanner">
                  <span>Editing message — sending replaces subsequent turns</span>
                  <button
                    type="button"
                    onClick={() => {
                      setEditingMessage(null)
                      setPrompt('')
                    }}
                  >
                    Cancel
                  </button>
                </div>
              )}
              <PromptQueueBar
                items={queuedPrompts}
                onRemove={removeQueuedPrompt}
                onMoveUp={moveQueuedPromptUp}
                onSendNext={sendQueuedPromptNext}
                onClearAll={() => setQueuedPrompts([])}
              />
              <div
                className="composer"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  const files = Array.from(e.dataTransfer.files).filter((f) =>
                    f.type.startsWith('image/'),
                  )
                  if (files.length > 0) {
                    e.preventDefault()
                    files.forEach(addImageFile)
                  }
                }}
              >
                {pendingImages.length > 0 && (
                  <div className="attachments">
                    {pendingImages.map((img, i) => (
                      <div className="thumb" key={`${img.name}-${i}`} title={img.name}>
                        <img src={img.url} alt={img.name} />
                        <button
                          type="button"
                          aria-label="Remove image"
                          onClick={() =>
                            setPendingImages((prev) => prev.filter((_, idx) => idx !== i))
                          }
                        >
                          <X />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
                <textarea
                  ref={input}
                  autoFocus
                  aria-label={busy ? 'Follow-up message' : 'Message Locode'}
                  value={prompt}
                  onChange={handleComposerChange}
                  onSelect={(e) => {
                    const el = e.currentTarget
                    setMentionTrigger(parseComposerTrigger(el.value, el.selectionStart ?? el.value.length))
                  }}
                  onBlur={() => {
                    // Defer clearing slightly so option clicks via onMouseDown succeed
                    window.setTimeout(() => setMentionTrigger(null), 120)
                  }}
                  onPaste={(e) => {
                    const files = Array.from(e.clipboardData.items)
                      .filter((item) => item.kind === 'file' && item.type.startsWith('image/'))
                      .map((item) => item.getAsFile())
                      .filter((f): f is File => Boolean(f))
                    if (files.length > 0) {
                      e.preventDefault()
                      files.forEach(addImageFile)
                    }
                  }}
                  onKeyDown={(e) => {
                    if (mentionTrigger) {
                      if (e.key === 'Escape') {
                        e.preventDefault()
                        setMentionTrigger(null)
                        return
                      }
                      if (e.key === 'ArrowDown' && mentionItems.length > 0) {
                        e.preventDefault()
                        setMentionActiveIdx((i) => (i + 1) % mentionItems.length)
                        return
                      }
                      if (e.key === 'ArrowUp' && mentionItems.length > 0) {
                        e.preventDefault()
                        setMentionActiveIdx((i) => (i - 1 + mentionItems.length) % mentionItems.length)
                        return
                      }
                      if ((e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey)) && mentionItems.length > 0) {
                        e.preventDefault()
                        applyMentionSelection(mentionItems[mentionActiveIdx] || mentionItems[0])
                        return
                      }
                    }
                    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                      e.preventDefault()
                      void submit()
                    }
                  }}
                  placeholder={
                    busy
                      ? 'Write a follow-up to send next…'
                      : 'Ask Locode anything · type @ for files or / for commands…'
                  }
                />
                {busy && (
                  <div className={'composerStatus' + (approval ? ' awaitingApproval' : '')}>
                    <span className="runSignal" aria-hidden="true" />
                    <span className="composerPhase" role="status" title={status || undefined}>{runPhase}</span>
                    {generationLabel && (
                      <small className="composerRate" title={metrics.prefillTps ? metrics.prefillTps.toFixed(1) + ' tok/s prefill' : undefined}>
                        {generationLabel}
                      </small>
                    )}
                  </div>
                )}
                <div className="controls">
                  <button title="Attach file" disabled={busy} onClick={() => void attach()}>
                    <Paperclip />
                  </button>
                  <button title="Attach image" disabled={busy} onClick={() => void attachImage()}>
                    <ImagePlus />
                  </button>
                  <button
                    type="button"
                    title="Prompt templates, project rules & memory"
                    aria-label="Prompts"
                    onClick={() => setPromptManagerOpen(true)}
                  >
                    <BookOpen />
                  </button>
                  <ComposerPicker
                    disabled={busy}
                    className="model"
                    label="Model"
                    title={config.model}
                    choices={modelChoices}
                  >
                    {local.path ? <i className="live" /> : <Box />}
                    <span>
                      {local.loading
                        ? local.total
                          ? 'Downloading ' +
                            Math.floor((100 * (local.bytes || 0)) / local.total) +
                            '%'
                          : 'Preparing model…'
                        : config.model}
                    </span>
                    <ChevronDown />
                  </ComposerPicker>
                  <ComposerPicker
                    label="Execution mode"
                    disabled={busy}
                    choices={AGENT_MODES.map((mode) => ({
                      label: mode.label,
                      detail: mode.detail,
                      checked: agentMode === mode.id,
                      run: () => setAgentMode(mode.id),
                    }))}
                  >
                    {AGENT_MODES.find((mode) => mode.id === agentMode)?.label}
                    <ChevronDown />
                  </ComposerPicker>
                  <ComposerPicker
                    className="ctx"
                    label="Context window"
                    disabled={busy || Boolean(local.loading)}
                    choices={contextChoices}
                  >
                    <Layers />
                    <span>{formatCtx(activeContext)}</span>
                    <ChevronDown />
                  </ComposerPicker>
                  {contextMeterData && (
                    <ContextMeter
                      budget={contextMeterData.budget}
                      visibleFiles={contextMeterData.visibleFiles}
                      onOpenFile={cwd ? openFile : undefined}
                    />
                  )}
                  {managed && config.gguf && (
                    <button
                      className="fast"
                      disabled={busy}
                      aria-label="Fast mode"
                      aria-pressed={fastMode}
                      title="Fast mode · Compact tool prompts and thinking off for local models"
                      onClick={toggleFast}
                    >
                      <Zap />
                      {fastMode && 'Fast'}
                    </button>
                  )}
                  {!fastMode && availableThinking.length > 0 && (
                    <ComposerPicker
                      disabled={busy}
                      className="ctx"
                      label="Thinking level"
                      title={
                        'Thinking: ' + thinkingSpec.label + ' (' + thinkingSpec.detail + ')'
                      }
                      choices={thinkingChoices}
                    >
                      <Brain />
                      <span>{thinkingSpec.short}</span>
                      <ChevronDown />
                    </ComposerPicker>
                  )}
                  <button
                    disabled={busy}
                    className="mode"
                    title="Tool approval settings"
                    onClick={() => setModal('Settings')}
                  >
                    {auto ? <Zap /> : <ShieldCheck />}
                    {auto ? 'Auto approve' : 'Ask first'}
                    <ChevronDown />
                  </button>
                  {busy ? (
                    <div className="composerRunActions">
                      <button
                        type="button"
                        className="composerStop"
                        title="Stop current response"
                        onClick={() => {
                          setStatus('Stopping…')
                          void send({ type: 'cancel' })
                        }}
                      >
                        <Square fill="currentColor" aria-hidden="true" />
                        Stop
                      </button>
                      <button
                        type="button"
                        className="submit composerQueue"
                        disabled={!prompt.trim()}
                        title="Queue for when the current response finishes"
                        onClick={() => void submit()}
                      >
                        <ListPlus aria-hidden="true" />
                        Queue
                      </button>
                    </div>
                  ) : (
                    <button
                      className="submit"
                      disabled={!ready || !prompt.trim()}
                      title="Send message"
                      onClick={() => void submit()}
                    >
                      <ArrowUp />
                    </button>
                  )}
                </div>
              </div>
            </div>
            {!selectedChat && (
              <div className="suggestions">
                <button onClick={() => setStarting(true)}>
                  <Rocket />
                  Try a demo
                </button>
                {suggestions.map(({ icon: Icon, title, prompt }) => (
                  <button
                    key={title}
                    onClick={() => {
                      setPrompt(prompt)
                      input.current?.focus()
                    }}
                  >
                    <Icon />
                    {title}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )

  const articleNode = (
    <article>
      <header data-tauri-drag-region>
        {collapsed && panel !== 'Files' && (
          <button title="Show sidebar" onClick={() => collapse(false)}>
            <PanelLeft />
          </button>
        )}
        <button
          className="project"
          disabled={busy}
          onClick={() => (projects.length ? setModal('Switch project') : void chooseProject())}
          title={cwd || 'Select project'}
        >
          <FolderOpen />
          <span>{cwd ? basename(cwd) : 'Select project'}</span>
          <ChevronDown size={13} />
        </button>
        <div className="workTabs">
          {tabs.map(([tab, Icon]) => (
            <button
              key={tab}
              title={
                tab +
                (tab === 'Terminal'
                  ? ' (Ctrl + `)'
                  : tab === 'Files'
                    ? ' (Ctrl + Shift + E)'
                    : '')
              }
              aria-label={tab}
              aria-pressed={tab === 'Terminal' ? shell : panel === tab}
              onClick={async () => {
                if (!cwd) {
                  const folder = await chooseProject()
                  if (!folder) return
                  if (tab === 'Terminal') {
                    setShells((prev) => [...prev, folder])
                    showShell(true)
                  } else setPanel(tab)
                  return
                }
                leaveStart()
                if (tab === 'Terminal') toggleShell()
                else toggleDock(tab)
              }}
            >
              <Icon />
              <span>{tab}</span>
              {tab === 'Changes' && edits.length > 0 && <b>{edits.length}</b>}
              {tab === 'Activity' && busy && <i className="live" />}
            </button>
          ))}
        </div>
        <div className="window">
          <button aria-label="Minimize" onClick={() => windowButton('minimize')}>
            <Minus />
          </button>
          <button aria-label="Maximize" onClick={() => windowButton('toggleMaximize')}>
            <Square />
          </button>
          <button aria-label="Close" onClick={() => windowButton('close')}>
            <X />
          </button>
        </div>
      </header>
      {notice && (
        <div className="notice">
          <CircleAlert />
          <span>{notice}</span>
          <button
            type="button"
            aria-label="Dismiss notice"
            onClick={() => setNotice('')}
            style={{ marginLeft: 'auto', padding: 2 }}
          >
            <X size={13} />
          </button>
        </div>
      )}
      <div className="workBody">
        <SplitPane
          className="workSplit"
          direction="horizontal"
          sizeSide="secondary"
          collapseSide="secondary"
          collapsed={!docked}
          exitingSecondary={exitingDock}
          retainSecondary={Boolean(path || edits.length)}
          size={dockSize}
          onSizeChange={setDockSize}
          min={320}
          max={960}
          defaultSize={540}
          handleLabel="Resize side panel"
          primary={chatPaneNode}
          secondary={dockNode}
        />
      </div>
      <Suspense fallback={null}>
        {shells.map((root) => (
          <ErrorBoundary key={root} label="Terminal" compact>
            <Shell
              cwd={root}
              visible={shell && root === cwd}
              hide={() => showShell(false)}
              close={() => {
                showShell(false)
                setShells((s) => s.filter((p) => p !== root))
              }}
              onSendToAgent={handleTerminalToAgent}
            />
          </ErrorBoundary>
        ))}
      </Suspense>
    </article>
  )

  return (
    <main
      className={[
        collapsed ? 'collapsed' : '',
        docked ? 'split' : '',
        wide && docked ? 'wide' : '',
        shell ? 'hasShell' : '',
      ].join(' ')}
    >
      <style>{MAIN_UI_STYLES}</style>
      <SplitPane
        direction="horizontal"
        sizeSide="primary"
        collapseSide="primary"
        collapsed={collapsed && panel !== 'Files'}
        size={sidebarSize}
        onSizeChange={setSidebarSize}
        min={180}
        max={420}
        defaultSize={244}
        handleLabel="Resize sidebar"
        primary={sidebarNode}
        secondary={articleNode}
      />

      <CommandPalette
        open={paletteOpen}
        commands={paletteCommands}
        recentIds={recentCommandIds}
        onClose={() => setPaletteOpen(false)}
        onRun={recordCommandRun}
        placeholder="Type a command… (Ctrl+Shift+P)"
      />

      {promptManagerOpen && (
        <Suspense fallback={null}>
          <LazyPromptManager
            open={promptManagerOpen}
            onClose={() => setPromptManagerOpen(false)}
            templates={promptTemplates}
            rules={projectRules}
            editableRuleFiles={editableRuleFiles}
            memory={projectMemoryItems}
            busy={promptManagerBusy}
            error={promptManagerError}
            onUseTemplate={(tpl) => {
              const vars = {
                file: path || '',
                selection: '',
                diff: '',
                cwd: cwd || '',
              }
              void promptsApi
                .render(tpl.content, vars)
                .then((rendered) => {
                  setPromptManagerOpen(false)
                  insertIntoComposer(rendered)
                })
                .catch(() => {
                  setPromptManagerOpen(false)
                  insertIntoComposer(tpl.content)
                })
            }}
            onSaveTemplate={async (tpl) => {
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                await promptsApi.save({
                  id: tpl.id,
                  title: tpl.title,
                  category: tpl.category as PromptCategory,
                  content: tpl.content,
                  description: tpl.description,
                  pinned: tpl.pinned,
                })
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
            onDeleteTemplate={async (id) => {
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                await promptsApi.delete(id)
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
            onDuplicateTemplate={async (id) => {
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                await promptsApi.duplicate(id)
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
            onPinTemplate={async (id, pinned) => {
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                await promptsApi.pin(id, pinned)
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
            onSaveRule={async (filename, content) => {
              if (!cwd) {
                setPromptManagerError('Open a project folder to save project rules.')
                return
              }
              if (filename !== 'LOCODE.md' && filename !== 'AGENTS.md') {
                setPromptManagerError('Only LOCODE.md and AGENTS.md can be edited.')
                return
              }
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                await memoryApi.saveRule(cwd, filename, content)
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
            onDeleteRule={async (filename) => {
              if (!cwd) return
              if (filename !== 'LOCODE.md' && filename !== 'AGENTS.md') return
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                await memoryApi.deleteRule(cwd, filename)
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
            onSaveMemory={async (entry) => {
              if (!cwd) {
                setPromptManagerError('Open a project folder to save memory entries.')
                return
              }
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                const kind =
                  entry.kind === 'command' ||
                  entry.kind === 'convention' ||
                  entry.kind === 'note' ||
                  entry.kind === 'fact'
                    ? entry.kind
                    : 'note'
                await memoryApi.save(cwd, {
                  kind,
                  key: entry.key || entry.value.slice(0, 32),
                  value: entry.value,
                  source: 'user',
                })
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
            onDeleteMemory={async (id) => {
              if (!cwd) return
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                await memoryApi.delete(cwd, id)
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
            onClearMemory={async () => {
              if (!cwd) return
              setPromptManagerBusy(true)
              setPromptManagerError('')
              try {
                await memoryApi.clear(cwd)
                await loadPromptManagerData()
              } catch (e) {
                setPromptManagerError(e instanceof Error ? e.message : String(e))
              } finally {
                setPromptManagerBusy(false)
              }
            }}
          />
        </Suspense>
      )}

      {modal && (
        <ModalLayer label={modal} onDismiss={() => setModal('')}>
          <div
            key={modal}
            className={
              modal === 'Models'
                ? 'dialog library'
                : modal === 'Hardware'
                  ? 'dialog hardware'
                  : modal === 'Search chats'
                    ? 'dialog chatSearchDialog'
                    : modal === 'Settings'
                      ? 'dialog settingsDialog'
                      : 'dialog'
            }
          >
            <h2>
              {returnsToSettings && (
                <button
                  type="button"
                  className="dialogBack"
                  data-dialog-focus
                  aria-label="Back to Settings"
                  title="Back to Settings"
                  onClick={() => setModal('Settings')}
                >
                  <ArrowLeft size={16} aria-hidden="true" />
                </button>
              )}
              {modal}
              <button
                data-dialog-focus={!returnsToSettings && modal !== 'Search chats' &&
                  (modal !== 'Settings' || !settingsFocus || busy) ? '' : undefined}
                aria-label="Close dialog"
                onClick={() => setModal('')}
              >
                <X />
              </button>
            </h2>
            {modal === 'Hardware' && (
              <div className="hwDialogBody">
                <Benchmark
                  cal={cal}
                  mode={override}
                  disabled={busy || !local.path || !!local.loading}
                  command={(type) => command({ type })}
                  auto={() => {
                    setFast(undefined)
                    try {
                      localStorage.removeItem('fastLocal')
                    } catch {
                      // Ignore storage errors
                    }
                  }}
                />
                <Suspense
                  fallback={
                    <div className="hwLoading" role="status" aria-live="polite">
                      <p className="hwNote">Loading hardware monitor…</p>
                      <div className="hwSkeleton" aria-hidden="true" />
                      <div className="hwSkeleton" aria-hidden="true" />
                    </div>
                  }
                >
                  <LazyHardware
                    optimizationMode={optimizationMode}
                    onOptimizationModeChange={(nextMode) => {
                      optimizationModeRef.current = nextMode
                      setOptimizationMode(nextMode)
                      void send({ type: 'refreshLibrary', optimizationMode: nextMode }).catch(e=>setNotice(String(e)))
                    }}
                  />
                </Suspense>
              </div>
            )}
            {modal === 'Models' && (
              <Suspense fallback={
                <div className="modelLibraryLoading" role="status">
                  <span>Loading model library…</span>
                  <div className="modelLoadingRow" aria-hidden="true" />
                  <div className="modelLoadingRow" aria-hidden="true" />
                  <div className="modelLoadingRow" aria-hidden="true" />
                </div>
              }>
                <LazyLibrary
                  library={library}
                  state={local}
                  selected={config.gguf}
                  contextPref={contextPref}
                  onContextChange={changeContext}
                  kvPref={engine.cacheTypeK}
                  onKvChange={changeKvCache}
                  onMmprojChange={changeMmproj}
                  command={command}
                  providers={providerSettings}
                />
              </Suspense>
            )}
            {modal === 'Context window' && (
              <>
                <button
                  disabled={busy || Boolean(local.loading)}
                  onClick={() => {
                    changeContext(undefined)
                    setModal('')
                  }}
                >
                  <Layers />
                  Auto
                  {library?.hardware.context
                    ? ' (' + formatCtx(library.hardware.context) + ' recommended)'
                    : ''}
                  {contextPref === undefined && <Check />}
                </button>
                {CONTEXT_PRESETS.map((size) => (
                  <button
                    key={size}
                    disabled={busy || Boolean(local.loading)}
                    onClick={() => {
                      changeContext(size)
                      setModal('')
                    }}
                  >
                    <Layers />
                    {formatCtx(size)} ({size.toLocaleString()} tokens)
                    {contextPref === size && <Check />}
                  </button>
                ))}
                <p>
                  Larger context holds more code and history, and uses more memory on local models.
                  Changing this reloads the active local model.
                </p>
              </>
            )}
            {modal === 'Model settings' && (
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  const trimmedEndpoint = draft.endpoint.trim()
                  const isManagedLlama = draft.provider === 'llamacpp' && !trimmedEndpoint
                  const modelName = isManagedLlama
                    ? draft.model || config.model || 'Choose model'
                    : draft.model.trim()
                  if (!modelName) return
                  const next = {
                    ...draft,
                    model: modelName,
                    endpoint: trimmedEndpoint,
                  }
                  const nextEngine: EngineConfig = {
                    ...engineDraft,
                    serverPath: engineDraft.serverPath?.trim() || undefined,
                    device: engineDraft.device || undefined,
                    extraArgs: engineDraft.extraArgs?.trim() || undefined,
                  }
                  const engineChanged = JSON.stringify(nextEngine) !== JSON.stringify(engine)
                  setConfig(next)
                  setEngine(nextEngine)
                  engineRef.current = nextEngine
                  try {
                    localStorage.setItem('model', JSON.stringify(next))
                    localStorage.setItem('engine', JSON.stringify(nextEngine))
                  } catch {
                    // Ignore storage errors
                  }
                  setCredential(secret)
                  if (!isManagedLlama) {
                    if (local.path) command({ type: 'unload' })
                  } else if (engineChanged && (local.path || config.gguf)) {
                    command({
                      type: 'load',
                      path: local.path || config.gguf,
                      context: contextRef.current,
                      thinking: thinkingRef.current,
                      engine: nextEngine,
                    })
                  }
                  setModal('')
                }}
              >
                <label>
                  Provider
                  <select
                    value={draft.provider}
                    onChange={(e) => {
                      const provider = e.target.value
                      setDraft({
                        provider,
                        model:
                          provider === 'llamacpp'
                            ? config.provider === 'llamacpp'
                              ? config.model
                              : 'Choose model'
                            : providers.find((p) => p.name === provider)?.defaultModel || '',
                        endpoint: '',
                        ...(provider === 'llamacpp' && config.gguf ? { gguf: config.gguf } : {}),
                      })
                      setSecret('')
                    }}
                  >
                    {orderedProviders.map((p) => (
                      <option key={p.name} value={p.name}>
                        {label(p.name)} · {p.type}
                      </option>
                    ))}
                  </select>
                </label>
                {(draft.provider !== 'llamacpp' || draft.endpoint.trim()) && (
                  <label>
                    Model ID
                    <input
                      required
                      value={draft.model}
                      onChange={(e) => setDraft({ ...draft, model: e.target.value })}
                    />
                  </label>
                )}
                {draft.provider === 'ollama' && (
                  <>
                    <button
                      type="button"
                      className="discover"
                      onClick={() => {
                        setDiscovery(undefined)
                        void send({ type: 'models', endpoint: draft.endpoint })
                      }}
                    >
                      <Search />
                      Find installed models
                    </button>
                    {discovery?.endpoint === draft.endpoint &&
                      (discovery.models.length ? (
                        <select
                          aria-label="Installed Ollama models"
                          value={draft.model}
                          onChange={(e) => setDraft({ ...draft, model: e.target.value })}
                        >
                          <option value="" disabled>
                            Select an installed model
                          </option>
                          {discovery.models.map((model) => (
                            <option key={model}>{model}</option>
                          ))}
                        </select>
                      ) : (
                        <p role="status">
                          {discovery.text || 'No models installed on this server.'}
                        </p>
                      ))}
                  </>
                )}
                <label>
                  Server URL{draft.provider === 'llamacpp' ? ' · optional external engine' : ''}
                  <input
                    type="url"
                    placeholder={
                      draft.provider === 'ollama'
                        ? 'http://127.0.0.1:11434'
                        : draft.provider === 'llamacpp'
                          ? 'Leave blank to use managed binary'
                          : 'Provider default'
                    }
                    value={draft.endpoint}
                    onChange={(e) => {
                      setDraft({ ...draft, endpoint: e.target.value })
                      setSecret('')
                    }}
                  />
                </label>
                {draft.provider === 'llamacpp' && !draft.endpoint.trim() && (
                  <div className="engineBox">
                    <div className="engineBinary">
                      <span title={engineDraft.serverPath || 'Bundled llama.cpp (b13598)'}>
                        Engine:{' '}
                        {engineDraft.serverPath
                          ? basename(engineDraft.serverPath)
                          : 'Bundled llama.cpp (b13598)'}
                      </span>
                      <button type="button" onClick={() => void browseEngine()}>
                        Browse…
                      </button>
                      {engineDraft.serverPath && (
                        <button
                          type="button"
                          onClick={() =>
                            setEngineDraft((prev) => ({ ...prev, serverPath: undefined }))
                          }
                        >
                          Reset
                        </button>
                      )}
                    </div>
                    <div className="engineGrid">
                      <label>
                        Backend engine
                        <select
                          value={engineDraft.preferredEngine || 'auto'}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              preferredEngine:
                                e.target.value === 'auto'
                                  ? undefined
                                  : (e.target.value as 'llamacpp' | 'strata'),
                            }))
                          }
                        >
                          <option value="auto">Auto (recommended)</option>
                          <option value="llamacpp">llama.cpp (default)</option>
                          <option value="strata" disabled={!strataStatus?.installed}>
                            Strata{strataStatus?.installed ? ' (optional Qwen4)' : ' (not installed)'}
                          </option>
                        </select>
                      </label>
                      <label>
                        Device
                        <select
                          value={engineDraft.device || 'auto'}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              device: e.target.value === 'auto' ? undefined : e.target.value,
                            }))
                          }
                        >
                          <option value="auto">Auto (Vulkan)</option>
                          {library?.hardware.devices?.map((d) => (
                            <option key={d.id} value={d.id}>
                              {d.id} · {d.name}
                            </option>
                          ))}
                          <option value="cpu">CPU only</option>
                        </select>
                      </label>
                      <label>
                        GPU layers (-ngl)
                        <input
                          type="number"
                          min={0}
                          placeholder="999"
                          value={engineDraft.nGpuLayers ?? ''}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              nGpuLayers:
                                e.target.value === '' ? undefined : Number(e.target.value),
                            }))
                          }
                        />
                      </label>
                      <label>
                        KV cache
                        <select
                          value={engineDraft.cacheTypeK || 'auto'}
                          onChange={(e) => {
                            const val = e.target.value === 'auto' ? undefined : e.target.value
                            setEngineDraft((prev) => ({
                              ...prev,
                              cacheTypeK: val,
                              cacheTypeV: val,
                            }))
                          }}
                        >
                          <option value="auto">Auto (q8 → q4 → f16)</option>
                          <option value="f16">f16 (force default)</option>
                          <option value="q8_0">q8_0 (less VRAM)</option>
                          <option value="q4_0">q4_0 (smallest, enables 256K)</option>
                          <option value="bf16">bf16</option>
                        </select>
                      </label>
                      <label>
                        CPU MoE layers (--n-cpu-moe)
                        <input
                          type="number"
                          min={0}
                          placeholder="Auto"
                          value={engineDraft.cpuMoeLayers ?? ''}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              cpuMoeLayers:
                                e.target.value === '' ? undefined : Number(e.target.value),
                            }))
                          }
                        />
                      </label>
                      <label>
                        Hallucination guard
                        <select
                          value={engineDraft.strictAccuracy ? 'strict' : 'balanced'}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              strictAccuracy: e.target.value === 'strict' ? true : undefined,
                            }))
                          }
                        >
                          <option value="balanced">Balanced (allow q4_0 KV)</option>
                          <option value="strict">Strict (avoid q4_0 KV)</option>
                        </select>
                      </label>
                      <label>
                        Speculative decoding
                        <select
                          value={engineDraft.specType || 'off'}
                          onChange={(e) => {
                            const val = e.target.value as
                              | 'off'
                              | 'ngram-simple'
                              | 'draft-mtp'
                              | 'ngram-mod'
                            setEngineDraft((prev) => ({
                              ...prev,
                              specType: val === 'off' ? undefined : val,
                              specDraftMax: val === 'draft-mtp' ? (prev.specDraftMax ?? 1) : undefined,
                            }))
                          }}
                        >
                          <option value="off">Off (default)</option>
                          <option value="ngram-simple">ngram-simple (faster edits)</option>
                          <option value="draft-mtp">MTP built-in draft (n=1)</option>
                          <option value="ngram-mod">n-gram mod</option>
                        </select>
                      </label>
                      <label>
                        Threads (-t)
                        <input
                          type="number"
                          min={1}
                          placeholder="Auto"
                          value={engineDraft.threads ?? ''}
                          onChange={(e) =>
                            setEngineDraft((prev) => ({
                              ...prev,
                              threads: e.target.value === '' ? undefined : Number(e.target.value),
                            }))
                          }
                        />
                      </label>
                    </div>
                    <label>
                      Reasoning ceiling (tokens, -1 = unlimited)
                      <input
                        type="number"
                        min={-1}
                        placeholder="4096"
                        value={engineDraft.reasoningBudget ?? ''}
                        onChange={(e) =>
                          setEngineDraft((prev) => ({
                            ...prev,
                            reasoningBudget:
                              e.target.value === '' ? undefined : Number(e.target.value),
                          }))
                        }
                      />
                    </label>
                    <label>
                      Extra server flags
                      <input
                        placeholder="--flash-attn on --mlock"
                        value={engineDraft.extraArgs ?? ''}
                        onChange={(e) =>
                          setEngineDraft((prev) => ({ ...prev, extraArgs: e.target.value }))
                        }
                      />
                    </label>
                    {strataStatus?.installed && strataStatus.canPreparePack && (local.path || config.gguf) && (
                      <div className="engineBinary">
                        <span>{strataNote || 'Optional Strata pack for Qwen4 MoE'}</span>
                        <button
                          type="button"
                          disabled={strataBusy}
                          onClick={() => {
                            const modelPath = local.path || config.gguf
                            if (!modelPath) return
                            setStrataBusy(true)
                            setStrataNote('Preparing Strata pack…')
                            void inferenceApi
                              .prepareStrataPack(modelPath)
                              .then((res) =>
                                setStrataNote(res.ready ? 'Strata pack ready.' : 'Pack incomplete.'),
                              )
                              .catch((err) =>
                                setStrataNote(err instanceof Error ? err.message : String(err)),
                              )
                              .finally(() => setStrataBusy(false))
                          }}
                        >
                          {strataBusy ? 'Preparing…' : 'Prepare Strata pack'}
                        </button>
                      </div>
                    )}
                  </div>
                )}
                {providers.find((p) => p.name === draft.provider)?.type === 'cloud' && (
                  <label>
                    API key · this session only
                    <input
                      type="password"
                      autoComplete="off"
                      value={secret}
                      placeholder="Use environment variable"
                      onChange={(e) => setSecret(e.target.value)}
                    />
                  </label>
                )}
                <p>
                  {draft.provider === 'llamacpp'
                    ? draft.endpoint.trim()
                      ? 'Connects directly to an external llama-server, Strata, or OpenAI-compatible endpoint.'
                      : 'Swap the engine binary (e.g. a CUDA llama.cpp build) or tune flags. For Strata, use Server URL above. Saving restarts the active model.'
                    : 'Use the model ID from your provider or local server.'}
                </p>
                <div className="actions">
                  <button type="button" onClick={() => setModal('')}>
                    Cancel
                  </button>
                  <button className="primary">
                    {draft.provider === 'llamacpp' && !draft.endpoint.trim() && local.path
                      ? 'Save & restart'
                      : 'Save model'}
                  </button>
                </div>
              </form>
            )}
            {modal === 'Thinking level' && (
              <>
                {availableThinking.map((level) => (
                  <button
                    key={level.id}
                    disabled={busy}
                    onClick={() => {
                      changeThinking(level.id)
                      setModal('')
                    }}
                  >
                    <Brain />
                    {level.label}
                    <span className="choiceHint">{level.detail}</span>
                    {thinkingSpec.id === level.id && <Check />}
                  </button>
                ))}
                <p>
                  {localCaps
                    ? localCaps.efforts.length > 0
                      ? 'Showing the native reasoning effort levels reported by this model. Switches apply per message with no reload.'
                      : 'This model supports toggling thinking on or off per message with no reload.'
                    : 'Switches thinking level per message for supported models.'}
                </p>
              </>
            )}
            {modal === 'Settings' && (
              <SettingsPanel
                busy={busy}
                fast={fast}
                auto={auto}
                theme={themePref}
                focus={settingsFocus}
                onModels={() => {
                  setSettingsFocus('Models')
                  settings()
                }}
                onEngine={() => {
                  setSettingsFocus('Model settings')
                  providerSettings()
                }}
                onFast={toggleFast}
                onTheme={setThemePref}
                onAuto={setAuto}
              />
            )}
            {modal === 'Search chats' && <ChatSearch chats={searchableChats} busy={busy} onSelect={visit} />}
            {modal === 'Switch project' && (
              <>
                {busy && (
                  <p className="busySearchHint">
                    Agent is running — stop it before switching projects.
                  </p>
                )}
                {projects.map((path) => (
                  <button key={path} disabled={busy} onClick={() => newChat(path)}>
                    <Folder />
                    <span>{path}</span>
                  </button>
                ))}
                <button disabled={busy} onClick={() => void chooseProject()}>
                  <FolderPlus />
                  Open another project
                </button>
              </>
            )}
            {modal === 'Command palette' && (
              <button
                onClick={() => {
                  setModal('')
                  setPaletteOpen(true)
                }}
              >
                Open command palette (Ctrl+Shift+P)
              </button>
            )}
          </div>
        </ModalLayer>
      )}
    </main>
  )
}

// Completed messages keep their identity while the live response receives chunks.
const MessageRow = memo(function MessageRow({ message: m, cwd }: { message: Message; cwd: string }) {
  if (m.type === 'patch' && m.patch)
    return (
      <>
        {cwd && m.status === 'success' && !m.undone && m.name && imageMimeFromPath(m.name) && (
          <WorkspaceChatImage key={m.snapshotId || m.name} cwd={cwd} path={m.name} alt={m.name} />
        )}
        <Patch patch={m.patch} name={m.name} status={m.undone ? 'undone' : m.status} />
      </>
    )
  if (m.type === 'user')
    return (
      <div className="user">
        {m.images && m.images.length > 0 && (
          <div className="userImages">
            {m.images.map((img, i) =>
              img.url ? (
                <img key={`${img.name || 'img'}-${i}`} src={img.url} alt={img.name || 'Attached image'} />
              ) : (
                <span className="imgTag" key={`${img.name || 'img'}-${i}`}>
                  {img.name || 'image'}
                </span>
              ),
            )}
          </div>
        )}
        {m.text}
      </div>
    )
  if (m.type === 'assistant')
    return (
      <AssistantFrame>
        <AssistantContent text={m.text} cwd={cwd} />
      </AssistantFrame>
    )
  if (m.type === 'reasoning')
    return (
      <details className="thinking">
        <summary>
          <Brain />
          {m.name || 'Thought'}
        </summary>
        <pre>{m.text}</pre>
      </details>
    )
  if (m.type === 'tool' || m.type === 'diff')
    return (
      <details className={m.failed ? 'error' : ''}>
        <summary>
          <FileCode2 />
          {m.name}
        </summary>
        {m.type === 'diff' && <strong>Before</strong>}
        <pre>{m.text}</pre>
        {m.after !== undefined && (
          <>
            <strong>After</strong>
            <pre>{m.after}</pre>
          </>
        )}
      </details>
    )
  return (
    <p className={m.type}>
      {m.type === 'success' && <Check />}
      {m.text}
    </p>
  )
})

createRoot(document.getElementById('root')!).render(
  <ErrorBoundary label="Locode">
    <App />
  </ErrorBoundary>,
)

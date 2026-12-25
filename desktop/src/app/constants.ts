import { Bug, GitBranch, ListChecks } from 'lucide-react'
import type { ThinkingLevel } from '../Library'
import type { OptimizationModeId } from '../PerfDashboard'
import type { Step } from '../Workspace'
import type { AgentMode, Config, Metrics } from './types'

export const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144] as const
export const THINKING_LEVELS: ReadonlyArray<{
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

export const AGENT_MODES: Array<{ id: AgentMode; label: string; detail: string }> = [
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
export const OPTIMIZATION_MODES: OptimizationModeId[] = [
  'performance',
  'balanced',
  'low-memory',
  'battery-saver',
]

export const emptyMetrics: Metrics = { tokens: 0 }
export const emptyStreamTiming = { start: 0, chunks: 0, lastUpdate: 0 }
export const emptySteps: Step[] = []
export const MAX_STORED_IMAGE_LEN = 500_000
export const CHAT_SAVE_DEBOUNCE_MS = 450
export const MAX_RECENT_COMMANDS = 8
export const DEFAULT_CONTEXT_BUDGET = 32768

export const MAIN_UI_STYLES = `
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

export const SLASH_COMMANDS: Array<{ id: string; label: string; detail: string; value: string }> = [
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


export const defaults: Config = { provider: 'llamacpp', model: 'Choose model', endpoint: '' }
export const labels: Record<string, string> = {
  lmstudio: 'LM Studio',
  ollama: 'Ollama',
  llamacpp: 'llama.cpp',
  nim: 'NVIDIA NIM',
  openai: 'OpenAI',
  openrouter: 'OpenRouter',
  vllm: 'vLLM',
}

export const suggestions = [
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


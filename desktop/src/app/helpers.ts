import { isTauri } from '@tauri-apps/api/core'
import { getCurrentWindow } from '@tauri-apps/api/window'
import type { ThinkingLevel } from '../Library'
import type { OptimizationModeId } from '../PerfDashboard'
import type { ThemePref } from '../SettingsPanel'
import type { ContextBudget } from '../ChatEnhancements'
import type { ContextInspectorData } from '../ContextInspector'
import type { AgentMode, Chat, EngineConfig, TriggerState } from './types'
import {
  AGENT_MODES,
  DEFAULT_CONTEXT_BUDGET,
  MAX_STORED_IMAGE_LEN,
  OPTIMIZATION_MODES,
  THINKING_LEVELS,
  labels,
} from './constants'

const native = isTauri()

export function persistChats(chats: Chat[]) {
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

export function savedContext(): number | undefined {
  const value = saved<unknown>('context', undefined)
  return typeof value === 'number' && Number.isInteger(value) && value >= 2048 && value <= 262144
    ? value
    : undefined
}

export function savedThinking(): ThinkingLevel {
  const value = saved<unknown>('thinking', 'medium')
  return THINKING_LEVELS.some((t) => t.id === value) ? (value as ThinkingLevel) : 'medium'
}
export function savedTheme(): ThemePref {
  const value = saved<unknown>('theme', 'system')
  return value === 'light' || value === 'dark' ? value : 'system'
}
export function savedOptimizationMode(): OptimizationModeId {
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
export function savedAgentMode(): AgentMode {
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
export function resolvedDark(pref: ThemePref): boolean {
  return (
    pref === 'dark' ||
    (pref === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches)
  )
}
export const formatCtx = (value?: number) => (value ? Math.round(value / 1024) + 'K' : 'Auto')

export const label = (name: string) => labels[name] || name[0].toUpperCase() + name.slice(1)
export const basename = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() || path

export function saved<T>(key: string, fallback: T): T {
  try {
    return JSON.parse(localStorage.getItem(key) || 'null') ?? fallback
  } catch {
    return fallback
  }
}

const MOE_CACHE_FIT_MIGRATION_KEY = 'locode.migratedMoeCacheFitV1'

/**
 * Strips the legacy `--moe-cache-fit` sweep preset flags (which degraded
 * Qwen4 MoE decode speed and inflated RAM to >15 GB) while preserving any
 * unrelated user flags verbatim.
 */
export function stripStaleMoeCacheFitArgs(raw?: string): {
  cleaned?: string
  changed: boolean
} {
  if (!raw || !raw.trim()) return { cleaned: undefined, changed: false }
  const tokens = raw.match(/"[^"]*"|'[^']*'|\S+/g) ?? []
  const hasMoeCacheFit = tokens.some(
    (t) => t.split('=')[0].toLowerCase() === '--moe-cache-fit',
  )
  if (!hasMoeCacheFit) return { cleaned: raw.trim(), changed: false }

  const kept: string[] = []
  let changed = false
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i]
    const [rawFlag, inlineVal] = tok.split('=', 2)
    const flag = rawFlag.toLowerCase()

    if (flag === '--moe-cache-fit') {
      changed = true
      continue
    }
    if (flag === '--moe-cache-cpu-share') {
      changed = true
      if (inlineVal === undefined && i + 1 < tokens.length && !tokens[i + 1].startsWith('-')) {
        i++
      }
      continue
    }
    if (flag === '--n-cpu-moe') {
      const val = inlineVal ?? (i + 1 < tokens.length ? tokens[i + 1] : undefined)
      if (val === '41') {
        changed = true
        if (inlineVal === undefined && i + 1 < tokens.length) i++
        continue
      }
    }
    if (flag === '-b' || flag === '--batch-size' || flag === '-ub' || flag === '--ubatch-size') {
      const val = inlineVal ?? (i + 1 < tokens.length ? tokens[i + 1] : undefined)
      if (val === '2048') {
        changed = true
        if (inlineVal === undefined && i + 1 < tokens.length) i++
        continue
      }
    }
    kept.push(tok)
  }

  return {
    cleaned: kept.length > 0 ? kept.join(' ') : undefined,
    changed,
  }
}

export function savedEngine(): EngineConfig {
  const cfg = saved<EngineConfig>('engine', {})
  try {
    if (localStorage.getItem(MOE_CACHE_FIT_MIGRATION_KEY) === '1') return cfg
    const { cleaned, changed } = stripStaleMoeCacheFitArgs(cfg.extraArgs)
    const next: EngineConfig = changed ? { ...cfg, extraArgs: cleaned } : cfg
    if (changed) {
      localStorage.setItem('engine', JSON.stringify(next))
    }
    localStorage.setItem(MOE_CACHE_FIT_MIGRATION_KEY, '1')
    return next
  } catch {
    return cfg
  }
}

export function windowButton(action: 'close' | 'toggleMaximize' | 'minimize') {
  if (native) void getCurrentWindow()[action]()
}

export function sortChats(list: Chat[]): Chat[] {
  return [...list].sort((a, b) => {
    const pinDiff = Number(Boolean(b.pinned)) - Number(Boolean(a.pinned))
    if (pinDiff !== 0) return pinDiff
    return (b.updatedAt || 0) - (a.updatedAt || 0)
  })
}

export function safeFileSlug(title: string): string {
  const cleaned = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48)
  return cleaned || 'conversation'
}

export function formatChatMarkdown(chat: Chat): string {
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
      if (m.after !== undefined && m.after !== null) {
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

export function downloadText(filename: string, content: string, mime: string) {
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

export function parseComposerTrigger(text: string, cursor: number): TriggerState | null {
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

export function extractMentionedFiles(text: string): string[] {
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

export function estimateTokens(text: string): number {
  if (!text) return 0
  return Math.max(1, Math.ceil(text.length / 4))
}

export function computeContextBudget(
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


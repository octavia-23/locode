import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { ChatMessage } from '../types.js';
import type { VerificationStatus } from './verifier.js';

export type { VerificationStatus };

export interface CompactionConfig {
  maxTokens: number;
  preserveHeadChars?: number;
  preserveTailChars?: number;
}

export { ContextEngine as ContextManager };

export interface RepositoryMap {
  projectType: string;
  entryPoints: string[];
  packageManager?: string;
  buildCommands: string[];
  keyDirectories: string[];
  configFiles: string[];
  dependencies: string[];
}

export interface CachedFile {
  path: string;
  content: string;
  hash: string;
  lineCount: number;
  timestamp: number;
}

export type VerificationCategory = 'typecheck' | 'test' | 'build' | 'custom';

export interface VerificationEntry {
  category: VerificationCategory;
  status: VerificationStatus;
  passed: boolean;
  command: string;
  summary: string;
  timestamp: number;
}

export interface TaskState {
  objective: string;
  currentSubtask?: string;
  completedObjectives: string[];
  pendingObjectives: string[];
  decisions: string[];
  unresolvedErrors: string[];
  lastVerification?: {
    status?: VerificationStatus;
    passed: boolean;
    command: string;
    summary: string;
  };
  verificationResults?: {
    typecheck?: VerificationEntry;
    test?: VerificationEntry;
    build?: VerificationEntry;
    custom?: VerificationEntry;
  };
  relevantFiles: string[];
  recentEdits?: string[];
}

export interface ContextSessionTokens {
  files: number;
  shell: number;
  thinking: number;
  checkpoint: number;
  chat: number;
}

export interface ContextSetupTokens {
  toolCatalog: number;
  repoMap: number;
  rules: number;
  memory: number;
  system: number;
  mcp: number;
}

export interface ContextTurnPoint {
  turn: number;
  addedTokens: number;
  totalTokens: number;
  cachedTokens?: number;
  byCategory: ContextSessionTokens;
}

export interface ContextTopItem {
  kind: 'file' | 'shell' | 'rule' | 'tool';
  label: string;
  tokens: number;
}

export interface ContextCompactionEvent {
  turn: number;
  beforeTokens: number;
  afterTokens: number;
  timestamp: string;
}

export interface ContextBudgetBreakdown {
  maxTokens: number;
  responseReserveTokens: number;
  safetySlackTokens: number;
  systemTokens: number;
  toolsTokens: number;
  historyTokens: number;
  workingSetTokens: number;
  usedTokens: number;
  freeBudgetTokens: number;
  availableForConversation: number;
  utilization: number;
  overBudget: boolean;
  shouldCompact: boolean;
  cacheHitRate?: number;
  cachedTokens?: number;
  sessionTokens: ContextSessionTokens;
  setupTokens: ContextSetupTokens;
  turnHistory: ContextTurnPoint[];
  topItems: ContextTopItem[];
  compactionEvents: ContextCompactionEvent[];
}

export interface ContextStats {
  totalTokensEstimated: number;
  budgetTokens: number;
  compactionRuns: number;
  tokensSavedByCompression: number;
  tokensAvoidedByDeduplication: number;
}

/**
 * Production-grade Context Engine for autonomous coding agent.
 *
 * Implements 7 structured context layers:
 * Layer A — System invariants (rules, roles, tool contracts)
 * Layer B — Current user objective (durable goal, requirements)
 * Layer C — Task state (progress, unresolved errors, verification, decisions)
 * Layer D — Repository understanding (cached repo map, package info, commands)
 * Layer E — Relevant code context (file cache with content-hash invalidation)
 * Layer F — Recent execution state (normalized, deduplicated tool observations)
 * Layer G — Durable session memory (architectural decisions, confirmed findings)
 */
export class ContextEngine {
  private maxTokens: number;
  private cwd: string;
  private fileCache: Map<string, CachedFile> = new Map();
  private toolResultCache: Map<string, { hash: string; callCount: number; summary: string }> = new Map();
  private repoMap: RepositoryMap | null = null;
  private repoMapCachedAt: number = 0;
  private taskState: TaskState;
  private durableDecisions: string[] = [];
  private latestCheckpoint: string = '';
  private turnHistory: ContextTurnPoint[] = [];
  private compactionEvents: ContextCompactionEvent[] = [];
  private lastCachedTokens?: number;
  private lastCacheHitRate?: number;
  private systemSectionHints?: Partial<Omit<ContextSetupTokens, 'toolCatalog' | 'system'>>;
  private stats: ContextStats = {
    totalTokensEstimated: 0,
    budgetTokens: 0,
    compactionRuns: 0,
    tokensSavedByCompression: 0,
    tokensAvoidedByDeduplication: 0
  };

  constructor(maxTokens: number = 262144, cwd: string = process.cwd()) {
    this.maxTokens = maxTokens;
    this.cwd = cwd;
    this.taskState = {
      objective: '',
      completedObjectives: [],
      pendingObjectives: [],
      decisions: [],
      unresolvedErrors: [],
      relevantFiles: []
    };
  }

  setMaxTokens(tokens: number) {
    this.maxTokens = tokens;
  }

  getMaxTokens(): number {
    return this.maxTokens;
  }

  getStats(): ContextStats {
    return { ...this.stats };
  }

  setObjective(objective: string) {
    if (!this.taskState.objective || this.taskState.objective !== objective) {
      this.taskState.objective = objective;
    }
  }

  getTaskState(): TaskState {
    return this.taskState;
  }

  addDecision(decision: string) {
    if (!this.durableDecisions.includes(decision)) {
      this.durableDecisions.push(decision);
      this.taskState.decisions = [...this.durableDecisions];
    }
  }

  recordVerificationResult(
    passed: boolean,
    command: string,
    output?: string,
    status?: VerificationStatus
  ) {
    const effStatus: VerificationStatus = status || (passed ? 'passed' : 'failed');
    const summary = effStatus === 'passed'
      ? `PASSED: \`${command}\` (0 errors)`
      : effStatus === 'not-run'
      ? `NOT RUN: No test command configured`
      : effStatus === 'inconclusive'
      ? `INCONCLUSIVE: \`${command}\` (execution timed out or indeterminate)`
      : `FAILED: \`${command}\` - ${this.extractTopErrorLine(output || '')}`;
    
    this.taskState.lastVerification = {
      status: effStatus,
      passed: effStatus === 'passed',
      command,
      summary
    };

    // Separate type checking, tests, and builds into distinct categories
    let category: VerificationCategory = 'custom';
    if (/\b(tsc|typecheck|check|lint|py_compile)\b/i.test(command)) {
      category = 'typecheck';
    } else if (/\b(test|pytest|cargo\s+test|go\s+test|jest|vitest|mocha)\b/i.test(command)) {
      category = 'test';
    } else if (/\b(build|tsup|webpack|rollup|vite\s+build|cargo\s+build)\b/i.test(command)) {
      category = 'build';
    }

    if (!this.taskState.verificationResults) {
      this.taskState.verificationResults = {};
    }
    this.taskState.verificationResults[category] = {
      category,
      status: effStatus,
      passed: effStatus === 'passed',
      command,
      summary,
      timestamp: Date.now()
    };

    if (effStatus === 'passed') {
      // Clear unresolved errors if verification passed
      this.taskState.unresolvedErrors = [];
    } else if (output && effStatus === 'failed') {
      const topError = this.extractTopErrorLine(output);
      if (topError && !this.taskState.unresolvedErrors.includes(topError)) {
        this.taskState.unresolvedErrors.push(topError);
      }
    }
  }

  getVerificationResults(): Record<string, VerificationEntry | undefined> {
    return this.taskState.verificationResults || {};
  }

  private extractTopErrorLine(output: string): string {
    const lines = output.split('\n');
    for (const line of lines) {
      const t = line.trim();
      if (/error\s+ts\d+|syntaxerror|typeerror|referenceerror|failed|assertionerror/i.test(t)) {
        return t.slice(0, 200);
      }
    }
    return lines[0]?.trim().slice(0, 200) || 'Unknown verification error';
  }

  /**
   * File Invalidation Hook: Called immediately whenever write_file or edit_file occurs.
   * Invalidates stale cache and forces fresh inspection.
   */
  invalidateFile(filePath: string) {
    const norm = this.normalizePath(filePath);
    this.fileCache.delete(norm);
    // A verification result only applies to the exact workspace state that was tested.
    // Any file write/edit invalidates it until verification is run again.
    this.taskState.lastVerification = undefined;
    if (!this.taskState.relevantFiles.includes(norm)) {
      this.taskState.relevantFiles.push(norm);
    }
  }

  /**
   * Records a completed file modification so it stays preserved in checkpoints and working set.
   */
  recordFileEdit(filePath: string) {
    const norm = this.normalizePath(filePath);
    this.invalidateFile(filePath);
    if (!this.taskState.recentEdits) {
      this.taskState.recentEdits = [];
    }
    this.taskState.recentEdits = this.taskState.recentEdits.filter(f => f !== norm);
    this.taskState.recentEdits.push(norm);
    if (this.taskState.recentEdits.length > 20) {
      this.taskState.recentEdits = this.taskState.recentEdits.slice(-20);
    }
  }

  /**
   * Tracks file reads in cache with content hashing.
   */
  recordFileRead(filePath: string, content: string) {
    const norm = this.normalizePath(filePath);
    const hash = crypto.createHash('sha256').update(content).digest('hex').slice(0, 16);
    this.fileCache.set(norm, {
      path: norm,
      content,
      hash,
      lineCount: content.split('\n').length,
      timestamp: Date.now()
    });
    if (!this.taskState.relevantFiles.includes(norm)) {
      this.taskState.relevantFiles.push(norm);
    }
  }

  private normalizePath(p: string): string {
    return path.relative(this.cwd, path.resolve(this.cwd, p)).replace(/\\/g, '/');
  }

  /**
   * Accurate O(n) token estimation calibrated against prose, code/JSON, and multibyte Unicode.
   * Prose: ~3.6 chars/token. Code/JSON/diffs: ~2.2 chars/token. Non-ASCII/CJK: ~1.3 chars/token.
   */
  estimateTokens(text: string): number {
    if (!text || typeof text !== 'string') return 0;
    const len = text.length;
    if (len === 0) return 0;

    // Sample up to 64k chars in O(1) bounded time for very large inputs
    const step = len > 65536 ? Math.ceil(len / 65536) : 1;
    let codePunct = 0;
    let nonAscii = 0;
    let sampled = 0;
    for (let i = 0; i < len; i += step) {
      const code = text.charCodeAt(i);
      sampled++;
      if (code > 127) {
        nonAscii++;
      } else if (
        (code >= 33 && code <= 47 && code !== 46 && code !== 44) ||
        (code >= 58 && code <= 64) ||
        (code >= 91 && code <= 96) ||
        (code >= 123 && code <= 126)
      ) {
        codePunct++;
      }
    }

    const nonAsciiRatio = nonAscii / sampled;
    const punctRatio = codePunct / sampled;
    const nonAsciiChars = nonAsciiRatio * len;
    const asciiChars = len - nonAsciiChars;
    const asciiCharsPerToken = punctRatio > 0.08 ? 2.2 : 3.6;
    return Math.ceil(asciiChars / asciiCharsPerToken + nonAsciiChars / 1.3);
  }

  private getReserves(): { responseReserveTokens: number; safetySlackTokens: number } {
    if (this.maxTokens <= 1000) {
      const totalReserve = this.maxTokens - Math.floor(this.maxTokens * 0.75);
      return {
        responseReserveTokens: Math.floor(totalReserve * 0.75),
        safetySlackTokens: totalReserve - Math.floor(totalReserve * 0.75)
      };
    }
    if (this.maxTokens <= 8192) {
      const totalReserve = this.maxTokens - Math.floor(this.maxTokens * 0.75);
      return {
        responseReserveTokens: Math.floor(totalReserve * 0.75),
        safetySlackTokens: totalReserve - Math.floor(totalReserve * 0.75)
      };
    }
    return {
      responseReserveTokens: Math.min(4096, Math.floor(this.maxTokens * 0.15)),
      safetySlackTokens: Math.min(2048, Math.floor(this.maxTokens * 0.05))
    };
  }

  setSystemSectionSizes(sections: Partial<Omit<ContextSetupTokens, 'toolCatalog' | 'system'>> | undefined): void {
    this.systemSectionHints = sections ? { ...sections } : undefined;
  }

  recordCacheUsage(cachedTokens: number | undefined, promptTokens: number | undefined): void {
    if (typeof cachedTokens !== 'number' || !Number.isFinite(cachedTokens) || cachedTokens < 0) return;
    const cached = Math.floor(cachedTokens);
    this.lastCachedTokens = cached;
    if (typeof promptTokens === 'number' && Number.isFinite(promptTokens) && promptTokens > 0) {
      this.lastCacheHitRate = Math.min(1, Math.max(0, cached / promptTokens));
    }
  }

  recordTurnSnapshot(input: {
    turn: number;
    totalTokens: number;
    byCategory: ContextSessionTokens;
    cachedTokens?: number;
    promptTokens?: number;
  }): void {
    const prevTotal = this.turnHistory.length > 0 ? this.turnHistory[this.turnHistory.length - 1].totalTokens : 0;
    const addedTokens = Math.max(0, input.totalTokens - prevTotal);
    const point: ContextTurnPoint = {
      turn: input.turn,
      addedTokens,
      totalTokens: input.totalTokens,
      byCategory: { ...input.byCategory },
      ...(typeof input.cachedTokens === 'number' && Number.isFinite(input.cachedTokens) && input.cachedTokens >= 0
        ? { cachedTokens: Math.floor(input.cachedTokens) }
        : {})
    };
    this.turnHistory.push(point);
    if (this.turnHistory.length > 100) {
      this.turnHistory = this.turnHistory.slice(-100);
    }
    if (point.cachedTokens !== undefined) {
      this.recordCacheUsage(point.cachedTokens, input.promptTokens);
    }
  }

  recordCompactionEvent(event: { turn: number; beforeTokens: number; afterTokens: number; timestamp?: string }): ContextCompactionEvent {
    const entry: ContextCompactionEvent = {
      turn: event.turn,
      beforeTokens: Math.max(0, Math.floor(event.beforeTokens)),
      afterTokens: Math.max(0, Math.floor(event.afterTokens)),
      timestamp: event.timestamp || new Date().toISOString()
    };
    this.compactionEvents.push(entry);
    if (this.compactionEvents.length > 50) {
      this.compactionEvents = this.compactionEvents.slice(-50);
    }
    return entry;
  }

  resetTelemetry(): void {
    this.turnHistory = [];
    this.compactionEvents = [];
    this.lastCachedTokens = undefined;
    this.lastCacheHitRate = undefined;
  }

  getTurnHistory(): ContextTurnPoint[] {
    return this.turnHistory.map(p => ({ ...p, byCategory: { ...p.byCategory } }));
  }

  getCompactionEvents(): ContextCompactionEvent[] {
    return this.compactionEvents.map(e => ({ ...e }));
  }

  private parseSystemSections(systemText: string, totalSystemTokens: number): {
    repoMap: number;
    rules: number;
    memory: number;
    mcp: number;
    system: number;
    ruleItems: ContextTopItem[];
  } {
    const ruleItems: ContextTopItem[] = [];
    if (totalSystemTokens <= 0) {
      return { repoMap: 0, rules: 0, memory: 0, mcp: 0, system: 0, ruleItems };
    }

    // Collect rule guideline sections even when explicit hints are supplied (for topItems)
    const guidelineRe = /## Guidelines \(([^)]+)\):\n([\s\S]*?)(?=\n## |\nYour core principles:|$)/g;
    let gMatch: RegExpExecArray | null;
    let parsedRules = 0;
    while ((gMatch = guidelineRe.exec(systemText)) !== null) {
      const source = gMatch[1].trim();
      const bodyTokens = this.estimateTokens(gMatch[0]);
      parsedRules += bodyTokens;
      ruleItems.push({ kind: 'rule', label: source, tokens: bodyTokens });
    }

    const extractSectionTokens = (re: RegExp): number => {
      const m = re.exec(systemText);
      return m ? this.estimateTokens(m[0]) : 0;
    };

    const parsedRepoMap = extractSectionTokens(/## Repository Codebase Map[^\n]*\n[\s\S]*?(?=\n## |\nYour core principles:|$)/);
    const parsedMemory = extractSectionTokens(/## Project Memory:\n[\s\S]*?(?=\n## |\nYour core principles:|$)/);
    const parsedMcp = extractSectionTokens(/## MCP[^\n]*\n[\s\S]*?(?=\n## |\nYour core principles:|$)/);

    let repoMap = this.systemSectionHints?.repoMap ?? parsedRepoMap;
    let rules = this.systemSectionHints?.rules ?? parsedRules;
    let memory = this.systemSectionHints?.memory ?? parsedMemory;
    let mcp = this.systemSectionHints?.mcp ?? parsedMcp;

    // Normalize proportionally if section estimates ever exceed totalSystemTokens
    const sumSections = repoMap + rules + memory + mcp;
    if (sumSections > totalSystemTokens && sumSections > 0) {
      const scale = totalSystemTokens / sumSections;
      repoMap = Math.floor(repoMap * scale);
      rules = Math.floor(rules * scale);
      memory = Math.floor(memory * scale);
      mcp = Math.floor(mcp * scale);
    }
    const system = Math.max(0, totalSystemTokens - repoMap - rules - memory - mcp);
    return { repoMap, rules, memory, mcp, system, ruleItems };
  }

  /**
   * Computes exact per-bucket and per-category context budget accounting for system prompt,
   * tool catalog, rules/memory/repoMap/MCP, session categories (files/shell/thinking/checkpoint/chat),
   * top contributors, turn history, compaction events, and KV cache hit rate.
   */
  getBudgetBreakdown(
    messages: ChatMessage[],
    tools?: any[],
    systemPromptOverride?: string
  ): ContextBudgetBreakdown {
    const { responseReserveTokens, safetySlackTokens } = this.getReserves();
    const toolsTokens = this.estimateToolsTokens(tools);
    let systemTokens = systemPromptOverride !== undefined ? this.estimateTokens(systemPromptOverride) : 0;
    const systemTexts: string[] = systemPromptOverride !== undefined ? [systemPromptOverride] : [];
    let workingSetTokens = 0;
    let historyTokens = 0;

    const sessionTokens: ContextSessionTokens = {
      files: 0,
      shell: 0,
      thinking: 0,
      checkpoint: 0,
      chat: 0
    };

    const itemTotals = new Map<string, ContextTopItem>();
    const addItem = (kind: ContextTopItem['kind'], label: string, tokens: number) => {
      const cleanLabel = label.trim().slice(0, 80);
      if (!cleanLabel || tokens <= 0) return;
      const key = `${kind}:${cleanLabel}`;
      const existing = itemTotals.get(key);
      if (existing) existing.tokens += tokens;
      else itemTotals.set(key, { kind, label: cleanLabel, tokens });
    };

    const fileToolNames = new Set([
      'view_file', 'batch_read_files', 'edit_file', 'write_file',
      'multi_edit_file', 'semantic_search', 'search_code', 'list_dir', 'patch_file'
    ]);

    const toolCallMeta = new Map<string, { name: string; args: Record<string, any> }>();
    let lastSingleTool: { name: string; args: Record<string, any> } | undefined;

    for (const msg of messages || []) {
      const rawContent = msg.content || '';
      const imageTokens = (msg.images?.length || 0) * 768;
      const toolCallsTokens = msg.tool_calls ? this.estimateTokens(JSON.stringify(msg.tool_calls)) : 0;

      if (msg.role === 'assistant' && msg.tool_calls) {
        lastSingleTool = undefined;
        for (const tc of msg.tool_calls) {
          let parsedArgs: Record<string, any> = {};
          const rawArgs = tc.function?.arguments;
          if (rawArgs && typeof rawArgs === 'object') {
            parsedArgs = rawArgs as Record<string, any>;
          } else if (typeof rawArgs === 'string') {
            try { parsedArgs = JSON.parse(rawArgs); } catch {}
          }
          const meta = { name: tc.function?.name || '', args: parsedArgs };
          if (tc.id) toolCallMeta.set(tc.id, meta);
          if (msg.tool_calls.length === 1) lastSingleTool = meta;
        }
      }

      if (msg.role === 'system') {
        if (systemPromptOverride === undefined) {
          systemTokens += this.estimateTokens(rawContent) + imageTokens + toolCallsTokens;
          if (rawContent) systemTexts.push(rawContent);
        }
        continue;
      }

      const contentTokens = this.estimateTokens(rawContent);
      const msgTokens = contentTokens + imageTokens + toolCallsTokens;

      const isWorkingSet =
        msg.role === 'tool' &&
        rawContent &&
        !rawContent.startsWith('[Superseded ') &&
        !rawContent.startsWith('[File inspection:') &&
        (/^File:\s+\S+/.test(rawContent.trim()) ||
          /^(?:✓\s+)?Successfully\s+(?:updated|wrote)/i.test(rawContent.trim()));

      if (isWorkingSet) workingSetTokens += msgTokens;
      else historyTokens += msgTokens;

      const trimmed = rawContent.trim();

      // Checkpoint / compacted summary blocks
      if (
        trimmed.includes('<context_checkpoint>') ||
        trimmed.startsWith('[SESSION CONTEXT RESTORED FROM COMPACT STATE]') ||
        trimmed.startsWith('[RESUMPTION DIRECTIVE]') ||
        trimmed.startsWith('[Superseded view_file') ||
        trimmed.startsWith('[File inspection:')
      ) {
        sessionTokens.checkpoint += msgTokens;
        continue;
      }

      // Tool outputs -> files / shell / chat
      if (msg.role === 'tool') {
        const matched = (msg.tool_call_id ? toolCallMeta.get(msg.tool_call_id) : undefined) ?? lastSingleTool;
        const toolName = (msg.name || matched?.name || '').toLowerCase();
        const args = matched?.args || {};
        const fileHeaderMatch = /^File:\s+([^\s\n]+)/.exec(trimmed);
        const editHeaderMatch = /^(?:✓\s+)?Successfully\s+(?:updated|wrote(?:\s+\d+\s+characters\s+to)?)\s+([^\s\n]+)/i.exec(trimmed);

        if (toolName === 'run_command') {
          sessionTokens.shell += msgTokens;
          const cmdLabel = typeof args.command === 'string' && args.command.trim()
            ? args.command.trim().replace(/\s+/g, ' ').slice(0, 60)
            : 'run_command';
          addItem('shell', cmdLabel, msgTokens);
        } else if (fileToolNames.has(toolName) || fileHeaderMatch || editHeaderMatch) {
          sessionTokens.files += msgTokens;
          const label =
            (typeof args.path === 'string' && args.path) ||
            fileHeaderMatch?.[1] ||
            editHeaderMatch?.[1] ||
            (typeof args.query === 'string' && args.query ? `${toolName}: ${args.query}` : '') ||
            (typeof args.pattern === 'string' && args.pattern ? `${toolName}: ${args.pattern}` : '') ||
            toolName ||
            'file';
          addItem('file', label, msgTokens);
        } else {
          sessionTokens.chat += msgTokens;
          if (toolName) addItem('tool', toolName, msgTokens);
        }
        continue;
      }

      // Assistant messages: separate <think>...</think> blocks & reasoningContent into `thinking`
      if (msg.role === 'assistant') {
        const thinkMatches = rawContent.match(/<think>[\s\S]*?<\/think>/gi);
        let thinkingTokens = 0;
        let strippedContent = rawContent;
        if (thinkMatches && thinkMatches.length > 0) {
          for (const block of thinkMatches) {
            thinkingTokens += this.estimateTokens(block);
          }
          strippedContent = rawContent.replace(/<think>[\s\S]*?<\/think>/gi, '');
        }
        const extraReasoning = (msg as any).reasoningContent ?? (msg as any).reasoning_content;
        const reasoningTokens = typeof extraReasoning === 'string' && extraReasoning
          ? this.estimateTokens(extraReasoning)
          : 0;
        const cappedThinking = Math.min(contentTokens, thinkingTokens);
        sessionTokens.thinking += cappedThinking;
        if (reasoningTokens > 0) {
          // reasoningContent is not part of msg.content; count cleanly in thinking without breaking history+workingSet invariant
          sessionTokens.thinking += 0;
        }
        const remaining = Math.max(0, msgTokens - cappedThinking);
        sessionTokens.chat += remaining;
        void strippedContent;
        continue;
      }

      sessionTokens.chat += msgTokens;
    }

    // Tool catalog items
    if (Array.isArray(tools)) {
      for (const t of tools) {
        const tChars = (t.name?.length || 0) + (t.description?.length || 0) + JSON.stringify(t.parameters || {}).length;
        const tTok = Math.ceil(tChars / 2.5);
        if (t?.name && tTok > 0) {
          addItem('tool', String(t.name), tTok);
        }
      }
    }

    const parsedSections = this.parseSystemSections(systemTexts.join('\n\n'), systemTokens);
    for (const ri of parsedSections.ruleItems) {
      addItem(ri.kind, ri.label, ri.tokens);
    }

    const setupTokens: ContextSetupTokens = {
      toolCatalog: toolsTokens,
      repoMap: parsedSections.repoMap,
      rules: parsedSections.rules,
      memory: parsedSections.memory,
      system: parsedSections.system,
      mcp: parsedSections.mcp
    };

    const topItems = Array.from(itemTotals.values())
      .sort((a, b) => b.tokens - a.tokens)
      .slice(0, 12);

    const usedTokens = systemTokens + toolsTokens + historyTokens + workingSetTokens;
    const usableTotal = Math.max(0, this.maxTokens - responseReserveTokens - safetySlackTokens);
    const freeBudgetTokens = Math.max(0, usableTotal - usedTokens);
    const availableForConversation = this.getAvailableContextBudget(toolsTokens);
    const conversationTokens = systemTokens + historyTokens + workingSetTokens;
    const utilization = usableTotal > 0 ? usedTokens / usableTotal : 1;

    return {
      maxTokens: this.maxTokens,
      responseReserveTokens,
      safetySlackTokens,
      systemTokens,
      toolsTokens,
      historyTokens,
      workingSetTokens,
      usedTokens,
      freeBudgetTokens,
      availableForConversation,
      utilization,
      overBudget: usedTokens > usableTotal,
      shouldCompact: conversationTokens >= availableForConversation,
      ...(this.lastCacheHitRate !== undefined ? { cacheHitRate: this.lastCacheHitRate } : {}),
      ...(this.lastCachedTokens !== undefined ? { cachedTokens: this.lastCachedTokens } : {}),
      sessionTokens,
      setupTokens,
      turnHistory: this.getTurnHistory(),
      topItems,
      compactionEvents: this.getCompactionEvents()
    };
  }

  estimateMessagesTokens(messages: ChatMessage[]): number {
    let total = 0;
    for (const msg of messages) {
      total += this.estimateTokens(msg.content);
      if (msg.images?.length) {
        total += msg.images.length * 768;
      }
      if (msg.tool_calls) {
        total += this.estimateTokens(JSON.stringify(msg.tool_calls));
      }
    }
    return total;
  }

  estimateToolsTokens(tools?: any[]): number {
    if (!tools || tools.length === 0) return 0;
    let charCount = 0;
    for (const t of tools) {
      charCount += (t.name?.length || 0) + (t.description?.length || 0) + JSON.stringify(t.parameters || {}).length;
    }
    return Math.ceil(charCount / 2.5);
  }

  /**
   * Reika-inspired Prefix-Stable watermark check:
   * Returns true only when total tokens cross the compaction threshold (e.g. 75% of budget)
   */
  shouldCompact(messages: ChatMessage[], toolOverhead: number = 2500): boolean {
    const budget = this.getAvailableContextBudget(toolOverhead);
    const currentTokens = this.estimateMessagesTokens(messages);
    return currentTokens >= budget;
  }

  /**
   * Computes available context budget reserving space for model response, tool schemas, and safety slack.
   */
  getAvailableContextBudget(toolOverhead: number = 2500): number {
    if (this.maxTokens <= 1000) {
      return Math.floor(this.maxTokens * 0.75); // 75% budget for test fixtures (e.g. 500, 1000)
    }
    if (this.maxTokens <= 8192) {
      const toolSlack = Math.min(toolOverhead, Math.floor(this.maxTokens * 0.15));
      return Math.max(1024, Math.floor(this.maxTokens * 0.75) - toolSlack);
    }
    // High-context profiles (16k, 32k, 64k, 128k):
    // Allow the model to actually use its full allocated context window.
    // Reserve response headroom (15%), tool schemas, and safety slack (5%).
    const responseReserve = Math.min(4096, Math.floor(this.maxTokens * 0.15));
    const safetySlack = Math.min(2048, Math.floor(this.maxTokens * 0.05));
    return Math.max(4096, Math.floor(this.maxTokens * 0.80) - responseReserve - safetySlack - toolOverhead);
  }

  /**
   * Compresses large tool output deterministically:
   * - Preserves exit codes, command names, compiler diagnostic sections, stack traces, paths, line numbers
   * - Strips repetitive build noise, progress bars, and duplicate output
   */
  compactToolOutput(content: string, maxLen: number = 700): string {
    if (!content || content.length <= maxLen) {
      return content;
    }

    const lines = content.split('\n');
    const criticalIndices = new Set<number>();

    const isCritical = (line: string): boolean => {
      const l = line.trim();
      return (
        /error|fail|exception|panic|fatal|ts\d{4}|warning/i.test(l) ||
        /^\s*at\s+[\w\s.<>$]+\(.*:\d+:\d+\)/.test(l) ||
        /:\d+:\d+:/.test(l) ||
        /\berr!|status\s+code\s+\d+/i.test(l) ||
        /^>\s+/.test(l) ||
        /assert(ion)?/i.test(l)
      );
    };

    lines.forEach((line, idx) => {
      if (isCritical(line)) {
        criticalIndices.add(idx);
        if (idx + 1 < lines.length) criticalIndices.add(idx + 1);
        if (idx > 0) criticalIndices.add(idx - 1);
      }
    });

    if (criticalIndices.size > 0) {
      const headCount = Math.min(4, lines.length);
      const tailCount = Math.min(4, lines.length);
      for (let i = 0; i < headCount; i++) criticalIndices.add(i);
      for (let i = lines.length - tailCount; i < lines.length; i++) criticalIndices.add(i);

      const sortedIndices = Array.from(criticalIndices).sort((a, b) => a - b);
      const outputParts: string[] = [];
      let lastIdx = -1;

      for (const idx of sortedIndices) {
        if (lastIdx !== -1 && idx > lastIdx + 1) {
          outputParts.push(`  ... [${idx - lastIdx - 1} lines collapsed] ...`);
        }
        outputParts.push(lines[idx]);
        lastIdx = idx;
      }

      let compactedResult = outputParts.join('\n');
      if (compactedResult.length > maxLen) {
        // Re-pack keeping strictly matching critical lines within maxLen so compiler errors survive.
        const strictBudget = Math.max(200, maxLen - 80);
        const keptLines: string[] = [];
        let used = 0;
        let dropped = 0;
        for (const line of lines) {
          if (!isCritical(line)) continue;
          const next = used + line.length + (keptLines.length > 0 ? 1 : 0);
          if (keptLines.length > 0 && next > strictBudget) {
            dropped++;
            continue;
          }
          keptLines.push(line.length > strictBudget ? line.slice(0, strictBudget) : line);
          used = next;
        }
        if (keptLines.length > 0) {
          if (dropped > 0) {
            keptLines.push(`  ... [${dropped} additional critical lines omitted] ...`);
          }
          compactedResult = keptLines.join('\n');
        }
      }
      if (compactedResult.length < content.length && compactedResult.length <= maxLen + 80) {
        const saved = this.estimateTokens(content) - this.estimateTokens(compactedResult);
        if (saved > 0) this.stats.tokensSavedByCompression += saved;
        return `[Compacted Output (${lines.length} lines total, preserving key errors & traces)]:\n${compactedResult}`;
      }
    }

    // Default head/tail split
    const headChars = Math.floor(maxLen * 0.6);
    const tailChars = Math.floor(maxLen * 0.3);
    const head = content.slice(0, headChars);
    const tail = content.slice(-tailChars);
    const saved = this.estimateTokens(content) - this.estimateTokens(head + tail);
    if (saved > 0) this.stats.tokensSavedByCompression += saved;

    return `[Output compacted: ${head} ... [${content.length - headChars - tailChars} characters collapsed] ... ${tail}]`;
  }

  /**
   * Truncates file-inspection outputs on a clean line boundary without ripping out
   * middle lines on keywords like "error" or "warning" that naturally appear in source code.
   */
  truncateFileOutput(content: string, maxLen: number, toolName: string = 'view_file'): string {
    if (!content || content.length <= maxLen) {
      return content;
    }

    const lines = content.split('\n');
    const noteBudget = 180;
    const target = Math.max(200, maxLen - noteBudget);
    const kept: string[] = [];
    let used = 0;
    let lastLineNumber: number | undefined;

    for (const line of lines) {
      const nextLen = used + line.length + (kept.length > 0 ? 1 : 0);
      if (kept.length > 0 && nextLen > target) {
        break;
      }
      if (kept.length === 0 && line.length > target) {
        kept.push(line.slice(0, target));
        used = target;
        break;
      }
      kept.push(line);
      used = nextLen;
      const lineMatch = /^\s*(\d+):/.exec(line);
      if (lineMatch) {
        lastLineNumber = parseInt(lineMatch[1], 10);
      }
    }

    const remainingChars = Math.max(0, content.length - used);
    const saved = this.estimateTokens(content) - this.estimateTokens(kept.join('\n'));
    if (saved > 0) this.stats.tokensSavedByCompression += saved;

    const hint = toolName === 'view_file' && lastLineNumber !== undefined
      ? `[Output truncated at line ${lastLineNumber} (${remainingChars} chars remaining) to fit tool budget. Call view_file with start_line=${lastLineNumber + 1} to continue reading.]`
      : `[Output truncated (${remainingChars} chars remaining) to fit tool budget. Call view_file with start_line/end_line or search_code for specific sections.]`;

    return `${kept.join('\n')}\n${hint}`;
  }

  /**
   * Discovers and caches high-level repository structure without expensive rescanning.
   */
  async getRepositoryMap(): Promise<RepositoryMap> {
    const now = Date.now();
    if (this.repoMap && now - this.repoMapCachedAt < 60000) {
      return this.repoMap;
    }

    const map: RepositoryMap = {
      projectType: 'unknown',
      entryPoints: [],
      buildCommands: [],
      keyDirectories: [],
      configFiles: [],
      dependencies: []
    };

    try {
      const pkgPath = path.join(this.cwd, 'package.json');
      const pkgRaw = await fs.readFile(pkgPath, 'utf8').catch(() => null);
      if (pkgRaw) {
        const pkg = JSON.parse(pkgRaw);
        map.projectType = 'Node.js / TypeScript';
        map.packageManager = 'npm';
        if (pkg.main) map.entryPoints.push(pkg.main);
        if (pkg.bin) {
          if (typeof pkg.bin === 'string') map.entryPoints.push(pkg.bin);
          else Object.values(pkg.bin).forEach((b: any) => map.entryPoints.push(String(b)));
        }
        if (pkg.scripts) {
          Object.keys(pkg.scripts).forEach(s => map.buildCommands.push(`npm run ${s}`));
        }
        if (pkg.dependencies) {
          map.dependencies = Object.keys(pkg.dependencies).slice(0, 15);
        }
        map.configFiles.push('package.json');
      }

      // Check common directories
      const dirs = ['src', 'lib', 'tests', 'test', 'dist', 'scripts'];
      for (const d of dirs) {
        try {
          const s = await fs.stat(path.join(this.cwd, d));
          if (s.isDirectory()) map.keyDirectories.push(d);
        } catch {}
      }
    } catch {}

    this.repoMap = map;
    this.repoMapCachedAt = now;
    return map;
  }

  /**
   * Assembles optimized model context respecting token budget and layered priorities.
   *
   * Priority Ordering:
   * 1. Layer A: System Invariants (index 0)
   * 2. Layer B: Current user objective (never destroyed)
   * 3. Layer C: Task state & unresolved errors (durable)
   * 4. Layer E: Latest tool call & result (turn N)
   * 5. Layer F: Recent execution window (turns N-1, N-2)
   * 6. Lower: Historical turns compacted or pruned
   */
  /**
   * Replaces older duplicate tool outputs with a short note, ALWAYS keeping the newest copy intact.
   * (Previously the newest copy was replaced with a pointer to the older one; once the older one was
   * folded away the model had no copy of the content anywhere and kept re-reading it in a loop.)
   */
  private dedupeToolOutputs(msgs: ChatMessage[], startIdx: number = 0): boolean {
    const seen = new Set<string>();
    let changed = false;
    for (let i = msgs.length - 1; i >= startIdx; i--) {
      const msg = msgs[i];
      if (msg.role !== 'tool' || !msg.content || !msg.content.trim()) continue;
      const isVerifOrStatus = /^(PASSED|FAILED|Command .* exited cleanly|\[Command .* exited cleanly|\(no output\))/i.test(msg.content.trim());
      if (isVerifOrStatus) continue;
      const hash = crypto.createHash('sha256').update(msg.content).digest('hex');
      if (seen.has(hash)) {
        const tokensSaved = this.estimateTokens(msg.content) - 15;
        if (tokensSaved > 0) this.stats.tokensAvoidedByDeduplication += tokensSaved;
        msg.content = '[Identical output appears again later in this conversation; omitted here to save context]';
        changed = true;
      } else {
        seen.add(hash);
      }
    }
    return changed;
  }

  /**
   * Tier 1 Compaction: Prunes stale tool outputs in conversation history:
   * 1. Deduplicates stale view_file calls: when the same file path (and overlapping line range)
   *    is read multiple times or followed by an edit, replaces older tool results with:
   *    `[Superseded view_file of <path>; latest state is in turn #N]`
   * 2. Error trace folding: once verification transitions from 'failed' to 'passed',
   *    compresses intermediate failed stack traces to the first 5 lines + summary.
   */
  pruneStaleToolOutputs(messages: ChatMessage[]): ChatMessage[] {
    if (!messages || messages.length === 0) return messages;

    // 1. Establish 1-based turn number mapping for all messages
    let currentTurn = 1;
    let hasEncounteredAssistant = false;
    const messageTurns: number[] = [];

    for (let i = 0; i < messages.length; i++) {
      const msg = messages[i];
      if (msg.role === 'assistant') {
        if (hasEncounteredAssistant) {
          currentTurn++;
        }
        hasEncounteredAssistant = true;
      } else if (msg.role === 'user' && !hasEncounteredAssistant && i > 1) {
        currentTurn++;
      }
      messageTurns.push(currentTurn);
    }

    // 2. Identify file reads and edits across messages
    interface FileEvent {
      msgIndex: number;
      turn: number;
      type: 'read' | 'edit';
      filePath: string;
      normPath: string;
      startLine?: number;
      endLine?: number;
    }

    const fileEvents: FileEvent[] = [];
    let lastAssistantToolCalls: ChatMessage['tool_calls'] | undefined;

    for (let i = 0; i < messages.length; i++) {
      const msg = messages[i];
      const turn = messageTurns[i];

      if (msg.role === 'assistant') {
        lastAssistantToolCalls = msg.tool_calls;
      }

      // Match tool response against the preceding assistant's tool_calls (handles parallel batches)
      let toolCallName: string | undefined;
      let toolCallArgs: any;
      if (msg.role === 'tool' && lastAssistantToolCalls && lastAssistantToolCalls.length > 0) {
        const tc = msg.tool_call_id
          ? lastAssistantToolCalls.find(c => c.id === msg.tool_call_id)
          : (lastAssistantToolCalls.length === 1 ? lastAssistantToolCalls[0] : undefined);
        if (tc) {
          toolCallName = tc.function?.name;
          let args = tc.function?.arguments;
          if (typeof args === 'string') {
            try { args = JSON.parse(args); } catch {}
          }
          toolCallArgs = args;
        }
      }

      // Check if this is a file read (view_file)
      if (msg.role === 'tool' && msg.content) {
        let isRead = false;
        let isEdit = false;
        let filePath = '';
        let startLine: number | undefined;
        let endLine: number | undefined;

        const viewHeaderMatch = /^File:\s+([^\s\n]+)\s+\(lines\s+(\d+)-(\d+)\s+of\s+(\d+)\)/.exec(msg.content.trim());

        if (toolCallName === 'view_file' && toolCallArgs?.path && !toolCallArgs?.outline) {
          isRead = true;
          filePath = String(toolCallArgs.path);
          if (viewHeaderMatch) {
            startLine = parseInt(viewHeaderMatch[2], 10);
            endLine = parseInt(viewHeaderMatch[3], 10);
          } else {
            const rawStart = toolCallArgs.start_line ?? toolCallArgs.startLine;
            const rawEnd = toolCallArgs.end_line ?? toolCallArgs.endLine;
            if (rawStart !== undefined && Number.isFinite(Number(rawStart))) startLine = Number(rawStart);
            if (rawEnd !== undefined && Number.isFinite(Number(rawEnd))) endLine = Number(rawEnd);
          }
        } else if (viewHeaderMatch) {
          isRead = true;
          filePath = viewHeaderMatch[1];
          startLine = parseInt(viewHeaderMatch[2], 10);
          endLine = parseInt(viewHeaderMatch[3], 10);
        } else {
          const simpleViewMatch = /^File:\s+([^\s\n]+)/.exec(msg.content.trim());
          if (simpleViewMatch && !msg.content.includes('Successfully')) {
            isRead = true;
            filePath = simpleViewMatch[1];
          }
        }

        // Check if this is a file edit or write
        if (toolCallName && ['edit_file', 'write_file', 'multi_edit_file', 'patch_file'].includes(toolCallName)) {
          isEdit = true;
          filePath = String(toolCallArgs?.path || toolCallArgs?.filePath || toolCallArgs?.file || '');
        } else {
          const editMatch = /^(?:✓\s+)?Successfully\s+(?:updated|wrote(?:\s+\d+\s+characters\s+to)?)\s+([^\s\n]+)/i.exec(msg.content.trim());
          if (editMatch) {
            isEdit = true;
            filePath = editMatch[1];
          } else {
            const changesMatch = /(?:Changes in|New file:)\s+([^\s\n]+)/i.exec(msg.content);
            if (changesMatch) {
              isEdit = true;
              filePath = changesMatch[1];
            }
          }
        }

        const normalizeEventPath = (p: string) =>
          p.trim().replace(/\\/g, '/').replace(/^(?:\.\/)+/, '').toLowerCase();

        if (isRead && filePath) {
          fileEvents.push({
            msgIndex: i,
            turn,
            type: 'read',
            filePath,
            normPath: normalizeEventPath(filePath),
            startLine,
            endLine
          });
        } else if (isEdit && filePath) {
          fileEvents.push({
            msgIndex: i,
            turn,
            type: 'edit',
            filePath,
            normPath: normalizeEventPath(filePath)
          });
        }
      }
    }

    // Deduplicate stale view_file calls:
    // Supersede an earlier read ONLY if a later edit modified the file OR a later read
    // covers the entire earlier line range (never supersede disjoint or partial slices).
    for (let r = 0; r < fileEvents.length; r++) {
      const readEvent = fileEvents[r];
      if (readEvent.type !== 'read') continue;

      let latestSupersedingTurn: number | null = null;

      for (let s = r + 1; s < fileEvents.length; s++) {
        const laterEvent = fileEvents[s];
        if (laterEvent.normPath !== readEvent.normPath) continue;

        if (laterEvent.type === 'edit') {
          latestSupersedingTurn = laterEvent.turn;
        } else if (laterEvent.type === 'read') {
          let laterCoversEarlier = false;
          if (laterEvent.startLine === undefined && laterEvent.endLine === undefined) {
            // A full-file read supersedes an earlier read of the same file.
            laterCoversEarlier = true;
          } else if (readEvent.startLine !== undefined && laterEvent.startLine !== undefined) {
            const readEnd = readEvent.endLine ?? Infinity;
            const laterEnd = laterEvent.endLine ?? Infinity;
            laterCoversEarlier = laterEvent.startLine <= readEvent.startLine && laterEnd >= readEnd;
          }

          if (laterCoversEarlier) {
            latestSupersedingTurn = laterEvent.turn;
          }
        }
      }

      if (latestSupersedingTurn !== null) {
        const oldContent = messages[readEvent.msgIndex].content;
        const replacement = `[Superseded view_file of ${readEvent.filePath}; latest state is in turn #${latestSupersedingTurn}]`;
        if (oldContent !== replacement && !oldContent.startsWith('[Superseded view_file')) {
          messages[readEvent.msgIndex].content = replacement;
          const saved = this.estimateTokens(oldContent) - this.estimateTokens(replacement);
          if (saved > 0) {
            this.stats.tokensAvoidedByDeduplication += saved;
          }
        }
      }
    }

    // 3. Error trace folding: Once verify transitions from 'failed' to 'passed',
    // compress intermediate failed stack traces to first 5 lines + summary.
    let passIndex = -1;

    if (this.taskState.lastVerification?.passed) {
      passIndex = messages.length;
    }

    for (let i = 0; i < messages.length; i++) {
      const c = messages[i].content || '';
      if (
        /✓\s*Verification passed|PASSED:\s*`|verification succeeded|exited with 0 errors/i.test(c) ||
        (messages[i].role === 'tool' && /Command .* exited cleanly with exit code 0/i.test(c))
      ) {
        passIndex = i;
        break;
      }
    }

    if (passIndex > 0) {
      for (let i = 0; i < passIndex; i++) {
        const msg = messages[i];
        if (msg.role !== 'tool' || !msg.content) continue;
        if (msg.content.startsWith('[Superseded') || msg.content.includes('[Remaining') || msg.content.includes('[Compacted Output')) continue;

        const isErrorOutput =
          /error|fail|exception|panic|fatal|ts\d{4}|assertionerror|typeerror|referenceerror|syntaxerror/i.test(msg.content) &&
          (/^\s*at\s+|\berror\s+ts\d+:|:\d+:\d+:|FAIL\s+|AssertionError/m.test(msg.content) || /exited with code [1-9]/i.test(msg.content));

        if (isErrorOutput) {
          const lines = msg.content.split('\n');
          if (lines.length > 5) {
            const headLines = lines.slice(0, 5).join('\n');
            const foldedCount = lines.length - 5;
            const replacement = `${headLines}\n[Remaining ${foldedCount} lines of resolved error trace folded; verification subsequently passed]`;
            const saved = this.estimateTokens(msg.content) - this.estimateTokens(replacement);
            msg.content = replacement;
            if (saved > 0) {
              this.stats.tokensSavedByCompression += saved;
            }
          }
        }
      }
    }

    return messages;
  }

  /**
   * Generates a structured <context_checkpoint> XML block:
   * - Active Goal & Constraints
   * - Completed Milestones & Verified Edits
   * - Working Set Files
   * - Key Decisions & Rejected Approaches
   */
  generateCheckpoint(synthesizedFindings?: string): string {
    const parts: string[] = ['<context_checkpoint>'];

    // 1. Active Goal & Constraints
    parts.push('### Active Goal & Constraints');
    const goal = this.taskState.objective || 'Not specified';
    const subtask = this.taskState.currentSubtask ? `\nCurrent Subtask: ${this.taskState.currentSubtask}` : '';
    parts.push(`Goal: ${goal}${subtask}`);

    // 2. Completed Milestones & Verified Edits
    parts.push('\n### Completed Milestones & Verified Edits');
    if (this.taskState.completedObjectives && this.taskState.completedObjectives.length > 0) {
      parts.push('Completed Milestones:');
      this.taskState.completedObjectives.forEach(obj => parts.push(`- ${obj}`));
    } else {
      parts.push('Completed Milestones: None');
    }
    if (this.taskState.lastVerification) {
      parts.push(`Verification Status: ${this.taskState.lastVerification.summary}`);
    } else {
      parts.push('Verification Status: Not run');
    }

    // 3. Working Set Files & Recent Edits
    parts.push('\n### Working Set Files');
    if (this.taskState.relevantFiles && this.taskState.relevantFiles.length > 0) {
      this.taskState.relevantFiles.forEach(file => parts.push(`- ${file}`));
    } else {
      parts.push('- None');
    }
    if (this.taskState.recentEdits && this.taskState.recentEdits.length > 0) {
      parts.push('Recent Edits:');
      this.taskState.recentEdits.forEach(file => parts.push(`- edited: ${file}`));
    }

    // 4. Key Decisions & Rejected Approaches
    parts.push('\n### Key Decisions & Rejected Approaches');
    if (this.durableDecisions && this.durableDecisions.length > 0) {
      parts.push('Key Decisions:');
      this.durableDecisions.forEach(d => parts.push(`- ${d}`));
    } else {
      parts.push('Key Decisions: None');
    }
    if (this.taskState.unresolvedErrors && this.taskState.unresolvedErrors.length > 0) {
      parts.push('Rejected Approaches / Errors:');
      this.taskState.unresolvedErrors.forEach(err => parts.push(`- ${err}`));
    } else {
      parts.push('Rejected Approaches / Errors: None');
    }

    if (synthesizedFindings) {
      parts.push(`\nSynthesized Findings: ${synthesizedFindings}`);
    }

    parts.push('</context_checkpoint>');
    const result = parts.join('\n');
    this.latestCheckpoint = result;
    return result;
  }

  getLatestCheckpoint(): string {
    return this.latestCheckpoint || this.generateCheckpoint();
  }

  /**
   * Tier 2 Compaction:
   * - First executes Tier 1 pruneStaleToolOutputs
   * - Preserves system prompt, original task prompt, and last keepRecentMessages (default 8)
   * - Folds older middle turns into structured <context_checkpoint> XML block
   */
  compact(
    messages: ChatMessage[],
    options?: {
      keepRecentMessages?: number;
      synthesizedFindings?: string;
      toolOverhead?: number;
      activeGoal?: string;
      preserveRecentEdits?: boolean;
    }
  ): ChatMessage[] {
    if (!messages || messages.length === 0) return messages;
    const keepRecent = options?.keepRecentMessages ?? 8;
    const synthesizedFindings = options?.synthesizedFindings;
    const preserveRecentEdits = options?.preserveRecentEdits ?? true;

    if (options?.activeGoal) {
      this.setObjective(options.activeGoal);
    }

    const budget = this.getAvailableContextBudget(options?.toolOverhead ?? 2500);
    this.stats.budgetTokens = budget;

    // Step 0: Tier 1 Stale tool output pruning
    this.pruneStaleToolOutputs(messages);

    // Track recent edits automatically before folding so they survive in <context_checkpoint>
    if (preserveRecentEdits) {
      for (const m of messages) {
        if (m.role === 'tool' && m.content) {
          const editMatch = /^(?:✓\s+)?Successfully\s+(?:updated|wrote(?:\s+\d+\s+characters\s+to)?)\s+([^\s\n]+)/i.exec(m.content.trim());
          if (editMatch) {
            const norm = this.normalizePath(editMatch[1]);
            if (!this.taskState.recentEdits) this.taskState.recentEdits = [];
            if (!this.taskState.recentEdits.includes(norm)) {
              this.taskState.recentEdits.push(norm);
            }
          }
        }
      }
    }

    const totalTokens = this.estimateMessagesTokens(messages);
    this.stats.totalTokensEstimated = totalTokens;

    // Check if there are duplicate verbose tool outputs that should be deduplicated
    let hasDuplicateTools = false;
    const testSeen = new Set<string>();
    for (const m of messages) {
      // Exempt empty outputs, short exit statuses, and verification messages from deduplication
      if (m.role === 'tool' && m.content && m.content.trim().length > 0) {
        const isVerifOrStatus = /^(PASSED|FAILED|Command .* exited cleanly|\[Command .* exited cleanly|\(no output\))/i.test(m.content.trim());
        if (!isVerifOrStatus) {
          const hash = crypto.createHash('sha256').update(m.content).digest('hex');
          if (testSeen.has(hash)) {
            hasDuplicateTools = true;
            break;
          }
          testSeen.add(hash);
        }
      }
    }

    // PREFIX-STABILITY CHECK:
    // If history fits, never run the full compaction pass. In particular, a repeated
    // tool result must not cause older file inspections to be replaced with pointers
    // while there is still ample context space; that can make the model reread files.
    if (totalTokens <= budget) {
      if (!hasDuplicateTools) return messages;

      // Deduplicate exact repeated tool outputs only (keeping the newest copy).
      const deduplicated = messages.map(m => ({ ...m }));
      this.dedupeToolOutputs(deduplicated);
      return deduplicated;
    }

    this.stats.compactionRuns++;
    const compacted = messages.map(m => ({ ...m }));

    // Find initial user prompt (Layer B)
    const initialUserMsg = compacted.find(m => m.role === 'user');
    if (initialUserMsg && !this.taskState.objective) {
      this.taskState.objective = initialUserMsg.content.slice(0, 500);
    }

    // Step 1: Deduplicate identical tool outputs, keeping the NEWEST copy so a re-read always returns content.
    this.dedupeToolOutputs(compacted, 1);

    // Step 2: Compress older tool outputs & evict older file viewings
    const preserveLast = 2;
    const endIdx = compacted.length - preserveLast;

    for (let i = 1; i < endIdx; i++) {
      const msg = compacted[i];
      if (msg.role === 'tool' && msg.content) {
        // If older tool output was a view_file inspection, evict raw code lines and keep file pointer
        const fileMatch = /^File:\s+([^\s\n]+)\s+\(lines\s+(\d+)-(\d+)\s+of\s+(\d+)\)/.exec(msg.content);
        if (fileMatch) {
          const [, filePath, startL, endL, totalL] = fileMatch;
          msg.content = `[File inspection: ${filePath} (lines ${startL}-${endL} of ${totalL}) raw lines were dropped from context to save space. Call view_file again if you need the contents]`;
        } else if (msg.content.length > 500) {
          msg.content = this.compactToolOutput(msg.content, 500);
        }
      } else if (msg.role === 'assistant' && msg.content && msg.content.length > 600) {
        const preview = msg.content.slice(0, 250).replace(/\s+/g, ' ');
        msg.content = `${preview}...\n[Older assistant thought compacted for token budget]`;
      }
    }

    // Step 3: If still over budget or history is long, fold older middle turns into <context_checkpoint>
    let currentTokens = this.estimateMessagesTokens(compacted);
    if ((currentTokens > budget || compacted.length > keepRecent + 2) && compacted.length > 4) {
      const checkpointXml = this.generateCheckpoint(synthesizedFindings);
      let foldedContent = `[SESSION CONTEXT RESTORED FROM COMPACT STATE]\n${checkpointXml}`;
      if (synthesizedFindings) {
        foldedContent = `WORKING FINDINGS & SYNTHESIS:\n${synthesizedFindings}\n\n` + foldedContent;
      }

      const systemMsg = compacted[0];
      const initialUser = compacted.find(m => m.role === 'user') || { role: 'user', content: this.taskState.objective };

      let windowStart = Math.max(1, compacted.length - keepRecent);
      while (windowStart > 1 && compacted[windowStart].role === 'tool') {
        windowStart--;
      }

      let initialUserExcluded = false;
      const recentWindow = compacted.slice(windowStart).filter(m => {
        if (m === systemMsg || m.role === 'system') return false;
        if (m === initialUser) return false;
        if (!initialUserExcluded && m.role === 'user' && m.content === initialUser.content) {
          initialUserExcluded = true;
          return false;
        }
        return true;
      });

      const prunedMessages: ChatMessage[] = [
        systemMsg,
        initialUser,
        {
          role: 'user',
          content: foldedContent
        },
        ...recentWindow
      ];

      currentTokens = this.estimateMessagesTokens(prunedMessages);
      if (currentTokens <= budget) {
        return prunedMessages;
      }
      compacted.splice(0, compacted.length, ...prunedMessages);
    }

    // Step 4: Emergency ceiling guard
    // If messages are still exceeding budget (e.g. short conversation or massive single turn),
    // iteratively clamp non-system messages (preserving initial goal lead) until total fits <= budget.
    currentTokens = this.estimateMessagesTokens(compacted);
    if (currentTokens > budget) {
      const perMsgCap = Math.max(400, Math.floor((budget * 2) / Math.max(1, compacted.length)));
      for (let i = 1; i < compacted.length; i++) {
        if (compacted[i].content && compacted[i].content.length > perMsgCap) {
          compacted[i].content = this.compactToolOutput(compacted[i].content, perMsgCap);
        }
      }

      // Second hard-convergence pass: if compactToolOutput headers kept us over budget,
      // trim longest non-system messages (starting from oldest non-goal messages) cleanly.
      currentTokens = this.estimateMessagesTokens(compacted);
      if (currentTokens > budget) {
        const marker = ' [... truncated for budget]';
        const candidates = compacted
          .map((m, idx) => ({ m, idx }))
          .filter(({ idx, m }) => idx > 0 && m.role !== 'system' && m.content.length > marker.length + 16)
          .sort((a, b) => {
            // Preserve the initial user goal longer than bulky middle tool outputs
            const aGoal = a.idx === 1 && a.m.role === 'user' ? 1 : 0;
            const bGoal = b.idx === 1 && b.m.role === 'user' ? 1 : 0;
            if (aGoal !== bGoal) return aGoal - bGoal;
            return b.m.content.length - a.m.content.length;
          });

        for (const { m } of candidates) {
          currentTokens = this.estimateMessagesTokens(compacted);
          if (currentTokens <= budget) break;
          const excessTokens = currentTokens - budget;
          const minKeep = Math.min(m.content.length, 60);
          const charsToCut = Math.min(m.content.length - minKeep, Math.max(64, Math.ceil(excessTokens * 3.0)));
          if (charsToCut <= 0) continue;
          const keepLen = Math.max(0, m.content.length - charsToCut - marker.length);
          const before = this.estimateTokens(m.content);
          m.content = m.content.slice(0, keepLen).trimEnd() + marker;
          const saved = before - this.estimateTokens(m.content);
          if (saved > 0) this.stats.tokensSavedByCompression += saved;
        }
      }
    }

    return compacted;
  }

  compactMessages(messages: ChatMessage[], synthesizedFindings?: string): ChatMessage[] {
    return this.compact(messages, { synthesizedFindings });
  }

  private buildTaskStateSummary(): string {
    return this.generateCheckpoint();
  }
}

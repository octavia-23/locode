import path from 'node:path';
import type { AgentContext, ChatMessage, ToolDefinition } from '../types.js';

// These are the aliases assigned by the desktop model catalog. Avoid guessing
// capacity from an arbitrary filename or an external server's model name.
const smallModels = new Set(['lfm', 'spark', 'qwen35-4b', 'gemma4-e4b']);

export type AgentTaskMode =
  | 'ask'
  | 'plan'
  | 'build'
  | 'debug'
  | 'review'
  | 'refactor'
  | 'test'
  | 'research';

export const AGENT_TASK_MODES: readonly AgentTaskMode[] = [
  'ask',
  'plan',
  'build',
  'debug',
  'review',
  'refactor',
  'test',
  'research',
] as const;

export const MODE_TOOL_ALLOWLIST: Record<AgentTaskMode, readonly string[]> = {
  ask: ['view_file', 'list_dir', 'search_code'],
  plan: ['view_file', 'list_dir', 'search_code'],
  review: ['view_file', 'list_dir', 'search_code', 'run_command'],
  research: ['view_file', 'list_dir', 'search_code', 'search_web', 'fetch_web'],
  build: ['view_file', 'list_dir', 'search_code', 'edit_file', 'write_file', 'run_command'],
  debug: ['view_file', 'list_dir', 'search_code', 'edit_file', 'write_file', 'run_command'],
  refactor: ['view_file', 'list_dir', 'search_code', 'edit_file', 'write_file', 'run_command'],
  test: ['view_file', 'list_dir', 'search_code', 'edit_file', 'write_file', 'run_command'],
};

const MUTATING_TOOLS = new Set(['edit_file', 'write_file', 'multi_edit_file', 'patch_file']);

export function compactModel(context: Pick<AgentContext, 'provider' | 'model' | 'apiBase' | 'fastLocal'>): boolean {
  return context.provider === 'llamacpp' && !context.apiBase && (context.fastLocal === true || smallModels.has(context.model));
}

/**
 * Classifies a user request into the most specific Locode task mode so small local models
 * receive only the minimal relevant tool subset and mode-specific guidance.
 */
export function inferTaskMode(request: string): AgentTaskMode {
  const text = (request || '').trim();
  if (!text) return 'build';

  // Explicit leading mode hints like "/plan ..." or "plan: ..."
  const explicit = /^(?:\/|mode:\s*)(ask|plan|build|debug|review|refactor|test|research)\b/i.exec(text);
  if (explicit) {
    return explicit[1].toLowerCase() as AgentTaskMode;
  }

  const wantsWebResearch = /\b(search the web|look up|latest (?:version|release|docs?)|documentation online|current events?|weather|news|web search|compare .* libraries|fetch url|https?:\/\/)\b/i.test(text);
  const wantsPlan = /\b(make a plan|write a plan|create a plan|propose a plan|plan out|plan the|step[- ]by[- ]step plan|design doc|roadmap|just plan)\b/i.test(text);
  const forbidsEdit = /\b(without editing|do not edit|don't edit|no edits?)\b/i.test(text);
  const wantsReview = /\b(review|code review|audit|critique|find bugs?|look for (?:issues|bugs)|spot issues?|check for vulnerabilities|security audit|pr review|inspect diff)\b/i.test(text);
  const wantsRefactor = /\b(refactor|clean up|restructure|reorganize|extract (?:function|helper|module|component)|simplify|modularize|rename .* across|deduplicate)\b/i.test(text);
  const wantsTest = /\b(run|write|add|fix|update|create|verify)\s+(?:the\s+|all\s+)?(?:unit\s+|integration\s+|e2e\s+)?tests?\b|\b(pytest|vitest|jest|mocha|typecheck|tsc --noemit|test suite)\b/i.test(text);
  const wantsDebug = /\b(debug|diagnose|troubleshoot|trace|stack ?trace|crash|exception|error\s+ts\d+|typeerror|syntaxerror|referenceerror|failing|broken|bug|why is .* failing|fix)\b/i.test(text);
  const wantsBuild = /\b(add|build|create|implement|edit|modify|update|change|write|setup|set up|remove|delete|replace|install|wire|integrate|style|redesign)\b/i.test(text);
  const wantsAsk = /\b(explain|what does|what is|how does|how do|where is|tell me|summarize|describe|list|show me|walk me through|understand)\b/i.test(text) || text.endsWith('?');

  if (wantsPlan) return 'plan';
  if (/\blook for (?:issues|bugs)\b/i.test(text) && !/\b(?:and|then)\s+(?:fix|edit|change|implement)\b/i.test(text)) return 'review';
  if (forbidsEdit) {
    if (wantsReview) return 'review';
    if (wantsWebResearch) return 'research';
    if (wantsAsk) return 'ask';
    return 'plan';
  }
  if (wantsWebResearch && !wantsBuild) return 'research';
  if (wantsReview && !wantsDebug && !wantsBuild) return 'review';
  if (wantsRefactor) return 'refactor';
  if (wantsTest && !wantsBuild) return 'test';
  if (wantsDebug) return 'debug';
  if (wantsBuild) return 'build';
  if (wantsAsk) return 'ask';
  return 'build';
}

const shortDescriptions: Record<string, string> = {
  view_file: 'Use first when a filename is known. Read a project-relative file or line range.',
  edit_file: 'Replace exact target_content (without line numbers) with replacement_content.',
  search_code: 'Locate code by pattern when the file is unknown.',
  list_dir: 'List files in a directory.',
  write_file: 'Create or overwrite a file.',
  run_command: 'Run a shell command in the workspace.',
  search_web: 'Search the live web.',
  fetch_web: 'Fetch content from a URL.',
  delegate_task: 'Delegate an isolated subtask.',
};

export function explicitlyDisablesTools(request: string): boolean {
  return /\b(?:(?:do not|don't|never)\s+(?:use|call|invoke)(?:\s+any)?\s+tools?|without\s+(?:using|calling|invoking)(?:\s+any)?\s+tools?|no tool calls?)\b/i.test(request);
}

export function requestTools(
  context: AgentContext,
  tools: ToolDefinition[],
  web: boolean,
  request: string,
  mode?: AgentTaskMode
): ToolDefinition[] {
  if (explicitlyDisablesTools(request)) return [];
  const selected = selectTools(tools, compactModel(context), web, request, mode);
  const allowed = context.demoFile ? selected.filter(t => ['view_file', 'edit_file'].includes(t.name)) : selected;
  if (!context.fastLocal) return allowed;
  return allowed.map(tool => {
    if (!Object.hasOwn(shortDescriptions, tool.name)) return tool;
    const properties = Object.fromEntries(Object.entries(tool.parameters.properties).map(([key, prop]) =>
      [key, key === 'path' ? prop : { ...prop, description: '' }]));
    return { ...tool, description: shortDescriptions[tool.name], parameters: { ...tool.parameters, properties } };
  });
}

export function selectTools(
  tools: ToolDefinition[],
  compact: boolean,
  web: boolean,
  request: string,
  mode?: AgentTaskMode
): ToolDefinition[] {
  const delegate = /\b(delegate|sub[ -]?agents?|parallel agents?)\b/i.test(request || '');
  const webFiltered = tools.filter(({ name }) => !(!web && (name === 'fetch_web' || name === 'search_web')));

  if (!compact) {
    if (!mode) return webFiltered;
    // When an explicit read-only mode is requested even for larger models, restrict mutating tools.
    if (mode === 'ask' || mode === 'plan') {
      return webFiltered.filter(({ name }) => !MUTATING_TOOLS.has(name) && name !== 'run_command');
    }
    if (mode === 'review' || mode === 'research') {
      return webFiltered.filter(({ name }) => !MUTATING_TOOLS.has(name));
    }
    return webFiltered;
  }

  const effectiveMode = mode ?? inferTaskMode(request);
  const allowedSet = new Set<string>(MODE_TOOL_ALLOWLIST[effectiveMode]);

  return webFiltered.filter(({ name }) => {
    if (name === 'delegate_task') return delegate;
    if (name === 'multi_edit_file' || name === 'batch_read_files') return false;
    return allowedSet.has(name);
  });
}

// ============================================================================
// Small-model runtime guard helpers: duplicate-read, repetition, invented-path
// ============================================================================

export interface ToolCallRecord {
  name: string;
  args: Record<string, unknown>;
  result?: string;
  isError?: boolean;
}

export interface DuplicateReadDetection {
  isDuplicate: boolean;
  count: number;
  lastReadIndex?: number;
  reason?: string;
  suggestion?: string;
}

export interface RepetitionDetection {
  detected: boolean;
  period: number;
  repetitions: number;
  signature: string;
  summary: string;
}

export interface InventedPathDetection {
  suspicious: boolean;
  reason?: string;
  suggestions: string[];
}

export interface SmallModelCallInspection {
  action: 'allow' | 'warn' | 'block';
  duplicateRead: DuplicateReadDetection;
  repetition: RepetitionDetection;
  inventedPath: InventedPathDetection;
  message?: string;
}

export function normalizeGuardPath(filePath: string, cwd?: string): string {
  const raw = (filePath || '').trim().replace(/^['"`]|['"`]$/g, '');
  if (!raw) return '';
  let normalized = raw;
  if (cwd && path.isAbsolute(raw)) {
    const rel = path.relative(cwd, raw);
    if (!rel.startsWith('..') && !path.isAbsolute(rel)) {
      normalized = rel;
    }
  }
  normalized = normalized.replace(/\\/g, '/').replace(/^(?:\.\/)+/, '').replace(/\/+$/, '');
  return process.platform === 'win32' ? normalized.toLowerCase() : normalized;
}

function parseLineBound(value: unknown): number | undefined {
  if (typeof value === 'number' && Number.isFinite(value)) return Math.floor(value);
  if (typeof value === 'string' && /^\d+$/.test(value.trim())) return parseInt(value.trim(), 10);
  return undefined;
}

function readRangeFromArgs(args: Record<string, unknown>): { start?: number; end?: number } {
  const start = parseLineBound(args.start_line ?? args.startLine);
  const end = parseLineBound(args.end_line ?? args.endLine);
  return { start, end };
}

function canonicalizeValue(value: unknown, depth = 0): unknown {
  if (depth > 6 || value === null || value === undefined) return value;
  if (typeof value === 'string') return value.trim().replace(/\r\n/g, '\n');
  if (typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.map(v => canonicalizeValue(v, depth + 1));
  const sorted: Record<string, unknown> = {};
  for (const key of Object.keys(value as Record<string, unknown>).sort()) {
    const v = (value as Record<string, unknown>)[key];
    if (v !== undefined) sorted[key] = canonicalizeValue(v, depth + 1);
  }
  return sorted;
}

export function toolCallSignature(name: string, args: Record<string, unknown>): string {
  const normName = (name || '').trim().toLowerCase();
  return `${normName}:${JSON.stringify(canonicalizeValue(args || {}))}`;
}

/**
 * Detects duplicate or subsumed `view_file` reads since the last edit to the same file.
 * An intervening successful edit/write invalidates prior reads so verifying an edit is allowed.
 */
export function detectDuplicateRead(
  history: ToolCallRecord[],
  candidateTool: string,
  candidateArgs: Record<string, unknown>,
  cwd?: string
): DuplicateReadDetection {
  if (candidateTool !== 'view_file') {
    return { isDuplicate: false, count: 0 };
  }
  const targetPath = normalizeGuardPath(String(candidateArgs?.path ?? ''), cwd);
  if (!targetPath) {
    return { isDuplicate: false, count: 0 };
  }

  const candRange = readRangeFromArgs(candidateArgs);
  const candIsFull = candRange.start === undefined && candRange.end === undefined;
  let count = 0;
  let lastReadIndex: number | undefined;

  // Walk backwards until an edit/write invalidated this file
  for (let i = history.length - 1; i >= 0; i--) {
    const rec = history[i];
    const recPath = normalizeGuardPath(String(rec.args?.path ?? rec.args?.filePath ?? ''), cwd);
    if (recPath !== targetPath) continue;

    if (MUTATING_TOOLS.has(rec.name) && !rec.isError) {
      break;
    }

    if (rec.name === 'view_file' && !rec.isError) {
      const prevRange = readRangeFromArgs(rec.args);
      const prevIsFull = prevRange.start === undefined && prevRange.end === undefined;

      const covered =
        (prevIsFull && candIsFull) ||
        (prevIsFull && !candIsFull) ||
        (!prevIsFull && !candIsFull &&
          prevRange.start !== undefined && candRange.start !== undefined &&
          prevRange.start <= candRange.start &&
          (prevRange.end ?? Infinity) >= (candRange.end ?? Infinity));

      if (covered) {
        count++;
        if (lastReadIndex === undefined) lastReadIndex = i;
      }
    }
  }

  if (count === 0) return { isDuplicate: false, count: 0 };

  return {
    isDuplicate: true,
    count,
    lastReadIndex,
    reason: `Already read ${String(candidateArgs.path)} (${count}x) with no intervening edit.`,
    suggestion: 'Use the content already in context, read a different line range, or proceed to editing/answering.'
  };
}

/**
 * Detects repeating periodic tool-call loops (period 1, 2, or 3) using canonical signatures.
 */
export function detectRepetitionLoop(
  history: ToolCallRecord[],
  candidateTool?: string,
  candidateArgs?: Record<string, unknown>,
  maxWindow: number = 18
): RepetitionDetection {
  const sigs = history.slice(-maxWindow).map(h => toolCallSignature(h.name, h.args));
  if (candidateTool) {
    sigs.push(toolCallSignature(candidateTool, candidateArgs || {}));
  }

  const len = sigs.length;
  const lastSig = len > 0 ? sigs[len - 1] : '';

  // Period 1: identical call 3+ times in a row (or 2+ times when checking a candidate)
  if (len >= 3 && sigs[len - 1] === sigs[len - 2] && sigs[len - 2] === sigs[len - 3]) {
    let reps = 3;
    while (len - reps - 1 >= 0 && sigs[len - reps - 1] === lastSig) reps++;
    return {
      detected: true,
      period: 1,
      repetitions: reps,
      signature: lastSig,
      summary: `Repeated identical tool call ${reps} times in a row.`
    };
  }

  // Period 2 (A-B-A-B) and Period 3 (A-B-C-A-B-C)
  for (const period of [2, 3]) {
    if (len < period * 2) continue;
    let matches = true;
    for (let k = 0; k < period; k++) {
      if (sigs[len - 1 - k] !== sigs[len - 1 - period - k]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      let reps = 2;
      while (len >= period * (reps + 1)) {
        let blockMatch = true;
        for (let k = 0; k < period; k++) {
          if (sigs[len - 1 - k] !== sigs[len - 1 - period * reps - k]) {
            blockMatch = false;
            break;
          }
        }
        if (!blockMatch) break;
        reps++;
      }
      return {
        detected: true,
        period,
        repetitions: reps,
        signature: sigs.slice(-period).join(' -> '),
        summary: `Detected period-${period} repeating tool cycle (${reps}x).`
      };
    }
  }

  return { detected: false, period: 0, repetitions: 0, signature: lastSig, summary: '' };
}

const HARD_PLACEHOLDER_PATH_PATTERNS: RegExp[] = [
  /(?:^|\/)path\/to\//i,
  /(?:^|\/)your[-_ ]?(?:file|module|project|dir|path)/i,
  /<[^>]*(?:file|path|name|dir)[^>]*>/i,
  /\[[^\]]*(?:file|path|name|dir)[^\]]*\]/i,
];

const SOFT_PLACEHOLDER_PATH_PATTERNS: RegExp[] = [
  /(?:^|\/)(?:example|placeholder|sample|dummy|my[-_ ]file)\.(?:ts|tsx|js|jsx|py|rs|go)$/i,
];

const PLACEHOLDER_PATH_PATTERNS: RegExp[] = [
  ...HARD_PLACEHOLDER_PATH_PATTERNS,
  ...SOFT_PLACEHOLDER_PATH_PATTERNS,
];

function boundedLevenshtein(a: string, b: string, maxDist = 3): number {
  if (Math.abs(a.length - b.length) > maxDist) return maxDist + 1;
  const dp: number[] = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let prev = dp[0];
    dp[0] = i;
    let rowMin = dp[0];
    for (let j = 1; j <= b.length; j++) {
      const temp = dp[j];
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[j] = Math.min(dp[j] + 1, dp[j - 1] + 1, prev + cost);
      prev = temp;
      if (dp[j] < rowMin) rowMin = dp[j];
    }
    if (rowMin > maxDist) return maxDist + 1;
  }
  return dp[b.length];
}

/**
 * Extracts real file/directory paths observed in conversation messages (user prompt, tool calls, tool outputs).
 */
export function collectKnownPaths(
  messages: ChatMessage[],
  extraPaths?: Iterable<string>,
  cwd?: string
): Set<string> {
  const known = new Set<string>();
  const add = (p: string) => {
    const norm = normalizeGuardPath(p, cwd);
    if (norm && norm.length <= 260 && !norm.includes('://')) {
      known.add(norm);
    }
  };

  if (extraPaths) {
    for (const p of extraPaths) add(p);
  }

  const pathTokenRe = /(?:^|[\s"'`(\[])(\.?\.?\/?(?:[a-zA-Z0-9_.-]+\/)*[a-zA-Z0-9_.-]+\.[a-zA-Z0-9]{1,10})(?=$|[\s"'`):,\]])/g;

  for (const msg of messages) {
    if (msg.content) {
      // Never learn "known paths" from our own guard rejections or file-not-found errors.
      const trimmed = msg.content.trim();
      if (
        trimmed.startsWith('[SMALL-MODEL GUARD') ||
        trimmed.startsWith('[EXECUTION BLOCKED') ||
        trimmed.startsWith('[PROGRESS GUARD') ||
        (msg.role === 'tool' && /^(?:×\s+)?Failed to read file\b|\bENOENT\b/i.test(trimmed))
      ) {
        continue;
      }
      let match: RegExpExecArray | null;
      pathTokenRe.lastIndex = 0;
      while ((match = pathTokenRe.exec(msg.content)) !== null) {
        add(match[1]);
      }
      // Also capture File: header paths
      const fileHeader = /^File:\s+([^\s\n]+)/.exec(trimmed);
      if (fileHeader) add(fileHeader[1]);
    }
    if (msg.tool_calls) {
      for (const tc of msg.tool_calls) {
        let args: any = tc.function?.arguments;
        if (typeof args === 'string') {
          try { args = JSON.parse(args); } catch { continue; }
        }
        if (args && typeof args === 'object') {
          if (typeof args.path === 'string' && msg.role === 'assistant') {
            // Only record assistant tool paths if they were previously seen or came from write_file
            if (tc.function?.name === 'write_file') add(args.path);
          }
        }
      }
    }
  }

  return known;
}

/**
 * Flags fabricated/placeholder or unseen file paths before calling file tools,
 * and suggests the closest known real paths from the workspace/context.
 */
export function detectInventedPath(
  candidatePath: string,
  knownPaths: Iterable<string>,
  options?: { cwd?: string; toolName?: string }
): InventedPathDetection {
  const norm = normalizeGuardPath(candidatePath, options?.cwd);
  if (!norm) {
    return { suspicious: true, reason: 'Empty path.', suggestions: [] };
  }

  const knownSet = new Set<string>();
  for (const p of knownPaths) {
    const n = normalizeGuardPath(p, options?.cwd);
    if (n) knownSet.add(n);
  }

  if (HARD_PLACEHOLDER_PATH_PATTERNS.some(re => re.test(norm))) {
    return {
      suspicious: true,
      reason: `Path "${candidatePath}" looks like a placeholder rather than a real project path.`,
      suggestions: suggestClosestPaths(norm, knownSet)
    };
  }

  if (knownSet.has(norm)) {
    return { suspicious: false, suggestions: [] };
  }

  if (SOFT_PLACEHOLDER_PATH_PATTERNS.some(re => re.test(norm))) {
    return {
      suspicious: true,
      reason: `Path "${candidatePath}" looks like a placeholder rather than a real project path.`,
      suggestions: suggestClosestPaths(norm, knownSet)
    };
  }

  // Creating a brand-new non-placeholder file is valid for write_file.
  if (options?.toolName === 'write_file') {
    return { suspicious: false, suggestions: [] };
  }

  // For read/edit tools, if we have a populated list of known paths, flag unseen paths with close matches or completely missing refs.
  if (knownSet.size > 0 && (options?.toolName === 'view_file' || options?.toolName === 'edit_file' || options?.toolName === 'multi_edit_file')) {
    const suggestions = suggestClosestPaths(norm, knownSet);
    return {
      suspicious: true,
      reason: `Path "${candidatePath}" has not been seen in workspace listings, search results, or user prompt.`,
      suggestions
    };
  }

  return { suspicious: false, suggestions: [] };
}

function suggestClosestPaths(target: string, knownSet: Set<string>): string[] {
  const targetBase = path.posix.basename(target);
  const scored: Array<{ path: string; score: number }> = [];

  for (const candidate of knownSet) {
    const candBase = path.posix.basename(candidate);
    let score = 99;
    if (candBase === targetBase) {
      score = 0;
    } else if (candidate.endsWith('/' + target) || target.endsWith('/' + candidate)) {
      score = 1;
    } else {
      const dist = boundedLevenshtein(targetBase, candBase, 3);
      if (dist <= 3) score = 2 + dist;
    }
    if (score < 99) {
      scored.push({ path: candidate, score });
    }
  }

  scored.sort((a, b) => a.score - b.score || a.path.length - b.path.length);
  return scored.slice(0, 3).map(s => s.path);
}

/**
 * Combined pre-dispatch guard check for small-model tool calls.
 */
export function inspectSmallModelToolCall(params: {
  history: ToolCallRecord[];
  toolName: string;
  args: Record<string, unknown>;
  knownPaths: Iterable<string>;
  cwd?: string;
}): SmallModelCallInspection {
  const { history, toolName, args, knownPaths, cwd } = params;
  const duplicateRead = detectDuplicateRead(history, toolName, args, cwd);
  const repetition = detectRepetitionLoop(history, toolName, args);
  const pathArg = typeof args?.path === 'string' ? args.path : '';
  const inventedPath = pathArg
    ? detectInventedPath(pathArg, knownPaths, { cwd, toolName })
    : { suspicious: false, suggestions: [] };

  let action: 'allow' | 'warn' | 'block' = 'allow';
  const notes: string[] = [];

  if (repetition.detected && repetition.repetitions >= 3) {
    action = 'block';
    notes.push(repetition.summary);
  } else if (repetition.detected) {
    action = 'warn';
    notes.push(repetition.summary);
  }

  if (duplicateRead.isDuplicate) {
    if (duplicateRead.count >= 2 && action !== 'block') {
      action = 'block';
    } else if (action === 'allow') {
      action = 'warn';
    }
    notes.push(duplicateRead.reason!);
  }

  if (inventedPath.suspicious) {
    if (PLACEHOLDER_PATH_PATTERNS.some(re => re.test(normalizeGuardPath(pathArg, cwd)))) {
      action = 'block';
    } else if (action === 'allow') {
      action = 'warn';
    }
    const hint = inventedPath.suggestions.length > 0
      ? ` Closest known: ${inventedPath.suggestions.join(', ')}.`
      : '';
    notes.push(`${inventedPath.reason}${hint}`);
  }

  return {
    action,
    duplicateRead,
    repetition,
    inventedPath,
    ...(notes.length > 0 ? { message: notes.join(' ') } : {})
  };
}

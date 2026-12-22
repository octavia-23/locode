import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {
  AGENT_TASK_MODES,
  collectKnownPaths,
  detectDuplicateRead,
  detectInventedPath,
  detectRepetitionLoop,
  inferTaskMode,
  inspectSmallModelToolCall,
  requestTools,
  selectTools,
  type ToolCallRecord,
} from '../src/agent/small-model.js';
import { buildCompactModePrompt, buildSystemPrompt, loadProjectRules } from '../src/agent/prompt.js';
import { ContextEngine } from '../src/agent/context.js';
import { RepoMapGenerator } from '../src/agent/repomap.js';
import {
  ProjectMemory,
  SessionMemory,
  deleteInstructionFile,
  loadInstructionFiles,
  saveInstructionFile,
} from '../src/agent/memory.js';
import { InvalidToolArguments, parseToolArguments, recoverToolArguments } from '../src/providers/tool-arguments.js';
import { allTools } from '../src/tools/index.js';
import { AgentLoop } from '../src/agent/loop.js';
import { TerminalRenderer } from '../src/ui/renderer.js';
import type { ChatMessage, ToolDefinition } from '../src/types.js';
import type { ILLMProvider } from '../src/providers/types.js';

// ============================================================================
// 1. Dynamic task-aware tool exposure & mode classification
// ============================================================================

test('mode classifier distinguishes all 8 execution modes cleanly', () => {
  assert.equal(inferTaskMode('explain how src/auth.ts works'), 'ask');
  assert.equal(inferTaskMode('explain how src/config.js computes timeoutMs without editing any files'), 'ask');
  assert.equal(inferTaskMode('what is the entry point?'), 'ask');
  assert.equal(inferTaskMode('make a plan for adding caching without editing'), 'plan');
  assert.equal(inferTaskMode('propose a plan for migrating storage'), 'plan');
  assert.equal(inferTaskMode('review src/auth.ts without editing'), 'review');
  assert.equal(inferTaskMode('add caching without editing'), 'plan');
  assert.equal(inferTaskMode('review src/agent/context.ts for bugs'), 'review');
  assert.equal(inferTaskMode('search the web for latest llama.cpp release notes'), 'research');
  assert.equal(inferTaskMode('refactor the parser into smaller helpers'), 'refactor');
  assert.equal(inferTaskMode('run the unit tests and report failures'), 'test');
  assert.equal(inferTaskMode('debug the TypeError crash in login.ts'), 'debug');
  assert.equal(inferTaskMode('fix'), 'debug');
  assert.equal(inferTaskMode('add a retry helper to src/http.ts'), 'build');
  assert.equal(inferTaskMode('/plan migrate database'), 'plan');
  assert.equal(inferTaskMode('mode: review check diff'), 'review');
  assert.equal(inferTaskMode(''), 'build');
});

test('mode-based tool filtering restricts small models to minimal relevant tool subsets', () => {
  const askTools = selectTools(allTools, true, true, 'explain how auth works', 'ask').map(t => t.name).sort();
  assert.deepEqual(askTools, ['list_dir', 'search_code', 'view_file']);

  const planTools = selectTools(allTools, true, true, 'plan the refactor', 'plan').map(t => t.name).sort();
  assert.deepEqual(planTools, ['list_dir', 'search_code', 'view_file']);

  const reviewTools = selectTools(allTools, true, false, 'review diff', 'review').map(t => t.name).sort();
  assert.deepEqual(reviewTools, ['list_dir', 'run_command', 'search_code', 'view_file']);
  assert.ok(!reviewTools.includes('edit_file'));
  assert.ok(!reviewTools.includes('write_file'));

  const researchNoWeb = selectTools(allTools, true, false, 'research React 19', 'research').map(t => t.name).sort();
  assert.deepEqual(researchNoWeb, ['list_dir', 'search_code', 'view_file']);

  const researchWithWeb = selectTools(allTools, true, true, 'research React 19', 'research').map(t => t.name).sort();
  assert.deepEqual(researchWithWeb, ['fetch_web', 'list_dir', 'search_code', 'search_web', 'view_file']);

  const buildTools = selectTools(allTools, true, false, 'implement feature', 'build').map(t => t.name).sort();
  assert.deepEqual(buildTools, ['edit_file', 'list_dir', 'run_command', 'search_code', 'view_file', 'write_file']);

  // Non-compact models also honor explicit read-only modes when specified
  const nonCompactAsk = selectTools(allTools, false, true, 'explain', 'ask').map(t => t.name);
  assert.ok(!nonCompactAsk.includes('edit_file'));
  assert.ok(!nonCompactAsk.includes('write_file'));
  assert.ok(!nonCompactAsk.includes('run_command'));

  // Non-compact models without explicit mode preserve backward-compatible full toolset
  assert.deepEqual(selectTools(allTools, false, true, ''), allTools);

  // Fast local mode compacts descriptions without dropping path property metadata
  const fastTools = requestTools(
    { cwd: '.', autoApprove: false, model: 'lfm', provider: 'llamacpp', ollamaHost: '', fastLocal: true },
    allTools,
    false,
    'explain how index.ts works'
  );
  assert.deepEqual(fastTools.map(t => t.name).sort(), ['list_dir', 'search_code', 'view_file']);
  assert.ok(fastTools.find(t => t.name === 'view_file')!.parameters.properties.path.description.length > 0);
});

// ============================================================================
// 2. Malformed tool-call argument recovery & safety validation
// ============================================================================

test('recoverToolArguments safely repairs control chars, trailing commas, and fenced prose', () => {
  // Trailing comma + unescaped newline inside JSON string
  const raw = 'Sure, here is the call:\n```json\n{"path":"src/a.ts","target_content":"a\nb","replacement_content":"c\nd",}\n```\nDone.';
  const res = recoverToolArguments('edit_file', raw, allTools);
  assert.equal(res.ok, true);
  assert.equal(res.recovered, true);
  assert.equal(res.args?.path, 'src/a.ts');
  assert.equal(res.args?.target_content, 'a\nb');
  assert.equal(res.args?.replacement_content, 'c\nd');
  assert.ok(res.repairs.length >= 1);

  // Trailing comma inside nested array/object
  const nestedTrailing = '{"path":"src/a.ts","start_line":1,"end_line":20,}';
  const nestedRes = recoverToolArguments('view_file', nestedTrailing, allTools);
  assert.equal(nestedRes.ok, true);
  assert.equal(nestedRes.recovered, true);
  assert.equal(nestedRes.args?.start_line, 1);
});

test('recoverToolArguments strictly rejects truncated, ambiguous, non-finite, unsafe, and coerced args', () => {
  const intTool: ToolDefinition = {
    name: 'int_tool',
    description: 'test integer validation',
    parameters: {
      type: 'object',
      properties: {
        count: { type: 'integer', description: 'count' },
        mode: { type: 'string', description: 'mode', enum: ['fast', 'safe'] },
      },
      required: ['count'],
    },
    execute: async () => ({ result: '' }),
  };
  const tools = [...allTools, intTool];

  const badInputs: Array<{ tool: string; raw: unknown; desc: string }> = [
    { tool: 'view_file', raw: '', desc: 'empty string' },
    { tool: 'view_file', raw: '   ', desc: 'whitespace only' },
    { tool: 'view_file', raw: '{"path":"a.ts"', desc: 'truncated object' },
    { tool: 'view_file', raw: '{"path":"a.ts"} {"path":"b.ts"}', desc: 'ambiguous multiple objects' },
    { tool: 'view_file', raw: '{"path":"a.ts","start_line":"1"}', desc: 'string coerced as number' },
    { tool: 'int_tool', raw: '{"count":1.5}', desc: 'float as integer' },
    { tool: 'int_tool', raw: '{"count":1,"mode":"unsafe"}', desc: 'invalid enum value' },
    { tool: 'view_file', raw: '{"path":"a.ts","__proto__":{"polluted":true}}', desc: 'prototype pollution key' },
    { tool: 'view_file', raw: '{"path":"a.ts","constructor":{"bad":1}}', desc: 'constructor key' },
    { tool: 'view_file', raw: { path: 'a.ts', start_line: Number.NaN }, desc: 'NaN number' },
    { tool: 'view_file', raw: { path: 'a.ts', start_line: Infinity }, desc: 'Infinity number' },
    { tool: 'edit_file', raw: { path: 'a.ts', target_content: 'same', replacement_content: 'same' }, desc: 'identical no-op edit' },
    { tool: 'nonexistent', raw: { path: 'a.ts' }, desc: 'unknown tool' },
    { tool: 'view_file', raw: 'x'.repeat(200_000), desc: 'huge non-JSON garbage' },
  ];

  for (const { tool, raw, desc } of badInputs) {
    assert.throws(() => parseToolArguments(tool, raw, tools), InvalidToolArguments, `Should reject ${desc}`);
    const res = recoverToolArguments(tool, raw, tools);
    assert.equal(res.ok, false, `recoverToolArguments should reject ${desc}`);
  }
});

// ============================================================================
// 3. Repetition loops, duplicate reads, and invented paths
// ============================================================================

test('duplicate-read detector flags redundant reads but permits re-reads after an edit', () => {
  const history: ToolCallRecord[] = [
    { name: 'view_file', args: { path: 'src/app.ts', start_line: 1, end_line: 100 } },
  ];

  // Exact same read -> duplicate
  assert.equal(detectDuplicateRead(history, 'view_file', { path: 'src/app.ts', start_line: 1, end_line: 100 }).isDuplicate, true);
  // Sub-range already covered -> duplicate
  assert.equal(detectDuplicateRead(history, 'view_file', { path: 'src/app.ts', start_line: 20, end_line: 40 }).isDuplicate, true);
  // Disjoint range -> allowed
  assert.equal(detectDuplicateRead(history, 'view_file', { path: 'src/app.ts', start_line: 101, end_line: 200 }).isDuplicate, false);
  // Different file -> allowed
  assert.equal(detectDuplicateRead(history, 'view_file', { path: 'src/other.ts', start_line: 1, end_line: 100 }).isDuplicate, false);

  // After an edit to src/app.ts, re-reading is allowed!
  const afterEdit: ToolCallRecord[] = [
    ...history,
    { name: 'edit_file', args: { path: 'src/app.ts', target_content: 'a', replacement_content: 'b' } },
  ];
  assert.equal(detectDuplicateRead(afterEdit, 'view_file', { path: 'src/app.ts', start_line: 1, end_line: 100 }).isDuplicate, false);
});

test('repetition loop detector catches period-1, period-2, and period-3 cycles', () => {
  const p1: ToolCallRecord[] = [
    { name: 'list_dir', args: { path: '.' } },
    { name: 'list_dir', args: { path: '.' } },
  ];
  const r1 = detectRepetitionLoop(p1, 'list_dir', { path: '.' });
  assert.equal(r1.detected, true);
  assert.equal(r1.period, 1);
  assert.equal(r1.repetitions, 3);

  const p2: ToolCallRecord[] = [
    { name: 'view_file', args: { path: 'a.ts' } },
    { name: 'search_code', args: { pattern: 'foo' } },
    { name: 'view_file', args: { path: 'a.ts' } },
  ];
  const r2 = detectRepetitionLoop(p2, 'search_code', { pattern: 'foo' });
  assert.equal(r2.detected, true);
  assert.equal(r2.period, 2);

  const p3: ToolCallRecord[] = [
    { name: 'list_dir', args: { path: 'src' } },
    { name: 'view_file', args: { path: 'a.ts' } },
    { name: 'view_file', args: { path: 'b.ts' } },
    { name: 'list_dir', args: { path: 'src' } },
    { name: 'view_file', args: { path: 'a.ts' } },
  ];
  const r3 = detectRepetitionLoop(p3, 'view_file', { path: 'b.ts' });
  assert.equal(r3.detected, true);
  assert.equal(r3.period, 3);

  // Non-repeating calls should pass
  const clean: ToolCallRecord[] = [
    { name: 'list_dir', args: { path: 'src' } },
    { name: 'view_file', args: { path: 'src/a.ts' } },
  ];
  assert.equal(detectRepetitionLoop(clean, 'view_file', { path: 'src/b.ts' }).detected, false);
});

test('invented-path detector flags placeholders, suggests closest real paths, and allows new write_file paths', () => {
  const msgs: ChatMessage[] = [
    { role: 'user', content: 'Fix the bug in src/auth/service.ts' },
    { role: 'tool', content: 'src/auth/service.ts\nsrc/auth/types.ts\nsrc/index.ts' },
  ];
  const known = collectKnownPaths(msgs);
  assert.ok(known.has('src/auth/service.ts'));
  assert.ok(known.has('src/auth/types.ts'));

  // Exact real path
  assert.equal(detectInventedPath('src/auth/service.ts', known, { toolName: 'view_file' }).suspicious, false);

  // Placeholder paths blocked even for write_file
  for (const fake of ['path/to/file.ts', '<filename>', 'src/your-file.ts', 'example.ts']) {
    const res = detectInventedPath(fake, known, { toolName: 'write_file' });
    assert.equal(res.suspicious, true, `Should flag placeholder ${fake}`);
  }

  // Typo path suggests closest real file
  const typo = detectInventedPath('src/auth/serivce.ts', known, { toolName: 'view_file' });
  assert.equal(typo.suspicious, true);
  assert.ok(typo.suggestions.includes('src/auth/service.ts'));

  // Creating a brand-new real file via write_file is allowed
  assert.equal(detectInventedPath('src/auth/new-helper.ts', known, { toolName: 'write_file' }).suspicious, false);

  // Combined inspector blocks 3x repeated read loop and placeholder path
  const inspection = inspectSmallModelToolCall({
    history: [
      { name: 'view_file', args: { path: 'src/auth/service.ts' } },
      { name: 'view_file', args: { path: 'src/auth/service.ts' } },
    ],
    toolName: 'view_file',
    args: { path: 'src/auth/service.ts' },
    knownPaths: known,
  });
  assert.equal(inspection.action, 'block');
  assert.ok(inspection.message);

  // Guard/error messages must never poison knownPaths
  const poisoned = collectKnownPaths([
    { role: 'tool', content: '[SMALL-MODEL GUARD BLOCKED] Path "example.ts" looks like a placeholder.' },
    { role: 'tool', content: 'Failed to read file "src/missing.ts": ENOENT: no such file or directory' },
  ]);
  assert.equal(poisoned.has('example.ts'), false, 'guard rejection must not pollute knownPaths');
  assert.equal(poisoned.has('src/missing.ts'), false, 'ENOENT error must not pollute knownPaths');

  // Hard placeholders stay blocked even if echoed in knownPaths
  const hardEchoed = detectInventedPath('path/to/your-file.ts', ['path/to/your-file.ts'], { toolName: 'view_file' });
  assert.equal(hardEchoed.suspicious, true);
  // Real existing example.ts in clean knownPaths is allowed
  assert.equal(detectInventedPath('example.ts', ['example.ts'], { toolName: 'view_file' }).suspicious, false);
});

// ============================================================================
// 4. Context budget accounting, token estimation, and compaction overflow
// ============================================================================

test('ContextEngine getBudgetBreakdown accounts for system/tools/history/working-set/free accurately', () => {
  const engine = new ContextEngine(8192);
  const messages: ChatMessage[] = [
    { role: 'system', content: 'You are a concise coding assistant.' },
    { role: 'user', content: 'Inspect src/index.ts and fix the timeout.' },
    { role: 'tool', content: 'File: src/index.ts (lines 1-10 of 10)\n1: export const timeout = 100;\n' },
    { role: 'assistant', content: 'I found the timeout.' },
    { role: 'tool', content: '✓ Successfully updated src/index.ts' },
  ];

  const breakdown = engine.getBudgetBreakdown(messages, allTools);
  assert.equal(breakdown.maxTokens, 8192);
  assert.ok(breakdown.systemTokens > 0);
  assert.ok(breakdown.toolsTokens > 0);
  assert.ok(breakdown.workingSetTokens > 0);
  assert.ok(breakdown.historyTokens > 0);
  assert.equal(
    breakdown.usedTokens,
    breakdown.systemTokens + breakdown.toolsTokens + breakdown.historyTokens + breakdown.workingSetTokens
  );
  assert.equal(
    breakdown.freeBudgetTokens,
    Math.max(0, breakdown.maxTokens - breakdown.responseReserveTokens - breakdown.safetySlackTokens - breakdown.usedTokens)
  );
  assert.equal(breakdown.overBudget, false);
});

test('ContextEngine estimateTokens handles empty, code, CJK, and huge inputs fast without NaN', () => {
  const engine = new ContextEngine(8192);
  assert.equal(engine.estimateTokens(''), 0);
  const prose = 'This is a normal English sentence explaining how caching works in practice.';
  const code = 'const map = new Map<string, number>(); if (x !== null) { map.set("a", x[0] ?? 1); }';
  const cjk = 'これは日本語のテスト文字列です。'.repeat(4);
  assert.ok(engine.estimateTokens(code) > engine.estimateTokens(prose));
  assert.ok(engine.estimateTokens(cjk) > engine.estimateTokens('a'.repeat(cjk.length)));

  const huge = 'export function f(x: number) { return x + 1; }\n'.repeat(10_000);
  const start = Date.now();
  const est = engine.estimateTokens(huge);
  assert.ok(Number.isFinite(est) && est > 10_000);
  assert.ok(Date.now() - start < 500, 'Huge token estimate must complete quickly via bounded sampling');
});

test('ContextEngine compaction preserves active goal and recent edits while recovering from severe overflow', () => {
  const engine = new ContextEngine(1000);
  const goal = 'GOAL-MARKER: Fix authentication refresh race condition';
  const messages: ChatMessage[] = [
    { role: 'system', content: 'System prompt rules.' },
    { role: 'user', content: goal },
    { role: 'assistant', content: 'Checking files.\n'.repeat(40) },
    { role: 'tool', content: 'Log noise line\n'.repeat(250) },
    { role: 'assistant', content: 'Applying fix.' },
    { role: 'tool', content: '✓ Successfully updated src/auth/refresh.ts' },
    { role: 'assistant', content: 'Checking tests.\n'.repeat(40) },
    { role: 'tool', content: 'More log output\n'.repeat(250) },
  ];

  const compacted = engine.compact(messages, {
    keepRecentMessages: 4,
    activeGoal: goal,
    toolOverhead: 0,
  });
  const budget = engine.getAvailableContextBudget(0);
  const est = engine.estimateMessagesTokens(compacted);
  assert.ok(est <= budget, `Expected compacted tokens (${est}) <= budget (${budget})`);
  assert.ok(compacted.some(m => m.content.includes(goal)), 'Active goal must survive overflow compaction');
  assert.ok(engine.getTaskState().recentEdits?.includes('src/auth/refresh.ts'), 'Recent edit must be recorded');
  assert.ok(engine.getLatestCheckpoint().includes('src/auth/refresh.ts'), 'Recent edit must appear in checkpoint');
});

// ============================================================================
// 5. Project instruction files (LOCODE.md + AGENTS.md) & isolated ProjectMemory
// ============================================================================

test('instruction files load both LOCODE.md and AGENTS.md, enforce char budgets, and prevent traversal', async t => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-rules-'));
  const sub = path.join(root, 'packages', 'app');
  await fs.mkdir(sub, { recursive: true });
  t.after(() => fs.rm(root, { recursive: true, force: true }));

  await saveInstructionFile(root, 'LOCODE.md', 'Root LOCODE rule: use strict TS.');
  await saveInstructionFile(root, 'AGENTS.md', 'Root AGENTS rule: never weaken tests.');
  await saveInstructionFile(sub, 'AGENTS.md', 'App AGENTS rule: run npm test.');

  const loaded = await loadInstructionFiles(sub, { includeGlobal: false, maxDepth: 4 });
  const contents = loaded.map(f => f.content).join('\n');
  assert.ok(contents.includes('Root LOCODE rule'), 'LOCODE.md must be loaded');
  assert.ok(contents.includes('Root AGENTS rule'), 'AGENTS.md must NOT be shadowed by LOCODE.md in same dir');
  assert.ok(contents.includes('App AGENTS rule'), 'Nested AGENTS.md must be loaded');

  // Budget truncation on huge instruction file
  await saveInstructionFile(sub, 'LOCODE.md', 'Rule line.\n'.repeat(2000));
  const bounded = await loadInstructionFiles(sub, { includeGlobal: false, maxCharsPerFile: 400, maxTotalChars: 600 });
  assert.ok(bounded.some(f => f.truncated), 'Huge instruction file must be truncated');
  assert.ok(bounded.reduce((sum, f) => sum + f.content.length, 0) <= 600 + 64);

  // Path traversal rejected
  await assert.rejects(
    () => saveInstructionFile(sub, '../evil.md' as any, 'nope'),
    /Unsupported instruction file/
  );
  await assert.rejects(
    () => deleteInstructionFile(sub, '../evil.md' as any),
    /Unsupported instruction file/
  );

  // Delete helper works cleanly
  assert.equal(await deleteInstructionFile(sub, 'LOCODE.md'), true);
  assert.equal(await deleteInstructionFile(sub, 'LOCODE.md'), false);
});

test('ProjectMemory isolates data per project and supports save/delete/clear/prompt formatting', async t => {
  const storageDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-mem-store-'));
  const projA = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-proj-a-'));
  const projB = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-proj-b-'));
  t.after(async () => {
    await fs.rm(storageDir, { recursive: true, force: true });
    await fs.rm(projA, { recursive: true, force: true });
    await fs.rm(projB, { recursive: true, force: true });
  });

  const memA = new ProjectMemory(projA, { storageDir });
  const memB = new ProjectMemory(projB, { storageDir });
  assert.notEqual(memA.getProjectId(), memB.getProjectId());

  await memA.recordCommand('test', 'npm test', 'learned');
  await memA.recordCommand('build', 'npm run build', 'learned');
  await memA.addConvention('Use ESM .js extensions on relative imports', 'user');
  const note = await memA.saveEntry({ kind: 'note', key: 'db', value: 'Uses SQLite WAL mode', source: 'user' });

  await memB.recordCommand('test', 'pytest', 'learned');

  const storeA = await memA.load();
  const storeB = await memB.load();
  assert.deepEqual(storeA.commands.test, ['npm test']);
  assert.deepEqual(storeB.commands.test, ['pytest']);
  assert.equal(storeB.conventions.length, 0, 'Project B must never see Project A conventions');

  // Prompt formatting stays bounded and informative
  const promptA = await memA.formatForPrompt(300);
  assert.ok(promptA.includes('npm test'));
  assert.ok(promptA.includes('SQLite WAL mode'));

  // Delete single entry
  assert.equal(await memA.deleteEntry(note.id), true);
  assert.equal(await memA.deleteEntry('does-not-exist'), false);

  // Clear keeping user entries retains convention, removes learned commands
  await memA.clear({ keepUserEntries: true });
  const afterPartialClear = await memA.load();
  assert.equal(afterPartialClear.commands.test, undefined);
  assert.equal(afterPartialClear.conventions.length, 1);

  // Full clear empties store
  await memA.clear();
  assert.equal((await memA.load()).entries.length, 0);

  // Cross-project file tampering guard refuses mismatched projectId/cwd
  await fs.mkdir(path.dirname(memB.getMemoryFilePath()), { recursive: true });
  await fs.writeFile(memB.getMemoryFilePath(), JSON.stringify(await memA.load()), 'utf8');
  await fs.writeFile(memB.getMemoryFilePath(), JSON.stringify({
    version: 1,
    projectId: memA.getProjectId(),
    cwd: projA,
    updatedAt: new Date().toISOString(),
    commands: { test: ['LEAKED'] },
    conventions: ['LEAKED'],
    entries: [{ id: 'x', kind: 'fact', key: 'leak', value: 'LEAKED', source: 'user', createdAt: '', updatedAt: '' }],
  }), 'utf8');
  assert.equal((await memB.load()).entries.length, 0, 'Must refuse to load mismatched project memory');

  // SessionMemory rejects path traversal session IDs safely (stays inside sessionsDir)
  const sessions = new SessionMemory(projA);
  await sessions.saveSession({ sessionId: '../../escape', model: 'lfm', messages: [{ role: 'user', content: 'hi' }] });
  const outsideStat = await fs.stat(path.join(projA, 'escape.json')).catch(() => null);
  assert.equal(outsideStat, null, 'Session file must never escape sessions directory');
});

// ============================================================================
// 6. Mode-aware compact system prompts & RepoMap cache/ESM edge cases
// ============================================================================

test('compact system prompts differ cleanly by mode and stay shorter than full prompt', async t => {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-mode-prompt-'));
  t.after(() => fs.rm(cwd, { recursive: true, force: true }));
  await fs.writeFile(path.join(cwd, 'AGENTS.md'), 'Always keep changes minimal.');

  const full = await buildSystemPrompt(cwd, false, false, false);
  for (const mode of AGENT_TASK_MODES) {
    const modeLine = buildCompactModePrompt(mode);
    assert.ok(modeLine.length > 20);
    const compact = await buildSystemPrompt(cwd, false, false, true, {
      mode,
      projectMemorySummary: '## Project Memory:\n- test: npm test',
    });
    assert.ok(compact.includes('Always keep changes minimal.'));
    assert.ok(compact.includes('npm test'));
    assert.ok(compact.length < full.length, `Compact prompt for mode ${mode} must be shorter than full prompt`);
  }
  assert.match(buildCompactModePrompt('ask'), /read-only/i);
  assert.match(buildCompactModePrompt('plan'), /Do not edit files/i);
  assert.match(buildCompactModePrompt('review'), /Do not edit files/i);
  assert.match(buildCompactModePrompt('test'), /Never weaken/i);
  assert.ok((await loadProjectRules(cwd, { includeGlobal: false })).includes('Always keep changes minimal.'));
});

test('RepoMapGenerator caches by (maxFiles, maxTokens) and resolves TS ESM .js imports', async t => {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-repomap-upg-'));
  const srcDir = path.join(cwd, 'src');
  await fs.mkdir(srcDir, { recursive: true });
  t.after(() => fs.rm(cwd, { recursive: true, force: true }));

  await fs.writeFile(path.join(srcDir, 'core.ts'), 'export interface CoreState { ready: boolean; }\n', 'utf8');
  await fs.writeFile(path.join(srcDir, 'a.ts'), "import { CoreState } from './core.js';\nexport function useA(s: CoreState) { return s.ready; }\n", 'utf8');
  await fs.writeFile(path.join(srcDir, 'b.ts'), "import { CoreState } from './core.js';\nexport function useB(s: CoreState) { return s.ready; }\n", 'utf8');
  await fs.writeFile(path.join(srcDir, 'unused.ts'), 'export function lonely() { return 1; }\n', 'utf8');

  const gen = new RepoMapGenerator(cwd);
  const tiny = await gen.generateMap(1, 200);
  const larger = await gen.generateMap(10, 2000);
  assert.notEqual(tiny, larger, 'Different (maxFiles, maxTokens) must not return stale tiny cached map');
  assert.ok(larger.includes('core.ts'));
  assert.ok(larger.includes('unused.ts'));
  assert.ok(larger.indexOf('core.ts') < larger.indexOf('unused.ts'), 'ESM .js->.ts dependency edges should boost core.ts above unused.ts');
});

// ============================================================================
// 7. AgentLoop integration tests (mode filtering, guards, ProjectMemory, budget)
// ============================================================================

function makeMockProvider(handler: (messages: ChatMessage[], tools: ToolDefinition[]) => Promise<any>): ILLMProvider {
  return {
    getModel: () => 'lfm',
    setModel: () => {},
    getNumCtx: () => 8192,
    setNumCtx: () => {},
    isHealthy: async () => true,
    getAvailableModels: async () => ['lfm'],
    getCapabilities: () => ({
      supportsToolCalling: true,
      supportsStreaming: false,
      supportsStructuredOutput: false,
      supportsThinking: false,
      supportsUsageReporting: false,
      maxContextTokens: 8192,
      maxOutputTokens: 1024,
      defaultOutputTokens: 1024,
    }),
    chat: (messages, tools) => handler(messages, tools),
  };
}

test('AgentLoop wires mode filtering, ProjectMemory prompt injection, and getContextBudget()', async t => {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-loop-mode-'));
  t.after(() => fs.rm(cwd, { recursive: true, force: true }));
  await fs.writeFile(path.join(cwd, 'index.ts'), 'export const answer = 42;\n', 'utf8');

  const pm = new ProjectMemory(cwd);
  await pm.recordCommand('test', 'npm run test:unit', 'user');
  await pm.addConvention('Keep diffs minimal and typed', 'user');

  const seenTools: string[][] = [];
  const seenSystems: string[] = [];
  const provider = makeMockProvider(async (messages, tools) => {
    seenSystems.push(messages[0]?.content || '');
    seenTools.push(tools.map(tool => tool.name).sort());
    return { content: 'Done.', stopReason: 'stop' };
  });

  const agent = new AgentLoop({
    cwd,
    provider: 'llamacpp',
    model: 'lfm',
    ollamaHost: '',
    autoApprove: false,
    fileCheckpointsOnly: true,
  }, new TerminalRenderer(), provider);

  try {
    await agent.init();
    await agent.run('review index.ts for any issues');
    assert.equal(agent.getMode(), 'review');
    assert.ok(seenTools[0].includes('view_file'));
    assert.ok(!seenTools[0].includes('edit_file'), 'review mode must exclude edit_file for small models');
    assert.ok(!seenTools[0].includes('write_file'), 'review mode must exclude write_file for small models');
    assert.ok(seenSystems[0].includes('Mode: REVIEW'), 'system prompt must include active mode guidance');
    assert.ok(seenSystems[0].includes('npm run test:unit'), 'system prompt must inject ProjectMemory commands');
    assert.ok(seenSystems[0].includes('Keep diffs minimal and typed'), 'system prompt must inject ProjectMemory conventions');

    agent.setMode('ask');
    assert.equal(agent.getMode(), 'ask');
    await agent.run('can you fix index.ts?');
    assert.deepEqual(seenTools[1], ['list_dir', 'search_code', 'view_file'], 'pinned ask mode must override inferred edit intent');

    const budget = agent.getContextBudget();
    assert.equal(budget.maxTokens, 8192);
    assert.ok(budget.systemTokens > 0);
    assert.ok(budget.toolsTokens > 0);
    assert.equal(
      budget.usedTokens,
      budget.systemTokens + budget.toolsTokens + budget.historyTokens + budget.workingSetTokens
    );
  } finally {
    await agent.close();
  }
});

test('AgentLoop small-model pre-dispatch guard blocks invented placeholder paths and halts cleanly', async t => {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-loop-guard-'));
  t.after(() => fs.rm(cwd, { recursive: true, force: true }));
  await fs.writeFile(path.join(cwd, 'real.ts'), 'export const ok = true;\n', 'utf8');

  let calls = 0;
  let confirmCalled = false;
  const provider = makeMockProvider(async () => {
    calls++;
    return {
      content: '',
      tool_calls: [{
        id: `call_${calls}`,
        type: 'function',
        function: { name: 'view_file', arguments: { path: 'path/to/your-file.ts' } },
      }],
    };
  });

  const agent = new AgentLoop({
    cwd,
    provider: 'llamacpp',
    model: 'lfm',
    ollamaHost: '',
    autoApprove: false,
    fileCheckpointsOnly: true,
    confirmTool: async () => {
      confirmCalled = true;
      return false;
    },
  }, new TerminalRenderer(), provider);

  try {
    await agent.init();
    await agent.run('inspect the project');
    assert.equal(confirmCalled, false, 'blocked placeholder call must never reach approval');
    assert.equal(calls, 3, `guard must halt infinite placeholder loop on 3rd blocked call (saw ${calls} calls)`);
    assert.ok(agent.getStats().progressLoopsDetected >= 3, 'every blocked call must increment progressLoopsDetected');
  } finally {
    await agent.close();
  }
});

test('AgentLoop records successful edit_file in contextEngine recentEdits', async t => {
  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-loop-edit-'));
  t.after(() => fs.rm(cwd, { recursive: true, force: true }));
  await fs.writeFile(path.join(cwd, 'app.ts'), 'export const value = 1;\n', 'utf8');

  let step = 0;
  const provider = makeMockProvider(async () => {
    step++;
    if (step === 1) {
      return {
        content: '',
        tool_calls: [{
          id: 'edit_1',
          type: 'function',
          function: {
            name: 'edit_file',
            arguments: {
              path: 'app.ts',
              target_content: 'export const value = 1;',
              replacement_content: 'export const value = 2;',
            },
          },
        }],
      };
    }
    return { content: 'Updated app.ts.', stopReason: 'stop' };
  });

  const agent = new AgentLoop({
    cwd,
    provider: 'llamacpp',
    model: 'lfm',
    ollamaHost: '',
    autoApprove: true,
    fileCheckpointsOnly: true,
  }, new TerminalRenderer(), provider);

  try {
    await agent.init();
    await agent.run('update value in app.ts to 2');
    assert.ok(
      agent.getContextEngine().getTaskState().recentEdits?.includes('app.ts'),
      'recentEdits must record edited app.ts'
    );
  } finally {
    await agent.close();
  }
});

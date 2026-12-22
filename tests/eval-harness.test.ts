import test from 'node:test';
import assert from 'node:assert/strict';
import {
  EVAL_TASKS,
  formatEvalTable,
  parseEvalArgs,
  runEvalSuite,
  type EvalTask,
} from '../scripts/local-edit-eval.js';
import { InvalidToolArguments } from '../src/providers/tool-arguments.js';
import type { ILLMProvider } from '../src/providers/types.js';

function makeStaticProvider(steps: Array<{ content?: string; tool_calls?: any[]; throwInvalid?: boolean }>): ILLMProvider {
  let i = 0;
  return {
    getModel: () => 'eval-mock',
    setModel: () => {},
    getNumCtx: () => 8192,
    setNumCtx: () => {},
    isHealthy: async () => true,
    getAvailableModels: async () => ['eval-mock'],
    getCapabilities: () => ({
      supportsToolCalling: true,
      supportsStreaming: false,
      supportsStructuredOutput: false,
      supportsThinking: false,
      supportsUsageReporting: false,
      maxContextTokens: 8192,
      maxOutputTokens: 512,
      defaultOutputTokens: 512,
    }),
    async chat() {
      const next = steps[i++];
      if (!next) return { content: 'Done.', stopReason: 'stop' };
      if (next.throwInvalid) throw new InvalidToolArguments('Invalid arguments for edit_file.');
      return { content: next.content || '', tool_calls: next.tool_calls, stopReason: next.tool_calls ? 'tool_calls' : 'stop' };
    },
  };
}

test('parseEvalArgs handles offline, live, fast, task, json, and help flags', () => {
  assert.equal(parseEvalArgs(['--help']).help, true);
  assert.equal(parseEvalArgs(['--offline', '--fast']).mode, 'offline');
  assert.equal(parseEvalArgs(['--offline', '--fast']).fastLocal, true);
  assert.deepEqual(parseEvalArgs(['--live', 'spark', '--task', 'single-file-bugfix', '--json', 'out.json']), {
    help: false,
    mode: 'live',
    modelId: 'spark',
    fastLocal: false,
    taskId: 'single-file-bugfix',
    json: true,
    jsonPath: 'out.json',
  });
});

test('offline eval suite passes all 4 realistic tasks with accurate mode & 0 extra mutations', async () => {
  const report = await runEvalSuite({ mode: 'offline', fastLocal: true });
  assert.equal(report.results.length, EVAL_TASKS.length);
  assert.equal(report.summary.passed, EVAL_TASKS.length);
  assert.equal(report.summary.completionRate, 1);
  assert.equal(report.summary.firstAttemptRate, 1);
  assert.equal(report.summary.modeAccuracy, 1);
  assert.equal(report.summary.totalInvalidToolCalls, 0);
  assert.equal(report.summary.totalBlockedCalls, 0);
  assert.equal(report.summary.totalUnnecessaryFiles, 0);
  assert.ok(report.summary.totalPromptTokens > 0);
  assert.ok(report.summary.totalGeneratedTokens > 0);

  const table = formatEvalTable(report);
  assert.ok(table.includes('single-file-bugfix'));
  assert.ok(table.includes('multi-file-edit'));
  assert.ok(table.includes('readonly-question'));
  assert.ok(table.includes('refactor-and-test'));
  assert.ok(table.includes('4/4 passed'));
});

test('eval harness accurately detects unnecessary edits, invalid calls, and blocked loops', async () => {
  const task: EvalTask = {
    id: 'extra-edit-check',
    title: 'Detects out-of-scope edit',
    category: 'bugfix',
    prompt: 'Fix target.js only.',
    expectedMode: 'debug',
    files: {
      'target.js': 'export const x = 0;\n',
      'unrelated.js': 'export const keep = true;\n',
    },
    expectedFiles: ['target.js'],
    allowMutations: true,
    verify: (files) => ({ ok: (files['target.js'] || '').includes('x = 1') }),
    offlineSteps: [],
  };

  const report = await runEvalSuite({
    mode: 'offline',
    modelId: 'lfm',
    tasks: [task],
    providerFactory: () => makeStaticProvider([
      { throwInvalid: true },
      { tool_calls: [{ id: 'g1', type: 'function', function: { name: 'view_file', arguments: { path: 'path/to/your-file.ts' } } }] },
      { tool_calls: [{ id: 'e1', type: 'function', function: { name: 'edit_file', arguments: { path: 'target.js', target_content: 'x = 0', replacement_content: 'x = 1' } } }] },
      { tool_calls: [{ id: 'e2', type: 'function', function: { name: 'edit_file', arguments: { path: 'unrelated.js', target_content: 'keep = true', replacement_content: 'keep = false' } } }] },
      { content: 'Done.' },
    ]),
  });

  const res = report.results[0];
  assert.equal(res.passed, false, 'Out-of-scope edit must fail task');
  assert.equal(res.invalidToolCalls, 1, 'Must count invalid tool calls');
  assert.equal(res.blockedCalls, 1, 'Must count guard-blocked placeholder call');
  assert.deepEqual(res.unnecessaryFiles, ['unrelated.js'], 'Must report unrelated modified file');
});

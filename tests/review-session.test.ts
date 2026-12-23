import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { AgentLoop } from '../src/agent/loop.js';
import { TerminalRenderer } from '../src/ui/renderer.js';
import type { ILLMProvider } from '../src/providers/types.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import { ReviewSession } from '../src/agent/review.js';
import { inferTaskMode } from '../src/agent/small-model.js';
import { runCommandTool } from '../src/tools/terminal.js';
import type { AgentContext } from '../src/types.js';

test('review wording routes correctly and seen file ranges cannot be read twice', () => {
  assert.equal(inferTaskMode('can u look for issues and bugs'), 'review');
  assert.equal(inferTaskMode('fix this bug'), 'debug');
  const review = new ReviewSession(process.cwd());
  assert.equal(review.prepare('view_file', { path: 'README.md', start_line: 1, end_line: 3 }), undefined);
  review.observe('File: README.md (lines 1-3 of 80)\n   1: text\n   2: text\n   3: text', false);
  review.beginBatch();
  assert.match(review.prepare('view_file', { path: 'package.json' })!, /Assess/);
  review.recordAssessmentText('CLEAR', false);
  assert.match(review.prepare('view_file', { path: './README.md', start_line: 1, end_line: 3 })!, /already/i);
  review.beginBatch();
  const next = { path: 'README.md', start_line: 3, end_line: 4 };
  assert.equal(review.prepare('view_file', next), undefined);
  assert.equal(next.start_line, 4);
  review.observe('File: README.md (lines 4-5 of 80)\n   4: ' + 'x'.repeat(4300) + '\n   5: end', false);
  review.beginBatch();
  review.recordAssessmentText('CLEAR', false);
  assert.match(review.prepare('view_file', { path: 'README.md', start_line: 5, end_line: 5 })!, /already/i);
  assert.match(review.prepare('run_command', { command: 'Get-Content README.md' })!, /workspace inspection/);
});

test('review evidence is bounded and saved findings survive a timeout', () => {
  const review = new ReviewSession(process.cwd());
  review.observe('File: README.md (lines 1-12 of 80)\n  12: text', false);
  review.recordAssessmentText('FINDING: line 12: sample finding', false);
  review.observe('File: README.md (lines 13-14 of 80)\n  14: more text', false);
  review.recordAssessmentText('FINDING: incomplete', true);
  assert.match(review.report(), /Unassessed source ranges: 1/);
  assert.doesNotMatch(review.report(), /incomplete/);
  for (let i = 0; i < 9; i++) review.observe('data'.repeat(1000), false);
  const estimate = (msgs: {content:string}[]) => msgs.reduce((n, m) => n + m.content.length, 0);
  const messages = review.messages('project rules', { role: 'user', content: 'Review this' }, 5100, estimate);
  assert.ok(estimate(messages) <= 5100);
  assert.match(JSON.stringify(messages), /sample finding/);
  assert.match(review.report('the task reached its time limit'), /sample finding/);
});

test('Windows agent commands execute in PowerShell', { skip: process.platform !== 'win32' }, async () => {
  const output = await runCommandTool.execute(
    { command: 'Get-Content -LiteralPath package.json | Select-Object -First 1' },
    { cwd: process.cwd() } as AgentContext
  );
  assert.ok(!output.isError);
  assert.match(output.result, /\{/);
});

test('agent sends recorded review findings to the renderer after a provider timeout', async () => {
  const cwd = await mkdtemp(join(tmpdir(), 'locode-review-'));
  const renderer = new TerminalRenderer();
  const reports: string[] = [];
  renderer.printAssistantMessage = text => { reports.push(text); };
  await writeFile(join(cwd, 'sample.ts'), 'export const value = 1;\n');
  let calls = 0;
  const provider: ILLMProvider = {
    getModel: () => 'review-model',
    setModel: () => {},
    isHealthy: async () => true,
    getAvailableModels: async () => ['review-model'],
    chat: async (messages, tools, _onToken, options) => {
      if (++calls === 1) {
        assert.ok(tools?.some(tool => tool.name === 'view_file'));
        return { content: '', tool_calls: [{ function: {
          name: 'view_file', arguments: { path: 'sample.ts', start_line: 1, end_line: 1 }
        } }] };
      }
      if (calls === 2) {
        assert.deepEqual(tools, []);
        assert.equal(options?.toolChoice, 'none');
        assert.match(JSON.stringify(messages), /export const value/);
        return { content: 'FINDING: sample.ts:1: confirmed boundary behavior' };
      }
      throw new Error('Request timed out');
    }
  };
  const agent = new AgentLoop({ cwd, model: 'review-model', provider: 'llamacpp', ollamaHost: '', numCtx: 8192 }, renderer, provider);
  try {
    await agent.init();
    await agent.run('/review sample.ts');
    assert.match(reports.join('\n'), /Partial review.*timed out/);
    assert.match(reports.join('\n'), /confirmed boundary behavior/);
  } finally {
    await agent.close();
    await rm(cwd, { recursive: true, force: true });
  }
});

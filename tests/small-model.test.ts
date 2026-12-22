import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { compactModel, selectTools } from '../src/agent/small-model.js';
import { buildSystemPrompt } from '../src/agent/prompt.js';
import { allTools } from '../src/tools/index.js';
import { InvalidToolArguments, parseToolArguments } from '../src/providers/tool-arguments.js';
import { AgentLoop } from '../src/agent/loop.js';
import { TerminalRenderer } from '../src/ui/renderer.js';
import { LlamaCppRuntime } from '../src/runtime/manager.js';
import { LlamaCppTurboQuantProvider } from '../src/providers/llama-cpp.js';

test('compact profiles retain rules and respect web policy without mutating tool registry', async t => {
  const cwd = await mkdtemp(join(tmpdir(), 'locode-profile-'));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  await writeFile(join(cwd, 'AGENTS.md'), 'Use the fixture conventions.');
  const compact = await buildSystemPrompt(cwd, false, false, true);
  assert.match(compact, /Use the fixture conventions/);
  assert.match(compact, /never weaken tests/);
  assert.ok(compact.length < (await buildSystemPrompt(cwd, false, false)).length);
  for (const model of ['lfm', 'spark', 'gemma4-e4b', 'qwen35-4b']) {
    assert.equal(compactModel({ provider: 'llamacpp', model }), true);
  }
  assert.equal(compactModel({ provider: 'llamacpp', model: 'spark', apiBase: 'http://localhost' }), false);
  assert.equal(compactModel({ provider: 'openai', model: 'lfm' }), false);
  assert.equal(compactModel({ provider: 'llamacpp', model: 'locode-gguf' }), false);
  const names = selectTools(allTools, true, false, 'fix').map(t => t.name).sort();
  assert.deepEqual(names, ['edit_file', 'list_dir', 'run_command', 'search_code', 'view_file', 'write_file']);
  assert.ok(selectTools(allTools, true, true, 'delegate this').some(t => t.name === 'delegate_task'));
  assert.deepEqual(selectTools(allTools, false, true, ''), allTools);
});

test('native arguments restore multiline strings without inventing incomplete edits', () => {
  const input = { path: 'a.ts', target_content: "say(\"don't\")", replacement_content: "a\n\tb\r\n" };
  const malformed = JSON.stringify(input).replaceAll('\\n', '\n').replaceAll('\\t', '\t');
  assert.deepEqual(parseToolArguments('edit_file', '```json\n' + malformed + '\n```', allTools), input);
  for (const raw of ['{"path":', 'null', '[]', '{}', '{"path":1}', '{"file":"a"}']) {
    assert.throws(() => parseToolArguments('view_file', raw, allTools), InvalidToolArguments);
  }
  assert.throws(() => parseToolArguments('edit_file', input, []), InvalidToolArguments);
  assert.throws(() => parseToolArguments('edit_file', { ...input, replacement_content: input.target_content }, allTools), /Identical edit/);
});

test('streaming and ordinary responses validate arguments before dispatch', async t => {
  const provider = new LlamaCppTurboQuantProvider(new LlamaCppRuntime(), 'lfm', 8192);
  let raw = '{"path":"a.ts","target_content":"a","replacement_content":"b\nc"}';
  let count = 0;
  t.mock.method(globalThis, 'fetch', async (_url: string, init: RequestInit) => {
    count++;
    const message = { tool_calls: [{ function: { name: 'edit_file', arguments: raw } }] };
    if (!JSON.parse(String(init.body)).stream) return Response.json({ choices: [{ message }] });
    const event = JSON.stringify({ choices: [{ delta: message }] });
    return new Response('data: ' + event + '\n\ndata: [DONE]\n\n');
  });
  for (const onToken of [undefined, () => {}]) {
    const result = await provider.chat([], allTools, onToken);
    assert.equal(result.tool_calls?.[0].function.arguments.replacement_content, 'b\nc');
  }
  raw = '{"path":"a.ts"';
  for (const onToken of [undefined, () => {}]) {
    await assert.rejects(provider.chat([], allTools, onToken), InvalidToolArguments);
  }
  assert.equal(count, 4, 'an invalid streamed call must not trigger an implicit second request');
});

test('malformed native calls prompt exactly one correction before stopping', async t => {
  const cwd = await mkdtemp(join(tmpdir(), 'locode-retry-'));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  const provider = new LlamaCppTurboQuantProvider(new LlamaCppRuntime(), 'lfm', 8192);
  const requests: string[] = [];
  t.mock.method(provider, 'chat', async (messages: {content:string}[]) => {
    requests.push(messages.at(-1)!.content);
    throw new InvalidToolArguments('Invalid arguments for edit_file.');
  });
  const agent = new AgentLoop({
    cwd, provider: 'llamacpp', model: 'lfm', ollamaHost: '', fileCheckpointsOnly: true,
    autoApprove: false, confirmTool: async () => assert.fail('invalid calls must not reach approval')
  }, new TerminalRenderer(), provider);
  try {
    await agent.init();
    await agent.run('Inspect the project.');
    assert.equal(requests.length, 2);
    assert.match(requests[1], /No tool ran/);
  } finally {
    await agent.close();
  }
});

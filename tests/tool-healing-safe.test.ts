import test from 'node:test';
import assert from 'node:assert/strict';
import {
  InvalidToolArguments,
  parseToolArguments,
  recoverToolArguments,
  splitTopLevelJsonObjects,
} from '../src/providers/tool-arguments.js';
import { LlamaCppTurboQuantProvider } from '../src/providers/llama-cpp.js';
import { LlamaCppRuntime } from '../src/runtime/manager.js';
import { allTools } from '../src/tools/index.js';

test('splitTopLevelJsonObjects splits glued JSON objects respecting strings, escapes, and nested braces', () => {
  // Basic glued objects
  assert.deepEqual(splitTopLevelJsonObjects('{"a":1}{"b":2}'), ['{"a":1}', '{"b":2}']);

  // Whitespace-separated glued objects
  assert.deepEqual(
    splitTopLevelJsonObjects('  {"a": 1} \n\t {"b": 2}   {"c": 3}\n'),
    ['{"a": 1}', '{"b": 2}', '{"c": 3}']
  );

  // Single valid object is preserved untouched
  assert.deepEqual(splitTopLevelJsonObjects('{"a":1}'), ['{"a":1}']);

  // Nested braces, arrays, escaped quotes, literal braces inside strings, trailing escaped backslash
  const first = '{"path":"src/app.ts","target_content":"const s = \\"hello {world} }\\";","meta":{"lines":[1,{"end":2}]}}';
  const second = '{"path":"C:\\\\tmp\\\\","note":"closing \\\\"}';
  assert.deepEqual(splitTopLevelJsonObjects(first + second), [first, second]);

  // Unicode/emoji inside strings
  const emoji1 = '{"msg":"🚀 {not a brace} \\"ok\\""}';
  const emoji2 = '{"ok":true}';
  assert.deepEqual(splitTopLevelJsonObjects(emoji1 + emoji2), [emoji1, emoji2]);
});

test('splitTopLevelJsonObjects rejects truncated, malformed, non-object, extra-token, and non-finite JSON', () => {
  const rejected = [
    '',
    '   ',
    '{',
    '{"a":1',
    '{"a":1}{"b":2',
    '{"a":"unterminated}',
    '{"a":"unterminated\\"}',
    '{"a":1}{"b":"cut off',
    '{"a":1}}',
    '}{',
    '{"a":1},{"b":2}',
    '{"a":1} trailing',
    'prefix {"a":1}{"b":2}',
    '{"a":1} junk {"b":2}',
    '{"a":1}"str"',
    '[1,2][3,4]',
    'null',
    'true',
    '42',
    '{a:1}{b:2}',
    '{"a":1,}{"b":2}',
    '{"a":NaN}',
    '{"a":Infinity}',
    '{"a":-Infinity}',
    '{"a":1}{"b":NaN}',
    '{"a":1}{"b":Infinity}',
    '{"a":1e309}',
    '{{"a":1}}',
    '{"arr":[1}}',
    '{"a":"raw\nnewline"}',
  ];

  for (const input of rejected) {
    assert.equal(splitTopLevelJsonObjects(input), null, `Expected null for: ${JSON.stringify(input)}`);
  }
});

test('recoverToolArguments never auto-closes truncated JSON and preserves safety guards', () => {
  // Truncated edit_file / write_file payloads must fail closed
  const truncatedInputs = [
    '{"path":"src/a.ts","target_content":"old","replacement_content":"new',
    '{"path":"src/a.ts","content":"export const x = 1;',
    '{"path":"src/a.ts","content":"function f() { return 1; }',
    '{"path":"src/a.ts","start_line":1',
    '{"path":"src/a.ts","start_line":NaN}',
    '{"path":"src/a.ts","start_line":Infinity}',
    '{"path":"src/a.ts","start_line":-Infinity}',
  ];

  for (const raw of truncatedInputs) {
    const tool = raw.includes('target_content')
      ? 'edit_file'
      : raw.includes('content')
        ? 'write_file'
        : 'view_file';
    const res = recoverToolArguments(tool, raw, allTools);
    assert.equal(res.ok, false, `Must reject truncated/invalid ${tool} args: ${raw}`);
    assert.throws(() => parseToolArguments(tool, raw, allTools), InvalidToolArguments);
  }

  // Glued multiple JSON objects for a single tool call must be rejected explicitly
  const gluedArgs = '{"path":"a.ts"}{"path":"b.ts"}';
  const gluedRes = recoverToolArguments('view_file', gluedArgs, allTools);
  assert.equal(gluedRes.ok, false);
  assert.equal(gluedRes.reason, 'multiple_objects');

  // Prototype pollution guards (top-level and nested)
  for (const unsafe of [
    '{"path":"a.ts","__proto__":{"polluted":true}}',
    '{"path":"a.ts","constructor":{"prototype":{"polluted":true}}}',
    '{"path":"a.ts","prototype":{"x":1}}',
    '{"path":"a.ts","nested":{"__proto__":{"polluted":true}}}',
  ]) {
    const res = recoverToolArguments('view_file', unsafe, allTools);
    assert.equal(res.ok, false);
    assert.equal(res.reason, 'unsafe_key');
  }

  // Identical no-op edit_file guard
  const noopRes = recoverToolArguments(
    'edit_file',
    { path: 'a.ts', target_content: 'same', replacement_content: 'same' },
    allTools
  );
  assert.equal(noopRes.ok, false);
  assert.equal(noopRes.reason, 'identical_edit');
  assert.match(noopRes.error?.message || '', /Identical edit/);
});

test('LlamaCppTurboQuantProvider fails closed on finish_reason=length for text-promoted and native tool calls', async t => {
  const provider = new LlamaCppTurboQuantProvider(new LlamaCppRuntime({ port: 9999, autoStart: false }), 'lfm', 8192);

  type MockCase = {
    name: string;
    content?: string;
    toolCalls?: any[];
    finishReason: string;
    shouldReject: boolean;
  };

  const cases: MockCase[] = [
    {
      name: 'xml text tool call truncated at length limit',
      content: '<tool_call>{"name":"edit_file","arguments":{"path":"a.ts","target_content":"old","replacement_content":"new"}}</tool_call>',
      finishReason: 'length',
      shouldReject: true,
    },
    {
      name: 'glued JSON text tool calls truncated at length limit',
      content: '{"name":"view_file","arguments":{"path":"a.ts"}}{"name":"edit_file","arguments":{"path":"b.ts","target_content":"x","replacement_content":"y"}}',
      finishReason: 'length',
      shouldReject: true,
    },
    {
      name: 'native tool call truncated at length limit (even if JSON happens to close)',
      content: '',
      toolCalls: [{
        index: 0,
        id: 'call_trunc',
        type: 'function',
        function: { name: 'edit_file', arguments: '{"path":"a.ts","target_content":"old","replacement_content":"new"}' },
      }],
      finishReason: 'length',
      shouldReject: true,
    },
    {
      name: 'native tool call with unclosed JSON at length limit',
      content: '',
      toolCalls: [{
        index: 0,
        id: 'call_unclosed',
        type: 'function',
        function: { name: 'write_file', arguments: '{"path":"a.ts","content":"partial' },
      }],
      finishReason: 'length',
      shouldReject: true,
    },
    {
      name: 'plain text truncated at length limit returns normally without tool calls',
      content: 'Here is a partial explanation of how the parser works...',
      finishReason: 'length',
      shouldReject: false,
    },
    {
      name: 'unclosed XML tool_call tag truncated at length limit does not execute',
      content: '<tool_call>{"name":"write_file","arguments":{"path":"a.ts","content":"partial',
      finishReason: 'length',
      shouldReject: false,
    },
  ];

  let active: MockCase = cases[0];
  let fetchCalls = 0;

  t.mock.method(globalThis, 'fetch', async (_url: string, init?: RequestInit) => {
    fetchCalls++;
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    if (body.stream) {
      const delta: Record<string, unknown> = {};
      if (active.content) delta.content = active.content;
      if (active.toolCalls) delta.tool_calls = active.toolCalls;
      const chunk = JSON.stringify({ choices: [{ delta, finish_reason: active.finishReason }] });
      return new Response(`data: ${chunk}\n\ndata: [DONE]\n\n`, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      });
    }
    const message: Record<string, unknown> = { content: active.content || '' };
    if (active.toolCalls) message.tool_calls = active.toolCalls;
    return Response.json({
      choices: [{ message, finish_reason: active.finishReason }],
      usage: { prompt_tokens: 10, completion_tokens: 10, total_tokens: 20 },
    });
  });

  for (const c of cases) {
    active = c;
    for (const mode of ['stream', 'non-stream'] as const) {
      const before = fetchCalls;
      const onToken = mode === 'stream' ? () => {} : undefined;
      if (c.shouldReject) {
        await assert.rejects(
          () => provider.chat([{ role: 'user', content: 'edit file' }], allTools, onToken),
          (err: unknown) => err instanceof InvalidToolArguments && /finish_reason=length/.test(err.message),
          `Expected fail-closed rejection for ${c.name} (${mode})`
        );
      } else {
        const res = await provider.chat([{ role: 'user', content: 'explain' }], allTools, onToken);
        assert.equal(res.stopReason, 'length');
        assert.equal(res.tool_calls, undefined, `Must not promote tool calls for ${c.name} (${mode})`);
      }
      assert.equal(fetchCalls - before, 1, `No implicit fallback request for ${c.name} (${mode})`);
    }
  }
});

test('LlamaCppTurboQuantProvider splits complete glued JSON tool call payloads safely and rejects unsafe/invalid ones', async t => {
  const provider = new LlamaCppTurboQuantProvider(new LlamaCppRuntime({ port: 9999, autoStart: false }), 'lfm', 8192);
  let content = '';
  let finishReason = 'stop';

  t.mock.method(globalThis, 'fetch', async (_url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    if (body.stream) {
      const chunk = JSON.stringify({ choices: [{ delta: { content }, finish_reason: finishReason }] });
      return new Response(`data: ${chunk}\n\ndata: [DONE]\n\n`, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      });
    }
    return Response.json({
      choices: [{ message: { content }, finish_reason: finishReason }],
      usage: { prompt_tokens: 10, completion_tokens: 10, total_tokens: 20 },
    });
  });

  // Valid glued payloads with nested braces in code edit
  content =
    '{"name":"edit_file","arguments":{"path":"src/a.ts","target_content":"const x = { a: 1 };","replacement_content":"const x = { a: 2 };"}}' +
    '{"name":"view_file","arguments":{"path":"src/b.ts"}}';
  finishReason = 'stop';

  for (const onToken of [() => {}, undefined]) {
    const res = await provider.chat([{ role: 'user', content: 'update' }], allTools, onToken);
    assert.equal(res.tool_calls?.length, 2);
    assert.equal(res.tool_calls?.[0].function.name, 'edit_file');
    assert.deepEqual(res.tool_calls?.[0].function.arguments, {
      path: 'src/a.ts',
      target_content: 'const x = { a: 1 };',
      replacement_content: 'const x = { a: 2 };',
    });
    assert.equal(res.tool_calls?.[1].function.name, 'view_file');
    assert.deepEqual(res.tool_calls?.[1].function.arguments, { path: 'src/b.ts' });
    assert.equal(res.content, '');
  }

  // Prototype pollution in outer glued envelope is rejected
  content =
    '{"name":"view_file","arguments":{"path":"a.ts"}}' +
    '{"__proto__":{"polluted":true},"name":"view_file","arguments":{"path":"b.ts"}}';
  for (const onToken of [() => {}, undefined]) {
    await assert.rejects(
      () => provider.chat([{ role: 'user', content: 'read' }], allTools, onToken),
      InvalidToolArguments
    );
  }

  // One invalid call in a glued pair rejects the whole pair (no partial execution)
  content =
    '{"name":"view_file","arguments":{"path":"a.ts"}}' +
    '{"name":"edit_file","arguments":{"path":"b.ts","target_content":"same","replacement_content":"same"}}';
  for (const onToken of [() => {}, undefined]) {
    await assert.rejects(
      () => provider.chat([{ role: 'user', content: 'edit' }], allTools, onToken),
      InvalidToolArguments
    );
  }

  // Glued payload with truncated second object fails closed (does NOT run the first object)
  content =
    '{"name":"view_file","arguments":{"path":"a.ts"}}' +
    '{"name":"edit_file","arguments":{"path":"b.ts","target_content":"old","replacement_content":"new';
  for (const onToken of [() => {}, undefined]) {
    await assert.rejects(
      () => provider.chat([{ role: 'user', content: 'edit' }], allTools, onToken),
      InvalidToolArguments
    );
  }
});

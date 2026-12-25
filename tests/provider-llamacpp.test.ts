import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { AgentLoop } from '../src/agent/loop.js';
import { LlamaCppTurboQuantProvider } from '../src/providers/llama-cpp.js';
import { LlamaCppRuntime } from '../src/runtime/manager.js';
import { TurnExecutor } from '../src/engine/turn-executor.js';
import { ContextEngine } from '../src/agent/context.js';
import { ToolDefinition } from '../src/types.js';
import { TerminalRenderer } from '../src/ui/renderer.js';

test('Local llama.cpp chat finishes streaming past the old two-minute cutoff', async t => {
  const oldCutoff = new AbortController();
  const timeout = AbortSignal.timeout.bind(AbortSignal);
  t.mock.method(AbortSignal, 'timeout', (ms: number) => ms === 120_000 ? oldCutoff.signal : timeout(ms));

  let response: http.ServerResponse;
  const server = http.createServer((req, res) => {
    req.resume();
    req.on('end', () => {
      response = res;
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.write('data: {"choices":[{"delta":{"content":"First part. "}}]}\n\n');
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
  const port = (server.address() as import('node:net').AddressInfo).port;
  const cwd = await mkdtemp(join(tmpdir(), 'locode-llama-stream-'));
  const provider = new LlamaCppTurboQuantProvider(new LlamaCppRuntime({ port, autoStart: false }), 'local');
  const agent = new AgentLoop({
    cwd,
    model: 'local',
    provider: 'llamacpp',
    onToken: token => {
      if (token === 'First part. ') {
        oldCutoff.abort(new DOMException('The operation was aborted due to timeout', 'TimeoutError'));
        response.end('data: {"choices":[{"delta":{"content":"Final part."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n');
      }
    }
  }, new TerminalRenderer(), provider);

  try {
    await agent.run('Say hello.');
    assert.equal(agent.getMessages().at(-1)?.content, 'First part. Final part.');
  } finally {
    server.closeAllConnections();
    server.close();
    await agent.close();
    await rm(cwd, { recursive: true, force: true });
  }
});

test('LlamaCppTurboQuantProvider - e2e simulated server handles chat, streaming, and tool calls', async () => {
  const capturedBodies: any[] = [];
  // Spin up a lightweight local mock server simulating llama-server OpenAI API
  const server = http.createServer((req, res) => {
    if (req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data: [{ id: 'locode-qwen35b-a3b' }] }));
      return;
    }

    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      let body = '';
      req.on('data', chunk => body += chunk);
      req.on('end', () => {
        const parsed = JSON.parse(body);
        capturedBodies.push(parsed);

        if (parsed.stream) {
          // Stream chunks in SSE format
          res.writeHead(200, {
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive'
          });

          // Send content delta
          res.write(`data: ${JSON.stringify({
            choices: [{ delta: { content: 'I am reading ' } }]
          })}\n\n`);

          // Send tool call delta
          res.write(`data: ${JSON.stringify({
            choices: [{
              delta: {
                tool_calls: [{
                  index: 0,
                  id: 'call_1',
                  function: { name: 'view_file', arguments: '{"path":"index.ts"}' }
                }]
              }
            }]
          })}\n\n`);

          // Send usage stats
          res.write(`data: ${JSON.stringify({
            usage: { prompt_tokens: 15, completion_tokens: 8, total_tokens: 23 }
          })}\n\n`);

          res.write('data: [DONE]\n\n');
          res.end();
          return;
        }

        // Non-streaming response with tool_calls
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({
          choices: [{
            message: {
              content: 'Inspecting codebase',
              tool_calls: [{
                id: 'call_1',
                type: 'function',
                function: { name: 'view_file', arguments: '{"path":"index.ts"}' }
              }]
            }
          }],
          usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 }
        }));
      });
      return;
    }

    res.writeHead(404);
    res.end();
  });

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
  const port = (server.address() as any).port;

  try {
    const runtime = new LlamaCppRuntime({
      port,
      autoStart: false,
      modelAlias: 'locode-qwen35b-a3b'
    });

    const provider = new LlamaCppTurboQuantProvider(runtime, 'locode-qwen35b-a3b', 32768);

    // 1. Health check
    assert.equal(await provider.isHealthy(), true);

    // 2. Available models
    const models = await provider.getAvailableModels();
    assert.deepEqual(models, ['locode-qwen35b-a3b']);

    const dummyTool: ToolDefinition = {
      name: 'view_file',
      description: 'View file contents',
      parameters: { type: 'object', properties: {} },
      execute: async () => ({ result: 'ok' })
    };

    // 3. Streaming Chat with Tool Call & Usage Tokens
    let streamedTokens = '';
    const streamResult = await provider.chat(
      [{ role: 'user', content: 'What is in index.ts?' }],
      [dummyTool],
      (tok) => { streamedTokens += tok; },
      { presencePenalty: 0.15 }
    );
    assert.equal(capturedBodies[0].presence_penalty, 0.15, 'Streaming request must forward the configured presence penalty');
    assert.equal(capturedBodies[0].repeat_penalty, 1.0, 'Default repeat_penalty must not penalize repeating code/file paths');
    assert.equal(capturedBodies[0].frequency_penalty, 0.0, 'Default frequency_penalty must not penalize repeating code/file paths');

    assert.equal(streamedTokens, 'I am reading ');
    assert.equal(streamResult.content, 'I am reading ');
    assert.ok(streamResult.tool_calls && streamResult.tool_calls.length === 1);
    assert.equal(streamResult.tool_calls[0].function.name, 'view_file');
    assert.deepEqual(streamResult.tool_calls[0].function.arguments, { path: 'index.ts' });
    assert.equal(streamResult.usage?.promptTokens, 15);
    assert.equal(streamResult.usage?.completionTokens, 8);

    // 4. Non-Streaming Chat with Tool Call
    const nonStreamResult = await provider.chat(
      [{ role: 'user', content: 'Inspect index.ts' }],
      [dummyTool],
      undefined,
      { presencePenalty: 0.25 }
    );
    assert.equal(capturedBodies[1].presence_penalty, 0.25, 'Non-streaming request must forward the configured presence penalty');

    assert.equal(nonStreamResult.content, 'Inspecting codebase');
    assert.ok(nonStreamResult.tool_calls && nonStreamResult.tool_calls.length === 1);
    assert.equal(nonStreamResult.tool_calls[0].function.name, 'view_file');
    assert.deepEqual(nonStreamResult.tool_calls[0].function.arguments, { path: 'index.ts' });
    assert.equal(nonStreamResult.usage?.promptTokens, 20);
    assert.equal(nonStreamResult.usage?.completionTokens, 10);

    // 5. Multi-turn chat message formatting with tool_call_id
    const multiTurnMessages = [
      { role: 'user' as const, content: 'Check file' },
      {
        role: 'assistant' as const,
        content: '',
        tool_calls: [{ id: 'call_abc_123', type: 'function', function: { name: 'view_file', arguments: { path: 'a.ts' } } }]
      },
      {
        role: 'tool' as const,
        name: 'view_file',
        tool_call_id: 'call_abc_123',
        content: 'export const x = 1;'
      }
    ];

    const turn2Result = await provider.chat(multiTurnMessages, [dummyTool]);
    assert.ok(turn2Result);
  } finally {
    server.close();
  }
});

test('LlamaCppTurboQuantProvider - extracts prefill and generate speeds from server timings without fabricating on cache hit', async () => {
  let mode: 'full' | 'cache-hit' | 'non-stream' = 'full';
  const server = http.createServer((req, res) => {
    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      req.resume();
      req.on('end', () => {
        if (mode === 'non-stream') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({
            choices: [{ message: { content: 'Done' }, finish_reason: 'stop' }],
            usage: { prompt_tokens: 120, completion_tokens: 40, total_tokens: 160 },
            timings: {
              prompt_per_second: 215.44,
              prompt_ms: 556.9,
              predicted_per_second: 48.27,
              predicted_ms: 828.6
            }
          }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: 'Hello' } }] })}\n\n`);
        res.write(`data: ${JSON.stringify({
          usage: { prompt_tokens: 150, completion_tokens: 25, total_tokens: 175 },
          timings: mode === 'full'
            ? { prompt_per_second: 184.26, prompt_ms: 814.1, predicted_per_second: 42.63, predicted_ms: 586.4 }
            : { prompt_per_second: 0, prompt_ms: 0, predicted_per_second: 51.05, predicted_ms: 489.7 }
        })}\n\n`);
        res.write('data: [DONE]\n\n');
        res.end();
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
  const port = (server.address() as any).port;

  try {
    const runtime = new LlamaCppRuntime({ port, autoStart: false, modelAlias: 'spark' });
    const provider = new LlamaCppTurboQuantProvider(runtime, 'spark', 16384);

    mode = 'full';
    const full = await provider.chat([{ role: 'user', content: 'Hi' }], [], () => {});
    assert.equal(full.usage?.prefillTokensPerSecond, 184.3);
    assert.equal(full.usage?.tokensPerSecond, 42.6);
    assert.equal(full.usage?.promptMs, 814);
    assert.equal(full.usage?.predictedMs, 586);

    mode = 'cache-hit';
    const cached = await provider.chat([{ role: 'user', content: 'Hi again' }], [], () => {});
    assert.equal(cached.usage?.prefillTokensPerSecond, undefined);
    assert.equal(cached.usage?.tokensPerSecond, 51.1);
    assert.equal(cached.usage?.predictedMs, 490);

    mode = 'non-stream';
    const nonStream = await provider.chat([{ role: 'user', content: 'Hi' }], []);
    assert.equal(nonStream.usage?.prefillTokensPerSecond, 215.4);
    assert.equal(nonStream.usage?.tokensPerSecond, 48.3);
    assert.equal(nonStream.usage?.promptMs, 557);
    assert.equal(nonStream.usage?.predictedMs, 829);
  } finally {
    server.close();
  }
});

test('LlamaCppTurboQuantProvider - captures reasoning_content when length limit is hit without visible content', async () => {
  const server = http.createServer((req, res) => {
    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      req.resume();
      req.on('end', () => {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: 'Let me inspect ' } }] })}\n\n`);
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: 'all files carefully...' }, finish_reason: 'length' }] })}\n\n`);
        res.write(`data: ${JSON.stringify({
          usage: { prompt_tokens: 500, completion_tokens: 4096, total_tokens: 4596 },
          timings: { prompt_per_second: 1200, predicted_per_second: 115 }
        })}\n\n`);
        res.write('data: [DONE]\n\n');
        res.end();
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
  const port = (server.address() as any).port;

  try {
    const runtime = new LlamaCppRuntime({ port, autoStart: false, modelAlias: 'lfm' });
    const provider = new LlamaCppTurboQuantProvider(runtime, 'lfm', 16384);
    const res = await provider.chat([{ role: 'user', content: 'Find bugs' }], [], () => {});
    assert.equal(res.content, '');
    assert.equal(res.reasoningContent, 'Let me inspect all files carefully...');
    assert.equal(res.stopReason, 'length');

    const normalized = TurnExecutor.normalizeResponse(res);
    assert.equal(normalized.type, 'EMPTY_RESPONSE');
    assert.equal(normalized.stopReason, 'length');
    assert.equal(normalized.reasoningContent, 'Let me inspect all files carefully...');
  } finally {
    server.close();
  }
});

test('LlamaCppTurboQuantProvider - formats image attachments as OpenAI multimodal content parts', async () => {
  let capturedBody: any;
  const server = http.createServer((req, res) => {
    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      let body = '';
      req.on('data', chunk => body += chunk);
      req.on('end', () => {
        capturedBody = JSON.parse(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({
          choices: [{ message: { content: 'Looks good' }, finish_reason: 'stop' }],
          usage: { prompt_tokens: 800, completion_tokens: 5, total_tokens: 805 }
        }));
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
  const port = (server.address() as any).port;
  const imgUrl = 'data:image/png;base64,iVBORw0KGgo=';

  try {
    const runtime = new LlamaCppRuntime({ port, autoStart: false, modelAlias: 'locode-gguf' });
    const provider = new LlamaCppTurboQuantProvider(runtime, 'locode-gguf', 16384);
    const messages = [{ role: 'user' as const, content: 'Describe this', images: [{ url: imgUrl, name: 'shot.png' }] }];
    await provider.chat(messages, []);
    assert.deepEqual(capturedBody.messages[0].content, [
      { type: 'text', text: 'Describe this' },
      { type: 'image_url', image_url: { url: imgUrl } }
    ]);

    const engine = new ContextEngine(16384, process.cwd());
    const textOnly = engine.estimateMessagesTokens([{ role: 'user', content: 'Describe this' }]);
    const withImage = engine.estimateMessagesTokens(messages);
    assert.equal(withImage - textOnly, 768);
  } finally {
    server.close();
  }
});

test('LlamaCppTurboQuantProvider - sends per-request thinking controls matched to /props capabilities and streams onReasoning', async () => {
  const bodies: any[] = [];
  const server = http.createServer((req, res) => {
    if (req.url === '/props') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        chat_template_caps: {
          supports_reasoning_effort: true,
          reasoning_effort_levels: ['low', 'high'],
          supports_preserve_reasoning: true
        }
      }));
      return;
    }
    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      let raw = '';
      req.on('data', chunk => raw += chunk);
      req.on('end', () => {
        bodies.push(JSON.parse(raw));
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: 'Step 1. ' } }] })}\n\n`);
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: 'Done' }, finish_reason: 'stop' }] })}\n\n`);
        res.write(`data: ${JSON.stringify({ usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } })}\n\n`);
        res.write('data: [DONE]\n\n');
        res.end();
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
  const port = (server.address() as any).port;

  try {
    const runtime = new LlamaCppRuntime({ port, autoStart: false, modelAlias: 'spark' });
    const provider = new LlamaCppTurboQuantProvider(runtime, 'spark', 16384);
    let streamedReasoning = '';

    await provider.chat(
      [{ role: 'user', content: 'hi' }],
      [],
      () => {},
      { thinking: { type: 'disabled', budget_tokens: 0, effort: 'none' } }
    );
    await provider.chat(
      [{ role: 'user', content: 'hi' }],
      [],
      () => {},
      {
        thinking: { type: 'enabled', effort: 'high', budget_tokens: 4096 },
        onReasoning: (t) => { streamedReasoning += t; }
      }
    );
    await provider.chat(
      [{ role: 'user', content: 'hi' }],
      [],
      () => {},
      { thinking: { type: 'enabled', effort: 'medium', budget_tokens: 1024 } }
    );

    assert.deepEqual(bodies[0].chat_template_kwargs, { enable_thinking: false });
    assert.equal(bodies[0].reasoning_effort, undefined);

    assert.deepEqual(bodies[1].chat_template_kwargs, { enable_thinking: true });
    assert.equal(bodies[1].reasoning_effort, 'high');
    assert.equal(streamedReasoning, 'Step 1. ');

    // Template rejects 'medium', so provider must map cleanly to a supported level ('low').
    assert.equal(bodies[2].reasoning_effort, 'low');
  } finally {
    server.close();
  }
});

test('Cloud providers honor explicit thinking off/on/budget settings', async t => {
  const { AnthropicProvider } = await import('../src/providers/anthropic.js');
  const { GeminiProvider } = await import('../src/providers/gemini.js');
  const captured: Array<{ url: string; body: any }> = [];

  t.mock.method(globalThis, 'fetch', async (url: string, init?: RequestInit) => {
    captured.push({ url, body: init?.body ? JSON.parse(String(init.body)) : {} });
    if (url.includes('anthropic')) {
      return Response.json({
        content: [{ type: 'text', text: 'ok' }],
        usage: { input_tokens: 5, output_tokens: 2 },
        stop_reason: 'end_turn'
      });
    }
    return Response.json({
      candidates: [{ content: { parts: [{ text: 'ok' }] }, finishReason: 'STOP' }],
      usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 2, totalTokenCount: 7 }
    });
  });

  const anthropic = new AnthropicProvider('claude-sonnet-5.5', 'key', 'https://api.anthropic.com');
  await anthropic.chat([{ role: 'user', content: 'hi' }], [], undefined, {
    thinking: { type: 'disabled', budget_tokens: 0, effort: 'none' }
  });
  await anthropic.chat([{ role: 'user', content: 'hi' }], [], undefined, {
    maxTokens: 2048,
    thinking: { type: 'enabled', budget_tokens: 4096, effort: 'high' }
  });

  assert.deepEqual(captured[0].body.thinking, { type: 'disabled' });
  assert.deepEqual(captured[1].body.thinking, { type: 'enabled', budget_tokens: 4096 });
  assert.ok(captured[1].body.max_tokens > 4096, 'Anthropic max_tokens must exceed thinking budget_tokens');

  const gemini = new GeminiProvider('gemini-3.8-flash', 'key', 'https://generativelanguage.googleapis.com');
  await gemini.chat([{ role: 'user', content: 'hi' }], [], undefined, {
    thinking: { type: 'disabled', budget_tokens: 0, effort: 'none' }
  });
  await gemini.chat([{ role: 'user', content: 'hi' }], [], undefined, {
    thinking: { type: 'enabled', effort: 'max' }
  });
  assert.deepEqual(captured[2].body.generationConfig.thinkingConfig, { thinkingBudget: 0 });
  assert.deepEqual(captured[3].body.generationConfig.thinkingConfig, { thinkingBudget: -1 });
});

test('LlamaCppTurboQuantProvider uses conservative anti-hallucination sampling defaults in streaming and non-streaming modes', async t => {
  const captured: Array<any> = [];
  t.mock.method(globalThis, 'fetch', async (url: string, init?: RequestInit) => {
    if (String(url).endsWith('/props')) {
      return Response.json({ chat_template_caps: {} });
    }
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    captured.push(body);
    if (body.stream) {
      return new Response('data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n', {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' }
      });
    }
    return Response.json({
      choices: [{ message: { content: 'ok' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 }
    });
  });

  const provider = new LlamaCppTurboQuantProvider(new LlamaCppRuntime({ port: 9999, autoStart: false }), 'local');
  await provider.chat([{ role: 'user', content: 'hi' }], [], () => {});
  await provider.chat([{ role: 'user', content: 'hi' }], []);

  assert.equal(captured.length, 2);
  for (const body of captured) {
    assert.equal(body.temperature, 0.1);
    assert.equal(body.top_p, 0.9);
    assert.equal(body.top_k, 20);
    assert.equal(body.min_p, 0.08);
    assert.equal(body.repeat_penalty, 1.0);
  }
});

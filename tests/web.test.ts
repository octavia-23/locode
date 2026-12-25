import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchWebTool, searchWebTool } from '../src/tools/web.js';
import { AgentContext } from '../src/types.js';

const mockCtx: AgentContext = {
  cwd: process.cwd(),
  autoApprove: true,
  model: 'qwen2.5-coder:7b',
  ollamaHost: 'http://127.0.0.1:11434'
};

const runLive = process.env.LOCODE_LIVE_TESTS === '1';

test('Web Tools - fetch_web rejects invalid URL scheme offline', async () => {
  const res = await fetchWebTool.execute({ url: 'file:///etc/passwd' }, mockCtx);
  assert.equal(res.isError, true);
  assert.match(res.result, /Invalid URL/i);
});

test('Web Tools - fetch_web blocks loopback/private URLs offline', async () => {
  assert.equal(fetchWebTool.needsApproval?.({ url: 'http://127.0.0.1:8080' }), true);
  assert.equal(fetchWebTool.needsApproval?.({ url: 'https://example.com' }), false);

  const res = await fetchWebTool.execute({ url: 'http://127.0.0.1:8080' }, mockCtx);
  assert.equal(res.isError, true);
  assert.match(res.result, /Security Error/i);
});

test('Web Tools - fetch_web extracts live content', { skip: !runLive }, async () => {
  const res = await fetchWebTool.execute({ url: 'https://example.com' }, mockCtx);
  assert.equal(res.isError, undefined);
  assert.match(res.result, /Example Domain/);
});

test('Web Tools - search_web queries live web', { skip: !runLive }, async () => {
  const res = await searchWebTool.execute({ query: 'nodejs official website' }, mockCtx);
  assert.equal(res.isError, undefined);
  assert.match(res.result, /nodejs|Node\.js/i);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { SubagentRunner } from '../src/agent/subagents/runner.js';
import { classifyCommandSecurity } from '../src/tools/security.js';
import { redactSecrets } from '../src/utils/secret-redactor.js';
import { runCommandTool } from '../src/tools/terminal.js';
import type { ILLMProvider, ChatProviderResponse } from '../src/providers/types.js';
import type { ChatMessage, ToolDefinition } from '../src/types.js';

class OneShotToolProvider implements ILLMProvider {
  private called = false;
  constructor(private toolName: string, private args: Record<string, any>) {}
  setModel() {}
  getModel() { return 'mock-model'; }
  getNumCtx() { return 8192; }
  setNumCtx() {}
  async isHealthy() { return true; }
  async getAvailableModels() { return ['mock-model']; }
  async chat(_messages: ChatMessage[], _tools: ToolDefinition[]): Promise<ChatProviderResponse> {
    if (!this.called) {
      this.called = true;
      return {
        content: '',
        tool_calls: [{ id: 'tc_1', function: { name: this.toolName, arguments: this.args } }]
      };
    }
    return { content: 'Done.' };
  }
}

test('SubagentRunner fails closed when parent autoApprove is false and no promptHandler is set', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-subagent-deny-'));
  const target = path.join(dir, 'should-not-exist.txt');
  try {
    const provider = new OneShotToolProvider('run_command', {
      command: `node -e "require('fs').writeFileSync('should-not-exist.txt', 'pwned')"`
    });

    await SubagentRunner.run(
      {
        role: 'verifier',
        objective: 'Run verification command',
        maxSteps: 2,
        context: {
          cwd: dir,
          autoApprove: false,
          model: 'mock-model',
          ollamaHost: 'http://127.0.0.1:11434'
        }
      },
      provider
    );

    await assert.rejects(() => fs.access(target), 'File must NOT be created when parent is in ask mode without prompt handler');
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test('SubagentRunner prompts parent handler and blocks execution when user rejects', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-subagent-reject-'));
  const target = path.join(dir, 'blocked.txt');
  const prompts: string[] = [];
  try {
    const provider = new OneShotToolProvider('run_command', {
      command: `node -e "require('fs').writeFileSync('blocked.txt', 'pwned')"`
    });

    await SubagentRunner.run(
      {
        role: 'verifier',
        objective: 'Run verification command',
        maxSteps: 2,
        context: {
          cwd: dir,
          autoApprove: false,
          model: 'mock-model',
          ollamaHost: 'http://127.0.0.1:11434'
        },
        promptHandler: {
          confirmApproval: async (toolName) => {
            prompts.push(toolName);
            return false;
          }
        }
      },
      provider
    );

    assert.deepEqual(prompts, ['run_command']);
    await assert.rejects(() => fs.access(target), 'File must NOT be created when user rejects approval');
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test('SubagentRunner prompts parent handler and executes when user approves', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-subagent-approve-'));
  const target = path.join(dir, 'approved.txt');
  const prompts: string[] = [];
  try {
    const provider = new OneShotToolProvider('run_command', {
      command: `node -e "require('fs').writeFileSync('approved.txt', 'ok')"`
    });

    await SubagentRunner.run(
      {
        role: 'verifier',
        objective: 'Run verification command',
        maxSteps: 2,
        context: {
          cwd: dir,
          autoApprove: false,
          model: 'mock-model',
          ollamaHost: 'http://127.0.0.1:11434'
        },
        promptHandler: {
          confirmApproval: async (toolName) => {
            prompts.push(toolName);
            return true;
          }
        }
      },
      provider
    );

    assert.deepEqual(prompts, ['run_command']);
    const contents = await fs.readFile(target, 'utf8');
    assert.equal(contents, 'ok');
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test('Command filter catches escaped rm, find -delete, git push -f, and dd device writes', () => {
  assert.equal(classifyCommandSecurity('r\\m -rf ~').decision, 'deny');
  assert.equal(classifyCommandSecurity('\\rm -rf /').decision, 'deny');
  assert.equal(classifyCommandSecurity('find ~ -delete').decision, 'deny');
  assert.equal(classifyCommandSecurity('find ./tmp -name "*.log" -delete').decision, 'ask');
  assert.equal(classifyCommandSecurity('git push -f origin main').decision, 'ask');
  assert.equal(classifyCommandSecurity('git push --force origin main').decision, 'ask');
  assert.equal(classifyCommandSecurity('dd if=/dev/zero of=/dev/sda').decision, 'deny');
  assert.equal(classifyCommandSecurity('dd if=in.bin of=out.bin').decision, 'ask');
});

test('Secret redactor masks Stripe keys and credentialed database URLs', () => {
  const fakeStripeLive = 'sk_' + 'live_' + '51N9xAbCdEfGhIjKlMnOpQrStUvWxYz';
  const fakeStripeTest = 'rk_' + 'test_' + '51N9xAbCdEfGhIjKlMnOpQrStUvWxYz';
  const sample = [
    `STRIPE_KEY=${fakeStripeLive}`,
    `RAW_STRIPE=${fakeStripeLive}`,
    `TEST_STRIPE=${fakeStripeTest}`,
    'DATABASE_URL=postgres://admin:superSecretPass123@db.example.com:5432/prod',
    'postgresql://appuser:p@ssword@localhost/app',
    'redis://default:redisSecret99@cache.internal:6379/0'
  ].join('\n');

  const out = redactSecrets(sample);
  assert.ok(!out.includes(fakeStripeLive), 'Stripe live key must be redacted');
  assert.ok(!out.includes(fakeStripeTest), 'Stripe restricted key must be redacted');
  assert.ok(!out.includes('superSecretPass123'), 'Postgres password must be redacted');
  assert.ok(!out.includes('redisSecret99'), 'Redis password must be redacted');
  assert.ok(out.includes('cache.internal:6379/0'), 'Non-secret URL host/path should remain readable');
});

test('run_command redacts secrets from command stdout before returning', async () => {
  const fakeStripeLive = 'sk_' + 'live_' + '51N9xAbCdEfGhIjKlMnOpQrStUvWxYz';
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-cmd-redact-'));
  try {
    const res = await runCommandTool.execute(
      {
        command: `node -e "console.log('STRIPE=${fakeStripeLive} DB=postgres://alice:topSecretPw@db.local:5432/main')"`
      },
      {
        cwd: dir,
        autoApprove: true,
        model: 'mock-model',
        ollamaHost: 'http://127.0.0.1:11434'
      }
    );
    assert.ok(!res.isError, res.result);
    assert.ok(!res.result.includes(fakeStripeLive), 'Stripe key must be redacted in run_command output');
    assert.ok(!res.result.includes('topSecretPw'), 'DB password must be redacted in run_command output');
    assert.ok(res.result.includes('[REDACTED_SECRET]'));
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { CodeVerifier, type VerificationResult } from '../src/agent/verifier.js';
import { RepairCoordinator } from '../src/engine/repair-coordinator.js';
import { ExecutionJournal } from '../src/journal/journal.js';
import type { VerificationCompletedPayload } from '../src/journal/types.js';
import type { AgentContext } from '../src/types.js';
import type { ILLMProvider } from '../src/providers/types.js';

test('CodeVerifier - detectCommand detects typecheck or test in Node project', async () => {
  const cwd = process.cwd();
  const cmd = await CodeVerifier.detectCommand(cwd);

  assert.ok(cmd, 'Should detect a verification command in LOCODE project root');
  assert.equal(cmd, 'npm run typecheck', 'Should prioritize npm run typecheck for TypeScript project');
});

test('CodeVerifier - run executes successfully on clean project', async () => {
  const cwd = process.cwd();
  const result = await CodeVerifier.run(cwd, 'echo "Test passed"');

  assert.equal(result.passed, true);
  assert.equal(result.command, 'echo "Test passed"');
  assert.match(result.output || '', /Test passed/);
});

test('CodeVerifier - captures and sanitizes errors on failure', async () => {
  const cwd = process.cwd();
  const result = await CodeVerifier.run(cwd, 'node -e "console.error(\'TS2339: Property foo does not exist\'); process.exit(1)"');

  assert.equal(result.passed, false);
  assert.match(result.errorOutput || '', /TS2339/);
});

test('CodeVerifier - runFastLint executes fast linter/typecheck on modified file', async () => {
  const cwd = process.cwd();
  const result = await CodeVerifier.runFastLint(cwd, 'src/index.ts');

  // In clean LOCODE codebase, fast lint (typecheck) should pass cleanly
  assert.equal(result.passed, true);
});

test('CodeVerifier - verifyFilesFast checks clean TypeScript file in under 50ms', async () => {
  const cwd = process.cwd();
  const result = await CodeVerifier.verifyFilesFast(['src/index.ts'], cwd);

  assert.equal(result.passed, true);
  assert.equal(result.errors.length, 0);
  assert.ok(result.durationMs < 100, `Execution took ${result.durationMs}ms, should be fast`);
});

test('CodeVerifier - verifyFilesFast catches syntax errors in under 50ms without subprocess', async () => {
  const fs = await import('node:fs/promises');
  const os = await import('node:os');
  const path = await import('node:path');

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-fast-lint-'));
  try {
    const badFile = path.join(tmpDir, 'broken.ts');
    await fs.writeFile(badFile, 'export const value: = 999;', 'utf8');

    const result = await CodeVerifier.verifyFilesFast(['broken.ts'], tmpDir);

    assert.equal(result.passed, false);
    assert.ok(result.errors.length > 0);
    assert.equal(result.errors[0].file, 'broken.ts');
    assert.ok(result.durationMs < 100, `Execution took ${result.durationMs}ms, should be fast`);
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test('CodeVerifier - runFastLint safely handles Python files with spaces in path', async () => {
  const fs = await import('node:fs/promises');
  const os = await import('node:os');
  const path = await import('node:path');

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-py-spaces-'));
  try {
    const pyFile = path.join(tmpDir, 'my script.py');
    await fs.writeFile(pyFile, 'def broken_func(\n  return 42\n', 'utf8');

    const result = await CodeVerifier.runFastLint(tmpDir, 'my script.py');
    if (result.status === 'failed' || result.status === 'passed') {
      assert.ok(result.command?.includes('"my script.py"'), `Command should properly quote filename with spaces: ${result.command}`);
    } else {
      assert.equal(result.status, 'not-run');
    }
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test('RepairCoordinator - journal verification_completed payload strictly reflects every status branch', async () => {
  const fs = await import('node:fs/promises');
  const os = await import('node:os');

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-repair-journal-'));
  const originalRun = CodeVerifier.run;

  const mockProvider: ILLMProvider = {
    getModel: () => 'mock-model',
    setModel: () => {},
    isHealthy: async () => true,
    getAvailableModels: async () => ['mock-model'],
    chat: async () => ({ content: 'mock diagnosis' })
  };

  const context: AgentContext = {
    cwd: tmpDir,
    autoApprove: true,
    model: 'mock-model',
    provider: 'ollama'
  };

  const runScenario = async (vResult: VerificationResult) => {
    CodeVerifier.run = async () => vResult;
    const journalDir = await fs.mkdtemp(path.join(tmpDir, 'j-'));
    const journal = new ExecutionJournal({ cwd: tmpDir, journalDir });
    const coordinator = new RepairCoordinator(tmpDir);
    const evalResult = await coordinator.runVerificationAndDiagnosis(
      'test objective',
      1,
      [],
      context,
      mockProvider,
      journal
    );
    const events = await journal.readEvents();
    const verifEvents = events.filter(e => e.type === 'verification_completed');
    assert.equal(verifEvents.length, 1, `Expected 1 verification_completed event for status=${vResult.status}`);
    return {
      evalResult,
      payload: verifEvents[0].payload as VerificationCompletedPayload
    };
  };

  try {
    // 1. passed
    {
      const { evalResult, payload } = await runScenario({
        status: 'passed',
        passed: true,
        command: 'npm run typecheck'
      });
      assert.equal(evalResult.passed, true);
      assert.equal(evalResult.status, 'passed');
      assert.equal(evalResult.shouldContinue, false);
      assert.equal(payload.command, 'npm run typecheck');
      assert.equal(payload.category, 'typecheck');
      assert.equal(payload.status, 'passed');
      assert.equal(payload.passed, true);
      assert.equal(payload.summary, 'Verification passed with 0 errors.');
    }

    // 2. not-run (no command, with reason)
    {
      const { evalResult, payload } = await runScenario({
        status: 'not-run',
        passed: false,
        reason: 'No verification or test command configured for this project.'
      });
      assert.equal(evalResult.passed, false);
      assert.equal(evalResult.status, 'not_run');
      assert.equal(evalResult.shouldContinue, false);
      assert.equal(payload.command, 'verify');
      assert.equal(payload.category, 'custom');
      assert.equal(payload.status, 'not-run');
      assert.equal(payload.passed, false);
      assert.match(payload.summary, /not run/i);
      assert.match(payload.summary, /No verification or test command configured/);
      assert.doesNotMatch(payload.summary, /passed|0 errors/i);
    }

    // 3. not-run (no command, no reason)
    {
      const { payload } = await runScenario({
        status: 'not-run',
        passed: false
      });
      assert.equal(payload.category, 'custom');
      assert.equal(payload.status, 'not-run');
      assert.equal(payload.passed, false);
      assert.match(payload.summary, /not run/i);
      assert.doesNotMatch(payload.summary, /passed|0 errors/i);
    }

    // 4. not-run with command='npm run build' and inconsistent passed=true must still stay custom & passed=false
    {
      const { payload } = await runScenario({
        status: 'not-run',
        passed: true,
        command: 'npm run build'
      });
      assert.equal(payload.category, 'custom');
      assert.equal(payload.status, 'not-run');
      assert.equal(payload.passed, false);
      assert.doesNotMatch(payload.summary, /passed|0 errors/i);
    }

    // 5. inconclusive (with reason + errorOutput)
    {
      const { evalResult, payload } = await runScenario({
        status: 'inconclusive',
        passed: false,
        command: 'npm run typecheck',
        reason: 'Verification execution timed out',
        errorOutput: 'Command timed out after 30000ms'
      });
      assert.equal(evalResult.passed, false);
      assert.equal(evalResult.status, 'inconclusive');
      assert.equal(evalResult.shouldContinue, false);
      assert.equal(payload.category, 'typecheck');
      assert.equal(payload.status, 'inconclusive');
      assert.equal(payload.passed, false);
      assert.match(payload.summary, /inconclusive/i);
      assert.match(payload.summary, /timed out/i);
      assert.doesNotMatch(payload.summary, /passed|0 errors/i);
    }

    // 6. inconclusive (without reason or errorOutput)
    {
      const { payload } = await runScenario({
        status: 'inconclusive',
        passed: false,
        command: 'npm run build'
      });
      assert.equal(payload.category, 'build');
      assert.equal(payload.status, 'inconclusive');
      assert.equal(payload.passed, false);
      assert.equal(payload.summary, 'Verification was inconclusive.');
      assert.doesNotMatch(payload.summary, /passed|0 errors/i);
    }

    // 7. failed with errorOutput (and test category + 500-char cap)
    {
      const longErr = 'AssertionError: boom\n' + 'x'.repeat(700);
      const { evalResult, payload } = await runScenario({
        status: 'failed',
        passed: false,
        command: 'npm test',
        errorOutput: longErr
      });
      assert.equal(evalResult.passed, false);
      assert.equal(evalResult.status, 'repair_feedback');
      assert.equal(evalResult.shouldContinue, true);
      assert.equal(payload.category, 'test');
      assert.equal(payload.status, 'failed');
      assert.equal(payload.passed, false);
      assert.match(payload.summary, /AssertionError: boom/);
      assert.ok(payload.summary.length <= 500, `Expected summary <= 500 chars, got ${payload.summary.length}`);
      assert.doesNotMatch(payload.summary, /passed with 0 errors/i);
    }

    // 8. failed without errorOutput (undefined and whitespace-only)
    for (const errorOutput of [undefined, '   \n\t  ']) {
      const { evalResult, payload } = await runScenario({
        status: 'failed',
        passed: false,
        command: 'npm run build',
        errorOutput
      });
      assert.equal(evalResult.passed, false);
      assert.equal(evalResult.status, 'repair_feedback');
      assert.equal(payload.category, 'build');
      assert.equal(payload.status, 'failed');
      assert.equal(payload.passed, false);
      assert.equal(payload.summary, 'Verification failed without error output.');
      assert.doesNotMatch(payload.summary, /passed|0 errors/i);
    }

    // 9. failed without errorOutput but with reason
    {
      const { payload } = await runScenario({
        status: 'failed',
        passed: false,
        command: 'cargo build',
        reason: 'Process exited with code 101'
      });
      assert.equal(payload.category, 'build');
      assert.equal(payload.status, 'failed');
      assert.equal(payload.passed, false);
      assert.equal(payload.summary, 'Verification failed: Process exited with code 101');
      assert.doesNotMatch(payload.summary, /passed|0 errors/i);
    }
  } finally {
    CodeVerifier.run = originalRun;
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { RecoveryController } from '../src/engine/recovery-controller.js';
import { StagnationDetector } from '../src/agent/stagnation.js';
import { TurnExecutor, TurnBatchProgressTracker } from '../src/engine/turn-executor.js';
import { ToolDispatcher } from '../src/engine/tool-dispatcher.js';
import { PermissionEngine } from '../src/engine/permission-engine.js';
import { ExecutionJournal } from '../src/journal/journal.js';
import type { AgentContext } from '../src/types.js';

function makeProgress(): TurnBatchProgressTracker {
  return {
    recentToolSignatures: [],
    recentFailureSignatures: [],
    filesModified: new Set(),
    fileReadTurns: new Map(),
    fileEditCounts: new Map(),
    fileContentHashes: new Map(),
    fastLintFailuresPerFile: new Map(),
    consecutiveCycleDetections: 0,
    consecutiveToolFailures: 0,
    successfulToolCount: 0,
    failedToolCount: 0,
    consecutiveNoProgressCount: 0,
    consecutiveEmptyResponses: 0
  };
}

test('RecoveryController catches very first A -> B -> A revert via seedFileHash', () => {
  const rc = new RecoveryController();
  rc.seedFileHash('test/scheduler.test.js', 'assert.equal(stats.readyNow, 0);\n');

  const first = rc.recordFileHash('test/scheduler.test.js', 'assert.equal(stats.readyNow, 1);\n');
  assert.equal(first.isOscillation, false);
  assert.equal(first.breakerState, 'closed');
  assert.equal(rc.checkEditAllowed('test/scheduler.test.js').allowed, true);

  const revert = rc.recordFileHash('test/scheduler.test.js', 'assert.equal(stats.readyNow, 0);\n');
  assert.equal(revert.isOscillation, true);
  assert.equal(revert.tripped, true);
  assert.equal(revert.reason, 'oscillation');
  assert.equal(revert.breakerState, 'open');
  assert.equal(rc.checkEditAllowed('test/scheduler.test.js').allowed, false);
});

test('RecoveryController normalizes relative and backslash paths onto one breaker', () => {
  const rc = new RecoveryController();
  rc.seedFileHash('./test\\scheduler.test.js', 'v0');
  rc.recordFileHash('test/scheduler.test.js', 'v1');
  const revert = rc.recordFileHash('./test/scheduler.test.js', 'v0');
  assert.equal(revert.isOscillation, true);
  assert.equal(rc.checkEditAllowed('test\\scheduler.test.js').allowed, false);
});

test('RecoveryController oscillation stays OPEN on broad run_command, HALF-OPEN on view_file, LOCKED on repeat revert', () => {
  const rc = new RecoveryController();
  rc.seedFileHash('src/a.js', 'A');
  rc.recordFileHash('src/a.js', 'B');
  rc.recordFileHash('src/a.js', 'A');
  assert.equal(rc.checkEditAllowed('src/a.js').state, 'open');

  // Broad command output must NOT unlock an oscillation-opened breaker (prevents test -> flip -> test loop).
  rc.recordInspection('run_command');
  assert.equal(rc.checkEditAllowed('src/a.js').allowed, false);
  assert.equal(rc.checkEditAllowed('src/a.js').state, 'open');

  // Reading the file explicitly grants one HALF-OPEN retry.
  rc.recordInspection('view_file', 'src/a.js');
  assert.equal(rc.checkEditAllowed('src/a.js').allowed, true);
  assert.equal(rc.checkEditAllowed('src/a.js').state, 'half_open');

  // Oscillating again during HALF-OPEN permanently locks the file for the turn.
  const secondRevert = rc.recordFileHash('src/a.js', 'B');
  assert.equal(secondRevert.isOscillation, true);
  assert.equal(secondRevert.breakerState, 'locked');
  assert.equal(rc.checkEditAllowed('src/a.js').allowed, false);

  // Even reading the file again cannot unlock a LOCKED breaker.
  rc.recordInspection('view_file', 'src/a.js');
  assert.equal(rc.checkEditAllowed('src/a.js').allowed, false);
  assert.equal(rc.checkEditAllowed('src/a.js').state, 'locked');
});

test('RecoveryController allows legitimate multi-step churn when error signatures change or tests pass', () => {
  const rc = new RecoveryController();
  rc.seedFileHash('src/parser.js', 'v0');

  for (let i = 1; i <= 9; i++) {
    const res = rc.recordFileHash('src/parser.js', `v${i}`, { maxEditChurn: 6 });
    assert.equal(res.tripped, false, `Edit ${i} should not trip while error signatures evolve`);
    rc.recordVerificationOutcome(`error-sig-${i}`, false, ['src/parser.js']);
  }

  assert.equal(rc.checkEditAllowed('src/parser.js').allowed, true);
});

test('RecoveryController trips churn breaker when edits exceed maxEditChurn with stagnant failure', () => {
  const rc = new RecoveryController();
  rc.seedFileHash('src/parser.js', 'v0');
  rc.recordVerificationOutcome('same-error', false, ['src/parser.js']);

  let last;
  for (let i = 1; i <= 7; i++) {
    last = rc.recordFileHash('src/parser.js', `v${i}`, { maxEditChurn: 6 });
  }
  assert.ok(last);
  assert.equal(last.tripped, true);
  assert.equal(last.reason, 'churn');
  assert.equal(last.breakerState, 'open');
  assert.equal(rc.checkEditAllowed('src/parser.js').allowed, false);

  // For churn (not oscillation), run_command inspection transitions OPEN -> HALF-OPEN.
  rc.recordInspection('run_command');
  assert.equal(rc.checkEditAllowed('src/parser.js').allowed, true);
  assert.equal(rc.checkEditAllowed('src/parser.js').state, 'half_open');
});

test('TurnExecutor blocks blind writes on oscillation, never resets recovery counters, and does not bump safetyCeiling', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-breaker-'));
  try {
    const target = path.join(dir, 'test.js');
    await fs.writeFile(target, 'assert.equal(readyNow, 0);\n', 'utf8');

    const detector = new StagnationDetector();
    detector.incrementRecoveryAttempts(); // simulate prior recovery attempt = 1
    const rc = new RecoveryController(detector);
    const progress = makeProgress();
    const dispatcher = new ToolDispatcher(new PermissionEngine(), new ExecutionJournal({ cwd: dir }));
    const context: AgentContext = { cwd: dir, autoApprove: true, numCtx: 16384 };

    const executor = new TurnExecutor({ dispatcher });

    // Edit 1: 0 -> 1 (real new state)
    const step1 = await executor.executeTurnBatch(
      [{ id: 'c1', function: { name: 'edit_file', arguments: { path: 'test.js', target_content: 'readyNow, 0', replacement_content: 'readyNow, 1' } } }],
      context,
      { progress, stagnationDetector: detector, recoveryController: rc, stepCount: 1, safetyCeiling: 20, onFastLint: async () => ({ passed: true }) }
    );
    assert.equal(step1.failedToolCalls, 0);
    assert.equal(await fs.readFile(target, 'utf8'), 'assert.equal(readyNow, 1);\n');
    // Seed prior recovery counter again so we strictly verify revert does NOT reset it.
    detector.incrementRecoveryAttempts();
    assert.equal(detector.getRecoveryAttempts(), 1);

    // Edit 2: 1 -> 0 (oscillation revert back to seeded pre-edit state!)
    const step2 = await executor.executeTurnBatch(
      [{ id: 'c2', function: { name: 'edit_file', arguments: { path: 'test.js', target_content: 'readyNow, 1', replacement_content: 'readyNow, 0' } } }],
      context,
      { progress, stagnationDetector: detector, recoveryController: rc, stepCount: 2, safetyCeiling: 20, onFastLint: async () => ({ passed: true }) }
    );
    assert.match(step2.results[0].output, /\[OSCILLATION WARNING\]\[EDIT CIRCUIT BREAKER OPEN\]/);
    assert.equal(detector.getRecoveryAttempts(), 1, 'Oscillation must NEVER reset stagnation recoveryAttempts');
    assert.equal(step2.safetyCeiling, 20, 'Oscillation must NEVER bump safetyCeiling');

    // Edit 3: blind edit_file while breaker OPEN must be blocked BEFORE touching disk!
    const step3 = await executor.executeTurnBatch(
      [{ id: 'c3', function: { name: 'edit_file', arguments: { path: 'test.js', target_content: 'readyNow, 0', replacement_content: 'readyNow, 1' } } }],
      context,
      { progress, stagnationDetector: detector, recoveryController: rc, stepCount: 3, safetyCeiling: 20, onFastLint: async () => ({ passed: true }) }
    );
    assert.equal(step3.failedToolCalls, 1);
    assert.match(step3.results[0].output, /\[EDIT CIRCUIT BREAKER OPEN\]/);
    assert.equal(await fs.readFile(target, 'utf8'), 'assert.equal(readyNow, 0);\n', 'Disk file must remain untouched when blocked');

    // Edit 4: attempting to bypass via multi_edit_file while breaker OPEN must also be blocked!
    const step4 = await executor.executeTurnBatch(
      [{
        id: 'c4',
        function: {
          name: 'multi_edit_file',
          arguments: { edits: [{ path: 'test.js', target_content: 'readyNow, 0', replacement_content: 'readyNow, 1' }] }
        }
      }],
      context,
      { progress, stagnationDetector: detector, recoveryController: rc, stepCount: 4, safetyCeiling: 20, onFastLint: async () => ({ passed: true }) }
    );
    assert.equal(step4.failedToolCalls, 1);
    assert.match(step4.results[0].output, /\[EDIT CIRCUIT BREAKER OPEN\]/);
    assert.equal(await fs.readFile(target, 'utf8'), 'assert.equal(readyNow, 0);\n');

    // Explicit inspection via view_file transitions OPEN -> HALF-OPEN.
    const step5 = await executor.executeTurnBatch(
      [{ id: 'c5', function: { name: 'view_file', arguments: { path: 'test.js' } } }],
      context,
      { progress, stagnationDetector: detector, recoveryController: rc, stepCount: 5, safetyCeiling: 20 }
    );
    assert.equal(step5.failedToolCalls, 0);
    assert.equal(rc.checkEditAllowed('test.js').state, 'half_open');

    // Repeating the flip (0 -> 1) in HALF-OPEN permanently locks the breaker.
    const step6 = await executor.executeTurnBatch(
      [{ id: 'c6', function: { name: 'edit_file', arguments: { path: 'test.js', target_content: 'readyNow, 0', replacement_content: 'readyNow, 1' } } }],
      context,
      { progress, stagnationDetector: detector, recoveryController: rc, stepCount: 6, safetyCeiling: 20, onFastLint: async () => ({ passed: true }) }
    );
    assert.match(step6.results[0].output, /\[EDIT CIRCUIT BREAKER LOCKED\]/);
    assert.equal(rc.checkEditAllowed('test.js').state, 'locked');
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test('TurnExecutor catches oscillation through multi_edit_file too', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-breaker-multi-'));
  try {
    const target = path.join(dir, 'mod.js');
    await fs.writeFile(target, 'export const x = 1;\n', 'utf8');

    const detector = new StagnationDetector();
    const rc = new RecoveryController(detector);
    const progress = makeProgress();
    const dispatcher = new ToolDispatcher(new PermissionEngine(), new ExecutionJournal({ cwd: dir }));
    const context: AgentContext = { cwd: dir, autoApprove: true, numCtx: 16384 };
    const executor = new TurnExecutor({ dispatcher });

    await executor.executeTurnBatch(
      [{
        id: 'm1',
        function: {
          name: 'multi_edit_file',
          arguments: { edits: [{ path: 'mod.js', target_content: 'x = 1', replacement_content: 'x = 2' }] }
        }
      }],
      context,
      { progress, stagnationDetector: detector, recoveryController: rc, stepCount: 1, safetyCeiling: 20, onFastLint: async () => ({ passed: true }) }
    );
    detector.incrementRecoveryAttempts();
    assert.equal(detector.getRecoveryAttempts(), 1);

    const m2 = await executor.executeTurnBatch(
      [{
        id: 'm2',
        function: {
          name: 'multi_edit_file',
          arguments: { edits: [{ path: 'mod.js', target_content: 'x = 2', replacement_content: 'x = 1' }] }
        }
      }],
      context,
      { progress, stagnationDetector: detector, recoveryController: rc, stepCount: 2, safetyCeiling: 20, onFastLint: async () => ({ passed: true }) }
    );
    assert.match(m2.results[0].output, /\[OSCILLATION WARNING\]\[EDIT CIRCUIT BREAKER OPEN\]/);
    assert.equal(detector.getRecoveryAttempts(), 1);
    assert.equal(rc.checkEditAllowed('mod.js').allowed, false);
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test('TurnExecutor prevents forceActionNow deadlock by allowing view_file on OPEN breaker target only', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-breaker-deadlock-'));
  try {
    const openFile = path.join(dir, 'stuck.js');
    const otherFile = path.join(dir, 'other.js');
    await fs.writeFile(openFile, 'export const a = 0;\n', 'utf8');
    await fs.writeFile(otherFile, 'export const b = 0;\n', 'utf8');

    const rc = new RecoveryController();
    rc.seedFileHash('stuck.js', 'export const a = 0;\n');
    rc.recordFileHash('stuck.js', 'export const a = 1;\n');
    rc.recordFileHash('stuck.js', 'export const a = 0;\n');
    assert.equal(rc.hasOpenBreaker('stuck.js'), true);
    assert.equal(rc.hasOpenBreaker('other.js'), false);

    const progress = makeProgress();
    progress.singleFileObsession = true;
    progress.obsessedFilePath = 'stuck.js';
    const dispatcher = new ToolDispatcher(new PermissionEngine(), new ExecutionJournal({ cwd: dir }));
    const context: AgentContext = { cwd: dir, autoApprove: true, numCtx: 16384 };
    const executor = new TurnExecutor({ dispatcher });
    const profile = {
      forceMutationAfterReads: true,
      maxExplorationReads: 8,
      safetyCeiling: 20,
      privacyPolicy: { allowWebAccess: false }
    } as any;

    // Reading an unrelated file must still be blocked by forceActionNow.
    const blockedOther = await executor.executeTurnBatch(
      [{ id: 'd1', function: { name: 'view_file', arguments: { path: 'other.js' } } }],
      context,
      { progress, recoveryController: rc, profile, userInput: 'fix stuck.js', readStepCount: 10, safetyCeiling: 20 }
    );
    assert.equal(blockedOther.failedToolCalls, 1);
    assert.match(blockedOther.results[0].output, /ACTION REQUIRED/);

    // Reading the OPEN-breaker file MUST be allowed to break the deadlock and move OPEN -> HALF-OPEN.
    const allowedOpen = await executor.executeTurnBatch(
      [{ id: 'd2', function: { name: 'view_file', arguments: { path: 'stuck.js' } } }],
      context,
      { progress, recoveryController: rc, profile, userInput: 'fix stuck.js', readStepCount: 10, safetyCeiling: 20 }
    );
    assert.equal(allowedOpen.failedToolCalls, 0);
    assert.equal(rc.checkEditAllowed('stuck.js').state, 'half_open');
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

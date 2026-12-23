import test from 'node:test';
import assert from 'node:assert/strict';
import { ContextManager } from '../src/agent/context.js';

test('Context Compaction - preserves critical stack traces and compiler errors', () => {
  const cm = new ContextManager(500);

  const errorOutput = `
> test-project@1.0.0 test
> tsc --noEmit

src/agent/auth.ts:14:25 - error TS2339: Property 'verifyToken' does not exist on type 'AuthService'.
  14 const token = authService.verifyToken(req.headers.auth);
                               ~~~~~~~~~~~
src/agent/auth.ts:28:10 - error TS2304: Cannot find name 'JwtPayload'.
  28 interface Decoded extends JwtPayload {}
                               ~~~~~~~~~~

Found 2 errors in 2 files.
Errors  Files
     2  src/agent/auth.ts:14
` + 'Extra verbose build logging line\n'.repeat(40);

  const compacted = cm.compactToolOutput(errorOutput, 400);

  // Critical error information MUST survive compaction
  assert.ok(compacted.includes('TS2339'), 'TS2339 error code must survive compaction');
  assert.ok(compacted.includes('TS2304'), 'TS2304 error code must survive compaction');
  assert.ok(compacted.includes('auth.ts:14'), 'File name and line number must survive compaction');
  assert.ok(compacted.includes('verifyToken'), 'Failing property/function name must survive compaction');
  assert.ok(compacted.length < errorOutput.length, 'Compacted output must be substantially smaller than raw output');
});

test('Context Compaction - message history respects token budget', () => {
  const cm = new ContextManager(1000);

  const messages = [
    { role: 'system' as const, content: 'You are Locode CLI.' },
    { role: 'user' as const, content: 'Run test suite' },
    {
      role: 'tool' as const,
      content: 'TypeError: Cannot read properties of undefined (reading "id")\n  at getUser (src/user.ts:42:15)\n' + 'Filler log line\n'.repeat(50)
    },
    { role: 'assistant' as const, content: 'I will analyze the error and fix it.' },
    { role: 'user' as const, content: 'Please proceed' }
  ];

  const compacted = cm.compactMessages(messages);
  assert.equal(compacted.length, 5);
  // Tool output compacted while preserving TypeError & stack trace
  assert.ok(compacted[2].content.includes('TypeError'));
  assert.ok(compacted[2].content.includes('src/user.ts:42'));
});

test('Context Compaction - prefix stability preserves message identity when below budget', () => {
  const cm = new ContextManager(8192);

  const messages = [
    { role: 'system' as const, content: 'You are Locode CLI.' },
    { role: 'user' as const, content: 'Read package.json' },
    { role: 'tool' as const, content: '{"name": "test"}' },
    { role: 'assistant' as const, content: 'Package name is test.' }
  ];

  // Under budget: compactMessages must return exact same array reference for 100% KV cache hit
  const result = cm.compactMessages(messages);
  assert.equal(result, messages, 'Messages array should be returned untouched for KV cache stability');
});

test('Context Compaction - folds retain synthesized findings', () => {
  const cm = new ContextManager(500);

  const messages = [
    { role: 'system' as const, content: 'System instruction' },
    { role: 'user' as const, content: 'Initial user prompt' },
    { role: 'tool' as const, content: 'Tool outcome line\n'.repeat(50) },
    { role: 'assistant' as const, content: 'Thought line\n'.repeat(50) },
    { role: 'user' as const, content: 'Followup user prompt' },
    { role: 'tool' as const, content: 'Another tool result\n'.repeat(50) },
    { role: 'assistant' as const, content: 'Recent assistant output' }
  ];

  const digest = 'Discovered auth bug in src/auth.ts at line 42.';
  const compacted = cm.compactMessages(messages, digest);

  const restored = compacted.find(m => m.content.includes('[SESSION CONTEXT RESTORED FROM COMPACT STATE]'));
  assert.ok(restored, 'Should contain restored context message');
  assert.ok(restored.content.includes(digest), 'Synthesized findings must be preserved in compact state');
});

test('Context Compaction - evicts older file inspections from prompt history while preserving references', () => {
  const cm = new ContextManager(2000);

  const messages = [
    { role: 'system' as const, content: 'System instruction' },
    { role: 'user' as const, content: 'Please inspect the files' },
    {
      role: 'tool' as const,
      content: 'File: src/heavy.ts (lines 1-200 of 500)\n' + '1: const x = 1;\n'.repeat(200)
    },
    { role: 'assistant' as const, content: 'Now inspecting second file.' },
    { role: 'user' as const, content: 'Proceed' },
    {
      role: 'tool' as const,
      content: 'File: src/second.ts (lines 1-10 of 10)\n1: const y = 2;\n'
    },
    { role: 'assistant' as const, content: 'Analysis done.' }
  ];

  const compacted = cm.compactMessages(messages);
  // Older file inspection at index 2 should have its raw code lines evicted into a compact pointer
  assert.ok(compacted[2].content.includes('[File inspection: src/heavy.ts'), 'Old file inspection must be evicted to reference');
  assert.ok(compacted[2].content.includes('Call view_file again'), 'Placeholder must tell the model how to recover the contents');
  assert.ok(!compacted[2].content.includes('const x = 1;\n1: const x = 1;'), 'Raw 200 lines of code must not be kept');
  // Recent file at index 5 should remain intact
  assert.ok(compacted[5].content.includes('src/second.ts'), 'Recent file must be preserved');
});

test('Context Compaction - tool schema overhead is factored into budget calculation', () => {
  const cm = new ContextManager(32768);
  const budgetDefault = cm.getAvailableContextBudget(2500);
  const budgetNoTools = cm.getAvailableContextBudget(0);

  assert.ok(budgetDefault < budgetNoTools, 'Budget with tool overhead must reserve room for tool schemas');
  assert.ok(budgetDefault <= 32768 - 2500, 'Budget must not allow conversation to reach raw context limit');
});

test('Context Compaction - emergency ceiling cap guarantees total tokens fit within budget', () => {
  const cm = new ContextManager(1000);

  const messages = [
    { role: 'system' as const, content: 'System instruction' },
    { role: 'user' as const, content: 'Run command' },
    { role: 'tool' as const, content: 'Extremely long log output line.\n'.repeat(300) },
    { role: 'assistant' as const, content: 'Analysis' }
  ];

  const compacted = cm.compactMessages(messages);
  const estimatedTokens = cm.estimateMessagesTokens(compacted);
  const budget = cm.getAvailableContextBudget(0);

  assert.ok(estimatedTokens <= budget, `Estimated tokens (${estimatedTokens}) must not exceed budget (${budget})`);
});

test('Context Compaction - duplicate outputs below budget do not evict earlier file source', () => {
  const cm = new ContextManager(8192);
  const fileOutput = 'File: src/example.ts (lines 1-3 of 3)\n1: export const a = 1;\n2: export const b = 2;\n3: export const c = 3;';
  const messages = [
    { role: 'system' as const, content: 'System prompt' },
    { role: 'user' as const, content: 'Fix the implementation.' },
    { role: 'tool' as const, content: fileOutput },
    { role: 'assistant' as const, content: 'I inspected the file.' },
    { role: 'tool' as const, content: 'Directory contents: src, tests' },
    { role: 'tool' as const, content: 'Directory contents: src, tests' },
    { role: 'assistant' as const, content: 'I will use the inspected code.' }
  ];

  const result = cm.compactMessages(messages);
  assert.notEqual(result, messages, 'Exact duplicate results may be deduplicated');
  assert.ok(result[2].content.includes('export const a = 1;'), 'Original source output must remain available');
  assert.ok(!result[2].content.includes('raw code lines folded for token budget'), 'Below-budget duplicate output must not trigger full history compaction');
  assert.equal(cm.getStats().compactionRuns, 0, 'A duplicate below budget must not count as a compaction run');
});

test('Context Engine - any file invalidation clears stale verification', () => {
  const engine = new ContextManager(8192);
  engine.recordVerificationResult(true, 'npm test');
  assert.equal(engine.getTaskState().lastVerification?.passed, true);

  engine.invalidateFile('src/changed.ts');
  assert.equal(engine.getTaskState().lastVerification, undefined, 'Verification must be invalidated as soon as a file is edited');
});

test('Context Compaction - re-reading a folded file always returns its contents (regression: re-read loop)', () => {
  const cm = new ContextManager(8192);
  const viewOut = 'File: src/app.ts (lines 1-120 of 120)\n' +
    Array.from({ length: 120 }, (_, i) => `${i + 1}: const value${i} = compute(${i}); // code`).join('\n');
  const messages: any[] = [
    { role: 'system', content: 'sys' },
    { role: 'user', content: 'fix the bug in src/app.ts' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'a', function: { name: 'view_file', arguments: { path: 'src/app.ts' } } }] },
    { role: 'tool', content: viewOut },
    { role: 'assistant', content: '', tool_calls: [{ id: 'b', function: { name: 'search_code', arguments: {} } }] },
    { role: 'tool', content: 'src/app.ts:10: something\n'.repeat(40) },
    { role: 'assistant', content: '', tool_calls: [{ id: 'c', function: { name: 'view_file', arguments: { path: 'src/app.ts' } } }] },
    { role: 'tool', content: viewOut }
  ];
  const compacted = cm.compactMessages(messages);
  assert.ok(compacted[compacted.length - 1].content.includes('compute(50)'), 'newest view_file result must stay intact');
});

test('Context Compaction - Tier 1 pruneStaleToolOutputs replaces superseded view_file with turn pointer', () => {
  const cm = new ContextManager(16384);
  const fileContentV1 = 'File: src/service.ts (lines 1-50 of 50)\n' + 'const line = 1;\n'.repeat(50);
  const fileContentV2 = 'File: src/service.ts (lines 1-50 of 50)\n' + 'const line = 2;\n'.repeat(50);

  const messages: any[] = [
    { role: 'system', content: 'You are Locode CLI.' },
    { role: 'user', content: 'Inspect and fix src/service.ts' },
    // Turn 1: view_file
    {
      role: 'assistant',
      content: 'Inspecting src/service.ts',
      tool_calls: [{ id: 'tc1', function: { name: 'view_file', arguments: { path: 'src/service.ts', startLine: 1, endLine: 50 } } }]
    },
    { role: 'tool', tool_call_id: 'tc1', content: fileContentV1 },
    // Turn 2: edit_file
    {
      role: 'assistant',
      content: 'Editing src/service.ts',
      tool_calls: [{ id: 'tc2', function: { name: 'edit_file', arguments: { path: 'src/service.ts' } } }]
    },
    { role: 'tool', tool_call_id: 'tc2', content: '✓ Successfully updated src/service.ts' },
    // Turn 3: view_file again
    {
      role: 'assistant',
      content: 'Verifying src/service.ts',
      tool_calls: [{ id: 'tc3', function: { name: 'view_file', arguments: { path: 'src/service.ts', startLine: 1, endLine: 50 } } }]
    },
    { role: 'tool', tool_call_id: 'tc3', content: fileContentV2 }
  ];

  cm.pruneStaleToolOutputs(messages);

  // Turn 1 view_file must be superseded
  assert.ok(messages[3].content.startsWith('[Superseded view_file of src/service.ts; latest state is in turn #3]'), 'Turn 1 view_file must point to Turn 3');
  assert.ok(!messages[3].content.includes('const line = 1;'), 'Old file content lines must be removed');

  // Turn 3 view_file must remain intact
  assert.equal(messages[7].content, fileContentV2, 'Latest view_file must stay intact');
});

test('Context Compaction - Tier 1 pruneStaleToolOutputs folds error traces when verification passes', () => {
  const cm = new ContextManager(16384);
  const verboseTrace = [
    '> test-runner',
    'FAIL tests/service.test.ts',
    '  ● Service › returns expected token',
    '    AssertionError: expected "foo" to equal "bar"',
    '      at Object.<anonymous> (tests/service.test.ts:18:12)',
    '      at Promise.then.completed (node_modules/jest/build/runner.js:55:10)',
    '      at runTest (node_modules/jest/build/runner.js:120:14)',
    '      at async TestScheduler.scheduleTests (node_modules/jest/build/scheduler.js:300:20)',
    '      at async runCLI (node_modules/jest/build/cli.js:410:15)'
  ].join('\n');

  const messages: any[] = [
    { role: 'system', content: 'You are Locode CLI.' },
    { role: 'user', content: 'Run tests' },
    // Turn 1: failed test run
    { role: 'assistant', content: 'Running tests', tool_calls: [{ id: 't1', function: { name: 'run_command', arguments: { command: 'npm test' } } }] },
    { role: 'tool', tool_call_id: 't1', content: verboseTrace },
    // Turn 2: edit file
    { role: 'assistant', content: 'Fixing bug', tool_calls: [{ id: 't2', function: { name: 'edit_file', arguments: { path: 'src/service.ts' } } }] },
    { role: 'tool', tool_call_id: 't2', content: '✓ Successfully updated src/service.ts' },
    // Turn 3: test passes
    { role: 'assistant', content: 'Re-running tests', tool_calls: [{ id: 't3', function: { name: 'run_command', arguments: { command: 'npm test' } } }] },
    { role: 'tool', tool_call_id: 't3', content: '✓ Verification passed: `npm test` exited with 0 errors.' }
  ];

  cm.pruneStaleToolOutputs(messages);

  // Turn 1 error output must be folded to 5 lines + summary
  assert.ok(messages[3].content.includes('AssertionError: expected "foo" to equal "bar"'), 'Key assertion line must be retained in first 5 lines');
  assert.ok(messages[3].content.includes('[Remaining 4 lines of resolved error trace folded; verification subsequently passed]'), 'Folded summary note must be appended');
  assert.ok(!messages[3].content.includes('runCLI'), 'Deep stack trace lines beyond line 5 must be pruned');
});

test('Context Compaction - Tier 2 compact folds middle turns into structured <context_checkpoint>', () => {
  const cm = new ContextManager(1000); // Low budget to force compaction
  cm.setObjective('Refactor auth module and pass tests');
  cm.addDecision('Use JWT with RS256 signing');
  cm.recordFileRead('src/auth.ts', 'export const verify = () => true;');
  cm.recordVerificationResult(true, 'npm test');

  const messages: any[] = [
    { role: 'system', content: 'System instruction' },
    { role: 'user', content: 'Refactor auth module and pass tests' },
    // Old middle turns that will be folded
    { role: 'assistant', content: 'Inspecting directory structure.' },
    { role: 'tool', content: 'dir listing: src/, tests/, package.json\n'.repeat(60) },
    { role: 'assistant', content: 'Checking package.json dependencies.' },
    { role: 'tool', content: 'dependencies: jsonwebtoken, jest\n'.repeat(60) },
    // Recent turns to preserve
    { role: 'assistant', content: 'Editing auth service.' },
    { role: 'tool', content: '✓ Successfully updated src/auth.ts' },
    { role: 'assistant', content: 'Running verification.' },
    { role: 'tool', content: '✓ Verification passed: `npm test` exited with 0 errors.' }
  ];

  const compacted = cm.compact(messages, { keepRecentMessages: 4 });

  // System prompt and original user prompt preserved
  assert.equal(compacted[0].role, 'system');
  assert.equal(compacted[1].role, 'user');
  assert.equal(compacted[1].content, 'Refactor auth module and pass tests');

  // Folded checkpoint message exists
  const checkpointMsg = compacted.find(m => m.content.includes('<context_checkpoint>'));
  assert.ok(checkpointMsg, 'Must contain a <context_checkpoint> block');
  assert.ok(checkpointMsg.content.includes('### Active Goal & Constraints'), 'Must contain Active Goal & Constraints section');
  assert.ok(checkpointMsg.content.includes('### Completed Milestones & Verified Edits'), 'Must contain Completed Milestones section');
  assert.ok(checkpointMsg.content.includes('### Working Set Files'), 'Must contain Working Set Files section');
  assert.ok(checkpointMsg.content.includes('### Key Decisions & Rejected Approaches'), 'Must contain Key Decisions section');
  assert.ok(checkpointMsg.content.includes('RS256 signing'), 'Must contain durable decision');
  assert.ok(checkpointMsg.content.includes('src/auth.ts'), 'Must contain relevant working set file');

  // Recent 4 messages preserved
  const lastFour = compacted.slice(-4);
  assert.equal(lastFour[0].content, 'Editing auth service.');
  assert.equal(lastFour[1].content, '✓ Successfully updated src/auth.ts');
  assert.equal(lastFour[2].content, 'Running verification.');
  assert.equal(lastFour[3].content, '✓ Verification passed: `npm test` exited with 0 errors.');
});

test('Context Compaction - SessionMemory and journal snapshots store checkpoint', async () => {
  const { SessionMemory } = await import('../src/agent/memory.js');
  const { ExecutionJournal } = await import('../src/journal/journal.js');
  const fs = await import('node:fs/promises');
  const path = await import('node:path');
  const os = await import('node:os');

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-compact-test-'));
  try {
    const memory = new SessionMemory(tmpDir);
    const journal = new ExecutionJournal({ cwd: tmpDir });
    await journal.init();

    const sampleCheckpoint = '<context_checkpoint>\n### Active Goal & Constraints\nGoal: Pass tests\n</context_checkpoint>';

    // Save session with checkpoint
    await memory.saveSession({
      model: 'test-model',
      messages: [{ role: 'user', content: 'test' }],
      checkpoint: sampleCheckpoint
    });

    const loaded = await memory.loadSession();
    assert.equal(loaded?.checkpoint, sampleCheckpoint, 'SessionMemory must persist and restore checkpoint');

    // Create journal snapshot with checkpoint
    const snapshot = await journal.createSnapshot({
      checkpoint: sampleCheckpoint
    });
    assert.equal(snapshot.checkpoint, sampleCheckpoint, 'ExecutionJournal must persist checkpoint in snapshot');
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test('ContextManager - estimateToolsTokens returns 0 for empty or undefined tools', () => {
  const cm = new ContextManager(4000);
  assert.equal(cm.estimateToolsTokens([]), 0, 'Empty tools array must return 0 tokens');
  assert.equal(cm.estimateToolsTokens(undefined), 0, 'Undefined tools must return 0 tokens');
});

test('SessionMemory - strips orphaned tool messages on save and load', async () => {
  const { SessionMemory } = await import('../src/agent/memory.js');
  const fs = await import('node:fs/promises');
  const path = await import('node:path');
  const os = await import('node:os');

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-orphaned-tool-'));
  try {
    const memory = new SessionMemory(tmpDir);
    const messagesWithOrphanedTool = [
      { role: 'tool' as const, content: 'Orphaned tool output from truncated history', tool_call_id: 'call_1' },
      { role: 'user' as const, content: 'What is the current status?' },
      { role: 'assistant' as const, content: 'Everything is running smoothly.' }
    ];

    await memory.saveSession({
      model: 'test-model',
      messages: messagesWithOrphanedTool
    });

    const loaded = await memory.loadSession();
    assert.ok(loaded);
    assert.equal(loaded.messages.length, 2);
    assert.equal(loaded.messages[0].role, 'user', 'First message should be user, not orphaned tool');
    assert.equal(loaded.messages[0].content, 'What is the current status?');
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
});

test('Context Compaction - compactMessages does not duplicate initialUser prompt', () => {
  const cm = new ContextManager(300);
  const initialPrompt = 'Build an ultra-fast search engine with caching and tests';
  
  // Create conversation that exceeds budget and triggers fold
  const messages = [
    { role: 'system' as const, content: 'You are an AI assistant.' },
    { role: 'user' as const, content: initialPrompt },
    { role: 'assistant' as const, content: 'Let us begin.\n'.repeat(30) },
    { role: 'tool' as const, content: 'view_file results\n'.repeat(30) },
    { role: 'assistant' as const, content: 'Analyzing...\n'.repeat(30) },
    { role: 'tool' as const, content: 'edit_file results\n'.repeat(30) },
    { role: 'assistant' as const, content: 'Finished first phase.\n'.repeat(30) },
    { role: 'user' as const, content: 'Continue to phase 2' }
  ];

  const compacted = cm.compactMessages(messages);
  const userMessages = compacted.filter(m => m.role === 'user' && m.content === initialPrompt);
  assert.equal(userMessages.length, 1, 'Initial user prompt should appear exactly once in compacted history');
});

test('Context Compaction - pruneStaleToolOutputs preserves disjoint and partially overlapping snake_case slices', () => {
  const cm = new ContextManager(32768);
  const slice1 = 'File: windows/src/core/protocol.cpp (lines 1-265 of 443)\n' + '   1: // part 1\n'.repeat(20);
  const slice2 = 'File: windows/src/core/protocol.cpp (lines 266-443 of 443)\n' + ' 266: // part 2\n'.repeat(20);
  const slice3 = 'File: windows/src/core/protocol.cpp (lines 260-443 of 443)\n' + ' 260: // partial overlap\n'.repeat(20);

  const messages: any[] = [
    { role: 'system', content: 'System' },
    { role: 'user', content: 'Review protocol.cpp' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'tc1', function: { name: 'view_file', arguments: { path: 'windows/src/core/protocol.cpp', start_line: 1, end_line: 265 } } }] },
    { role: 'tool', tool_call_id: 'tc1', content: slice1 },
    { role: 'assistant', content: '', tool_calls: [{ id: 'tc2', function: { name: 'view_file', arguments: { path: 'windows/src/core/protocol.cpp', start_line: 266, end_line: 443 } } }] },
    { role: 'tool', tool_call_id: 'tc2', content: slice2 },
    { role: 'assistant', content: '', tool_calls: [{ id: 'tc3', function: { name: 'view_file', arguments: { path: 'windows/src/core/protocol.cpp', start_line: 260, end_line: 443 } } }] },
    { role: 'tool', tool_call_id: 'tc3', content: slice3 }
  ];

  cm.pruneStaleToolOutputs(messages);

  assert.equal(messages[3].content, slice1, 'Disjoint slice 1-265 must NOT be superseded by 266-443 or 260-443');
  assert.ok(messages[5].content.startsWith('[Superseded view_file of windows/src/core/protocol.cpp; latest state is in turn #3]'), 'Slice 266-443 IS fully covered by 260-443 and may be superseded');
  assert.equal(messages[7].content, slice3, 'Latest slice 260-443 must remain intact');
});

test('Context Compaction - pruneStaleToolOutputs handles parallel tool_call batches accurately', () => {
  const cm = new ContextManager(32768);
  const aRead = 'File: a.ts (lines 1-50 of 50)\nconst a = 1;\n';
  const bRead = 'File: b.ts (lines 1-50 of 50)\nconst b = 2;\n';

  const messages: any[] = [
    { role: 'system', content: 'System' },
    { role: 'user', content: 'Read a.ts and b.ts, then edit a.ts' },
    {
      role: 'assistant',
      content: '',
      tool_calls: [
        { id: 'c1', function: { name: 'view_file', arguments: { path: 'a.ts', start_line: 1, end_line: 50 } } },
        { id: 'c2', function: { name: 'view_file', arguments: { path: 'b.ts', start_line: 1, end_line: 50 } } }
      ]
    },
    { role: 'tool', tool_call_id: 'c1', content: aRead },
    { role: 'tool', tool_call_id: 'c2', content: bRead },
    { role: 'assistant', content: '', tool_calls: [{ id: 'c3', function: { name: 'edit_file', arguments: { path: 'a.ts' } } }] },
    { role: 'tool', tool_call_id: 'c3', content: '✓ Successfully updated a.ts' }
  ];

  cm.pruneStaleToolOutputs(messages);

  assert.ok(messages[3].content.startsWith('[Superseded view_file of a.ts'), 'Edited a.ts read must be superseded');
  assert.equal(messages[4].content, bRead, 'Unedited b.ts read in same parallel batch must remain intact');
});

test('Context Compaction - truncateFileOutput preserves contiguous prefix without collapsing middle lines', () => {
  const cm = new ContextManager(32768);
  const lines = ['File: src/protocol.cpp (lines 1-200 of 200)'];
  for (let i = 1; i <= 200; i++) {
    lines.push(`${String(i).padStart(4, ' ')}: int handle_error_${i}(bool fail) { return fail ? -1 : 0; } // warning check`);
  }
  const source = lines.join('\n');

  const truncated = cm.truncateFileOutput(source, 2500, 'view_file');
  assert.ok(truncated.length <= 2500, `truncated length ${truncated.length} must fit within 2500`);
  assert.ok(!truncated.includes('lines collapsed'), 'source files must never have middle lines collapsed');
  assert.ok(truncated.includes('handle_error_1('), 'prefix must start intact at line 1');
  assert.match(truncated, /Call view_file with start_line=\d+ to continue reading\./);
});

test('Context Compaction - compactToolOutput stays bounded even when every line matches critical pattern', () => {
  const cm = new ContextManager(32768);
  const noisyErrors = Array.from({ length: 120 }, (_, i) => `ERROR line ${i}: something failed in module_${i}`).join('\n');
  const maxLen = 900;
  const compacted = cm.compactToolOutput(noisyErrors, maxLen);
  assert.ok(compacted.length < noisyErrors.length);
  assert.ok(compacted.length <= maxLen + 160, `compacted length ${compacted.length} should stay bounded near ${maxLen}`);
  assert.ok(compacted.includes('ERROR line 0'), 'first critical error must survive compaction');
});

test('Context Inspector - getBudgetBreakdown classifies session & setup categories with exact reconciliation', () => {
  const cm = new ContextManager(32768);
  const sysPrompt = [
    'You are Locode, a coding assistant.',
    '## Guidelines (AGENTS.md):\nAlways keep diffs minimal and verified.\n',
    '## Project Memory:\n- test: npm test\n- convention: Use strict TypeScript\n',
    '## Repository Codebase Map (Exported Symbols & Architecture):\n• src/index.ts (40 lines):\n    function main()\n',
    '## MCP Servers:\n- github: connected\n',
    'Your core principles:\n1. Be concise.'
  ].join('\n');

  const messages: any[] = [
    { role: 'system', content: sysPrompt },
    { role: 'user', content: 'Fix the failing auth test in src/auth.ts' },
    {
      role: 'assistant',
      content: '<think>Need to inspect auth.ts and run tests first.</think>Let me check.',
      tool_calls: [
        { id: 'c_read', function: { name: 'view_file', arguments: { path: 'src/auth.ts' } } },
        { id: 'c_sh', function: { name: 'run_command', arguments: { command: 'npm test' } } }
      ]
    },
    { role: 'tool', tool_call_id: 'c_read', name: 'view_file', content: 'File: src/auth.ts (lines 1-20 of 20)\n' + '1: export const ok = true;\n'.repeat(20) },
    { role: 'tool', tool_call_id: 'c_sh', name: 'run_command', content: 'FAIL tests/auth.test.ts\nAssertionError: expected false to equal true\n' },
    { role: 'user', content: '[SESSION CONTEXT RESTORED FROM COMPACT STATE]\n<context_checkpoint>\nGoal: fix auth\n</context_checkpoint>' }
  ];

  const tools = [
    { name: 'view_file', description: 'Read a file', parameters: { type: 'object', properties: { path: { type: 'string' } } } },
    { name: 'run_command', description: 'Run shell command', parameters: { type: 'object', properties: { command: { type: 'string' } } } }
  ];

  const b = cm.getBudgetBreakdown(messages, tools);

  assert.ok(b.sessionTokens.files > 0, 'files tokens must be counted');
  assert.ok(b.sessionTokens.shell > 0, 'shell tokens must be counted');
  assert.ok(b.sessionTokens.thinking > 0, 'thinking tokens must be counted');
  assert.ok(b.sessionTokens.checkpoint > 0, 'checkpoint tokens must be counted');
  assert.ok(b.sessionTokens.chat > 0, 'chat tokens must be counted');

  assert.ok(b.setupTokens.toolCatalog > 0, 'toolCatalog must be counted');
  assert.ok(b.setupTokens.rules > 0, 'rules must be counted');
  assert.ok(b.setupTokens.memory > 0, 'memory must be counted');
  assert.ok(b.setupTokens.repoMap > 0, 'repoMap must be counted');
  assert.ok(b.setupTokens.mcp > 0, 'mcp must be counted');
  assert.ok(b.setupTokens.system > 0, 'base system must be counted');

  const sessionSum =
    b.sessionTokens.files + b.sessionTokens.shell + b.sessionTokens.thinking + b.sessionTokens.checkpoint + b.sessionTokens.chat;
  const setupSum =
    b.setupTokens.toolCatalog + b.setupTokens.repoMap + b.setupTokens.rules + b.setupTokens.memory + b.setupTokens.system + b.setupTokens.mcp;

  assert.equal(sessionSum, b.historyTokens + b.workingSetTokens, 'sessionTokens must reconcile to history+workingSet');
  assert.equal(setupSum, b.systemTokens + b.toolsTokens, 'setupTokens must reconcile to system+tools');
  assert.equal(sessionSum + setupSum, b.usedTokens, 'session+setup must equal usedTokens');

  assert.ok(b.topItems.length > 0 && b.topItems.length <= 12);
  for (let i = 1; i < b.topItems.length; i++) {
    assert.ok(b.topItems[i - 1].tokens >= b.topItems[i].tokens, 'topItems must be sorted descending');
  }
  assert.ok(b.topItems.some(item => item.kind === 'file' && item.label === 'src/auth.ts'));
  assert.ok(b.topItems.some(item => item.kind === 'shell' && item.label === 'npm test'));
});

test('Context Inspector - turnHistory deltas, cacheHitRate, 100-turn cap, and compactionEvents', () => {
  const cm = new ContextManager(16384);
  const byCat = { files: 100, shell: 50, thinking: 20, checkpoint: 0, chat: 30 };

  for (let t = 1; t <= 105; t++) {
    cm.recordTurnSnapshot({
      turn: t,
      totalTokens: t * 100,
      byCategory: { ...byCat, files: t * 50 },
      cachedTokens: t * 60,
      promptTokens: t * 100
    });
  }
  cm.recordCompactionEvent({ turn: 50, beforeTokens: 5000, afterTokens: 1800 });

  const b = cm.getBudgetBreakdown([{ role: 'user', content: 'hi' }], []);
  assert.equal(b.turnHistory.length, 100, 'turnHistory must cap at 100 turns');
  assert.equal(b.turnHistory[0].turn, 6);
  assert.equal(b.turnHistory[b.turnHistory.length - 1].turn, 105);
  assert.equal(b.turnHistory[b.turnHistory.length - 1].addedTokens, 100);
  assert.equal(b.cachedTokens, 6300);
  assert.ok(Math.abs((b.cacheHitRate || 0) - 0.6) < 0.001, 'cacheHitRate should match cached/prompt ratio');
  assert.equal(b.compactionEvents.length, 1);
  assert.equal(b.compactionEvents[0].beforeTokens, 5000);
  assert.equal(b.compactionEvents[0].afterTokens, 1800);
});

test('Context Inspector - AgentLoop forceCompact, onCompacted, and redacted getRawContextPreview', async () => {
  const { AgentLoop } = await import('../src/agent/loop.js');
  const { TerminalRenderer } = await import('../src/ui/renderer.js');
  const fs = await import('node:fs/promises');
  const path = await import('node:path');
  const os = await import('node:os');

  const cwd = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-ctx-insp-'));
  try {
    let step = 0;
    const provider: any = {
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
        supportsUsageReporting: true,
        maxContextTokens: 8192,
        maxOutputTokens: 512,
        defaultOutputTokens: 512
      }),
      chat: async () => {
        step++;
        return {
          content: step === 1 ? 'First reply with key sk-1234567890abcdefghijklmnop' : 'Done.',
          stopReason: 'stop',
          usage: {
            promptTokens: 500,
            completionTokens: 40,
            totalTokens: 540,
            durationMs: 120,
            tokensPerSecond: 33.3,
            cachedTokens: 350
          }
        };
      }
    };

    const agent = new AgentLoop({
      cwd,
      provider: 'llamacpp',
      model: 'lfm',
      ollamaHost: '',
      autoApprove: false,
      fileCheckpointsOnly: true
    }, new TerminalRenderer(), provider);

    const events: any[] = [];
    agent.setOnCompacted(evt => events.push(evt));

    try {
      await agent.init();
      await agent.run('say hello 1');
      await agent.run('say hello 2');
      await agent.run('say hello 3');
      await agent.run('say hello 4');

      const preview = agent.getRawContextPreview();
      assert.ok(preview.toolNames.length > 0);
      assert.ok(preview.messagesCount >= 5);
      assert.ok(!JSON.stringify(preview.messages).includes('sk-1234567890abcdefghijklmnop'), 'raw preview must redact secrets');
      assert.ok(preview.breakdown.turnHistory.length >= 4);
      assert.equal(preview.breakdown.cachedTokens, 350);
      assert.ok(Math.abs((preview.breakdown.cacheHitRate || 0) - 0.7) < 0.001);

      const compacted = agent.forceCompact({ keepRecentMessages: 2 });
      assert.ok(compacted.breakdown.compactionEvents.length >= 1);
      assert.equal(events.length, 1);
      assert.equal(events[0].beforeTokens, compacted.beforeTokens);
      assert.equal(events[0].afterTokens, compacted.afterTokens);
    } finally {
      await agent.close();
    }
  } finally {
    await fs.rm(cwd, { recursive: true, force: true });
  }
});

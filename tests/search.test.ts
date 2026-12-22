import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { spawnSync } from 'node:child_process';
import { searchCodeFallback, isBinaryBuffer } from '../src/tools/search.js';
import { searchCodeTool } from '../src/tools/search.js';
import { AgentContext } from '../src/types.js';

test('Code Search - fallback implementation correctly matches tokens and line numbers', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-search-test-'));

  try {
    await fs.mkdir(path.join(tmpDir, 'src'), { recursive: true });
    await fs.writeFile(
      path.join(tmpDir, 'src', 'calc.ts'),
      'export function add(a: number, b: number): number {\n  // Target function\n  return a + b;\n}\n',
      'utf8'
    );
    await fs.writeFile(
      path.join(tmpDir, 'src', 'other.ts'),
      'export const PI = 3.14159;\n',
      'utf8'
    );

    const matches = await searchCodeFallback('add', tmpDir, tmpDir);
    assert.ok(matches.length > 0, 'Should find matches in calc.ts');
    assert.ok(matches.some(m => m.includes('calc.ts:1: export function add')));

    const noMatches = await searchCodeFallback('NON_EXISTENT_SYMBOL_XYZ', tmpDir, tmpDir);
    assert.equal(noMatches.length, 0);
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
});

test('Code Search - safely skips binary files and respects gitignore', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-bin-search-'));

  try {
    // Write binary buffer with null bytes
    const binaryData = Buffer.from([0x00, 0x01, 0x02, 0x48, 0x65, 0x6c, 0x6c, 0x6f]);
    assert.equal(isBinaryBuffer(binaryData), true);

    await fs.writeFile(path.join(tmpDir, 'binary.dat'), binaryData);
    await fs.writeFile(path.join(tmpDir, 'text.txt'), 'Hello world in text\n');

    const ctx: AgentContext = {
      cwd: tmpDir,
      autoApprove: true,
      model: 'qwen2.5-coder:7b',
      ollamaHost: 'http://127.0.0.1:11434'
    };

    const res = await searchCodeTool.execute({ pattern: 'Hello' }, ctx);
    assert.equal(res.isError, undefined);
    assert.ok(res.result.includes('text.txt:1: Hello world in text'));
    // Must NOT match inside binary file
    assert.ok(!res.result.includes('binary.dat'));

    // Test glob pattern handling (*.txt)
    const globRes = await searchCodeTool.execute({ pattern: '*.txt' }, ctx);
    assert.equal(globRes.isError, undefined);
    assert.ok(globRes.result.includes('text.txt'));

    // Test unambiguous 0 matches diagnostic
    const zeroRes = await searchCodeTool.execute({ pattern: 'NonExistentWord123' }, ctx);
    assert.equal(zeroRes.isError, undefined);
    assert.ok(zeroRes.result.includes('0 matches found for pattern'));
    assert.ok(zeroRes.result.includes('The query executed properly'));
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
});

test('Code Search - single-file path search (matching lines, regex, literal fallback, 0 matches)', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-single-file-'));

  try {
    const relFile = 'windows/src/core/protocol.cpp';
    const fullFile = path.join(tmpDir, relFile);
    await fs.mkdir(path.dirname(fullFile), { recursive: true });
    await fs.writeFile(
      fullFile,
      [
        'void Protocol::init() {',
        '  // packet header v1',
        '  handlePacket(42);',
        '  parse(foo(bar[baz);',
        '  return;',
        '}',
        ''
      ].join('\n'),
      'utf8'
    );
    // Sibling file with same token must NOT be matched when targeting single file
    await fs.writeFile(
      path.join(tmpDir, 'windows/src/core/other.cpp'),
      'void handlePacket(0); // should not appear\n',
      'utf8'
    );

    const ctx: AgentContext = {
      cwd: tmpDir,
      autoApprove: true,
      model: 'qwen2.5-coder:7b',
      ollamaHost: 'http://127.0.0.1:11434'
    };

    // 1. JS fallback: literal / line numbers / workspace-relative path format
    const fbMatches = await searchCodeFallback('handlePacket', fullFile, tmpDir);
    assert.deepEqual(fbMatches, [
      'windows/src/core/protocol.cpp:3: handlePacket(42);'
    ]);

    // 2. Tool (ripgrep or fallback): matching lines + first match preserved
    const toolMatches = await searchCodeTool.execute({ pattern: 'Protocol', path: relFile }, ctx);
    assert.equal(toolMatches.isError, undefined);
    assert.ok(toolMatches.result.includes('windows/src/core/protocol.cpp:1: void Protocol::init() {'));
    assert.ok(!toolMatches.result.includes('other.cpp'));

    // 3. Single-file case-insensitive regex search (fallback + tool)
    const fbRegex = await searchCodeFallback('packet.*\\(\\d+\\)', fullFile, tmpDir);
    assert.deepEqual(fbRegex, [
      'windows/src/core/protocol.cpp:3: handlePacket(42);'
    ]);
    const toolRegex = await searchCodeTool.execute({ pattern: 'PACKET.*\\(\\d+\\)', path: relFile }, ctx);
    assert.equal(toolRegex.isError, undefined);
    assert.ok(toolRegex.result.includes('windows/src/core/protocol.cpp:3: handlePacket(42);'));
    assert.ok(!toolRegex.result.includes('other.cpp'));

    // 4. Single-file invalid regex falls back to literal match (fallback + tool)
    const fbInvalidRegex = await searchCodeFallback('foo(bar[baz', fullFile, tmpDir);
    assert.deepEqual(fbInvalidRegex, [
      'windows/src/core/protocol.cpp:4: parse(foo(bar[baz);'
    ]);
    const toolInvalidRegex = await searchCodeTool.execute({ pattern: 'foo(bar[baz', path: relFile }, ctx);
    assert.equal(toolInvalidRegex.isError, undefined);
    assert.ok(toolInvalidRegex.result.includes('windows/src/core/protocol.cpp:4: parse(foo(bar[baz);'));

    // 5. Single-file zero matches (fallback + tool)
    const fbZero = await searchCodeFallback('DOES_NOT_EXIST_999', fullFile, tmpDir);
    assert.deepEqual(fbZero, []);
    const toolZero = await searchCodeTool.execute({ pattern: 'DOES_NOT_EXIST_999', path: relFile }, ctx);
    assert.equal(toolZero.isError, undefined);
    assert.ok(toolZero.result.includes('0 matches found for pattern "DOES_NOT_EXIST_999"'));
    assert.ok(toolZero.result.includes(`in path "${relFile}"`));
    assert.ok(toolZero.result.includes('The query executed properly'));
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
});

test('Code Search - single-file binary skip, gitignore bypass, glob filter, and 100-match cap', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-single-edge-'));

  try {
    const ctx: AgentContext = {
      cwd: tmpDir,
      autoApprove: true,
      model: 'qwen2.5-coder:7b',
      ollamaHost: 'http://127.0.0.1:11434'
    };

    // Binary file explicitly targeted (NUL in first 1024 bytes)
    const binPath = path.join(tmpDir, 'payload.bin');
    await fs.writeFile(binPath, Buffer.from([0x00, 0x01, 0x48, 0x65, 0x6c, 0x6c, 0x6f, 0x0a]));

    const fbBin = await searchCodeFallback('Hello', binPath, tmpDir);
    assert.deepEqual(fbBin, []);
    const toolBin = await searchCodeTool.execute({ pattern: 'Hello', path: 'payload.bin' }, ctx);
    assert.equal(toolBin.isError, undefined);
    assert.ok(toolBin.result.includes('0 matches found for pattern "Hello"'));
    assert.ok(!toolBin.result.includes('payload.bin:'));

    // Binary file with NUL byte after offset 1024 (ripgrep reports "binary file matches")
    const hasRg = spawnSync('rg', ['--version'], { stdio: 'ignore' }).status === 0;
    if (hasRg) {
      const lateBinPath = path.join(tmpDir, 'late-nul.bin');
      const lateBuf = Buffer.concat([
        Buffer.from('Hello before nul\n' + 'A'.repeat(1200)),
        Buffer.from([0x00]),
        Buffer.from('Hello after nul\n')
      ]);
      await fs.writeFile(lateBinPath, lateBuf);
      const toolLateBin = await searchCodeTool.execute({ pattern: 'Hello', path: 'late-nul.bin' }, ctx);
      assert.equal(toolLateBin.isError, undefined);
      assert.ok(toolLateBin.result.includes('0 matches found for pattern "Hello"'));
      assert.ok(!toolLateBin.result.includes('late-nul.bin:'));
    }

    // Gitignored file explicitly targeted must still be searched
    await fs.writeFile(path.join(tmpDir, '.gitignore'), 'ignored.txt\n', 'utf8');
    const ignoredPath = path.join(tmpDir, 'ignored.txt');
    await fs.writeFile(ignoredPath, 'secret needle line\n', 'utf8');

    const fbIgnored = await searchCodeFallback('needle', ignoredPath, tmpDir);
    assert.deepEqual(fbIgnored, ['ignored.txt:1: secret needle line']);
    const toolIgnored = await searchCodeTool.execute({ pattern: 'needle', path: 'ignored.txt' }, ctx);
    assert.equal(toolIgnored.isError, undefined);
    assert.ok(toolIgnored.result.includes('ignored.txt:1: secret needle line'));

    // Glob pattern mismatch vs match on single file
    const globMismatchFb = await searchCodeFallback('*.ts', ignoredPath, tmpDir, 100, '*.ts');
    assert.deepEqual(globMismatchFb, []);
    const globMismatchTool = await searchCodeTool.execute({ pattern: '*.ts', path: 'ignored.txt' }, ctx);
    assert.equal(globMismatchTool.isError, undefined);
    assert.ok(globMismatchTool.result.includes('0 matches found for pattern "*.ts"'));

    const globMatchTool = await searchCodeTool.execute({ pattern: '*.txt', path: 'ignored.txt' }, ctx);
    assert.equal(globMatchTool.isError, undefined);
    assert.ok(globMatchTool.result.includes('ignored.txt:1: secret needle line'));

    // 100-match cap on single file
    const manyLines = Array.from({ length: 130 }, (_, i) => `match_token line ${i + 1}`).join('\n');
    const bigFile = path.join(tmpDir, 'many.txt');
    await fs.writeFile(bigFile, manyLines, 'utf8');

    const fbCap = await searchCodeFallback('match_token', bigFile, tmpDir, 100);
    assert.equal(fbCap.length, 101);
    assert.ok(fbCap[0].startsWith('many.txt:1: match_token line 1'));
    assert.ok(fbCap[100].includes('Truncated at 100 matches'));

    const toolCap = await searchCodeTool.execute({ pattern: 'match_token', path: 'many.txt' }, ctx);
    assert.equal(toolCap.isError, undefined);
    const outLines = toolCap.result.split('\n');
    // Header line + 100 matches + truncation notice
    assert.equal(outLines.length, 102);
    assert.ok(outLines[1].includes('many.txt:1: match_token line 1'));
    assert.ok(outLines[101].toLowerCase().includes('truncated at 100 matches'));
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
});

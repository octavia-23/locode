import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import {
  buildPleArgs,
  findStandalonePleTable,
  hasExplicitPleFlag,
  supportsPleFlag,
} from '../desktop/ple.js'
import { parseServerCapabilities } from '../desktop/local.js'

function makeGguf(payload = 'engram-data'): Buffer {
  const header = Buffer.alloc(8)
  header.write('GGUF', 0, 'ascii')
  header.writeUInt32LE(3, 4)
  return Buffer.concat([header, Buffer.from(payload)])
}

async function withTempDir(
  t: { after: (fn: () => void | Promise<void>) => void },
  fn: (dir: string) => Promise<void>,
): Promise<void> {
  const dir = await mkdtemp(join(tmpdir(), 'locode-ple-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  await fn(dir)
}

test('findStandalonePleTable finds exact matching sibling *-engram-*.gguf', async (t) => {
  await withTempDir(t, async (dir) => {
    const modelPath = join(dir, 'Spark-4B-Q4_K_M.gguf')
    const tablePath = join(dir, 'Spark-4B-Q4_K_M-engram-Q8_0.gguf')
    const content = makeGguf('table-bytes')
    await writeFile(modelPath, makeGguf('model'))
    await writeFile(tablePath, content)

    const found = await findStandalonePleTable(modelPath)
    assert.ok(found)
    assert.equal(found.path, resolve(tablePath))
    assert.equal(found.sizeBytes, content.length)
  })
})

test('findStandalonePleTable handles model names containing -Engram-', async (t) => {
  await withTempDir(t, async (dir) => {
    const modelPath = join(dir, 'Llama-Engram-8B-Q4_K_M.gguf')
    const tablePath = join(dir, 'Llama-Engram-8B-engram-Q8_0.gguf')
    await writeFile(modelPath, makeGguf('model'))
    await writeFile(tablePath, makeGguf('engram-table'))

    const found = await findStandalonePleTable(modelPath)
    assert.ok(found)
    assert.equal(found.path, resolve(tablePath))
  })
})

test('findStandalonePleTable matches quant-stripped stem and prefers exact stem match', async (t) => {
  await withTempDir(t, async (dir) => {
    const modelPath = join(dir, 'Qwen4-30B-A3B-UD-Q4_K_XL.gguf')
    const sharedTable = join(dir, 'Qwen4-30B-A3B-engram-IQ4_XS.gguf')
    const exactTable = join(dir, 'Qwen4-30B-A3B-UD-Q4_K_XL-engram-Q8_0.gguf')
    await writeFile(modelPath, makeGguf('model'))
    await writeFile(sharedTable, makeGguf('shared'))

    const sharedMatch = await findStandalonePleTable(modelPath)
    assert.ok(sharedMatch)
    assert.equal(sharedMatch.path, resolve(sharedTable))

    await writeFile(exactTable, makeGguf('exact-table'))
    const exactMatch = await findStandalonePleTable(modelPath)
    assert.ok(exactMatch)
    assert.equal(exactMatch.path, resolve(exactTable))
  })
})

test('findStandalonePleTable strips split-shard suffix when matching model stem', async (t) => {
  await withTempDir(t, async (dir) => {
    const modelPath = join(dir, 'Qwen4-30B-A3B-Q4_K_M-00001-of-00002.gguf')
    const tablePath = join(dir, 'Qwen4-30B-A3B-engram-Q4_0.gguf')
    await writeFile(modelPath, makeGguf('shard1'))
    await writeFile(tablePath, makeGguf('engram-shard'))

    const found = await findStandalonePleTable(modelPath)
    assert.ok(found)
    assert.equal(found.path, resolve(tablePath))
  })
})

test('findStandalonePleTable discovers matching table inside engram/ subdirectory', async (t) => {
  await withTempDir(t, async (dir) => {
    const modelPath = join(dir, 'Gemma4-31B-Q4_K_M.gguf')
    const engramDir = join(dir, 'engram')
    const tablePath = join(engramDir, 'Gemma4-31B-engram-Q8_0.gguf')
    await mkdir(engramDir)
    await writeFile(modelPath, makeGguf('model'))
    await writeFile(tablePath, makeGguf('subdir-table'))

    const found = await findStandalonePleTable(modelPath)
    assert.ok(found)
    assert.equal(found.path, resolve(tablePath))
  })
})

test('findStandalonePleTable prefers sibling match over engram/ subdir on equal stem rank', async (t) => {
  await withTempDir(t, async (dir) => {
    const modelPath = join(dir, 'Gemma4-31B-Q4_K_M.gguf')
    const siblingPath = join(dir, 'Gemma4-31B-engram-Q8_0.gguf')
    const engramDir = join(dir, 'engram')
    const subdirPath = join(engramDir, 'Gemma4-31B-engram-Q8_0.gguf')
    await mkdir(engramDir)
    await writeFile(modelPath, makeGguf('model'))
    await writeFile(siblingPath, makeGguf('sibling'))
    await writeFile(subdirPath, makeGguf('subdir'))

    const found = await findStandalonePleTable(modelPath)
    assert.ok(found)
    assert.equal(found.path, resolve(siblingPath))
  })
})

test('findStandalonePleTable ignores unrelated models, variant/quant mismatches, and temp/corrupt files', async (t) => {
  await withTempDir(t, async (dir) => {
    const modelPath = join(dir, 'Qwen-7B-Q4_K_M.gguf')
    await writeFile(modelPath, makeGguf('model'))
    await mkdir(join(dir, 'engram'))

    // Unrelated model, prefix collision, variant mismatch, different quant
    await writeFile(join(dir, 'Other-7B-engram-Q8_0.gguf'), makeGguf('other'))
    await writeFile(join(dir, 'Qwen-70B-engram-Q8_0.gguf'), makeGguf('70b'))
    await writeFile(join(dir, 'Qwen-7B-Instruct-engram-Q8_0.gguf'), makeGguf('instruct'))
    await writeFile(join(dir, 'Qwen-7B-Q8_0-engram-f16.gguf'), makeGguf('wrong-quant'))
    // Partial / temp / hidden files
    await writeFile(join(dir, 'Qwen-7B-engram-Q8_0.gguf.part'), makeGguf('part'))
    await writeFile(join(dir, 'Qwen-7B-engram-Q8_0.gguf.tmp'), makeGguf('tmp'))
    await writeFile(join(dir, 'Qwen-7B-engram-Q8_0.part.gguf'), makeGguf('part-gguf'))
    await writeFile(join(dir, '.Qwen-7B-engram-Q8_0.gguf'), makeGguf('hidden'))
    await writeFile(join(dir, 'engram', 'Qwen-7B-engram-Q8_0.gguf.download'), makeGguf('dl'))
    // Empty and non-GGUF corrupt files
    await writeFile(join(dir, 'Qwen-7B-engram-empty.gguf'), Buffer.alloc(0))
    await writeFile(join(dir, 'Qwen-7B-engram-corrupt.gguf'), 'not-a-valid-gguf-header')

    assert.equal(await findStandalonePleTable(modelPath), undefined)
  })
})

test('findStandalonePleTable returns undefined when passed an engram file or unsafe input', async (t) => {
  await withTempDir(t, async (dir) => {
    const engramPath = join(dir, 'Spark-4B-engram-Q8_0.gguf')
    await writeFile(engramPath, makeGguf('engram'))

    assert.equal(await findStandalonePleTable(engramPath), undefined)
    assert.equal(await findStandalonePleTable(''), undefined)
    assert.equal(await findStandalonePleTable('   '), undefined)
    assert.equal(await findStandalonePleTable(join(dir, 'bad\0name.gguf')), undefined)
    assert.equal(await findStandalonePleTable(join(dir, 'not-a-model.bin')), undefined)
  })
})

test('findStandalonePleTable rejects symlinked engram/ directory pointing outside model dir', async (t) => {
  await withTempDir(t, async (root) => {
    const modelDir = join(root, 'models')
    const outsideDir = join(root, 'outside')
    await mkdir(modelDir)
    await mkdir(outsideDir)

    const modelPath = join(modelDir, 'Spark-4B-Q4_K_M.gguf')
    await writeFile(modelPath, makeGguf('model'))
    await writeFile(join(outsideDir, 'Spark-4B-engram-Q8_0.gguf'), makeGguf('outside-secret'))

    const linkType = process.platform === 'win32' ? 'junction' : 'dir'
    await symlink(outsideDir, join(modelDir, 'engram'), linkType)

    assert.equal(await findStandalonePleTable(modelPath), undefined)
  })
})

test('findStandalonePleTable rejects symlinked table file', async (t) => {
  await withTempDir(t, async (root) => {
    const modelDir = join(root, 'models')
    const outsideDir = join(root, 'outside')
    await mkdir(modelDir)
    await mkdir(outsideDir)

    const modelPath = join(modelDir, 'Spark-4B-Q4_K_M.gguf')
    const targetPath = join(outsideDir, 'Spark-4B-engram-Q8_0.gguf')
    await writeFile(modelPath, makeGguf('model'))
    await writeFile(targetPath, makeGguf('outside-table'))

    try {
      await symlink(targetPath, join(modelDir, 'Spark-4B-engram-Q8_0.gguf'), 'file')
    } catch (err: unknown) {
      const code = (err as NodeJS.ErrnoException)?.code
      if (process.platform === 'win32' && (code === 'EPERM' || code === 'EACCES')) {
        t.skip('Windows file symlinks require Developer Mode or elevation')
        return
      }
      throw err
    }

    assert.equal(await findStandalonePleTable(modelPath), undefined)
  })
})

test('supportsPleFlag detects --ple accurately without false positives', () => {
  assert.equal(supportsPleFlag('  --ple FNAME                  path to PLE table'), true)
  assert.equal(supportsPleFlag('  --ple=PATH'), true)
  assert.equal(supportsPleFlag('[--ple FILE]'), true)
  assert.equal(supportsPleFlag('--ple'), true)
  assert.equal(supportsPleFlag('options: -c N, --ple FNAME, -ngl N'), true)

  assert.equal(supportsPleFlag(''), false)
  assert.equal(supportsPleFlag('  --ple-mode MODE'), false)
  assert.equal(supportsPleFlag('  --please-enable'), false)
  assert.equal(supportsPleFlag('  --no-ple'), false)
  assert.equal(supportsPleFlag('  --ctx-size N\n  --flash-attn on'), false)
})

test('hasExplicitPleFlag and buildPleArgs deduplicate and fail closed cleanly', () => {
  assert.equal(hasExplicitPleFlag(undefined), false)
  assert.equal(hasExplicitPleFlag([]), false)
  assert.equal(hasExplicitPleFlag(['-c', '8192']), false)
  assert.equal(hasExplicitPleFlag(['--ple-mode', 'auto']), false)
  assert.equal(hasExplicitPleFlag(['--', '--ple', '/ignored.gguf']), false)
  assert.equal(hasExplicitPleFlag(['--ple', '/custom.gguf']), true)
  assert.equal(hasExplicitPleFlag(['--ple=/custom.gguf']), true)

  const plePath = '/models/Spark-4B-engram-Q8_0.gguf'
  assert.deepEqual(buildPleArgs(plePath), ['--ple', plePath])
  assert.deepEqual(buildPleArgs(plePath, ['-c', '8192']), ['--ple', plePath])
  assert.deepEqual(buildPleArgs(plePath, ['--', '--ple']), ['--ple', plePath])
  assert.deepEqual(buildPleArgs(plePath, ['--ple', '/override.gguf']), [])
  assert.deepEqual(buildPleArgs(plePath, ['--ple=/override.gguf']), [])
  assert.deepEqual(buildPleArgs(plePath, [], false), [])
  assert.deepEqual(buildPleArgs(undefined, []), [])
  assert.deepEqual(buildPleArgs('', []), [])
  assert.deepEqual(buildPleArgs('   ', []), [])
  assert.deepEqual(buildPleArgs('-flag-like.gguf', []), [])
  assert.deepEqual(buildPleArgs('/bad\0path.gguf', []), [])
})

test('parseServerCapabilities advertises ple only for exact --ple flag', () => {
  assert.equal(parseServerCapabilities('  --ple FNAME   path to PLE table').ple, true)
  assert.equal(parseServerCapabilities('  --please-enable   unrelated').ple, false)
  assert.equal(parseServerCapabilities('  --ple-mode auto').ple, false)
})

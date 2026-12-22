import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, mkdir, rm, readFile, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { listFiles, readCode, saveSnapshot, restoreSnapshot } from '../desktop/workspace.js'
import { tune } from '../desktop/calibration.js'

test('workspace reads nested project text and refuses traversal and binary previews', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'locode-read-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  await mkdir(join(root, 'src'))
  await writeFile(join(root, 'src', 'hello.ts'), 'hello')
  await writeFile(join(root, 'data.bin'), Buffer.from([0, 1]))
  assert.deepEqual(
    (await listFiles(root, '.', 'HELLO')).entries.map((e) => e.path),
    ['src/hello.ts'],
  )
  assert.equal((await readCode(root, 'src/hello.ts')).text, 'hello')
  await assert.rejects(readCode(root, 'data.bin'), /Binary/)
  await assert.rejects(listFiles(root, '..'))
})

for (const before of [null, 'original\r\n']) {
  test(
    'undo and redo protect newer edits for ' + (before === null ? 'created' : 'changed') + ' files',
    async (t) => {
      const root = await mkdtemp(join(tmpdir(), 'locode-history-'))
      t.after(() => rm(root, { recursive: true, force: true }))
      const name = 'hello.ts'
      const file = join(root, name)
      await writeFile(file, 'after')
      const id = await saveSnapshot(root, { root, name, before, after: 'after' })
      assert.ok(id)
      await assert.rejects(restoreSnapshot(root, tmpdir(), id, false), /different project/)
      await restoreSnapshot(root, root, id, false)
      if (before === null) await assert.rejects(readFile(file), /ENOENT/)
      else assert.equal(await readFile(file, 'utf8'), before)
      await restoreSnapshot(root, root, id, true)
      assert.equal(await readFile(file, 'utf8'), 'after')
      await writeFile(file, 'other')
      await assert.rejects(restoreSnapshot(root, root, id, false), /changed/)
      assert.equal(await readFile(file, 'utf8'), 'other')
    },
  )
}

test('auto mode uses both prompt and generation speed and rejects missing timings', () => {
  assert.equal(tune(238, 23.9).fast, true)
  assert.equal(tune(500, 12).fast, true)
  assert.equal(tune(900, 45).fast, false)
  assert.throws(() => tune(NaN, 0))
})

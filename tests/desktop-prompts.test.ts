import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  deletePromptTemplate,
  duplicatePromptTemplate,
  listPromptTemplates,
  renderPromptTemplate,
  savePromptTemplate,
  togglePinPromptTemplate,
} from '../desktop/prompts.js'

async function makeTempDir(prefix: string, t: { after: (fn: () => Promise<void>) => void }) {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  t.after(() => rm(dir, { recursive: true, force: true }))
  return dir
}

test('prompts store exposes built-ins, protects them from edit/delete, and supports pin/duplicate', async (t) => {
  const data = await makeTempDir('locode-prompts-', t)

  const initial = await listPromptTemplates(data)
  assert.ok(initial.length >= 6)
  assert.ok(initial.every((p) => p.builtIn))
  assert.ok(initial.some((p) => p.id === 'builtin-explain-code'))

  // Built-in templates cannot be deleted or overwritten directly
  await assert.rejects(deletePromptTemplate(data, 'builtin-explain-code'), /cannot be deleted/i)
  await assert.rejects(
    savePromptTemplate(data, {
      id: 'builtin-explain-code',
      title: 'Hack',
      content: 'Nope',
    }),
    /read-only/i,
  )

  // Pin toggle persists for built-ins
  const unpinned = await togglePinPromptTemplate(data, 'builtin-explain-code', false)
  assert.equal(unpinned.pinned, false)
  const afterUnpin = await listPromptTemplates(data)
  assert.equal(afterUnpin.find((p) => p.id === 'builtin-explain-code')?.pinned, false)

  // Duplicate creates editable user copy
  const copy = await duplicatePromptTemplate(data, 'builtin-review-bugs')
  assert.equal(copy.builtIn, false)
  assert.ok(copy.title.includes('(Copy)'))
  assert.equal(copy.category, 'Review')

  const deleted = await deletePromptTemplate(data, copy.id)
  assert.equal(deleted, true)
  assert.equal(await deletePromptTemplate(data, copy.id), false)
})

test('prompts store handles full CRUD, validation bounds, and corrupt-file recovery', async (t) => {
  const data = await makeTempDir('locode-prompts-crud-', t)

  // Corrupt JSON recovers gracefully to built-ins
  await mkdir(join(data, 'prompts'), { recursive: true })
  await writeFile(join(data, 'prompts', 'templates.json'), '{broken json', 'utf8')
  const recovered = await listPromptTemplates(data)
  assert.ok(recovered.length >= 6)

  // Validation guards
  await assert.rejects(savePromptTemplate(data, { title: '', content: 'ok' }), /title is required/i)
  await assert.rejects(savePromptTemplate(data, { title: 'ok', content: '   ' }), /content is required/i)
  await assert.rejects(
    savePromptTemplate(data, { title: 'x'.repeat(130), content: 'ok' }),
    /maximum length/i,
  )
  await assert.rejects(
    savePromptTemplate(data, { title: 'big', content: 'x'.repeat(33_000) }),
    /maximum length/i,
  )

  // Create -> update -> pin -> delete
  const created = await savePromptTemplate(data, {
    title: 'Perf audit',
    category: 'Architecture',
    description: 'Check memory and hot paths',
    content: 'Audit {{file}} in {{cwd}}:\n{{selection}}',
    pinned: false,
  })
  assert.equal(created.builtIn, false)
  assert.equal(created.category, 'Architecture')

  const updated = await savePromptTemplate(data, {
    id: created.id,
    title: 'Perf & memory audit',
    category: 'Debug',
    content: 'Check {{file}}',
  })
  assert.equal(updated.id, created.id)
  assert.equal(updated.title, 'Perf & memory audit')
  assert.equal(updated.category, 'Debug')

  const pinned = await togglePinPromptTemplate(data, created.id)
  assert.equal(pinned.pinned, true)
  const list = await listPromptTemplates(data)
  assert.ok(list.some((p) => p.id === created.id && p.pinned))
})

test('renderPromptTemplate substitutes known vars safely without recursive expansion', () => {
  const rendered = renderPromptTemplate(
    'File: {{file}} | CWD: {{ cwd }}\nSel:\n{{selection}}\nDiff:\n{{diff}}\nUnknown: {{env}}',
    {
      file: 'src/app.ts',
      cwd: 'C:\\repo',
      selection: '{{diff}} literal',
      diff: '+const x = 1',
    },
  )
  assert.equal(
    rendered,
    'File: src/app.ts | CWD: C:\\repo\nSel:\n{{diff}} literal\nDiff:\n+const x = 1\nUnknown: {{env}}',
  )
})

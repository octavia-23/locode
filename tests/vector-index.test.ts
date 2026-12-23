import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { LocalVectorIndex } from '../src/agent/vector-index.js';
import { semanticSearchTool } from '../src/tools/semantic-search.js';
import { allTools, toolRegistry } from '../src/tools/index.js';
import { isReadOnlyTool } from '../src/engine/turn-executor.js';

async function makeFixtureDir(t: test.TestContext): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'locode-vec-'));
  t.after(() => fs.rm(dir, { recursive: true, force: true }));
  return dir;
}

test('LocalVectorIndex reports 0 MB VRAM, accurate 1-based line ranges, and symbol names', async t => {
  const cwd = await makeFixtureDir(t);
  await fs.mkdir(path.join(cwd, 'src'), { recursive: true });
  await fs.writeFile(
    path.join(cwd, 'src', 'auth.ts'),
    [
      '// Authentication helpers',
      'export interface TokenClaims {',
      '  sub: string;',
      '  exp: number;',
      '}',
      '',
      'export function verifyRefreshToken(token: string): boolean {',
      '  return token.startsWith("rt_");',
      '}',
      '',
      'export function hashPasswordSalt(password: string): string {',
      '  return `salt:${password}`;',
      '}',
    ].join('\n'),
    'utf8'
  );

  const idx = new LocalVectorIndex(cwd);
  const status = await idx.indexWorkspace();
  assert.equal(status.vramUsageMb, 0);
  assert.equal(status.fileCount, 1);
  assert.ok(status.chunkCount >= 2);
  assert.equal(status.hasEmbeddings, false);
  assert.ok(status.indexBytes > 0);
  assert.ok(status.updatedAt);

  const hits = await idx.search('verify refresh token', { limit: 3 });
  assert.ok(hits.length > 0);
  assert.equal(hits[0].path, 'src/auth.ts');
  assert.equal(hits[0].symbol, 'verifyRefreshToken');
  assert.equal(hits[0].startLine, 7);
  assert.ok(hits[0].endLine >= 9);
  assert.ok(hits[0].lexicalScore > 0);
  assert.ok(hits[0].vectorScore > 0);
  assert.ok(hits[0].score > 0);
});

test('LocalVectorIndex strictly excludes secrets, .gitignore entries, binaries, and symlink escapes', async t => {
  const cwd = await makeFixtureDir(t);
  const outside = await makeFixtureDir(t);
  await fs.writeFile(path.join(outside, 'leak.ts'), 'export const SECRET_OUTSIDE_TOKEN = "escape_me";\n', 'utf8');

  await fs.writeFile(path.join(cwd, '.gitignore'), 'ignored-dir/\n*.generated.ts\n', 'utf8');
  await fs.mkdir(path.join(cwd, 'ignored-dir'), { recursive: true });
  await fs.writeFile(path.join(cwd, 'ignored-dir', 'skip.ts'), 'export const ignoredSecret = "xyz";\n', 'utf8');
  await fs.writeFile(path.join(cwd, 'types.generated.ts'), 'export const genMarker = "skip_gen";\n', 'utf8');
  await fs.writeFile(path.join(cwd, '.env'), 'API_KEY=super_secret_env_value\n', 'utf8');
  await fs.writeFile(path.join(cwd, '.env.production'), 'DB_PASSWORD=prod_secret_value\n', 'utf8');
  await fs.writeFile(path.join(cwd, 'server.key'), '-----BEGIN PRIVATE KEY-----\nSECRET\n', 'utf8');
  await fs.writeFile(path.join(cwd, 'credentials.json'), '{"client_secret":"topsecret"}\n', 'utf8');
  await fs.writeFile(path.join(cwd, 'binary.dat'), Buffer.from([0x00, 0x01, 0x02, 0x03, 0x41]));
  await fs.writeFile(path.join(cwd, 'safe.ts'), 'export function computeInvoiceTotal(items: number[]) { return items.reduce((a,b)=>a+b,0); }\n', 'utf8');

  // Attempt symlink escape (may throw EPERM on unprivileged Windows — handle gracefully)
  try {
    await fs.symlink(path.join(outside, 'leak.ts'), path.join(cwd, 'escape-link.ts'));
  } catch {}

  const idx = new LocalVectorIndex(cwd);
  const status = await idx.indexWorkspace();
  const indexedRaw = await fs.readFile(path.join(cwd, '.locode', 'search-index.json'), 'utf8');
  const indexedPaths = Object.keys(JSON.parse(indexedRaw).files).sort();
  assert.deepEqual(indexedPaths, ['safe.ts'], 'Only safe.ts should be indexed');
  assert.equal(status.fileCount, 1);

  for (const forbidden of ['super_secret_env_value', 'prod_secret_value', 'topsecret', 'ignoredSecret', 'skip_gen', 'escape_me']) {
    const hits = await idx.search(forbidden);
    assert.equal(hits.length, 0, `Forbidden content "${forbidden}" must never appear in index`);
  }

  // Also ensure persisted search-index.json itself never contains secret values
  const rawIndex = await fs.readFile(path.join(cwd, '.locode', 'search-index.json'), 'utf8');
  assert.ok(!rawIndex.includes('super_secret_env_value'));
  assert.ok(!rawIndex.includes('prod_secret_value'));
  assert.ok(!rawIndex.includes('topsecret'));
});

test('LocalVectorIndex performs incremental re-indexing, picks up edits, and prunes deletions', async t => {
  const cwd = await makeFixtureDir(t);
  const fileA = path.join(cwd, 'alpha.ts');
  const fileB = path.join(cwd, 'beta.ts');
  await fs.writeFile(fileA, 'export function alphaStable() { return 1; }\n', 'utf8');
  await fs.writeFile(fileB, 'export function betaTempMarker() { return 2; }\n', 'utf8');

  const idx = new LocalVectorIndex(cwd);
  const s1 = await idx.indexWorkspace();
  assert.equal(s1.fileCount, 2);

  // Re-index with no changes keeps updatedAt identical (no needless rewrite)
  const s2 = await idx.indexWorkspace();
  assert.equal(s2.updatedAt, s1.updatedAt, 'Unchanged workspace must not rewrite index');

  // Modify alpha and delete beta
  await fs.writeFile(fileA, 'export function alphaUpdatedQuantum() { return 99; }\n', 'utf8');
  await fs.unlink(fileB);
  const s3 = await idx.indexWorkspace();
  assert.equal(s3.fileCount, 1);

  assert.equal(
    (await idx.search('betaTempMarker')).some(h => h.path === 'beta.ts'),
    false,
    'Deleted file must be pruned'
  );
  assert.equal(
    (await idx.search('alphaStable')).some(h => h.snippet.includes('alphaStable')),
    false,
    'Old chunk must be replaced'
  );
  const updated = await idx.search('alphaUpdatedQuantum');
  assert.equal(updated.length, 1);
  assert.equal(updated[0].path, 'alpha.ts');

  // Reload from disk in a fresh instance
  const fresh = new LocalVectorIndex(cwd);
  await fresh.load();
  assert.equal(fresh.getStatus().fileCount, 1);
  assert.equal((await fresh.search('alphaUpdatedQuantum'))[0].path, 'alpha.ts');

  // Clear removes persisted index file
  await fresh.clear();
  assert.equal(fresh.getStatus().fileCount, 0);
  const exists = await fs.stat(path.join(cwd, '.locode', 'search-index.json')).catch(() => null);
  assert.equal(exists, null);
});

test('LocalVectorIndex recovers cleanly from corrupt or mismatched search-index.json', async t => {
  const cwd = await makeFixtureDir(t);
  await fs.mkdir(path.join(cwd, '.locode'), { recursive: true });
  await fs.writeFile(path.join(cwd, '.locode', 'search-index.json'), '{not valid json!!!', 'utf8');
  await fs.writeFile(path.join(cwd, 'ok.ts'), 'export const recoveredOk = true;\n', 'utf8');

  const idx = new LocalVectorIndex(cwd);
  await idx.load();
  assert.equal(idx.getStatus().fileCount, 0);

  const status = await idx.indexWorkspace();
  assert.equal(status.fileCount, 1);
  assert.equal((await idx.search('recoveredOk'))[0].path, 'ok.ts');

  // Mismatched cwd must be rejected
  await fs.writeFile(
    path.join(cwd, '.locode', 'search-index.json'),
    JSON.stringify({ version: 1, cwd: path.join(cwd, 'other-project'), updatedAt: 'now', hasEmbeddings: false, files: { 'x.ts': { mtimeMs: 1, size: 1, hash: 'a', chunkIds: [] } }, chunks: [] }),
    'utf8'
  );
  const reloaded = new LocalVectorIndex(cwd);
  await reloaded.load();
  assert.equal(reloaded.getStatus().fileCount, 0);
});

test('LocalVectorIndex ranks hybrid BM25 + sparse trigram cosine and supports pluggable embedder RRF fusion', async t => {
  const cwd = await makeFixtureDir(t);
  await fs.mkdir(path.join(cwd, 'src'), { recursive: true });
  await fs.writeFile(path.join(cwd, 'src', 'database.ts'), 'export function connectSqlitePool(url: string) { return { url, pool: 4 }; }\n', 'utf8');
  await fs.writeFile(path.join(cwd, 'src', 'renderer.ts'), 'export function drawTerminalTable(rows: string[]) { return rows.join("\\n"); }\n', 'utf8');
  await fs.writeFile(path.join(cwd, 'src', 'billing.ts'), 'export function calculateSubscriptionProration(days: number) { return days * 2; }\n', 'utf8');

  // Sparse offline ranking + pathPrefix filter
  const offline = new LocalVectorIndex(cwd);
  await offline.indexWorkspace();
  const dbHits = await offline.search('sqlite connection pool');
  assert.equal(dbHits[0].path, 'src/database.ts');
  const filtered = await offline.search('table', { pathPrefix: 'src/billing' });
  assert.equal(filtered.length, 0);

  // Pluggable dense embedder that maps "money charge" close to billing.ts
  const embedder = async (texts: string[]) =>
    texts.map(text => {
      if (/billing|proration|money|charge/i.test(text)) return [1, 0, 0];
      if (/sqlite|database/i.test(text)) return [0, 1, 0];
      return [0, 0, 1];
    });

  const dense = new LocalVectorIndex(cwd, {
    indexDir: path.join(cwd, '.locode-dense'),
    embedder,
  });
  const status = await dense.indexWorkspace();
  assert.equal(status.hasEmbeddings, true);
  assert.equal(status.vramUsageMb, 0);

  const semanticHits = await dense.search('money charge');
  assert.ok(semanticHits.length > 0);
  assert.equal(semanticHits[0].path, 'src/billing.ts', 'Dense embedder RRF fusion must surface conceptually matching file');
});

test('semantic_search tool is registered as read-only and executes cleanly', async t => {
  const cwd = await makeFixtureDir(t);
  await fs.writeFile(path.join(cwd, 'retry.ts'), 'export async function retryWithBackoff(fn: () => Promise<void>) { await fn(); }\n', 'utf8');

  assert.ok(allTools.some(tool => tool.name === 'semantic_search'));
  assert.equal(toolRegistry.get('semantic_search'), semanticSearchTool);
  assert.equal(isReadOnlyTool('semantic_search'), true);

  const ctx = { cwd, autoApprove: false, model: 'lfm', ollamaHost: '' };
  const empty = await semanticSearchTool.execute({ query: '' }, ctx);
  assert.equal(empty.isError, true);

  const res = await semanticSearchTool.execute({ query: 'retry backoff', limit: 3 }, ctx);
  assert.equal(Boolean(res.isError), false);
  assert.ok(res.result.includes('retry.ts:1-'));
  assert.ok(res.result.includes('retryWithBackoff'));
});

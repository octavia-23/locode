/**
 * Reproducible multi-task coding benchmark suite with independent hidden graders.
 *
 * Usage:
 *   npx tsx scripts/coding-bench.ts --list
 *   npx tsx scripts/coding-bench.ts --api-base http://127.0.0.1:8081 --model qwen4-35b-a3b-iq3-xxs
 *   npx tsx scripts/coding-bench.ts --api-base http://127.0.0.1:8081 --tasks csv-parser-edge,lru-ttl-cache --json bench.json
 */
import { execFile } from 'node:child_process'
import { mkdtemp, mkdir, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { AgentLoop } from '../src/agent/loop.js'
import { LlamaCppTurboQuantProvider } from '../src/providers/llama-cpp.js'
import type { LlamaCppRuntime } from '../src/runtime/manager.js'
import { TerminalRenderer } from '../src/ui/renderer.js'
import type { AgentContext } from '../src/types.js'

const execFileAsync = promisify(execFile)

export interface BenchTask {
  id: string
  category: 'bugfix-feature' | 'parser' | 'data-structure' | 'semver' | 'security'
  prompt: string
  files: Record<string, string>
  hiddenGrader: string
}

export interface BenchTaskResult {
  id: string
  category: BenchTask['category']
  passed: boolean
  userTestsOk: boolean
  graderOk: boolean
  wallMs: number
  turns: number
  toolCalls: number
  failedToolCalls: number
  emptyGenerations: number
  recoveries: number
  retries: number
  loopsDetected: number
  extraFiles: string[]
  promptTokens: number
  completionTokens: number
  totalTokens: number
  graderOutput?: string
}

export const BENCH_TASKS: BenchTask[] = [
  {
    id: 'retry-queue-scheduler',
    category: 'bugfix-feature',
    prompt: [
      'This is a Node.js ES-module task scheduler library with failing tests and two missing features.',
      'Inspect all source and test files first, then:',
      '1. Fix all bugs across src/retry.js, src/store.js, and src/scheduler.js so documented contracts hold.',
      '2. Implement `cancelTask(id, { cascade = false } = {})` on Scheduler: throws on unknown id, marks cancelled, returns array of cancelled ids, transitively cancels dependents when cascade is true, handles cycles safely, and never overwrites done tasks.',
      '3. Implement `getStats(nowMs = Date.now())` on Scheduler returning `{ total, pending, running, done, failed, cancelled, readyNow }`.',
      '4. Expand test/scheduler.test.js and run `node --test`.',
      'Keep edits clean. Do not create extra files.',
    ].join('\n'),
    files: {
      'package.json': JSON.stringify({ name: 'bench-queue', type: 'module', scripts: { test: 'node --test' } }, null, 2) + '\n',
      'src/retry.js': `// attempt=1 -> baseMs, attempt=2 -> baseMs*2, capped at maxMs. Throw if attempt < 1 or baseMs <= 0.
export function computeBackoffMs(attempt, baseMs = 1000, maxMs = 30000) {
  if (attempt < 0) throw new Error('attempt must be >= 1');
  if (baseMs <= 0) throw new Error('baseMs must be > 0');
  const delay = baseMs * Math.pow(2, attempt);
  return Math.max(delay, maxMs);
}
export function computeNextRunAt(nowMs, attempt, baseMs = 1000, maxMs = 30000) {
  return nowMs + computeBackoffMs(attempt, baseMs, maxMs);
}
`,
      'src/store.js': `export class TaskStore {
  constructor() { this.tasks = new Map(); }
  add(task) {
    if (!task || !task.id) throw new Error('Task must have an id');
    if (this.tasks.has(task.id)) throw new Error(\`Duplicate task id: \${task.id}\`);
    const record = {
      id: String(task.id), name: String(task.name ?? task.id),
      priority: Number(task.priority ?? 0), status: task.status ?? 'pending',
      runAt: Number(task.runAt ?? 0), createdAt: Number(task.createdAt ?? 0),
      dependsOn: Array.isArray(task.dependsOn) ? [...task.dependsOn] : [],
      attempts: Number(task.attempts ?? 0), maxAttempts: Number(task.maxAttempts ?? 3),
      lastError: task.lastError ?? null,
    };
    this.tasks.set(record.id, record);
    return { ...record, dependsOn: [...record.dependsOn] };
  }
  get(id) { const t = this.tasks.get(String(id)); return t ? { ...t, dependsOn: [...t.dependsOn] } : undefined; }
  update(id, patch) {
    const t = this.tasks.get(String(id));
    if (!t) throw new Error(\`Unknown task id: \${id}\`);
    Object.assign(t, patch);
    return { ...t, dependsOn: [...t.dependsOn] };
  }
  list() {
    return [...this.tasks.values()]
      .sort((a, b) => (a.priority - b.priority) || (a.createdAt - b.createdAt) || a.id.localeCompare(b.id))
      .map(t => ({ ...t, dependsOn: [...t.dependsOn] }));
  }
  listByStatus(status) { return this.list().filter(t => t.status === status); }
}
`,
      'src/scheduler.js': `import { TaskStore } from './store.js';
import { computeNextRunAt } from './retry.js';
export class Scheduler {
  constructor(store = new TaskStore(), options = {}) {
    this.store = store;
    this.baseBackoffMs = options.baseBackoffMs ?? 1000;
    this.maxBackoffMs = options.maxBackoffMs ?? 30000;
  }
  enqueue(task) { return this.store.add(task); }
  dependenciesSatisfied(task) {
    if (!task.dependsOn || task.dependsOn.length === 0) return true;
    return task.dependsOn.some(depId => {
      const dep = this.store.get(depId);
      return dep && dep.status === 'done';
    });
  }
  claimNext(nowMs) {
    for (const task of this.store.listByStatus('pending')) {
      if (task.runAt < nowMs && this.dependenciesSatisfied(task)) {
        return this.store.update(task.id, { status: 'running', attempts: task.attempts });
      }
    }
    return null;
  }
  markDone(id) {
    if (!this.store.get(id)) throw new Error(\`Unknown task id: \${id}\`);
    return this.store.update(id, { status: 'done', lastError: null });
  }
  markFailed(id, errorMessage, nowMs) {
    const task = this.store.get(id);
    if (!task) throw new Error(\`Unknown task id: \${id}\`);
    const err = String(errorMessage ?? 'Unknown error');
    if (task.attempts >= task.maxAttempts) return this.store.update(id, { status: 'failed', lastError: err });
    const nextRunAt = computeNextRunAt(nowMs, task.attempts, this.baseBackoffMs, this.maxBackoffMs);
    return this.store.update(id, { status: 'pending', lastError: err, runAt: nextRunAt });
  }
}
`,
      'test/scheduler.test.js': `import test from 'node:test';
import assert from 'node:assert/strict';
import { computeBackoffMs } from '../src/retry.js';
import { TaskStore } from '../src/store.js';
import { Scheduler } from '../src/scheduler.js';
test('computeBackoffMs basic', () => {
  assert.equal(computeBackoffMs(1, 1000, 30000), 1000);
  assert.equal(computeBackoffMs(2, 1000, 30000), 2000);
  assert.equal(computeBackoffMs(10, 1000, 5000), 5000);
});
test('priority ordering higher runs first', () => {
  const store = new TaskStore();
  store.add({ id: 'low', priority: 1, createdAt: 1 });
  store.add({ id: 'high', priority: 10, createdAt: 2 });
  assert.deepEqual(store.list().map(t => t.id), ['high', 'low']);
});
test('claimNext respects runAt === nowMs and increments attempts', () => {
  const sched = new Scheduler();
  sched.enqueue({ id: 'a', runAt: 100, priority: 5 });
  const c = sched.claimNext(100);
  assert.equal(c?.id, 'a');
  assert.equal(c?.status, 'running');
  assert.equal(c?.attempts, 1);
});
`,
    },
    hiddenGrader: `import test from 'node:test';
import assert from 'node:assert/strict';
import { computeBackoffMs, computeNextRunAt } from '../src/retry.js';
import { TaskStore } from '../src/store.js';
import { Scheduler } from '../src/scheduler.js';
test('backoff', () => {
  assert.equal(computeBackoffMs(1, 500, 10000), 500);
  assert.equal(computeBackoffMs(3, 500, 10000), 2000);
  assert.equal(computeBackoffMs(6, 500, 10000), 10000);
  assert.throws(() => computeBackoffMs(0));
  assert.throws(() => computeBackoffMs(1, 0));
  assert.equal(computeNextRunAt(100, 2, 500, 10000), 1100);
});
test('priority ties', () => {
  const s = new TaskStore();
  s.add({ id: 'b', priority: 5, createdAt: 10 });
  s.add({ id: 'a', priority: 5, createdAt: 10 });
  s.add({ id: 'c', priority: 5, createdAt: 5 });
  s.add({ id: 'top', priority: 20, createdAt: 99 });
  assert.deepEqual(s.list().map(t => t.id), ['top', 'c', 'a', 'b']);
});
test('cancelTask cascade + cycle + stats', () => {
  const sched = new Scheduler();
  sched.enqueue({ id: 'root', runAt: 0 });
  sched.enqueue({ id: 'mid', runAt: 0, dependsOn: ['root'] });
  sched.enqueue({ id: 'leaf', runAt: 0, dependsOn: ['mid'] });
  sched.enqueue({ id: 'doneTask', runAt: 0, dependsOn: ['root'] });
  sched.markDone('doneTask');
  sched.enqueue({ id: 'cycA', runAt: 0, dependsOn: ['cycB'] });
  sched.enqueue({ id: 'cycB', runAt: 0, dependsOn: ['cycA'] });
  sched.cancelTask('root', { cascade: true });
  assert.equal(sched.store.get('root').status, 'cancelled');
  assert.equal(sched.store.get('mid').status, 'cancelled');
  assert.equal(sched.store.get('leaf').status, 'cancelled');
  assert.equal(sched.store.get('doneTask').status, 'done');
  sched.cancelTask('cycA', { cascade: true });
  assert.equal(sched.store.get('cycB').status, 'cancelled');
  const st = sched.getStats(0);
  assert.equal(st.total, 6);
  assert.equal(st.done, 1);
  assert.equal(st.cancelled, 5);
  assert.equal(st.readyNow, 0);
});
`,
  },
  {
    id: 'csv-parser-edge',
    category: 'parser',
    prompt: [
      'Implement a robust RFC-4180-style CSV parser in `src/csv.js` exporting `parseCsv(text, { headers = false } = {})`.',
      'Requirements:',
      '- Handle `,` separators, `\\r\\n` and `\\n` line endings, quoted fields with escaped `""`, and embedded newlines inside quotes.',
      '- Throw an Error on unclosed quotes.',
      '- Ignore trailing empty newline at EOF.',
      '- If `headers: true`, return an array of objects keyed by the first row.',
      'Add unit tests in `test/csv.test.js` and run `node --test`. Do not create extra files.',
    ].join('\n'),
    files: {
      'package.json': JSON.stringify({ name: 'bench-csv', type: 'module', scripts: { test: 'node --test' } }, null, 2) + '\n',
      'src/csv.js': `export function parseCsv(text, options = {}) {
  // TODO: implement
  return [];
}
`,
      'test/csv.test.js': `import test from 'node:test';
import assert from 'node:assert/strict';
import { parseCsv } from '../src/csv.js';
test('basic csv', () => {
  assert.deepEqual(parseCsv('a,b\\n1,2\\n'), [['a', 'b'], ['1', '2']]);
});
`,
    },
    hiddenGrader: `import test from 'node:test';
import assert from 'node:assert/strict';
import { parseCsv } from '../src/csv.js';
test('quotes, escaped quotes, embedded newlines, CRLF', () => {
  const input = 'name,note\\r\\n"Ada, L.","line1\\n""quoted"""\\r\\n';
  assert.deepEqual(parseCsv(input), [['name', 'note'], ['Ada, L.', 'line1\\n"quoted"']]);
});
test('headers mode', () => {
  assert.deepEqual(parseCsv('k,v\\nx,1\\ny,2', { headers: true }), [{ k: 'x', v: '1' }, { k: 'y', v: '2' }]);
});
test('unclosed quote throws', () => {
  assert.throws(() => parseCsv('a,"unterminated'));
});
`,
  },
  {
    id: 'lru-ttl-cache',
    category: 'data-structure',
    prompt: [
      'Implement `LruTtlCache` in `src/cache.js` with `new LruTtlCache(maxSize, ttlMs = Infinity)` supporting:',
      '- `get(key, now = Date.now())`: returns value (and refreshes recency) or `undefined` if missing/expired.',
      '- `set(key, value, now = Date.now(), customTtlMs?)`: inserts/updates, evicts least-recently-used entry when over `maxSize`.',
      '- `has(key, now = Date.now())`, `delete(key)`, `pruneExpired(now = Date.now())` (returns number removed), and getter `size` (counts current entries).',
      '- Throw if `maxSize < 1`.',
      'Expand `test/cache.test.js` and run `node --test`. Do not create extra files.',
    ].join('\n'),
    files: {
      'package.json': JSON.stringify({ name: 'bench-cache', type: 'module', scripts: { test: 'node --test' } }, null, 2) + '\n',
      'src/cache.js': `export class LruTtlCache {
  constructor(maxSize, ttlMs = Infinity) {
    this.maxSize = maxSize;
    this.ttlMs = ttlMs;
  }
}
`,
      'test/cache.test.js': `import test from 'node:test';
import assert from 'node:assert/strict';
import { LruTtlCache } from '../src/cache.js';
test('evicts LRU', () => {
  const c = new LruTtlCache(2);
  c.set('a', 1, 0);
  c.set('b', 2, 0);
  assert.equal(c.get('a', 1), 1);
  c.set('c', 3, 2);
  assert.equal(c.get('b', 3), undefined);
  assert.equal(c.get('a', 3), 1);
});
`,
    },
    hiddenGrader: `import test from 'node:test';
import assert from 'node:assert/strict';
import { LruTtlCache } from '../src/cache.js';
test('validation + LRU + TTL + pruneExpired', () => {
  assert.throws(() => new LruTtlCache(0));
  const c = new LruTtlCache(2, 100);
  c.set('a', 1, 0);
  c.set('b', 2, 50);
  assert.equal(c.has('a', 99), true);
  assert.equal(c.get('a', 100), undefined);
  assert.equal(c.get('b', 100), 2);
  c.set('c', 3, 100, 10);
  assert.equal(c.pruneExpired(120), 1);
  assert.equal(c.size, 1);
  assert.equal(c.delete('b'), true);
  assert.equal(c.size, 0);
});
`,
  },
  {
    id: 'semver-resolver',
    category: 'semver',
    prompt: [
      'Implement `parseSemver(v)`, `compareSemver(a, b)`, and `satisfiesRange(version, range)` in `src/semver.js`.',
      'Requirements:',
      '- Support `major.minor.patch` (optional leading `v`) and return `{ major, minor, patch }`; throw on invalid input.',
      '- `compareSemver` returns -1, 0, or 1.',
      '- `satisfiesRange` supports exact match, `>=`, `<=`, `>`, `<`, caret `^` (same major for >=1.0.0, same minor for 0.x.y), and tilde `~` (same major.minor).',
      'Expand `test/semver.test.js` and run `node --test`. Do not create extra files.',
    ].join('\n'),
    files: {
      'package.json': JSON.stringify({ name: 'bench-semver', type: 'module', scripts: { test: 'node --test' } }, null, 2) + '\n',
      'src/semver.js': `export function parseSemver(v) { throw new Error('not implemented'); }
export function compareSemver(a, b) { throw new Error('not implemented'); }
export function satisfiesRange(version, range) { throw new Error('not implemented'); }
`,
      'test/semver.test.js': `import test from 'node:test';
import assert from 'node:assert/strict';
import { compareSemver, satisfiesRange } from '../src/semver.js';
test('compare & caret', () => {
  assert.equal(compareSemver('1.2.3', '1.2.4'), -1);
  assert.equal(satisfiesRange('1.5.0', '^1.2.3'), true);
  assert.equal(satisfiesRange('2.0.0', '^1.2.3'), false);
});
`,
    },
    hiddenGrader: `import test from 'node:test';
import assert from 'node:assert/strict';
import { parseSemver, compareSemver, satisfiesRange } from '../src/semver.js';
test('semver full', () => {
  assert.deepEqual(parseSemver('v1.2.3'), { major: 1, minor: 2, patch: 3 });
  assert.throws(() => parseSemver('1.2'));
  assert.equal(compareSemver('2.0.0', '1.9.9'), 1);
  assert.equal(compareSemver('1.2.3', 'v1.2.3'), 0);
  assert.equal(satisfiesRange('0.2.5', '^0.2.3'), true);
  assert.equal(satisfiesRange('0.3.0', '^0.2.3'), false);
  assert.equal(satisfiesRange('1.2.9', '~1.2.3'), true);
  assert.equal(satisfiesRange('1.3.0', '~1.2.3'), false);
  assert.equal(satisfiesRange('2.0.0', '>=2.0.0'), true);
  assert.equal(satisfiesRange('1.9.9', '<2.0.0'), true);
});
`,
  },
  {
    id: 'log-redactor',
    category: 'security',
    prompt: [
      'Implement `redactSecrets(text)` in `src/redact.js` to scrub secrets from logs without corrupting normal text:',
      '- Bearer tokens: `Bearer <token>` -> `Bearer [REDACTED]`',
      '- OpenAI/Anthropic/GitHub/AWS-style tokens: `sk-...`, `ghp_...`, `AKIA[0-9A-Z]{16}` -> `[REDACTED]`',
      '- URL query params `api_key=...`, `token=...`, `password=...` -> preserve key name, replace value with `[REDACTED]`',
      '- PEM private key blocks (`-----BEGIN ... PRIVATE KEY-----` through `-----END ... PRIVATE KEY-----`) -> `[REDACTED_PRIVATE_KEY]`',
      'Expand `test/redact.test.js` and run `node --test`. Do not create extra files.',
    ].join('\n'),
    files: {
      'package.json': JSON.stringify({ name: 'bench-redact', type: 'module', scripts: { test: 'node --test' } }, null, 2) + '\n',
      'src/redact.js': `export function redactSecrets(text) {
  return String(text ?? '');
}
`,
      'test/redact.test.js': `import test from 'node:test';
import assert from 'node:assert/strict';
import { redactSecrets } from '../src/redact.js';
test('redacts bearer token', () => {
  assert.equal(redactSecrets('Authorization: Bearer abc.def.ghi'), 'Authorization: Bearer [REDACTED]');
});
`,
    },
    hiddenGrader: `import test from 'node:test';
import assert from 'node:assert/strict';
import { redactSecrets } from '../src/redact.js';
test('redacts all secret classes without corrupting prose', () => {
  const src = [
    'info server started on port 3000',
    'Authorization: Bearer my.jwt.token',
    'OPENAI=sk-proj1234567890abcdef',
    'GH=ghp_1234567890abcdef1234567890abcdef1234',
    'AWS=AKIA1234567890ABCDEF',
    'https://api.test/v1?api_key=secret123&page=2',
    '-----BEGIN RSA PRIVATE KEY-----\\nabcdef\\n-----END RSA PRIVATE KEY-----',
  ].join('\\n');
  const out = redactSecrets(src);
  assert.ok(out.includes('info server started on port 3000'));
  assert.ok(out.includes('page=2'));
  assert.ok(!out.includes('my.jwt.token'));
  assert.ok(!out.includes('sk-proj1234567890abcdef'));
  assert.ok(!out.includes('ghp_1234567890abcdef'));
  assert.ok(!out.includes('AKIA1234567890ABCDEF'));
  assert.ok(!out.includes('secret123'));
  assert.ok(!out.includes('abcdef'));
  assert.ok(out.includes('[REDACTED_PRIVATE_KEY]'));
});
`,
  },
]

function parseArgs(argv: string[]) {
  const out = {
    list: false,
    apiBase: 'http://127.0.0.1:8081',
    model: 'locode-gguf',
    ctx: 65536,
    tasks: undefined as string[] | undefined,
    jsonPath: undefined as string | undefined,
  }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--list') out.list = true
    else if (a === '--api-base') out.apiBase = argv[++i]
    else if (a === '--model') out.model = argv[++i]
    else if (a === '--ctx') out.ctx = Number(argv[++i])
    else if (a === '--tasks') out.tasks = argv[++i].split(',').map((s) => s.trim()).filter(Boolean)
    else if (a === '--json') out.jsonPath = argv[++i]
  }
  return out
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  if (args.list) {
    for (const t of BENCH_TASKS) console.log(`${t.id} (${t.category})`)
    return
  }
  const selected = args.tasks
    ? BENCH_TASKS.filter((t) => args.tasks!.includes(t.id))
    : BENCH_TASKS
  if (selected.length === 0) throw Error('No matching benchmark tasks.')

  const fakeRuntime = {
    getApiBase: () => args.apiBase,
    getConfig: () => ({ modelAlias: 'locode-gguf', contextSize: args.ctx, managed: true }),
    getStatus: () => ({ isRunning: true, isReady: true, apiBase: args.apiBase }),
    ensureReady: async () => true,
  } as unknown as LlamaCppRuntime

  const results: BenchTaskResult[] = []

  for (const task of selected) {
    console.log(`\n=== [${task.id}] (${task.category}) ===`)
    const dir = await mkdtemp(join(tmpdir(), `locode-bench-${task.id}-`))
    try {
      for (const [rel, content] of Object.entries(task.files)) {
        const full = join(dir, rel)
        await mkdir(join(full, '..'), { recursive: true })
        await writeFile(full, content, 'utf8')
      }

      const provider = new LlamaCppTurboQuantProvider(fakeRuntime, args.model, args.ctx, args.apiBase)
      const ctx: AgentContext = {
        cwd: dir,
        autoApprove: true,
        provider: 'llamacpp',
        model: args.model,
        numCtx: args.ctx,
        ollamaHost: args.apiBase,
        thinkingLevel: 'off',
      }
      const loop = new AgentLoop(ctx, new TerminalRenderer(), provider)
      await loop.init()
      const t0 = Date.now()
      await loop.run(task.prompt)
      const wallMs = Date.now() - t0
      const stats = loop.getStats()

      const found: string[] = []
      const walk = async (cur: string, prefix = '') => {
        for (const ent of await readdir(cur, { withFileTypes: true })) {
          if (ent.name === '.locode') continue
          const rel = prefix ? `${prefix}/${ent.name}` : ent.name
          if (ent.isDirectory()) await walk(join(cur, ent.name), rel)
          else found.push(rel)
        }
      }
      await walk(dir)
      const allowed = new Set(Object.keys(task.files))
      const extraFiles = found.filter((f) => !allowed.has(f))

      let userTestsOk = false
      try {
        await execFileAsync('node', ['--test'], { cwd: dir, timeout: 15000 })
        userTestsOk = true
      } catch {}

      const graderPath = join(dir, 'test', '_hidden_grader.test.js')
      await writeFile(graderPath, task.hiddenGrader, 'utf8')
      let graderOk = false
      let graderOutput = ''
      try {
        const r = await execFileAsync('node', ['--test', 'test/_hidden_grader.test.js'], { cwd: dir, timeout: 15000 })
        graderOk = true
        graderOutput = r.stdout
      } catch (e: any) {
        graderOutput = `${e.stdout || ''}\n${e.stderr || ''}`.trim()
      }

      results.push({
        id: task.id,
        category: task.category,
        passed: userTestsOk && graderOk,
        userTestsOk,
        graderOk,
        wallMs,
        turns: stats.turns,
        toolCalls: stats.toolCalls,
        failedToolCalls: stats.failedToolCalls,
        emptyGenerations: stats.emptyGenerations,
        recoveries: stats.recoveries,
        retries: stats.retries,
        loopsDetected: stats.progressLoopsDetected,
        extraFiles,
        promptTokens: stats.promptTokens,
        completionTokens: stats.completionTokens,
        totalTokens: stats.totalTokens,
        ...(graderOk ? {} : { graderOutput: graderOutput.slice(0, 1200) }),
      })
    } finally {
      await rm(dir, { recursive: true, force: true }).catch(() => {})
    }
  }

  const passed = results.filter((r) => r.passed).length
  const summary = {
    model: args.model,
    apiBase: args.apiBase,
    total: results.length,
    passed,
    passAt1: +(passed / results.length).toFixed(3),
    totalToolCalls: results.reduce((s, r) => s + r.toolCalls, 0),
    totalFailedToolCalls: results.reduce((s, r) => s + r.failedToolCalls, 0),
    totalExtraFiles: results.reduce((s, r) => s + r.extraFiles.length, 0),
    totalLoops: results.reduce((s, r) => s + r.loopsDetected, 0),
    totalPromptTokens: results.reduce((s, r) => s + r.promptTokens, 0),
    totalCompletionTokens: results.reduce((s, r) => s + r.completionTokens, 0),
    totalWallSec: +(results.reduce((s, r) => s + r.wallMs, 0) / 1000).toFixed(1),
  }

  console.log('\n=== CODING BENCHMARK SUMMARY ===')
  console.log('Task                    Pass  Grader  Self  Tools  Fail  Loops  Extra  Tok(p/g)         Time')
  console.log('-'.repeat(94))
  for (const r of results) {
    console.log(
      `${r.id.padEnd(23)} ${(r.passed ? 'PASS' : 'FAIL').padEnd(5)} ${(r.graderOk ? 'OK' : 'FAIL').padEnd(7)} ${(r.userTestsOk ? 'OK' : 'FAIL').padEnd(5)} ${String(r.toolCalls).padEnd(6)} ${String(r.failedToolCalls).padEnd(5)} ${String(r.loopsDetected).padEnd(6)} ${String(r.extraFiles.length).padEnd(6)} ${`${r.promptTokens}/${r.completionTokens}`.padEnd(16)} ${(r.wallMs / 1000).toFixed(1)}s`,
    )
  }
  console.log('-'.repeat(94))
  console.log(JSON.stringify(summary, null, 2))
  if (args.jsonPath) {
    await writeFile(args.jsonPath, JSON.stringify({ summary, results }, null, 2), 'utf8')
  }
  if (passed !== results.length) process.exitCode = 1
}

const isEntryPoint =
  process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))
if (isEntryPoint) {
  main().catch((err) => {
    console.error(err)
    process.exit(1)
  })
}

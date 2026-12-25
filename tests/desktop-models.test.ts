import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  buildKvFallbackPlan,
  catalog,
  checkGGUF,
  download,
  findCatalogEntryByPath,
  findMmprojForModel,
  isMmprojFile,
  normalizeEngineConfig,
  parseExtraArgs,
  quantFit,
  recommend,
  recommendQuant,
  recommendedKvCache,
  resolveContext,
  resolveQuant,
  resolveThinking,
} from '../desktop/catalog.js';
import { LlamaCppRuntime } from '../src/runtime/manager.js';

test('recommendations distinguish shared memory from available dedicated VRAM', () => {
  assert.deepEqual(recommend(8000, 4000, 0), { recommended: 'lfm', context: 8192 });
  assert.equal(recommend(16000, 2000, 1024).recommended, 'lfm');
  assert.deepEqual(recommend(16000, 7000, 0), { recommended: 'spark', context: 8192 });
  assert.deepEqual(recommend(16000, 4000, 5000), { recommended: 'spark', context: 16384 });
});

test('recommendedKvCache enables q8_0 only on constrained dedicated GPUs at >= 16K context', () => {
  // CPU / shared memory (0 MiB dedicated) and invalid values stay on default f16.
  assert.equal(recommendedKvCache(0, 8192), undefined);
  assert.equal(recommendedKvCache(0, 16384), undefined);
  assert.equal(recommendedKvCache(0, 65536), undefined);
  assert.equal(recommendedKvCache(-1024, 65536), undefined);
  assert.equal(recommendedKvCache(Number.NaN, 65536), undefined);
  assert.equal(recommendedKvCache(Number.POSITIVE_INFINITY, 65536), undefined);
  assert.equal(recommendedKvCache(6144, Number.NaN), undefined);

  // 6144 MiB (e.g. RTX 4050 6 GB) across context presets.
  assert.equal(recommendedKvCache(6144, 8192), undefined);
  assert.equal(recommendedKvCache(6144, 16383), undefined);
  assert.equal(recommendedKvCache(6144, 16384), 'q8_0');
  assert.equal(recommendedKvCache(6144, 32768), 'q8_0');
  assert.equal(recommendedKvCache(6144, 65536), 'q8_0');

  // Inclusive 8 GiB threshold vs spacious GPUs.
  assert.equal(recommendedKvCache(8192, 16384), 'q8_0');
  assert.equal(recommendedKvCache(8192, 65536), 'q8_0');
  assert.equal(recommendedKvCache(8193, 65536), undefined);
  assert.equal(recommendedKvCache(12288, 65536), undefined);
});

test('buildKvFallbackPlan steps q8_0 -> q4_0 -> f16 on tight GPUs and f16 -> q8_0 -> q4_0 on large contexts while honoring explicit overrides', () => {
  // 6 GB GPU at 128K tries q8_0, then q4_0 to preserve 128K, then default f16.
  assert.deepEqual(buildKvFallbackPlan(6144, 131072), [
    { cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', auto: true },
    { cacheTypeK: 'q4_0', cacheTypeV: 'q4_0', auto: true },
    { cacheTypeK: undefined, cacheTypeV: undefined, auto: false },
  ]);
  // 6 GB GPU at 8K stays on default f16.
  assert.deepEqual(buildKvFallbackPlan(6144, 8192), [
    { cacheTypeK: undefined, cacheTypeV: undefined, auto: false },
  ]);
  // Spacious 12 GB GPU at 128K tries f16 first, then q8_0, then q4_0 before CPU fallback.
  assert.deepEqual(buildKvFallbackPlan(12288, 131072), [
    { cacheTypeK: undefined, cacheTypeV: undefined, auto: false },
    { cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', auto: true },
    { cacheTypeK: 'q4_0', cacheTypeV: 'q4_0', auto: true },
  ]);
  // Spacious 12 GB GPU at 32K stays on default f16.
  assert.deepEqual(buildKvFallbackPlan(12288, 32768), [
    { cacheTypeK: undefined, cacheTypeV: undefined, auto: false },
  ]);
  // Explicit user selection (including forcing f16) and extra flags are never silently downgraded.
  assert.deepEqual(buildKvFallbackPlan(6144, 131072, 'f16', 'f16', false), [
    { cacheTypeK: 'f16', cacheTypeV: 'f16', auto: false },
  ]);
  assert.deepEqual(buildKvFallbackPlan(6144, 131072, 'q4_0', 'q4_0', false), [
    { cacheTypeK: 'q4_0', cacheTypeV: 'q4_0', auto: false },
  ]);
  assert.deepEqual(buildKvFallbackPlan(6144, 131072, undefined, undefined, true), [
    { cacheTypeK: undefined, cacheTypeV: undefined, auto: false },
  ]);
  // CPU mode never tries GPU KV quantization.
  assert.deepEqual(buildKvFallbackPlan(0, 131072), [
    { cacheTypeK: undefined, cacheTypeV: undefined, auto: false },
  ]);
});

const bytes = Buffer.from('GGUF\x03\0\0\0example');
const model = { ...catalog[0], size: bytes.length, digest: createHash('sha256').update(bytes).digest('hex') };

test('resumes missing ranges, verifies before publishing and reuses the completed file', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-download-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, model.file);
  await writeFile(path + '.part', bytes.subarray(0, 5));
  const request = t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    assert.ok(url.includes(model.revision));
    assert.equal(new Headers(init.headers).get('range'), 'bytes=5-' + (model.size - 1));
    return new Response(bytes.subarray(5), { status: 206, headers: {
      'Content-Range': 'bytes 5-' + (model.size - 1) + '/' + model.size
    } });
  });
  const progress: number[] = [];
  const run = () => download(dir, model, new AbortController().signal, n => progress.push(n));
  assert.equal(await run(), path);
  assert.equal(progress[0], 5);
  assert.equal(progress.at(-1), model.size);
  assert.deepEqual(await readFile(path), bytes);
  await checkGGUF(path);
  assert.equal(await run(), path);
  assert.equal(request.mock.callCount(), 1);
});

test('rejects corrupt partial downloads and invalid local files', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-corrupt-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, model.file);
  await writeFile(path + '.part', Buffer.alloc(model.size));
  await assert.rejects(download(dir, model, new AbortController().signal, () => {}), /verification/);
  await assert.rejects(readFile(path + '.part'), { code: 'ENOENT' });
  await assert.rejects(readFile(path), { code: 'ENOENT' });
  await writeFile(path, 'not gguf');
  await assert.rejects(checkGGUF(path), /header/);
  await assert.rejects(checkGGUF(path + '.exe'), /GGUF file/);
});

test('managed runtime rejects unrelated models and clears readiness on stop', async t => {
  const runtime = new LlamaCppRuntime({ managed: true, modelAlias: 'spark' });
  let id = 'unrelated';
  t.mock.method(globalThis, 'fetch', async () => Response.json({ data: [{ id }] }));
  assert.equal(await runtime.checkExistingServer(), false);
  assert.equal(runtime.getConfig().modelAlias, 'spark');
  id = 'spark';
  assert.equal(await runtime.checkExistingServer(), true);
  assert.equal(runtime.getStatus().isReady, true);
  runtime.stop();
  assert.equal(runtime.getStatus().isReady, false);
});

test('resolveContext validates requested window sizes and falls back to recommended on auto', () => {
  assert.equal(resolveContext(undefined, 16384), 16384);
  assert.equal(resolveContext(null, 8192), 8192);
  assert.equal(resolveContext(32768, 8192), 32768);
  assert.equal(resolveContext(2048, 8192), 2048);
  assert.equal(resolveContext(262144, 8192), 262144);
  assert.throws(() => resolveContext(0, 8192), /Context size/);
  assert.throws(() => resolveContext(1024, 8192), /Context size/);
  assert.throws(() => resolveContext(524288, 8192), /Context size/);
  assert.throws(() => resolveContext(8192.5, 8192), /Context size/);
  assert.throws(() => resolveContext(Number.NaN, 8192), /Context size/);
  assert.throws(() => resolveContext('16384', 8192), /Context size/);
});

test('managed runtime caps reasoning budget to prevent empty length-exhausted turns', () => {
  const runtime = new LlamaCppRuntime({
    managed: true,
    modelPath: 'C:\\models\\lfm.gguf',
    modelAlias: 'lfm',
    host: '127.0.0.1',
    port: 8081,
    contextSize: 16384,
    device: 'Vulkan0',
    nGpuLayers: 999
  });
  const args = runtime.buildArgs({
    cacheTypeK: true,
    cacheTypeV: true,
    nCpuMoe: false,
    flashAttn: true,
    mlock: true,
    mmap: true,
    parallel: true,
    jinja: true,
    batchSize: true,
    ubatchSize: true
  });
  const budgetIdx = args.indexOf('--reasoning-budget');
  assert.ok(budgetIdx >= 0, 'managed args must set --reasoning-budget');
  assert.equal(args[budgetIdx + 1], '4096');
  assert.ok(args.includes('--reasoning-budget-message'));
  assert.ok(!args.includes('--mmproj'));

  const gpuVisionArgs = new LlamaCppRuntime({
    managed: true,
    modelPath: 'C:\\models\\qwen-vl.gguf',
    mmprojPath: 'C:\\models\\mmproj-qwen-vl-f16.gguf',
    modelAlias: 'locode-gguf',
    host: '127.0.0.1',
    port: 8081,
    contextSize: 16384,
    device: 'Vulkan0',
    nGpuLayers: 999
  }).buildArgs({
    cacheTypeK: true, cacheTypeV: true, nCpuMoe: false, flashAttn: true,
    mlock: true, mmap: true, parallel: true, jinja: true, batchSize: true, ubatchSize: true
  });
  const mmIdx = gpuVisionArgs.indexOf('--mmproj');
  assert.ok(mmIdx >= 0);
  assert.equal(gpuVisionArgs[mmIdx + 1], 'C:\\models\\mmproj-qwen-vl-f16.gguf');
  assert.ok(!gpuVisionArgs.includes('--no-mmproj-offload'));

  const cpuVisionArgs = new LlamaCppRuntime({
    managed: true,
    modelPath: 'C:\\models\\qwen-vl.gguf',
    mmprojPath: 'C:\\models\\mmproj-qwen-vl-f16.gguf',
    modelAlias: 'locode-gguf',
    host: '127.0.0.1',
    port: 8081,
    contextSize: 8192,
    device: 'cpu',
    nGpuLayers: 0
  }).buildArgs({
    cacheTypeK: true, cacheTypeV: true, nCpuMoe: false, flashAttn: true,
    mlock: true, mmap: true, parallel: true, jinja: true, batchSize: true, ubatchSize: true
  });
  assert.ok(cpuVisionArgs.includes('--mmproj'));
  assert.ok(cpuVisionArgs.includes('--no-mmproj-offload'));
});

test('isMmprojFile and findMmprojForModel match valid projectors without guessing ambiguous ties', async t => {
  assert.equal(isMmprojFile('mmproj-model-f16.gguf'), true);
  assert.equal(isMmprojFile('Qwen3.5-VL-mmproj-f16.gguf'), true);
  assert.equal(isMmprojFile('LFM3-1.7B-Q4_K_M.gguf'), false);

  const dir = await mkdtemp(join(tmpdir(), 'locode-mmproj-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const gguf = Buffer.from('GGUF\x03\0\0\0test');
  const mainModel = join(dir, 'Qwen3.5-VL-7B-Q4_K_M.gguf');
  await writeFile(mainModel, gguf);
  assert.equal(await findMmprojForModel(mainModel), undefined);

  const qwenProj = join(dir, 'mmproj-Qwen3.5-VL-7B-f16.gguf');
  await writeFile(qwenProj, gguf);
  assert.equal(await findMmprojForModel(mainModel), qwenProj);

  const otherProj = join(dir, 'mmproj-Gemma3-4B-f16.gguf');
  await writeFile(otherProj, gguf);
  assert.equal(await findMmprojForModel(mainModel), qwenProj);

  // Ambiguous tie for an unrelated model must not guess wrong.
  const otherModel = join(dir, 'CustomModel-Q4_K_M.gguf');
  await writeFile(otherModel, gguf);
  assert.equal(await findMmprojForModel(otherModel), undefined);

  // Invalid header projector is ignored.
  const badDir = await mkdtemp(join(tmpdir(), 'locode-mmproj-bad-'));
  t.after(() => rm(badDir, { recursive: true, force: true }));
  const badModel = join(badDir, 'VLM.gguf');
  await writeFile(badModel, gguf);
  await writeFile(join(badDir, 'mmproj-broken.gguf'), 'not gguf');
  assert.equal(await findMmprojForModel(badModel), undefined);
});

test('resolveThinking maps all thinking levels to valid llama-server args and safe output caps', () => {
  const flags = {
    cacheTypeK: true, cacheTypeV: true, nCpuMoe: false, flashAttn: true,
    mlock: true, mmap: true, parallel: true, jinja: true, batchSize: true, ubatchSize: true
  };
  assert.equal(resolveThinking('unknown').id, 'medium');

  const off = resolveThinking('off');
  const offArgs = new LlamaCppRuntime({
    managed: true, modelPath: 'a.gguf', modelAlias: 'a', host: '127.0.0.1', port: 8081,
    contextSize: 8192, device: 'Vulkan0', nGpuLayers: 999,
    reasoning: off.reasoning, reasoningBudget: off.budget
  }).buildArgs(flags);
  assert.equal(offArgs[offArgs.indexOf('--reasoning') + 1], 'off');
  assert.equal(offArgs[offArgs.indexOf('--reasoning-budget') + 1], '0');

  const high = resolveThinking('high');
  assert.ok(high.maxOutputTokens > high.budget, 'maxOutputTokens must exceed thinking budget');
  const highArgs = new LlamaCppRuntime({
    managed: true, modelPath: 'a.gguf', modelAlias: 'a', host: '127.0.0.1', port: 8081,
    contextSize: 16384, device: 'Vulkan0', nGpuLayers: 999,
    reasoning: high.reasoning, reasoningBudget: high.budget
  }).buildArgs(flags);
  assert.equal(highArgs[highArgs.indexOf('--reasoning-budget') + 1], '4096');
  assert.ok(highArgs.includes('--reasoning-budget-message'));

  const max = resolveThinking('max');
  const maxArgs = new LlamaCppRuntime({
    managed: true, modelPath: 'a.gguf', modelAlias: 'a', host: '127.0.0.1', port: 8081,
    contextSize: 32768, device: 'Vulkan0', nGpuLayers: 999,
    reasoning: max.reasoning, reasoningBudget: max.budget
  }).buildArgs(flags);
  assert.equal(maxArgs[maxArgs.indexOf('--reasoning') + 1], 'on');
  assert.equal(maxArgs[maxArgs.indexOf('--reasoning-budget') + 1], '-1');
});

test('stopAndWait awaits child exit cleanly before returning', async () => {
  const { EventEmitter } = await import('node:events');
  const runtime = new LlamaCppRuntime({ managed: true, modelAlias: 'spark' });
  const fakeProc = Object.assign(new EventEmitter(), {
    exitCode: null as number | null,
    signalCode: null as string | null,
    killed: false,
    kill() {
      this.killed = true;
      setTimeout(() => {
        this.exitCode = 0;
        this.emit('exit', 0, null);
      }, 25);
      return true;
    }
  });
  (runtime as any).process = fakeProc;
  (runtime as any).isOwnedProcess = true;
  (runtime as any).existingServerActive = true;
  const start = Date.now();
  await runtime.stopAndWait();
  assert.ok(Date.now() - start >= 20, 'stopAndWait must wait for process exit event');
  assert.equal(fakeProc.killed, true);
  assert.equal(runtime.getStatus().isRunning, false);
  assert.equal(runtime.getStatus().isReady, false);
});

test('parseExtraArgs and normalizeEngineConfig support custom engine binaries, KV quant, and flags', () => {
  assert.deepEqual(
    parseExtraArgs('--mlock --ctx-size "16384" --lora \'my file.bin\''),
    ['--mlock', '--ctx-size', '16384', '--lora', 'my file.bin']
  );

  const normalized = normalizeEngineConfig({
    serverPath: ' C:\\engines\\strata-server.exe ',
    device: 'Vulkan0',
    nGpuLayers: 24,
    threads: 8,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    reasoningBudget: 2048,
    extraArgs: '--mlock --batch-size 512'
  });
  assert.equal(normalized.serverPath, 'C:\\engines\\strata-server.exe');
  assert.equal(normalized.threads, 8);
  assert.equal(normalized.cacheTypeK, 'q8_0');
  assert.equal(normalized.reasoningBudget, 2048);

  const args = new LlamaCppRuntime({
    managed: true,
    modelPath: 'C:\\models\\spark.gguf',
    modelAlias: 'spark',
    host: '127.0.0.1',
    port: 8081,
    contextSize: 32768,
    device: normalized.device,
    nGpuLayers: normalized.nGpuLayers,
    threads: normalized.threads,
    cacheTypeK: normalized.cacheTypeK,
    cacheTypeV: normalized.cacheTypeV,
    reasoningBudget: normalized.reasoningBudget,
    extraArgs: normalized.extraArgs
  }).buildArgs({
    cacheTypeK: true, cacheTypeV: true, nCpuMoe: false, flashAttn: true,
    mlock: true, mmap: true, parallel: true, jinja: true, batchSize: true, ubatchSize: true
  });
  assert.equal(args[args.indexOf('-ngl') + 1], '24');
  assert.equal(args[args.indexOf('-t') + 1], '8');
  assert.equal(args[args.indexOf('--cache-type-k') + 1], 'q8_0');
  assert.equal(args[args.indexOf('--cache-type-v') + 1], 'q8_0');
  assert.ok(args.includes('-fa'));
  assert.ok(args.includes('--mlock'));
  assert.equal(args[args.indexOf('--batch-size') + 1], '512');
});

test('catalog integrity: all models and quants have pinned revisions, valid SHA-256 digests, and exact shard sums', () => {
  assert.ok(catalog.length >= 8);
  const removed = new Set(['gemma4-12b', 'ministral-14b', 'qwen3-coder-30b']);
  const ids = new Set<string>();
  for (const m of catalog) {
    assert.ok(!removed.has(m.id), `legacy model ${m.id} should stay removed`);
    assert.ok(!ids.has(m.id), `duplicate model id ${m.id}`);
    ids.add(m.id);
    assert.match(m.revision, /^[a-f0-9]{40}$/, `pinned revision required for ${m.id}`);
    assert.ok(m.quants.length >= 1, `at least one quant required for ${m.id}`);
    const qIds = new Set<string>();
    for (const q of m.quants) {
      assert.ok(!qIds.has(q.id), `duplicate quant id ${q.id} in ${m.id}`);
      qIds.add(q.id);
      assert.ok(q.parts.length >= 1);
      const sum = q.parts.reduce((acc, p) => {
        assert.ok(p.size > 0, `positive size for ${p.file}`);
        assert.match(p.digest, /^[a-f0-9]{64}$/, `valid sha256 for ${p.file}`);
        return acc + p.size;
      }, 0);
      assert.equal(sum, q.size, `total quant size must match sum of parts for ${m.id}/${q.id}`);
    }
    assert.ok(qIds.has(m.defaultQuant), `defaultQuant ${m.defaultQuant} must exist in ${m.id}`);
    const def = resolveQuant(m, m.defaultQuant);
    assert.equal(def.id, m.defaultQuant);
  }
});

test('quantFit and recommendQuant steer smaller quants on constrained hardware while preserving full selection', () => {
  const muse = catalog.find(m => m.id === 'muse-glimmer-30b')!;
  const qwen4 = catalog.find(m => m.id === 'qwen4-35b-a3b')!;
  const spark = catalog.find(m => m.id === 'spark')!;

  // RTX 4050 6 GB VRAM / 16 GB RAM
  assert.equal(quantFit(3543441312, 16000, 6144), 'gpu');
  assert.equal(quantFit(7205246144, 16000, 6144), 'ram');
  assert.equal(quantFit(16935316192, 16000, 6144), 'heavy');
  assert.equal(recommendQuant(spark, 16000, 6144), 'Q4_K_M');
  assert.equal(recommendQuant(muse, 16000, 6144), 'IQ3_XXS');
  // Qwen4 smallest shard pair is ~20.3 GiB > 16 GB * 0.72 -> falls back to smallest quant
  assert.equal(recommendQuant(qwen4, 16000, 6144), 'UD-IQ1_S');

  // Spacious 24 GB VRAM / 64 GB RAM keeps balanced defaults
  assert.equal(recommendQuant(muse, 64000, 24576), 'Q4_K_M');
  assert.equal(recommendQuant(qwen4, 64000, 24576), 'UD-Q4_K_M');

  // findCatalogEntryByPath resolves non-default and split primary shards
  const qwenSmall = resolveQuant(qwen4, 'UD-IQ1_S');
  const found = findCatalogEntryByPath('C:\\models', join('C:\\models', 'Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'));
  assert.equal(found?.model.id, 'qwen4-35b-a3b');
  assert.equal(found?.quant.id, qwenSmall.id);
});

test('download handles multi-part split GGUFs with cumulative progress and shard resume', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-split-download-'));
  t.after(() => rm(dir, { recursive: true, force: true }));

  const part1 = Buffer.from('GGUF\x03\0\0\0shard-one-bytes');
  const part2 = Buffer.from('GGUF\x03\0\0\0shard-two-payload');
  const sha = (b: Buffer) => createHash('sha256').update(b).digest('hex');

  const parts = [
    { file: 'UD-IQ1_S/Model-00001-of-00002.gguf', size: part1.length, digest: sha(part1) },
    { file: 'UD-IQ1_S/Model-00002-of-00002.gguf', size: part2.length, digest: sha(part2) },
  ];
  // Pre-seed shard 1 as completed and shard 2 with a 6-byte partial file.
  await writeFile(join(dir, 'Model-00001-of-00002.gguf'), part1);
  await writeFile(join(dir, 'Model-00002-of-00002.gguf.part'), part2.subarray(0, 6));

  const seenUrls: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    seenUrls.push(url);
    assert.ok(url.includes('UD-IQ1_S/Model-00002-of-00002.gguf'));
    assert.equal(new Headers(init.headers).get('range'), `bytes=6-${part2.length - 1}`);
    return new Response(part2.subarray(6), {
      status: 206,
      headers: { 'Content-Range': `bytes 6-${part2.length - 1}/${part2.length}` },
    });
  });

  const events: Array<{ bytes: number; partIdx?: number; partCount?: number }> = [];
  const primary = await download(
    dir,
    { repo: 'unsloth/Qwen4-35B-A3B-GGUF', revision: 'abc', file: parts[0].file, size: part1.length + part2.length, digest: parts[0].digest },
    new AbortController().signal,
    (bytes, partIdx, partCount) => events.push({ bytes, partIdx, partCount }),
    parts,
  );

  assert.equal(primary, join(dir, 'Model-00001-of-00002.gguf'));
  assert.equal(seenUrls.length, 1, 'already-complete shard 1 must not be re-fetched');
  assert.deepEqual(await readFile(join(dir, 'Model-00002-of-00002.gguf')), part2);
  assert.equal(events.at(-1)?.bytes, part1.length + part2.length);
  assert.equal(events.at(-1)?.partCount, 2);
});

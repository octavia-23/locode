import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  catalog,
  checkGGUF,
  download,
  findMmprojForModel,
  isMmprojFile,
  normalizeEngineConfig,
  parseExtraArgs,
  recommend,
  recommendedKvCache,
  resolveContext,
  resolveThinking,
} from '../desktop/catalog.js';
import { LlamaCppRuntime } from '../src/runtime/manager.js';

test('catalog entries have unique IDs, pinned revisions, SHA-256 digests, and GGUF filenames', () => {
  assert.ok(catalog.length >= 8, `expected expanded model catalog, got ${catalog.length}`);
  const ids = new Set<string>();
  const files = new Set<string>();
  for (const m of catalog) {
    assert.ok(!ids.has(m.id), `duplicate catalog id: ${m.id}`);
    assert.ok(!files.has(m.file), `duplicate catalog file: ${m.file}`);
    ids.add(m.id);
    files.add(m.file);
    assert.match(m.revision, /^[0-9a-f]{40}$/, `${m.id} must pin a 40-char HF commit hash`);
    assert.match(m.digest, /^[0-9a-f]{64}$/, `${m.id} must include a 64-char SHA-256 digest`);
    assert.ok(Number.isInteger(m.size) && m.size > 0, `${m.id} must have a positive byte size`);
    assert.match(m.file, /\.gguf$/i, `${m.id} must point to a .gguf file`);
    assert.match(m.repo, /^[^/]+\/[^/]+$/, `${m.id} must use owner/repo HF format`);
  }
});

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
  assert.equal(isMmprojFile('Qwen2.5-VL-mmproj-f16.gguf'), true);
  assert.equal(isMmprojFile('LFM3-1.7B-Q4_K_M.gguf'), false);

  const dir = await mkdtemp(join(tmpdir(), 'locode-mmproj-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const gguf = Buffer.from('GGUF\x03\0\0\0test');
  const mainModel = join(dir, 'Qwen2.5-VL-7B-Q4_K_M.gguf');
  await writeFile(mainModel, gguf);
  assert.equal(await findMmprojForModel(mainModel), undefined);

  const qwenProj = join(dir, 'mmproj-Qwen2.5-VL-7B-f16.gguf');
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

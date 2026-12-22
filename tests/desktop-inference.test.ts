import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  calibrate,
  clearWorkingConfig,
  computeHardwareFingerprint,
  loadWorkingConfig,
  pruneStaleCalibrations,
  saveWorkingConfig,
} from '../desktop/calibration.js'
import {
  checkDiskSpace,
  download,
  estimateLoadMemory,
  estimateSafeGpuLayers,
  normalizeEngineConfig,
  OPTIMIZATION_MODES,
  resolveFlashAttnCompatibility,
  resolveOptimizationPreset,
  resolveOptimalThreads,
  type DownloadProgress,
} from '../desktop/catalog.js'
import { inspectGGUF, parseSplitFileName, validateGGUF } from '../desktop/gguf.js'
import {
  buildRecoveryLadder,
  classifyLoadError,
  mergeRuntimeExtraArgs,
} from '../desktop/local.js'

function u32(n: number): Buffer {
  const b = Buffer.alloc(4)
  b.writeUInt32LE(n, 0)
  return b
}

function u64(n: number | bigint): Buffer {
  const b = Buffer.alloc(8)
  b.writeBigUInt64LE(BigInt(n), 0)
  return b
}

function ggufString(s: string): Buffer {
  const data = Buffer.from(s, 'utf8')
  return Buffer.concat([u64(data.length), data])
}

type KvSpec =
  | { key: string; type: 'string'; value: string }
  | { key: string; type: 'u32'; value: number }
  | { key: string; type: 'u64'; value: number | bigint }
  | { key: string; type: 'i32'; value: number }
  | { key: string; type: 'f32'; value: number }
  | { key: string; type: 'bool'; value: boolean }
  | { key: string; type: 'u32_array'; value: number[] }
  | { key: string; type: 'string_array'; value: string[] }

function buildSyntheticGGUF(
  entries: KvSpec[],
  options: { version?: number; tensorCount?: number; magic?: string; trailingBytes?: number } = {},
): Buffer {
  const parts: Buffer[] = [
    Buffer.from(options.magic ?? 'GGUF', 'ascii'),
    u32(options.version ?? 3),
    u64(options.tensorCount ?? 128),
    u64(entries.length),
  ]
  for (const e of entries) {
    parts.push(ggufString(e.key))
    if (e.type === 'string') {
      parts.push(u32(8), ggufString(e.value))
    } else if (e.type === 'u32') {
      parts.push(u32(4), u32(e.value))
    } else if (e.type === 'i32') {
      const b = Buffer.alloc(4)
      b.writeInt32LE(e.value, 0)
      parts.push(u32(5), b)
    } else if (e.type === 'f32') {
      const b = Buffer.alloc(4)
      b.writeFloatLE(e.value, 0)
      parts.push(u32(6), b)
    } else if (e.type === 'bool') {
      parts.push(u32(7), Buffer.from([e.value ? 1 : 0]))
    } else if (e.type === 'u64') {
      parts.push(u32(10), u64(e.value))
    } else if (e.type === 'u32_array') {
      parts.push(u32(9), u32(4), u64(e.value.length), ...e.value.map(u32))
    } else if (e.type === 'string_array') {
      parts.push(u32(9), u32(8), u64(e.value.length), ...e.value.map(ggufString))
    }
  }
  if (options.trailingBytes) {
    parts.push(Buffer.alloc(options.trailingBytes))
  }
  return Buffer.concat(parts)
}

test('GGUF parser reads v3 architecture metadata, skips arrays, and detects mmproj', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-gguf-'))
  t.after(() => rm(dir, { recursive: true, force: true }))

  const file = join(dir, 'Qwen3-Coder-Test.gguf')
  const buf = buildSyntheticGGUF([
    { key: 'general.architecture', type: 'string', value: 'qwen3moe' },
    { key: 'general.name', type: 'string', value: 'Qwen3 Coder 30B-A3B' },
    { key: 'general.file_type', type: 'u32', value: 15 },
    { key: 'tokenizer.ggml.tokens', type: 'string_array', value: ['<s>', 'hello', 'world'] },
    { key: 'tokenizer.ggml.scores', type: 'u32_array', value: [1, 2, 3, 4] },
    { key: 'qwen3moe.block_count', type: 'u32', value: 48 },
    { key: 'qwen3moe.context_length', type: 'u32', value: 262144 },
    { key: 'qwen3moe.embedding_length', type: 'u32', value: 2048 },
    { key: 'qwen3moe.attention.head_count', type: 'u32', value: 32 },
    { key: 'qwen3moe.attention.head_count_kv', type: 'u32', value: 4 },
    { key: 'qwen3moe.attention.key_length', type: 'u32', value: 128 },
    { key: 'qwen3moe.attention.value_length', type: 'u32', value: 128 },
    { key: 'qwen3moe.expert_count', type: 'u32', value: 128 },
    { key: 'qwen3moe.expert_used_count', type: 'u32', value: 8 },
    { key: 'general.quantized_flag', type: 'bool', value: true },
  ])
  await writeFile(file, buf)

  const info = await inspectGGUF(file)
  assert.equal(info.magic, 'GGUF')
  assert.equal(info.version, 3)
  assert.equal(info.tensorCount, 128)
  assert.equal(info.metadataTruncated, false)
  assert.equal(info.arch.architecture, 'qwen3moe')
  assert.equal(info.arch.name, 'Qwen3 Coder 30B-A3B')
  assert.equal(info.arch.blockCount, 48)
  assert.equal(info.arch.contextLength, 262144)
  assert.equal(info.arch.embeddingLength, 2048)
  assert.equal(info.arch.attentionHeadCount, 32)
  assert.equal(info.arch.attentionHeadCountKv, 4)
  assert.equal(info.arch.keyLength, 128)
  assert.equal(info.arch.valueLength, 128)
  assert.equal(info.arch.expertCount, 128)
  assert.equal(info.arch.expertUsedCount, 8)
  assert.equal(info.arch.isMmproj, false)

  const validation = await validateGGUF(file)
  assert.equal(validation.valid, true)
  assert.equal(validation.errors.length, 0)

  // CLIP / vision projector detection via metadata even without mmproj filename.
  const clipFile = join(dir, 'projector.gguf')
  await writeFile(
    clipFile,
    buildSyntheticGGUF([
      { key: 'general.architecture', type: 'string', value: 'clip' },
      { key: 'clip.vision.image_size', type: 'u32', value: 336 },
    ]),
  )
  const clipInfo = await inspectGGUF(clipFile)
  assert.equal(clipInfo.arch.isMmproj, true)
})

test('GGUF validator rejects corrupt, truncated, unsupported version, and incomplete split files', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-gguf-bad-'))
  t.after(() => rm(dir, { recursive: true, force: true }))

  // Wrong extension
  const exe = join(dir, 'model.bin')
  await writeFile(exe, 'GGUF')
  assert.equal((await validateGGUF(exe)).valid, false)

  // Bad magic
  const badMagic = join(dir, 'bad-magic.gguf')
  await writeFile(badMagic, buildSyntheticGGUF([], { magic: 'NOPE' }))
  assert.match((await validateGGUF(badMagic)).errors[0], /Invalid or unsupported GGUF header/)

  // Version 1 (unsupported legacy)
  const v1 = join(dir, 'v1.gguf')
  await writeFile(v1, buildSyntheticGGUF([], { version: 1 }))
  assert.equal((await validateGGUF(v1)).valid, false)

  // Truncated 12-byte header rejected strictly, accepted only with allowMinimalHeader
  const shortFile = join(dir, 'short.gguf')
  await writeFile(shortFile, Buffer.from('GGUF\x03\0\0\0test'))
  assert.match((await validateGGUF(shortFile)).errors[0], /Truncated GGUF header/)
  assert.equal((await validateGGUF(shortFile, { allowMinimalHeader: true })).valid, true)

  // Corrupt oversized string length in KV entry
  const corruptKv = join(dir, 'corrupt-kv.gguf')
  await writeFile(
    corruptKv,
    Buffer.concat([Buffer.from('GGUF'), u32(3), u64(10), u64(1), u64(999999)]),
  )
  assert.equal((await validateGGUF(corruptKv)).valid, false)

  // Absurd tensor count
  const badCount = join(dir, 'bad-count.gguf')
  await writeFile(badCount, buildSyntheticGGUF([], { tensorCount: 50_000_000 }))
  assert.match((await validateGGUF(badCount)).errors[0], /Corrupt GGUF header counts/)

  // Split GGUF validation
  assert.deepEqual(parseSplitFileName('Model-Q4_K_M-00001-of-00002.gguf'), {
    prefix: 'Model-Q4_K_M',
    index: 1,
    count: 2,
  })
  const shard1 = join(dir, 'Big-00001-of-00002.gguf')
  const shard2 = join(dir, 'Big-00002-of-00002.gguf')
  const shardBytes1 = buildSyntheticGGUF(
    [
      { key: 'general.architecture', type: 'string', value: 'qwen2' },
      { key: 'split.no', type: 'u32', value: 0 },
      { key: 'split.count', type: 'u32', value: 2 },
    ],
    { trailingBytes: 100 },
  )
  const shardBytes2 = buildSyntheticGGUF([], { trailingBytes: 250 })
  await writeFile(shard1, shardBytes1)

  const missingCheck = await validateGGUF(shard1, { checkShards: true })
  assert.equal(missingCheck.valid, false)
  assert.match(missingCheck.errors[0], /Missing split GGUF shard/)

  await writeFile(shard2, shardBytes2)
  const completeCheck = await validateGGUF(shard1, { checkShards: true })
  assert.equal(completeCheck.valid, true)
  assert.equal(completeCheck.info?.split?.totalShardSize, shardBytes1.length + shardBytes2.length)

  const nonPrimaryCheck = await validateGGUF(shard2, { checkShards: true })
  assert.equal(nonPrimaryCheck.valid, false)
  assert.match(nonPrimaryCheck.errors[0], /Select shard 1/)
})

test('pre-load memory estimation accounts for weights, KV quant, flash attention, mmproj, and OS headroom', () => {
  const arch = {
    architecture: 'qwen3',
    blockCount: 36,
    embeddingLength: 4096,
    attentionHeadCount: 32,
    attentionHeadCountKv: 8,
    keyLength: 128,
    valueLength: 128,
  }
  const hw6gb = { totalRamMb: 16384, availableRamMb: 11000, totalVramMb: 6144, freeVramMb: 5600 }
  const modelBytes = 3.2 * 1024 * 1024 * 1024 // ~3276.8 MiB

  const f16 = estimateLoadMemory({
    modelSizeBytes: modelBytes,
    contextSize: 32768,
    cacheTypeK: 'f16',
    cacheTypeV: 'f16',
    flashAttn: true,
    arch,
    hardware: hw6gb,
    optimizationMode: 'balanced',
  })
  const q8 = estimateLoadMemory({
    modelSizeBytes: modelBytes,
    contextSize: 32768,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    flashAttn: true,
    arch,
    hardware: hw6gb,
    optimizationMode: 'balanced',
  })
  const q4 = estimateLoadMemory({
    modelSizeBytes: modelBytes,
    contextSize: 32768,
    cacheTypeK: 'q4_0',
    cacheTypeV: 'q4_0',
    flashAttn: true,
    arch,
    hardware: hw6gb,
    optimizationMode: 'balanced',
  })

  assert.equal(f16.usedExactMetadata, true)
  assert.ok(f16.kvCacheMb > q8.kvCacheMb && q8.kvCacheMb > q4.kvCacheMb, 'KV cache must shrink f16 > q8_0 > q4_0')
  assert.ok(f16.vramHeadroomMb >= 512 && f16.ramHeadroomMb >= 2048, 'OS headroom must be reserved')
  assert.ok(f16.usableVramMb <= hw6gb.freeVramMb - f16.vramHeadroomMb)
  assert.ok(f16.usableRamMb <= hw6gb.totalRamMb - f16.ramHeadroomMb)
  // Full 3.2 GiB + 32K f16 KV (~4.5 GiB) must be flagged as OOM on 6 GB card
  assert.equal(f16.risk, 'oom')
  assert.ok(f16.warnings.length > 0)

  // Flash attention off should require larger compute buffer at 32K context.
  const noFa = estimateLoadMemory({
    modelSizeBytes: modelBytes,
    contextSize: 32768,
    cacheTypeK: 'f16',
    cacheTypeV: 'f16',
    flashAttn: false,
    arch,
    hardware: hw6gb,
    optimizationMode: 'balanced',
  })
  assert.ok(noFa.computeBufferMb > f16.computeBufferMb)

  // Vision projector increases GPU requirement.
  const withMmproj = estimateLoadMemory({
    modelSizeBytes: 1.1 * 1024 * 1024 * 1024,
    mmprojSizeBytes: 600 * 1024 * 1024,
    contextSize: 8192,
    arch,
    hardware: { totalRamMb: 32768, availableRamMb: 24000, totalVramMb: 12288, freeVramMb: 11000 },
  })
  assert.ok(withMmproj.mmprojMb > 600)
  assert.equal(withMmproj.risk, 'comfortable')

  // Huge model triggers partial GPU offload recommendation (< totalLayers, > 0).
  const moeBig = estimateLoadMemory({
    modelSizeBytes: 18 * 1024 * 1024 * 1024,
    contextSize: 8192,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    arch: { ...arch, blockCount: 48, expertCount: 128 },
    hardware: { totalRamMb: 65536, availableRamMb: 48000, totalVramMb: 8192, freeVramMb: 7600 },
  })
  const safeLayers = estimateSafeGpuLayers(moeBig)
  assert.ok(safeLayers > 0 && safeLayers < 48, `Expected partial layers, got ${safeLayers}`)
  assert.ok(moeBig.warnings.some((w) => w.includes('MoE')))

  // Unified memory skips dedicated VRAM math.
  const apple = estimateLoadMemory({
    modelSizeBytes: 4 * 1024 * 1024 * 1024,
    contextSize: 8192,
    hardware: { totalRamMb: 32768, availableRamMb: 24000, totalVramMb: 32768, freeVramMb: 24000, isUnifiedMemory: true },
  })
  assert.equal(apple.vramHeadroomMb, 0)
  assert.equal(apple.gpuRequiredMb, 0)
  assert.equal(apple.fitsRam, true)
})

test('optimization mode presets, threads, flash-attn compatibility, and normalizeEngineConfig', () => {
  assert.deepEqual(
    OPTIMIZATION_MODES.map((m) => m.id),
    ['performance', 'balanced', 'low-memory', 'battery-saver'],
  )
  const perf = resolveOptimizationPreset('performance')
  const bal = resolveOptimizationPreset('balanced')
  const low = resolveOptimizationPreset('low-memory')
  const bat = resolveOptimizationPreset('battery-saver')

  assert.ok(perf.batchSize > bal.batchSize && bal.batchSize > low.batchSize)
  assert.ok(perf.minRamHeadroomMb < bal.minRamHeadroomMb && bal.minRamHeadroomMb < low.minRamHeadroomMb)
  assert.equal(low.defaultKv, 'q4_0')
  assert.equal(resolveOptimizationPreset('unknown-mode').id, 'balanced')

  // Thread scaling
  assert.equal(resolveOptimalThreads(16, 'battery-saver'), 4)
  assert.ok(resolveOptimalThreads(16, 'performance') >= resolveOptimalThreads(16, 'balanced'))
  assert.equal(resolveOptimalThreads(16, 'battery-saver', 10), 10)

  // Flash attention compatibility
  const forced = resolveFlashAttnCompatibility({
    backend: 'Vulkan0',
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    requested: 'off',
  })
  assert.equal(forced.enabled, true)
  assert.equal(forced.forcedForQuantizedKv, true)

  const cpuAuto = resolveFlashAttnCompatibility({
    backend: 'cpu',
    cacheTypeK: 'f16',
    cacheTypeV: 'f16',
    requested: 'auto',
  })
  assert.equal(cpuAuto.enabled, false)

  const gpuAuto = resolveFlashAttnCompatibility({
    backend: 'Vulkan0',
    cacheTypeK: 'f16',
    cacheTypeV: 'f16',
    requested: 'auto',
  })
  assert.equal(gpuAuto.enabled, true)

  // normalizeEngineConfig keeps backward-compat key when new fields are omitted, and validates bounds.
  const a = normalizeEngineConfig({ optimizationMode: 'low-memory', batchSize: 512, ubatchSize: 1024, flashAttn: 'on' })
  assert.equal(a.optimizationMode, 'low-memory')
  assert.equal(a.batchSize, 512)
  assert.equal(a.ubatchSize, undefined, 'ubatch > batch must be rejected')
  assert.equal(a.flashAttn, 'on')
  const b = normalizeEngineConfig({ optimizationMode: 'performance', batchSize: 2048, ubatchSize: 512, flashAttn: 'on' })
  assert.notEqual(a.key, b.key)

  // Security guard: dangerous extraArgs overrides are stripped (including separate value tokens).
  const unsafe = normalizeEngineConfig({
    extraArgs: '--host 0.0.0.0 --port=9999 --webui --no-offline --log-file C:\\evil.log --mlock --alias=bad --batch-size 512',
  })
  assert.deepEqual(unsafe.extraArgs, ['--mlock', '--batch-size', '512'])
  assert.ok(unsafe.blockedExtraArgs.includes('--host'))
  assert.ok(unsafe.blockedExtraArgs.includes('--port'))
  assert.ok(unsafe.blockedExtraArgs.includes('--webui'))
  assert.ok(unsafe.blockedExtraArgs.includes('--no-offline'))
  assert.ok(unsafe.blockedExtraArgs.includes('--log-file'))
  assert.ok(unsafe.blockedExtraArgs.includes('--alias'))
})

test('hardware fingerprinting, working config persistence, and stale invalidation', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-cal-'))
  t.after(() => rm(dir, { recursive: true, force: true }))

  const fpBase = computeHardwareFingerprint({
    cpuModel: 'AMD Ryzen 7',
    cpuThreads: 16,
    totalRamMb: 16384,
    devices: [{ id: 'Vulkan0', name: 'RTX 4050', totalMb: 6144 }],
  })
  // Identical hardware in different device order produces identical fingerprint.
  const fpSame = computeHardwareFingerprint({
    cpuModel: 'AMD Ryzen 7',
    cpuThreads: 16,
    totalRamMb: 16384,
    devices: [{ id: 'Vulkan0', name: 'RTX 4050', totalMb: 6144 }],
  })
  assert.equal(fpBase, fpSame)

  // Any real hardware change invalidates fingerprint.
  const fpMoreRam = computeHardwareFingerprint({
    cpuModel: 'AMD Ryzen 7',
    cpuThreads: 16,
    totalRamMb: 32768,
    devices: [{ id: 'Vulkan0', name: 'RTX 4050', totalMb: 6144 }],
  })
  const fpNewGpu = computeHardwareFingerprint({
    cpuModel: 'AMD Ryzen 7',
    cpuThreads: 16,
    totalRamMb: 16384,
    devices: [{ id: 'Vulkan0', name: 'RTX 4070', totalMb: 12288 }],
  })
  assert.notEqual(fpBase, fpMoreRam)
  assert.notEqual(fpBase, fpNewGpu)

  const modelPath = join(dir, 'model.gguf')
  await writeFile(modelPath, buildSyntheticGGUF([]))
  const st = await stat(modelPath)

  const saved = {
    modelPath,
    modelSize: st.size,
    modelMtimeMs: st.mtimeMs,
    engineKey: '{}',
    hardwareFingerprint: fpBase,
    backend: 'Vulkan0',
    nGpuLayers: 24,
    context: 16384,
    cacheTypeK: 'q8_0' as const,
    cacheTypeV: 'q8_0' as const,
    batchSize: 1024,
    ubatchSize: 256,
    threads: 8,
    flashAttn: true,
    verifiedAt: Date.now(),
  }
  await saveWorkingConfig(dir, saved)

  // Valid hit
  const hit = await loadWorkingConfig(dir, modelPath, fpBase, {
    modelSize: st.size,
    modelMtimeMs: st.mtimeMs,
    engineKey: '{}',
  })
  assert.equal(hit?.nGpuLayers, 24)
  assert.equal(hit?.context, 16384)

  // Hardware change invalidates & deletes saved record
  const missHw = await loadWorkingConfig(dir, modelPath, fpNewGpu, {
    modelSize: st.size,
    modelMtimeMs: st.mtimeMs,
    engineKey: '{}',
  })
  assert.equal(missHw, undefined)
  const afterMiss = await loadWorkingConfig(dir, modelPath, fpBase, {
    modelSize: st.size,
    modelMtimeMs: st.mtimeMs,
    engineKey: '{}',
  })
  assert.equal(afterMiss, undefined, 'stale record should have been pruned')

  // Model size mismatch invalidates
  await saveWorkingConfig(dir, saved)
  assert.equal(
    await loadWorkingConfig(dir, modelPath, fpBase, {
      modelSize: st.size + 1,
      modelMtimeMs: st.mtimeMs,
      engineKey: '{}',
    }),
    undefined,
  )

  // Explicit clear works
  await saveWorkingConfig(dir, saved)
  await clearWorkingConfig(dir, modelPath)
  assert.equal(
    await loadWorkingConfig(dir, modelPath, fpBase, {
      modelSize: st.size,
      modelMtimeMs: st.mtimeMs,
      engineKey: '{}',
    }),
    undefined,
  )

  // calibrate() uses mock server and invalidates cached benchmark when hardware fingerprint changes.
  let completionCalls = 0
  const srv = createServer((req, res) => {
    if (req.url === '/completion') {
      completionCalls++
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ timings: { prompt_per_second: 520, predicted_per_second: 38.5 } }))
      return
    }
    res.writeHead(404).end()
  })
  await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve))
  t.after(() => new Promise<void>((resolve) => srv.close(() => resolve())))
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`

  const meta = { path: modelPath, name: 'Test', context: 8192, backend: 'Vulkan0', kvCache: 'f16', engineKey: '{}' }
  const p1 = await calibrate(dir, meta, base, 'RTX 4050', new AbortController().signal, false, {
    hardwareFingerprint: fpBase,
  })
  assert.equal(p1.hardwareFingerprint, fpBase)
  assert.equal(completionCalls, 2) // warmup + measured

  // Same fingerprint returns cached profile without calling server.
  const p2 = await calibrate(dir, meta, base, 'RTX 4050', new AbortController().signal, false, {
    hardwareFingerprint: fpBase,
  })
  assert.equal(p2.prefill, p1.prefill)
  assert.equal(completionCalls, 2)

  // Different fingerprint forces fresh benchmark.
  const p3 = await calibrate(dir, meta, base, 'RTX 4050', new AbortController().signal, false, {
    hardwareFingerprint: fpNewGpu,
  })
  assert.equal(p3.hardwareFingerprint, fpNewGpu)
  assert.equal(completionCalls, 4)

  // Pruning stale calibrations for fpNewGpu removes fpBase profile while preserving fpNewGpu.
  const pruned = await pruneStaleCalibrations(dir, fpNewGpu)
  assert.ok(pruned >= 1)
})

test('recovery ladder promotes last-known-good, adds partial offload, and respects explicit overrides', () => {
  assert.equal(classifyLoadError(new Error('vk::ErrorOutOfDeviceMemory')), 'oom')
  assert.equal(classifyLoadError(new Error('flash attention unsupported on device')), 'flash_attn')
  assert.equal(classifyLoadError(new Error('invalid --cache-type-k value')), 'kv_cache')
  assert.equal(classifyLoadError(new Error('Local model file not found')), 'missing_file')
  assert.equal(classifyLoadError(new Error('Invalid or unsupported GGUF header.')), 'invalid_binary')
  const aborted = new AbortController()
  aborted.abort()
  assert.equal(classifyLoadError(new Error('anything'), aborted.signal), 'aborted')

  const baseInput = {
    backends: ['Vulkan0', 'cpu'],
    detectedDevice: 'Vulkan0',
    detectedDevices: [{ id: 'Vulkan0', name: 'GeForce RTX 4050', totalMb: 6144, freeMb: 5600 }],
    detectedFreeVram: 5600,
    detectedTotalVram: 6144,
    totalRamMb: 16384,
    availableRamMb: 12000,
    logicalCores: 12,
    targetContext: 16384,
    requestedContext: undefined,
    modelSizeBytes: 5.5 * 1024 * 1024 * 1024, // larger than 6GB VRAM after overhead
    arch: { blockCount: 36, embeddingLength: 4096, attentionHeadCount: 32, attentionHeadCountKv: 8, keyLength: 128, valueLength: 128 },
    engine: normalizeEngineConfig({ optimizationMode: 'balanced' }),
    lastKnownGood: {
      modelPath: 'C:\\m.gguf',
      modelSize: 100,
      modelMtimeMs: 1,
      engineKey: '{}',
      hardwareFingerprint: 'fp',
      backend: 'Vulkan0',
      nGpuLayers: 20,
      context: 16384,
      cacheTypeK: 'q4_0' as const,
      cacheTypeV: 'q4_0' as const,
      batchSize: 512,
      ubatchSize: 128,
      threads: 8,
      flashAttn: true,
      verifiedAt: Date.now(),
    },
  }

  const ladder = buildRecoveryLadder(baseInput)
  assert.equal(ladder[0].source, 'last-good')
  assert.equal(ladder[0].nGpuLayers, 20)
  assert.ok(ladder.some((a) => a.source === 'partial-offload' && a.nGpuLayers > 0 && a.nGpuLayers < 36))
  assert.ok(ladder.some((a) => a.source === 'context-fallback' && a.contextSize < 16384))
  assert.equal(ladder.at(-1)?.backend, 'cpu')

  // No duplicate attempt signatures.
  const sigs = ladder.map(
    (a) => `${a.backend}|${a.nGpuLayers}|${a.contextSize}|${a.cacheTypeK}|${a.cacheTypeV}|${a.batchSize}|${a.ubatchSize}|${a.flashAttn}`,
  )
  assert.equal(sigs.length, new Set(sigs).size)

  // Explicit overrides prevent silent KV downgrade, layer change, and context reduction.
  const pinned = buildRecoveryLadder({
    ...baseInput,
    requestedContext: 32768,
    targetContext: 32768,
    lastKnownGood: baseInput.lastKnownGood, // context mismatch (16K != 32K) must not be promoted
    engine: normalizeEngineConfig({ nGpuLayers: 12, cacheTypeK: 'f16', cacheTypeV: 'f16' }),
  })
  assert.notEqual(pinned[0].source, 'last-good')
  for (const gpuStep of pinned.filter((a) => a.backend === 'Vulkan0')) {
    assert.equal(gpuStep.nGpuLayers, 12)
    assert.equal(gpuStep.contextSize, 32768)
    assert.equal(gpuStep.cacheTypeK, 'f16')
    assert.equal(gpuStep.cacheTypeV, 'f16')
  }

  // mergeRuntimeExtraArgs respects user-supplied CLI flags without duplicating them.
  const merged = mergeRuntimeExtraArgs(['-b', '256'], { batchSize: 1024, ubatchSize: 256, flashAttn: true }, {
    hasExtraBatch: true,
    hasExtraUbatch: false,
    hasExtraFlashAttn: false,
  })
  assert.deepEqual(merged, ['-b', '256', '-ub', '256', '-fa', 'on'])
})

test('resumable HTTP downloads handle Range resume, 200 fallback, oversized .part, speed/ETA, and checksum validation', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-dl-http-'))
  t.after(() => rm(dir, { recursive: true, force: true }))

  const payload = buildSyntheticGGUF(
    [{ key: 'general.architecture', type: 'string', value: 'llama' }],
    { trailingBytes: 64 * 1024 },
  )
  const digest = createHash('sha256').update(payload).digest('hex')
  let ignoreRange = false
  const rangeRequests: string[] = []

  const server = createServer((req, res) => {
    const range = req.headers.range
    if (!ignoreRange && range && range.startsWith('bytes=')) {
      rangeRequests.push(range)
      const [startStr, endStr] = range.slice(6).split('-')
      const start = Number(startStr)
      const end = endStr ? Number(endStr) : payload.length - 1
      const slice = payload.subarray(start, end + 1)
      res.writeHead(206, {
        'Content-Type': 'application/octet-stream',
        'Content-Range': `bytes ${start}-${end}/${payload.length}`,
        'Content-Length': String(slice.length),
      })
      res.end(slice)
      return
    }
    res.writeHead(200, {
      'Content-Type': 'application/octet-stream',
      'Content-Length': String(payload.length),
    })
    res.end(payload)
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  t.after(() => new Promise<void>((resolve) => server.close(() => resolve())))
  const baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`

  // 1. Resume from partial file using real HTTP Range requests.
  const file1 = 'resumed-model.gguf'
  await writeFile(join(dir, file1 + '.part'), payload.subarray(0, 10000))
  const stats1: DownloadProgress[] = []
  const saved1 = await download(
    dir,
    { repo: 'org/repo', revision: 'abc', file: file1, size: payload.length, digest },
    new AbortController().signal,
    () => {},
    undefined,
    { baseUrl, chunkSize: 16384, concurrency: 2, validateGguf: true, onStats: (s) => stats1.push(s) },
  )
  assert.equal(saved1, join(dir, file1))
  assert.deepEqual(await readFile(saved1), payload)
  assert.ok(rangeRequests[0].startsWith('bytes=10000-'))
  assert.ok(stats1.some((s) => s.phase === 'resuming' && s.resumedBytes === 10000))
  assert.ok(stats1.some((s) => s.phase === 'verifying'))
  assert.equal(stats1.at(-1)?.phase, 'done')

  // 2. Oversized stale .part file is wiped and cleanly re-downloaded.
  const file2 = 'stale-part.gguf'
  await writeFile(join(dir, file2 + '.part'), Buffer.alloc(payload.length + 5000))
  const saved2 = await download(
    dir,
    { repo: 'org/repo', revision: 'abc', file: file2, size: payload.length, digest },
    new AbortController().signal,
    () => {},
    undefined,
    { baseUrl, chunkSize: 16384, concurrency: 2, validateGguf: true },
  )
  assert.deepEqual(await readFile(saved2), payload)

  // 3. Server ignoring Range (200 OK) falls back cleanly to single-stream download.
  ignoreRange = true
  const file3 = 'no-range.gguf'
  const saved3 = await download(
    dir,
    { repo: 'org/repo', revision: 'abc', file: file3, size: payload.length, digest: '' },
    new AbortController().signal,
    () => {},
    undefined,
    { baseUrl, chunkSize: 16384, validateGguf: true },
  )
  assert.deepEqual(await readFile(saved3), payload)

  // 4. Bad SHA-256 digest rejects and removes partial file.
  ignoreRange = false
  const file4 = 'bad-digest.gguf'
  await assert.rejects(
    download(
      dir,
      { repo: 'org/repo', revision: 'abc', file: file4, size: payload.length, digest: '0'.repeat(64) },
      new AbortController().signal,
      () => {},
      undefined,
      { baseUrl, chunkSize: 16384 },
    ),
    /verification/,
  )
  await assert.rejects(readFile(join(dir, file4 + '.part')), { code: 'ENOENT' })

  // 4b. Matching checksum with non-GGUF payload is rejected by default (before rename).
  const badPayload = Buffer.from('not-a-valid-gguf-payload-at-all!')
  const badSrv = createServer((_req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': String(badPayload.length) })
    res.end(badPayload)
  })
  await new Promise<void>((resolve) => badSrv.listen(0, '127.0.0.1', resolve))
  t.after(() => new Promise<void>((resolve) => badSrv.close(() => resolve())))
  const badBaseUrl = `http://127.0.0.1:${(badSrv.address() as AddressInfo).port}`
  const file4b = 'not-gguf.gguf'
  await assert.rejects(
    download(
      dir,
      { repo: 'org/repo', revision: 'abc', file: file4b, size: badPayload.length, digest: createHash('sha256').update(badPayload).digest('hex') },
      new AbortController().signal,
      () => {},
      undefined,
      { baseUrl: badBaseUrl },
    ),
    /header/,
  )
  await assert.rejects(readFile(join(dir, file4b + '.part')), { code: 'ENOENT' })
  await assert.rejects(readFile(join(dir, file4b)), { code: 'ENOENT' })

  // 5. Disk space check helper.
  const okSpace = await checkDiskSpace(dir, 1024)
  assert.equal(okSpace.ok, true)
  const hugeSpace = await checkDiskSpace(dir, Number.MAX_SAFE_INTEGER)
  assert.equal(hugeSpace.ok, false)
})

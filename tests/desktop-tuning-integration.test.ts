import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { inspectGGUF } from '../desktop/gguf.js'
import { estimateLoadMemory, catalog } from '../desktop/catalog.js'
import { rankQuants, evaluateFit, recommendCatalogModels } from '../desktop/recommendations.js'
import { autotuneModelConfig } from '../desktop/autotune.js'
import { calibrate } from '../desktop/calibration.js'
import { parseWindowsCimMemory } from '../desktop/sysmem.js'
import {
  buildOptimalLaunchPlan,
  parseServerCapabilities,
  shouldUseHybridMemoryFlags,
} from '../desktop/local.js'

const hardware = {
  totalRamMb: 16384,
  availableRamMb: 11000,
  totalVramMb: 6144,
  freeVramMb: 5000,
  device: 'Vulkan1',
  logicalCores: 8,
}
const u64 = (n: number) => {
  const b = Buffer.alloc(8)
  b.writeBigUInt64LE(BigInt(n))
  return b
}
const u32 = (n: number) => {
  const b = Buffer.alloc(4)
  b.writeUInt32LE(n)
  return b
}
function shard(layer: number, span: number) {
  const tensor = (name: string, type: number, offset: number) =>
    Buffer.concat([u64(name.length), Buffer.from(name), u32(1), u64(16), u32(type), u64(offset)])
  const prefix = 'blk.' + layer + '.'
  const header = Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(3),
    u64(0),
    tensor(prefix + 'ffn_up_exps.weight', 12, 96),
    tensor(prefix + 'ffn_up_shexp.weight', 0, 0),
    tensor(prefix + 'ffn_gate_inp.weight', 1, 64),
  ])
  return Buffer.concat([header, Buffer.alloc(((32 - (header.length % 32)) % 32) + 96 + span)])
}

test('mixed split GGUF measures each layer by sorted offsets and excludes router and shared weights from spill', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-shards-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const path = join(dir, 'demo-00001-of-00002.gguf')
  await writeFile(path, shard(0, 128))
  assert.equal((await inspectGGUF(path)).arch.layout, undefined)
  await writeFile(join(dir, 'demo-00002-of-00002.gguf'), shard(1, 384))
  const { arch } = await inspectGGUF(path)
  const layout = arch.layout!
  assert.deepEqual(layout.groups, { shared: 128, router: 64, experts: 512 })
  assert.deepEqual(layout.routed, [128, 384])
  assert.equal(layout.bytes, 704)
  assert.equal(layout.types[12], 512)
  const estimate = estimateLoadMemory({
    hardware,
    contextSize: 4096,
    modelSizeBytes: 4096,
    cpuMoeLayers: 1,
    arch: { ...arch, blockCount: 2, expertCount: 4, embeddingLength: 128, attentionHeadCount: 2 },
  })
  assert.equal(estimate.cpuWeightsMb * 1048576, 128)
  assert.equal(estimate.gpuWeightsMb * 1048576, 576)
})
test('catalog and picker use the same ranking across all variants and respect zero free VRAM', () => {
  const hw = { ...hardware, freeVramMb: 0 }
  const all = rankQuants(hw)
  assert.deepEqual(
    all.map((m) => m.best),
    recommendCatalogModels(hw),
  )
  assert.ok(all.every((m) => m.best.offload === 'cpu'))
  assert.equal(all.flatMap((m) => m.variants).length, catalog.flatMap((m) => m.quants).length)
  const m = catalog[0]
  const metadata = new Map([[m.quants[0].parts[0].file, { contextLength: 4096 }]])
  const picked = rankQuants(hardware, 'balanced', metadata).find((v) => v.best.modelId === m.id)!
  assert.equal(
    picked.best.recommendedContext,
    evaluateFit(m.quants[0].size, hardware, { contextLength: 4096 }).context,
  )
})
test('timing failures cannot win and results can seed the profile without a third sample', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-speeds-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const path = join(dir, 'model.gguf')
  await writeFile(path, 'sample')
  let calls = 0
  const tuned = await autotuneModelConfig({
    hardware,
    contextSize: 4096,
    modelSizeBytes: 1e9,
    maxBenchmarks: 2,
    benchmark: async () =>
      ++calls === 1 ? { prefill: 0, decode: 0 } : { prefill: 950, decode: 38 },
  })
  assert.equal(tuned.benchmarked, 1)
  assert.equal(tuned.best.measuredDecode, 38)
  const model = {
    name: 'demo',
    path,
    context: 4096,
    backend: 'Vulkan1',
    kvCache: 'f16',
    engineKey: 'test',
  }
  const signal = new AbortController().signal
  const profile = await calibrate(
    dir,
    { ...model, trialSpeed: { prefill: 950, decode: 38 } },
    'invalid',
    'GPU',
    signal,
  )
  assert.equal(profile.decode, 38)
  assert.deepEqual(await calibrate(dir, model, 'invalid', 'GPU', signal), profile)
})

test('Qwen4 accounts separately for the lazy table, CPU embedding and routed expert storage',()=>{
 const MiB=1048576
 const layout={bytes:32000*MiB,experts:8000*MiB,count:6,
   layers:[5000*MiB,5000*MiB],routed:[4000*MiB,4000*MiB],
   groups:{ngram:21000*MiB,embedding:1000*MiB},types:{}}
 const arch={architecture:'qwen4exp',expertCount:256,blockCount:2,layout}
 const input={modelSizeBytes:layout.bytes,hardware,arch,contextSize:4096,cpuMoeLayers:1}
 const result=estimateLoadMemory(input)
 assert.equal(result.streamedTableMb,21000)
 assert.equal(result.weightsMb,11000)
 assert.equal(result.estimatedExpertMb,8000)
 assert.equal(result.cpuWeightsMb,5000)
 assert.equal(result.gpuWeightsMb,6000)
 for(const override of [{eagerTable:true},{architecture:'other'}]){
   const eager=estimateLoadMemory({...input,arch:{...arch,...override}})
   assert.equal(eager.streamedTableMb,0)
   assert.equal(eager.weightsMb,32000)
 }
})

test('parseWindowsCimMemory converts KiB values and ignores corrupt payloads', () => {
  const ok = parseWindowsCimMemory(
    '{"TotalVisibleMemorySize":16777216,"FreePhysicalMemory":8388608,"TotalVirtualMemorySize":25165824,"FreeVirtualMemory":4194304}',
  )
  assert.deepEqual(ok, {
    totalPhysicalMb: 16384,
    freePhysicalMb: 8192,
    commitLimitMb: 24576,
    commitFreeMb: 4096,
  })
  assert.deepEqual(parseWindowsCimMemory('not json'), {})
  assert.deepEqual(parseWindowsCimMemory(''), {})
})

test('CUDA hybrid launch plan emits lazy/mmap/no-repack/cache-ram/fit flags and guards low commit', () => {
  const MiB = 1048576
  const layout = {
    bytes: 34000 * MiB,
    experts: 11000 * MiB,
    count: 10,
    layers: Array.from({ length: 40 }, () => 300 * MiB),
    routed: Array.from({ length: 40 }, () => 275 * MiB),
    groups: { ngram: 21760 * MiB, embedding: 600 * MiB },
    types: {},
  }
  const arch = {
    architecture: 'qwen4exp',
    expertCount: 256,
    expertUsedCount: 8,
    blockCount: 40,
    embeddingLength: 2048,
    attentionHeadCount: 16,
    attentionHeadCountKv: 2,
    layout,
  }
  const caps = parseServerCapabilities(
    '--n-cpu-moe N\n--flash-attn\n--cache-type-k\n--cache-type-v\n--lazy-mode MODE\n--load-mode MODE\n--no-repack\n--cache-ram N\n--fit [on|off]\n--cache-reuse N\n',
    'cuda/llama-server.exe',
    true,
  )
  assert.equal(caps.lazyMode, true)
  assert.equal(caps.loadMode, true)
  assert.equal(caps.noRepack, true)
  assert.equal(caps.cacheRam, true)
  assert.equal(caps.fit, true)

  const plan = buildOptimalLaunchPlan({
    hardware: {
      totalRamMb: 16384,
      availableRamMb: 9000,
      commitFreeMb: 4200,
      totalVramMb: 6144,
      freeVramMb: 5000,
      device: 'CUDA0',
      logicalCores: 12,
    },
    modelSizeBytes: layout.bytes,
    arch,
    contextSize: 8192,
    capabilities: caps,
  })
  assert.equal(plan.strategy, 'moe-hybrid')
  assert.ok(plan.cpuMoeLayers > 0)
  assert.ok(plan.extraArgs.includes('--no-repack'))
  assert.ok(plan.extraArgs.includes('--load-mode'))
  assert.ok(plan.extraArgs.includes('--lazy-mode'))
  assert.ok(plan.extraArgs.includes('--cache-ram'))
  assert.ok(plan.extraArgs.includes('--fit'))
  assert.equal(
    shouldUseHybridMemoryFlags({
      streamedTableMb: 0,
      strategy: 'full-gpu',
      risk: 'comfortable',
      weightsMb: 1000,
      usableVramMb: 4500,
      isDedicated: true,
    }),
    false,
  )

  const lowCommit = estimateLoadMemory({
    modelSizeBytes: layout.bytes,
    arch,
    contextSize: 8192,
    cpuMoeLayers: 35,
    hardware: {
      totalRamMb: 16384,
      availableRamMb: 9000,
      commitFreeMb: 512,
      totalVramMb: 6144,
      freeVramMb: 5000,
    },
  })
  assert.equal(lowCommit.risk, 'oom')
  assert.ok(lowCommit.warnings.some((w) => w.includes('commit memory')))
})

test('GGUF parser extracts attention.recurrent_layers and reduces KV cache to attention layers plus fixed state', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-recurrent-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const path = join(dir, 'hybrid.gguf')
  const str = (s: string) => Buffer.concat([u64(s.length), Buffer.from(s)])
  const kvStr = (k: string, v: string) => Buffer.concat([str(k), u32(8), str(v)])
  const kvU32 = (k: string, v: number) => Buffer.concat([str(k), u32(4), u32(v)])
  const flags = Array.from({ length: 40 }, (_, i) => (i % 4 === 3 ? 0 : 1))
  const kvBoolArr = (k: string, arr: number[]) =>
    Buffer.concat([str(k), u32(9), u32(7), u64(arr.length), Buffer.from(arr)])
  const buf = Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(0),
    u64(8),
    kvStr('general.architecture', 'qwen4exp'),
    kvU32('qwen4exp.block_count', 40),
    kvU32('qwen4exp.embedding_length', 2048),
    kvU32('qwen4exp.attention.head_count', 16),
    kvU32('qwen4exp.attention.head_count_kv', 2),
    kvU32('qwen4exp.attention.key_length', 256),
    kvU32('qwen4exp.attention.value_length', 256),
    kvBoolArr('qwen4exp.attention.recurrent_layers', flags),
  ])
  await writeFile(path, buf)
  const info = await inspectGGUF(path)
  assert.equal(info.arch.attentionLayerCount, 10)
  assert.equal(info.arch.recurrentLayerCount, 30)

  const hybrid = estimateLoadMemory({
    modelSizeBytes: 15e9,
    arch: info.arch,
    contextSize: 32768,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    hardware: { totalRamMb: 16384, availableRamMb: 10000, totalVramMb: 6144, freeVramMb: 5080 },
  })
  const fullAttn = estimateLoadMemory({
    modelSizeBytes: 15e9,
    arch: { ...info.arch, attentionLayerCount: undefined, recurrentLayerCount: undefined },
    contextSize: 32768,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    hardware: { totalRamMb: 16384, availableRamMb: 10000, totalVramMb: 6144, freeVramMb: 5080 },
  })
  assert.equal(hybrid.kvLayerCount, 10)
  assert.equal(hybrid.recurrentStateMb, 66)
  assert.ok(hybrid.kvCacheMb < fullAttn.kvCacheMb * 0.35)
})

test('speculative decoding capability probe, config normalization, and 256K preset stay gated cleanly', async () => {
  const { CONTEXT_PRESETS, normalizeEngineConfig } = await import('../desktop/catalog.js')
  const { mergeRuntimeExtraArgs } = await import('../desktop/autotune.js')

  assert.ok(CONTEXT_PRESETS.includes(262144))
  assert.equal(normalizeEngineConfig({}).specType, undefined)
  const mtpCfg = normalizeEngineConfig({ specType: 'draft-mtp', specDraftMax: 1 })
  assert.equal(mtpCfg.specType, 'draft-mtp')
  assert.equal(mtpCfg.specDraftMax, 1)
  assert.equal(normalizeEngineConfig({ specType: 'bogus' as any }).specType, undefined)
  assert.equal(normalizeEngineConfig({ specType: 'draft-mtp', specDraftMax: 99 }).specDraftMax, undefined)

  const caps = parseServerCapabilities(
    '--spec-type none,draft-mtp,ngram-mod\n--spec-draft-n-max N\n',
    'cuda/llama-server.exe',
    true,
  )
  assert.equal(caps.specType, true)
  assert.equal(caps.draftMtp, true)
  assert.equal(caps.specDraftNMax, true)

  const emitted = mergeRuntimeExtraArgs(
    [],
    { batchSize: 512, ubatchSize: 256, flashAttn: true, specType: 'draft-mtp', specDraftMax: 1 },
    { hasExtraBatch: false, hasExtraUbatch: false, hasExtraFlashAttn: false },
    caps,
  )
  assert.ok(emitted.includes('--spec-type'))
  assert.ok(emitted.includes('draft-mtp'))
  assert.ok(emitted.includes('--spec-draft-n-max'))
  assert.ok(emitted.includes('1'))

  const unprobed = parseServerCapabilities('--flash-attn\n', 'old/llama-server.exe', true)
  const gated = mergeRuntimeExtraArgs(
    [],
    { batchSize: 512, ubatchSize: 256, flashAttn: true, specType: 'draft-mtp', specDraftMax: 1 },
    { hasExtraBatch: false, hasExtraUbatch: false, hasExtraFlashAttn: false },
    unprobed,
  )
  assert.equal(gated.includes('--spec-type'), false)

  const overridden = mergeRuntimeExtraArgs(
    ['--spec-type', 'ngram-mod'],
    { batchSize: 512, ubatchSize: 256, flashAttn: true, specType: 'draft-mtp', specDraftMax: 1 },
    { hasExtraBatch: false, hasExtraUbatch: false, hasExtraFlashAttn: false, hasExtraSpecType: true },
    caps,
  )
  assert.equal(overridden.filter((a) => a === '--spec-type').length, 1)
  assert.equal(overridden.includes('draft-mtp'), false)
})

test('balanced preset is less restrictive while strictAccuracy removes q4_0 KV fallback and cpuMoeLayers overrides auto', async () => {
  const { buildKvFallbackPlan, normalizeEngineConfig, resolveOptimizationPreset } = await import(
    '../desktop/catalog.js'
  )
  const balanced = resolveOptimizationPreset('balanced')
  assert.equal(balanced.vramHeadroomMb, 576)
  assert.equal(balanced.gpuOffloadBias, 0.92)
  assert.equal(balanced.maxAutoContext, 65536)

  const strictPlan = buildKvFallbackPlan(6144, 65536, undefined, undefined, false, true)
  assert.equal(strictPlan.some((a) => a.cacheTypeK === 'q4_0'), false)
  assert.equal(strictPlan[0].cacheTypeK, 'q8_0')

  const norm = normalizeEngineConfig({ cpuMoeLayers: 31, strictAccuracy: true })
  assert.equal(norm.cpuMoeLayers, 31)
  assert.equal(norm.strictAccuracy, true)

  const caps = parseServerCapabilities('--n-cpu-moe N\n--flash-attn\n', 'llama-server.exe', true)
  const plan = buildOptimalLaunchPlan({
    hardware: {
      totalRamMb: 16384,
      availableRamMb: 9000,
      totalVramMb: 6144,
      freeVramMb: 5920,
      device: 'CUDA0',
      logicalCores: 12,
    },
    modelSizeBytes: 15e9,
    arch: { architecture: 'qwen4exp', isMoe: true, expertCount: 256, blockCount: 41 },
    contextSize: 8192,
    engine: { cpuMoeLayers: 31, strictAccuracy: true },
    capabilities: caps,
  })
  assert.equal(plan.cpuMoeLayers, 31)
  assert.ok(plan.extraArgs.includes('--n-cpu-moe') && plan.extraArgs.includes('31'))
})

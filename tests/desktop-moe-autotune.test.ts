import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { loadWorkingConfig, saveWorkingConfig } from '../desktop/calibration.js'
import {
  estimateLoadMemory,
  estimateWeightSplit,
  normalizeEngineConfig,
} from '../desktop/catalog.js'
import { inspectGGUF } from '../desktop/gguf.js'
import {
  autotuneModelConfig,
  buildOptimalLaunchPlan,
  buildRecoveryLadder,
  parseServerCapabilities,
  probeServerCapabilities,
  type ServerCapabilities,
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

function buildSyntheticGGUF(
  entries: Array<{ key: string; type: 'string'; value: string } | { key: string; type: 'u32'; value: number }>,
): Buffer {
  const parts: Buffer[] = [Buffer.from('GGUF', 'ascii'), u32(3), u64(256), u64(entries.length)]
  for (const e of entries) {
    parts.push(ggufString(e.key))
    if (e.type === 'string') parts.push(u32(8), ggufString(e.value))
    else parts.push(u32(4), u32(e.value))
  }
  return Buffer.concat(parts)
}

const DENSE_4B_ARCH = {
  architecture: 'qwen3',
  blockCount: 36,
  embeddingLength: 2560,
  feedForwardLength: 9728,
  attentionHeadCount: 32,
  attentionHeadCountKv: 8,
  keyLength: 128,
  valueLength: 128,
  isMoe: false,
}

const DENSE_14B_ARCH = {
  architecture: 'qwen3',
  blockCount: 40,
  embeddingLength: 5120,
  feedForwardLength: 17408,
  attentionHeadCount: 40,
  attentionHeadCountKv: 8,
  keyLength: 128,
  valueLength: 128,
  isMoe: false,
}

const MOE_30B_A3B_ARCH = {
  architecture: 'qwen3moe',
  blockCount: 48,
  embeddingLength: 2048,
  feedForwardLength: 6144,
  expertFeedForwardLength: 768,
  expertCount: 128,
  expertUsedCount: 8,
  attentionHeadCount: 32,
  attentionHeadCountKv: 4,
  keyLength: 128,
  valueLength: 128,
  isMoe: true,
}

const MODERN_HELP = `
usage: llama-server [options]
  -c, --ctx-size N              size of the prompt context
  -fa, --flash-attn [on|off|auto]  enable flash attention
  -ctk, --cache-type-k TYPE     KV cache data type for K
  -ctv, --cache-type-v TYPE     KV cache data type for V
  --n-cpu-moe N                 keep MoE weights of the first N layers in CPU
  -ot, --override-tensor EXPR   override tensor buffer type
  --cache-reuse N               min chunk size to attempt reusing from KV cache
  --slot-prompt-similarity N    how much prompt must match slot
  --no-mmap                     do not memory-map model
  --mlock                       force system to keep model in RAM
  --fit [on|off]                automatically adjust params to fit device memory
`

const LEGACY_HELP = `
usage: llama-server [options]
  -c, --ctx-size N              size of the prompt context
  -ngl, --n-gpu-layers N        number of layers to store in VRAM
  --no-mmap                     do not memory-map model
`

const FULL_CAPS: ServerCapabilities = parseServerCapabilities(MODERN_HELP, 'mock-modern')
const LEGACY_CAPS: ServerCapabilities = parseServerCapabilities(LEGACY_HELP, 'mock-legacy')

test('GGUF parser extracts MoE expert feed-forward, shared, and leading dense metadata', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-gguf-moe-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const file = join(dir, 'qwen3-moe.gguf')
  await writeFile(
    file,
    buildSyntheticGGUF([
      { key: 'general.architecture', type: 'string', value: 'qwen3moe' },
      { key: 'qwen3moe.block_count', type: 'u32', value: 48 },
      { key: 'qwen3moe.embedding_length', type: 'u32', value: 2048 },
      { key: 'qwen3moe.expert_count', type: 'u32', value: 128 },
      { key: 'qwen3moe.expert_used_count', type: 'u32', value: 8 },
      { key: 'qwen3moe.expert_feed_forward_length', type: 'u32', value: 768 },
      { key: 'qwen3moe.expert_shared_count', type: 'u32', value: 1 },
      { key: 'qwen3moe.expert_shared_feed_forward_length', type: 'u32', value: 1536 },
      { key: 'qwen3moe.leading_dense_block_count', type: 'u32', value: 3 },
    ]),
  )
  const info = await inspectGGUF(file)
  assert.equal(info.arch.isMoe, true)
  assert.equal(info.arch.expertCount, 128)
  assert.equal(info.arch.expertUsedCount, 8)
  assert.equal(info.arch.expertFeedForwardLength, 768)
  assert.equal(info.arch.expertSharedCount, 1)
  assert.equal(info.arch.expertSharedFeedForwardLength, 1536)
  assert.equal(info.arch.leadingDenseBlockCount, 3)

  const denseFile = join(dir, 'dense.gguf')
  await writeFile(
    denseFile,
    buildSyntheticGGUF([
      { key: 'general.architecture', type: 'string', value: 'qwen3' },
      { key: 'qwen3.block_count', type: 'u32', value: 36 },
    ]),
  )
  const denseInfo = await inspectGGUF(denseFile)
  assert.equal(denseInfo.arch.isMoe, false)
})

test('estimateWeightSplit distinguishes dense vs MoE and clamps ratios safely', () => {
  const dense = estimateWeightSplit(2800, DENSE_4B_ARCH)
  assert.equal(dense.isMoe, false)
  assert.equal(dense.estimatedAttentionMb, 2800)
  assert.equal(dense.estimatedExpertMb, 0)

  const moeExact = estimateWeightSplit(18000, MOE_30B_A3B_ARCH)
  assert.equal(moeExact.isMoe, true)
  assert.ok(moeExact.expertRatio >= 0.65 && moeExact.expertRatio <= 0.94)
  assert.ok(moeExact.estimatedExpertMb > moeExact.estimatedAttentionMb * 2)
  assert.ok(Math.abs(moeExact.estimatedAttentionMb + moeExact.estimatedExpertMb - 18000) < 0.2)

  // Empirical fallback when only expertCount is known.
  const moeFallback = estimateWeightSplit(18000, { expertCount: 128 })
  assert.equal(moeFallback.isMoe, true)
  assert.equal(moeFallback.expertRatio, 0.85)
  assert.equal(moeFallback.estimatedExpertMb, 15300)
  assert.equal(moeFallback.estimatedAttentionMb, 2700)
})

test('estimateLoadMemory handles dense 4B, dense 14B, MoE 30B-A3B on 6GB+32GB, and MoE on 24GB VRAM', () => {
  // 1. Dense 4B on 6 GB VRAM -> full-gpu, comfortable
  const dense4b = estimateLoadMemory({
    modelSizeBytes: 2.6 * 1024 * 1024 * 1024,
    contextSize: 8192,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    flashAttn: true,
    arch: DENSE_4B_ARCH,
    hardware: { totalRamMb: 16384, availableRamMb: 12000, totalVramMb: 6144, freeVramMb: 5600 },
  })
  assert.equal(dense4b.isMoe, false)
  assert.equal(dense4b.strategy, 'full-gpu')
  assert.equal(dense4b.recommendedCpuMoeLayers, 0)
  assert.equal(dense4b.risk, 'comfortable')

  // 2. Dense 14B on 6 GB VRAM -> partial-gpu (no expert spill)
  const dense14b = estimateLoadMemory({
    modelSizeBytes: 8.2 * 1024 * 1024 * 1024,
    contextSize: 8192,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    flashAttn: true,
    arch: DENSE_14B_ARCH,
    hardware: { totalRamMb: 32768, availableRamMb: 24000, totalVramMb: 6144, freeVramMb: 5600 },
  })
  assert.equal(dense14b.isMoe, false)
  assert.equal(dense14b.strategy, 'partial-gpu')
  assert.equal(dense14b.estimatedExpertMb, 0)
  assert.ok(dense14b.recommendedGpuLayers > 0 && dense14b.recommendedGpuLayers < 40)

  // 3. MoE 30B-A3B on 6 GB VRAM + 32 GB RAM -> moe-hybrid (NO false OOM!)
  const moe6gb = estimateLoadMemory({
    modelSizeBytes: 17.3 * 1024 * 1024 * 1024,
    contextSize: 16384,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    flashAttn: true,
    arch: MOE_30B_A3B_ARCH,
    hardware: { totalRamMb: 32768, availableRamMb: 24000, totalVramMb: 6144, freeVramMb: 5600 },
  })
  assert.equal(moe6gb.isMoe, true)
  assert.equal(moe6gb.strategy, 'moe-hybrid')
  assert.ok(moe6gb.recommendedCpuMoeLayers > 0 && moe6gb.recommendedCpuMoeLayers <= 48)
  assert.notEqual(moe6gb.risk, 'oom', 'MoE 30B-A3B fitting via --n-cpu-moe must NOT report false OOM')
  assert.match(moe6gb.explanation, /--n-cpu-moe/)
  assert.ok(moe6gb.warnings.some((w) => w.includes('MoE')))

  // Explicit cpuMoeLayers accurately shifts only routed experts to CPU RAM.
  const moeExplicit = estimateLoadMemory({
    modelSizeBytes: 17.3 * 1024 * 1024 * 1024,
    contextSize: 16384,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    flashAttn: true,
    nGpuLayers: 48,
    cpuMoeLayers: moe6gb.recommendedCpuMoeLayers,
    arch: MOE_30B_A3B_ARCH,
    hardware: { totalRamMb: 32768, availableRamMb: 24000, totalVramMb: 6144, freeVramMb: 5600 },
  })
  assert.equal(moeExplicit.strategy, 'moe-hybrid')
  assert.ok(moeExplicit.gpuRequiredMb < 5600)
  assert.ok(moeExplicit.cpuRequiredMb < 24000)
  assert.notEqual(moeExplicit.risk, 'oom')

  // 4. MoE 30B-A3B on 24 GB VRAM -> full-gpu, comfortable
  const moe24gb = estimateLoadMemory({
    modelSizeBytes: 17.3 * 1024 * 1024 * 1024,
    contextSize: 16384,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    flashAttn: true,
    arch: MOE_30B_A3B_ARCH,
    hardware: { totalRamMb: 65536, availableRamMb: 48000, totalVramMb: 24576, freeVramMb: 23500 },
  })
  assert.equal(moe24gb.isMoe, true)
  assert.equal(moe24gb.strategy, 'full-gpu')
  assert.equal(moe24gb.recommendedCpuMoeLayers, 0)
  assert.equal(moe24gb.risk, 'comfortable')
})

test('parseServerCapabilities & buildOptimalLaunchPlan never emit unsupported flags', async () => {
  assert.equal(FULL_CAPS.nCpuMoe, true)
  assert.equal(FULL_CAPS.overrideTensor, true)
  assert.equal(FULL_CAPS.flashAttn, true)
  assert.equal(FULL_CAPS.cacheTypeK, true)
  assert.equal(FULL_CAPS.cacheTypeV, true)
  assert.equal(FULL_CAPS.cacheReuse, true)
  assert.equal(FULL_CAPS.slotPromptSimilarity, true)
  assert.equal(FULL_CAPS.mmap, true)
  assert.equal(FULL_CAPS.mlock, true)
  assert.equal(FULL_CAPS.fit, true)

  assert.equal(LEGACY_CAPS.nCpuMoe, false)
  assert.equal(LEGACY_CAPS.flashAttn, false)
  assert.equal(LEGACY_CAPS.cacheTypeK, false)
  assert.equal(LEGACY_CAPS.cacheReuse, false)
  assert.equal(LEGACY_CAPS.slotPromptSimilarity, false)
  assert.equal(LEGACY_CAPS.mlock, false)
  assert.equal(LEGACY_CAPS.mmap, true)

  // Missing binary safely returns unprobed defaults without throwing.
  const missing = await probeServerCapabilities('C:\\does\\not\\exist\\llama-server.exe')
  assert.equal(missing.probed, false)
  assert.equal(missing.nCpuMoe, false)

  const hw6gb = {
    totalRamMb: 32768,
    availableRamMb: 24000,
    totalVramMb: 6144,
    freeVramMb: 5600,
    device: 'Vulkan0',
    logicalCores: 12,
  }

  // Modern binary emits --n-cpu-moe and --cache-reuse 256 for MoE 30B-A3B.
  const modernPlan = buildOptimalLaunchPlan({
    hardware: hw6gb,
    modelSizeBytes: 17.3 * 1024 * 1024 * 1024,
    arch: MOE_30B_A3B_ARCH,
    contextSize: 16384,
    capabilities: FULL_CAPS,
  })
  assert.equal(modernPlan.strategy, 'moe-hybrid')
  assert.ok(modernPlan.cpuMoeLayers > 0)
  assert.equal(modernPlan.nGpuLayers, 48)
  assert.ok(modernPlan.extraArgs.includes('--n-cpu-moe'))
  assert.equal(modernPlan.extraArgs[modernPlan.extraArgs.indexOf('--n-cpu-moe') + 1], String(modernPlan.cpuMoeLayers))
  assert.ok(modernPlan.extraArgs.includes('--cache-reuse'))
  assert.equal(modernPlan.extraArgs[modernPlan.extraArgs.indexOf('--cache-reuse') + 1], '256')

  // Legacy binary NEVER emits --n-cpu-moe, --cache-reuse, or -fa!
  const legacyPlan = buildOptimalLaunchPlan({
    hardware: hw6gb,
    modelSizeBytes: 17.3 * 1024 * 1024 * 1024,
    arch: MOE_30B_A3B_ARCH,
    contextSize: 16384,
    capabilities: LEGACY_CAPS,
  })
  assert.equal(legacyPlan.strategy, 'partial-gpu')
  assert.equal(legacyPlan.cpuMoeLayers, 0)
  assert.ok(!legacyPlan.extraArgs.includes('--n-cpu-moe'))
  assert.ok(!legacyPlan.extraArgs.includes('--cache-reuse'))
  assert.ok(!legacyPlan.extraArgs.includes('-fa'))
})

test('buildRecoveryLadder prioritizes moe-hybrid only when binary supports --n-cpu-moe', () => {
  const baseInput = {
    backends: ['Vulkan0', 'cpu'],
    detectedDevice: 'Vulkan0',
    detectedDevices: [{ id: 'Vulkan0', name: 'GeForce RTX 4050', totalMb: 6144, freeMb: 5600 }],
    detectedFreeVram: 5600,
    detectedTotalVram: 6144,
    totalRamMb: 32768,
    availableRamMb: 24000,
    logicalCores: 12,
    targetContext: 16384,
    modelSizeBytes: 17.3 * 1024 * 1024 * 1024,
    arch: MOE_30B_A3B_ARCH,
    engine: normalizeEngineConfig({ optimizationMode: 'balanced' }),
  }

  const modernLadder = buildRecoveryLadder({ ...baseInput, capabilities: FULL_CAPS })
  const moeIdx = modernLadder.findIndex((a) => a.source === 'moe-hybrid')
  const partialIdx = modernLadder.findIndex((a) => a.source === 'partial-offload')
  assert.ok(moeIdx >= 0, 'Expected moe-hybrid step on capable binary')
  assert.ok(partialIdx === -1 || moeIdx < partialIdx, 'moe-hybrid must precede partial-offload')
  assert.ok((modernLadder[moeIdx].cpuMoeLayers ?? 0) > 0)

  const legacyLadder = buildRecoveryLadder({ ...baseInput, capabilities: LEGACY_CAPS })
  assert.equal(legacyLadder.some((a) => a.source === 'moe-hybrid'), false)
  assert.equal(legacyLadder.some((a) => (a.cpuMoeLayers ?? 0) > 0), false)
})

test('autotuneModelConfig deduplicates, filters OOM, respects pins, and re-ranks using benchmark timings', async () => {
  const result = await autotuneModelConfig({
    hardware: {
      totalRamMb: 32768,
      availableRamMb: 24000,
      totalVramMb: 6144,
      freeVramMb: 5600,
      device: 'Vulkan0',
      logicalCores: 12,
    },
    modelSizeBytes: 17.3 * 1024 * 1024 * 1024,
    arch: MOE_30B_A3B_ARCH,
    contextSize: 16384,
    capabilities: FULL_CAPS,
    maxCandidates: 6,
    maxBenchmarks: 3,
    benchmark: async (candidate) => {
      // Deliberately favor batch 512 in the synthetic benchmark to verify re-ranking.
      if (candidate.batchSize === 512) return { prefill: 650, decode: 48 }
      return { prefill: 400, decode: 24 }
    },
  })

  assert.ok(result.candidates.length >= 2 && result.candidates.length <= 6)
  assert.equal(result.candidates.length, new Set(result.candidates.map((c) => c.id)).size)
  assert.ok(result.candidates.every((c) => c.estimate.risk !== 'oom'))
  assert.equal(result.benchmarked, Math.min(3, result.candidates.length))
  assert.ok(result.best.measuredScore !== undefined)

  // Explicit pinned KV & layers must be respected on every candidate.
  const pinned = await autotuneModelConfig({
    hardware: {
      totalRamMb: 32768,
      availableRamMb: 24000,
      totalVramMb: 6144,
      freeVramMb: 5600,
      device: 'Vulkan0',
      logicalCores: 12,
    },
    modelSizeBytes: 2.6 * 1024 * 1024 * 1024,
    arch: DENSE_4B_ARCH,
    contextSize: 8192,
    engine: { nGpuLayers: 20, cacheTypeK: 'f16', cacheTypeV: 'f16' },
    capabilities: FULL_CAPS,
  })
  for (const c of pinned.candidates) {
    assert.equal(c.nGpuLayers, 20)
    assert.equal(c.cacheTypeK, 'f16')
    assert.equal(c.cacheTypeV, 'f16')
  }
})

test('WorkingConfig persists MoE hybrid fields (cpuMoeLayers, cacheReuse, strategy)', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-lkg-moe-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const modelPath = join(dir, 'moe.gguf')
  await writeFile(modelPath, buildSyntheticGGUF([]))
  const st = await stat(modelPath)

  await saveWorkingConfig(dir, {
    modelPath,
    modelSize: st.size,
    modelMtimeMs: st.mtimeMs,
    engineKey: '{}',
    hardwareFingerprint: 'fp-moe',
    backend: 'Vulkan0',
    nGpuLayers: 48,
    cpuMoeLayers: 42,
    cacheReuse: 256,
    strategy: 'moe-hybrid',
    context: 16384,
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    verifiedAt: Date.now(),
  })

  const loaded = await loadWorkingConfig(dir, modelPath, 'fp-moe', {
    modelSize: st.size,
    modelMtimeMs: st.mtimeMs,
    engineKey: '{}',
  })
  assert.equal(loaded?.cpuMoeLayers, 42)
  assert.equal(loaded?.cacheReuse, 256)
  assert.equal(loaded?.strategy, 'moe-hybrid')
})

test('buildRecoveryLadder defers degraded LKG behind fresh MoE estimate and promotes healthy LKG', () => {
  const baseInput = {
    backends: ['CUDA0', 'cpu'],
    detectedDevice: 'CUDA0',
    detectedDevices: [{ id: 'CUDA0', name: 'GeForce RTX 4050', totalMb: 6144, freeMb: 5800 }],
    detectedTotalVram: 6144,
    detectedFreeVram: 5800,
    totalRamMb: 16384,
    availableRamMb: 12000,
    logicalCores: 12,
    modelSizeBytes: 17.3 * 1024 * 1024 * 1024,
    arch: MOE_30B_A3B_ARCH,
    targetContext: 16384,
    capabilities: FULL_CAPS,
    engine: normalizeEngineConfig({ optimizationMode: 'balanced' }),
  }

  // Degraded legacy LKG (all 48 MoE layers forced onto CPU, no explicit `degraded` flag).
  const degradedLadder = buildRecoveryLadder({
    ...baseInput,
    lastKnownGood: {
      modelPath: 'moe.gguf',
      modelSize: 100,
      modelMtimeMs: 1,
      engineKey: '{}',
      hardwareFingerprint: 'fp',
      backend: 'CUDA0',
      nGpuLayers: 48,
      cpuMoeLayers: 48,
      context: 16384,
      cacheTypeK: 'q4_0',
      cacheTypeV: 'q4_0',
      strategy: 'moe-hybrid',
      autoKv: true,
      verifiedAt: Date.now(),
    },
  })
  assert.notEqual(
    degradedLadder[0].source,
    'last-good',
    'Degraded all-CPU LKG must NOT be promoted ahead of fresh estimate',
  )
  assert.ok(
    degradedLadder[0].cpuMoeLayers !== undefined && degradedLadder[0].cpuMoeLayers < 48,
    'Fresh primary MoE attempt must place expert layers on GPU when VRAM is available',
  )
  assert.ok(
    degradedLadder.some((step) => step.source === 'last-good' && step.cpuMoeLayers === 48),
    'Degraded LKG must remain in the ladder as a fallback safety net',
  )

  // Non-degraded LKG must still fast-boot at slot 0.
  const healthyLadder = buildRecoveryLadder({
    ...baseInput,
    lastKnownGood: {
      modelPath: 'moe.gguf',
      modelSize: 100,
      modelMtimeMs: 1,
      engineKey: '{}',
      hardwareFingerprint: 'fp',
      backend: 'CUDA0',
      nGpuLayers: 48,
      cpuMoeLayers: 38,
      context: 16384,
      cacheTypeK: 'q8_0',
      cacheTypeV: 'q8_0',
      strategy: 'moe-hybrid',
      autoKv: false,
      degraded: false,
      verifiedAt: Date.now(),
    },
  })
  assert.equal(healthyLadder[0].source, 'last-good')
  assert.equal(healthyLadder[0].cpuMoeLayers, 38)
})

import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { inspectGGUF } from '../desktop/gguf.js'
import {
  formatLayerAlternation,
  mergeLayouts,
  planTensorOverrides,
  type TensorLayout,
} from '../desktop/tensors.js'
import {
  autotuneModelConfig,
  buildOptimalLaunchPlan,
  mergeRuntimeExtraArgs,
} from '../desktop/autotune.js'
import { parseServerCapabilities, type ServerCapabilities } from '../desktop/local.js'

const MiB = 1024 * 1024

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

const HW_6GB = {
  totalRamMb: 32768,
  availableRamMb: 24000,
  totalVramMb: 6144,
  freeVramMb: 5600,
  device: 'CUDA0',
  logicalCores: 12,
}

const FULL_CAPS: ServerCapabilities = parseServerCapabilities(
  `
usage: llama-server [options]
  -fa, --flash-attn [on|off|auto]
  -ctk, --cache-type-k TYPE
  -ctv, --cache-type-v TYPE
  --n-cpu-moe N
  -ot, --override-tensor EXPR
  --cache-reuse N
  --no-repack
  --load-mode MODE
  --cache-ram N
  --fit [on|off]
`,
  'mock-modern',
)

const NO_OT_CAPS: ServerCapabilities = parseServerCapabilities(
  `
usage: llama-server [options]
  -fa, --flash-attn [on|off|auto]
  -ctk, --cache-type-k TYPE
  -ctv, --cache-type-v TYPE
  --n-cpu-moe N
  --cache-reuse N
  --no-repack
  --load-mode MODE
  --cache-ram N
`,
  'mock-no-ot',
)

function u32(n: number): Buffer {
  const b = Buffer.alloc(4)
  b.writeUInt32LE(n, 0)
  return b
}

function u64(n: number): Buffer {
  const b = Buffer.alloc(8)
  b.writeBigUInt64LE(BigInt(n), 0)
  return b
}

test('formatLayerAlternation matches exact integer sets with zero false positives or negatives', () => {
  const cases = [
    [0],
    [7],
    [0, 1, 2, 3],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [1, 3, 5, 6, 7, 10, 11, 19, 20, 21, 39],
    Array.from({ length: 40 }, (_, i) => i),
    [1, 2, 10, 11, 12, 100, 101],
  ]
  for (const raw of cases) {
    const expected = new Set(raw)
    const alt = formatLayerAlternation(raw)
    assert.ok(alt.length > 0)
    const re = new RegExp(`^blk\\.${alt}\\.ffn_(gate|up|down|gate_up)\\.`)
    for (let n = 0; n <= 150; n++) {
      const shouldMatch = expected.has(n)
      assert.equal(
        re.test(`blk.${n}.ffn_gate.weight`),
        shouldMatch,
        `layer ${n} mismatch for pattern ${alt}`,
      )
      assert.equal(re.test(`blk.${n}.ffn_up.weight`), shouldMatch)
      assert.equal(re.test(`blk.${n}.ffn_down.weight`), shouldMatch)
      assert.equal(re.test(`blk.${n}.ffn_gate_up.weight`), shouldMatch)
      // Must NEVER match attention, norms, router, or MoE expert tensors.
      assert.equal(re.test(`blk.${n}.attn_q.weight`), false)
      assert.equal(re.test(`blk.${n}.attn_k.weight`), false)
      assert.equal(re.test(`blk.${n}.attn_v.weight`), false)
      assert.equal(re.test(`blk.${n}.attn_output.weight`), false)
      assert.equal(re.test(`blk.${n}.ffn_norm.weight`), false)
      assert.equal(re.test(`blk.${n}.ffn_sub_norm.weight`), false)
      assert.equal(re.test(`blk.${n}.ffn_gate_inp.weight`), false)
      assert.equal(re.test(`blk.${n}.ffn_up_exps.weight`), false)
      assert.equal(re.test(`blk.${n}.ffn_down_shexp.weight`), false)
    }
  }
  assert.equal(formatLayerAlternation([]), '')
})

test('measureTensors & mergeLayouts track per-layer dense FFN spans and exclude attention/norms/experts', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-dense-ffn-'))
  t.after(() => rm(dir, { recursive: true, force: true }))

  const tensor = (name: string, type: number, offset: number) =>
    Buffer.concat([u64(name.length), Buffer.from(name), u32(1), u64(16), u32(type), u64(offset)])

  const header = Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(5),
    u64(0),
    tensor('blk.0.attn_q.weight', 0, 0),
    tensor('blk.0.ffn_norm.weight', 0, 64),
    tensor('blk.0.ffn_gate.weight', 12, 96),
    tensor('blk.0.ffn_up.weight', 12, 224),
    tensor('blk.1.ffn_down.weight', 12, 352),
  ])
  const pad = (32 - (header.length % 32)) % 32
  const buf = Buffer.concat([header, Buffer.alloc(pad + 352 + 256)])
  const path = join(dir, 'dense.gguf')
  await writeFile(path, buf)

  const info = await inspectGGUF(path)
  const layout = info.arch.layout!
  assert.deepEqual(layout.ffn, [256, 256])
  assert.equal(layout.groups.attention, 64)
  assert.equal(layout.groups.ffn, 512)
  assert.equal(layout.groups.other, 32)
  assert.equal(layout.experts, 0)

  const merged = mergeLayouts([layout, { ...layout, ffn: [128, 64] }])
  assert.deepEqual(merged.ffn, [384, 320])
})

test('planTensorOverrides picks largest FFN slices first, stays within VRAM budget, and rejects unsafe inputs', () => {
  const heterogeneousLayout: TensorLayout = {
    count: 16,
    bytes: 6000 * MiB,
    experts: 0,
    layers: [1200, 1200, 1200, 2400].map((m) => m * MiB),
    routed: [],
    ffn: [800, 800, 800, 2000].map((m) => m * MiB),
    groups: { attention: 1600 * MiB, ffn: 4400 * MiB },
    types: {},
  }

  // Overflow is 1800 MiB: layer 3 alone (2000 MiB FFN) resolves it with 1 layer spilled!
  const plan = planTensorOverrides({
    weightsMb: 6000,
    totalLayers: 4,
    vramBudgetMb: 5000,
    fixedGpuMb: 800,
    layout: heterogeneousLayout,
    isMoe: false,
  })
  assert.ok(plan)
  assert.deepEqual(plan.spilledLayers, [3])
  assert.equal(plan.source, 'layout')
  assert.equal(plan.fitsVram, true)
  assert.equal(plan.estimatedGpuMb, 4800)
  assert.ok(plan.estimatedGpuMb <= 5000)
  assert.deepEqual(plan.args, ['-ot', '^blk\\.3\\.ffn_(gate|up|down|gate_up)\\.=CPU'])

  const re = new RegExp(plan.patterns[0])
  assert.equal(re.test('blk.3.ffn_gate.weight'), true)
  assert.equal(re.test('blk.3.attn_q.weight'), false)
  assert.equal(re.test('blk.0.ffn_gate.weight'), false)

  // No overflow -> returns undefined.
  assert.equal(
    planTensorOverrides({
      weightsMb: 3000,
      totalLayers: 4,
      vramBudgetMb: 5000,
      fixedGpuMb: 800,
      layout: heterogeneousLayout,
    }),
    undefined,
  )

  // MoE model -> returns undefined (uses --n-cpu-moe instead).
  assert.equal(
    planTensorOverrides({
      weightsMb: 6000,
      totalLayers: 4,
      vramBudgetMb: 5000,
      fixedGpuMb: 800,
      isMoe: true,
    }),
    undefined,
  )
  assert.equal(
    planTensorOverrides({
      weightsMb: 6000,
      totalLayers: 4,
      vramBudgetMb: 5000,
      fixedGpuMb: 800,
      layout: { ...heterogeneousLayout, experts: 1024 },
    }),
    undefined,
  )

  // Fixed KV + compute alone exceeds VRAM -> returns undefined.
  assert.equal(
    planTensorOverrides({
      weightsMb: 6000,
      totalLayers: 4,
      vramBudgetMb: 5000,
      fixedGpuMb: 5200,
      layout: heterogeneousLayout,
    }),
    undefined,
  )

  // Even spilling 100% of FFN still exceeds VRAM -> returns undefined (falls back to -ngl).
  assert.equal(
    planTensorOverrides({
      weightsMb: 12000,
      totalLayers: 4,
      vramBudgetMb: 4000,
      fixedGpuMb: 800,
      layout: heterogeneousLayout,
    }),
    undefined,
  )
})

test('buildOptimalLaunchPlan emits -ot with full -ngl for overflowing dense models and keeps 100% KV on GPU', () => {
  const plan = buildOptimalLaunchPlan({
    hardware: HW_6GB,
    modelSizeBytes: 8.2 * 1024 * MiB,
    arch: DENSE_14B_ARCH,
    contextSize: 8192,
    capabilities: FULL_CAPS,
  })
  assert.equal(plan.strategy, 'partial-gpu')
  assert.equal(plan.nGpuLayers, DENSE_14B_ARCH.blockCount, 'All blocks stay assigned to GPU so KV cache stays 100% on GPU')
  assert.equal(plan.estimate.effectiveLayers, DENSE_14B_ARCH.blockCount)
  assert.equal(plan.cpuMoeLayers, 0)
  assert.ok(plan.tensorOverrides && plan.tensorOverrides.length === 1)
  assert.ok(plan.extraArgs.includes('-ot'))
  const otValue = plan.extraArgs[plan.extraArgs.indexOf('-ot') + 1]
  assert.match(otValue, /^(\^blk\\..+\\\.ffn_\(gate\|up\|down\|gate_up\)\\\.=CPU)$/)
  assert.equal(plan.extraArgs.filter((a) => a === '-ot').length, 1)
  assert.equal(plan.estimate.fitsGpu, true)
  assert.ok(plan.estimate.gpuRequiredMb <= plan.estimate.usableVramMb)
  assert.ok(plan.estimate.gpuWeightsMb + plan.estimate.cpuWeightsMb <= plan.estimate.weightsMb + 0.2)
  assert.ok(
    plan.estimate.gpuRequiredMb >=
      plan.estimate.gpuWeightsMb + plan.estimate.kvCacheMb + plan.estimate.computeBufferMb - 0.5,
    'GPU budget must include 100% of KV cache + compute buffer',
  )
  assert.match(plan.explanation, /100% KV cache/)
})

test('buildOptimalLaunchPlan falls back to coarse -ngl when runtime lacks -ot, model lacks blocks, or user pins flags', () => {
  // 1. Runtime without overrideTensor capability.
  const noOt = buildOptimalLaunchPlan({
    hardware: HW_6GB,
    modelSizeBytes: 8.2 * 1024 * MiB,
    arch: DENSE_14B_ARCH,
    contextSize: 8192,
    capabilities: NO_OT_CAPS,
  })
  assert.equal(noOt.strategy, 'partial-gpu')
  assert.ok(noOt.nGpuLayers > 0 && noOt.nGpuLayers < DENSE_14B_ARCH.blockCount)
  assert.equal(noOt.extraArgs.includes('-ot'), false)
  assert.equal(noOt.tensorOverrides, undefined)

  // 2. Unprobed capabilities (undefined).
  const unprobed = buildOptimalLaunchPlan({
    hardware: HW_6GB,
    modelSizeBytes: 8.2 * 1024 * MiB,
    arch: DENSE_14B_ARCH,
    contextSize: 8192,
  })
  assert.equal(unprobed.extraArgs.includes('-ot'), false)
  assert.ok(unprobed.nGpuLayers < DENSE_14B_ARCH.blockCount)

  // 3. Explicit user nGpuLayers pin respected.
  const pinnedLayers = buildOptimalLaunchPlan({
    hardware: HW_6GB,
    modelSizeBytes: 8.2 * 1024 * MiB,
    arch: DENSE_14B_ARCH,
    contextSize: 8192,
    engine: { nGpuLayers: 16 },
    capabilities: FULL_CAPS,
  })
  assert.equal(pinnedLayers.nGpuLayers, 16)
  assert.equal(pinnedLayers.extraArgs.includes('-ot'), false)
  assert.equal(pinnedLayers.tensorOverrides, undefined)

  // 4. Explicit user -ot or --override-tensor in extraArgs respected without duplication.
  for (const userFlag of ['-ot blk\\.0\\.ffn_up\\.=CPU', '-ot=blk\\.0\\.ffn_up\\.=CPU', '--override-tensor blk\\.0\\.ffn_up\\.=CPU', '--override-tensor=blk\\.0\\.ffn_up\\.=CPU']) {
    const pinnedOt = buildOptimalLaunchPlan({
      hardware: HW_6GB,
      modelSizeBytes: 8.2 * 1024 * MiB,
      arch: DENSE_14B_ARCH,
      contextSize: 8192,
      engine: { extraArgs: userFlag },
      capabilities: FULL_CAPS,
    })
    assert.equal(pinnedOt.tensorOverrides, undefined, `expected no auto -ot for ${userFlag}`)
    assert.ok(pinnedOt.nGpuLayers < DENSE_14B_ARCH.blockCount)
    const otCount = pinnedOt.extraArgs.filter(
      (a) => a === '-ot' || a.startsWith('-ot=') || a === '--override-tensor' || a.startsWith('--override-tensor='),
    ).length
    assert.equal(otCount, 1, `expected user flag preserved once for ${userFlag}`)
  }

  // 5. Missing blockCount -> falls back to coarse -ngl safely.
  const noBlocks = buildOptimalLaunchPlan({
    hardware: HW_6GB,
    modelSizeBytes: 8.2 * 1024 * MiB,
    arch: { architecture: 'qwen3', isMoe: false },
    contextSize: 8192,
    capabilities: FULL_CAPS,
  })
  assert.equal(noBlocks.extraArgs.includes('-ot'), false)
  assert.equal(noBlocks.tensorOverrides, undefined)

  // 6. MoE model without --n-cpu-moe falls back to coarse -ngl (NOT dense FFN -ot).
  const moeNoCpuMoe = buildOptimalLaunchPlan({
    hardware: HW_6GB,
    modelSizeBytes: 17.3 * 1024 * MiB,
    arch: MOE_30B_A3B_ARCH,
    contextSize: 16384,
    capabilities: parseServerCapabilities('-ot, --override-tensor EXPR\n-fa, --flash-attn\n', 'no-ncpumoe'),
  })
  assert.equal(moeNoCpuMoe.extraArgs.includes('-ot'), false)
  assert.equal(moeNoCpuMoe.strategy, 'partial-gpu')

  // 7. Dense model that fits completely on GPU emits no -ot.
  const fits = buildOptimalLaunchPlan({
    hardware: HW_6GB,
    modelSizeBytes: 2.6 * 1024 * MiB,
    arch: { ...DENSE_14B_ARCH, blockCount: 36, embeddingLength: 2560, feedForwardLength: 9728 },
    contextSize: 8192,
    capabilities: FULL_CAPS,
  })
  assert.equal(fits.strategy, 'full-gpu')
  assert.equal(fits.extraArgs.includes('-ot'), false)
})

test('autotuneModelConfig ranks tensor-spill above coarse -ngl, recomputes spill per KV type, and deduplicates -ot', async () => {
  const result = await autotuneModelConfig({
    hardware: HW_6GB,
    modelSizeBytes: 8.2 * 1024 * MiB,
    arch: DENSE_14B_ARCH,
    contextSize: 16384,
    capabilities: FULL_CAPS,
    maxCandidates: 8,
  })

  assert.ok(result.candidates.length >= 2)
  assert.equal(result.candidates.length, new Set(result.candidates.map((c) => c.id)).size)
  assert.ok(result.best.extraArgs.includes('-ot'), 'best dense overflow candidate should use -ot tensor spill')
  assert.equal(result.best.nGpuLayers, DENSE_14B_ARCH.blockCount)
  assert.equal(result.best.extraArgs.filter((a) => a === '-ot').length, 1)
  assert.ok(result.best.estimate.fitsGpu)
  assert.ok(result.candidates.some((c) => !c.extraArgs.includes('-ot') && c.nGpuLayers < DENSE_14B_ARCH.blockCount))

  // Quantized KV frees VRAM, so q4_0 should spill <= as many FFN layers as q8_0 at the same batch.
  const spillQ8 = result.candidates.find(
    (c) => c.extraArgs.includes('-ot') && c.cacheTypeK === 'q8_0' && c.batchSize === 1024,
  )
  const spillQ4 = result.candidates.find(
    (c) => c.extraArgs.includes('-ot') && c.cacheTypeK === 'q4_0' && c.batchSize === 1024,
  )
  if (spillQ8 && spillQ4) {
    assert.ok(
      (spillQ4 as { spilledFfnLayers?: number }).spilledFfnLayers! <=
        (spillQ8 as { spilledFfnLayers?: number }).spilledFfnLayers!,
    )
  }

  // mergeRuntimeExtraArgs deduplicates repeated rules and respects existing -ot even if flag hint omitted.
  const deduped = mergeRuntimeExtraArgs(
    [],
    {
      batchSize: 1024,
      ubatchSize: 256,
      flashAttn: true,
      tensorOverrides: ['^blk\\.0\\.ffn_gate\\.=CPU', '^blk\\.0\\.ffn_gate\\.=CPU', ''],
    },
    { hasExtraBatch: false, hasExtraUbatch: false, hasExtraFlashAttn: false },
    FULL_CAPS,
  )
  assert.equal(deduped.filter((a) => a === '-ot').length, 1)

  const respectsUser = mergeRuntimeExtraArgs(
    ['-ot', 'user=CPU'],
    {
      batchSize: 1024,
      ubatchSize: 256,
      flashAttn: true,
      tensorOverrides: ['^blk\\.0\\.ffn_gate\\.=CPU'],
    },
    { hasExtraBatch: false, hasExtraUbatch: false, hasExtraFlashAttn: false },
    FULL_CAPS,
  )
  assert.deepEqual(
    respectsUser.filter((a) => a === '-ot' || a === 'user=CPU' || a.startsWith('^blk')),
    ['-ot', 'user=CPU'],
  )
})

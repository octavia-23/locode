import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  StrataServerProcess,
  buildStrataArgs,
  buildStrataEnv,
  buildStrataServerConfig,
  buildUniformStrataProfileBuffer,
  discoverStrataRuntime,
  inspectStrataPack,
  isStrataSupportedArchitecture,
  mapKvTypeToStrataKvMode,
  resolvePleShardPath,
  selectInferenceEngine,
} from '../desktop/strata.js'

const qwen4Arch = {
  architecture: 'qwen4exp',
  isMoe: true,
  expertCount: 256,
  blockCount: 41,
  layout: {
    count: 912,
    bytes: 37_287_394_816,
    experts: 12_561_940_480,
    layers: [],
    routed: [],
    groups: { ngram: 21_760_487_424 },
    types: {},
  },
}

test('discoverStrataRuntime finds dataDir strata install without hardcoded personal paths', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-strata-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const prevServer = process.env.LOCODE_STRATA_SERVER
  const prevCtrl = process.env.LOCODE_STRATA_CONTROL
  delete process.env.LOCODE_STRATA_SERVER
  delete process.env.LOCODE_STRATA_CONTROL
  try {
    const empty = await discoverStrataRuntime(dir)
    assert.equal(empty.installed, false)
    assert.equal(empty.canPreparePack, false)
    assert.equal(empty.canServeOpenAI, false)

    const exe = process.platform === 'win32' ? 'strata.exe' : 'strata'
    const py = process.platform === 'win32' ? join('python', 'python.exe') : join('python', 'bin', 'python3')
    await mkdir(join(dir, 'runtimes', 'strata', 'engine'), { recursive: true })
    await mkdir(join(dir, 'runtimes', 'strata', 'control', 'tools'), { recursive: true })
    await mkdir(join(dir, 'runtimes', 'strata', 'control', 'serve'), { recursive: true })
    await mkdir(join(dir, 'runtimes', 'strata', 'control', process.platform === 'win32' ? 'python' : join('python', 'bin')), { recursive: true })
    await writeFile(join(dir, 'runtimes', 'strata', 'engine', exe), 'bin')
    await writeFile(join(dir, 'runtimes', 'strata', 'control', 'tools', 'qwen4_split_gguf.py'), '#')
    await writeFile(join(dir, 'runtimes', 'strata', 'control', 'tools', 'iq_pack.py'), '#')
    await writeFile(join(dir, 'runtimes', 'strata', 'control', 'serve', 'server.py'), '#')
    await writeFile(join(dir, 'runtimes', 'strata', 'control', py), 'py')

    const found = await discoverStrataRuntime(dir)
    assert.equal(found.installed, true)
    assert.equal(found.canPreparePack, true)
    assert.equal(found.canServeOpenAI, true)
  } finally {
    if (prevServer !== undefined) process.env.LOCODE_STRATA_SERVER = prevServer
    if (prevCtrl !== undefined) process.env.LOCODE_STRATA_CONTROL = prevCtrl
  }
})

test('selectInferenceEngine applies RTX 4050 RAM/commit gate honestly', () => {
  assert.equal(isStrataSupportedArchitecture(qwen4Arch), true)
  assert.equal(isStrataSupportedArchitecture({ architecture: 'llama', isMoe: false }), false)
  assert.equal(
    resolvePleShardPath('C:\\models\\Qwen4-IQ3_XXS-00001-of-00002.gguf'),
    'C:\\models\\Qwen4-IQ3_XXS-00002-of-00002.gguf',
  )

  // Tight Windows commit (our real 16GB RTX 4050 scenario) -> auto picks llama.cpp
  const tight = selectInferenceEngine({
    strataInstalled: true,
    hasPreparedPack: true,
    arch: qwen4Arch,
    totalVramMb: 6141,
    freeVramMb: 5080,
    totalRamMb: 16025,
    availableRamMb: 7400,
    commitFreeMb: 1520,
  })
  assert.equal(tight.engine, 'llamacpp')
  assert.match(tight.reason, /RAM\/commit/)

  // Sufficient RAM & commit -> auto picks Strata hot-expert caching
  const roomy = selectInferenceEngine({
    strataInstalled: true,
    hasPreparedPack: true,
    arch: qwen4Arch,
    totalVramMb: 6141,
    freeVramMb: 5080,
    totalRamMb: 32768,
    availableRamMb: 20000,
    commitFreeMb: 24000,
  })
  assert.equal(roomy.engine, 'strata')

  // Unprepared pack -> stays on llama.cpp immediately and flags preparation
  const noPack = selectInferenceEngine({
    strataInstalled: true,
    hasPreparedPack: false,
    arch: qwen4Arch,
    totalVramMb: 6141,
    freeVramMb: 5080,
    totalRamMb: 32768,
    availableRamMb: 20000,
    commitFreeMb: 24000,
  })
  assert.equal(noPack.engine, 'llamacpp')
  assert.equal(noPack.requiresPackPreparation, true)

  // Explicit user override -> honors Strata with warning on tight commit
  const forced = selectInferenceEngine({
    preferredEngine: 'strata',
    strataInstalled: true,
    hasPreparedPack: true,
    arch: qwen4Arch,
    totalVramMb: 6141,
    freeVramMb: 5080,
    totalRamMb: 16025,
    availableRamMb: 7400,
    commitFreeMb: 1520,
  })
  assert.equal(forced.engine, 'strata')
  assert.equal(forced.warnings.length, 1)

  // Explicit custom llama-server binary always wins
  const custom = selectInferenceEngine({
    preferredEngine: 'strata',
    explicitServerPath: 'C:\\custom\\llama-server.exe',
    strataInstalled: true,
    hasPreparedPack: true,
    arch: qwen4Arch,
    totalVramMb: 6141,
    freeVramMb: 5080,
    totalRamMb: 32768,
    availableRamMb: 20000,
  })
  assert.equal(custom.engine, 'llamacpp')
})

test('buildStrataEnv & buildStrataArgs configure Turing/Ada safely and never set reserve 0 on display GPU', () => {
  // Turing GTX 1660 Ti (no Tensor Cores)
  assert.deepEqual(buildStrataEnv({ computeCap: '7.5', gpuName: 'NVIDIA GeForce GTX 1660 Ti' }), {
    STRATA_SM75_PERF: '1',
    STRATA_SELECT_SIMT: '1',
    STRATA_BF16_TC: '0',
  })
  // Turing RTX 2060 (has Tensor Cores)
  assert.deepEqual(buildStrataEnv({ computeCap: '7.5', gpuName: 'NVIDIA GeForce RTX 2060' }), {
    STRATA_SM75_PERF: '1',
    STRATA_SELECT_SIMT: '1',
    STRATA_BF16_TC: '1',
  })
  // Ada RTX 4050 (native defaults built into engine)
  assert.deepEqual(buildStrataEnv({ computeCap: '8.9', gpuName: 'NVIDIA GeForce RTX 4050 Laptop GPU' }), {})

  const displayArgs = buildStrataArgs({
    packDir: '/pack',
    trunkPath: '/trunk.gguf',
    plePath: '/shard2.gguf',
    profilePath: '/profile.bin',
    contextSize: 32768,
    optimizationMode: 'performance',
    hasDisplayOnGpu: true,
    commitFreeMb: 2000,
    expertComplementMb: 9600,
  })
  const reserveIdx = displayArgs.indexOf('--vram-reserve-mib')
  assert.equal(displayArgs[reserveIdx + 1], '256')
  assert.ok(displayArgs.includes('--ple-io') && displayArgs.includes('direct'))
  assert.ok(displayArgs.includes('--kv-grow'))
  assert.ok(displayArgs.includes('--mmap-experts'))
})

test('buildUniformStrataProfileBuffer emits valid STRP v1 interleaved binary header and pairs', async (t) => {
  const buf = buildUniformStrataProfileBuffer(40, 256)
  assert.equal(buf.toString('ascii', 0, 4), 'STRP')
  assert.equal(buf.readUInt32LE(4), 1)
  assert.equal(buf.readUInt32LE(8), 40)
  assert.equal(buf.readUInt32LE(12), 256)
  assert.equal(buf.readUInt32LE(16), 10240)
  assert.equal(buf.readUInt32LE(20), 10240)
  assert.equal(buf.length, 24 + 10240 * 4)
  // First two interleaved pairs: (0,0), (1,0)
  assert.deepEqual([buf.readUInt16LE(24), buf.readUInt16LE(26)], [0, 0])
  assert.deepEqual([buf.readUInt16LE(28), buf.readUInt16LE(30)], [1, 0])

  const dir = await mkdtemp(join(tmpdir(), 'locode-pack-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const info = await inspectStrataPack(dir, join(dir, 'Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf'))
  assert.equal(info.ready, false)
})

test('mapKvTypeToStrataKvMode, buildStrataServerConfig, and StrataServerProcess lifecycle', async () => {
  assert.equal(mapKvTypeToStrataKvMode(undefined), 'int8')
  assert.equal(mapKvTypeToStrataKvMode('q8_0'), 'int8')
  assert.equal(mapKvTypeToStrataKvMode('q4_0'), 'q4_0')
  assert.equal(mapKvTypeToStrataKvMode('f16'), 'fp16')
  assert.equal(mapKvTypeToStrataKvMode('bf16'), 'fp16')

  const cfg = buildStrataServerConfig({
    runtime: {
      installed: true,
      exePath: '/opt/strata/strata.exe',
      canPreparePack: true,
      canServeOpenAI: true,
    },
    pack: {
      dir: '/data/pack-root',
      packDir: '/data/pack-root/pack',
      trunkPath: '/data/pack-root/qwen4-trunk40.gguf',
      profilePath: '/data/pack-root/profile.bin',
      ready: true,
    },
    modelAlias: 'qwen4-35b',
    args: ['--pack', '/data/pack-root/pack'],
    env: { STRATA_SM75_PERF: '1' },
  })
  assert.equal(cfg.exe, '/opt/strata/strata.exe')
  assert.equal(cfg.model_name, 'qwen4-35b')
  assert.equal(cfg.parallel, 1)
  assert.equal(cfg.offline, true)
  assert.deepEqual(cfg.env, { STRATA_SM75_PERF: '1' })

  const proc = new StrataServerProcess()
  assert.equal(proc.isRunning(), false)
  assert.equal(await proc.checkHealth(), false)
  await proc.stopAndWait()
  await assert.rejects(
    proc.start({
      runtime: { installed: false, canPreparePack: false, canServeOpenAI: false },
      pack: {
        dir: '/data/pack-root',
        packDir: '/data/pack-root/pack',
        trunkPath: '/data/pack-root/qwen4-trunk40.gguf',
        profilePath: '/data/pack-root/profile.bin',
        ready: false,
      },
      modelAlias: 'qwen4',
      args: [],
    }),
    /incomplete/i,
  )
})

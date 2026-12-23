import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  buildDiagnosticReport,
  exportDiagnosticBundle,
  redactDiagnosticObject,
  redactDiagnosticText,
  sanitizeDiagnosticPath,
} from '../desktop/diagnostics.js'
import {
  discoverLocalModels,
  fastFileFingerprint,
  recommendCatalogModels,
} from '../desktop/discovery.js'
import {
  aggregateMetricStats,
  clearMetrics,
  compareConfigs,
  computePercentiles,
  exportMetrics,
  queryMetrics,
  recordMetric,
  summarizeByModel,
} from '../desktop/metrics.js'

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

function ggufStr(s: string): Buffer {
  const data = Buffer.from(s, 'utf8')
  return Buffer.concat([u64(data.length), data])
}

function buildGGUF(entries: Array<{ key: string; s?: string; u?: number }>, padBytes = 64): Buffer {
  const parts: Buffer[] = [Buffer.from('GGUF', 'ascii'), u32(3), u64(32), u64(entries.length)]
  for (const e of entries) {
    parts.push(ggufStr(e.key))
    if (e.s !== undefined) parts.push(u32(8), ggufStr(e.s))
    else parts.push(u32(4), u32(e.u ?? 0))
  }
  if (padBytes > 0) parts.push(Buffer.alloc(padBytes, 0x42))
  return Buffer.concat(parts)
}

test('discoverLocalModels scans dirs, skips invalid/mmproj/secondary shards, and detects duplicates', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'locode-discovery-'))
  t.after(() => rm(root, { recursive: true, force: true }))

  const dirA = join(root, 'dirA')
  const dirB = join(root, 'dirB', 'nested')
  await mkdir(dirA, { recursive: true })
  await mkdir(dirB, { recursive: true })

  const modelBytes = buildGGUF([
    { key: 'general.architecture', s: 'qwen3' },
    { key: 'general.name', s: 'Qwen3 Test 4B' },
    { key: 'qwen3.block_count', u: 32 },
    { key: 'qwen3.context_length', u: 32768 },
  ])
  const modelA = join(dirA, 'Qwen3-Test-4B-Q4_K_M.gguf')
  const modelADup = join(dirB, 'copy-of-qwen3.gguf')
  await writeFile(modelA, modelBytes)
  await writeFile(modelADup, modelBytes)

  // Should be skipped: mmproj by name, clip by metadata, corrupt GGUF, non-gguf, secondary shard.
  await writeFile(join(dirA, 'mmproj-Qwen3-f16.gguf'), buildGGUF([]))
  await writeFile(
    join(dirA, 'projector-unnamed.gguf'),
    buildGGUF([{ key: 'general.architecture', s: 'clip' }]),
  )
  await writeFile(join(dirA, 'broken.gguf'), 'not-a-gguf-file-at-all')
  await writeFile(join(dirA, 'README.md'), '# hello')
  await writeFile(join(dirA, 'Big-00001-of-00002.gguf'), buildGGUF([{ key: 'general.architecture', s: 'llama' }], 128))
  await writeFile(join(dirA, 'Big-00002-of-00002.gguf'), buildGGUF([], 256))

  // Best-effort symlink loop test (skipped if OS denies unprivileged symlinks).
  try {
    await symlink(dirA, join(dirB, 'loop'), 'dir')
  } catch {
    // Ignore on unprivileged Windows environments.
  }

  const res = await discoverLocalModels({
    includeDefaultDirs: false,
    customDirs: [dirA, join(root, 'dirB')],
    maxDepth: 5,
    hardware: { totalRamMb: 16384, availableRamMb: 11000, totalVramMb: 6144, freeVramMb: 5500 },
  })

  assert.equal(res.models.length, 3) // modelA, modelADup, Big-00001
  assert.equal(res.duplicates.length, 1)
  assert.equal(res.duplicates[0].paths.length, 2)
  assert.ok(res.models.some((m) => m.isDuplicateOf === modelA))
  const big = res.models.find((m) => m.fileName === 'Big-00001-of-00002.gguf')
  assert.equal(big?.isSplit, true)
  assert.equal(big?.splitCount, 2)
  assert.equal(big?.missingShards.length, 0)
  assert.ok((big?.totalSize ?? 0) > (big?.fileSize ?? 0))

  // Skipped entries contain clear reasons.
  assert.ok(res.skipped.some((s) => s.reason.includes('mmproj')))
  assert.ok(res.skipped.some((s) => s.reason.includes('clip')))
  assert.ok(res.skipped.some((s) => s.reason.includes('Secondary split shard')))
  assert.ok(res.skipped.some((s) => s.path.endsWith('broken.gguf')))

  // Fingerprint matches fast vs full for small files.
  assert.equal(await fastFileFingerprint(modelA, modelBytes.length, false), await fastFileFingerprint(modelADup, modelBytes.length, true))

  // Depth limit stops deeper discovery.
  const shallow = await discoverLocalModels({
    includeDefaultDirs: false,
    customDirs: [join(root, 'dirB')],
    maxDepth: 0,
  })
  assert.equal(shallow.models.length, 0)
})

test('recommendCatalogModels ranks hardware-matched models with clear reasons', () => {
  const gpu6gb = recommendCatalogModels(
    { totalRamMb: 16384, availableRamMb: 11000, totalVramMb: 6144, freeVramMb: 5500 },
    { mode: 'balanced', limit: 5 },
  )
  assert.equal(gpu6gb.length, 5)
  assert.equal(gpu6gb[0].offload, 'gpu')
  assert.equal(gpu6gb[0].supportsToolCalling, true)
  assert.match(gpu6gb[0].reason, /VRAM/)
  assert.match(gpu6gb[0].reason, /tok\/s/)

  const cpuOnly = recommendCatalogModels(
    { totalRamMb: 12000, availableRamMb: 7000, totalVramMb: 0, freeVramMb: 0 },
    { mode: 'low-memory', limit: 5 },
  )
  assert.equal(cpuOnly.length, 5)
  assert.equal(cpuOnly[0].offload, 'cpu')
  assert.match(cpuOnly[0].reason, /system RAM/)
  assert.ok(cpuOnly[0].score >= cpuOnly[1].score)
})

test('metrics store enforces retention cap, aggregates stats, compares configs, and exports safely', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-metrics-'))
  t.after(() => rm(dir, { recursive: true, force: true }))

  // Corrupt JSON recovers gracefully to empty list.
  await mkdir(join(dir, 'metrics'), { recursive: true })
  await writeFile(join(dir, 'metrics', 'history.json'), '{broken json')
  assert.deepEqual(await queryMetrics(dir), [])

  // Record 5 entries with cap 4 -> oldest dropped.
  const baseTs = Date.now() - 10_000
  for (let i = 0; i < 5; i++) {
    await recordMetric(
      dir,
      {
        modelId: i < 3 ? 'spark' : 'lfm',
        modelName: i < 3 ? '=Spark Evil' : 'LFM3 1.7B',
        optimizationMode: i % 2 === 0 ? 'performance' : 'low-memory',
        contextSize: 16384,
        ttftMs: i < 3 ? 200 + i * 50 : 120,
        promptTps: i < 3 ? 400 + i * 20 : 750,
        genTps: i < 3 ? 28 + i * 2 : Number.NaN, // invalid NaN safely dropped
        loadMs: 3000 + i * 100,
        peakVramMb: i % 2 === 0 ? 5200 : 4100,
        contextUtilization: 0.42,
        cacheHitRate: 0.78,
        timestamp: baseTs + i * 1000,
      },
      4,
    )
  }

  const all = await queryMetrics(dir)
  assert.equal(all.length, 4, 'retention cap must keep only newest 4 entries')
  assert.equal(all[0].timestamp, baseTs + 4000)

  const perfOnly = await queryMetrics(dir, { optimizationMode: 'performance' })
  assert.equal(perfOnly.length, 2)

  const stats = computePercentiles([10, 20, 30, 40, 100])
  assert.deepEqual(stats, { count: 5, mean: 40, median: 30, p95: 100, min: 10, max: 100 })
  assert.equal(computePercentiles([]), undefined)

  const agg = aggregateMetricStats(all)
  assert.equal(agg.runs, 4)
  assert.equal(agg.genTps?.count, 2) // two spark entries remain; NaN lfm entries dropped

  const byModel = summarizeByModel(all)
  assert.equal(byModel.length, 2)
  assert.equal(byModel[0].modelId, 'lfm')

  const cmp = compareConfigs(
    all,
    'performance',
    { optimizationMode: 'performance' },
    'low-memory',
    { optimizationMode: 'low-memory' },
  )
  assert.equal(cmp.peakVramDeltaMb, -1100)
  assert.ok(cmp.summary.includes('VRAM -1100 MiB'))

  // Export JSON & CSV (with formula injection neutralized on '=Spark Evil').
  const jsonOut = await exportMetrics(dir, 'json')
  assert.equal(JSON.parse(jsonOut).count, 4)
  const csvOut = await exportMetrics(dir, 'csv')
  assert.ok(csvOut.includes("'=Spark Evil"), 'spreadsheet formula prefix must be neutralized')

  await clearMetrics(dir)
  assert.deepEqual(await queryMetrics(dir), [])
})

test('diagnostics redacts secrets, home paths, env vars, and emits JSON + Markdown', () => {
  process.env.TEST_SUPER_SECRET_KEY = 'sk-proj-supersecretvalue1234567890'
  try {
    const raw = [
      'Authorization: Bearer my-secret-bearer-token-abcdef123456',
      'OpenAI key sk-ant-api03-abcdefghijklmnop and hf_1234567890abcdefghij',
      'NVIDIA nvapi-abcdefghijklmnopqrst and GitHub ghp_1234567890abcdefghij',
      'AWS AKIAIOSFODNN7EXAMPLE and apiKey="topsecretvalue"',
      'Model path C:\\Users\\alice\\models\\spark.gguf and /home/alice/work',
      '-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----',
    ].join('\n')

    const redacted = redactDiagnosticText(raw, 'C:\\Users\\alice')
    for (const forbidden of [
      'my-secret-bearer-token-abcdef123456',
      'sk-ant-api03-abcdefghijklmnop',
      'hf_1234567890abcdefghij',
      'nvapi-abcdefghijklmnopqrst',
      'ghp_1234567890abcdefghij',
      'AKIAIOSFODNN7EXAMPLE',
      'topsecretvalue',
      'alice',
      'MIIEowIBAAKCAQEA',
    ]) {
      assert.ok(!redacted.includes(forbidden), `Leaked secret/path: ${forbidden}`)
    }

    assert.equal(sanitizeDiagnosticPath('/Users/bob/project/a.ts', '/Users/bob'), '~/project/a.ts')
    assert.deepEqual(
      redactDiagnosticObject({ apiKey: 'raw123', nested: { password: 'pw', ok: 'keep' } }),
      { apiKey: '[REDACTED]', nested: { password: '[REDACTED]', ok: 'keep' } },
    )

    const report = buildDiagnosticReport({
      appVersion: '0.2.1',
      hardware: { gpu: 'RTX 4050', vramMb: 6144, freeVramMb: 5500, fingerprint: 'abc123' },
      activeModel: {
        name: 'Spark X2.6 4B',
        path: 'C:\\Users\\alice\\models\\Spark-X2.6-4B-Q4_K_M.gguf',
        backend: 'Vulkan0',
        context: 16384,
        kvCache: 'q8_0',
        nGpuLayers: 32,
        optimizationMode: 'balanced',
      },
      metrics: [
        {
          id: '1',
          timestamp: Date.now(),
          modelId: 'spark',
          modelName: 'Spark X2.6 4B',
          contextSize: 16384,
          genTps: 42,
          promptTps: 650,
          ttftMs: 180,
        },
      ],
      logs: Array.from({ length: 250 }, (_, i) => `log line ${i} sk-1234567890abcdefghij`),
      maxLogLines: 5,
    })

    assert.equal(report.redactionApplied, true)
    assert.equal(report.activeModel?.fileName, 'Spark-X2.6-4B-Q4_K_M.gguf')
    assert.equal((report.activeModel as any).path, undefined, 'full path must not be emitted')
    assert.equal(report.logs.length, 5)
    assert.ok(!JSON.stringify(report).includes('sk-proj-supersecretvalue1234567890'))
    assert.ok(!JSON.stringify(report).includes('sk-1234567890abcdefghij'))
    assert.ok(!JSON.stringify(report).includes('alice'))

    const bundle = exportDiagnosticBundle({ appVersion: '0.2.1', logs: ['started ok'] })
    assert.equal(JSON.parse(bundle.json).appVersion, '0.2.1')
    assert.match(bundle.markdown, /## Locode Diagnostic Report/)
    assert.match(bundle.markdown, /started ok/)

    const posixReport = buildDiagnosticReport({
      activeModel: { path: '/home/bob/models/LFM3-1.7B-Q4_K_M.gguf' },
    })
    assert.equal(posixReport.activeModel?.fileName, 'LFM3-1.7B-Q4_K_M.gguf')
    assert.ok(!JSON.stringify(posixReport).includes('bob'))
    const mixedReport = buildDiagnosticReport({
      activeModel: { path: 'D:\\Users/carol\\models\\model.gguf' },
    })
    assert.equal(mixedReport.activeModel?.fileName, 'model.gguf')
    assert.ok(!JSON.stringify(mixedReport).includes('carol'))
  } finally {
    delete process.env.TEST_SUPER_SECRET_KEY
  }
})

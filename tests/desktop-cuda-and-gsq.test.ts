import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { createServer } from 'node:http'
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  CUDA_RUNTIME_MANIFEST,
  getCudaRuntimeDir,
  getCudaRuntimeStatus,
  installCudaRuntime,
  preflightCudaDlls,
  removeCudaRuntime,
  type CudaRuntimeManifest,
} from '../desktop/cuda-runtime.js'
import { catalog, ensureSharedShardLink } from '../desktop/catalog.js'

test('CUDA_RUNTIME_MANIFEST pins real b13598 SHA-256 digests and required DLLs', () => {
  assert.equal(CUDA_RUNTIME_MANIFEST.version, 'b13598')
  assert.equal(CUDA_RUNTIME_MANIFEST.cudaVersion, '12.4')
  assert.equal(CUDA_RUNTIME_MANIFEST.archives.length, 2)
  for (const a of CUDA_RUNTIME_MANIFEST.archives) {
    assert.match(a.sha256, /^[0-9a-f]{64}$/)
    assert.ok(a.size > 100_000_000)
    assert.match(a.url, /^https:\/\/github\.com\/ggml-org\/llama\.cpp\/releases\/download\/b13598\//)
  }
  assert.ok(CUDA_RUNTIME_MANIFEST.requiredFiles.includes('llama-server.exe'))
  assert.ok(CUDA_RUNTIME_MANIFEST.requiredFiles.includes('ggml-cuda.dll'))
  assert.ok(CUDA_RUNTIME_MANIFEST.requiredFiles.includes('cudart64_12.dll'))
})

test('installCudaRuntime verifies SHA-256, preflights DLLs, installs atomically, and removes cleanly', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-cuda-mgr-'))
  t.after(() => rm(dir, { recursive: true, force: true }))

  const payload = Buffer.from('synthetic-cuda-archive-payload')
  const sha = createHash('sha256').update(payload).digest('hex')
  const server = createServer((req, res) => {
    res.writeHead(200, { 'Content-Length': payload.length })
    res.end(payload)
  })
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
  t.after(() => new Promise<void>((resolve) => server.close(() => resolve())))
  const port = (server.address() as { port: number }).port

  const manifest: CudaRuntimeManifest = {
    version: 'test-b1',
    cudaVersion: '12.4',
    platform: 'win32',
    arch: 'x64',
    requiredFiles: ['llama-server.exe', 'ggml-cuda.dll'],
    archives: [
      { name: 'test-cuda.zip', url: `http://127.0.0.1:${port}/test-cuda.zip`, size: payload.length, sha256: sha },
    ],
  }

  // Bad checksum must reject and leave runtime uninstalled.
  const badManifest: CudaRuntimeManifest = {
    ...manifest,
    archives: [{ ...manifest.archives[0], sha256: '0'.repeat(64) }],
  }
  await assert.rejects(
    () =>
      installCudaRuntime(dir, {
        manifest: badManifest,
        reserveBytes: 0,
        extractZip: async (_zip, dest) => {
          await writeFile(join(dest, 'llama-server.exe'), 'exe')
          await writeFile(join(dest, 'ggml-cuda.dll'), 'dll')
        },
      }),
    /SHA-256 verification failed/i,
  )
  const afterFail = await getCudaRuntimeStatus(dir, { manifest, detectNvidia: async () => true })
  assert.equal(afterFail.installed, false)

  // Missing required DLL must reject cleanly.
  await assert.rejects(
    () =>
      installCudaRuntime(dir, {
        manifest,
        reserveBytes: 0,
        extractZip: async (_zip, dest) => {
          await writeFile(join(dest, 'llama-server.exe'), 'exe')
        },
      }),
    /missing required files: ggml-cuda\.dll/i,
  )

  // Valid archive + complete DLLs installs cleanly and removes cleanly.
  const phases: string[] = []
  const status = await installCudaRuntime(dir, {
    manifest,
    reserveBytes: 0,
    onProgress: (p) => phases.push(p.phase),
    extractZip: async (_zip, dest) => {
      await writeFile(join(dest, 'llama-server.exe'), 'exe-bytes')
      await writeFile(join(dest, 'ggml-cuda.dll'), 'dll-bytes')
    },
  })
  assert.equal(status.installed, true)
  assert.equal(status.missingFiles.length, 0)
  assert.ok(phases.includes('verifying'))
  assert.ok(phases.includes('extracting'))
  assert.ok(phases.includes('done'))

  const preflight = await preflightCudaDlls(getCudaRuntimeDir(dir), manifest.requiredFiles)
  assert.equal(preflight.ok, true)

  await removeCudaRuntime(dir)
  const afterRemove = await getCudaRuntimeStatus(dir, { manifest, detectNvidia: async () => false })
  assert.equal(afterRemove.installed, false)
})

test('catalog includes GSQ-RCO IQ3_XXS and IQ2_S sharing canonical Q8_0 n-gram shard', () => {
  const gsq = catalog.find((m) => m.id === 'qwen4-35b-a3b-gsq-rco')
  assert.ok(gsq, 'GSQ-RCO entry must exist in catalog')
  const iq3 = gsq.quants.find((q) => q.id === 'IQ3_XXS')
  const iq2 = gsq.quants.find((q) => q.id === 'IQ2_S')
  assert.ok(iq3 && iq2)
  assert.equal(iq3.parts[1].file, 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf')
  assert.equal(iq2.parts[1].file, 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf')
  assert.equal(iq3.parts[1].digest, iq2.parts[1].digest)
  assert.equal(iq3.parts[1].linkAs, 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf')
  assert.equal(iq2.parts[1].linkAs, 'Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf')
})

test('ensureSharedShardLink creates zero-copy hard links and preserves data when one link is deleted', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'locode-shard-link-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const canonical = join(dir, 'Qwen4-35B-A3B-ngram-Q8_0.gguf')
  const link1 = join(dir, 'IQ3_XXS-00002-of-00002.gguf')
  const link2 = join(dir, 'IQ2_S-00002-of-00002.gguf')
  const data = Buffer.from('shared-ngram-table-data')
  await writeFile(canonical, data)

  const res1 = await ensureSharedShardLink(canonical, link1, data.length)
  assert.equal(res1, 'hardlinked')
  const res1Again = await ensureSharedShardLink(canonical, link1, data.length)
  assert.equal(res1Again, 'reused')
  const res2 = await ensureSharedShardLink(canonical, link2, data.length)
  assert.equal(res2, 'hardlinked')

  const stCanon = await stat(canonical)
  const st1 = await stat(link1)
  const st2 = await stat(link2)
  assert.equal(stCanon.ino, st1.ino)
  assert.equal(stCanon.ino, st2.ino)
  assert.equal(stCanon.nlink, 3)

  // Deleting one quant's shard link must leave the other quant intact.
  await rm(link1)
  assert.equal((await readFile(link2)).toString(), 'shared-ngram-table-data')
})

import { activate, stopLocal, activeModel, getHardwareInfo } from '../desktop/local.js'
import { inspectGGUF } from '../desktop/gguf.js'
import { measureSpeed } from '../desktop/calibration.js'
import { getSharedLlamaRuntime } from '../src/providers/factory.js'
import { resolve, join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import assert from 'node:assert/strict'

async function main() {
  const models = process.argv.splice(2)
  assert.ok(models.length, 'Pass GGUF paths')
  const data = await mkdtemp(join(tmpdir(), 'locode-tuning-'))
  process.env.LOCODE_DATA_DIR = data
  const engine = { serverPath: resolve('desktop/src-tauri/agent/llama/llama-server.exe') }
  try {
    const hw = await getHardwareInfo()
    console.log(hw.gpu, hw.device, hw.freeVram)
    assert.ok(hw.device, 'No GPU detected')
    for (const model of models) {
      const path = resolve(model)
      const { arch } = await inspectGGUF(path)
      assert.ok(arch.layout)
      console.log('Tensor bytes', arch.layout.bytes, 'routed', arch.layout.experts)
      let winner = ''
      for (const cached of [false, true]) {
        const signal = AbortSignal.timeout(360000)
        let trials = 0,
          successful = 0,
          hybrid = false
        await activate(
          path,
          signal,
          (type, value) => {
            if (type === 'localProgress') {
              const msg = JSON.stringify(value)
              if (msg.includes('Testing ')) trials++
              if (msg.includes('generated tok/s')) {
                successful++
                if (msg.split('|')[2] !== '0') hybrid = true
              }
              if (/Testing |tok\/s|Selected |Trial skipped|failed|incompatible/i.test(msg))
                console.log(msg.slice(0, 350))
            }
          },
          4096,
          null,
          undefined,
          engine,
        )
        const m = activeModel()!
        console.log(
          m.name,
          m.backend,
          m.nGpuLayers,
          m.cpuMoeLayers,
          m.context,
          m.kvCache,
          m.batchSize,
          m.ubatchSize,
          m.restoredFromLastGood,
          trials,
        )
        assert.equal(m.backend, hw.device)
        assert.equal(m.restoredFromLastGood, cached)
        assert.equal(trials, cached ? 0 : 2)
        assert.equal(successful, trials)
        if (!cached && arch.isMoe) assert.ok(hybrid)
        const settings = JSON.stringify([
          m.nGpuLayers,
          m.cpuMoeLayers ?? 0,
          m.kvCache,
          m.batchSize,
          m.ubatchSize,
          m.flashAttn,
        ])
        if (!cached) {
          winner = settings
          assert.ok(m.trialSpeed)
        } else assert.equal(settings, winner)
        console.log(
          'Verification',
          await measureSpeed(getSharedLlamaRuntime().getApiBase(), signal),
        )
        await stopLocal()
      }
    }
  } finally {
    await stopLocal()
    await rm(data, { recursive: true, force: true })
  }
}
main().catch((err) => {
  console.error(err)
  process.exitCode = 1
})

import { build } from 'esbuild'
import { cp, mkdir, readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const dest = fileURLToPath(new URL('./src-tauri/agent/', import.meta.url))
await mkdir(dest, { recursive: true })
// Pin the Windows runtime so the packaged app can load GGUF files offline.
if (process.platform === 'win32' && process.arch === 'x64') {
  const version = 'b13598'
  const digest = 'affdf5a87f6bf6cc6ace883b0c848b80b85fc5303aa399fe3834906fee840fa6'
  const runtime = join(dest, 'llama')
  const archive = join(dest, '..', 'target', 'llama.zip')
  await mkdir(runtime, { recursive: true })
  await mkdir(join(dest, '..', 'target'), { recursive: true })
  const valid = (bytes) => createHash('sha256').update(bytes).digest('hex') === digest
  const cached = await readFile(archive).catch(() => null)
  if (!cached || !valid(cached)) {
    const url =
      'https://github.com/ggml-org/llama.cpp/releases/download/' +
      version +
      '/llama-' +
      version +
      '-bin-win-vulkan-x64.zip'
    const response = await fetch(url)
    if (!response.ok) throw Error('Could not download llama.cpp: ' + response.status)
    const bytes = Buffer.from(await response.arrayBuffer())
    if (!valid(bytes)) throw Error('llama.cpp checksum mismatch')
    await writeFile(archive, bytes)
  }
  execFileSync(
    'tar.exe',
    ['-xf', archive, '-C', runtime, 'llama-server.exe', '*.dll', 'LICENSE*'],
    { windowsHide: true },
  )
  await cp('LICENSE-llama.cpp', join(runtime, 'LICENSE-llama.cpp'))
}
const rootPkg = JSON.parse(
  await readFile(new URL('../package.json', import.meta.url), 'utf8'),
)
await build({
  entryPoints: ['agent.ts'],
  bundle: true,
  platform: 'node',
  format: 'esm',
  outfile: join(dest, 'agent.mjs'),
  define: {
    __LOCODE_VERSION__: JSON.stringify(rootPkg.version),
  },
  banner: {
    js: "import {createRequire} from 'node:module';const require=createRequire(import.meta.url);",
  },
  external: ['esbuild','node-pty'],
})
await cp(process.execPath, join(dest, process.platform === 'win32' ? 'node.exe' : 'node'))
for (const file of ['package.json','lib','LICENSE','prebuilds/'+process.platform+'-'+process.arch]) {
  await cp(join('node_modules/node-pty',file),join(dest,'node_modules/node-pty',file),{
    recursive:true,filter:path=>!path.endsWith('.pdb')})
}
for (const name of ['esbuild', '@esbuild/' + process.platform + '-' + process.arch]) {
  await cp(join('../node_modules', name), join(dest, 'node_modules', name), { recursive: true })
}

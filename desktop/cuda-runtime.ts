import { execFile } from 'node:child_process'
import { createWriteStream } from 'node:fs'
import { cp, mkdir, readdir, rename, rm, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { pipeline } from 'node:stream/promises'
import { promisify } from 'node:util'
import { setTimeout as delay } from 'node:timers/promises'
import { checkDiskSpace, verifyFileSha256 } from './catalog.js'

const execFileAsync = promisify(execFile)

export type CudaRuntimeArchive = {
  name: string
  url: string
  size: number
  sha256: string
}

export type CudaRuntimeManifest = {
  version: string
  cudaVersion: string
  platform: 'win32'
  arch: 'x64'
  requiredFiles: string[]
  archives: CudaRuntimeArchive[]
}

/**
 * Pinned ggml-org/llama.cpp b13598 Windows x64 CUDA 12.4 runtime pair.
 * Hashes verified directly against GitHub Releases API for tag b13598.
 */
export const CUDA_RUNTIME_MANIFEST: CudaRuntimeManifest = {
  version: 'b13598',
  cudaVersion: '12.4',
  platform: 'win32',
  arch: 'x64',
  requiredFiles: [
    'llama-server.exe',
    'ggml-cuda.dll',
    'cudart64_12.dll',
    'cublas64_12.dll',
    'cublasLt64_12.dll',
  ],
  archives: [
    {
      name: 'llama-b13598-bin-win-cuda-12.4-x64.zip',
      url: 'https://github.com/ggml-org/llama.cpp/releases/download/b13598/llama-b13598-bin-win-cuda-12.4-x64.zip',
      size: 407689599,
      sha256: 'f265868822d2ca3159245a1325a105f0eef4117c21f041e79ceb630c039df160',
    },
    {
      name: 'cudart-llama-bin-win-cuda-12.4-x64.zip',
      url: 'https://github.com/ggml-org/llama.cpp/releases/download/b13598/cudart-llama-bin-win-cuda-12.4-x64.zip',
      size: 391443627,
      sha256: '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6',
    },
  ],
}

export type CudaRuntimeProgress = {
  phase: 'checking' | 'downloading' | 'verifying' | 'extracting' | 'installing' | 'done'
  archiveName?: string
  archiveIndex?: number
  archiveCount?: number
  bytes: number
  totalBytes: number
  message: string
}

export type CudaRuntimeStatus = {
  supported: boolean
  installed: boolean
  version: string
  cudaVersion: string
  installDir: string
  serverPath?: string
  missingFiles: string[]
  installedBytes: number
  downloadBytes: number
  nvidiaDetected: boolean
}

export function getCudaRuntimeDir(dataDir: string): string {
  return join(dataDir, 'runtimes', 'cuda')
}

export function isCudaRuntimePlatformSupported(
  platform: NodeJS.Platform = process.platform,
  arch: string = process.arch,
): boolean {
  return platform === CUDA_RUNTIME_MANIFEST.platform && arch === CUDA_RUNTIME_MANIFEST.arch
}

async function isFile(filePath: string): Promise<boolean> {
  return Boolean((await stat(filePath).catch(() => null))?.isFile())
}

async function dirSizeBytes(dir: string): Promise<number> {
  const entries = await readdir(dir, { withFileTypes: true }).catch(() => [])
  let total = 0
  for (const entry of entries) {
    if (!entry.isFile()) continue
    const info = await stat(join(dir, entry.name)).catch(() => null)
    if (info) total += info.size
  }
  return total
}

export async function preflightCudaDlls(
  dir: string,
  requiredFiles: readonly string[] = CUDA_RUNTIME_MANIFEST.requiredFiles,
): Promise<{ ok: boolean; missingFiles: string[] }> {
  const missingFiles: string[] = []
  for (const file of requiredFiles) {
    if (!(await isFile(join(dir, file)))) {
      missingFiles.push(file)
    }
  }
  return { ok: missingFiles.length === 0, missingFiles }
}

async function detectNvidiaGpu(): Promise<boolean> {
  try {
    const { stdout } = await execFileAsync(
      'nvidia-smi',
      ['--query-gpu=name', '--format=csv,noheader'],
      { windowsHide: true, timeout: 4000 },
    )
    return stdout.trim().length > 0
  } catch {
    return false
  }
}

export async function getCudaRuntimeStatus(
  dataDir: string,
  options?: {
    manifest?: CudaRuntimeManifest
    detectNvidia?: () => Promise<boolean>
    platform?: NodeJS.Platform
    arch?: string
  },
): Promise<CudaRuntimeStatus> {
  const manifest = options?.manifest ?? CUDA_RUNTIME_MANIFEST
  const installDir = getCudaRuntimeDir(dataDir)
  const supported = isCudaRuntimePlatformSupported(options?.platform, options?.arch)
  const [preflight, installedBytes, nvidiaDetected] = await Promise.all([
    preflightCudaDlls(installDir, manifest.requiredFiles),
    dirSizeBytes(installDir),
    (options?.detectNvidia ?? detectNvidiaGpu)(),
  ])
  const serverPath = join(installDir, 'llama-server.exe')
  const installed = preflight.ok
  return {
    supported,
    installed,
    version: manifest.version,
    cudaVersion: manifest.cudaVersion,
    installDir,
    ...(installed ? { serverPath } : {}),
    missingFiles: preflight.missingFiles,
    installedBytes,
    downloadBytes: manifest.archives.reduce((sum, a) => sum + a.size, 0),
    nvidiaDetected,
  }
}

async function downloadArchiveWithResume(
  archive: CudaRuntimeArchive,
  targetPath: string,
  signal: AbortSignal,
  onBytes: (bytes: number) => void,
): Promise<void> {
  const partialPath = `${targetPath}.part`
  const existing = await stat(targetPath).catch(() => null)
  if (existing?.isFile() && existing.size === archive.size) {
    onBytes(archive.size)
    return
  }

  let start = (await stat(partialPath).catch(() => null))?.size ?? 0
  if (start > archive.size) {
    await rm(partialPath, { force: true })
    start = 0
  }

  if (start < archive.size) {
    for (let attempt = 0; ; attempt++) {
      const requestSignal = AbortSignal.any([signal, AbortSignal.timeout(180000)])
      try {
        const headers: Record<string, string> = {}
        if (start > 0) headers.Range = `bytes=${start}-`
        const res = await fetch(archive.url, { headers, signal: requestSignal })
        if (res.status === 200 && start > 0) {
          // Server ignored Range header; restart cleanly from 0.
          start = 0
        } else if (start > 0 && res.status !== 206) {
          await res.body?.cancel().catch(() => {})
          throw Error(`Unexpected HTTP ${res.status} while resuming ${archive.name}.`)
        } else if (!res.ok) {
          await res.body?.cancel().catch(() => {})
          throw Error(`Could not download ${archive.name} (HTTP ${res.status}).`)
        }
        if (!res.body) throw Error(`Empty response body for ${archive.name}.`)

        let downloaded = start
        const writer = createWriteStream(partialPath, { flags: start > 0 ? 'a' : 'w' })
        async function* trackBody() {
          const reader = res.body!.getReader()
          try {
            while (true) {
              const { done, value } = await reader.read()
              if (done) break
              downloaded += value.byteLength
              onBytes(downloaded)
              yield Buffer.from(value)
            }
          } finally {
            reader.releaseLock()
          }
        }
        await pipeline(trackBody(), writer, { signal: requestSignal })
        break
      } catch (err) {
        if (attempt >= 2 || signal.aborted) throw err
        start = (await stat(partialPath).catch(() => null))?.size ?? 0
        await delay(1000 * 2 ** attempt, undefined, { signal })
      }
    }
  }

  const finalInfo = await stat(partialPath)
  if (finalInfo.size !== archive.size) {
    await rm(partialPath, { force: true })
    throw Error(`Downloaded size mismatch for ${archive.name} (${finalInfo.size} vs ${archive.size}).`)
  }
  await rename(partialPath, targetPath)
}

async function defaultExtractZip(zipPath: string, destDir: string): Promise<void> {
  await mkdir(destDir, { recursive: true })
  await execFileAsync('tar.exe', ['-xf', zipPath, '-C', destDir], {
    windowsHide: true,
    timeout: 180000,
  })
}

export async function installCudaRuntime(
  dataDir: string,
  options?: {
    signal?: AbortSignal
    manifest?: CudaRuntimeManifest
    onProgress?: (progress: CudaRuntimeProgress) => void
    extractZip?: (zipPath: string, destDir: string) => Promise<void>
    reserveBytes?: number
  },
): Promise<CudaRuntimeStatus> {
  const signal = options?.signal ?? new AbortController().signal
  const manifest = options?.manifest ?? CUDA_RUNTIME_MANIFEST
  if (!options?.manifest && !isCudaRuntimePlatformSupported()) {
    throw Error('Managed CUDA runtime downloads are currently available on Windows x64 only.')
  }

  const installDir = getCudaRuntimeDir(dataDir)
  const cacheDir = join(dataDir, 'runtimes', '.cache', `cuda-${manifest.version}`)
  const stagingDir = join(dataDir, 'runtimes', `.staging-cuda-${process.pid}-${Date.now()}`)
  const backupDir = join(dataDir, 'runtimes', `.backup-cuda-${process.pid}-${Date.now()}`)
  const totalBytes = manifest.archives.reduce((sum, a) => sum + a.size, 0)
  const report = options?.onProgress ?? (() => {})

  report({
    phase: 'checking',
    bytes: 0,
    totalBytes,
    message: `Checking disk space for llama.cpp CUDA ${manifest.cudaVersion} (${manifest.version})...`,
  })

  await mkdir(cacheDir, { recursive: true })
  // Require enough room for archives + extracted binaries (~2.2x archive size).
  const spaceCheck = await checkDiskSpace(
    cacheDir,
    Math.ceil(totalBytes * 2.2),
    options?.reserveBytes ?? 512 * 1024 * 1024,
  )
  if (!spaceCheck.ok) {
    const availGb = (spaceCheck.availableBytes / 1073741824).toFixed(1)
    const needGb = ((spaceCheck.requiredBytes + spaceCheck.reserveBytes) / 1073741824).toFixed(1)
    throw Error(`Free up disk space before installing CUDA runtime (${availGb} GB free, ${needGb} GB needed).`)
  }

  const archivePaths: string[] = []
  let completedBefore = 0

  try {
    for (let i = 0; i < manifest.archives.length; i++) {
      signal.throwIfAborted()
      const archive = manifest.archives[i]
      const targetPath = join(cacheDir, archive.name)
      report({
        phase: 'downloading',
        archiveName: archive.name,
        archiveIndex: i,
        archiveCount: manifest.archives.length,
        bytes: completedBefore,
        totalBytes,
        message: `Downloading ${archive.name} (${i + 1}/${manifest.archives.length})...`,
      })
      await downloadArchiveWithResume(archive, targetPath, signal, (bytes) => {
        report({
          phase: 'downloading',
          archiveName: archive.name,
          archiveIndex: i,
          archiveCount: manifest.archives.length,
          bytes: Math.min(totalBytes, completedBefore + bytes),
          totalBytes,
          message: `Downloading ${archive.name} (${i + 1}/${manifest.archives.length})...`,
        })
      })

      report({
        phase: 'verifying',
        archiveName: archive.name,
        archiveIndex: i,
        archiveCount: manifest.archives.length,
        bytes: completedBefore + archive.size,
        totalBytes,
        message: `Verifying SHA-256 for ${archive.name}...`,
      })
      const check = await verifyFileSha256(targetPath, archive.sha256, signal)
      if (!check.ok) {
        await rm(targetPath, { force: true })
        throw Error(`SHA-256 verification failed for ${archive.name}. Retry the download.`)
      }
      archivePaths.push(targetPath)
      completedBefore += archive.size
    }

    signal.throwIfAborted()
    await mkdir(stagingDir, { recursive: true })
    const extractZip = options?.extractZip ?? defaultExtractZip
    for (let i = 0; i < archivePaths.length; i++) {
      report({
        phase: 'extracting',
        archiveName: manifest.archives[i].name,
        archiveIndex: i,
        archiveCount: manifest.archives.length,
        bytes: totalBytes,
        totalBytes,
        message: `Extracting ${manifest.archives[i].name}...`,
      })
      await extractZip(archivePaths[i], stagingDir)
    }

    const preflight = await preflightCudaDlls(stagingDir, manifest.requiredFiles)
    if (!preflight.ok) {
      throw Error(
        `Extracted CUDA runtime is missing required files: ${preflight.missingFiles.join(', ')}.`,
      )
    }

    report({
      phase: 'installing',
      bytes: totalBytes,
      totalBytes,
      message: 'Activating CUDA runtime...',
    })

    await mkdir(join(dataDir, 'runtimes'), { recursive: true })
    const hadPrevious = await stat(installDir).then(() => true, () => false)
    if (hadPrevious) {
      await rename(installDir, backupDir)
    }
    try {
      await rename(stagingDir, installDir)
    } catch {
      // Cross-device fallback
      await cp(stagingDir, installDir, { recursive: true })
      await rm(stagingDir, { recursive: true, force: true })
    }
    if (hadPrevious) {
      await rm(backupDir, { recursive: true, force: true }).catch(() => {})
    }
    await rm(cacheDir, { recursive: true, force: true }).catch(() => {})

    report({
      phase: 'done',
      bytes: totalBytes,
      totalBytes,
      message: `Installed llama.cpp CUDA ${manifest.cudaVersion} (${manifest.version}).`,
    })
    return getCudaRuntimeStatus(dataDir, { manifest })
  } catch (err) {
    await rm(stagingDir, { recursive: true, force: true }).catch(() => {})
    const hasBackup = await stat(backupDir).then(() => true, () => false)
    const hasInstall = await stat(installDir).then(() => true, () => false)
    if (hasBackup && !hasInstall) {
      await rename(backupDir, installDir).catch(() => {})
    }
    throw err
  }
}

export async function removeCudaRuntime(dataDir: string): Promise<void> {
  await rm(getCudaRuntimeDir(dataDir), { recursive: true, force: true })
}

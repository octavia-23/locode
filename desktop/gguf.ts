import { measureTensors, mergeLayouts, type TensorLayout } from './tensors.js'
import { open, stat } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'

export type GGUFMetadataValue = string | number | bigint | boolean | undefined

export type GGUFSplitInfo = {
  index: number // 1-based shard index
  count: number // total shard count
  isPrimary: boolean
  totalTensors?: number
  missingShards: string[]
  shardSizes: number[]
  totalShardSize: number
}

export type GGUFArchitectureInfo = {
  architecture?: string
  name?: string
  fileType?: number
  blockCount?: number
  contextLength?: number
  embeddingLength?: number
  feedForwardLength?: number
  attentionHeadCount?: number
  attentionHeadCountKv?: number
  keyLength?: number
  valueLength?: number
  attentionLayerCount?: number
  recurrentLayerCount?: number
  expertCount?: number
  expertUsedCount?: number
  expertFeedForwardLength?: number
  expertSharedCount?: number
  expertSharedFeedForwardLength?: number
  leadingDenseBlockCount?: number
  layout?: TensorLayout
  eagerTable?: boolean
  isMoe?: boolean
  isMmproj: boolean
}

export type GGUFInfo = {
  path: string
  fileSize: number
  magic: string
  version: number
  tensorCount: number
  kvCount: number
  metadata: Record<string, GGUFMetadataValue>
  metadataEntriesRead: number
  metadataTruncated: boolean
  arch: GGUFArchitectureInfo
  split?: GGUFSplitInfo
}

export type GGUFValidationResult = {
  valid: boolean
  errors: string[]
  warnings: string[]
  info?: GGUFInfo
}

export type GGUFInspectOptions = {
  checkShards?: boolean
  maxKvEntries?: number
  maxScanBytes?: number
  allowMinimalHeader?: boolean
}

const GGUF_MAGIC = 'GGUF'
const MIN_SUPPORTED_VERSION = 2
const MAX_SUPPORTED_VERSION = 3
const MAX_TOLERATED_VERSION = 10
const HEADER_MIN_BYTES = 24
const DEFAULT_MAX_KV_ENTRIES = 2048
const DEFAULT_MAX_SCAN_BYTES = 64 * 1024 * 1024
const MAX_KEY_BYTES = 1024
const MAX_STRING_VALUE_BYTES = 16 * 1024 * 1024

// GGUF metadata value type IDs (spec v2/v3)
const enum GGUFValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

const SCALAR_SIZES: Partial<Record<number, number>> = {
  [GGUFValueType.UINT8]: 1,
  [GGUFValueType.INT8]: 1,
  [GGUFValueType.UINT16]: 2,
  [GGUFValueType.INT16]: 2,
  [GGUFValueType.UINT32]: 4,
  [GGUFValueType.INT32]: 4,
  [GGUFValueType.FLOAT32]: 4,
  [GGUFValueType.BOOL]: 1,
  [GGUFValueType.UINT64]: 8,
  [GGUFValueType.INT64]: 8,
  [GGUFValueType.FLOAT64]: 8,
}

const SPLIT_NAME_RE = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i

function isMmprojName(filePath: string): boolean {
  const name = basename(filePath)
  return /\.gguf$/i.test(name) && /(?:^|[-_.])mmproj(?:[-_.]|$)/i.test(name)
}

class CorruptGGUFError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'CorruptGGUFError'
  }
}

class ScanLimitError extends Error {}

class BufferedFileReader {
  private buf = Buffer.allocUnsafe(64 * 1024)
  private bufStart = 0
  private bufLen = 0
  public pos = 0

  constructor(
    private handle: Awaited<ReturnType<typeof open>>,
    private fileSize: number,
    private maxScanBytes: number,
  ) {}

  private ensureCanRead(n: number) {
    if (!Number.isSafeInteger(n) || n < 0) {
      throw new CorruptGGUFError('Invalid length field in GGUF metadata.')
    }
    if (this.pos + n > this.fileSize) {
      throw new CorruptGGUFError(
        `Truncated GGUF metadata (needed ${n} bytes at offset ${this.pos}, file size ${this.fileSize}).`,
      )
    }
    if (this.pos + n > this.maxScanBytes) {
      throw new ScanLimitError('Metadata scan limit reached.')
    }
  }

  private async fill(at: number) {
    const remaining = Math.min(this.buf.length, this.fileSize - at)
    if (remaining <= 0) {
      this.bufStart = at
      this.bufLen = 0
      return
    }
    const { bytesRead } = await this.handle.read(this.buf, 0, remaining, at)
    if (bytesRead <= 0) {
      throw new CorruptGGUFError(`Unexpected EOF reading GGUF at offset ${at}.`)
    }
    this.bufStart = at
    this.bufLen = bytesRead
  }

  async readBytes(n: number): Promise<Buffer> {
    this.ensureCanRead(n)
    if (n === 0) return Buffer.alloc(0)
    if (this.pos >= this.bufStart && this.pos + n <= this.bufStart + this.bufLen) {
      const start = this.pos - this.bufStart
      const slice = Buffer.from(this.buf.subarray(start, start + n))
      this.pos += n
      return slice
    }
    if (n > this.buf.length / 2) {
      const out = Buffer.allocUnsafe(n)
      const { bytesRead } = await this.handle.read(out, 0, n, this.pos)
      if (bytesRead !== n) {
        throw new CorruptGGUFError(`Unexpected EOF reading GGUF at offset ${this.pos}.`)
      }
      this.pos += n
      return out
    }
    const out = Buffer.allocUnsafe(n)
    let copied = 0
    while (copied < n) {
      if (this.pos < this.bufStart || this.pos >= this.bufStart + this.bufLen) {
        await this.fill(this.pos)
      }
      const avail = this.bufStart + this.bufLen - this.pos
      const take = Math.min(avail, n - copied)
      this.buf.copy(out, copied, this.pos - this.bufStart, this.pos - this.bufStart + take)
      this.pos += take
      copied += take
    }
    return out
  }

  async skip(n: number): Promise<void> {
    if (!Number.isSafeInteger(n) || n < 0) {
      throw new CorruptGGUFError('Invalid skip length in GGUF metadata.')
    }
    if (this.pos + n > this.fileSize) {
      throw new CorruptGGUFError(
        `Truncated GGUF metadata while skipping ${n} bytes at offset ${this.pos} (file size ${this.fileSize}).`,
      )
    }
    this.pos += n
  }

  async readUInt8(): Promise<number> {
    return (await this.readBytes(1)).readUInt8(0)
  }

  async readInt8(): Promise<number> {
    return (await this.readBytes(1)).readInt8(0)
  }

  async readUInt16LE(): Promise<number> {
    return (await this.readBytes(2)).readUInt16LE(0)
  }

  async readInt16LE(): Promise<number> {
    return (await this.readBytes(2)).readInt16LE(0)
  }

  async readUInt32LE(): Promise<number> {
    return (await this.readBytes(4)).readUInt32LE(0)
  }

  async readInt32LE(): Promise<number> {
    return (await this.readBytes(4)).readInt32LE(0)
  }

  async readFloat32LE(): Promise<number> {
    return (await this.readBytes(4)).readFloatLE(0)
  }

  async readFloat64LE(): Promise<number> {
    return (await this.readBytes(8)).readDoubleLE(0)
  }

  async readBigUInt64LE(): Promise<bigint> {
    return (await this.readBytes(8)).readBigUInt64LE(0)
  }

  async readBigInt64LE(): Promise<bigint> {
    return (await this.readBytes(8)).readBigInt64LE(0)
  }

  async readString(maxBytes: number, capture: boolean): Promise<string | undefined> {
    const lenBig = await this.readBigUInt64LE()
    if (lenBig > BigInt(maxBytes) || lenBig > BigInt(this.fileSize)) {
      throw new CorruptGGUFError(`GGUF string length (${lenBig.toString()}) exceeds safe bounds.`)
    }
    const len = Number(lenBig)
    if (!capture) {
      await this.skip(len)
      return undefined
    }
    if (this.pos + len > this.maxScanBytes) {
      await this.skip(len)
      return undefined
    }
    return (await this.readBytes(len)).toString('utf8')
  }
}

function shouldCaptureKey(key: string): boolean {
  if (key.startsWith('general.') || key.startsWith('split.') || key.startsWith('clip.')) {
    return true
  }
  return /\.(block_count|context_length|embedding_length|feed_forward_length|expert_count|expert_used_count|expert_feed_forward_length|expert_shared_count|expert_shared_feed_forward_length|leading_dense_block_count|attention\.head_count|attention\.head_count_kv|attention\.key_length|attention\.value_length|attention\.full_attention_interval|attention\.sliding_window)$/.test(
    key,
  )
}

async function skipValue(reader: BufferedFileReader, type: number, depth = 0): Promise<void> {
  if (depth > 8) {
    throw new CorruptGGUFError('GGUF array nesting exceeds safe limit.')
  }
  const scalarSize = SCALAR_SIZES[type]
  if (scalarSize !== undefined) {
    await reader.skip(scalarSize)
    return
  }
  if (type === GGUFValueType.STRING) {
    await reader.readString(MAX_STRING_VALUE_BYTES, false)
    return
  }
  if (type === GGUFValueType.ARRAY) {
    const elemType = await reader.readUInt32LE()
    const countBig = await reader.readBigUInt64LE()
    if (countBig > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new CorruptGGUFError('GGUF array count exceeds safe bounds.')
    }
    const count = Number(countBig)
    const elemSize = SCALAR_SIZES[elemType]
    if (elemSize !== undefined) {
      const total = count * elemSize
      if (!Number.isSafeInteger(total)) {
        throw new CorruptGGUFError('GGUF array byte size overflows safe integer.')
      }
      await reader.skip(total)
      return
    }
    if (elemType !== GGUFValueType.STRING && elemType !== GGUFValueType.ARRAY) {
      throw new CorruptGGUFError(`Unknown GGUF array element type (${elemType}).`)
    }
    // Bound iteration for huge non-scalar arrays (e.g. 256K tokenizer string table).
    if (count > 500_000) {
      throw new ScanLimitError('Skipping oversized non-scalar GGUF metadata array.')
    }
    for (let i = 0; i < count; i++) {
      await skipValue(reader, elemType, depth + 1)
    }
    return
  }
  throw new CorruptGGUFError(`Unknown GGUF metadata value type (${type}).`)
}

async function readScalarOrString(
  reader: BufferedFileReader,
  type: number,
  capture: boolean,
): Promise<GGUFMetadataValue> {
  switch (type) {
    case GGUFValueType.UINT8:
      return reader.readUInt8()
    case GGUFValueType.INT8:
      return reader.readInt8()
    case GGUFValueType.UINT16:
      return reader.readUInt16LE()
    case GGUFValueType.INT16:
      return reader.readInt16LE()
    case GGUFValueType.UINT32:
      return reader.readUInt32LE()
    case GGUFValueType.INT32:
      return reader.readInt32LE()
    case GGUFValueType.FLOAT32:
      return reader.readFloat32LE()
    case GGUFValueType.BOOL: {
      const b = await reader.readUInt8()
      if (b > 1) throw new CorruptGGUFError(`Invalid GGUF boolean byte (${b}).`)
      return b === 1
    }
    case GGUFValueType.STRING:
      return reader.readString(MAX_STRING_VALUE_BYTES, capture)
    case GGUFValueType.UINT64: {
      const v = await reader.readBigUInt64LE()
      return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v
    }
    case GGUFValueType.INT64: {
      const v = await reader.readBigInt64LE()
      return v >= BigInt(Number.MIN_SAFE_INTEGER) && v <= BigInt(Number.MAX_SAFE_INTEGER)
        ? Number(v)
        : v
    }
    case GGUFValueType.FLOAT64:
      return reader.readFloat64LE()
    case GGUFValueType.ARRAY:
      await skipValue(reader, GGUFValueType.ARRAY, 0)
      return undefined
    default:
      throw new CorruptGGUFError(`Unknown GGUF metadata value type (${type}).`)
  }
}

function asPositiveNumber(value: GGUFMetadataValue): number | undefined {
  if (typeof value === 'bigint') {
    const n = Number(value)
    return Number.isFinite(n) && n > 0 ? n : undefined
  }
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined
}

function extractArchitecture(
  filePath: string,
  metadata: Record<string, GGUFMetadataValue>,
): GGUFArchitectureInfo {
  const architecture =
    typeof metadata['general.architecture'] === 'string'
      ? metadata['general.architecture']
      : undefined
  const prefix = architecture ? `${architecture}.` : undefined
  const getNum = (suffix: string) =>
    prefix ? asPositiveNumber(metadata[`${prefix}${suffix}`]) : undefined
  const hasClipKeys = Object.keys(metadata).some((k) => k.startsWith('clip.'))
  const isMmproj = architecture === 'clip' || hasClipKeys || isMmprojName(filePath)
  const expertCount = getNum('expert_count')
  const expertUsedCount = getNum('expert_used_count')
  const isMoe = Boolean(expertCount && expertCount > 1)
  const attentionLayerCount = asPositiveNumber(metadata['_locode.attention_layer_count'])
  const recurrentLayerCount = asPositiveNumber(metadata['_locode.recurrent_layer_count'])
  return {
    architecture,
    name: typeof metadata['general.name'] === 'string' ? metadata['general.name'] : undefined,
    fileType: asPositiveNumber(metadata['general.file_type']),
    blockCount: getNum('block_count'),
    contextLength: getNum('context_length'),
    embeddingLength: getNum('embedding_length'),
    feedForwardLength: getNum('feed_forward_length'),
    attentionHeadCount: getNum('attention.head_count'),
    attentionHeadCountKv: getNum('attention.head_count_kv'),
    keyLength: getNum('attention.key_length'),
    valueLength: getNum('attention.value_length'),
    ...(attentionLayerCount !== undefined ? { attentionLayerCount } : {}),
    ...(recurrentLayerCount !== undefined ? { recurrentLayerCount } : {}),
    expertCount,
    expertUsedCount,
    expertFeedForwardLength: getNum('expert_feed_forward_length'),
    expertSharedCount: getNum('expert_shared_count'),
    expertSharedFeedForwardLength: getNum('expert_shared_feed_forward_length'),
    leadingDenseBlockCount: getNum('leading_dense_block_count'),
    isMoe,
    isMmproj,
  }
}

export function parseSplitFileName(
  filePath: string,
): { prefix: string; index: number; count: number } | undefined {
  const match = SPLIT_NAME_RE.exec(basename(filePath))
  if (!match) return undefined
  const index = Number(match[2])
  const count = Number(match[3])
  if (
    !Number.isInteger(index) ||
    !Number.isInteger(count) ||
    count < 2 ||
    index < 1 ||
    index > count
  ) {
    return undefined
  }
  return { prefix: match[1], index, count }
}

async function resolveSplitInfo(
  filePath: string,
  fileSize: number,
  metadata: Record<string, GGUFMetadataValue>,
  checkShards: boolean,
): Promise<GGUFSplitInfo | undefined> {
  const nameSplit = parseSplitFileName(filePath)
  const metaSplitNo = metadata['split.no']
  const metaSplitCount = metadata['split.count']
  const metaIndex =
    typeof metaSplitNo === 'number' && Number.isInteger(metaSplitNo) && metaSplitNo >= 0
      ? metaSplitNo + 1
      : undefined
  const metaCount =
    typeof metaSplitCount === 'number' && Number.isInteger(metaSplitCount) && metaSplitCount >= 2
      ? metaSplitCount
      : undefined

  if (!nameSplit && !metaCount) return undefined

  const index = nameSplit?.index ?? metaIndex ?? 1
  const count = nameSplit?.count ?? metaCount ?? 1
  const totalTensors = asPositiveNumber(metadata['split.tensors.count'])
  const missingShards: string[] = []
  const shardSizes: number[] = []
  let totalShardSize = 0

  if (checkShards && nameSplit && count >= 2) {
    const dir = dirname(filePath)
    for (let i = 1; i <= count; i++) {
      const shardName = `${nameSplit.prefix}-${String(i).padStart(5, '0')}-of-${String(count).padStart(5, '0')}.gguf`
      if (i === index) {
        shardSizes.push(fileSize)
        totalShardSize += fileSize
        continue
      }
      const shardStat = await stat(join(dir, shardName)).catch(() => null)
      if (!shardStat?.isFile() || shardStat.size <= 0) {
        missingShards.push(shardName)
        shardSizes.push(0)
      } else {
        shardSizes.push(shardStat.size)
        totalShardSize += shardStat.size
      }
    }
  } else {
    shardSizes.push(fileSize)
    totalShardSize = fileSize
  }

  return {
    index,
    count,
    isPrimary: index === 1,
    totalTensors,
    missingShards,
    shardSizes,
    totalShardSize,
  }
}

export async function inspectGGUF(
  filePath: string,
  options: GGUFInspectOptions = {},
): Promise<GGUFInfo> {
  if (!/\.gguf$/i.test(filePath)) {
    throw new CorruptGGUFError('Choose a GGUF file.')
  }
  const fileStat = await stat(filePath)
  if (!fileStat.isFile()) {
    throw new CorruptGGUFError('Selected model path is not a file.')
  }
  if (fileStat.size < 8) {
    throw new CorruptGGUFError('Invalid or truncated GGUF file (smaller than 8-byte header).')
  }
  const maxKvEntries = options.maxKvEntries ?? DEFAULT_MAX_KV_ENTRIES
  const maxScanBytes = options.maxScanBytes ?? DEFAULT_MAX_SCAN_BYTES
  const checkShards = options.checkShards ?? true

  const handle = await open(filePath, 'r')
  try {
    const headLen = Math.min(HEADER_MIN_BYTES, fileStat.size)
    const header = Buffer.alloc(headLen)
    const { bytesRead } = await handle.read(header, 0, headLen, 0)
    if (bytesRead < 8) {
      throw new CorruptGGUFError('Invalid or truncated GGUF header.')
    }
    const magic = header.toString('ascii', 0, 4)
    const version = header.readUInt32LE(4)
    if (
      magic !== GGUF_MAGIC ||
      version < MIN_SUPPORTED_VERSION ||
      version > MAX_TOLERATED_VERSION
    ) {
      throw new CorruptGGUFError('Invalid or unsupported GGUF header.')
    }
    if (bytesRead < HEADER_MIN_BYTES) {
      if (options.allowMinimalHeader) {
        const split = await resolveSplitInfo(filePath, fileStat.size, {}, checkShards)
        return {
          path: filePath,
          fileSize: fileStat.size,
          magic,
          version,
          tensorCount: 0,
          kvCount: 0,
          metadata: {},
          metadataEntriesRead: 0,
          metadataTruncated: true,
          arch: extractArchitecture(filePath, {}),
          split,
        }
      }
      throw new CorruptGGUFError(
        `Truncated GGUF header (expected at least ${HEADER_MIN_BYTES} bytes, got ${bytesRead}).`,
      )
    }
    const tensorCountBig = header.readBigUInt64LE(8)
    const kvCountBig = header.readBigUInt64LE(16)
    if (tensorCountBig > BigInt(10_000_000) || kvCountBig > BigInt(10_000_000)) {
      throw new CorruptGGUFError('Corrupt GGUF header counts (file may be damaged).')
    }
    const tensorCount = Number(tensorCountBig)
    const kvCount = Number(kvCountBig)
    const metadata: Record<string, GGUFMetadataValue> = {}
    let entriesRead = 0
    let truncated = false

    let layout: TensorLayout | undefined
    if (kvCount > 0 || tensorCount > 0) {
      const reader = new BufferedFileReader(handle, fileStat.size, maxScanBytes)
      reader.pos = HEADER_MIN_BYTES
      const limit = Math.min(kvCount, maxKvEntries)
      try {
        for (let i = 0; i < limit; i++) {
          const key = await reader.readString(MAX_KEY_BYTES, true)
          if (!key) {
            throw new CorruptGGUFError(`Empty metadata key at index ${i} in GGUF header.`)
          }
          const valueType = await reader.readUInt32LE()
          if (key.endsWith('.attention.recurrent_layers') && valueType === GGUFValueType.ARRAY) {
            const elemType = await reader.readUInt32LE()
            const countBig = await reader.readBigUInt64LE()
            if (countBig > BigInt(Number.MAX_SAFE_INTEGER)) {
              throw new CorruptGGUFError('GGUF array count exceeds safe bounds.')
            }
            const count = Number(countBig)
            if (elemType === GGUFValueType.BOOL && count > 0 && count <= 8192) {
              const bytes = await reader.readBytes(count)
              let recurrent = 0
              let attention = 0
              for (let j = 0; j < count; j++) {
                const flag = bytes[j]
                if (flag > 1) {
                  throw new CorruptGGUFError(`Invalid GGUF boolean byte (${flag}) in recurrent_layers.`)
                }
                if (flag === 1) recurrent++
                else attention++
              }
              metadata['_locode.recurrent_layer_count'] = recurrent
              metadata['_locode.attention_layer_count'] = attention
            } else {
              const elemSize = SCALAR_SIZES[elemType]
              if (elemSize !== undefined) {
                const total = count * elemSize
                if (!Number.isSafeInteger(total)) {
                  throw new CorruptGGUFError('GGUF array byte size overflows safe integer.')
                }
                await reader.skip(total)
              } else {
                for (let j = 0; j < Math.min(count, 500_000); j++) {
                  await skipValue(reader, elemType, 1)
                }
              }
            }
            entriesRead++
            continue
          }
          const capture = shouldCaptureKey(key)
          if (capture) {
            const value = await readScalarOrString(reader, valueType, true)
            if (value !== undefined) metadata[key] = value
          } else {
            await skipValue(reader, valueType, 0)
          }
          entriesRead++
        }
        if (kvCount > maxKvEntries) truncated = true
        // Older metadata-only fixtures and unsupported layouts use the conservative estimator.
        if (!truncated && tensorCount && reader.pos < fileStat.size) {
          layout = await measureTensors(
            reader,
            tensorCount,
            fileStat.size,
            Number(metadata['general.alignment'] ?? 32),
          ).catch((err) => {
            if (err instanceof ScanLimitError || err instanceof CorruptGGUFError) return undefined
            throw err
          })
        }
      } catch (err) {
        if (err instanceof ScanLimitError) {
          truncated = true
        } else {
          throw err
        }
      }
    }

    const split = await resolveSplitInfo(filePath, fileStat.size, metadata, checkShards)
    if (split && checkShards && layout) {
      const name = parseSplitFileName(filePath)
      const parts = [layout]
      if (name && !split.missingShards.length && split.count <= 128) {
        for (let i = 1; i <= split.count; i++) {
          if (i === split.index) continue
          const other = join(
            dirname(filePath),
            name.prefix +
              '-' +
              String(i).padStart(5, '0') +
              '-of-' +
              String(split.count).padStart(5, '0') +
              '.gguf',
          )
          const part = await inspectGGUF(other, { ...options, checkShards: false })
          if (!part.arch.layout) break
          parts.push(part.arch.layout)
        }
      }
      layout = parts.length === split.count ? mergeLayouts(parts) : undefined
      if (split.totalTensors && layout?.count !== split.totalTensors) layout = undefined
    }
    return {
      path: filePath,
      fileSize: fileStat.size,
      magic,
      version,
      tensorCount,
      kvCount,
      metadata,
      metadataEntriesRead: entriesRead,
      metadataTruncated: truncated,
      arch: { ...extractArchitecture(filePath, metadata), layout },
      split,
    }
  } finally {
    await handle.close()
  }
}

export async function validateGGUF(
  filePath: string,
  options: GGUFInspectOptions = {},
): Promise<GGUFValidationResult> {
  const errors: string[] = []
  const warnings: string[] = []
  let info: GGUFInfo
  try {
    info = await inspectGGUF(filePath, options)
  } catch (err) {
    return {
      valid: false,
      errors: [err instanceof Error ? err.message : String(err)],
      warnings,
    }
  }

  if (info.version > MAX_SUPPORTED_VERSION) {
    warnings.push(
      `GGUF format version ${info.version} is newer than v${MAX_SUPPORTED_VERSION}; engine compatibility may vary.`,
    )
  }

  if (info.split) {
    if (!info.split.isPrimary) {
      errors.push(
        `This is split GGUF shard ${info.split.index} of ${info.split.count}. Select shard 1 (00001-of-${String(info.split.count).padStart(5, '0')}) to load the model.`,
      )
    }
    if (info.split.missingShards.length > 0) {
      errors.push(
        `Missing split GGUF shard(s): ${info.split.missingShards.join(', ')}. Download all parts into the same folder.`,
      )
    }
  }

  if (info.tensorCount === 0 && !info.metadataTruncated && info.fileSize >= HEADER_MIN_BYTES) {
    warnings.push('GGUF header reports 0 tensors; file may be metadata-only or incomplete.')
  }

  if (info.metadataTruncated) {
    warnings.push(
      'GGUF metadata scan stopped early due to size limit; memory estimate uses partial metadata.',
    )
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    info,
  }
}

/**
 * Validates the core GGUF magic and version header.
 * Preserves compatibility with lightweight GGUF fixtures while rejecting corrupt headers.
 */
export async function validateGGUFHeader(
  filePath: string,
  options?: { skipExtensionCheck?: boolean },
): Promise<void> {
  if (!options?.skipExtensionCheck && !/\.gguf$/i.test(filePath)) {
    throw Error('Choose a GGUF file.')
  }
  const handle = await open(filePath, 'r')
  try {
    const header = Buffer.alloc(8)
    const { bytesRead } = await handle.read(header, 0, 8, 0)
    if (
      bytesRead < 8 ||
      header.toString('ascii', 0, 4) !== GGUF_MAGIC ||
      header.readUInt32LE(4) < MIN_SUPPORTED_VERSION ||
      header.readUInt32LE(4) > MAX_TOLERATED_VERSION
    ) {
      throw Error('Invalid or unsupported GGUF header.')
    }
  } finally {
    await handle.close()
  }
}

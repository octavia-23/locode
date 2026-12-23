import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import ignore, { type Ignore } from 'ignore';
import { isSensitiveFile, isUnredactableSensitiveFile } from '../utils/secret-redactor.js';

export interface VectorChunkHit {
  path: string;
  startLine: number;
  endLine: number;
  score: number;
  lexicalScore: number;
  vectorScore: number;
  symbol?: string;
  snippet: string;
}

export interface VectorIndexStatus {
  cwd: string;
  fileCount: number;
  chunkCount: number;
  indexBytes: number;
  hasEmbeddings: boolean;
  updatedAt: string | null;
  vramUsageMb: 0;
}

export interface LocalVectorIndexOptions {
  indexDir?: string;
  maxFiles?: number;
  maxFileBytes?: number;
  maxChunksPerFile?: number;
  embedder?: (texts: string[]) => Promise<number[][]>;
}

interface StoredChunk {
  id: string;
  path: string;
  startLine: number;
  endLine: number;
  symbol?: string;
  snippet: string;
  /** Compact hashed term counts for BM25 scoring. */
  terms: Record<string, number>;
  termLen: number;
  /** Sparse hashed character-trigram TF vector (keys are bucket IDs 0..BUCKET_COUNT-1). */
  triVec: Record<string, number>;
  triNorm: number;
  /** Optional dense embedding vector when a pluggable embedder is provided. */
  embedding?: number[];
}

interface StoredFileMeta {
  mtimeMs: number;
  size: number;
  hash: string;
  chunkIds: string[];
}

interface PersistedIndex {
  version: number;
  cwd: string;
  updatedAt: string;
  hasEmbeddings: boolean;
  files: Record<string, StoredFileMeta>;
  chunks: StoredChunk[];
}

const INDEX_VERSION = 1;
const INDEX_FILENAME = 'search-index.json';
const TRIGRAM_BUCKETS = 2048;
const MAX_SNIPPET_CHARS = 900;
const MAX_TERMS_PER_CHUNK = 160;
const MAX_TRIGRAMS_PER_CHUNK = 180;
const RRF_K = 60;

const DEFAULT_IGNORED_DIRS = new Set([
  'node_modules',
  '.git',
  '.hg',
  '.svn',
  'dist',
  'build',
  'out',
  '.next',
  '.turbo',
  '.nuxt',
  'coverage',
  '.cache',
  '.locode',
  'target',
  'vendor',
  '__pycache__',
  '.venv',
  'venv',
]);

const DEFAULT_IGNORED_FILES = new Set(['.gitignore', '.gitattributes', '.npmignore']);

const SKIP_EXTENSIONS = new Set([
  '.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.ico', '.svg',
  '.pdf', '.zip', '.gz', '.tar', '.7z', '.rar', '.woff', '.woff2', '.ttf', '.eot',
  '.mp3', '.mp4', '.wav', '.avi', '.mov', '.mkv',
  '.exe', '.dll', '.so', '.dylib', '.bin', '.gguf', '.onnx', '.pt', '.pth', '.safetensors',
  '.sqlite', '.db', '.lock', '.map',
]);

const STOPWORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'are', 'was', 'were',
  'have', 'has', 'had', 'not', 'but', 'you', 'your', 'can', 'will', 'all',
  'any', 'use', 'used', 'using', 'into', 'when', 'where', 'what', 'which',
  'how', 'does', 'did', 'let', 'const', 'var', 'return', 'true', 'false', 'null', 'undefined',
]);

function normalizeRel(p: string): string {
  return p.replace(/\\/g, '/').replace(/^(?:\.\/)+/, '').replace(/\/+$/, '');
}

function canonicalForCompare(p: string): string {
  const resolved = path.resolve(p);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

function isInsideRoot(rootReal: string, candidateReal: string): boolean {
  const r = process.platform === 'win32' ? rootReal.toLowerCase() : rootReal;
  const c = process.platform === 'win32' ? candidateReal.toLowerCase() : candidateReal;
  const rel = path.relative(r, c);
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
}

function isBinaryBuffer(buf: Buffer): boolean {
  const len = Math.min(buf.length, 2048);
  let suspicious = 0;
  for (let i = 0; i < len; i++) {
    const b = buf[i];
    if (b === 0) return true;
    if (b < 7 || (b > 13 && b < 32 && b !== 27)) suspicious++;
  }
  return len > 0 && suspicious / len > 0.12;
}

function isBlockedSecretPath(relPath: string): boolean {
  return isSensitiveFile(relPath) || isUnredactableSensitiveFile(relPath);
}

/**
 * Splits camelCase, PascalCase, snake_case, and kebab-case identifiers into searchable tokens.
 */
function tokenize(text: string): string[] {
  const expanded = text
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .replace(/[_\-./\\:]+/g, ' ');
  const matches = expanded.toLowerCase().match(/[a-z0-9]{2,}/g);
  if (!matches) return [];
  const out: string[] = [];
  for (const m of matches) {
    if (!STOPWORDS.has(m)) out.push(m);
  }
  return out;
}

function fnv1aHash(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0);
}

function buildTermMap(text: string, limit = MAX_TERMS_PER_CHUNK): { terms: Record<string, number>; termLen: number } {
  const tokens = tokenize(text);
  const counts = new Map<string, number>();
  for (const t of tokens) {
    counts.set(t, (counts.get(t) || 0) + 1);
  }
  const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]).slice(0, limit);
  const terms: Record<string, number> = {};
  for (const [k, v] of sorted) terms[k] = v;
  return { terms, termLen: tokens.length };
}

/**
 * Builds a sparse hashed character-trigram TF vector (log-scaled sublinear TF)
 * with L2 norm precomputed for fast cosine similarity with 0 MB VRAM.
 */
function buildTrigramVector(text: string, limit = MAX_TRIGRAMS_PER_CHUNK): { vec: Record<string, number>; norm: number } {
  const cleaned = text.toLowerCase().replace(/\s+/g, ' ').trim();
  if (cleaned.length < 3) return { vec: {}, norm: 0 };

  const counts = new Map<number, number>();
  const sampleLen = Math.min(cleaned.length, 4000);
  for (let i = 0; i <= sampleLen - 3; i++) {
    const tri = cleaned.slice(i, i + 3);
    if (tri.trim().length < 2) continue;
    const bucket = fnv1aHash(tri) % TRIGRAM_BUCKETS;
    counts.set(bucket, (counts.get(bucket) || 0) + 1);
  }

  const top = Array.from(counts.entries())
    .map(([b, c]) => [b, 1 + Math.log(c)] as [number, number])
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit);

  const vec: Record<string, number> = {};
  let sumSq = 0;
  for (const [b, w] of top) {
    const rounded = Math.round(w * 1000) / 1000;
    vec[String(b)] = rounded;
    sumSq += rounded * rounded;
  }
  return { vec, norm: Math.sqrt(sumSq) };
}

function sparseCosine(
  qVec: Record<string, number>,
  qNorm: number,
  dVec: Record<string, number>,
  dNorm: number
): number {
  if (qNorm <= 0 || dNorm <= 0) return 0;
  let dot = 0;
  for (const [k, qv] of Object.entries(qVec)) {
    const dv = dVec[k];
    if (dv !== undefined) dot += qv * dv;
  }
  return dot / (qNorm * dNorm);
}

function denseCosine(a: number[], b: number[]): number {
  if (a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

const SYMBOL_BOUNDARY_RE =
  /^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:abstract\s+)?(?:(?:function|class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)|(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>|def\s+([A-Za-z_][A-Za-z0-9_]*)|pub\s+(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)|func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*))/;

function extractBoundarySymbol(line: string): string | undefined {
  const m = SYMBOL_BOUNDARY_RE.exec(line);
  if (!m) return undefined;
  return m[1] || m[2] || m[3] || m[4] || m[5];
}

interface RawChunk {
  startLine: number;
  endLine: number;
  symbol?: string;
  text: string;
}

function chunkFileContent(content: string, maxChunks: number): RawChunk[] {
  const lines = content.split(/\r?\n/);
  if (lines.length === 0) return [];

  const targetLines = 40;
  const maxLines = 70;
  const overlapLines = 8;

  // Detect natural symbol boundaries (1-based line numbers)
  const boundaries: Array<{ lineIdx: number; symbol?: string }> = [];
  for (let i = 0; i < lines.length; i++) {
    const sym = extractBoundarySymbol(lines[i]);
    if (sym) boundaries.push({ lineIdx: i, symbol: sym });
  }

  const chunks: RawChunk[] = [];

  if (boundaries.length >= 2) {
    for (let bi = 0; bi < boundaries.length && chunks.length < maxChunks; bi++) {
      const start = bi === 0 && boundaries[0].lineIdx > 0 ? 0 : boundaries[bi].lineIdx;
      const nextBoundary = bi + 1 < boundaries.length ? boundaries[bi + 1].lineIdx : lines.length;
      const rawEnd = nextBoundary;

      if (rawEnd - start <= maxLines) {
        const text = lines.slice(start, rawEnd).join('\n');
        if (text.trim()) {
          chunks.push({
            startLine: start + 1,
            endLine: rawEnd,
            symbol: boundaries[bi].symbol,
            text,
          });
        }
      } else {
        // Sliding window inside large symbol block
        for (let s = start; s < rawEnd && chunks.length < maxChunks; s += targetLines - overlapLines) {
          const e = Math.min(rawEnd, s + targetLines);
          const text = lines.slice(s, e).join('\n');
          if (text.trim()) {
            chunks.push({
              startLine: s + 1,
              endLine: e,
              symbol: boundaries[bi].symbol,
              text,
            });
          }
          if (e >= rawEnd) break;
        }
      }
    }
    return chunks;
  }

  // Sliding window fallback for prose/configs/small scripts
  for (let s = 0; s < lines.length && chunks.length < maxChunks; s += targetLines - overlapLines) {
    const e = Math.min(lines.length, s + targetLines);
    const text = lines.slice(s, e).join('\n');
    if (text.trim()) {
      chunks.push({
        startLine: s + 1,
        endLine: e,
        symbol: extractBoundarySymbol(lines[s]),
        text,
      });
    }
    if (e >= lines.length) break;
  }

  return chunks;
}

/**
 * Zero-VRAM local hybrid code search index.
 * Combines BM25 lexical ranking, sparse hashed character-trigram TF-IDF cosine vectors,
 * and optional pluggable dense embeddings fused via Reciprocal Rank Fusion (RRF).
 */
export class LocalVectorIndex {
  private readonly cwd: string;
  private readonly indexDir: string;
  private readonly indexPath: string;
  private readonly maxFiles: number;
  private readonly maxFileBytes: number;
  private readonly maxChunksPerFile: number;
  private readonly embedder?: (texts: string[]) => Promise<number[][]>;

  private loaded = false;
  private files: Map<string, StoredFileMeta> = new Map();
  private chunks: StoredChunk[] = [];
  private updatedAt: string | null = null;
  private indexBytes = 0;
  private hasEmbeddings = false;

  constructor(cwd: string, options?: LocalVectorIndexOptions) {
    this.cwd = path.resolve(cwd);
    this.indexDir = options?.indexDir ? path.resolve(options.indexDir) : path.join(this.cwd, '.locode');
    this.indexPath = path.join(this.indexDir, INDEX_FILENAME);
    this.maxFiles = Math.max(1, options?.maxFiles ?? 1500);
    this.maxFileBytes = Math.max(1024, options?.maxFileBytes ?? 256 * 1024);
    this.maxChunksPerFile = Math.max(1, options?.maxChunksPerFile ?? 40);
    this.embedder = options?.embedder;
  }

  getStatus(): VectorIndexStatus {
    return {
      cwd: this.cwd,
      fileCount: this.files.size,
      chunkCount: this.chunks.length,
      indexBytes: this.indexBytes,
      hasEmbeddings: this.hasEmbeddings,
      updatedAt: this.updatedAt,
      vramUsageMb: 0,
    };
  }

  async load(): Promise<void> {
    this.loaded = true;
    try {
      const stat = await fs.stat(this.indexPath);
      if (!stat.isFile()) {
        this.resetInMemory();
        return;
      }
      const raw = await fs.readFile(this.indexPath, 'utf8');
      const parsed = JSON.parse(raw) as PersistedIndex;
      if (
        !parsed ||
        parsed.version !== INDEX_VERSION ||
        !parsed.files ||
        typeof parsed.files !== 'object' ||
        !Array.isArray(parsed.chunks) ||
        (parsed.cwd && canonicalForCompare(parsed.cwd) !== canonicalForCompare(this.cwd))
      ) {
        this.resetInMemory();
        return;
      }

      this.files = new Map(Object.entries(parsed.files));
      this.chunks = parsed.chunks.filter(c => c && typeof c.path === 'string' && !isBlockedSecretPath(c.path));
      this.updatedAt = parsed.updatedAt || null;
      this.hasEmbeddings = Boolean(parsed.hasEmbeddings);
      this.indexBytes = stat.size;
    } catch {
      // Corrupt or missing index recovers cleanly to empty state
      this.resetInMemory();
    }
  }

  private resetInMemory(): void {
    this.files.clear();
    this.chunks = [];
    this.updatedAt = null;
    this.indexBytes = 0;
    this.hasEmbeddings = false;
  }

  private async persist(): Promise<void> {
    await fs.mkdir(this.indexDir, { recursive: true });
    this.updatedAt = new Date().toISOString();
    const payload: PersistedIndex = {
      version: INDEX_VERSION,
      cwd: this.cwd,
      updatedAt: this.updatedAt,
      hasEmbeddings: this.hasEmbeddings,
      files: Object.fromEntries(this.files.entries()),
      chunks: this.chunks,
    };
    const json = JSON.stringify(payload);
    const tmpPath = `${this.indexPath}.${process.pid}.${crypto.randomBytes(4).toString('hex')}.tmp`;
    await fs.writeFile(tmpPath, json, { encoding: 'utf8', mode: 0o600 });
    await fs.rename(tmpPath, this.indexPath);
    this.indexBytes = Buffer.byteLength(json, 'utf8');
  }

  private async loadIgnoreFilter(): Promise<Ignore> {
    const ig = ignore();
    ig.add(['node_modules', '.git', '.locode', 'dist', 'build', 'out', 'coverage', '*.log', '*.lock', 'package-lock.json']);
    try {
      const gi = await fs.readFile(path.join(this.cwd, '.gitignore'), 'utf8');
      ig.add(gi);
    } catch {}
    return ig;
  }

  private async discoverFiles(rootReal: string, ig: Ignore): Promise<Array<{ rel: string; abs: string; mtimeMs: number; size: number }>> {
    const discovered: Array<{ rel: string; abs: string; mtimeMs: number; size: number }> = [];

    const walk = async (dir: string) => {
      if (discovered.length >= this.maxFiles) return;
      let entries;
      try {
        entries = await fs.readdir(dir, { withFileTypes: true });
      } catch {
        return;
      }

      for (const entry of entries) {
        if (discovered.length >= this.maxFiles) break;
        const name = entry.name;
        if (DEFAULT_IGNORED_DIRS.has(name)) continue;

        const full = path.join(dir, name);
        const rel = normalizeRel(path.relative(this.cwd, full));
        if (!rel) continue;

        // Skip symlinks that escape the workspace root
        let lstat;
        try {
          lstat = await fs.lstat(full);
        } catch {
          continue;
        }
        if (lstat.isSymbolicLink()) {
          let targetReal;
          try {
            targetReal = await fs.realpath(full);
          } catch {
            continue;
          }
          if (!isInsideRoot(rootReal, targetReal)) continue;
          try {
            lstat = await fs.stat(full);
          } catch {
            continue;
          }
        }

        if (lstat.isDirectory()) {
          if (ig.ignores(rel) || ig.ignores(rel + '/')) continue;
          await walk(full);
        } else if (lstat.isFile()) {
          if (DEFAULT_IGNORED_FILES.has(name.toLowerCase())) continue;
          if (ig.ignores(rel)) continue;
          if (isBlockedSecretPath(rel) || isBlockedSecretPath(name)) continue;
          const ext = path.extname(name).toLowerCase();
          if (SKIP_EXTENSIONS.has(ext)) continue;
          if (lstat.size === 0 || lstat.size > this.maxFileBytes) continue;
          discovered.push({ rel, abs: full, mtimeMs: lstat.mtimeMs, size: lstat.size });
        }
      }
    };

    await walk(this.cwd);
    return discovered;
  }

  async indexWorkspace(options?: { force?: boolean }): Promise<VectorIndexStatus> {
    if (!this.loaded) await this.load();
    if (options?.force) this.resetInMemory();

    const rootReal = await fs.realpath(this.cwd);
    const ig = await this.loadIgnoreFilter();
    const candidates = await this.discoverFiles(rootReal, ig);
    const seenPaths = new Set<string>();
    const chunksById = new Map<string, StoredChunk>(this.chunks.map(c => [c.id, c]));
    let changed = false;

    const toEmbed: StoredChunk[] = [];

    for (const file of candidates) {
      seenPaths.add(file.rel);
      const prev = this.files.get(file.rel);

      // Fast incremental skip when mtimeMs and size are unchanged
      if (!options?.force && prev && prev.mtimeMs === file.mtimeMs && prev.size === file.size) {
        const missingEmbed = Boolean(this.embedder) && prev.chunkIds.some(id => !chunksById.get(id)?.embedding);
        if (!missingEmbed) continue;
      }

      let rawBuf: Buffer;
      try {
        // Re-verify realpath right before reading (guards symlink swap)
        const fileReal = await fs.realpath(file.abs);
        if (!isInsideRoot(rootReal, fileReal)) continue;
        rawBuf = await fs.readFile(file.abs);
      } catch {
        continue;
      }
      if (isBinaryBuffer(rawBuf)) continue;

      const hash = crypto.createHash('sha256').update(rawBuf).digest('hex').slice(0, 16);
      if (!options?.force && prev && prev.hash === hash) {
        prev.mtimeMs = file.mtimeMs;
        prev.size = file.size;
        changed = true;
        continue;
      }

      // Remove old chunks for this file before adding updated ones
      if (prev) {
        for (const id of prev.chunkIds) chunksById.delete(id);
      }

      const content = rawBuf.toString('utf8');
      const rawChunks = chunkFileContent(content, this.maxChunksPerFile);
      const chunkIds: string[] = [];

      for (let idx = 0; idx < rawChunks.length; idx++) {
        const rc = rawChunks[idx];
        const id = `${file.rel}#${idx}`;
        const indexText = `${file.rel} ${rc.symbol || ''} ${rc.text}`;
        const { terms, termLen } = buildTermMap(indexText);
        const { vec: triVec, norm: triNorm } = buildTrigramVector(indexText);
        const chunk: StoredChunk = {
          id,
          path: file.rel,
          startLine: rc.startLine,
          endLine: rc.endLine,
          ...(rc.symbol ? { symbol: rc.symbol } : {}),
          snippet: rc.text.length > MAX_SNIPPET_CHARS ? rc.text.slice(0, MAX_SNIPPET_CHARS).trimEnd() + '\n...' : rc.text,
          terms,
          termLen,
          triVec,
          triNorm,
        };
        chunksById.set(id, chunk);
        chunkIds.push(id);
        if (this.embedder) toEmbed.push(chunk);
      }

      this.files.set(file.rel, { mtimeMs: file.mtimeMs, size: file.size, hash, chunkIds });
      changed = true;
    }

    // Prune deleted or newly-ignored/newly-secret files
    for (const existingPath of Array.from(this.files.keys())) {
      if (!seenPaths.has(existingPath) || isBlockedSecretPath(existingPath)) {
        const meta = this.files.get(existingPath);
        if (meta) {
          for (const id of meta.chunkIds) chunksById.delete(id);
        }
        this.files.delete(existingPath);
        changed = true;
      }
    }

    // Compute optional dense embeddings in bounded batches
    if (this.embedder && toEmbed.length > 0) {
      const batchSize = 32;
      for (let i = 0; i < toEmbed.length; i += batchSize) {
        const slice = toEmbed.slice(i, i + batchSize);
        const vectors = await this.embedder(slice.map(c => `${c.path}\n${c.symbol || ''}\n${c.snippet}`));
        for (let j = 0; j < slice.length; j++) {
          if (Array.isArray(vectors[j]) && vectors[j].length > 0) {
            slice[j].embedding = vectors[j];
          }
        }
      }
      this.hasEmbeddings = true;
      changed = true;
    }

    this.chunks = Array.from(chunksById.values());
    if (this.chunks.length === 0) this.hasEmbeddings = false;
    else this.hasEmbeddings = this.chunks.some(c => Array.isArray(c.embedding) && c.embedding.length > 0);

    if (changed || !this.updatedAt) {
      await this.persist();
    }

    return this.getStatus();
  }

  async search(query: string, options?: { limit?: number; pathPrefix?: string }): Promise<VectorChunkHit[]> {
    if (!this.loaded) await this.load();
    const trimmed = (query || '').trim();
    if (!trimmed) return [];
    if (this.chunks.length === 0) return [];

    const limit = Math.max(1, Math.min(50, Math.floor(options?.limit ?? 10)));
    const prefix = options?.pathPrefix ? normalizeRel(options.pathPrefix).toLowerCase() : '';

    const pool = prefix
      ? this.chunks.filter(c => c.path.toLowerCase().startsWith(prefix))
      : this.chunks;
    if (pool.length === 0) return [];

    const qTokens = tokenize(trimmed);
    const qTermSet = new Set(qTokens);
    const { vec: qTriVec, norm: qTriNorm } = buildTrigramVector(trimmed, 128);

    // Optional query embedding if embedder is configured and indexed chunks carry embeddings
    let qEmbedding: number[] | undefined;
    if (this.embedder && this.hasEmbeddings) {
      try {
        const res = await this.embedder([trimmed]);
        if (Array.isArray(res[0]) && res[0].length > 0) qEmbedding = res[0];
      } catch {
        qEmbedding = undefined;
      }
    }

    // Compute BM25 document frequency & average chunk length
    const N = pool.length;
    let totalLen = 0;
    const df = new Map<string, number>();
    for (const chunk of pool) {
      totalLen += chunk.termLen;
      for (const term of qTermSet) {
        if (chunk.terms[term] !== undefined) {
          df.set(term, (df.get(term) || 0) + 1);
        }
      }
    }
    const avgLen = Math.max(1, totalLen / N);
    const k1 = 1.2;
    const b = 0.75;

    const scored = pool.map(chunk => {
      // 1. BM25 lexical score + filename/symbol match boost
      let bm25 = 0;
      const lowerPath = chunk.path.toLowerCase();
      const lowerSym = (chunk.symbol || '').toLowerCase();
      for (const term of qTermSet) {
        const tf = chunk.terms[term] || 0;
        if (tf > 0) {
          const docFreq = df.get(term) || 0;
          const idf = Math.log(1 + (N - docFreq + 0.5) / (docFreq + 0.5));
          bm25 += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (chunk.termLen / avgLen))));
        }
        if (lowerSym && lowerSym.includes(term)) bm25 += 0.9;
        if (lowerPath.includes(term)) bm25 += 0.45;
      }

      // 2. Sparse hashed character-trigram vector cosine similarity
      const sparseVec = sparseCosine(qTriVec, qTriNorm, chunk.triVec, chunk.triNorm);

      // 3. Optional dense vector cosine similarity
      const denseVec = qEmbedding && chunk.embedding
        ? Math.max(0, denseCosine(qEmbedding, chunk.embedding))
        : undefined;

      const vectorScore = denseVec !== undefined
        ? denseVec * 0.75 + sparseVec * 0.25
        : sparseVec;

      return { chunk, lexicalScore: bm25, vectorScore, denseVec };
    });

    // Rank lists for Reciprocal Rank Fusion (RRF)
    const lexRanked = [...scored]
      .filter(s => s.lexicalScore > 0)
      .sort((a, b) => b.lexicalScore - a.lexicalScore);
    const vecRanked = [...scored]
      .filter(s => s.vectorScore > 0.08)
      .sort((a, b) => b.vectorScore - a.vectorScore);
    const denseRanked = qEmbedding
      ? [...scored]
          .filter(s => (s.denseVec ?? 0) > 0.01)
          .sort((a, b) => (b.denseVec ?? 0) - (a.denseVec ?? 0))
      : [];

    const rrfScores = new Map<string, number>();
    const addRanks = (list: typeof scored, weight: number) => {
      for (let r = 0; r < list.length; r++) {
        const id = list[r].chunk.id;
        rrfScores.set(id, (rrfScores.get(id) || 0) + weight / (RRF_K + r + 1));
      }
    };
    addRanks(lexRanked, 1.0);
    addRanks(vecRanked, 0.9);
    if (denseRanked.length > 0) addRanks(denseRanked, 1.2);

    const results: VectorChunkHit[] = [];
    for (const s of scored) {
      const rrf = rrfScores.get(s.chunk.id) || 0;
      if (rrf <= 0) continue;
      results.push({
        path: s.chunk.path,
        startLine: s.chunk.startLine,
        endLine: s.chunk.endLine,
        score: Math.round(rrf * 10000) / 10000,
        lexicalScore: Math.round(s.lexicalScore * 10000) / 10000,
        vectorScore: Math.round(s.vectorScore * 10000) / 10000,
        ...(s.chunk.symbol ? { symbol: s.chunk.symbol } : {}),
        snippet: s.chunk.snippet,
      });
    }

    results.sort((a, b) => b.score - a.score || b.lexicalScore - a.lexicalScore);
    return results.slice(0, limit);
  }

  async clear(): Promise<void> {
    this.resetInMemory();
    this.loaded = true;
    try {
      await fs.unlink(this.indexPath);
    } catch (err: any) {
      if (err?.code !== 'ENOENT') throw err;
    }
  }
}

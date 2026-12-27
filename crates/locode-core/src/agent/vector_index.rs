//! Pure-Rust zero-VRAM incremental local hybrid code search index.
//!
//! Faithful port of `src/agent/vector-index.ts`: combines BM25 lexical ranking,
//! sparse hashed character-trigram TF cosine similarity, and optional pluggable
//! dense embeddings fused via Reciprocal Rank Fusion (RRF).

use crate::secret_redactor::{is_sensitive_file, is_unredactable_sensitive_file};
use crate::util::{iso8601_now_utc, sha256_hex, write_file_atomic};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::UNIX_EPOCH;

const INDEX_VERSION: u32 = 1;
const INDEX_FILENAME: &str = "search-index.json";
const TRIGRAM_BUCKETS: usize = 2048;
const MAX_SNIPPET_CHARS: usize = 900;
const MAX_TERMS_PER_CHUNK: usize = 160;
const MAX_TRIGRAMS_PER_CHUNK: usize = 180;
const RRF_K: f64 = 60.0;

const DEFAULT_IGNORED_DIRS: &[&str] = &[
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    "dist",
    "build",
    "out",
    ".next",
    ".turbo",
    ".nuxt",
    "coverage",
    ".cache",
    ".locode",
    "target",
    "vendor",
    "__pycache__",
    ".venv",
    "venv",
];

const DEFAULT_IGNORED_FILES: &[&str] = &[".gitignore", ".gitattributes", ".npmignore"];

const SKIP_EXTENSIONS: &[&str] = &[
    "png",
    "jpg",
    "jpeg",
    "gif",
    "webp",
    "bmp",
    "ico",
    "svg",
    "pdf",
    "zip",
    "gz",
    "tar",
    "7z",
    "rar",
    "woff",
    "woff2",
    "ttf",
    "eot",
    "mp3",
    "mp4",
    "wav",
    "avi",
    "mov",
    "mkv",
    "exe",
    "dll",
    "so",
    "dylib",
    "bin",
    "gguf",
    "onnx",
    "pt",
    "pth",
    "safetensors",
    "sqlite",
    "db",
    "lock",
    "map",
];

const STOPWORDS: &[&str] = &[
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "not",
    "but",
    "you",
    "your",
    "can",
    "will",
    "all",
    "any",
    "use",
    "used",
    "using",
    "into",
    "when",
    "where",
    "what",
    "which",
    "how",
    "does",
    "did",
    "let",
    "const",
    "var",
    "return",
    "true",
    "false",
    "null",
    "undefined",
];

static CAMEL_SPLIT_1: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([a-z0-9])([A-Z])").expect("static regex"));
static CAMEL_SPLIT_2: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([A-Z]+)([A-Z][a-z])").expect("static regex"));
static SEP_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[_\-./\\:]+").expect("static regex"));
static TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z0-9]{2,}").expect("static regex"));
static WS_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").expect("static regex"));
static SYMBOL_BOUNDARY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:abstract\s+)?(?:(?:function|class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)|(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>|def\s+([A-Za-z_][A-Za-z0-9_]*)|pub\s+(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)|func\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*))",
    )
    .expect("static regex")
});

/// Pluggable dense embedding function (`texts -> embeddings`).
pub type EmbedderFn = Arc<dyn Fn(&[String]) -> Result<Vec<Vec<f32>>, String> + Send + Sync>;

/// Single ranked search result returned by [`LocalVectorIndex::search`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VectorChunkHit {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub score: f64,
    pub lexical_score: f64,
    pub vector_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    pub snippet: String,
}

/// Summary status of a [`LocalVectorIndex`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VectorIndexStatus {
    pub cwd: String,
    pub file_count: usize,
    pub chunk_count: usize,
    pub index_bytes: u64,
    pub has_embeddings: bool,
    pub updated_at: Option<String>,
    pub vram_usage_mb: u32,
}

/// Construction options for [`LocalVectorIndex`].
#[derive(Clone, Default)]
pub struct LocalVectorIndexOptions {
    pub index_dir: Option<PathBuf>,
    pub max_files: Option<usize>,
    pub max_file_bytes: Option<u64>,
    pub max_chunks_per_file: Option<usize>,
    pub embedder: Option<EmbedderFn>,
}

/// Search options for [`LocalVectorIndex::search`].
#[derive(Debug, Clone, Default)]
pub struct VectorSearchOptions {
    pub limit: Option<usize>,
    pub path_prefix: Option<String>,
}

/// Errors surfaced by [`LocalVectorIndex`] file operations.
#[derive(Debug, thiserror::Error)]
pub enum VectorIndexError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("embedder error: {0}")]
    Embedder(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredChunk {
    id: String,
    path: String,
    start_line: usize,
    end_line: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    symbol: Option<String>,
    snippet: String,
    terms: BTreeMap<String, usize>,
    term_len: usize,
    tri_vec: BTreeMap<String, f64>,
    tri_norm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredFileMeta {
    mtime_ms: u64,
    size: u64,
    hash: String,
    chunk_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedIndex {
    version: u32,
    cwd: String,
    updated_at: String,
    has_embeddings: bool,
    files: BTreeMap<String, StoredFileMeta>,
    chunks: Vec<StoredChunk>,
}

struct IgnoreRule {
    negated: bool,
    dir_only: bool,
    anchored: bool,
    regex: Regex,
}

struct IgnoreFilter {
    rules: Vec<IgnoreRule>,
}

impl IgnoreFilter {
    fn new() -> Self {
        Self { rules: Vec::new() }
    }

    fn add_pattern(&mut self, raw_line: &str) {
        let mut line = raw_line.trim_end_matches(&['\r', '\n'][..]);
        if line.trim().is_empty() || line.starts_with('#') {
            return;
        }
        let negated = if let Some(rest) = line.strip_prefix('!') {
            line = rest;
            true
        } else {
            false
        };
        let dir_only = if let Some(rest) = line.strip_suffix('/') {
            line = rest;
            true
        } else {
            false
        };
        let anchored = if let Some(rest) = line.strip_prefix('/') {
            line = rest;
            true
        } else {
            line.contains('/')
        };
        let pat = line.trim();
        if pat.is_empty() {
            return;
        }

        let mut re = String::new();
        if anchored {
            re.push('^');
        } else {
            re.push_str("(?:^|/)");
        }

        let bytes = pat.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'*' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                        re.push_str(".*");
                        i += 2;
                        if i < bytes.len() && bytes[i] == b'/' {
                            re.push_str("(?:/|$)?");
                            i += 1;
                        }
                    } else {
                        re.push_str("[^/]*");
                        i += 1;
                    }
                }
                b'?' => {
                    re.push_str("[^/]");
                    i += 1;
                }
                b'\\' if i + 1 < bytes.len() => {
                    re.push_str(&regex::escape(&(bytes[i + 1] as char).to_string()));
                    i += 2;
                }
                c => {
                    re.push_str(&regex::escape(&(c as char).to_string()));
                    i += 1;
                }
            }
        }
        if dir_only {
            re.push_str("(?:/|$)");
        } else {
            re.push_str("(?:/.*)?$");
        }

        if let Ok(regex) = Regex::new(&re) {
            self.rules.push(IgnoreRule {
                negated,
                dir_only,
                anchored,
                regex,
            });
        }
    }

    fn add_gitignore(&mut self, text: &str) {
        for line in text.lines() {
            self.add_pattern(line);
        }
    }

    fn ignores(&self, rel_path: &str, is_dir: bool) -> bool {
        let normalized = normalize_rel(rel_path);
        let mut ignored = false;
        for rule in &self.rules {
            if rule.dir_only && !is_dir {
                // Still match files inside an ignored directory prefix.
                let matched_parent = rule.regex.is_match(&normalized);
                if matched_parent && !rule.negated {
                    ignored = true;
                }
                continue;
            }
            let _ = rule.anchored;
            if rule.regex.is_match(&normalized) {
                ignored = !rule.negated;
            }
        }
        ignored
    }
}

fn normalize_rel(p: &str) -> String {
    let mut s = p.replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    s.trim_end_matches('/').to_string()
}

fn canonical_for_compare(p: &Path) -> String {
    let s = p.to_string_lossy().replace('\\', "/");
    let stripped = s.strip_prefix("//?/").unwrap_or(&s);
    if cfg!(windows) {
        stripped.to_ascii_lowercase()
    } else {
        stripped.to_string()
    }
}

fn is_inside_root(root_real: &Path, candidate_real: &Path) -> bool {
    let r = canonical_for_compare(root_real);
    let r_trimmed = r.trim_end_matches('/');
    let c = canonical_for_compare(candidate_real);
    c == r_trimmed
        || c.strip_prefix(r_trimmed)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn is_binary_buffer(buf: &[u8]) -> bool {
    let len = buf.len().min(2048);
    if len == 0 {
        return false;
    }
    let mut suspicious = 0usize;
    for &b in &buf[..len] {
        if b == 0 {
            return true;
        }
        if b < 7 || (b > 13 && b < 32 && b != 27) {
            suspicious += 1;
        }
    }
    (suspicious as f64) / (len as f64) > 0.12
}

fn is_blocked_secret_path(rel_path: &str) -> bool {
    is_sensitive_file(rel_path) || is_unredactable_sensitive_file(rel_path)
}

/// Splits camelCase, PascalCase, snake_case, and kebab-case identifiers into tokens.
fn tokenize(text: &str) -> Vec<String> {
    let s1 = CAMEL_SPLIT_1.replace_all(text, "$1 $2");
    let s2 = CAMEL_SPLIT_2.replace_all(&s1, "$1 $2");
    let s3 = SEP_SPLIT_RE.replace_all(&s2, " ");
    let lower = s3.to_ascii_lowercase();
    let stopwords: HashSet<&str> = STOPWORDS.iter().copied().collect();
    TOKEN_RE
        .find_iter(&lower)
        .map(|m| m.as_str())
        .filter(|tok| !stopwords.contains(tok))
        .map(String::from)
        .collect()
}

fn fnv1a_hash(s: &str) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for unit in s.encode_utf16() {
        h ^= u32::from(unit);
        h = h.wrapping_mul(16_777_619);
    }
    h
}

fn build_term_map(text: &str, limit: usize) -> (BTreeMap<String, usize>, usize) {
    let tokens = tokenize(text);
    let term_len = tokens.len();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for tok in tokens {
        *counts.entry(tok).or_insert(0) += 1;
    }
    let mut sorted: Vec<(String, usize)> = counts.into_iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    sorted.truncate(limit);
    let terms = sorted.into_iter().collect();
    (terms, term_len)
}

fn build_trigram_vector(text: &str, limit: usize) -> (BTreeMap<String, f64>, f64) {
    let lowered = text.to_lowercase();
    let cleaned = WS_RUN_RE.replace_all(&lowered, " ");
    let trimmed = cleaned.trim();
    let chars: Vec<char> = trimmed.chars().take(4000).collect();
    if chars.len() < 3 {
        return (BTreeMap::new(), 0.0);
    }

    let mut counts: HashMap<usize, usize> = HashMap::new();
    for win in chars.windows(3) {
        let tri: String = win.iter().collect();
        if tri.trim().chars().count() < 2 {
            continue;
        }
        let bucket = (fnv1a_hash(&tri) as usize) % TRIGRAM_BUCKETS;
        *counts.entry(bucket).or_insert(0) += 1;
    }

    let mut weighted: Vec<(usize, f64)> = counts
        .into_iter()
        .map(|(b, c)| (b, 1.0 + (c as f64).ln()))
        .collect();
    weighted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    weighted.truncate(limit);

    let mut vec = BTreeMap::new();
    let mut sum_sq = 0.0;
    for (b, w) in weighted {
        let rounded = (w * 1000.0).round() / 1000.0;
        vec.insert(b.to_string(), rounded);
        sum_sq += rounded * rounded;
    }
    (vec, sum_sq.sqrt())
}

fn sparse_cosine(
    q_vec: &BTreeMap<String, f64>,
    q_norm: f64,
    d_vec: &BTreeMap<String, f64>,
    d_norm: f64,
) -> f64 {
    if q_norm <= 0.0 || d_norm <= 0.0 {
        return 0.0;
    }
    let mut dot = 0.0;
    for (k, &qv) in q_vec {
        if let Some(&dv) = d_vec.get(k) {
            dot += qv * dv;
        }
    }
    dot / (q_norm * d_norm)
}

fn dense_cosine(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 0.0 {
        dot / denom
    } else {
        0.0
    }
}

fn extract_boundary_symbol(line: &str) -> Option<String> {
    let caps = SYMBOL_BOUNDARY_RE.captures(line)?;
    for group in 1..=5 {
        if let Some(m) = caps.get(group) {
            return Some(m.as_str().to_string());
        }
    }
    None
}

struct RawChunk {
    start_line: usize,
    end_line: usize,
    symbol: Option<String>,
    text: String,
}

fn chunk_file_content(content: &str, max_chunks: usize) -> Vec<RawChunk> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let target_lines = 40usize;
    let max_lines = 70usize;
    let overlap_lines = 8usize;
    let step = target_lines - overlap_lines;

    let mut boundaries: Vec<(usize, String)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(sym) = extract_boundary_symbol(line) {
            boundaries.push((i, sym));
        }
    }

    let mut chunks = Vec::new();

    if boundaries.len() >= 2 {
        for bi in 0..boundaries.len() {
            if chunks.len() >= max_chunks {
                break;
            }
            let start = if bi == 0 && boundaries[0].0 > 0 {
                0
            } else {
                boundaries[bi].0
            };
            let raw_end = if bi + 1 < boundaries.len() {
                boundaries[bi + 1].0
            } else {
                lines.len()
            };

            if raw_end.saturating_sub(start) <= max_lines {
                let text = lines[start..raw_end].join("\n");
                if !text.trim().is_empty() {
                    chunks.push(RawChunk {
                        start_line: start + 1,
                        end_line: raw_end,
                        symbol: Some(boundaries[bi].1.clone()),
                        text,
                    });
                }
            } else {
                let mut s = start;
                while s < raw_end && chunks.len() < max_chunks {
                    let e = raw_end.min(s + target_lines);
                    let text = lines[s..e].join("\n");
                    if !text.trim().is_empty() {
                        chunks.push(RawChunk {
                            start_line: s + 1,
                            end_line: e,
                            symbol: Some(boundaries[bi].1.clone()),
                            text,
                        });
                    }
                    if e >= raw_end {
                        break;
                    }
                    s += step;
                }
            }
        }
        return chunks;
    }

    let mut s = 0usize;
    while s < lines.len() && chunks.len() < max_chunks {
        let e = lines.len().min(s + target_lines);
        let text = lines[s..e].join("\n");
        if !text.trim().is_empty() {
            chunks.push(RawChunk {
                start_line: s + 1,
                end_line: e,
                symbol: extract_boundary_symbol(lines[s]),
                text,
            });
        }
        if e >= lines.len() {
            break;
        }
        s += step;
    }
    chunks
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn truncate_snippet(text: &str) -> String {
    if text.chars().count() <= MAX_SNIPPET_CHARS {
        return text.to_string();
    }
    let truncated: String = text.chars().take(MAX_SNIPPET_CHARS).collect();
    format!("{}\n...", truncated.trim_end())
}

fn file_mtime_ms(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

struct DiscoveredFile {
    rel: String,
    abs: PathBuf,
    mtime_ms: u64,
    size: u64,
}

/// Zero-VRAM local hybrid code search index with BM25, sparse hashed character-trigram
/// TF cosine vectors, optional pluggable dense embeddings, and RRF fusion.
pub struct LocalVectorIndex {
    cwd: PathBuf,
    index_path: PathBuf,
    max_files: usize,
    max_file_bytes: u64,
    max_chunks_per_file: usize,
    embedder: Option<EmbedderFn>,

    loaded: bool,
    files: BTreeMap<String, StoredFileMeta>,
    chunks: Vec<StoredChunk>,
    updated_at: Option<String>,
    index_bytes: u64,
    has_embeddings: bool,
}

impl LocalVectorIndex {
    /// Creates a new index handle rooted at `cwd` (does not touch disk until `load`/`index_workspace`).
    pub fn new(cwd: &Path, options: LocalVectorIndexOptions) -> Self {
        let abs_cwd = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
        let index_dir = options.index_dir.unwrap_or_else(|| abs_cwd.join(".locode"));
        let index_path = index_dir.join(INDEX_FILENAME);
        Self {
            cwd: abs_cwd,
            index_path,
            max_files: options.max_files.unwrap_or(1500).max(1),
            max_file_bytes: options.max_file_bytes.unwrap_or(256 * 1024).max(1024),
            max_chunks_per_file: options.max_chunks_per_file.unwrap_or(40).max(1),
            embedder: options.embedder,
            loaded: false,
            files: BTreeMap::new(),
            chunks: Vec::new(),
            updated_at: None,
            index_bytes: 0,
            has_embeddings: false,
        }
    }

    /// Returns current in-memory index metrics (`vram_usage_mb` is always `0`).
    pub fn status(&self) -> VectorIndexStatus {
        VectorIndexStatus {
            cwd: self.cwd.to_string_lossy().to_string(),
            file_count: self.files.len(),
            chunk_count: self.chunks.len(),
            index_bytes: self.index_bytes,
            has_embeddings: self.has_embeddings,
            updated_at: self.updated_at.clone(),
            vram_usage_mb: 0,
        }
    }

    /// Loads persisted `search-index.json`, recovering cleanly if missing, corrupt,
    /// wrong version, or generated for a different workspace directory.
    pub fn load(&mut self) {
        self.loaded = true;
        let Ok(meta) = fs::metadata(&self.index_path) else {
            self.reset_in_memory();
            return;
        };
        if !meta.is_file() {
            self.reset_in_memory();
            return;
        }
        let Ok(raw) = fs::read_to_string(&self.index_path) else {
            self.reset_in_memory();
            return;
        };
        let Ok(parsed) = serde_json::from_str::<PersistedIndex>(&raw) else {
            self.reset_in_memory();
            return;
        };
        if parsed.version != INDEX_VERSION {
            self.reset_in_memory();
            return;
        }
        if !parsed.cwd.is_empty()
            && canonical_for_compare(Path::new(&parsed.cwd)) != canonical_for_compare(&self.cwd)
        {
            self.reset_in_memory();
            return;
        }

        self.files = parsed.files;
        self.chunks = parsed
            .chunks
            .into_iter()
            .filter(|c| !is_blocked_secret_path(&c.path))
            .collect();
        self.updated_at = if parsed.updated_at.is_empty() {
            None
        } else {
            Some(parsed.updated_at)
        };
        self.has_embeddings = parsed.has_embeddings;
        self.index_bytes = meta.len();
    }

    fn reset_in_memory(&mut self) {
        self.files.clear();
        self.chunks.clear();
        self.updated_at = None;
        self.index_bytes = 0;
        self.has_embeddings = false;
    }

    fn persist(&mut self) -> Result<(), VectorIndexError> {
        let updated_at = iso8601_now_utc();
        let payload = PersistedIndex {
            version: INDEX_VERSION,
            cwd: self.cwd.to_string_lossy().to_string(),
            updated_at: updated_at.clone(),
            has_embeddings: self.has_embeddings,
            files: self.files.clone(),
            chunks: self.chunks.clone(),
        };
        let json = serde_json::to_vec(&payload)?;
        write_file_atomic(&self.index_path, &json, true)?;
        self.updated_at = Some(updated_at);
        self.index_bytes = json.len() as u64;
        Ok(())
    }

    fn load_ignore_filter(&self) -> IgnoreFilter {
        let mut ig = IgnoreFilter::new();
        for pat in [
            "node_modules",
            ".git",
            ".locode",
            "dist",
            "build",
            "out",
            "coverage",
            "*.log",
            "*.lock",
            "package-lock.json",
        ] {
            ig.add_pattern(pat);
        }
        if let Ok(gi) = fs::read_to_string(self.cwd.join(".gitignore")) {
            ig.add_gitignore(&gi);
        }
        ig
    }

    fn discover_files(&self, root_real: &Path, ig: &IgnoreFilter) -> Vec<DiscoveredFile> {
        let mut discovered = Vec::new();
        let ignored_dirs: HashSet<&str> = DEFAULT_IGNORED_DIRS.iter().copied().collect();
        let ignored_files: HashSet<&str> = DEFAULT_IGNORED_FILES.iter().copied().collect();
        let skip_exts: HashSet<&str> = SKIP_EXTENSIONS.iter().copied().collect();

        struct WalkCtx<'a> {
            cwd: &'a Path,
            root_real: &'a Path,
            ig: &'a IgnoreFilter,
            ignored_dirs: HashSet<&'a str>,
            ignored_files: HashSet<&'a str>,
            skip_exts: HashSet<&'a str>,
            max_files: usize,
            max_file_bytes: u64,
        }

        fn walk(dir: &Path, ctx: &WalkCtx<'_>, out: &mut Vec<DiscoveredFile>) {
            if out.len() >= ctx.max_files {
                return;
            }
            let Ok(read) = fs::read_dir(dir) else {
                return;
            };
            let mut entries: Vec<_> = read.filter_map(Result::ok).collect();
            entries.sort_by_key(|e| e.file_name());

            for entry in entries {
                if out.len() >= ctx.max_files {
                    break;
                }
                let name = entry.file_name().to_string_lossy().to_string();
                if ctx.ignored_dirs.contains(name.as_str()) {
                    continue;
                }

                let full = dir.join(&name);
                let Ok(rel_path) = full.strip_prefix(ctx.cwd) else {
                    continue;
                };
                let rel = normalize_rel(&rel_path.to_string_lossy());
                if rel.is_empty() {
                    continue;
                }

                let Ok(mut meta) = fs::symlink_metadata(&full) else {
                    continue;
                };
                if meta.file_type().is_symlink() {
                    let Ok(target_real) = fs::canonicalize(&full) else {
                        continue;
                    };
                    if !is_inside_root(ctx.root_real, &target_real) {
                        continue;
                    }
                    let Ok(target_meta) = fs::metadata(&full) else {
                        continue;
                    };
                    meta = target_meta;
                }

                if meta.is_dir() {
                    if ctx.ig.ignores(&rel, true) {
                        continue;
                    }
                    walk(&full, ctx, out);
                } else if meta.is_file() {
                    if ctx
                        .ignored_files
                        .contains(name.to_ascii_lowercase().as_str())
                    {
                        continue;
                    }
                    if ctx.ig.ignores(&rel, false) {
                        continue;
                    }
                    if is_blocked_secret_path(&rel) || is_blocked_secret_path(&name) {
                        continue;
                    }
                    let ext = Path::new(&name)
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(str::to_ascii_lowercase);
                    if ext.as_deref().is_some_and(|e| ctx.skip_exts.contains(e)) {
                        continue;
                    }
                    let size = meta.len();
                    if size == 0 || size > ctx.max_file_bytes {
                        continue;
                    }
                    out.push(DiscoveredFile {
                        rel,
                        abs: full,
                        mtime_ms: file_mtime_ms(&meta),
                        size,
                    });
                }
            }
        }

        let ctx = WalkCtx {
            cwd: &self.cwd,
            root_real,
            ig,
            ignored_dirs,
            ignored_files,
            skip_exts,
            max_files: self.max_files,
            max_file_bytes: self.max_file_bytes,
        };
        walk(&self.cwd, &ctx, &mut discovered);
        discovered
    }

    /// Incrementally indexes all eligible workspace files and persists changes atomically.
    pub fn index_workspace(&mut self, force: bool) -> Result<VectorIndexStatus, VectorIndexError> {
        if !self.loaded {
            self.load();
        }
        if force {
            self.reset_in_memory();
        }

        let root_real = fs::canonicalize(&self.cwd)?;
        let ig = self.load_ignore_filter();
        let candidates = self.discover_files(&root_real, &ig);
        let mut seen_paths = HashSet::new();
        let mut chunks_by_id: BTreeMap<String, StoredChunk> =
            self.chunks.drain(..).map(|c| (c.id.clone(), c)).collect();
        let mut changed = false;
        let mut to_embed_ids: Vec<String> = Vec::new();

        for file in candidates {
            seen_paths.insert(file.rel.clone());
            if !force {
                if let Some(prev) = self.files.get(&file.rel) {
                    if prev.mtime_ms == file.mtime_ms && prev.size == file.size {
                        let missing_embed = self.embedder.is_some()
                            && prev.chunk_ids.iter().any(|id| {
                                chunks_by_id.get(id).is_none_or(|c| c.embedding.is_none())
                            });
                        if !missing_embed {
                            continue;
                        }
                    }
                }
            }

            // Re-verify canonical path right before reading (guards symlink swaps).
            let Ok(file_real) = fs::canonicalize(&file.abs) else {
                continue;
            };
            if !is_inside_root(&root_real, &file_real) {
                continue;
            }
            let Ok(raw_buf) = fs::read(&file.abs) else {
                continue;
            };
            if is_binary_buffer(&raw_buf) {
                continue;
            }

            let hash = sha256_hex(&raw_buf)[..16].to_string();
            if !force {
                if let Some(prev) = self.files.get_mut(&file.rel) {
                    if prev.hash == hash {
                        prev.mtime_ms = file.mtime_ms;
                        prev.size = file.size;
                        changed = true;
                        continue;
                    }
                }
            }

            if let Some(prev) = self.files.get(&file.rel) {
                for id in &prev.chunk_ids {
                    chunks_by_id.remove(id);
                }
            }

            let content = String::from_utf8_lossy(&raw_buf);
            let raw_chunks = chunk_file_content(&content, self.max_chunks_per_file);
            let mut chunk_ids = Vec::with_capacity(raw_chunks.len());

            for (idx, rc) in raw_chunks.into_iter().enumerate() {
                let id = format!("{}#{idx}", file.rel);
                let index_text = format!(
                    "{} {} {}",
                    file.rel,
                    rc.symbol.as_deref().unwrap_or(""),
                    rc.text
                );
                let (terms, term_len) = build_term_map(&index_text, MAX_TERMS_PER_CHUNK);
                let (tri_vec, tri_norm) = build_trigram_vector(&index_text, MAX_TRIGRAMS_PER_CHUNK);
                let chunk = StoredChunk {
                    id: id.clone(),
                    path: file.rel.clone(),
                    start_line: rc.start_line,
                    end_line: rc.end_line,
                    symbol: rc.symbol,
                    snippet: truncate_snippet(&rc.text),
                    terms,
                    term_len,
                    tri_vec,
                    tri_norm,
                    embedding: None,
                };
                chunks_by_id.insert(id.clone(), chunk);
                chunk_ids.push(id.clone());
                if self.embedder.is_some() {
                    to_embed_ids.push(id);
                }
            }

            self.files.insert(
                file.rel,
                StoredFileMeta {
                    mtime_ms: file.mtime_ms,
                    size: file.size,
                    hash,
                    chunk_ids,
                },
            );
            changed = true;
        }

        // Prune deleted or newly-ignored/newly-secret files.
        let to_prune: Vec<String> = self
            .files
            .keys()
            .filter(|p| !seen_paths.contains(*p) || is_blocked_secret_path(p))
            .cloned()
            .collect();
        for existing in to_prune {
            if let Some(meta) = self.files.remove(&existing) {
                for id in meta.chunk_ids {
                    chunks_by_id.remove(&id);
                }
            }
            changed = true;
        }

        // Compute optional dense embeddings in bounded batches.
        if let Some(embedder) = &self.embedder {
            if !to_embed_ids.is_empty() {
                for batch in to_embed_ids.chunks(32) {
                    let texts: Vec<String> = batch
                        .iter()
                        .filter_map(|id| chunks_by_id.get(id))
                        .map(|c| {
                            format!(
                                "{}\n{}\n{}",
                                c.path,
                                c.symbol.as_deref().unwrap_or(""),
                                c.snippet
                            )
                        })
                        .collect();
                    let vectors = embedder(&texts).map_err(VectorIndexError::Embedder)?;
                    for (id, vec) in batch.iter().zip(vectors) {
                        if !vec.is_empty() {
                            if let Some(chunk) = chunks_by_id.get_mut(id) {
                                chunk.embedding = Some(vec);
                            }
                        }
                    }
                }
                changed = true;
            }
        }

        self.chunks = chunks_by_id.into_values().collect();
        self.has_embeddings = !self.chunks.is_empty()
            && self
                .chunks
                .iter()
                .any(|c| c.embedding.as_ref().is_some_and(|e| !e.is_empty()));

        if changed || self.updated_at.is_none() {
            self.persist()?;
        }

        Ok(self.status())
    }

    /// Searches indexed chunks via BM25 + sparse trigram cosine (+ optional dense embeddings)
    /// fused using Reciprocal Rank Fusion (RRF).
    pub fn search(&mut self, query: &str, options: &VectorSearchOptions) -> Vec<VectorChunkHit> {
        if !self.loaded {
            self.load();
        }
        let trimmed = query.trim();
        if trimmed.is_empty() || self.chunks.is_empty() {
            return Vec::new();
        }

        let limit = options.limit.unwrap_or(10).clamp(1, 50);
        let prefix = options
            .path_prefix
            .as_deref()
            .map(|p| normalize_rel(p).to_ascii_lowercase())
            .unwrap_or_default();

        let pool: Vec<&StoredChunk> = if prefix.is_empty() {
            self.chunks.iter().collect()
        } else {
            self.chunks
                .iter()
                .filter(|c| c.path.to_ascii_lowercase().starts_with(&prefix))
                .collect()
        };
        if pool.is_empty() {
            return Vec::new();
        }

        let q_tokens = tokenize(trimmed);
        let q_term_set: HashSet<&str> = q_tokens.iter().map(String::as_str).collect();
        let (q_tri_vec, q_tri_norm) = build_trigram_vector(trimmed, 128);

        let q_embedding: Option<Vec<f32>> = if self.has_embeddings {
            self.embedder.as_ref().and_then(|embedder| {
                embedder(&[trimmed.to_string()])
                    .ok()
                    .and_then(|mut vs| vs.pop())
                    .filter(|v| !v.is_empty())
            })
        } else {
            None
        };

        let n = pool.len() as f64;
        let mut total_len = 0usize;
        let mut df: HashMap<&str, usize> = HashMap::new();
        for chunk in &pool {
            total_len += chunk.term_len;
            for &term in &q_term_set {
                if chunk.terms.contains_key(term) {
                    *df.entry(term).or_insert(0) += 1;
                }
            }
        }
        let avg_len = ((total_len as f64) / n).max(1.0);
        let k1 = 1.2;
        let b = 0.75;

        struct Scored<'a> {
            chunk: &'a StoredChunk,
            lexical_score: f64,
            vector_score: f64,
            dense_vec: Option<f64>,
        }

        let scored: Vec<Scored<'_>> = pool
            .into_iter()
            .map(|chunk| {
                let mut bm25 = 0.0;
                let lower_path = chunk.path.to_ascii_lowercase();
                let lower_sym = chunk
                    .symbol
                    .as_deref()
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();

                for &term in &q_term_set {
                    if let Some(&tf) = chunk.terms.get(term) {
                        if tf > 0 {
                            let doc_freq = *df.get(term).unwrap_or(&0) as f64;
                            let tf_f = tf as f64;
                            let idf = (1.0 + (n - doc_freq + 0.5) / (doc_freq + 0.5)).ln();
                            bm25 += idf
                                * ((tf_f * (k1 + 1.0))
                                    / (tf_f
                                        + k1 * (1.0 - b
                                            + b * ((chunk.term_len as f64) / avg_len))));
                        }
                    }
                    if !lower_sym.is_empty() && lower_sym.contains(term) {
                        bm25 += 0.9;
                    }
                    if lower_path.contains(term) {
                        bm25 += 0.45;
                    }
                }

                let sparse_vec =
                    sparse_cosine(&q_tri_vec, q_tri_norm, &chunk.tri_vec, chunk.tri_norm);
                let dense_vec = match (&q_embedding, &chunk.embedding) {
                    (Some(qe), Some(de)) => Some(dense_cosine(qe, de).max(0.0)),
                    _ => None,
                };
                let vector_score = match dense_vec {
                    Some(dv) => dv * 0.75 + sparse_vec * 0.25,
                    None => sparse_vec,
                };

                Scored {
                    chunk,
                    lexical_score: bm25,
                    vector_score,
                    dense_vec,
                }
            })
            .collect();

        let mut lex_ranked: Vec<usize> = scored
            .iter()
            .enumerate()
            .filter(|(_, s)| s.lexical_score > 0.0)
            .map(|(i, _)| i)
            .collect();
        lex_ranked.sort_by(|&a, &b| scored[b].lexical_score.total_cmp(&scored[a].lexical_score));

        let mut vec_ranked: Vec<usize> = scored
            .iter()
            .enumerate()
            .filter(|(_, s)| s.vector_score > 0.08)
            .map(|(i, _)| i)
            .collect();
        vec_ranked.sort_by(|&a, &b| scored[b].vector_score.total_cmp(&scored[a].vector_score));

        let mut dense_ranked: Vec<usize> = if q_embedding.is_some() {
            let mut list: Vec<usize> = scored
                .iter()
                .enumerate()
                .filter(|(_, s)| s.dense_vec.unwrap_or(0.0) > 0.01)
                .map(|(i, _)| i)
                .collect();
            list.sort_by(|&a, &b| {
                scored[b]
                    .dense_vec
                    .unwrap_or(0.0)
                    .total_cmp(&scored[a].dense_vec.unwrap_or(0.0))
            });
            list
        } else {
            Vec::new()
        };

        let mut rrf_scores: HashMap<&str, f64> = HashMap::new();
        let mut add_ranks = |list: &[usize], weight: f64| {
            for (rank, &idx) in list.iter().enumerate() {
                let id = scored[idx].chunk.id.as_str();
                *rrf_scores.entry(id).or_insert(0.0) += weight / (RRF_K + (rank + 1) as f64);
            }
        };
        add_ranks(&lex_ranked, 1.0);
        add_ranks(&vec_ranked, 0.9);
        if !dense_ranked.is_empty() {
            add_ranks(&dense_ranked, 1.2);
        }
        dense_ranked.clear();

        let mut results: Vec<VectorChunkHit> = scored
            .iter()
            .filter_map(|s| {
                let rrf = *rrf_scores.get(s.chunk.id.as_str())?;
                if rrf <= 0.0 {
                    return None;
                }
                Some(VectorChunkHit {
                    path: s.chunk.path.clone(),
                    start_line: s.chunk.start_line,
                    end_line: s.chunk.end_line,
                    score: round4(rrf),
                    lexical_score: round4(s.lexical_score),
                    vector_score: round4(s.vector_score),
                    symbol: s.chunk.symbol.clone(),
                    snippet: s.chunk.snippet.clone(),
                })
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.lexical_score.total_cmp(&a.lexical_score))
        });
        results.truncate(limit);
        results
    }

    /// Clears in-memory state and removes the persisted `search-index.json` file if present.
    pub fn clear(&mut self) -> Result<(), VectorIndexError> {
        self.reset_in_memory();
        self.loaded = true;
        match fs::remove_file(&self.index_path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(VectorIndexError::Io(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-vec-test-{label}-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn reports_zero_vram_accurate_line_ranges_and_symbol_names() {
        let cwd = TempDir::new("basic");
        fs::create_dir_all(cwd.path().join("src")).expect("mkdir src");
        fs::write(
            cwd.path().join("src").join("auth.ts"),
            [
                "// Authentication helpers",
                "export interface TokenClaims {",
                "  sub: string;",
                "  exp: number;",
                "}",
                "",
                "export function verifyRefreshToken(token: string): boolean {",
                "  return token.startsWith(\"rt_\");",
                "}",
                "",
                "export function hashPasswordSalt(password: string): string {",
                "  return `salt:${password}`;",
                "}",
            ]
            .join("\n"),
        )
        .expect("write auth.ts");

        let mut idx = LocalVectorIndex::new(cwd.path(), LocalVectorIndexOptions::default());
        let status = idx.index_workspace(false).expect("index");
        assert_eq!(status.vram_usage_mb, 0);
        assert_eq!(status.file_count, 1);
        assert!(status.chunk_count >= 2);
        assert!(!status.has_embeddings);
        assert!(status.index_bytes > 0);
        assert!(status.updated_at.is_some());

        let hits = idx.search(
            "verify refresh token",
            &VectorSearchOptions {
                limit: Some(3),
                path_prefix: None,
            },
        );
        assert!(!hits.is_empty());
        assert_eq!(hits[0].path, "src/auth.ts");
        assert_eq!(hits[0].symbol.as_deref(), Some("verifyRefreshToken"));
        assert_eq!(hits[0].start_line, 7);
        assert!(hits[0].end_line >= 9);
        assert!(hits[0].lexical_score > 0.0);
        assert!(hits[0].vector_score > 0.0);
        assert!(hits[0].score > 0.0);
    }

    #[test]
    fn excludes_secrets_gitignore_binaries_and_symlink_escapes() {
        let cwd = TempDir::new("exclude");
        let outside = TempDir::new("outside");
        fs::write(
            outside.path().join("leak.ts"),
            "export const SECRET_OUTSIDE_TOKEN = \"escape_me\";\n",
        )
        .expect("write leak");

        fs::write(
            cwd.path().join(".gitignore"),
            "ignored-dir/\n*.generated.ts\n",
        )
        .expect("write gitignore");
        fs::create_dir_all(cwd.path().join("ignored-dir")).expect("mkdir ignored");
        fs::write(
            cwd.path().join("ignored-dir").join("skip.ts"),
            "export const ignoredSecret = \"xyz\";\n",
        )
        .expect("write skip");
        fs::write(
            cwd.path().join("types.generated.ts"),
            "export const genMarker = \"skip_gen\";\n",
        )
        .expect("write generated");
        fs::write(cwd.path().join(".env"), "API_KEY=super_secret_env_value\n").expect("write env");
        fs::write(
            cwd.path().join(".env.production"),
            "DB_PASSWORD=prod_secret_value\n",
        )
        .expect("write env prod");
        fs::write(
            cwd.path().join("server.key"),
            "-----BEGIN PRIVATE KEY-----\nSECRET\n",
        )
        .expect("write key");
        fs::write(
            cwd.path().join("credentials.json"),
            "{\"client_secret\":\"topsecret\"}\n",
        )
        .expect("write creds");
        fs::write(
            cwd.path().join("binary.dat"),
            [0x00u8, 0x01, 0x02, 0x03, 0x41],
        )
        .expect("write bin");
        fs::write(
            cwd.path().join("safe.ts"),
            "export function computeInvoiceTotal(items: number[]) { return items.reduce((a,b)=>a+b,0); }\n",
        )
        .expect("write safe");

        let link = cwd.path().join("escape-link.ts");
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(outside.path().join("leak.ts"), &link);
        #[cfg(windows)]
        let _ = std::os::windows::fs::symlink_file(outside.path().join("leak.ts"), &link);

        let mut idx = LocalVectorIndex::new(cwd.path(), LocalVectorIndexOptions::default());
        let status = idx.index_workspace(false).expect("index");
        let raw_index = fs::read_to_string(cwd.path().join(".locode").join("search-index.json"))
            .expect("read index");
        let parsed: serde_json::Value = serde_json::from_str(&raw_index).expect("parse index");
        let indexed_paths: Vec<&str> = parsed["files"]
            .as_object()
            .expect("files object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(indexed_paths, vec!["safe.ts"]);
        assert_eq!(status.file_count, 1);

        for forbidden in [
            "super_secret_env_value",
            "prod_secret_value",
            "topsecret",
            "ignoredSecret",
            "skip_gen",
            "escape_me",
        ] {
            let hits = idx.search(forbidden, &VectorSearchOptions::default());
            assert!(
                hits.is_empty(),
                "Forbidden content {forbidden:?} must never appear"
            );
            assert!(!raw_index.contains(forbidden));
        }
    }

    #[test]
    fn incremental_reindex_picks_up_edits_prunes_deletions_reloads_and_clears() {
        let cwd = TempDir::new("incr");
        let file_a = cwd.path().join("alpha.ts");
        let file_b = cwd.path().join("beta.ts");
        fs::write(&file_a, "export function alphaStable() { return 1; }\n").expect("write a");
        fs::write(&file_b, "export function betaTempMarker() { return 2; }\n").expect("write b");

        let mut idx = LocalVectorIndex::new(cwd.path(), LocalVectorIndexOptions::default());
        let s1 = idx.index_workspace(false).expect("index 1");
        assert_eq!(s1.file_count, 2);

        let s2 = idx.index_workspace(false).expect("index 2");
        assert_eq!(s2.updated_at, s1.updated_at);

        fs::write(
            &file_a,
            "export function alphaUpdatedQuantum() { return 99; }\n",
        )
        .expect("rewrite a");
        fs::remove_file(&file_b).expect("delete b");
        let s3 = idx.index_workspace(false).expect("index 3");
        assert_eq!(s3.file_count, 1);

        assert!(!idx
            .search("betaTempMarker", &VectorSearchOptions::default())
            .iter()
            .any(|h| h.path == "beta.ts"));
        assert!(!idx
            .search("alphaStable", &VectorSearchOptions::default())
            .iter()
            .any(|h| h.snippet.contains("alphaStable")));
        let updated = idx.search("alphaUpdatedQuantum", &VectorSearchOptions::default());
        assert_eq!(updated.len(), 1);
        assert_eq!(updated[0].path, "alpha.ts");

        let mut fresh = LocalVectorIndex::new(cwd.path(), LocalVectorIndexOptions::default());
        fresh.load();
        assert_eq!(fresh.status().file_count, 1);
        assert_eq!(
            fresh.search("alphaUpdatedQuantum", &VectorSearchOptions::default())[0].path,
            "alpha.ts"
        );

        fresh.clear().expect("clear");
        assert_eq!(fresh.status().file_count, 0);
        assert!(!cwd
            .path()
            .join(".locode")
            .join("search-index.json")
            .exists());
    }

    #[test]
    fn recovers_from_corrupt_or_mismatched_cwd_index() {
        let cwd = TempDir::new("recover");
        fs::create_dir_all(cwd.path().join(".locode")).expect("mkdir .locode");
        fs::write(
            cwd.path().join(".locode").join("search-index.json"),
            "{not valid json!!!",
        )
        .expect("write corrupt");
        fs::write(
            cwd.path().join("ok.ts"),
            "export const recoveredOk = true;\n",
        )
        .expect("write ok.ts");

        let mut idx = LocalVectorIndex::new(cwd.path(), LocalVectorIndexOptions::default());
        idx.load();
        assert_eq!(idx.status().file_count, 0);

        let status = idx.index_workspace(false).expect("reindex");
        assert_eq!(status.file_count, 1);
        assert_eq!(
            idx.search("recoveredOk", &VectorSearchOptions::default())[0].path,
            "ok.ts"
        );

        let mismatched = serde_json::json!({
            "version": 1,
            "cwd": cwd.path().join("other-project").to_string_lossy(),
            "updatedAt": "now",
            "hasEmbeddings": false,
            "files": { "x.ts": { "mtimeMs": 1, "size": 1, "hash": "a", "chunkIds": [] } },
            "chunks": []
        });
        fs::write(
            cwd.path().join(".locode").join("search-index.json"),
            mismatched.to_string(),
        )
        .expect("write mismatch");
        let mut reloaded = LocalVectorIndex::new(cwd.path(), LocalVectorIndexOptions::default());
        reloaded.load();
        assert_eq!(reloaded.status().file_count, 0);
    }

    #[test]
    fn hybrid_bm25_sparse_trigram_and_dense_embedder_rrf_fusion() {
        let cwd = TempDir::new("hybrid");
        fs::create_dir_all(cwd.path().join("src")).expect("mkdir src");
        fs::write(
            cwd.path().join("src").join("database.ts"),
            "export function connectSqlitePool(url: string) { return { url, pool: 4 }; }\n",
        )
        .expect("write db");
        fs::write(
            cwd.path().join("src").join("renderer.ts"),
            "export function drawTerminalTable(rows: string[]) { return rows.join(\"\\n\"); }\n",
        )
        .expect("write renderer");
        fs::write(
            cwd.path().join("src").join("billing.ts"),
            "export function calculateSubscriptionProration(days: number) { return days * 2; }\n",
        )
        .expect("write billing");

        let mut offline = LocalVectorIndex::new(cwd.path(), LocalVectorIndexOptions::default());
        offline.index_workspace(false).expect("index offline");
        let db_hits = offline.search("sqlite connection pool", &VectorSearchOptions::default());
        assert_eq!(db_hits[0].path, "src/database.ts");
        let filtered = offline.search(
            "table",
            &VectorSearchOptions {
                limit: None,
                path_prefix: Some("src/billing".to_string()),
            },
        );
        assert!(filtered.is_empty());

        let embedder: EmbedderFn = Arc::new(|texts: &[String]| {
            Ok(texts
                .iter()
                .map(|text| {
                    let lower = text.to_ascii_lowercase();
                    if lower.contains("billing")
                        || lower.contains("proration")
                        || lower.contains("money")
                        || lower.contains("charge")
                    {
                        vec![1.0, 0.0, 0.0]
                    } else if lower.contains("sqlite") || lower.contains("database") {
                        vec![0.0, 1.0, 0.0]
                    } else {
                        vec![0.0, 0.0, 1.0]
                    }
                })
                .collect())
        });

        let mut dense = LocalVectorIndex::new(
            cwd.path(),
            LocalVectorIndexOptions {
                index_dir: Some(cwd.path().join(".locode-dense")),
                embedder: Some(embedder),
                ..Default::default()
            },
        );
        let status = dense.index_workspace(false).expect("index dense");
        assert!(status.has_embeddings);
        assert_eq!(status.vram_usage_mb, 0);

        let semantic_hits = dense.search("money charge", &VectorSearchOptions::default());
        assert!(!semantic_hits.is_empty());
        assert_eq!(semantic_hits[0].path, "src/billing.ts");
    }
}

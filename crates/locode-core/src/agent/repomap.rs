//! Dependency graph & PageRank codebase repository mapper.
//!
//! Faithful port of `src/agent/repomap.ts` (`FP-S07`).
//!
//! 1. Extracts multi-language symbols (TS/JS, Python, Rust, Go), imports, and references.
//! 2. Traverses workspace safely (ignore-aware, skips dotfiles, sensitive files, symlinks, large/binary files).
//! 3. Computes power-iteration PageRank (`d = 0.85`, 20 iterations) with optional personalization.
//! 4. Renders top-ranked symbols within a strict token/character budget.

use crate::secret_redactor::is_sensitive_file;
use crate::tools::search::{is_binary_buffer, IgnoreFilter};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

const MAX_SOURCE_FILE_BYTES: u64 = 512 * 1024;
const CACHE_TTL: Duration = Duration::from_secs(60);

const IGNORED_DIRS: &[&str] = &[
    "node_modules",
    ".git",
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
];

const CODE_EXTENSIONS: &[&str] = &["ts", "tsx", "js", "jsx", "mjs", "py", "rs", "go"];

static TS_IMPORT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"import\s+(?:type\s+)?(?:([^{}\n]+)\s*,?\s*)?(?:\{([^}]*)\})?\s*from\s+['"]([^'"]+)['"]"#,
    )
    .expect("static regex")
});
static TS_IFACE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:export\s+)?interface\s+([a-zA-Z0-9_$]+)(?:<[^>]+>)?(?:\s+extends\s+([^{]+))?")
        .expect("static regex")
});
static TS_CLASS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([a-zA-Z0-9_$]+)(?:<[^>]+>)?(?:\s+extends\s+([a-zA-Z0-9_$.]+))?(?:\s+implements\s+([^{]+))?",
    )
    .expect("static regex")
});
static TS_FN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([a-zA-Z0-9_$]+)\s*(?:<[^>]+>)?\s*\(([^)]*)\)",
    )
    .expect("static regex")
});
static TS_TYPE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:export\s+)?type\s+([a-zA-Z0-9_$]+)(?:<[^>]+>)?\s*=").expect("static regex")
});
static TS_ARROW_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?:export\s+)?const\s+([a-zA-Z0-9_$]+)\s*(?::\s*[^=]+)?\s*=\s*(?:async\s*)?(?:\(([^)]*)\)|([a-zA-Z0-9_$]+))\s*(?::\s*[^=]+)?\s*=>",
    )
    .expect("static regex")
});
static TS_CONST_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^export\s+const\s+([a-zA-Z0-9_$]+)").expect("static regex"));
static TS_PASCAL_REF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Z][a-zA-Z0-9_$]+\b").expect("static regex"));

static PY_IMPORT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:from\s+(\S+)\s+import|import\s+(\S+))").expect("static regex")
});
static PY_CLASS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^class\s+([a-zA-Z0-9_]+)").expect("static regex"));
static PY_FN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:async\s+)?def\s+([a-zA-Z0-9_]+)\s*\(([^)]*)\):").expect("static regex")
});

static RS_FN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^pub\s+(?:async\s+)?fn\s+([a-zA-Z0-9_]+)\s*\(([^)]*)\)").expect("static regex")
});
static RS_STRUCT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^pub\s+(?:struct|enum|trait)\s+([a-zA-Z0-9_]+)").expect("static regex")
});

static GO_FN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^func\s+([a-zA-Z0-9_]+)\s*\(([^)]*)\)").expect("static regex"));

static GENERIC_REF_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-zA-Z_$][a-zA-Z0-9_$]{2,}").expect("static regex"));
static WHITESPACE_RUN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+").expect("static regex"));
static ENTRYPOINT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)index|main|app|cli|server|root").expect("static regex"));
static JS_EXT_STRIP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\.(?:js|jsx|mjs|cjs)$").expect("static regex"));

/// Symbol category surfaced in repository maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SymbolKind {
    Function,
    Class,
    Interface,
    Type,
    Component,
    Const,
}

impl SymbolKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            SymbolKind::Function => "function",
            SymbolKind::Class => "class",
            SymbolKind::Interface => "interface",
            SymbolKind::Type => "type",
            SymbolKind::Component => "component",
            SymbolKind::Const => "const",
        }
    }
}

/// Extracted top-level symbol definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSymbol {
    pub kind: SymbolKind,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    pub line: usize,
}

/// Per-file symbol graph entry used for PageRank scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct FileMapEntry {
    pub relative_path: String,
    pub symbols: Vec<FileSymbol>,
    pub references: BTreeSet<String>,
    pub imports: BTreeSet<String>,
    pub line_count: usize,
    pub page_rank: Option<f64>,
}

/// PageRank-ranked repository map generator.
pub struct RepoMapGenerator {
    cwd: PathBuf,
    cached_map: Option<String>,
    cached_at: Option<Instant>,
    cached_key: String,
}

impl RepoMapGenerator {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            cached_map: None,
            cached_at: None,
            cached_key: String::new(),
        }
    }

    pub fn invalidate_cache(&mut self) {
        self.cached_map = None;
        self.cached_at = None;
        self.cached_key.clear();
    }

    /// Generates a high-density, PageRank-ranked repository map within a token budget.
    pub fn generate_map(
        &mut self,
        max_files: usize,
        max_tokens: usize,
        focus_files: Option<&[&str]>,
    ) -> String {
        let safe_max_files = max_files.max(1);
        let safe_max_tokens = max_tokens.max(50);
        let cache_key = format!("{safe_max_files}:{safe_max_tokens}");

        if focus_files.is_none() && self.cached_key == cache_key {
            if let (Some(ref map), Some(at)) = (&self.cached_map, self.cached_at) {
                if at.elapsed() < CACHE_TTL {
                    return map.clone();
                }
            }
        }

        let source_files = self.discover_source_files(safe_max_files * 2);
        if source_files.is_empty() {
            if focus_files.is_none() {
                self.cached_map = Some(String::new());
                self.cached_at = Some(Instant::now());
                self.cached_key = cache_key;
            }
            return String::new();
        }

        let mut entries = Vec::new();
        let mut symbol_to_file: HashMap<String, String> = HashMap::new();

        for file_path in source_files {
            if let Some(entry) = self.extract_file_symbols(&file_path) {
                if !entry.symbols.is_empty() || entry.line_count > 0 {
                    for sym in &entry.symbols {
                        symbol_to_file.insert(sym.name.clone(), entry.relative_path.clone());
                    }
                    entries.push(entry);
                }
            }
        }

        if entries.is_empty() {
            return String::new();
        }

        let normalized_focus: Option<Vec<String>> = focus_files.map(|list| {
            list.iter()
                .map(|f| normalize_focus_path(&self.cwd, f))
                .filter(|s| !s.is_empty())
                .collect()
        });

        self.compute_page_rank(&mut entries, &symbol_to_file, normalized_focus.as_deref());

        entries.sort_by(|a, b| {
            let score_a = calculate_entry_score(a, normalized_focus.as_deref());
            let score_b = calculate_entry_score(b, normalized_focus.as_deref());
            score_b
                .total_cmp(&score_a)
                .then_with(|| a.relative_path.cmp(&b.relative_path))
        });

        let selected = &entries[..entries.len().min(safe_max_files)];
        let header = "## Repository Codebase Map (Exported Symbols & Architecture):";
        let mut output_parts = vec![header.to_string()];
        let mut estimated_chars = header.len();

        let chars_per_token = if safe_max_tokens <= 1000 { 2.8 } else { 3.2 };
        let char_budget = (safe_max_tokens as f64 * chars_per_token).floor() as usize;
        let max_syms = if safe_max_tokens <= 1000 { 6 } else { 10 };

        for (included_files, entry) in selected.iter().enumerate() {
            let mut file_line = format!("• {} ({} lines)", entry.relative_path, entry.line_count);
            if !entry.symbols.is_empty() {
                let syms: Vec<String> = entry
                    .symbols
                    .iter()
                    .take(max_syms)
                    .map(|s| {
                        let sig = s
                            .signature
                            .as_deref()
                            .map(|sig| format!("({sig})"))
                            .unwrap_or_default();
                        format!("    {} {}{}", s.kind.as_str(), s.name, sig)
                    })
                    .collect();
                file_line.push_str(":\n");
                file_line.push_str(&syms.join("\n"));
                if entry.symbols.len() > max_syms {
                    file_line.push_str(&format!(
                        "\n    ... [{} more symbols]",
                        entry.symbols.len() - max_syms
                    ));
                }
            }

            if included_files > 0 && estimated_chars + file_line.len() + 1 > char_budget {
                output_parts.push(format!(
                    "  ... [{} additional files indexed in project]",
                    entries.len() - included_files
                ));
                break;
            }

            estimated_chars += file_line.len() + 1;
            output_parts.push(file_line);
        }

        let final_map = output_parts.join("\n");
        if focus_files.is_none() {
            self.cached_map = Some(final_map.clone());
            self.cached_at = Some(Instant::now());
            self.cached_key = cache_key;
        }
        final_map
    }

    /// Computes power-iteration PageRank (`d = 0.85`, 20 iterations) over file imports & symbol refs.
    pub fn compute_page_rank(
        &self,
        entries: &mut [FileMapEntry],
        symbol_to_file: &HashMap<String, String>,
        focus_files: Option<&[String]>,
    ) {
        let n = entries.len();
        if n == 0 {
            return;
        }

        let file_indices: HashMap<String, usize> = entries
            .iter()
            .enumerate()
            .map(|(idx, e)| (e.relative_path.clone(), idx))
            .collect();

        let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut in_edges: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (u, entry) in entries.iter().enumerate() {
            let mut target_indices = HashSet::new();

            // 1. Explicit relative imports (also maps ESM .js/.mjs/.cjs -> .ts/.tsx)
            let dir = Path::new(&entry.relative_path)
                .parent()
                .unwrap_or_else(|| Path::new(""));
            for imp in &entry.imports {
                let resolved_base = normalize_rel_join(dir, imp);
                let stripped_base = JS_EXT_STRIP_RE.replace(&resolved_base, "").into_owned();
                let candidates = [
                    resolved_base,
                    stripped_base.clone(),
                    format!("{stripped_base}.ts"),
                    format!("{stripped_base}.tsx"),
                    format!("{stripped_base}.js"),
                    format!("{stripped_base}.jsx"),
                    format!("{stripped_base}.mjs"),
                    format!("{stripped_base}/index.ts"),
                    format!("{stripped_base}/index.js"),
                ];
                for candidate in &candidates {
                    if let Some(&v) = file_indices.get(candidate) {
                        if v != u {
                            target_indices.insert(v);
                            break;
                        }
                    }
                }
            }

            // 2. Referenced symbols
            for reference in &entry.references {
                if let Some(defining_file) = symbol_to_file.get(reference) {
                    if defining_file != &entry.relative_path {
                        if let Some(&v) = file_indices.get(defining_file) {
                            target_indices.insert(v);
                        }
                    }
                }
            }

            for v in target_indices {
                out_edges[u].push(v);
                in_edges[v].push(u);
            }
        }

        let d = 0.85_f64;
        let mut ranks = vec![1.0 / n as f64; n];

        let mut teleport = vec![1.0 / n as f64; n];
        if let Some(focus) = focus_files {
            if !focus.is_empty() {
                let focus_set: HashSet<String> =
                    focus.iter().map(|f| f.replace('\\', "/")).collect();
                let matched: Vec<usize> = entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| focus_set.contains(&e.relative_path))
                    .map(|(idx, _)| idx)
                    .collect();
                if !matched.is_empty() {
                    teleport.fill(0.0);
                    let weight = 1.0 / matched.len() as f64;
                    for idx in matched {
                        teleport[idx] = weight;
                    }
                }
            }
        }

        let teleport_sum: f64 = teleport.iter().sum();
        if teleport_sum <= 0.0 || !teleport_sum.is_finite() {
            teleport.fill(1.0 / n as f64);
        } else {
            for t in &mut teleport {
                *t /= teleport_sum;
            }
        }

        for _ in 0..20 {
            let mut next_ranks = vec![0.0_f64; n];
            let sink_sum: f64 = (0..n)
                .filter(|&u| out_edges[u].is_empty())
                .map(|u| ranks[u])
                .sum();

            for v in 0..n {
                let incoming_sum: f64 = in_edges[v]
                    .iter()
                    .map(|&u| ranks[u] / out_edges[u].len() as f64)
                    .sum();
                next_ranks[v] =
                    (1.0 - d) * teleport[v] + d * (incoming_sum + sink_sum * teleport[v]);
            }
            ranks = next_ranks;
        }

        for (entry, rank) in entries.iter_mut().zip(ranks) {
            entry.page_rank = Some(rank);
        }
    }

    fn discover_source_files(&self, limit: usize) -> Vec<PathBuf> {
        let mut results = Vec::new();
        let root_filter = IgnoreFilter::from_workspace(&self.cwd);
        self.walk_dir(&self.cwd, limit, &root_filter, &mut results);
        results
    }

    fn walk_dir(
        &self,
        current_dir: &Path,
        limit: usize,
        parent_filter: &IgnoreFilter,
        results: &mut Vec<PathBuf>,
    ) {
        if results.len() >= limit {
            return;
        }

        let rel_dir = relative_slash_path(&self.cwd, current_dir);
        let filter = if rel_dir.is_empty() || rel_dir == "." {
            parent_filter.clone()
        } else {
            parent_filter.with_dir_gitignore(current_dir, &rel_dir)
        };

        let Ok(read_dir) = fs::read_dir(current_dir) else {
            return;
        };

        let mut children: Vec<(String, PathBuf, fs::FileType)> = Vec::new();
        for entry in read_dir.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            children.push((name, entry.path(), file_type));
        }
        children.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, full_path, file_type) in children {
            if results.len() >= limit {
                return;
            }
            if name.starts_with('.')
                || IGNORED_DIRS.contains(&name.as_str())
                || is_sensitive_file(&name)
                || is_sensitive_file(&full_path.to_string_lossy())
            {
                continue;
            }
            let rel = relative_slash_path(&self.cwd, &full_path);
            let is_dir = file_type.is_dir();
            if filter.is_ignored(&rel, is_dir) {
                continue;
            }
            if is_dir {
                self.walk_dir(&full_path, limit, &filter, results);
            } else if file_type.is_file() {
                let ext = full_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                if CODE_EXTENSIONS.contains(&ext.as_str()) {
                    results.push(full_path);
                }
            }
        }
    }

    fn extract_file_symbols(&self, full_path: &Path) -> Option<FileMapEntry> {
        let meta = fs::metadata(full_path).ok()?;
        if !meta.is_file() || meta.len() > MAX_SOURCE_FILE_BYTES {
            return None;
        }
        let bytes = fs::read(full_path).ok()?;
        if is_binary_buffer(&bytes) {
            return None;
        }
        let content = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = content.split('\n').collect();
        let relative_path = relative_slash_path(&self.cwd, full_path);
        let ext = full_path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        if matches!(ext.as_str(), "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs") {
            let (symbols, references, imports) = extract_typescript_symbols(&content);
            return Some(FileMapEntry {
                relative_path,
                symbols,
                references,
                imports,
                line_count: lines.len(),
                page_rank: None,
            });
        }

        let mut symbols = Vec::new();
        let mut references = BTreeSet::new();
        let mut imports = BTreeSet::new();

        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            let line_num = idx + 1;

            if ext == "py" {
                if let Some(caps) = PY_IMPORT_RE.captures(trimmed) {
                    if let Some(m) = caps.get(1).or_else(|| caps.get(2)) {
                        imports.insert(m.as_str().to_string());
                    }
                }
                if let Some(caps) = PY_CLASS_RE.captures(trimmed) {
                    symbols.push(FileSymbol {
                        kind: SymbolKind::Class,
                        name: caps[1].to_string(),
                        signature: None,
                        line: line_num,
                    });
                    continue;
                }
                if let Some(caps) = PY_FN_RE.captures(trimmed) {
                    symbols.push(FileSymbol {
                        kind: SymbolKind::Function,
                        name: caps[1].to_string(),
                        signature: Some(clean_params(&caps[2])),
                        line: line_num,
                    });
                    continue;
                }
            } else if ext == "rs" {
                if let Some(caps) = RS_FN_RE.captures(trimmed) {
                    symbols.push(FileSymbol {
                        kind: SymbolKind::Function,
                        name: caps[1].to_string(),
                        signature: Some(clean_params(&caps[2])),
                        line: line_num,
                    });
                    continue;
                }
                if let Some(caps) = RS_STRUCT_RE.captures(trimmed) {
                    symbols.push(FileSymbol {
                        kind: SymbolKind::Interface,
                        name: caps[1].to_string(),
                        signature: None,
                        line: line_num,
                    });
                    continue;
                }
            } else if ext == "go" {
                if let Some(caps) = GO_FN_RE.captures(trimmed) {
                    symbols.push(FileSymbol {
                        kind: SymbolKind::Function,
                        name: caps[1].to_string(),
                        signature: Some(clean_params(&caps[2])),
                        line: line_num,
                    });
                    continue;
                }
            }

            for m in GENERIC_REF_TOKEN_RE.find_iter(trimmed) {
                references.insert(m.as_str().to_string());
            }
        }

        Some(FileMapEntry {
            relative_path,
            symbols,
            references,
            imports,
            line_count: lines.len(),
            page_rank: None,
        })
    }
}

fn extract_typescript_symbols(
    content: &str,
) -> (Vec<FileSymbol>, BTreeSet<String>, BTreeSet<String>) {
    let mut symbols = Vec::new();
    let mut references = BTreeSet::new();
    let mut imports = BTreeSet::new();

    for (idx, line) in content.split('\n').enumerate() {
        let trimmed = line.trim();
        let line_num = idx + 1;

        if trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
            continue;
        }

        if let Some(caps) = TS_IMPORT_RE.captures(trimmed) {
            if let Some(imp) = caps.get(3) {
                let imp_path = imp.as_str().trim();
                if imp_path.starts_with('.') {
                    imports.insert(imp_path.to_string());
                }
            }
            if let Some(def_imp) = caps.get(1) {
                let name = def_imp.as_str().trim();
                if !name.is_empty() && name != "*" && !name.starts_with("as ") {
                    references.insert(name.to_string());
                }
            }
            if let Some(named) = caps.get(2) {
                for item in named.as_str().split(',') {
                    if let Some(sym) = item.split(" as ").next() {
                        let clean = sym.trim();
                        if !clean.is_empty() {
                            references.insert(clean.to_string());
                        }
                    }
                }
            }
        }

        if let Some(caps) = TS_IFACE_RE.captures(trimmed) {
            symbols.push(FileSymbol {
                kind: SymbolKind::Interface,
                name: caps[1].to_string(),
                signature: None,
                line: line_num,
            });
            if let Some(ext_list) = caps.get(2) {
                for ext in ext_list.as_str().split(',') {
                    let clean = ext.split('<').next().unwrap_or("").trim();
                    if !clean.is_empty() {
                        references.insert(clean.to_string());
                    }
                }
            }
            continue;
        }

        if let Some(caps) = TS_CLASS_RE.captures(trimmed) {
            symbols.push(FileSymbol {
                kind: SymbolKind::Class,
                name: caps[1].to_string(),
                signature: None,
                line: line_num,
            });
            if let Some(base) = caps.get(2) {
                let clean = base.as_str().split('.').next().unwrap_or("").trim();
                if !clean.is_empty() {
                    references.insert(clean.to_string());
                }
            }
            if let Some(impls) = caps.get(3) {
                for imp in impls.as_str().split(',') {
                    let clean = imp.split('<').next().unwrap_or("").trim();
                    if !clean.is_empty() {
                        references.insert(clean.to_string());
                    }
                }
            }
            continue;
        }

        if let Some(caps) = TS_FN_RE.captures(trimmed) {
            symbols.push(FileSymbol {
                kind: SymbolKind::Function,
                name: caps[1].to_string(),
                signature: Some(clean_params(&caps[2])),
                line: line_num,
            });
            continue;
        }

        if let Some(caps) = TS_TYPE_RE.captures(trimmed) {
            symbols.push(FileSymbol {
                kind: SymbolKind::Type,
                name: caps[1].to_string(),
                signature: None,
                line: line_num,
            });
            continue;
        }

        if let Some(caps) = TS_ARROW_RE.captures(trimmed) {
            let params = caps
                .get(2)
                .or_else(|| caps.get(3))
                .map_or("", |m| m.as_str());
            symbols.push(FileSymbol {
                kind: SymbolKind::Const,
                name: caps[1].to_string(),
                signature: Some(clean_params(params)),
                line: line_num,
            });
            continue;
        }

        if let Some(caps) = TS_CONST_RE.captures(trimmed) {
            symbols.push(FileSymbol {
                kind: SymbolKind::Const,
                name: caps[1].to_string(),
                signature: None,
                line: line_num,
            });
            continue;
        }

        for m in TS_PASCAL_REF_RE.find_iter(trimmed) {
            let word = m.as_str();
            if !matches!(
                word,
                "String"
                    | "Number"
                    | "Boolean"
                    | "Promise"
                    | "Array"
                    | "Record"
                    | "Object"
                    | "Set"
                    | "Map"
                    | "Date"
            ) {
                references.insert(word.to_string());
            }
        }
    }

    (symbols, references, imports)
}

fn clean_params(params: &str) -> String {
    let cleaned = WHITESPACE_RUN_RE.replace_all(params, " ");
    let trimmed = cleaned.trim();
    let mut chars = trimmed.char_indices();
    if chars.nth(50).is_some() {
        let end = trimmed
            .char_indices()
            .nth(47)
            .map_or(trimmed.len(), |(idx, _)| idx);
        format!("{}...", &trimmed[..end])
    } else {
        trimmed.to_string()
    }
}

fn calculate_entry_score(entry: &FileMapEntry, focus_files: Option<&[String]>) -> f64 {
    let is_entrypoint = ENTRYPOINT_RE.is_match(&entry.relative_path);
    let pr = entry.page_rank.unwrap_or(0.01);
    let symbol_weight = 1.0 + (1.0 + entry.symbols.len() as f64).log10();
    let entry_boost = if is_entrypoint { 1.5 } else { 1.0 };
    let mut focus_boost = 1.0;

    if let Some(focus) = focus_files {
        if !focus.is_empty() {
            let rel = entry.relative_path.to_ascii_lowercase();
            let is_focused = focus.iter().any(|f| {
                let norm = f.replace('\\', "/").to_ascii_lowercase();
                rel == norm || rel.ends_with(&norm) || norm.ends_with(&rel)
            });
            if is_focused {
                focus_boost = 3.0;
            }
        }
    }

    pr * symbol_weight * entry_boost * focus_boost
}

fn normalize_focus_path(cwd: &Path, raw: &str) -> String {
    let p = Path::new(raw);
    let rel = if p.is_absolute() {
        p.strip_prefix(cwd).unwrap_or(p)
    } else {
        p
    };
    let s = rel.to_string_lossy().replace('\\', "/");
    s.trim_start_matches("./").to_string()
}

fn normalize_rel_join(dir: &Path, imp: &str) -> String {
    let joined = dir.join(imp.replace('\\', "/"));
    let mut stack: Vec<String> = Vec::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                stack.pop();
            }
            Component::Normal(s) => stack.push(s.to_string_lossy().into_owned()),
            _ => {}
        }
    }
    stack.join("/")
}

fn relative_slash_path(cwd: &Path, full_path: &Path) -> String {
    let rel = full_path.strip_prefix(cwd).unwrap_or(full_path);
    rel.to_string_lossy().replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static DIR_SEQ: AtomicUsize = AtomicUsize::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-repomap-{label}-{}-{ts}-{seq}",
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
    fn extracts_multi_language_symbols_and_skips_ignored_and_sensitive_files() {
        let tmp = TempDir::new("extract");
        let src = tmp.path().join("src");
        fs::create_dir_all(&src).expect("mkdir src");
        fs::create_dir_all(tmp.path().join("node_modules/dep")).expect("mkdir nm");

        fs::write(
            src.join("config.ts"),
            r#"
export interface UserConfig {
  id: string;
  name: string;
}

export class ConfigManager {
  load() {}
}

export function parseConfig(raw: string): UserConfig {
  return JSON.parse(raw);
}

export const createDefaultConfig = () => ({ id: '1', name: 'default' });
"#,
        )
        .expect("write config.ts");

        fs::write(
            src.join("pipeline.py"),
            "class DataPipeline:\n    def process(self):\n        pass\n\ndef run_pipeline(source: str):\n    pass\n",
        )
        .expect("write pipeline.py");

        fs::write(
            src.join("lib.rs"),
            "pub struct Engine {}\npub async fn start_engine(port: u16) {}\n",
        )
        .expect("write lib.rs");

        fs::write(src.join("main.go"), "func handleReq(w Response) {}\n").expect("write main.go");
        fs::write(
            tmp.path().join("node_modules/dep/index.js"),
            "export function hidden() {}",
        )
        .expect("write nm");
        fs::write(tmp.path().join("credentials.json"), "{\"secret\":\"x\"}").expect("write creds");

        let mut generator = RepoMapGenerator::new(tmp.path());
        let map = generator.generate_map(20, 2000, None);

        assert!(map.contains("## Repository Codebase Map"));
        assert!(map.contains("src/config.ts"));
        assert!(map.contains("interface UserConfig"));
        assert!(map.contains("class ConfigManager"));
        assert!(map.contains("function parseConfig"));
        assert!(map.contains("const createDefaultConfig"));
        assert!(map.contains("src/pipeline.py"));
        assert!(map.contains("class DataPipeline"));
        assert!(map.contains("function run_pipeline"));
        assert!(map.contains("src/lib.rs"));
        assert!(map.contains("interface Engine"));
        assert!(map.contains("function start_engine"));
        assert!(map.contains("src/main.go"));
        assert!(map.contains("function handleReq"));
        assert!(!map.contains("node_modules"));
        assert!(!map.contains("credentials.json"));
    }

    #[test]
    fn respects_file_count_and_token_budget_and_gitignore() {
        let tmp = TempDir::new("budget");
        fs::write(tmp.path().join(".gitignore"), "ignored_mod.ts\n").expect("write gitignore");
        fs::write(
            tmp.path().join("ignored_mod.ts"),
            "export function shouldNotAppear() {}\n",
        )
        .expect("write ignored");
        for i in 0..10 {
            fs::write(
                tmp.path().join(format!("mod_{i}.ts")),
                format!("export function fn{i}(argA: string, argB: number) {{ return {i}; }}\n"),
            )
            .expect("write mod");
        }

        let mut generator = RepoMapGenerator::new(tmp.path());
        let map = generator.generate_map(3, 1000, None);
        assert!(map.contains("## Repository Codebase Map"));
        assert!(!map.contains("ignored_mod.ts"));
        let count = (0..10)
            .filter(|i| map.contains(&format!("mod_{i}.ts")))
            .count();
        assert!(count <= 3, "expected at most 3 files, got {count}");

        // Tight token budget stops early and reports additional files indexed
        let tiny = generator.generate_map(10, 60, None);
        assert!(tiny.contains("additional files indexed"));
    }

    #[test]
    fn pagerank_ranks_shared_dependencies_and_boosts_focus_files() {
        let tmp = TempDir::new("pagerank");
        let src = tmp.path().join("src");
        fs::create_dir_all(&src).expect("mkdir");

        fs::write(
            src.join("types.ts"),
            "export interface BaseEntity { id: string; }\nexport interface User extends BaseEntity { name: string; }\n",
        )
        .expect("write types");
        fs::write(
            src.join("user-service.ts"),
            "import { User } from './types.js';\nexport class UserService {\n  getUser(): User { return { id: '1', name: 'Alice' }; }\n}\n",
        )
        .expect("write user-service");
        fs::write(
            src.join("auth-service.ts"),
            "import { User } from './types.js';\nexport class AuthService {\n  validate(user: User): boolean { return true; }\n}\n",
        )
        .expect("write auth-service");
        fs::write(
            src.join("leaf-helper.ts"),
            "export function formatString(s: string) { return s.trim(); }\n",
        )
        .expect("write leaf");

        let mut generator = RepoMapGenerator::new(tmp.path());
        let map = generator.generate_map(10, 2000, None);
        let types_idx = map.find("types.ts").expect("types.ts present");
        let leaf_idx = map.find("leaf-helper.ts").expect("leaf-helper.ts present");
        assert!(
            types_idx < leaf_idx,
            "expected types.ts ({types_idx}) before leaf-helper.ts ({leaf_idx})"
        );

        let focused = generator.generate_map(10, 2000, Some(&["src/leaf-helper.ts"]));
        let focused_leaf = focused.find("leaf-helper.ts").expect("leaf present");
        let focused_types = focused.find("types.ts").expect("types present");
        assert!(
            focused_leaf < focused_types,
            "focused leaf ({focused_leaf}) should rank before types ({focused_types})"
        );
    }

    #[test]
    fn pagerank_scores_sum_to_one_with_sinks_and_personalization() {
        let generator = RepoMapGenerator::new(".");
        let make_entries = || {
            vec![
                FileMapEntry {
                    relative_path: "src/a.ts".to_string(),
                    symbols: vec![],
                    references: BTreeSet::from(["b".to_string()]),
                    imports: BTreeSet::from(["./b.js".to_string()]),
                    line_count: 10,
                    page_rank: None,
                },
                FileMapEntry {
                    relative_path: "src/b.ts".to_string(),
                    symbols: vec![],
                    references: BTreeSet::from(["c".to_string()]),
                    imports: BTreeSet::from(["./c.js".to_string()]),
                    line_count: 20,
                    page_rank: None,
                },
                FileMapEntry {
                    relative_path: "src/c.ts".to_string(),
                    symbols: vec![],
                    references: BTreeSet::new(),
                    imports: BTreeSet::new(),
                    line_count: 30,
                    page_rank: None,
                },
                FileMapEntry {
                    relative_path: "src/d.ts".to_string(),
                    symbols: vec![],
                    references: BTreeSet::new(),
                    imports: BTreeSet::new(),
                    line_count: 40,
                    page_rank: None,
                },
            ]
        };
        let sym_map = HashMap::from([
            ("b".to_string(), "src/b.ts".to_string()),
            ("c".to_string(), "src/c.ts".to_string()),
        ]);

        let mut e1 = make_entries();
        generator.compute_page_rank(&mut e1, &sym_map, None);
        let sum1: f64 = e1.iter().filter_map(|e| e.page_rank).sum();
        assert!((sum1 - 1.0).abs() < 1e-4, "sum1={sum1}");

        let mut e2 = make_entries();
        generator.compute_page_rank(&mut e2, &sym_map, Some(&["src/c.ts".to_string()]));
        let sum2: f64 = e2.iter().filter_map(|e| e.page_rank).sum();
        assert!((sum2 - 1.0).abs() < 1e-4, "sum2={sum2}");

        let mut e3 = make_entries();
        generator.compute_page_rank(&mut e3, &sym_map, Some(&["src/nonexistent.ts".to_string()]));
        let sum3: f64 = e3.iter().filter_map(|e| e.page_rank).sum();
        assert!((sum3 - 1.0).abs() < 1e-4, "sum3={sum3}");
    }
}

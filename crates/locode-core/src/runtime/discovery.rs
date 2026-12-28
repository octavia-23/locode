//! Read-only local GGUF model discovery with deduplication and Ollama hints.
//!
//! Faithful port of `desktop/discovery.ts`. Catalog matching and hardware fit
//! evaluation are dependency-injected via [`DiscoveryHooks`] so this module
//! stays decoupled from `runtime::catalog` and `runtime::recommendations` until
//! wired together by callers.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::config::home_dir;
use crate::runtime::catalog::StreamingSha256;
use crate::runtime::gguf::{
    has_gguf_extension, inspect_gguf, is_mmproj_file, normalize_compare_path,
    parse_split_file_name, GgufArchitectureInfo, GgufInspectOptions,
};

const SAMPLE_BYTES: u64 = 64 * 1024;
const DEFAULT_MAX_DEPTH: usize = 6;
const DEFAULT_MAX_SCANNED_ENTRIES: usize = 10_000;
const DEFAULT_MAX_FILES: usize = 200;
const DEFAULT_MAX_OLLAMA_HINTS: usize = 50;

static NGRAM_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[-_.]e?ngram[-_.]").expect("static regex"));

/// Origin directory class for a discovered local model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LocalModelSource {
    Locode,
    Ollama,
    Lmstudio,
    Huggingface,
    Custom,
}

/// Hardware fit classification matching `QuantFit` in `desktop/catalog.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantFit {
    Gpu,
    Tight,
    Ram,
    Heavy,
}

/// Optional match against the curated model catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogMatch {
    pub model_id: String,
    pub model_name: String,
    pub quant_id: String,
}

/// Metadata for a discovered local GGUF model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredModel {
    pub path: String,
    pub file_name: String,
    pub source: LocalModelSource,
    pub file_size: u64,
    pub total_size: u64,
    pub is_split: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split_count: Option<u32>,
    pub missing_shards: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_count: Option<u64>,
    pub fingerprint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_duplicate_of: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub catalog_match: Option<CatalogMatch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit: Option<QuantFit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_context: Option<u64>,
}

/// Hint discovered under `~/.ollama/models/manifests/registry.ollama.ai/library`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OllamaModelHint {
    pub name: String,
    pub tag: String,
    pub manifest_path: String,
}

/// Entry skipped during discovery with a human-readable reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkippedModelEntry {
    pub path: String,
    pub reason: String,
}

/// Group of duplicate GGUF files sharing `(total_size, fingerprint)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DuplicateModelGroup {
    pub fingerprint: String,
    pub total_size: u64,
    pub paths: Vec<String>,
}

/// Hardware summary used for fit evaluation during discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveryHardware {
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_unified_memory: Option<bool>,
}

/// Full result returned by [`discover_local_models`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveryResult {
    pub models: Vec<DiscoveredModel>,
    pub duplicates: Vec<DuplicateModelGroup>,
    pub ollama_hints: Vec<OllamaModelHint>,
    pub skipped: Vec<SkippedModelEntry>,
    pub scanned_dirs: Vec<String>,
    pub truncated: bool,
}

/// Root directory paired with its [`LocalModelSource`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchRoot {
    pub dir: PathBuf,
    pub source: LocalModelSource,
}

/// Options controlling [`discover_local_models`].
#[derive(Debug, Clone)]
pub struct DiscoveryScanOptions {
    pub custom_dirs: Vec<PathBuf>,
    pub include_default_dirs: bool,
    pub locode_models_dir: Option<PathBuf>,
    pub max_depth: usize,
    pub max_scanned_entries: usize,
    pub max_files: usize,
    pub compute_full_hash: bool,
    pub hardware: Option<DiscoveryHardware>,
}

impl Default for DiscoveryScanOptions {
    fn default() -> Self {
        Self {
            custom_dirs: Vec::new(),
            include_default_dirs: true,
            locode_models_dir: None,
            max_depth: DEFAULT_MAX_DEPTH,
            max_scanned_entries: DEFAULT_MAX_SCANNED_ENTRIES,
            max_files: DEFAULT_MAX_FILES,
            compute_full_hash: false,
            hardware: None,
        }
    }
}

/// Callback matching a discovered filename and total size against a model catalog.
pub type CatalogMatcherFn<'a> = dyn Fn(&str, u64) -> Option<CatalogMatch> + 'a;

/// Callback evaluating hardware fit and recommended context for a discovered model.
pub type FitEvaluatorFn<'a> =
    dyn Fn(u64, &DiscoveryHardware, &GgufArchitectureInfo) -> Option<(QuantFit, u64)> + 'a;

/// Optional dependency-injection hooks for catalog matching and fit evaluation.
#[derive(Default)]
pub struct DiscoveryHooks<'a> {
    pub catalog_matcher: Option<&'a CatalogMatcherFn<'a>>,
    pub fit_evaluator: Option<&'a FitEvaluatorFn<'a>>,
}

/// Returns the default model search roots across Locode, LM Studio, and Hugging Face cache.
pub fn default_model_search_dirs(home: &Path, locode_models_dir: Option<&Path>) -> Vec<SearchRoot> {
    let mut roots = Vec::new();
    if let Some(locode_dir) = locode_models_dir {
        roots.push(SearchRoot {
            dir: locode_dir.to_path_buf(),
            source: LocalModelSource::Locode,
        });
    }
    roots.push(SearchRoot {
        dir: home.join(".lmstudio").join("models"),
        source: LocalModelSource::Lmstudio,
    });
    roots.push(SearchRoot {
        dir: home.join(".cache").join("huggingface").join("hub"),
        source: LocalModelSource::Huggingface,
    });
    roots
}

/// Computes a fast sampled (or full) SHA-256 fingerprint truncated to 32 hex chars.
pub fn fast_file_fingerprint(
    file_path: &Path,
    file_size: u64,
    full_hash: bool,
) -> io::Result<String> {
    let mut file = File::open(file_path)?;
    let mut hasher = StreamingSha256::new();
    hasher.update(file_size.to_string().as_bytes());

    if full_hash || file_size <= SAMPLE_BYTES * 3 {
        let mut chunk = vec![0_u8; SAMPLE_BYTES.min(file_size.max(1)) as usize];
        let mut pos = 0_u64;
        while pos < file_size {
            let want = (chunk.len() as u64).min(file_size - pos) as usize;
            let n = file.read(&mut chunk[..want])?;
            if n == 0 {
                break;
            }
            hasher.update(&chunk[..n]);
            pos += n as u64;
        }
    } else {
        let mut buf = vec![0_u8; SAMPLE_BYTES as usize];
        let offsets = [
            0_u64,
            (file_size - SAMPLE_BYTES) / 2,
            file_size.saturating_sub(SAMPLE_BYTES),
        ];
        for offset in offsets {
            file.seek(SeekFrom::Start(offset))?;
            let n = file.read(&mut buf)?;
            if n > 0 {
                hasher.update(&buf[..n]);
            }
        }
    }

    let hex = hasher.finish_hex();
    Ok(hex[..32].to_string())
}

/// Scans `~/.ollama/models/manifests/registry.ollama.ai/library` for model hints.
pub fn scan_ollama_manifest_hints(home: &Path, max_hints: usize) -> Vec<OllamaModelHint> {
    let base = home
        .join(".ollama")
        .join("models")
        .join("manifests")
        .join("registry.ollama.ai")
        .join("library");
    let mut hints = Vec::new();
    let Ok(libs) = fs::read_dir(&base) else {
        return hints;
    };

    for lib in libs.flatten() {
        let Ok(ft) = lib.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let Some(lib_name) = lib.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let lib_dir = base.join(&lib_name);
        let Ok(tags) = fs::read_dir(&lib_dir) else {
            continue;
        };
        for tag in tags.flatten() {
            let Ok(tag_ft) = tag.file_type() else {
                continue;
            };
            if !tag_ft.is_file() {
                continue;
            }
            let Some(tag_name) = tag.file_name().to_str().map(str::to_string) else {
                continue;
            };
            hints.push(OllamaModelHint {
                name: lib_name.clone(),
                manifest_path: lib_dir.join(&tag_name).to_string_lossy().into_owned(),
                tag: tag_name,
            });
            if hints.len() >= max_hints {
                return hints;
            }
        }
    }

    hints
}

struct WalkState<'a> {
    options: &'a DiscoveryScanOptions,
    hooks: &'a DiscoveryHooks<'a>,
    visited_real_dirs: HashSet<String>,
    seen_real_files: HashSet<String>,
    models: Vec<DiscoveredModel>,
    skipped: Vec<SkippedModelEntry>,
    scanned_dirs: Vec<String>,
    scanned_entries: usize,
    truncated: bool,
}

impl WalkState<'_> {
    fn walk(&mut self, dir: &Path, source: LocalModelSource, depth: usize) {
        if depth > self.options.max_depth || self.truncated {
            return;
        }
        let Ok(meta) = fs::metadata(dir) else {
            return;
        };
        if !meta.is_dir() {
            return;
        }
        let Ok(real) = fs::canonicalize(dir) else {
            return;
        };
        let real_key = normalize_compare_path(&real);
        if !self.visited_real_dirs.insert(real_key) {
            return;
        }
        self.scanned_dirs.push(dir.to_string_lossy().into_owned());

        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };

        for entry in entries.flatten() {
            if self.truncated {
                return;
            }
            self.scanned_entries += 1;
            if self.scanned_entries > self.options.max_scanned_entries
                || self.models.len() >= self.options.max_files
            {
                self.truncated = true;
                return;
            }

            let file_name_os = entry.file_name();
            let Some(file_name) = file_name_os.to_str() else {
                continue;
            };
            let full = dir.join(file_name);

            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if file_name == "node_modules" || file_name == ".git" {
                    continue;
                }
                self.walk(&full, source, depth + 1);
                continue;
            }
            if ft.is_symlink() {
                let Ok(target_meta) = fs::metadata(&full) else {
                    continue;
                };
                if target_meta.is_dir() {
                    self.walk(&full, source, depth + 1);
                    continue;
                }
                if !target_meta.is_file() {
                    continue;
                }
            } else if !ft.is_file() {
                continue;
            }

            if !has_gguf_extension(&full) {
                continue;
            }
            let full_str = full.to_string_lossy().into_owned();
            if is_mmproj_file(&full) {
                self.skipped.push(SkippedModelEntry {
                    path: full_str,
                    reason: "Vision projector (mmproj)".to_string(),
                });
                continue;
            }
            if NGRAM_NAME_RE.is_match(file_name) {
                self.skipped.push(SkippedModelEntry {
                    path: full_str,
                    reason: "Auxiliary n-gram embedding table".to_string(),
                });
                continue;
            }
            if let Some(split_name) = parse_split_file_name(&full) {
                if split_name.index > 1 {
                    self.skipped.push(SkippedModelEntry {
                        path: full_str,
                        reason: format!(
                            "Secondary split shard ({}/{})",
                            split_name.index, split_name.count
                        ),
                    });
                    continue;
                }
            }

            let real_file = fs::canonicalize(&full).unwrap_or_else(|_| full.clone());
            let real_file_key = normalize_compare_path(&real_file);
            if !self.seen_real_files.insert(real_file_key) {
                continue;
            }

            match inspect_gguf(&full, GgufInspectOptions::default()) {
                Ok(gguf) => {
                    if gguf.arch.is_mmproj {
                        self.skipped.push(SkippedModelEntry {
                            path: full_str,
                            reason: "Vision projector metadata (clip)".to_string(),
                        });
                        continue;
                    }
                    let total_size = gguf
                        .split
                        .as_ref()
                        .map(|s| s.total_shard_size)
                        .unwrap_or(gguf.file_size);
                    let fingerprint = match fast_file_fingerprint(
                        &full,
                        gguf.file_size,
                        self.options.compute_full_hash,
                    ) {
                        Ok(fp) => fp,
                        Err(err) => {
                            self.skipped.push(SkippedModelEntry {
                                path: full_str,
                                reason: err.to_string(),
                            });
                            continue;
                        }
                    };
                    let catalog_match = self
                        .hooks
                        .catalog_matcher
                        .and_then(|f| f(file_name, total_size));
                    let fit_eval = self
                        .options
                        .hardware
                        .as_ref()
                        .zip(self.hooks.fit_evaluator)
                        .and_then(|(hw, eval)| eval(total_size, hw, &gguf.arch));

                    self.models.push(DiscoveredModel {
                        path: full_str,
                        file_name: file_name.to_string(),
                        source,
                        file_size: gguf.file_size,
                        total_size,
                        is_split: gguf.split.as_ref().is_some_and(|s| s.count > 1),
                        split_count: gguf.split.as_ref().map(|s| s.count),
                        missing_shards: gguf
                            .split
                            .as_ref()
                            .map(|s| s.missing_shards.clone())
                            .unwrap_or_default(),
                        architecture: gguf.arch.architecture,
                        name: gguf.arch.name,
                        block_count: gguf.arch.block_count,
                        context_length: gguf.arch.context_length,
                        expert_count: gguf.arch.expert_count,
                        fingerprint,
                        is_duplicate_of: None,
                        catalog_match,
                        fit: fit_eval.map(|(fit, _)| fit),
                        recommended_context: Some(fit_eval.map(|(_, ctx)| ctx).unwrap_or(8192)),
                    });
                }
                Err(err) => {
                    self.skipped.push(SkippedModelEntry {
                        path: full_str,
                        reason: err.to_string(),
                    });
                }
            }
        }
    }
}

/// Scans configured local model directories read-only and deduplicates identical GGUFs.
pub fn discover_local_models(
    options: &DiscoveryScanOptions,
    hooks: &DiscoveryHooks<'_>,
) -> DiscoveryResult {
    let mut roots = Vec::new();
    let mut seen_root_paths = HashSet::new();

    let mut add_root = |dir: PathBuf, source: LocalModelSource| {
        let key = dir.to_string_lossy().to_ascii_lowercase();
        if key.is_empty() || !seen_root_paths.insert(key) {
            return;
        }
        roots.push(SearchRoot { dir, source });
    };

    let home = home_dir();
    if options.include_default_dirs {
        if let Some(ref home_path) = home {
            for r in default_model_search_dirs(home_path, options.locode_models_dir.as_deref()) {
                add_root(r.dir, r.source);
            }
        }
    }
    for dir in &options.custom_dirs {
        add_root(dir.clone(), LocalModelSource::Custom);
    }

    let mut state = WalkState {
        options,
        hooks,
        visited_real_dirs: HashSet::new(),
        seen_real_files: HashSet::new(),
        models: Vec::new(),
        skipped: Vec::new(),
        scanned_dirs: Vec::new(),
        scanned_entries: 0,
        truncated: false,
    };

    for root in &roots {
        state.walk(&root.dir, root.source, 0);
    }

    // Deduplicate by (total_size, fingerprint), preserving discovery order.
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut group_order: Vec<String> = Vec::new();
    for (idx, model) in state.models.iter().enumerate() {
        let key = format!("{}:{}", model.total_size, model.fingerprint);
        let entry = groups.entry(key.clone()).or_insert_with(|| {
            group_order.push(key);
            Vec::new()
        });
        entry.push(idx);
    }

    let mut duplicates = Vec::new();
    for key in group_order {
        if let Some(indices) = groups.get(&key) {
            if indices.len() > 1 {
                let primary_path = state.models[indices[0]].path.clone();
                let fingerprint = state.models[indices[0]].fingerprint.clone();
                let total_size = state.models[indices[0]].total_size;
                let mut paths = Vec::with_capacity(indices.len());
                paths.push(primary_path.clone());
                for &dup_idx in &indices[1..] {
                    state.models[dup_idx].is_duplicate_of = Some(primary_path.clone());
                    paths.push(state.models[dup_idx].path.clone());
                }
                duplicates.push(DuplicateModelGroup {
                    fingerprint,
                    total_size,
                    paths,
                });
            }
        }
    }

    let ollama_hints = if options.include_default_dirs {
        home.as_deref()
            .map(|h| scan_ollama_manifest_hints(h, DEFAULT_MAX_OLLAMA_HINTS))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    DiscoveryResult {
        models: state.models,
        duplicates,
        ollama_hints,
        skipped: state.skipped,
        scanned_dirs: state.scanned_dirs,
        truncated: state.truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_gguf(entries: &[(&str, Option<&str>, u32)], pad_bytes: usize) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&32_u64.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for &(k, s, u) in entries {
            gguf_str(&mut out, k);
            if let Some(val) = s {
                out.extend_from_slice(&8_u32.to_le_bytes());
                gguf_str(&mut out, val);
            } else {
                out.extend_from_slice(&4_u32.to_le_bytes());
                out.extend_from_slice(&u.to_le_bytes());
            }
        }
        out.resize(out.len() + pad_bytes, 0x42);
        out
    }

    #[test]
    fn discovers_models_skips_aux_files_detects_duplicates_and_respects_depth() {
        let root = TempDir::new("locode-discovery");
        let dir_a = root.0.join("dirA");
        let dir_b = root.0.join("dirB").join("nested");
        fs::create_dir_all(&dir_a).expect("mkdir a");
        fs::create_dir_all(&dir_b).expect("mkdir b");

        let model_bytes = build_gguf(
            &[
                ("general.architecture", Some("qwen3"), 0),
                ("general.name", Some("Qwen3 Test 4B"), 0),
                ("qwen3.block_count", None, 32),
                ("qwen3.context_length", None, 32_768),
            ],
            64,
        );
        let model_a = dir_a.join("Qwen3-Test-4B-Q4_K_M.gguf");
        let model_a_dup = dir_b.join("copy-of-qwen3.gguf");
        fs::write(&model_a, &model_bytes).expect("write a");
        fs::write(&model_a_dup, &model_bytes).expect("write dup");

        // Skipped entries
        fs::write(dir_a.join("mmproj-Qwen3-f16.gguf"), build_gguf(&[], 64)).expect("write");
        fs::write(
            dir_a.join("projector-unnamed.gguf"),
            build_gguf(&[("general.architecture", Some("clip"), 0)], 64),
        )
        .expect("write");
        fs::write(
            dir_a.join("Qwen4-35B-A3B-ngram-Q8_0.gguf"),
            build_gguf(&[], 64),
        )
        .expect("write");
        fs::write(dir_a.join("broken.gguf"), b"not-a-gguf-file-at-all").expect("write");
        fs::write(dir_a.join("README.md"), b"# hello").expect("write");
        fs::write(
            dir_a.join("Big-00001-of-00002.gguf"),
            build_gguf(&[("general.architecture", Some("llama"), 0)], 128),
        )
        .expect("write");
        fs::write(dir_a.join("Big-00002-of-00002.gguf"), build_gguf(&[], 256)).expect("write");

        let opts = DiscoveryScanOptions {
            include_default_dirs: false,
            custom_dirs: vec![dir_a.clone(), root.0.join("dirB")],
            max_depth: 5,
            hardware: Some(DiscoveryHardware {
                total_ram_mb: 16_384,
                available_ram_mb: 11_000,
                total_vram_mb: 6144,
                free_vram_mb: 5500,
                is_unified_memory: None,
            }),
            ..Default::default()
        };
        let res = discover_local_models(&opts, &DiscoveryHooks::default());

        assert_eq!(res.models.len(), 3);
        assert_eq!(res.duplicates.len(), 1);
        assert_eq!(res.duplicates[0].paths.len(), 2);
        let model_a_str = model_a.to_string_lossy().into_owned();
        assert!(res
            .models
            .iter()
            .any(|m| m.is_duplicate_of.as_deref() == Some(model_a_str.as_str())));

        let big = res
            .models
            .iter()
            .find(|m| m.file_name == "Big-00001-of-00002.gguf")
            .expect("split primary found");
        assert!(big.is_split);
        assert_eq!(big.split_count, Some(2));
        assert!(big.missing_shards.is_empty());
        assert!(big.total_size > big.file_size);

        assert!(res.skipped.iter().any(|s| s.reason.contains("mmproj")));
        assert!(res.skipped.iter().any(|s| s.reason.contains("clip")));
        assert!(res.skipped.iter().any(|s| s.reason.contains("n-gram")));
        assert!(res
            .skipped
            .iter()
            .any(|s| s.reason.contains("Secondary split shard")));
        assert!(res.skipped.iter().any(|s| s.path.ends_with("broken.gguf")));

        // Fast vs full fingerprint matches for small files.
        let fp_fast =
            fast_file_fingerprint(&model_a, model_bytes.len() as u64, false).expect("fp1");
        let fp_full =
            fast_file_fingerprint(&model_a_dup, model_bytes.len() as u64, true).expect("fp2");
        assert_eq!(fp_fast, fp_full);
        assert_eq!(fp_fast.len(), 32);

        // Depth limit stops nested discovery.
        let shallow = discover_local_models(
            &DiscoveryScanOptions {
                include_default_dirs: false,
                custom_dirs: vec![root.0.join("dirB")],
                max_depth: 0,
                ..Default::default()
            },
            &DiscoveryHooks::default(),
        );
        assert!(shallow.models.is_empty());
    }

    #[test]
    fn scans_ollama_hints_and_default_search_dirs() {
        let home = TempDir::new("locode-home");
        let manifest_dir = home
            .0
            .join(".ollama")
            .join("models")
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("qwen3");
        fs::create_dir_all(&manifest_dir).expect("mkdir");
        fs::write(manifest_dir.join("4b"), b"{}").expect("write");

        let roots = default_model_search_dirs(&home.0, Some(Path::new("/locode/models")));
        assert_eq!(roots.len(), 3);
        assert_eq!(roots[0].source, LocalModelSource::Locode);
        assert_eq!(roots[1].source, LocalModelSource::Lmstudio);
        assert_eq!(roots[2].source, LocalModelSource::Huggingface);

        let hints = scan_ollama_manifest_hints(&home.0, 50);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].name, "qwen3");
        assert_eq!(hints[0].tag, "4b");
    }

    #[test]
    fn sha256_matches_standard_test_vector() {
        assert_eq!(
            crate::util::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut h = StreamingSha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finish_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn engram_ple_table_filename_is_skipped() {
        assert!(NGRAM_NAME_RE.is_match("Qwen4-35B-A3B-engram-Q8_0.gguf"));
        assert!(NGRAM_NAME_RE.is_match("model-ngram-q8_0.gguf"));
        assert!(!NGRAM_NAME_RE.is_match("Qwen4-35B-A3B-IQ3_XXS.gguf"));
    }
}

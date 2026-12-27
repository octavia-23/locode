//! Standalone `--ple` Engram table discovery and CLI flag helpers.
//!
//! Faithful port of `desktop/ple.ts`. Rejects symlinks, directory escapes,
//! temporary/partial downloads, and corrupt non-GGUF headers.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::runtime::gguf::{normalize_compare_path, validate_gguf_header};

static STANDALONE_PLE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(.+)-engram-(.+)\.gguf$").expect("static regex"));
static SPLIT_SHARD_SUFFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)-\d{2,}-of-\d{2,}$").expect("static regex"));
static QUANT_SUFFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)[-_.](?:UD[-_])?(?:IQ[1-4]_(?:XXS|XS|S|M|L|NL)|Q[2-8]_(?:0|1|K(?:_(?:S|M|L|XL|XXL))?)|B?F(?:16|32)|F8_E(?:4M3|5M2)|MXFP[48]|NVFP4)$",
    )
    .expect("static regex")
});
static TEMP_OR_PART_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|\.)(?:part|tmp|temp|partial|download|incomplete|crdownload)(?:$|\.)")
        .expect("static regex")
});
static PLE_HELP_FLAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)(?:^|[\s,\[|(])--ple(?:[\s,\]|)=]|$)").expect("static regex")
});

/// Discovered standalone PLE Engram table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PleTableMatch {
    pub path: String,
    pub size_bytes: u64,
}

struct CandidateMatch {
    path: String,
    size_bytes: u64,
    match_rank: u8,    // 0 = exact stem, 1 = quant-stripped stem
    location_rank: u8, // 0 = sibling dir, 1 = engram/ subdir
    name: String,
}

struct ModelStems {
    exact_stem: String,
    base_stem: String,
}

fn is_safe_entry_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('\0')
        && !name.contains('/')
        && !name.contains('\\')
}

fn is_temp_or_partial_name(name: &str) -> bool {
    name.starts_with('.') || TEMP_OR_PART_RE.is_match(name)
}

fn parse_standalone_ple_prefix(filename: &str) -> Option<String> {
    if !is_safe_entry_name(filename) || is_temp_or_partial_name(filename) {
        return None;
    }
    let caps = STANDALONE_PLE_RE.captures(filename)?;
    let prefix = caps.get(1)?.as_str().trim();
    let rest = caps.get(2)?.as_str().trim();
    if prefix.is_empty() || rest.is_empty() || prefix.starts_with('-') {
        return None;
    }
    Some(prefix.to_string())
}

fn normalize_model_stems(filename: &str) -> Option<ModelStems> {
    if !filename.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    let without_ext = &filename[..filename.len() - 5];
    let without_split = SPLIT_SHARD_SUFFIX_RE.replace(without_ext, "");
    let exact_stem = without_split.to_ascii_lowercase();
    if exact_stem.is_empty() {
        return None;
    }
    let stripped = QUANT_SUFFIX_RE.replace(&exact_stem, "").into_owned();
    let base_stem = if stripped.is_empty() {
        exact_stem.clone()
    } else {
        stripped
    };
    Some(ModelStems {
        exact_stem,
        base_stem,
    })
}

fn is_inside_dir(parent_real: &Path, child_real: &Path) -> bool {
    let parent_norm = normalize_compare_path(parent_real);
    let child_norm = normalize_compare_path(child_real);
    let parent_p = Path::new(&parent_norm);
    let child_p = Path::new(&child_norm);
    let Ok(rel) = child_p.strip_prefix(parent_p) else {
        return false;
    };
    if rel.as_os_str().is_empty() {
        return false;
    }
    rel.components().all(|c| matches!(c, Component::Normal(_)))
}

fn is_same_path(a: &Path, b: &Path) -> bool {
    normalize_compare_path(a) == normalize_compare_path(b)
}

fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(stripped) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        path.to_path_buf()
    }
}

fn scan_directory(
    search_dir: &Path,
    real_model_dir: &Path,
    real_model_path: Option<&Path>,
    stems: &ModelStems,
    location_rank: u8,
) -> Vec<CandidateMatch> {
    let Ok(entries) = fs::read_dir(search_dir) else {
        return Vec::new();
    };

    let mut matches = Vec::new();
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some(prefix) = parse_standalone_ple_prefix(&name) else {
            continue;
        };
        let prefix_lower = prefix.to_ascii_lowercase();
        let match_rank = if prefix_lower == stems.exact_stem {
            0
        } else if prefix_lower == stems.base_stem {
            1
        } else {
            continue;
        };

        let candidate_path = search_dir.join(&name);
        let Ok(entry_meta) = fs::symlink_metadata(&candidate_path) else {
            continue;
        };
        if entry_meta.file_type().is_symlink() || !entry_meta.is_file() || entry_meta.len() == 0 {
            continue;
        }

        let Ok(candidate_real) = fs::canonicalize(&candidate_path) else {
            continue;
        };
        if !is_inside_dir(real_model_dir, &candidate_real) {
            continue;
        }
        if let Some(model_real) = real_model_path {
            if is_same_path(model_real, &candidate_real) {
                continue;
            }
        }

        if validate_gguf_header(&candidate_real, false).is_err() {
            continue;
        }

        matches.push(CandidateMatch {
            path: strip_verbatim_prefix(&candidate_path)
                .to_string_lossy()
                .into_owned(),
            size_bytes: entry_meta.len(),
            match_rank,
            location_rank,
            name,
        });
    }

    matches
}

/// Searches next to `model_path` and inside a direct non-symlink `engram/`
/// subdirectory for a matching standalone `*-engram-*.gguf` PLE table.
pub fn find_standalone_ple_table(model_path: &str) -> Option<PleTableMatch> {
    if model_path.trim().is_empty() || model_path.contains('\0') {
        return None;
    }
    let path = Path::new(model_path);
    let model_name = path.file_name()?.to_str()?;
    let stems = normalize_model_stems(model_name)?;

    let model_dir = path.parent()?;
    let model_dir = if model_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        model_dir
    };
    let resolved_dir = if model_dir.is_absolute() {
        model_dir.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(model_dir)
    };
    let real_model_dir = fs::canonicalize(&resolved_dir).ok()?;
    let real_model_path = fs::canonicalize(path).ok();

    let mut candidates = scan_directory(
        &resolved_dir,
        &real_model_dir,
        real_model_path.as_deref(),
        &stems,
        0,
    );

    let engram_dir = resolved_dir.join("engram");
    if let Ok(engram_meta) = fs::symlink_metadata(&engram_dir) {
        if !engram_meta.file_type().is_symlink() && engram_meta.is_dir() {
            if let Ok(engram_real) = fs::canonicalize(&engram_dir) {
                if is_inside_dir(&real_model_dir, &engram_real)
                    && is_same_path(&real_model_dir.join("engram"), &engram_real)
                {
                    candidates.extend(scan_directory(
                        &engram_dir,
                        &real_model_dir,
                        real_model_path.as_deref(),
                        &stems,
                        1,
                    ));
                }
            }
        }
    }

    candidates.sort_by(|a, b| {
        a.match_rank
            .cmp(&b.match_rank)
            .then_with(|| a.location_rank.cmp(&b.location_rank))
            .then_with(|| a.name.cmp(&b.name))
    });

    candidates.into_iter().next().map(|best| PleTableMatch {
        path: best.path,
        size_bytes: best.size_bytes,
    })
}

/// Checks whether `llama-server --help` output advertises the exact `--ple` flag.
pub fn supports_ple_flag(help_text: &str) -> bool {
    !help_text.is_empty() && PLE_HELP_FLAG_RE.is_match(help_text)
}

/// Returns true if the caller already passed `--ple` or `--ple=...` before `--`.
pub fn has_explicit_ple_flag<S: AsRef<str>>(extra_args: Option<&[S]>) -> bool {
    let Some(args) = extra_args else {
        return false;
    };
    for raw in args {
        let arg = raw.as_ref();
        if arg == "--" {
            break;
        }
        if arg == "--ple" || arg.starts_with("--ple=") {
            return true;
        }
    }
    false
}

/// Emits `["--ple", ple_path]` only when supported, non-empty/safe, and not already set.
pub fn build_ple_args<S: AsRef<str>>(
    ple_path: Option<&str>,
    extra_args: Option<&[S]>,
    supported: bool,
) -> Vec<String> {
    if !supported {
        return Vec::new();
    }
    let Some(ple) = ple_path else {
        return Vec::new();
    };
    let trimmed = ple.trim();
    if trimmed.is_empty() || ple.contains('\0') || trimmed.starts_with('-') {
        return Vec::new();
    }
    if has_explicit_ple_flag(extra_args) {
        return Vec::new();
    }
    vec!["--ple".to_string(), ple.to_string()]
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

    fn make_gguf(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn finds_exact_engram_infix_quant_stripped_split_and_subdir_matches() {
        let dir = TempDir::new("locode-ple");

        // Exact sibling match
        let model = dir.0.join("Spark-4B-Q4_K_M.gguf");
        let table = dir.0.join("Spark-4B-Q4_K_M-engram-Q8_0.gguf");
        let table_bytes = make_gguf(b"table-bytes");
        fs::write(&model, make_gguf(b"model")).expect("write model");
        fs::write(&table, &table_bytes).expect("write table");
        let found = find_standalone_ple_table(&model.to_string_lossy()).expect("found exact");
        assert_eq!(Path::new(&found.path), table.as_path());
        assert_eq!(found.size_bytes, table_bytes.len() as u64);

        // Model name containing -Engram-
        let eng_model = dir.0.join("Llama-Engram-8B-Q4_K_M.gguf");
        let eng_table = dir.0.join("Llama-Engram-8B-engram-Q8_0.gguf");
        fs::write(&eng_model, make_gguf(b"model")).expect("write");
        fs::write(&eng_table, make_gguf(b"engram-table")).expect("write");
        assert_eq!(
            find_standalone_ple_table(&eng_model.to_string_lossy()).map(|m| PathBuf::from(m.path)),
            Some(eng_table)
        );

        // Quant-stripped stem vs exact preference
        let q_model = dir.0.join("Qwen4-30B-A3B-UD-Q4_K_XL.gguf");
        let q_shared = dir.0.join("Qwen4-30B-A3B-engram-IQ4_XS.gguf");
        let q_exact = dir.0.join("Qwen4-30B-A3B-UD-Q4_K_XL-engram-Q8_0.gguf");
        fs::write(&q_model, make_gguf(b"m")).expect("write");
        fs::write(&q_shared, make_gguf(b"shared")).expect("write");
        assert_eq!(
            find_standalone_ple_table(&q_model.to_string_lossy()).map(|m| PathBuf::from(m.path)),
            Some(q_shared)
        );
        fs::write(&q_exact, make_gguf(b"exact")).expect("write");
        assert_eq!(
            find_standalone_ple_table(&q_model.to_string_lossy()).map(|m| PathBuf::from(m.path)),
            Some(q_exact)
        );

        // Split-shard suffix stripped
        let split_model = dir.0.join("Split-30B-A3B-Q4_K_M-00001-of-00002.gguf");
        let split_table = dir.0.join("Split-30B-A3B-engram-Q4_0.gguf");
        fs::write(&split_model, make_gguf(b"s1")).expect("write");
        fs::write(&split_table, make_gguf(b"et")).expect("write");
        assert_eq!(
            find_standalone_ple_table(&split_model.to_string_lossy())
                .map(|m| PathBuf::from(m.path)),
            Some(split_table)
        );

        // engram/ subdir and sibling preference
        let engram_dir = dir.0.join("engram");
        fs::create_dir_all(&engram_dir).expect("mkdir");
        let g_model = dir.0.join("Gemma4-31B-Q4_K_M.gguf");
        let g_sub = engram_dir.join("Gemma4-31B-engram-Q8_0.gguf");
        let g_sib = dir.0.join("Gemma4-31B-engram-Q8_0.gguf");
        fs::write(&g_model, make_gguf(b"m")).expect("write");
        fs::write(&g_sub, make_gguf(b"sub")).expect("write");
        assert_eq!(
            find_standalone_ple_table(&g_model.to_string_lossy()).map(|m| PathBuf::from(m.path)),
            Some(g_sub)
        );
        fs::write(&g_sib, make_gguf(b"sib")).expect("write");
        assert_eq!(
            find_standalone_ple_table(&g_model.to_string_lossy()).map(|m| PathBuf::from(m.path)),
            Some(g_sib)
        );
    }

    #[test]
    fn ignores_mismatches_temp_corrupt_and_unsafe_inputs() {
        let dir = TempDir::new("locode-ple-ignore");
        let model = dir.0.join("Qwen-7B-Q4_K_M.gguf");
        fs::write(&model, make_gguf(b"model")).expect("write");
        fs::create_dir_all(dir.0.join("engram")).expect("mkdir");

        for name in [
            "Other-7B-engram-Q8_0.gguf",
            "Qwen-70B-engram-Q8_0.gguf",
            "Qwen-7B-Instruct-engram-Q8_0.gguf",
            "Qwen-7B-Q8_0-engram-f16.gguf",
            "Qwen-7B-engram-Q8_0.gguf.part",
            "Qwen-7B-engram-Q8_0.gguf.tmp",
            "Qwen-7B-engram-Q8_0.part.gguf",
            ".Qwen-7B-engram-Q8_0.gguf",
        ] {
            fs::write(dir.0.join(name), make_gguf(b"x")).expect("write");
        }
        fs::write(
            dir.0
                .join("engram")
                .join("Qwen-7B-engram-Q8_0.gguf.download"),
            make_gguf(b"dl"),
        )
        .expect("write");
        fs::write(dir.0.join("Qwen-7B-engram-empty.gguf"), b"").expect("write");
        fs::write(
            dir.0.join("Qwen-7B-engram-corrupt.gguf"),
            b"not-a-valid-gguf-header",
        )
        .expect("write");

        assert!(find_standalone_ple_table(&model.to_string_lossy()).is_none());
        assert!(find_standalone_ple_table("").is_none());
        assert!(find_standalone_ple_table("   ").is_none());
        assert!(find_standalone_ple_table("bad\0name.gguf").is_none());
        assert!(find_standalone_ple_table("not-a-model.bin").is_none());

        let engram_file = dir.0.join("Spark-4B-engram-Q8_0.gguf");
        fs::write(&engram_file, make_gguf(b"e")).expect("write");
        assert!(find_standalone_ple_table(&engram_file.to_string_lossy()).is_none());
    }

    #[test]
    fn supports_has_explicit_and_build_ple_args() {
        assert!(supports_ple_flag(
            "  --ple FNAME                  path to PLE table"
        ));
        assert!(supports_ple_flag("  --ple=PATH"));
        assert!(supports_ple_flag("[--ple FILE]"));
        assert!(supports_ple_flag("--ple"));
        assert!(supports_ple_flag("options: -c N, --ple FNAME, -ngl N"));

        assert!(!supports_ple_flag(""));
        assert!(!supports_ple_flag("  --ple-mode MODE"));
        assert!(!supports_ple_flag("  --please-enable"));
        assert!(!supports_ple_flag("  --no-ple"));

        let none: Option<&[&str]> = None;
        assert!(!has_explicit_ple_flag(none));
        assert!(!has_explicit_ple_flag(Some(&["-c", "8192"][..])));
        assert!(!has_explicit_ple_flag(Some(&["--ple-mode", "auto"][..])));
        assert!(!has_explicit_ple_flag(Some(
            &["--", "--ple", "/ignored.gguf"][..]
        )));
        assert!(has_explicit_ple_flag(Some(&["--ple", "/custom.gguf"][..])));
        assert!(has_explicit_ple_flag(Some(&["--ple=/custom.gguf"][..])));

        let ple = "/models/Spark-4B-engram-Q8_0.gguf";
        assert_eq!(build_ple_args(Some(ple), none, true), vec!["--ple", ple]);
        assert_eq!(
            build_ple_args(Some(ple), Some(&["-c", "8192"][..]), true),
            vec!["--ple", ple]
        );
        assert_eq!(
            build_ple_args(Some(ple), Some(&["--", "--ple"][..]), true),
            vec!["--ple", ple]
        );
        assert!(build_ple_args(Some(ple), Some(&["--ple", "/override.gguf"][..]), true).is_empty());
        assert!(build_ple_args(Some(ple), Some(&["--ple=/override.gguf"][..]), true).is_empty());
        assert!(build_ple_args(Some(ple), none, false).is_empty());
        assert!(build_ple_args(None, none, true).is_empty());
        assert!(build_ple_args(Some(""), none, true).is_empty());
        assert!(build_ple_args(Some("   "), none, true).is_empty());
        assert!(build_ple_args(Some("-flag-like.gguf"), none, true).is_empty());
        assert!(build_ple_args(Some("/bad\0path.gguf"), none, true).is_empty());
    }
}

//! Lightweight progressive-disclosure `SKILL.md` loader.
//!
//! Faithful port of `src/agent/skills.ts` with safe path bounds enforcement
//! (canonical root containment so symlink escapes outside a skill root are rejected).

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

const MAX_DESCRIPTION_CHARS: usize = 220;

static FRONTMATTER_FIELD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(name|description)\s*:\s*(.+)$").expect("static regex"));

/// Source scope from which a skill was discovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SkillSource {
    Project,
    Global,
}

/// Lightweight metadata for a discovered `SKILL.md` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredSkill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub source: SkillSource,
}

/// Options controlling skill discovery roots and limits.
#[derive(Debug, Clone)]
pub struct DiscoverSkillsOptions {
    pub home_dir: Option<PathBuf>,
    pub extra_dirs: Vec<PathBuf>,
    pub max_skills: Option<usize>,
    /// When `false`, only project-local `.locode/skills` and `.agents/skills` (plus `extra_dirs`) are scanned.
    pub include_global: bool,
}

impl Default for DiscoverSkillsOptions {
    fn default() -> Self {
        Self {
            home_dir: None,
            extra_dirs: Vec::new(),
            max_skills: None,
            include_global: true,
        }
    }
}

/// Parsed YAML frontmatter subset and markdown body from a `SKILL.md` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSkill {
    pub name: Option<String>,
    pub description: Option<String>,
    pub body: String,
}

/// Errors returned when loading a skill body fails validation or I/O.
#[derive(Debug, thiserror::Error)]
pub enum SkillError {
    #[error("skill path is outside allowed bounds or invalid: {0}")]
    InvalidPath(String),
    #[error("failed to read skill file: {0}")]
    Io(#[from] std::io::Error),
}

fn canonical_compare_string(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    let stripped = s.strip_prefix("//?/").unwrap_or(&s);
    if cfg!(windows) {
        stripped.to_ascii_lowercase()
    } else {
        stripped.to_string()
    }
}

fn is_within_root(root_real: &Path, candidate_real: &Path) -> bool {
    let r = canonical_compare_string(root_real);
    let r_trimmed = r.trim_end_matches('/');
    let c = canonical_compare_string(candidate_real);
    c == r_trimmed
        || c.strip_prefix(r_trimmed)
            .is_some_and(|rest| rest.starts_with('/'))
}

fn default_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

/// Parses lightweight YAML frontmatter (`name`, `description`) and returns the trimmed body.
pub fn parse_frontmatter(raw: &str) -> ParsedSkill {
    let normalized = raw.replace("\r\n", "\n");
    let Some(after_open) = normalized.strip_prefix("---\n") else {
        return ParsedSkill {
            name: None,
            description: None,
            body: normalized.trim().to_string(),
        };
    };
    let Some(end_idx) = after_open.find("\n---\n") else {
        return ParsedSkill {
            name: None,
            description: None,
            body: normalized.trim().to_string(),
        };
    };

    let header = &after_open[..end_idx];
    let body = after_open[end_idx + 5..].trim().to_string();
    let mut name = None;
    let mut description = None;

    for line in header.lines() {
        let Some(caps) = FRONTMATTER_FIELD_RE.captures(line.trim()) else {
            continue;
        };
        let key = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let raw_val = caps.get(2).map(|m| m.as_str().trim()).unwrap_or("");
        let val = strip_matching_quotes(raw_val).trim();
        if val.is_empty() {
            continue;
        }
        match key {
            "name" => name = Some(val.to_string()),
            "description" => description = Some(val.to_string()),
            _ => {}
        }
    }

    ParsedSkill {
        name,
        description,
        body,
    }
}

fn strip_matching_quotes(s: &str) -> &str {
    let bytes = s.as_bytes();
    if bytes.len() >= 2
        && ((bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\''))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Discovers `SKILL.md` entries using progressive disclosure:
/// only lightweight `name` and `description` metadata is returned (full bodies load on demand).
///
/// Project roots take precedence over extra/global roots. Compatible with
/// `.locode/skills`, `.agents/skills`, and `~/.gemini/config/skills` (REA layout).
pub fn discover_skills(cwd: &Path, options: &DiscoverSkillsOptions) -> Vec<DiscoveredSkill> {
    let max_skills = options.max_skills.unwrap_or(32).max(1);
    let mut roots: Vec<(PathBuf, SkillSource)> = vec![
        (cwd.join(".locode").join("skills"), SkillSource::Project),
        (cwd.join(".agents").join("skills"), SkillSource::Project),
    ];
    for extra in &options.extra_dirs {
        roots.push((extra.clone(), SkillSource::Global));
    }
    if options.include_global {
        if let Some(home) = options.home_dir.clone().or_else(default_home_dir) {
            roots.push((home.join(".agents").join("skills"), SkillSource::Global));
            roots.push((
                home.join(".gemini").join("config").join("skills"),
                SkillSource::Global,
            ));
        }
    }

    let mut seen = HashSet::new();
    let mut skills = Vec::new();

    for (root_dir, source) in roots {
        if skills.len() >= max_skills {
            break;
        }
        let Ok(root_real) = fs::canonicalize(&root_dir) else {
            continue;
        };
        let Ok(entries) = fs::read_dir(&root_dir) else {
            continue;
        };

        let mut dir_entries: Vec<_> = entries.filter_map(Result::ok).collect();
        dir_entries.sort_by_key(|e| e.file_name());

        for entry in dir_entries {
            if skills.len() >= max_skills {
                break;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_dir() && !ft.is_symlink() {
                continue;
            }

            let entry_name = entry.file_name().to_string_lossy().to_string();
            let skill_path = root_dir.join(&entry_name).join("SKILL.md");

            // Safe path bound check: canonical target must exist as a file and stay inside root.
            let Ok(skill_real) = fs::canonicalize(&skill_path) else {
                continue;
            };
            if !is_within_root(&root_real, &skill_real) {
                continue;
            }
            let Ok(meta) = fs::metadata(&skill_real) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }

            let Ok(raw) = fs::read_to_string(&skill_real) else {
                continue;
            };
            if raw.is_empty() {
                continue;
            }

            let parsed = parse_frontmatter(&raw);
            let name = parsed.name.unwrap_or(entry_name);
            if !seen.insert(name.clone()) {
                continue;
            }

            let description = parsed
                .description
                .map(|d| truncate_chars(&d, MAX_DESCRIPTION_CHARS))
                .unwrap_or_default();

            skills.push(DiscoveredSkill {
                name,
                description,
                path: skill_path,
                source,
            });
        }
    }

    skills.sort_by(|a, b| a.name.cmp(&b.name));
    skills
}

/// Formats a compact progressive-disclosure index (~20-40 tokens per skill).
pub fn format_skills_index(skills: &[DiscoveredSkill]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let lines: Vec<String> = skills
        .iter()
        .map(|s| {
            if s.description.is_empty() {
                format!("- {}", s.name)
            } else {
                format!("- {}: {}", s.name, s.description)
            }
        })
        .collect();
    format!(
        "\n## Available Skills (load SKILL.md on demand)\n{}\n",
        lines.join("\n")
    )
}

/// Loads the full markdown body of a single discovered skill on demand.
pub fn load_skill_body(skill: &DiscoveredSkill) -> Result<String, SkillError> {
    if skill
        .path
        .file_name()
        .and_then(|n| n.to_str())
        .is_none_or(|n| n != "SKILL.md")
    {
        return Err(SkillError::InvalidPath(
            skill.path.to_string_lossy().to_string(),
        ));
    }
    let raw = fs::read_to_string(&skill.path)?;
    Ok(parse_frontmatter(&raw).body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "locode-skills-test-{label}-{}-{nonce}",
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
    fn discovers_skills_with_project_precedence_and_loads_body_on_demand() {
        let root = TempDir::new("precedence");
        let cwd = root.path().join("proj");
        let home = root.path().join("home");
        let proj_skill = cwd
            .join(".agents")
            .join("skills")
            .join("reverse-engineer-anything");
        let global_dup = home
            .join(".agents")
            .join("skills")
            .join("reverse-engineer-anything");
        let global_other = home
            .join(".gemini")
            .join("config")
            .join("skills")
            .join("unslop");

        fs::create_dir_all(&proj_skill).expect("mkdir proj");
        fs::create_dir_all(&global_dup).expect("mkdir global dup");
        fs::create_dir_all(&global_other).expect("mkdir global other");

        fs::write(
            proj_skill.join("SKILL.md"),
            "---\nname: reverse-engineer-anything\ndescription: \"Project REA override\"\n---\n\n# Project REA\nUse REA CLI.",
        )
        .expect("write proj skill");
        fs::write(
            global_dup.join("SKILL.md"),
            "---\nname: reverse-engineer-anything\ndescription: Global REA\n---\n\n# Global REA",
        )
        .expect("write global dup");
        fs::write(
            global_other.join("SKILL.md"),
            "---\nname: unslop\ndescription: Remove filler prose\n---\n\n# Unslop\nBe direct.",
        )
        .expect("write global other");

        let skills = discover_skills(
            &cwd,
            &DiscoverSkillsOptions {
                home_dir: Some(home),
                extra_dirs: Vec::new(),
                max_skills: None,
                include_global: true,
            },
        );
        assert_eq!(skills.len(), 2);
        assert_eq!(
            skills.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            vec!["reverse-engineer-anything", "unslop"]
        );

        let rea = &skills[0];
        assert_eq!(rea.source, SkillSource::Project);
        assert_eq!(rea.description, "Project REA override");
        assert_eq!(
            load_skill_body(rea).expect("load body"),
            "# Project REA\nUse REA CLI."
        );

        let index = format_skills_index(&skills);
        assert!(index.contains("- reverse-engineer-anything: Project REA override"));
        assert!(index.contains("- unslop: Remove filler prose"));
        assert!(!index.contains("# Project REA"));
    }

    #[test]
    fn handles_crlf_frontmatter_missing_frontmatter_and_max_skills() {
        let root = TempDir::new("crlf");
        let cwd = root.path().join("proj");
        let s1 = cwd.join(".locode").join("skills").join("alpha");
        let s2 = cwd.join(".locode").join("skills").join("beta");
        fs::create_dir_all(&s1).expect("mkdir s1");
        fs::create_dir_all(&s2).expect("mkdir s2");

        let long_desc = "x".repeat(300);
        fs::write(
            s1.join("SKILL.md"),
            format!("---\r\nname: alpha-skill\r\ndescription: '{long_desc}'\r\n---\r\n\r\nBody A"),
        )
        .expect("write s1");
        fs::write(s2.join("SKILL.md"), "# Beta without frontmatter").expect("write s2");

        let limited = discover_skills(
            &cwd,
            &DiscoverSkillsOptions {
                home_dir: Some(root.path().join("empty-home")),
                extra_dirs: Vec::new(),
                max_skills: Some(1),
                include_global: true,
            },
        );
        assert_eq!(limited.len(), 1);
        assert_eq!(limited[0].name, "alpha-skill");
        assert_eq!(
            limited[0].description.chars().count(),
            MAX_DESCRIPTION_CHARS
        );

        let all = discover_skills(
            &cwd,
            &DiscoverSkillsOptions {
                home_dir: Some(root.path().join("empty-home")),
                extra_dirs: Vec::new(),
                max_skills: None,
                include_global: true,
            },
        );
        assert_eq!(all.len(), 2);
        assert_eq!(all[1].name, "beta");
        assert_eq!(all[1].description, "");
        assert_eq!(
            load_skill_body(&all[1]).expect("beta body"),
            "# Beta without frontmatter"
        );
        assert_eq!(format_skills_index(&[]), "");
    }

    #[test]
    fn load_skill_body_rejects_non_skill_md_path() {
        let bogus = DiscoveredSkill {
            name: "bad".to_string(),
            description: String::new(),
            path: PathBuf::from("/etc/passwd"),
            source: SkillSource::Project,
        };
        assert!(matches!(
            load_skill_body(&bogus),
            Err(SkillError::InvalidPath(_))
        ));
    }

    #[test]
    fn blocks_symlink_escape_outside_skill_root() {
        let root = TempDir::new("symlink");
        let cwd = root.path().join("proj");
        let outside = root.path().join("outside");
        let skills_root = cwd.join(".agents").join("skills");
        fs::create_dir_all(&skills_root).expect("mkdir skills");
        fs::create_dir_all(&outside).expect("mkdir outside");
        fs::write(
            outside.join("SKILL.md"),
            "---\nname: escaped\ndescription: should not load\n---\nsecret",
        )
        .expect("write outside");

        let link_path = skills_root.join("escape");
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside, &link_path).is_ok();
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_dir(&outside, &link_path).is_ok();

        if linked {
            let discovered = discover_skills(
                &cwd,
                &DiscoverSkillsOptions {
                    home_dir: Some(root.path().join("empty-home")),
                    extra_dirs: Vec::new(),
                    max_skills: None,
                    include_global: true,
                },
            );
            assert!(
                discovered.is_empty(),
                "symlink escaping skill root must be ignored"
            );
        }
    }

    #[test]
    fn include_global_false_loads_only_project_skills() {
        let root = TempDir::new("no-global");
        let cwd = root.path().join("proj");
        let home = root.path().join("home");
        let proj_skill = cwd.join(".locode").join("skills").join("local-only");
        let global_skill = home.join(".agents").join("skills").join("global-only");
        fs::create_dir_all(&proj_skill).expect("mkdir proj");
        fs::create_dir_all(&global_skill).expect("mkdir global");
        fs::write(
            proj_skill.join("SKILL.md"),
            "---\nname: local-only\ndescription: project skill\n---\nbody",
        )
        .expect("write proj");
        fs::write(
            global_skill.join("SKILL.md"),
            "---\nname: global-only\ndescription: unrelated global skill\n---\nbody",
        )
        .expect("write global");

        let discovered = discover_skills(
            &cwd,
            &DiscoverSkillsOptions {
                home_dir: Some(home),
                extra_dirs: Vec::new(),
                max_skills: None,
                include_global: false,
            },
        );
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].name, "local-only");
    }
}

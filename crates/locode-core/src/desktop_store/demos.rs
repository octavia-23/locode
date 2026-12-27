//! Built-in demo/sample project creation and solution verification.
//!
//! Faithful port of `desktop/demos.ts` (`FP-D07`).

use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

static DEMO_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Errors emitted while creating a demo project.
#[derive(Debug, Error)]
pub enum DemoError {
    #[error("Unknown sample project.")]
    UnknownSample,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Static definition of a built-in demo sample project.
#[derive(Debug, Clone, Copy)]
pub struct DemoSample {
    pub id: &'static str,
    pub name: &'static str,
    pub file: &'static str,
    pub source: &'static str,
    pub extra: Option<&'static str>,
    pub target: &'static str,
    pub replacement: &'static str,
    pub task: &'static str,
}

/// Canonical built-in demo projects matching `desktop/demos.ts`.
pub const DEMO_SAMPLES: &[DemoSample] = &[
    DemoSample {
        id: "cart",
        name: "Pocket Cart",
        file: "cart.js",
        source: "export function total(price, quantity) { return price + quantity; }\n",
        extra: None,
        target: "price + quantity",
        replacement: "price * quantity",
        task: "Fix total in cart.js so three items at $12 cost $36. Multiply price by quantity.",
    },
    DemoSample {
        id: "theme",
        name: "Daybreak",
        file: "theme.css",
        source: ":root {\n  --paper: #fff9ef;\n  --accent: #64748b;\n}\nbody { background: var(--paper); font: 20px system-ui; padding: 10vw; }\nbutton { background: var(--accent); color: white; padding: 1em 2em; border: 0; }\n",
        extra: Some("<!doctype html><meta charset=\"utf-8\"><link rel=\"stylesheet\" href=\"theme.css\"><h1>Daybreak</h1><p>One quiet moment before the day begins.</p><button>Start a timer</button>"),
        target: "#64748b",
        replacement: "#c2410c",
        task: "Change the accent color in theme.css from slate to burnt orange (#c2410c).",
    },
    DemoSample {
        id: "labels",
        name: "Trail Notes",
        file: "labels.py",
        source: "def display_name(name):\n    \"\"\"Remove extra spaces around a trail name.\"\"\"\n    return name\n",
        extra: None,
        target: "return name",
        replacement: "return name.strip()",
        task: "Fix display_name in labels.py to strip leading and trailing whitespace using name.strip().",
    },
];

/// Metadata returned when creating a demo project directory on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DemoProject {
    pub cwd: PathBuf,
    pub file: String,
    pub title: String,
    pub summary: String,
    pub prompt: String,
}

fn find_sample_by_id(id: &str) -> Option<&'static DemoSample> {
    DEMO_SAMPLES.iter().find(|s| s.id == id)
}

fn create_unique_dir(root: &Path, prefix: &str) -> std::io::Result<PathBuf> {
    fs::create_dir_all(root)?;
    let pid = std::process::id();
    for _ in 0..64 {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = DEMO_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let suffix = format!("{:x}{:x}{:x}", pid, nonce & 0xffff_ffff, seq);
        let candidate = root.join(format!("{prefix}-{suffix}"));
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "Unable to allocate unique demo directory.",
    ))
}

fn write_exclusive(path: &Path, content: &str) -> std::io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(content.as_bytes())?;
    file.sync_all()?;
    Ok(())
}

/// Creates a fresh demo workspace inside `<data>/Demos/<name>-<unique>`.
pub fn create_demo(data: &Path, id: &str) -> Result<DemoProject, DemoError> {
    let sample = find_sample_by_id(id).ok_or(DemoError::UnknownSample)?;
    let root = data.join("Demos");
    let cwd = create_unique_dir(&root, sample.name)?;
    write_exclusive(&cwd.join(sample.file), sample.source)?;
    if let Some(extra) = sample.extra {
        write_exclusive(&cwd.join("index.html"), extra)?;
    }

    let prompt = format!(
        "{} Use view_file then edit_file. Replace only \"{}\" with \"{}\". Do not run commands.",
        sample.task, sample.target, sample.replacement
    );

    Ok(DemoProject {
        cwd,
        file: sample.file.to_string(),
        title: sample.name.to_string(),
        summary: sample.task.to_string(),
        prompt,
    })
}

/// Verifies whether `content` matches the expected solution for demo `file`.
///
/// Normalizes CRLF to LF and ignores trailing whitespace at EOF.
pub fn check_demo(file: &str, content: &str) -> bool {
    let Some(sample) = DEMO_SAMPLES.iter().find(|item| item.file == file) else {
        return false;
    };
    let expected = sample.source.replacen(sample.target, sample.replacement, 1);
    content.replace("\r\n", "\n").trim_end() == expected.trim_end()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let seq = DEMO_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "locode-demo-test-{label}-{}-{nonce}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn creates_all_demo_projects_with_expected_files_and_prompts() {
        let dir = TempDir::new("create");

        let cart = create_demo(&dir.0, "cart").expect("cart demo");
        assert_eq!(cart.title, "Pocket Cart");
        assert_eq!(cart.file, "cart.js");
        assert!(cart.cwd.starts_with(dir.0.join("Demos")));
        assert!(cart.prompt.contains("price + quantity"));
        assert!(cart.prompt.contains("price * quantity"));
        assert!(cart.prompt.contains("Do not run commands."));
        assert_eq!(
            fs::read_to_string(cart.cwd.join("cart.js")).expect("read cart"),
            "export function total(price, quantity) { return price + quantity; }\n"
        );
        assert!(!cart.cwd.join("index.html").exists());

        let theme = create_demo(&dir.0, "theme").expect("theme demo");
        assert_eq!(theme.title, "Daybreak");
        assert_eq!(theme.file, "theme.css");
        assert!(theme.cwd.join("theme.css").exists());
        let html = fs::read_to_string(theme.cwd.join("index.html")).expect("read index.html");
        assert!(html.contains("Daybreak"));
        assert!(html.contains("href=\"theme.css\""));

        let labels = create_demo(&dir.0, "labels").expect("labels demo");
        assert_eq!(labels.title, "Trail Notes");
        assert_eq!(labels.file, "labels.py");
        assert!(labels.cwd.join("labels.py").exists());

        // Creating the same demo twice must produce distinct directories
        let cart2 = create_demo(&dir.0, "cart").expect("cart demo 2");
        assert_ne!(cart.cwd, cart2.cwd);
    }

    #[test]
    fn rejects_unknown_demo_id() {
        let dir = TempDir::new("unknown");
        let err = create_demo(&dir.0, "does-not-exist").expect_err("should fail");
        assert!(matches!(err, DemoError::UnknownSample));
        assert_eq!(err.to_string(), "Unknown sample project.");
    }

    #[test]
    fn check_demo_validates_exact_solutions_and_normalizes_eol() {
        assert!(check_demo(
            "cart.js",
            "export function total(price, quantity) { return price * quantity; }\r\n\r\n"
        ));
        assert!(!check_demo(
            "cart.js",
            "export function total(price, quantity) { return price + quantity; }\n"
        ));
        assert!(check_demo(
            "theme.css",
            ":root {\r\n  --paper: #fff9ef;\r\n  --accent: #c2410c;\r\n}\r\nbody { background: var(--paper); font: 20px system-ui; padding: 10vw; }\r\nbutton { background: var(--accent); color: white; padding: 1em 2em; border: 0; }"
        ));
        assert!(check_demo(
            "labels.py",
            "def display_name(name):\n    \"\"\"Remove extra spaces around a trail name.\"\"\"\n    return name.strip()\n"
        ));
        assert!(!check_demo("unknown.js", "anything"));
    }
}

//! Single source of truth for the Locode release version.

/// Current Locode version derived from the crate package manifest.
pub const LOCODE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::LOCODE_VERSION;
    use serde_json::Value;
    use std::fs;
    use std::path::{Path, PathBuf};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("locode-core should live at <repo>/crates/locode-core")
            .to_path_buf()
    }

    fn read_json_version(path: &Path) -> String {
        let raw = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let parsed: Value = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("failed to parse JSON {}: {e}", path.display()));
        parsed
            .get("version")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| panic!("{} must define a non-empty string version", path.display()))
            .to_string()
    }

    fn read_toml_section_version(path: &Path, section: &str) -> String {
        let raw = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let target_header = format!("[{section}]");
        let mut in_section = false;

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                in_section = trimmed == target_header;
                continue;
            }
            if !in_section || trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((key, value)) = trimmed.split_once('=') {
                if key.trim() == "version" {
                    let value = value.split('#').next().unwrap_or("").trim();
                    if let Some(unquoted) = value
                        .strip_prefix('"')
                        .and_then(|rest| rest.strip_suffix('"'))
                    {
                        return unquoted.trim().to_string();
                    }
                    panic!(
                        "expected quoted string version in {} [{section}], found: {value}",
                        path.display()
                    );
                }
            }
        }

        panic!("{} must define version in [{section}]", path.display());
    }

    #[test]
    fn locode_version_is_non_empty_and_trimmed() {
        assert!(!LOCODE_VERSION.is_empty());
        assert_eq!(LOCODE_VERSION, LOCODE_VERSION.trim());
    }

    #[test]
    fn locode_version_matches_package_json() {
        let pkg_version = read_json_version(&repo_root().join("package.json"));
        assert_eq!(LOCODE_VERSION, pkg_version);
    }

    #[test]
    fn locode_version_matches_tauri_conf_json() {
        let tauri_version =
            read_json_version(&repo_root().join("desktop/src-tauri/tauri.conf.json"));
        assert_eq!(LOCODE_VERSION, tauri_version);
    }

    #[test]
    fn locode_version_matches_desktop_cargo_toml() {
        let desktop_version =
            read_toml_section_version(&repo_root().join("desktop/src-tauri/Cargo.toml"), "package");
        assert_eq!(LOCODE_VERSION, desktop_version);
    }

    #[test]
    fn locode_version_matches_workspace_cargo_toml() {
        let workspace_version =
            read_toml_section_version(&repo_root().join("Cargo.toml"), "workspace.package");
        assert_eq!(LOCODE_VERSION, workspace_version);
    }
}

//! Canonical image MIME table and path helpers.
//!
//! Faithful port of `desktop/image-formats.ts` (`FP-D12`).

use regex::Regex;
use std::sync::LazyLock;

/// Canonical mapping from lowercase file extensions (with leading dot) to MIME types.
pub const IMAGE_MIMES: &[(&str, &str)] = &[
    (".png", "image/png"),
    (".jpg", "image/jpeg"),
    (".jpeg", "image/jpeg"),
    (".webp", "image/webp"),
    (".gif", "image/gif"),
    (".bmp", "image/bmp"),
    (".ico", "image/x-icon"),
    (".avif", "image/avif"),
    (".svg", "image/svg+xml"),
];

const SUPPORTED_EXTENSIONS: &[&str] = &[
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".ico", ".avif", ".svg",
];

static IMAGE_EXT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\.[a-z]+$").expect("static regex"));

/// Returns the canonical image MIME type for a path based on its trailing extension.
///
/// Matches the case-insensitive trailing `\.[a-z]+$` rule from `desktop/image-formats.ts`.
pub fn image_mime_from_path(path: &str) -> Option<&'static str> {
    let ext = IMAGE_EXT_RE.find(path)?.as_str().to_ascii_lowercase();
    IMAGE_MIMES
        .iter()
        .find_map(|(k, v)| (*k == ext).then_some(*v))
}

/// Returns `true` if `path` has a recognized image extension.
pub fn is_image_path(path: &str) -> bool {
    image_mime_from_path(path).is_some()
}

/// Returns all supported image extensions (lowercase, with leading dot).
pub const fn supported_image_extensions() -> &'static [&'static str] {
    SUPPORTED_EXTENSIONS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_all_canonical_image_extensions_case_insensitively() {
        assert_eq!(image_mime_from_path("a.png"), Some("image/png"));
        assert_eq!(image_mime_from_path("dir/PHOTO.JPG"), Some("image/jpeg"));
        assert_eq!(image_mime_from_path("pic.Jpeg"), Some("image/jpeg"));
        assert_eq!(image_mime_from_path("banner.webp"), Some("image/webp"));
        assert_eq!(image_mime_from_path("anim.GIF"), Some("image/gif"));
        assert_eq!(image_mime_from_path("legacy.bmp"), Some("image/bmp"));
        assert_eq!(image_mime_from_path("favicon.ico"), Some("image/x-icon"));
        assert_eq!(image_mime_from_path("modern.avif"), Some("image/avif"));
        assert_eq!(image_mime_from_path("diagram.SVG"), Some("image/svg+xml"));
        assert_eq!(
            image_mime_from_path("multi.dot.name.png"),
            Some("image/png")
        );
    }

    #[test]
    fn rejects_non_image_and_malformed_extensions() {
        assert_eq!(image_mime_from_path(""), None);
        assert_eq!(image_mime_from_path("png"), None);
        assert_eq!(image_mime_from_path("file."), None);
        assert_eq!(image_mime_from_path("notes.md"), None);
        assert_eq!(image_mime_from_path("image.png.bak"), None);
        assert_eq!(image_mime_from_path("image.png?query=1"), None);
        assert_eq!(image_mime_from_path("file.123"), None);
        assert!(!is_image_path("script.ts"));
        assert!(is_image_path("icon.webp"));
        assert_eq!(supported_image_extensions().len(), IMAGE_MIMES.len());
    }
}

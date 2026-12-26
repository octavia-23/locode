//! Terminal color palettes, semantic glyphs, and ANSI utilities (`FP-S60`).
//!
//! Port of `src/ui/theme.ts` with `NO_COLOR` and non-TTY detection.

use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::RwLock;

/// Color palette definition matching `ThemePalette` in `src/ui/theme.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePalette {
    pub name: &'static str,
    pub label: &'static str,
    pub text: &'static str,
    pub secondary: &'static str,
    pub muted: &'static str,
    pub faint: &'static str,
    pub subtle: &'static str,
    pub accent: &'static str,
    pub success: &'static str,
    pub error: &'static str,
    pub warning: &'static str,
}

/// Built-in terminal color palettes.
pub const PALETTES: &[ThemePalette] = &[
    ThemePalette {
        name: "terracotta",
        label: "Terracotta (Warm Sand & Slate - Default)",
        text: "#f4f4f5",
        secondary: "#a1a1aa",
        muted: "#71717a",
        faint: "#3f3f46",
        subtle: "#27272a",
        accent: "#d4a373",
        success: "#34d399",
        error: "#f43f5e",
        warning: "#fbbf24",
    },
    ThemePalette {
        name: "nord",
        label: "Nord (Arctic Ice & Frost Teal)",
        text: "#eceff4",
        secondary: "#d8dee9",
        muted: "#88c0d0",
        faint: "#4c566a",
        subtle: "#2e3440",
        accent: "#81a1c1",
        success: "#a3be8c",
        error: "#bf616a",
        warning: "#ebcb8b",
    },
    ThemePalette {
        name: "emerald",
        label: "Emerald (Forest Pine & Mint)",
        text: "#f0fdf4",
        secondary: "#86efac",
        muted: "#4ade80",
        faint: "#1e3a2f",
        subtle: "#142820",
        accent: "#10b981",
        success: "#22c55e",
        error: "#ef4444",
        warning: "#eab308",
    },
    ThemePalette {
        name: "monokai",
        label: "Monokai (Warm Olive & Coral)",
        text: "#f8f8f2",
        secondary: "#e6db74",
        muted: "#75715e",
        faint: "#49483e",
        subtle: "#272822",
        accent: "#fd971f",
        success: "#a6e22e",
        error: "#f92672",
        warning: "#e6db74",
    },
    ThemePalette {
        name: "dracula",
        label: "Dracula (Orchid Purple & Cyan)",
        text: "#f8f8f2",
        secondary: "#bd93f9",
        muted: "#6272a4",
        faint: "#44475a",
        subtle: "#282a36",
        accent: "#ff79c6",
        success: "#50fa7b",
        error: "#ff5555",
        warning: "#f1fa8c",
    },
    ThemePalette {
        name: "minimal",
        label: "Minimal (Monochrome & Pure Grayscale)",
        text: "#ffffff",
        secondary: "#cccccc",
        muted: "#888888",
        faint: "#444444",
        subtle: "#222222",
        accent: "#e0e0e0",
        success: "#aaaaaa",
        error: "#ffffff",
        warning: "#bbbbbb",
    },
];

pub const BOX_TL: char = '╭';
pub const BOX_TR: char = '╮';
pub const BOX_BL: char = '╰';
pub const BOX_BR: char = '╯';
pub const BOX_H: char = '─';
pub const BOX_V: char = '│';

static ACTIVE_PALETTE: RwLock<usize> = RwLock::new(0);

/// Returns all built-in palettes.
#[allow(dead_code)]
pub fn get_available_themes() -> &'static [ThemePalette] {
    PALETTES
}

/// Finds a built-in palette by case-insensitive name.
#[allow(dead_code)]
pub fn find_palette(name: &str) -> Option<&'static ThemePalette> {
    let key = name.trim().to_ascii_lowercase();
    PALETTES.iter().find(|p| p.name == key)
}

/// Returns the currently active palette (defaults to `terracotta`).
pub fn get_active_theme() -> &'static ThemePalette {
    let idx = ACTIVE_PALETTE
        .read()
        .map(|g| *g)
        .unwrap_or_else(|e| *e.into_inner());
    PALETTES.get(idx).unwrap_or(&PALETTES[0])
}

/// Switches the active palette in memory without touching disk.
pub fn set_active_theme_in_memory(name: &str) -> bool {
    let key = name.trim().to_ascii_lowercase();
    let Some(idx) = PALETTES.iter().position(|p| p.name == key) else {
        return false;
    };
    let mut guard = ACTIVE_PALETTE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = idx;
    true
}

/// Switches the active palette and persists selection to `~/.locode/theme`.
#[allow(dead_code)]
pub fn set_active_theme(name: &str) -> bool {
    if !set_active_theme_in_memory(name) {
        return false;
    }
    let key = name.trim().to_ascii_lowercase();
    if let Some(dir) = locode_core::config::default_global_config_dir() {
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join("theme"), key);
    }
    true
}

/// Attempts to load a persisted theme from `~/.locode/theme` if present.
pub fn load_persisted_theme() -> Option<&'static ThemePalette> {
    let path: PathBuf = locode_core::config::default_global_config_dir()?.join("theme");
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if set_active_theme_in_memory(trimmed) {
        find_palette(trimmed)
    } else {
        None
    }
}

/// Pure helper determining whether ANSI color output should be enabled.
///
/// Honors the `NO_COLOR` specification (any non-empty value disables color)
/// and requires an interactive TTY.
pub fn should_use_color_with(no_color: Option<&str>, is_tty: bool) -> bool {
    if let Some(val) = no_color {
        if !val.is_empty() {
            return false;
        }
    }
    is_tty
}

/// Checks live `NO_COLOR` environment variable and stdout TTY status.
pub fn should_use_color() -> bool {
    let no_color = std::env::var("NO_COLOR").ok();
    should_use_color_with(no_color.as_deref(), std::io::stdout().is_terminal())
}

/// Parses a `#RRGGBB` hex string into RGB bytes.
pub fn parse_hex_rgb(hex: &str) -> Option<(u8, u8, u8)> {
    let h = hex.strip_prefix('#')?;
    if h.len() != 6 || !h.is_ascii() {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()?;
    let g = u8::from_str_radix(&h[2..4], 16).ok()?;
    let b = u8::from_str_radix(&h[4..6], 16).ok()?;
    Some((r, g, b))
}

/// Strips ANSI CSI escape sequences (e.g. `\x1b[38;2;...m`, `\x1b[0m`, `\x1b[?2004h`).
pub fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            chars.next(); // consume '['
            for next in chars.by_ref() {
                if next.is_ascii_alphabetic() {
                    break;
                }
            }
            continue;
        }
        out.push(ch);
    }
    out
}

/// Returns the visible character length of a string after stripping ANSI escapes.
pub fn visible_len(input: &str) -> usize {
    strip_ansi(input).chars().count()
}

/// Styling helper bound to a palette and color-enablement flag.
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    palette: &'static ThemePalette,
    use_color: bool,
}

impl Default for Theme {
    fn default() -> Self {
        Self::new()
    }
}

impl Theme {
    /// Creates a theme using the active palette and live `NO_COLOR`/TTY detection.
    pub fn new() -> Self {
        Self {
            palette: get_active_theme(),
            use_color: should_use_color(),
        }
    }

    /// Creates a theme with explicit palette and color flag (ideal for deterministic tests).
    pub fn with_options(palette: &'static ThemePalette, use_color: bool) -> Self {
        Self { palette, use_color }
    }

    /// Creates a plain, uncolored theme for tests or piped output.
    pub fn plain() -> Self {
        Self {
            palette: &PALETTES[0],
            use_color: false,
        }
    }

    /// Returns whether ANSI color codes are emitted.
    pub fn color_enabled(&self) -> bool {
        self.use_color
    }

    /// Returns the underlying palette.
    pub fn palette(&self) -> &'static ThemePalette {
        self.palette
    }

    fn paint_hex(&self, hex: &str, text: &str, bold: bool) -> String {
        if !self.use_color || text.is_empty() {
            return text.to_string();
        }
        let Some((r, g, b)) = parse_hex_rgb(hex) else {
            return text.to_string();
        };
        if bold {
            format!("\x1b[1;38;2;{r};{g};{b}m{text}\x1b[0m")
        } else {
            format!("\x1b[38;2;{r};{g};{b}m{text}\x1b[0m")
        }
    }

    fn paint_sgr(&self, code: &str, text: &str) -> String {
        if !self.use_color || text.is_empty() {
            return text.to_string();
        }
        format!("\x1b[{code}m{text}\x1b[0m")
    }

    // Neutral spectrum
    pub fn text(&self, s: &str) -> String {
        self.paint_hex(self.palette.text, s, false)
    }
    pub fn secondary(&self, s: &str) -> String {
        self.paint_hex(self.palette.secondary, s, false)
    }
    pub fn muted(&self, s: &str) -> String {
        self.paint_hex(self.palette.muted, s, false)
    }
    pub fn faint(&self, s: &str) -> String {
        self.paint_hex(self.palette.faint, s, false)
    }
    pub fn subtle(&self, s: &str) -> String {
        self.paint_hex(self.palette.subtle, s, false)
    }

    // Semantic accents
    pub fn accent(&self, s: &str) -> String {
        self.paint_hex(self.palette.accent, s, false)
    }
    pub fn success(&self, s: &str) -> String {
        self.paint_hex(self.palette.success, s, false)
    }
    pub fn error(&self, s: &str) -> String {
        self.paint_hex(self.palette.error, s, false)
    }
    pub fn warning(&self, s: &str) -> String {
        self.paint_hex(self.palette.warning, s, false)
    }

    // Diff tokens
    pub fn diff_add(&self, s: &str) -> String {
        self.paint_hex(self.palette.success, s, false)
    }
    pub fn diff_del(&self, s: &str) -> String {
        self.paint_hex(self.palette.error, s, false)
    }
    pub fn diff_hunk(&self, s: &str) -> String {
        self.paint_hex(self.palette.muted, s, false)
    }
    pub fn diff_context(&self, s: &str) -> String {
        self.paint_hex(self.palette.muted, s, false)
    }

    // Basic ANSI helpers for diff summaries & syntax highlighting
    pub fn bold_white(&self, s: &str) -> String {
        self.paint_sgr("1;37", s)
    }
    pub fn green(&self, s: &str) -> String {
        self.paint_sgr("32", s)
    }
    pub fn red(&self, s: &str) -> String {
        self.paint_sgr("31", s)
    }
    pub fn yellow(&self, s: &str) -> String {
        self.paint_sgr("33", s)
    }
    pub fn cyan(&self, s: &str) -> String {
        self.paint_sgr("36", s)
    }
    pub fn dim_cyan(&self, s: &str) -> String {
        self.paint_sgr("2;36", s)
    }
    pub fn blue(&self, s: &str) -> String {
        self.paint_sgr("34", s)
    }
    pub fn magenta(&self, s: &str) -> String {
        self.paint_sgr("35", s)
    }
    pub fn gray(&self, s: &str) -> String {
        self.paint_sgr("90", s)
    }
    pub fn dim_sgr(&self, s: &str) -> String {
        self.paint_sgr("2", s)
    }
    pub fn italic(&self, s: &str) -> String {
        self.paint_sgr("3", s)
    }

    // Action tree glyphs
    pub fn action_dot(&self) -> String {
        self.paint_hex(self.palette.accent, "⏺", false)
    }
    pub fn branch(&self) -> String {
        self.paint_hex(self.palette.muted, "  ⎿  ", false)
    }
    pub fn branch_sub(&self) -> String {
        self.paint_hex(self.palette.faint, "     │ ", false)
    }
    pub fn prompt_glyph(&self) -> String {
        self.paint_hex(self.palette.accent, "❯", true)
    }
    pub fn diamond(&self) -> String {
        self.paint_hex(self.palette.accent, "◆", false)
    }

    // Structural spine characters
    pub fn spine_top(&self) -> String {
        self.paint_hex(self.palette.muted, "╭─", false)
    }
    pub fn spine_mid(&self) -> String {
        self.paint_hex(self.palette.faint, "│ ", false)
    }
    pub fn spine_bot(&self) -> String {
        self.paint_hex(self.palette.muted, "╰─", false)
    }
    pub fn spine_line(&self) -> String {
        self.paint_hex(self.palette.faint, "──", false)
    }

    // Semantic glyphs
    pub fn bullet(&self) -> String {
        self.paint_hex(self.palette.faint, "•", false)
    }
    pub fn arrow(&self) -> String {
        self.paint_hex(self.palette.accent, "›", false)
    }
    pub fn check(&self) -> String {
        self.paint_hex(self.palette.success, "✓", false)
    }
    pub fn cross(&self) -> String {
        self.paint_hex(self.palette.error, "×", false)
    }
    pub fn alert(&self) -> String {
        self.paint_hex(self.palette.warning, "!", false)
    }

    // Formatting helpers
    pub fn code(&self, s: &str) -> String {
        self.paint_hex(self.palette.accent, s, false)
    }
    pub fn path(&self, s: &str) -> String {
        self.paint_hex(self.palette.text, s, true)
    }
    pub fn dim(&self, s: &str) -> String {
        self.paint_hex(self.palette.muted, s, false)
    }
    pub fn strong(&self, s: &str) -> String {
        self.paint_hex(self.palette.text, s, true)
    }
    pub fn tag(&self, s: &str) -> String {
        format!(
            "{}{}{}",
            self.faint("["),
            self.secondary(s),
            self.faint("]")
        )
    }

    /// Formats a line number and vertical gutter rule for diffs.
    pub fn gutter(&self, line_no: &str, width: usize) -> String {
        let padded = format!("{line_no:>width$}");
        format!("{} {} ", self.muted(&padded), self.faint("│"))
    }

    /// Generates a Unicode micro-gauge, e.g. `[▰▰▰▱▱▱▱▱]`.
    pub fn gauge(&self, pct: f64, width: usize) -> String {
        let clamped = pct.clamp(0.0, 100.0);
        let filled = ((clamped / 100.0) * width as f64).round() as usize;
        let filled = filled.min(width);
        let unfilled = width.saturating_sub(filled);

        let bar_hex = if clamped > 85.0 {
            self.palette.error
        } else if clamped > 65.0 {
            self.palette.warning
        } else {
            self.palette.accent
        };

        let filled_str = self.paint_hex(bar_hex, &"▰".repeat(filled), false);
        let unfilled_str = self.paint_hex(self.palette.faint, &"▱".repeat(unfilled), false);
        format!("[{filled_str}{unfilled_str}]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_palette_is_terracotta_and_has_six_palettes() {
        assert_eq!(PALETTES[0].name, "terracotta");
        assert!(get_available_themes().len() >= 6);
        for name in [
            "terracotta",
            "nord",
            "emerald",
            "monokai",
            "dracula",
            "minimal",
        ] {
            assert!(find_palette(name).is_some(), "missing palette {name}");
        }
    }

    #[test]
    fn switches_active_palette_and_rejects_unknown() {
        assert!(set_active_theme_in_memory("nord"));
        assert_eq!(get_active_theme().name, "nord");

        assert!(set_active_theme_in_memory("minimal"));
        assert_eq!(get_active_theme().name, "minimal");

        assert!(!set_active_theme_in_memory("non_existent_neon"));
        assert_eq!(get_active_theme().name, "minimal");

        assert!(set_active_theme_in_memory("terracotta"));
        assert_eq!(get_active_theme().name, "terracotta");
    }

    #[test]
    fn respects_no_color_and_non_tty() {
        assert!(!should_use_color_with(Some("1"), true));
        assert!(!should_use_color_with(Some("true"), true));
        assert!(should_use_color_with(Some(""), true));
        assert!(should_use_color_with(None, true));
        assert!(!should_use_color_with(None, false));

        let plain = Theme::with_options(&PALETTES[0], false);
        let colored = Theme::with_options(&PALETTES[0], true);
        assert_eq!(plain.accent("hello"), "hello");
        assert!(!plain.accent("hello").contains("\x1b["));
        assert!(colored.accent("hello").contains("\x1b[38;2;"));
        assert_eq!(strip_ansi(&colored.accent("hello")), "hello");
    }

    #[test]
    fn strip_ansi_removes_sgr_and_private_csi_sequences() {
        let raw = "\x1b[1;38;2;212;163;115m❯\x1b[0m \x1b[?2004hhi\x1b[?2004l \x1b[32m+add\x1b[0m";
        assert_eq!(strip_ansi(raw), "❯ hi +add");
        assert_eq!(visible_len(raw), "❯ hi +add".chars().count());
    }

    #[test]
    fn gauge_scales_and_clamps_percentages() {
        let t = Theme::with_options(&PALETTES[0], true);
        let low = strip_ansi(&t.gauge(20.0, 8));
        let mid = strip_ansi(&t.gauge(70.0, 8));
        let high = strip_ansi(&t.gauge(95.0, 8));
        let over = strip_ansi(&t.gauge(150.0, 8));
        let under = strip_ansi(&t.gauge(-10.0, 8));

        assert_eq!(low.matches('▰').count(), 2);
        assert_eq!(low.matches('▱').count(), 6);
        assert_eq!(mid.matches('▰').count(), 6);
        assert_eq!(high.matches('▰').count(), 8);
        assert_eq!(over.matches('▰').count(), 8);
        assert_eq!(under.matches('▰').count(), 0);
        assert!(t.gauge(95.0, 8).contains("244;63;94")); // terracotta error RGB
    }

    #[test]
    fn box_glyphs_match_ts_theme() {
        assert_eq!(BOX_TL, '╭');
        assert_eq!(BOX_TR, '╮');
        assert_eq!(BOX_BL, '╰');
        assert_eq!(BOX_BR, '╯');
        assert_eq!(BOX_H, '─');
        assert_eq!(BOX_V, '│');
    }
}

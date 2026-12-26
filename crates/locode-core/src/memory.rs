//! Faithful port of `src/agent/memory.ts`: instruction files (`LOCODE.md`,
//! `AGENTS.md`, `CLAUDE.md`, `.locoderules`), project-isolated `ProjectMemory`,
//! and multi-session `SessionMemory` with branching/forking and legacy
//! `.locode/session.json` fallback.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub const PROJECT_INSTRUCTION_FILES: [&str; 4] =
    ["LOCODE.md", "AGENTS.md", "CLAUDE.md", ".locoderules"];
pub const EDITABLE_INSTRUCTION_FILES: [&str; 2] = ["LOCODE.md", "AGENTS.md"];

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("Unsupported instruction file: {0}")]
    UnsupportedInstructionFile(String),
    #[error("Invalid session id: {0}")]
    InvalidSessionId(String),
    #[error("Path escapes allowed directory: {0}")]
    PathEscape(String),
    #[error("Project memory entry requires non-empty key and value.")]
    EmptyEntry,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InstructionScope {
    Global,
    Project,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstructionFileInfo {
    pub filename: String,
    pub path: String,
    pub source: String,
    pub scope: InstructionScope,
    pub content: String,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadInstructionOptions {
    pub include_global: bool,
    pub global_dirs: Option<Vec<PathBuf>>,
    pub first_match_only: bool,
    pub max_depth: usize,
    pub max_chars_per_file: usize,
    pub max_total_chars: usize,
}

impl Default for LoadInstructionOptions {
    fn default() -> Self {
        Self {
            include_global: true,
            global_dirs: None,
            first_match_only: false,
            max_depth: 16,
            max_chars_per_file: 8000,
            max_total_chars: 16000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProjectMemoryKind {
    Command,
    Convention,
    Note,
    Fact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProjectCommandCategory {
    Build,
    Test,
    Lint,
    Typecheck,
    Dev,
}

impl ProjectCommandCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Test => "test",
            Self::Lint => "lint",
            Self::Typecheck => "typecheck",
            Self::Dev => "dev",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemorySource {
    User,
    Learned,
    Auto,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectMemoryEntry {
    pub id: String,
    pub kind: ProjectMemoryKind,
    pub key: String,
    pub value: String,
    pub source: MemorySource,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectMemoryStore {
    pub version: u32,
    pub project_id: String,
    pub cwd: String,
    pub updated_at: String,
    pub commands: BTreeMap<String, Vec<String>>,
    pub conventions: Vec<String>,
    pub entries: Vec<ProjectMemoryEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveMemoryEntryInput {
    pub id: Option<String>,
    pub kind: ProjectMemoryKind,
    pub key: String,
    pub value: String,
    pub source: Option<MemorySource>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionImage {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionToolCallFunction {
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionToolCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub call_type: Option<String>,
    pub function: SessionToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<SessionImage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<SessionToolCall>>,
}

impl SessionMessage {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            images: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionMetadata {
    pub id: String,
    pub name: String,
    pub created_at: String,
    pub updated_at: String,
    pub cwd: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    pub turns: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forked_from: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<String>,
    #[serde(default)]
    pub last_decisions: Vec<String>,
    #[serde(default)]
    pub recent_files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SerializedSession {
    pub version: u32,
    pub id: String,
    pub name: String,
    pub created_at: String,
    pub updated_at: String,
    pub cwd: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    pub turns: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forked_from: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<String>,
    #[serde(default)]
    pub last_decisions: Vec<String>,
    #[serde(default)]
    pub recent_files: Vec<String>,
    pub messages: Vec<SessionMessage>,
}

#[derive(Debug, Clone, Default)]
pub struct SaveSessionInput {
    pub model: String,
    pub messages: Vec<SessionMessage>,
    pub name: Option<String>,
    pub session_id: Option<String>,
    pub last_decisions: Option<Vec<String>>,
    pub recent_files: Option<Vec<String>>,
    pub summary: Option<String>,
    pub objective: Option<String>,
    pub checkpoint: Option<String>,
    pub provider: Option<String>,
    pub forked_from: Option<String>,
    pub parent_session_id: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ForkSessionOptions {
    pub name: Option<String>,
    pub messages: Option<Vec<SessionMessage>>,
    pub last_decisions: Option<Vec<String>>,
    pub recent_files: Option<Vec<String>>,
    pub summary: Option<String>,
    pub checkpoint: Option<String>,
    pub model: Option<String>,
    pub provider: Option<String>,
}

// ============================================================================
// Pure-std time, hash, ID, path, and atomic write helpers
// ============================================================================

pub(crate) fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub(crate) fn format_iso_utc(ms: u64) -> String {
    let total_secs = ms / 1000;
    let millis = ms % 1000;
    let days = (total_secs / 86_400) as i64;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil_from_days algorithm (days since 1970-01-01).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

pub(crate) fn now_iso_utc() -> String {
    format_iso_utc(now_millis())
}

pub(crate) fn parse_iso_utc_millis(s: &str) -> i64 {
    let bytes = s.as_bytes();
    if bytes.len() < 19 || bytes[4] != b'-' || bytes[7] != b'-' || bytes[13] != b':' {
        return 0;
    }
    let parse_i64 = |range: std::ops::Range<usize>| -> Option<i64> {
        std::str::from_utf8(bytes.get(range)?).ok()?.parse().ok()
    };
    let (Some(year), Some(month), Some(day), Some(hour), Some(min), Some(sec)) = (
        parse_i64(0..4),
        parse_i64(5..7),
        parse_i64(8..10),
        parse_i64(11..13),
        parse_i64(14..16),
        parse_i64(17..19),
    ) else {
        return 0;
    };
    let mut millis = 0i64;
    if bytes.get(19) == Some(&b'.') {
        let mut idx = 20;
        let mut digits = [b'0'; 3];
        let mut dpos = 0;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            if dpos < 3 {
                digits[dpos] = bytes[idx];
                dpos += 1;
            }
            idx += 1;
        }
        millis = std::str::from_utf8(&digits)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
    }

    // days_from_civil (Howard Hinnant)
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    days * 86_400_000 + hour * 3_600_000 + min * 60_000 + sec * 1000 + millis
}

pub(crate) fn next_entropy_bytes() -> [u8; 32] {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut seed = Vec::with_capacity(32);
    seed.extend_from_slice(&nanos.to_le_bytes());
    seed.extend_from_slice(&seq.to_le_bytes());
    seed.extend_from_slice(&pid.to_le_bytes());
    sha256_bytes(&seed)
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn generate_uuid_v4() -> String {
    let mut b = [0u8; 16];
    b.copy_from_slice(&next_entropy_bytes()[..16]);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

pub(crate) fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub(crate) fn sha1_bytes(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a827999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdcu32),
                _ => (b ^ c ^ d, 0xca62c1d6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub(crate) fn write_file_atomic(
    target: &Path,
    bytes: &[u8],
    dir_mode_private: bool,
) -> std::io::Result<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    #[cfg(unix)]
    if dir_mode_private {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    let _ = dir_mode_private;

    let temp_name = format!(
        "{}.tmp-{}",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file"),
        generate_uuid_v4()
    );
    let temp = parent.join(temp_name);

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    if dir_mode_private {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let result = (|| -> std::io::Result<()> {
        let mut file = opts.open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, target)?;
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].to_string(),
        None => s.to_string(),
    }
}

pub(crate) fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

fn resolve_lexical(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    // Already at root; keep root intact.
                }
            }
            Component::Normal(part) => out.push(part),
        }
    }
    out
}

fn strip_windows_verbatim(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

fn canonical_project_path(cwd: &Path) -> String {
    let resolved = strip_windows_verbatim(&resolve_lexical(cwd));
    let mut s = resolved.to_string_lossy().into_owned();
    if cfg!(windows) {
        s = s.to_lowercase();
    }
    s
}

pub fn compute_project_id(cwd: &Path) -> String {
    let canon = canonical_project_path(cwd);
    let digest = sha256_bytes(canon.as_bytes());
    hex_encode(&digest)[..16].to_string()
}

fn sanitize_session_id(session_id: &str) -> Result<String, MemoryError> {
    let cleaned: String = session_id
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        return Err(MemoryError::InvalidSessionId(session_id.to_string()));
    }
    Ok(cleaned)
}

fn assert_contained_in_dir(base_dir: &Path, target_path: &Path) -> Result<PathBuf, MemoryError> {
    let resolved_base = strip_windows_verbatim(&resolve_lexical(base_dir));
    let resolved_target = strip_windows_verbatim(&resolve_lexical(target_path));

    let base_cmp = canonical_project_path(&resolved_base);
    let target_cmp = canonical_project_path(&resolved_target);

    let sep = std::path::MAIN_SEPARATOR;
    let base_trimmed = base_cmp.trim_end_matches(sep);
    let contained = if base_trimmed.is_empty() {
        target_cmp.starts_with(sep)
    } else if target_cmp == base_trimmed {
        true
    } else {
        target_cmp
            .strip_prefix(base_trimmed)
            .is_some_and(|rest| rest.starts_with(sep))
    };

    if !contained {
        return Err(MemoryError::PathEscape(
            target_path.to_string_lossy().into_owned(),
        ));
    }
    Ok(resolved_target)
}

fn relative_display(base: &Path, target: &Path) -> String {
    let base_comps: Vec<_> = base.components().collect();
    let target_comps: Vec<_> = target.components().collect();
    let mut common = 0;
    while common < base_comps.len() && common < target_comps.len() {
        let a = base_comps[common].as_os_str().to_string_lossy();
        let b = target_comps[common].as_os_str().to_string_lossy();
        let eq = if cfg!(windows) {
            a.eq_ignore_ascii_case(&b)
        } else {
            a == b
        };
        if !eq {
            break;
        }
        common += 1;
    }
    let mut parts = Vec::new();
    for _ in common..base_comps.len() {
        parts.push("..".to_string());
    }
    for comp in &target_comps[common..] {
        parts.push(comp.as_os_str().to_string_lossy().into_owned());
    }
    parts.join(std::path::MAIN_SEPARATOR_STR)
}

// ============================================================================
// Instruction file loader / writer / deleter
// ============================================================================

/// Loads project and global instruction files (`LOCODE.md`, `AGENTS.md`, `CLAUDE.md`, `.locoderules`).
/// Walks upward from `cwd`, preserves both `LOCODE.md` and `AGENTS.md` when present at the same
/// directory level (unless `first_match_only` is true), deduplicates identical files via realpath,
/// and enforces per-file and total character budgets.
pub fn load_instruction_files(
    cwd: &Path,
    options: &LoadInstructionOptions,
) -> Vec<InstructionFileInfo> {
    let mut loaded = Vec::new();
    let mut seen_files = HashSet::new();
    let mut used_chars = 0usize;

    let mut try_load =
        |full_path: &Path, filename: &str, source: String, scope: InstructionScope| -> bool {
            if used_chars >= options.max_total_chars {
                return false;
            }
            let Ok(real) = fs::canonicalize(full_path) else {
                return false;
            };
            let dedupe_key = canonical_project_path(&real);
            if seen_files.contains(&dedupe_key) {
                return false;
            }
            let Ok(raw) = fs::read_to_string(full_path) else {
                return false;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return false;
            }
            seen_files.insert(dedupe_key);

            let remaining = options.max_total_chars.saturating_sub(used_chars);
            let limit = options.max_chars_per_file.min(remaining);
            let char_len = trimmed.chars().count();
            let (content, truncated) = if char_len > limit {
                if limit < 64 {
                    return false;
                }
                let head = truncate_chars(trimmed, limit.saturating_sub(48));
                (
                    format!(
                        "{}\n... [instruction file truncated for budget]",
                        head.trim_end()
                    ),
                    true,
                )
            } else {
                (trimmed.to_string(), false)
            };

            used_chars += content.chars().count();
            loaded.push(InstructionFileInfo {
                filename: filename.to_string(),
                path: full_path.to_string_lossy().into_owned(),
                source,
                scope,
                content,
                truncated,
            });
            true
        };

    if options.include_global {
        let default_globals = || -> Vec<PathBuf> {
            match home_dir() {
                Some(h) => vec![h.join(".locode"), h.join(".config").join("opencode")],
                None => Vec::new(),
            }
        };
        let global_dirs = options.global_dirs.clone().unwrap_or_else(default_globals);
        for g_dir in global_dirs {
            for filename in PROJECT_INSTRUCTION_FILES {
                let full_path = g_dir.join(filename);
                let source = format!("Global ({})", full_path.to_string_lossy());
                let found = try_load(&full_path, filename, source, InstructionScope::Global);
                if found && options.first_match_only {
                    break;
                }
            }
        }
    }

    let resolved_cwd = resolve_lexical(cwd);
    let mut visited_dirs = HashSet::new();
    let mut current_dir = resolved_cwd.clone();
    let mut depth = 0usize;

    while depth <= options.max_depth {
        let norm_dir = canonical_project_path(&current_dir);
        if !visited_dirs.insert(norm_dir) {
            break;
        }
        for filename in PROJECT_INSTRUCTION_FILES {
            let full_path = current_dir.join(filename);
            let rel = relative_display(&resolved_cwd, &full_path);
            let source = if rel.is_empty() {
                filename.to_string()
            } else {
                rel
            };
            let found = try_load(&full_path, filename, source, InstructionScope::Project);
            if found && options.first_match_only {
                break;
            }
        }
        match current_dir.parent() {
            Some(parent) if parent != current_dir => current_dir = parent.to_path_buf(),
            _ => break,
        }
        depth += 1;
    }

    loaded
}

/// Safely writes a user-editable project instruction file (`LOCODE.md` or `AGENTS.md`) inside `cwd`.
pub fn save_instruction_file(
    cwd: &Path,
    filename: &str,
    content: &str,
) -> Result<PathBuf, MemoryError> {
    if !EDITABLE_INSTRUCTION_FILES.contains(&filename) {
        return Err(MemoryError::UnsupportedInstructionFile(
            filename.to_string(),
        ));
    }
    let target = assert_contained_in_dir(cwd, &cwd.join(filename))?;
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&target, content)?;
    Ok(target)
}

/// Safely deletes a user-editable project instruction file (`LOCODE.md` or `AGENTS.md`) inside `cwd`.
pub fn delete_instruction_file(cwd: &Path, filename: &str) -> Result<bool, MemoryError> {
    if !EDITABLE_INSTRUCTION_FILES.contains(&filename) {
        return Err(MemoryError::UnsupportedInstructionFile(
            filename.to_string(),
        ));
    }
    let target = assert_contained_in_dir(cwd, &cwd.join(filename))?;
    match fs::remove_file(&target) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(MemoryError::Io(err)),
    }
}

// ============================================================================
// ProjectMemory
// ============================================================================

/// Project-isolated persistent memory for learned build/test commands, conventions,
/// and user notes. Enforces strict isolation via canonical `cwd` + SHA-256 `projectId`.
pub struct ProjectMemory {
    cwd: PathBuf,
    project_id: String,
    memory_file: PathBuf,
}

impl ProjectMemory {
    pub fn new(cwd: &Path, storage_dir: Option<&Path>) -> Result<Self, MemoryError> {
        let resolved_cwd = strip_windows_verbatim(&resolve_lexical(cwd));
        let project_id = compute_project_id(&resolved_cwd);
        let memory_file = if let Some(storage) = storage_dir {
            let projects_dir = resolve_lexical(storage).join("projects");
            assert_contained_in_dir(
                &projects_dir,
                &projects_dir.join(format!("{project_id}.json")),
            )?
        } else {
            let locode_dir = resolved_cwd.join(".locode");
            assert_contained_in_dir(&locode_dir, &locode_dir.join("project-memory.json"))?
        };
        Ok(Self {
            cwd: resolved_cwd,
            project_id,
            memory_file,
        })
    }

    pub fn project_id(&self) -> &str {
        &self.project_id
    }

    pub fn memory_file_path(&self) -> &Path {
        &self.memory_file
    }

    fn empty_store(&self) -> ProjectMemoryStore {
        ProjectMemoryStore {
            version: 1,
            project_id: self.project_id.clone(),
            cwd: self.cwd.to_string_lossy().into_owned(),
            updated_at: now_iso_utc(),
            commands: BTreeMap::new(),
            conventions: Vec::new(),
            entries: Vec::new(),
        }
    }

    pub fn load(&self) -> ProjectMemoryStore {
        let Ok(raw) = fs::read_to_string(&self.memory_file) else {
            return self.empty_store();
        };
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return self.empty_store();
        };
        let Some(obj) = parsed.as_object() else {
            return self.empty_store();
        };

        // Strict project-isolation guard: refuse to load memory belonging to a different project.
        if let Some(pid) = obj.get("projectId").and_then(|v| v.as_str()) {
            if !pid.is_empty() && pid != self.project_id {
                return self.empty_store();
            }
        }
        if let Some(cwd_val) = obj.get("cwd").and_then(|v| v.as_str()) {
            if !cwd_val.is_empty()
                && canonical_project_path(Path::new(cwd_val)) != canonical_project_path(&self.cwd)
            {
                return self.empty_store();
            }
        }

        let updated_at = obj
            .get("updatedAt")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(now_iso_utc);

        let commands: BTreeMap<String, Vec<String>> = obj
            .get("commands")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        let conventions: Vec<String> = obj
            .get("conventions")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        let entries: Vec<ProjectMemoryEntry> = obj
            .get("entries")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| serde_json::from_value(item.clone()).ok())
                    .collect()
            })
            .unwrap_or_default();

        ProjectMemoryStore {
            version: 1,
            project_id: self.project_id.clone(),
            cwd: self.cwd.to_string_lossy().into_owned(),
            updated_at,
            commands,
            conventions,
            entries,
        }
    }

    fn write(&self, store: &mut ProjectMemoryStore) -> Result<(), MemoryError> {
        store.version = 1;
        store.project_id = self.project_id.clone();
        store.cwd = self.cwd.to_string_lossy().into_owned();
        store.updated_at = now_iso_utc();

        // Re-derive commands & conventions from entries so CRUD stays consistent.
        let mut commands: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut conventions: Vec<String> = Vec::new();
        for entry in &store.entries {
            match entry.kind {
                ProjectMemoryKind::Command => {
                    let list = commands.entry(entry.key.clone()).or_default();
                    if !list.contains(&entry.value) {
                        list.push(entry.value.clone());
                    }
                }
                ProjectMemoryKind::Convention => {
                    if !conventions.contains(&entry.value) {
                        conventions.push(entry.value.clone());
                    }
                }
                ProjectMemoryKind::Note | ProjectMemoryKind::Fact => {}
            }
        }
        store.commands = commands;
        store.conventions = conventions;

        let json = serde_json::to_string_pretty(store)?;
        write_file_atomic(&self.memory_file, json.as_bytes(), false)?;
        Ok(())
    }

    pub fn save_entry(
        &self,
        input: SaveMemoryEntryInput,
    ) -> Result<ProjectMemoryEntry, MemoryError> {
        let key = input.key.trim().to_string();
        let value = input.value.trim().to_string();
        if key.is_empty() || value.is_empty() {
            return Err(MemoryError::EmptyEntry);
        }
        let mut store = self.load();
        let now = now_iso_utc();

        if let Some(existing) = store.entries.iter_mut().find(|e| {
            input.id.as_deref().is_some_and(|id| e.id == id)
                || (e.kind == input.kind
                    && e.key == key
                    && ((input.kind != ProjectMemoryKind::Convention
                        && input.kind != ProjectMemoryKind::Command)
                        || e.value == value))
        }) {
            existing.value = value;
            if let Some(src) = input.source {
                existing.source = src;
            }
            existing.updated_at = now;
            let result = existing.clone();
            self.write(&mut store)?;
            return Ok(result);
        }

        let id = input
            .id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("mem_{}", &hex_encode(&next_entropy_bytes())[..12]));
        let entry = ProjectMemoryEntry {
            id,
            kind: input.kind,
            key,
            value,
            source: input.source.unwrap_or(MemorySource::User),
            created_at: now.clone(),
            updated_at: now,
        };
        store.entries.push(entry.clone());
        self.write(&mut store)?;
        Ok(entry)
    }

    pub fn delete_entry(&self, id_or_key: &str) -> Result<bool, MemoryError> {
        let mut store = self.load();
        let query = id_or_key.trim();
        let before = store.entries.len();
        store.entries.retain(|e| e.id != query && e.key != query);
        if store.entries.len() == before {
            return Ok(false);
        }
        self.write(&mut store)?;
        Ok(true)
    }

    pub fn record_command(
        &self,
        category: ProjectCommandCategory,
        command: &str,
        source: MemorySource,
    ) -> Result<ProjectMemoryEntry, MemoryError> {
        self.save_entry(SaveMemoryEntryInput {
            id: None,
            kind: ProjectMemoryKind::Command,
            key: category.as_str().to_string(),
            value: command.to_string(),
            source: Some(source),
        })
    }

    pub fn add_convention(
        &self,
        convention: &str,
        source: MemorySource,
    ) -> Result<ProjectMemoryEntry, MemoryError> {
        let digest = sha1_bytes(convention.trim().to_lowercase().as_bytes());
        let key = format!("conv_{}", &hex_encode(&digest)[..10]);
        self.save_entry(SaveMemoryEntryInput {
            id: None,
            kind: ProjectMemoryKind::Convention,
            key,
            value: convention.to_string(),
            source: Some(source),
        })
    }

    pub fn clear(&self, keep_user_entries: bool) -> Result<(), MemoryError> {
        if keep_user_entries {
            let mut store = self.load();
            store.entries.retain(|e| e.source == MemorySource::User);
            return self.write(&mut store);
        }
        match fs::remove_file(&self.memory_file) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(MemoryError::Io(err)),
        }
    }

    pub fn format_for_prompt(&self, max_chars: usize) -> String {
        let store = self.load();
        if store.entries.is_empty() {
            return String::new();
        }
        let mut lines = vec!["## Project Memory:".to_string()];
        for (cat, cmds) in &store.commands {
            if !cmds.is_empty() {
                lines.push(format!("- {cat}: {}", cmds.join(" | ")));
            }
        }
        for conv in &store.conventions {
            lines.push(format!("- convention: {conv}"));
        }
        for entry in &store.entries {
            if entry.kind == ProjectMemoryKind::Note || entry.kind == ProjectMemoryKind::Fact {
                lines.push(format!("- {}: {}", entry.key, entry.value));
            }
        }

        let joined = lines.join("\n");
        if joined.chars().count() <= max_chars {
            joined
        } else {
            let limit = max_chars.saturating_sub(30).max(40);
            let prefix = truncate_chars(&joined, limit);
            format!("{}\n... [memory truncated]", prefix.trim_end())
        }
    }
}

// ============================================================================
// SessionMemory
// ============================================================================

/// Persistent multi-session and branching memory manager.
/// Supports named sessions, `/fork`, session switching, and legacy `.locode/session.json` fallback.
pub struct SessionMemory {
    cwd: PathBuf,
    session_dir: PathBuf,
    sessions_dir: PathBuf,
    legacy_session_file: PathBuf,
    active_session_file: PathBuf,
    active_session_id: String,
}

impl SessionMemory {
    pub fn new(cwd: &Path, session_dir: Option<&Path>) -> Self {
        let resolved_cwd = strip_windows_verbatim(&resolve_lexical(cwd));
        let sdir = session_dir
            .map(|p| strip_windows_verbatim(&resolve_lexical(p)))
            .unwrap_or_else(|| resolved_cwd.join(".locode"));
        Self {
            cwd: resolved_cwd,
            sessions_dir: sdir.join("sessions"),
            legacy_session_file: sdir.join("session.json"),
            active_session_file: sdir.join("active_session"),
            session_dir: sdir,
            active_session_id: "main".to_string(),
        }
    }

    pub fn active_session_id(&self) -> &str {
        &self.active_session_id
    }

    pub fn set_active_session_id(&mut self, id: &str) -> Result<(), MemoryError> {
        let trimmed = id.trim();
        self.active_session_id = trimmed.to_string();
        write_file_atomic(&self.active_session_file, trimmed.as_bytes(), false)?;
        Ok(())
    }

    fn resolve_active_session_id(&mut self) -> &str {
        if let Ok(stored) = fs::read_to_string(&self.active_session_file) {
            let trimmed = stored.trim();
            if !trimmed.is_empty() {
                self.active_session_id = trimmed.to_string();
            }
        } else {
            self.active_session_id = "main".to_string();
        }
        &self.active_session_id
    }

    fn session_file_path(&self, session_id: &str) -> Result<PathBuf, MemoryError> {
        let safe_id = sanitize_session_id(session_id)?;
        assert_contained_in_dir(
            &self.sessions_dir,
            &self.sessions_dir.join(format!("{safe_id}.json")),
        )
    }

    pub fn has_previous_session(&mut self) -> bool {
        let active_id = self.resolve_active_session_id().to_string();
        if let Ok(active_file) = self.session_file_path(&active_id) {
            if let Ok(meta) = fs::metadata(active_file) {
                if meta.is_file() && meta.len() > 0 {
                    return true;
                }
            }
        }
        fs::metadata(&self.legacy_session_file)
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false)
    }

    pub fn load_session(&mut self, session_id: Option<&str>) -> Option<SerializedSession> {
        let target_id = match session_id {
            Some(id) => id.to_string(),
            None => self.resolve_active_session_id().to_string(),
        };
        let target_file = self.session_file_path(&target_id).ok()?;

        let data = fs::read_to_string(&target_file).ok().or_else(|| {
            if target_id == "main" {
                fs::read_to_string(&self.legacy_session_file).ok()
            } else {
                None
            }
        })?;

        let mut parsed = serde_json::from_str::<SerializedSession>(&data).ok()?;
        strip_leading_tool_messages(&mut parsed.messages);

        if parsed.id.is_empty() {
            parsed.id = target_id.clone();
        }
        if parsed.name.is_empty() {
            parsed.name = if target_id == "main" {
                "Main Session".to_string()
            } else {
                target_id
            };
        }
        if parsed.created_at.is_empty() {
            parsed.created_at = if parsed.updated_at.is_empty() {
                now_iso_utc()
            } else {
                parsed.updated_at.clone()
            };
        }
        if parsed.turns == 0 {
            parsed.turns = parsed.messages.iter().filter(|m| m.role == "user").count();
        }
        Some(parsed)
    }

    pub fn save_session(&mut self, input: SaveSessionInput) -> Result<(), MemoryError> {
        fs::create_dir_all(&self.sessions_dir)?;
        let target_id = input
            .session_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if self.active_session_id.is_empty() {
                    "main".to_string()
                } else {
                    self.active_session_id.clone()
                }
            });

        // Keep last 30 non-system messages without raw base64 image payloads.
        let non_system: Vec<SessionMessage> = input
            .messages
            .into_iter()
            .filter(|m| m.role != "system")
            .collect();
        let start = non_system.len().saturating_sub(30);
        let mut saved_messages: Vec<SessionMessage> = non_system[start..]
            .iter()
            .map(|m| {
                let mut copy = m.clone();
                copy.images = None;
                copy
            })
            .collect();
        strip_leading_tool_messages(&mut saved_messages);

        let now = now_iso_utc();
        let turns = saved_messages.iter().filter(|m| m.role == "user").count();
        let mut created_at = now.clone();
        let mut session_name = input.name;

        if let Some(existing) = self.load_session(Some(&target_id)) {
            if !existing.created_at.is_empty() {
                created_at = existing.created_at;
            }
            if session_name.is_none() && !existing.name.is_empty() {
                session_name = Some(existing.name);
            }
        }
        let name = session_name.unwrap_or_else(|| {
            if target_id == "main" {
                "Main Session".to_string()
            } else {
                target_id.clone()
            }
        });

        let record = SerializedSession {
            version: 2,
            id: target_id.clone(),
            name,
            created_at,
            updated_at: now,
            cwd: self.cwd.to_string_lossy().into_owned(),
            model: input.model,
            provider: input.provider,
            turns,
            summary: input.summary,
            objective: input.objective,
            checkpoint: input.checkpoint,
            forked_from: input.forked_from,
            parent_session_id: input.parent_session_id,
            last_decisions: input.last_decisions.unwrap_or_default(),
            recent_files: input.recent_files.unwrap_or_default(),
            messages: saved_messages,
        };

        let serialized = serde_json::to_string_pretty(&record)?;
        let target_path = self.session_file_path(&target_id)?;
        write_file_atomic(&target_path, serialized.as_bytes(), false)?;

        if target_id == self.active_session_id {
            write_file_atomic(&self.legacy_session_file, serialized.as_bytes(), false)?;
        }
        Ok(())
    }

    pub fn fork_session(
        &mut self,
        options: ForkSessionOptions,
    ) -> Result<SerializedSession, MemoryError> {
        fs::create_dir_all(&self.sessions_dir)?;
        let parent_id = self.resolve_active_session_id().to_string();
        let parent = self.load_session(Some(&parent_id));

        let ms = now_millis();
        let now_iso = format_iso_utc(ms);
        let hhmm = format!("{:02}{:02}", (ms / 1000 / 3600) % 24, (ms / 1000 / 60) % 60);
        let entropy = next_entropy_bytes();
        let suffix = base36_4(&entropy[..4]);
        let new_id = format!("fork_{hhmm}_{suffix}");

        let parent_name = parent
            .as_ref()
            .map(|p| p.name.as_str())
            .unwrap_or(&parent_id);
        let new_name = options
            .name
            .unwrap_or_else(|| format!("Branch from {parent_name} ({hhmm})"));

        let messages = options
            .messages
            .or_else(|| parent.as_ref().map(|p| p.messages.clone()))
            .unwrap_or_default();
        let model = options
            .model
            .or_else(|| parent.as_ref().map(|p| p.model.clone()))
            .unwrap_or_else(|| "default".to_string());
        let provider = options
            .provider
            .or_else(|| parent.as_ref().and_then(|p| p.provider.clone()));
        let last_decisions = options
            .last_decisions
            .or_else(|| parent.as_ref().map(|p| p.last_decisions.clone()))
            .unwrap_or_default();
        let recent_files = options
            .recent_files
            .or_else(|| parent.as_ref().map(|p| p.recent_files.clone()))
            .unwrap_or_default();
        let summary = options
            .summary
            .or_else(|| parent.as_ref().and_then(|p| p.summary.clone()));
        let checkpoint = options
            .checkpoint
            .or_else(|| parent.as_ref().and_then(|p| p.checkpoint.clone()));
        let objective = parent.as_ref().and_then(|p| p.objective.clone());

        let turns = messages.iter().filter(|m| m.role == "user").count();
        let forked = SerializedSession {
            version: 2,
            id: new_id.clone(),
            name: new_name,
            created_at: now_iso.clone(),
            updated_at: now_iso,
            cwd: self.cwd.to_string_lossy().into_owned(),
            model,
            provider,
            turns,
            summary,
            objective,
            checkpoint,
            forked_from: Some(parent_name.to_string()),
            parent_session_id: Some(parent_id),
            last_decisions,
            recent_files,
            messages,
        };

        let target_path = self.session_file_path(&new_id)?;
        let serialized = serde_json::to_string_pretty(&forked)?;
        write_file_atomic(&target_path, serialized.as_bytes(), false)?;
        self.set_active_session_id(&new_id)?;
        Ok(forked)
    }

    pub fn list_sessions(&mut self) -> Result<Vec<SessionMetadata>, MemoryError> {
        fs::create_dir_all(&self.sessions_dir)?;
        let _ = self.resolve_active_session_id();

        let mut sessions = Vec::new();
        let mut seen_ids = HashSet::new();

        if let Ok(entries) = fs::read_dir(&self.sessions_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !file_name.ends_with(".json") {
                    continue;
                }
                let session_id = file_name.trim_end_matches(".json");
                let Ok(content) = fs::read_to_string(&path) else {
                    continue;
                };
                let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&content) else {
                    continue;
                };
                if !parsed.is_object() {
                    continue;
                }
                seen_ids.insert(session_id.to_string());
                sessions.push(metadata_from_value(&parsed, session_id, &self.cwd));
            }
        }

        if !seen_ids.contains("main") {
            if let Ok(legacy_data) = fs::read_to_string(&self.legacy_session_file) {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&legacy_data) {
                    if parsed.is_object() {
                        sessions.push(metadata_from_value(&parsed, "main", &self.cwd));
                    }
                }
            }
        }

        sessions.sort_by(|a, b| {
            parse_iso_utc_millis(&b.updated_at).cmp(&parse_iso_utc_millis(&a.updated_at))
        });
        Ok(sessions)
    }

    pub fn switch_session(
        &mut self,
        id_or_name: &str,
    ) -> Result<Option<SerializedSession>, MemoryError> {
        let list = self.list_sessions()?;
        let query = id_or_name.trim().to_lowercase();
        let Some(matched) = list.iter().find(|s| {
            let id_l = s.id.to_lowercase();
            let name_l = s.name.to_lowercase();
            id_l == query || id_l.starts_with(&query) || name_l == query || name_l.contains(&query)
        }) else {
            return Ok(None);
        };
        let session = self.load_session(Some(&matched.id));
        if session.is_some() {
            self.set_active_session_id(&matched.id)?;
        }
        Ok(session)
    }

    pub fn delete_session(&mut self, id_or_name: &str) -> Result<bool, MemoryError> {
        let list = self.list_sessions()?;
        let query = id_or_name.trim().to_lowercase();
        let Some(matched) = list
            .iter()
            .find(|s| s.id.to_lowercase() == query || s.name.to_lowercase() == query)
        else {
            return Ok(false);
        };
        let path = self.session_file_path(&matched.id)?;
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(MemoryError::Io(err)),
        }
        if self.active_session_id == matched.id {
            self.set_active_session_id("main")?;
        }
        Ok(true)
    }

    pub fn clear_session(&self) -> Result<(), MemoryError> {
        if let Ok(path) = self.session_file_path(&self.active_session_id) {
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(MemoryError::Io(err)),
            }
        }
        match fs::remove_file(&self.legacy_session_file) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(MemoryError::Io(err)),
        }
    }

    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }
}

fn strip_leading_tool_messages(messages: &mut Vec<SessionMessage>) {
    let first_non_tool = messages
        .iter()
        .position(|m| m.role != "tool")
        .unwrap_or(messages.len());
    if first_non_tool > 0 {
        messages.drain(0..first_non_tool);
    }
}

fn base36_4(bytes: &[u8]) -> String {
    const ALPHA: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut out = String::with_capacity(4);
    for i in 0..4 {
        let b = bytes.get(i).copied().unwrap_or(0);
        out.push(ALPHA[(b as usize) % 36] as char);
    }
    out
}

fn metadata_from_value(v: &serde_json::Value, fallback_id: &str, cwd: &Path) -> SessionMetadata {
    let id = v
        .get("id")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_id)
        .to_string();
    let name = v
        .get("name")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            if fallback_id == "main" {
                "Main Session".to_string()
            } else {
                fallback_id.to_string()
            }
        });
    let updated_at = v
        .get("updatedAt")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(now_iso_utc);
    let created_at = v
        .get("createdAt")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| updated_at.clone());
    let turns = v
        .get("turns")
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .unwrap_or_else(|| {
            v.get("messages")
                .and_then(|x| x.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                        .count()
                })
                .unwrap_or(0)
        });
    let str_list = |key: &str| -> Vec<String> {
        v.get(key)
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|i| i.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    };

    SessionMetadata {
        id,
        name,
        created_at,
        updated_at,
        cwd: v
            .get("cwd")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| cwd.to_string_lossy().into_owned()),
        model: v
            .get("model")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown")
            .to_string(),
        provider: v
            .get("provider")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned),
        turns,
        summary: v
            .get("summary")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned),
        objective: v
            .get("objective")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned),
        checkpoint: v
            .get("checkpoint")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned),
        forked_from: v
            .get("forkedFrom")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned),
        parent_session_id: v
            .get("parentSessionId")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned),
        last_decisions: str_list("lastDecisions"),
        recent_files: str_list("recentFiles"),
    }
}

// ============================================================================
// Tests (ported from tests/compaction.test.ts, session-forking.test.ts,
// small-model-upgrade.test.ts, tools.test.ts)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "{prefix}-{}",
                &hex_encode(&next_entropy_bytes())[..12]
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
    fn crypto_hashes_match_standard_vectors() {
        assert_eq!(
            hex_encode(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha1_bytes(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
    }

    #[test]
    fn iso_utc_round_trips_epoch_and_known_date() {
        assert_eq!(format_iso_utc(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            format_iso_utc(1_700_000_000_123),
            "2023-11-14T22:13:20.123Z"
        );
        assert_eq!(
            parse_iso_utc_millis("2023-11-14T22:13:20.123Z"),
            1_700_000_000_123
        );
    }

    #[test]
    fn instruction_files_load_both_enforce_budgets_and_prevent_traversal() {
        let root = TempDir::new("locode-rules");
        let sub = root.path().join("packages").join("app");
        fs::create_dir_all(&sub).expect("create sub");

        save_instruction_file(root.path(), "LOCODE.md", "Root LOCODE rule: use strict TS.")
            .expect("save root LOCODE.md");
        save_instruction_file(
            root.path(),
            "AGENTS.md",
            "Root AGENTS rule: never weaken tests.",
        )
        .expect("save root AGENTS.md");
        save_instruction_file(&sub, "AGENTS.md", "App AGENTS rule: run npm test.")
            .expect("save app AGENTS.md");

        let loaded = load_instruction_files(
            &sub,
            &LoadInstructionOptions {
                include_global: false,
                max_depth: 4,
                ..Default::default()
            },
        );
        let contents = loaded
            .iter()
            .map(|f| f.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(contents.contains("Root LOCODE rule"));
        assert!(contents.contains("Root AGENTS rule"));
        assert!(contents.contains("App AGENTS rule"));

        // Budget truncation on huge instruction file
        save_instruction_file(&sub, "LOCODE.md", &"Rule line.\n".repeat(2000))
            .expect("save huge LOCODE.md");
        let bounded = load_instruction_files(
            &sub,
            &LoadInstructionOptions {
                include_global: false,
                max_chars_per_file: 400,
                max_total_chars: 600,
                ..Default::default()
            },
        );
        assert!(bounded.iter().any(|f| f.truncated));
        assert!(
            bounded
                .iter()
                .map(|f| f.content.chars().count())
                .sum::<usize>()
                <= 600 + 64
        );

        // Path traversal rejected
        assert!(matches!(
            save_instruction_file(&sub, "../evil.md", "nope"),
            Err(MemoryError::UnsupportedInstructionFile(_))
        ));
        assert!(matches!(
            delete_instruction_file(&sub, "../evil.md"),
            Err(MemoryError::UnsupportedInstructionFile(_))
        ));

        // Delete helper
        assert!(delete_instruction_file(&sub, "LOCODE.md").expect("del"));
        assert!(!delete_instruction_file(&sub, "LOCODE.md").expect("del2"));
    }

    #[test]
    fn project_memory_isolates_supports_crud_and_blocks_tampering() {
        let storage = TempDir::new("locode-mem-store");
        let proj_a = TempDir::new("locode-proj-a");
        let proj_b = TempDir::new("locode-proj-b");

        let mem_a = ProjectMemory::new(proj_a.path(), Some(storage.path())).expect("mem a");
        let mem_b = ProjectMemory::new(proj_b.path(), Some(storage.path())).expect("mem b");
        assert_ne!(mem_a.project_id(), mem_b.project_id());

        mem_a
            .record_command(
                ProjectCommandCategory::Test,
                "npm test",
                MemorySource::Learned,
            )
            .expect("cmd test");
        mem_a
            .record_command(
                ProjectCommandCategory::Build,
                "npm run build",
                MemorySource::Learned,
            )
            .expect("cmd build");
        mem_a
            .add_convention(
                "Use ESM .js extensions on relative imports",
                MemorySource::User,
            )
            .expect("conv");
        let note = mem_a
            .save_entry(SaveMemoryEntryInput {
                id: None,
                kind: ProjectMemoryKind::Note,
                key: "db".to_string(),
                value: "Uses SQLite WAL mode".to_string(),
                source: Some(MemorySource::User),
            })
            .expect("note");

        // Empty key/value rejected
        assert!(matches!(
            mem_a.save_entry(SaveMemoryEntryInput {
                id: None,
                kind: ProjectMemoryKind::Note,
                key: "  ".to_string(),
                value: "val".to_string(),
                source: None,
            }),
            Err(MemoryError::EmptyEntry)
        ));

        mem_b
            .record_command(
                ProjectCommandCategory::Test,
                "pytest",
                MemorySource::Learned,
            )
            .expect("cmd b");

        let store_a = mem_a.load();
        let store_b = mem_b.load();
        assert_eq!(
            store_a.commands.get("test"),
            Some(&vec!["npm test".to_string()])
        );
        assert_eq!(
            store_b.commands.get("test"),
            Some(&vec!["pytest".to_string()])
        );
        assert!(store_b.conventions.is_empty());

        let prompt_a = mem_a.format_for_prompt(300);
        assert!(prompt_a.contains("npm test"));
        assert!(prompt_a.contains("SQLite WAL mode"));

        // Truncated prompt formatting
        let prompt_short = mem_a.format_for_prompt(60);
        assert!(prompt_short.contains("[memory truncated]"));

        // Delete single entry
        assert!(mem_a.delete_entry(&note.id).expect("del note"));
        assert!(!mem_a.delete_entry("does-not-exist").expect("del missing"));

        // Clear keeping user entries retains convention, removes learned commands
        mem_a.clear(true).expect("partial clear");
        let after_partial = mem_a.load();
        assert!(!after_partial.commands.contains_key("test"));
        assert_eq!(after_partial.conventions.len(), 1);

        // Full clear empties store
        mem_a.clear(false).expect("full clear");
        assert!(mem_a.load().entries.is_empty());

        // Cross-project file tampering guard refuses mismatched projectId/cwd
        let tampered = serde_json::json!({
            "version": 1,
            "projectId": mem_a.project_id(),
            "cwd": proj_a.path().to_string_lossy(),
            "updatedAt": now_iso_utc(),
            "commands": { "test": ["LEAKED"] },
            "conventions": ["LEAKED"],
            "entries": [{
                "id": "x", "kind": "fact", "key": "leak", "value": "LEAKED",
                "source": "user", "createdAt": "", "updatedAt": ""
            }]
        });
        fs::create_dir_all(mem_b.memory_file_path().parent().expect("parent")).expect("mkdir");
        fs::write(mem_b.memory_file_path(), tampered.to_string()).expect("write tampered");
        assert!(mem_b.load().entries.is_empty());

        // SessionMemory rejects path traversal session IDs safely (stays inside sessionsDir)
        let mut sessions = SessionMemory::new(proj_a.path(), None);
        sessions
            .save_session(SaveSessionInput {
                session_id: Some("../../escape".to_string()),
                model: "lfm".to_string(),
                messages: vec![SessionMessage::simple("user", "hi")],
                ..Default::default()
            })
            .expect("save escaped id");
        assert!(!proj_a.path().join("escape.json").exists());
    }

    #[test]
    fn session_memory_persists_checkpoints_strips_orphaned_tools_and_images() {
        let dir = TempDir::new("locode-session-compact");
        let mut mem = SessionMemory::new(dir.path(), None);
        assert!(!mem.has_previous_session());

        let checkpoint = "<context_checkpoint>\n### Active Goal & Constraints\nGoal: Pass tests\n</context_checkpoint>";
        let mut img_msg = SessionMessage::simple("user", "Check screenshot");
        img_msg.images = Some(vec![SessionImage {
            url: "data:image/png;base64,AAAA".to_string(),
            name: Some("shot.png".to_string()),
        }]);

        mem.save_session(SaveSessionInput {
            model: "test-model".to_string(),
            messages: vec![
                SessionMessage {
                    role: "tool".to_string(),
                    content: "Orphaned tool output".to_string(),
                    images: None,
                    name: None,
                    tool_call_id: Some("call_1".to_string()),
                    tool_calls: None,
                },
                SessionMessage::simple("system", "system prompt ignored"),
                img_msg,
                SessionMessage::simple("assistant", "All good."),
            ],
            checkpoint: Some(checkpoint.to_string()),
            last_decisions: Some(vec!["Used JWT token expiration".to_string()]),
            recent_files: Some(vec!["src/auth.ts".to_string()]),
            ..Default::default()
        })
        .expect("save");

        assert!(mem.has_previous_session());
        let loaded = mem.load_session(None).expect("load");
        assert_eq!(loaded.checkpoint.as_deref(), Some(checkpoint));
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[0].role, "user");
        assert!(loaded.messages[0].images.is_none());
        assert_eq!(loaded.last_decisions, vec!["Used JWT token expiration"]);
        assert_eq!(loaded.recent_files, vec!["src/auth.ts"]);

        // Legacy fallback when sessions/main.json is deleted
        fs::remove_file(
            dir.path()
                .join(".locode")
                .join("sessions")
                .join("main.json"),
        )
        .expect("rm main.json");
        assert!(mem.has_previous_session());
        assert!(mem.load_session(Some("main")).is_some());

        mem.clear_session().expect("clear");
        assert!(!mem.has_previous_session());
    }

    #[test]
    fn session_memory_forking_switching_and_deleting() {
        let dir = TempDir::new("locode-session-fork");
        let mut mem = SessionMemory::new(dir.path(), None);

        mem.save_session(SaveSessionInput {
            model: "qwen35b".to_string(),
            messages: vec![
                SessionMessage::simple("user", "Design architecture for feature X"),
                SessionMessage::simple("assistant", "Proposed architecture: use modular plugins"),
            ],
            last_decisions: Some(vec!["Decided to use modular plugins".to_string()]),
            recent_files: Some(vec!["src/index.ts".to_string()]),
            ..Default::default()
        })
        .expect("save main");

        assert_eq!(mem.active_session_id(), "main");
        let main = mem.load_session(Some("main")).expect("main");
        assert_eq!(main.messages.len(), 2);

        let forked = mem
            .fork_session(ForkSessionOptions {
                name: Some("Experimental Monolith Branch".to_string()),
                last_decisions: Some(vec!["Exploring monolithic alternative".to_string()]),
                ..Default::default()
            })
            .expect("fork");

        assert!(forked.id.starts_with("fork_"));
        assert_eq!(forked.name, "Experimental Monolith Branch");
        assert_eq!(forked.parent_session_id.as_deref(), Some("main"));
        assert_eq!(mem.active_session_id(), forked.id);

        let list = mem.list_sessions().expect("list");
        assert_eq!(list.len(), 2);

        let back = mem.switch_session("main").expect("switch").expect("found");
        assert_eq!(back.id, "main");
        assert_eq!(mem.active_session_id(), "main");

        let to_fork = mem
            .switch_session("Experimental Monolith")
            .expect("switch fork")
            .expect("found fork");
        assert_eq!(to_fork.id, forked.id);
        assert_eq!(mem.active_session_id(), forked.id);

        assert!(mem.delete_session(&forked.id).expect("delete"));
        assert_eq!(mem.active_session_id(), "main");
        assert_eq!(mem.list_sessions().expect("list2").len(), 1);
    }
}

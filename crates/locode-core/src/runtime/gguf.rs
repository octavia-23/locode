//! Bounds-checked GGUF v2/v3 binary header, metadata, split-shard, and tensor parser.
//!
//! Faithful port of `desktop/gguf.ts`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::runtime::tensors::{measure_tensors, merge_layouts, TensorHeaderReader, TensorLayout};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MIN_SUPPORTED_VERSION: u32 = 2;
const MAX_SUPPORTED_VERSION: u32 = 3;
const MAX_TOLERATED_VERSION: u32 = 10;
const HEADER_MIN_BYTES: u64 = 24;
const DEFAULT_MAX_KV_ENTRIES: u64 = 2048;
const DEFAULT_MAX_SCAN_BYTES: u64 = 64 * 1024 * 1024;
const MAX_KEY_BYTES: usize = 1024;
const MAX_STRING_VALUE_BYTES: usize = 16 * 1024 * 1024;
const MAX_HEADER_COUNT: u64 = 10_000_000;
const MAX_ARRAY_SKIP_COUNT: u64 = 500_000;
const MAX_RECURRENT_LAYER_COUNT: u64 = 8_192;
const MAX_SPLIT_SHARD_MERGE: u32 = 128;
const BUFFER_SIZE: usize = 64 * 1024;

// GGUF metadata value type IDs (spec v2/v3)
const TYPE_UINT8: u32 = 0;
const TYPE_INT8: u32 = 1;
const TYPE_UINT16: u32 = 2;
const TYPE_INT16: u32 = 3;
const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_FLOAT32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;
const TYPE_FLOAT64: u32 = 12;

static SPLIT_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(.*)-(\d{5})-of-(\d{5})\.gguf$").expect("static regex"));
static MMPROJ_NAME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:^|[-_.])mmproj(?:[-_.]|$)").expect("static regex"));
static CAPTURED_ARCH_SUFFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\.(block_count|context_length|embedding_length|feed_forward_length|expert_count|expert_used_count|expert_feed_forward_length|expert_shared_count|expert_shared_feed_forward_length|leading_dense_block_count|attention\.head_count|attention\.head_count_kv|attention\.key_length|attention\.value_length|attention\.full_attention_interval|attention\.sliding_window)$",
    )
    .expect("static regex")
});

/// Typed GGUF metadata value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GgufMetadataValue {
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
}

impl GgufMetadataValue {
    fn as_positive_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) if v > 0 => Some(v),
            Self::I64(v) if v > 0 => Some(v as u64),
            Self::F64(v) if v.is_finite() && v > 0.0 => Some(v as u64),
            _ => None,
        }
    }

    fn as_non_negative_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::F64(v) if v.is_finite() && v >= 0.0 => Some(v as u64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Split-shard metadata parsed from filenames or GGUF `split.*` keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufSplitInfo {
    pub index: u32,
    pub count: u32,
    pub is_primary: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tensors: Option<u64>,
    pub missing_shards: Vec<String>,
    pub shard_sizes: Vec<u64>,
    pub total_shard_size: u64,
}

/// Parsed split-shard filename components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitFileName {
    pub prefix: String,
    pub index: u32,
    pub count: u32,
}

/// Extracted architecture details from GGUF metadata and tensor layout.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufArchitectureInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_type: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feed_forward_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_head_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_head_count_kv: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_layer_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recurrent_layer_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swa_layer_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_attention_layer_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_used_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_feed_forward_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_shared_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_shared_feed_forward_length: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leading_dense_block_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<TensorLayout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eager_table: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_moe: Option<bool>,
    pub is_mmproj: bool,
}

/// Complete inspection result for a GGUF file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufInfo {
    pub path: String,
    pub file_size: u64,
    pub magic: String,
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub metadata: BTreeMap<String, GgufMetadataValue>,
    pub metadata_entries_read: u64,
    pub metadata_truncated: bool,
    pub arch: GgufArchitectureInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<GgufSplitInfo>,
}

/// Validation result matching `GGUFValidationResult` in TS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufValidationResult {
    pub valid: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub info: Option<GgufInfo>,
}

/// Options controlling [`inspect_gguf`] and [`validate_gguf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufInspectOptions {
    pub check_shards: bool,
    pub max_kv_entries: u64,
    pub max_scan_bytes: u64,
    pub allow_minimal_header: bool,
}

impl Default for GgufInspectOptions {
    fn default() -> Self {
        Self {
            check_shards: true,
            max_kv_entries: DEFAULT_MAX_KV_ENTRIES,
            max_scan_bytes: DEFAULT_MAX_SCAN_BYTES,
            allow_minimal_header: false,
        }
    }
}

/// Errors produced when reading or validating a GGUF file.
#[derive(Debug, Error)]
pub enum GgufError {
    #[error("{0}")]
    Corrupt(String),
    #[error("{0}")]
    ScanLimit(String),
    #[error("I/O error reading GGUF: {0}")]
    Io(#[from] std::io::Error),
}

/// Returns true if a path ends with `.gguf` (ASCII case-insensitive).
pub fn has_gguf_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Returns true if a filename looks like a vision projector (`mmproj`) GGUF.
pub fn is_mmproj_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    has_gguf_extension(path) && MMPROJ_NAME_RE.is_match(name)
}

/// Parses split-shard filenames matching `*-NNNNN-of-MMMMM.gguf`.
pub fn parse_split_file_name(path: &Path) -> Option<SplitFileName> {
    let name = path.file_name()?.to_str()?;
    let caps = SPLIT_NAME_RE.captures(name)?;
    let prefix = caps.get(1)?.as_str().to_string();
    let index = caps.get(2)?.as_str().parse::<u32>().ok()?;
    let count = caps.get(3)?.as_str().parse::<u32>().ok()?;
    if count < 2 || index < 1 || index > count {
        return None;
    }
    Some(SplitFileName {
        prefix,
        index,
        count,
    })
}

fn scalar_size(value_type: u32) -> Option<u64> {
    match value_type {
        TYPE_UINT8 | TYPE_INT8 | TYPE_BOOL => Some(1),
        TYPE_UINT16 | TYPE_INT16 => Some(2),
        TYPE_UINT32 | TYPE_INT32 | TYPE_FLOAT32 => Some(4),
        TYPE_UINT64 | TYPE_INT64 | TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn should_capture_key(key: &str) -> bool {
    key.starts_with("general.")
        || key.starts_with("split.")
        || key.starts_with("clip.")
        || CAPTURED_ARCH_SUFFIX_RE.is_match(key)
}

struct BufferedFileReader {
    file: File,
    file_size: u64,
    max_scan_bytes: u64,
    buf: Vec<u8>,
    buf_start: u64,
    buf_len: usize,
    pos: u64,
}

impl BufferedFileReader {
    fn new(file: File, file_size: u64, max_scan_bytes: u64, start_pos: u64) -> Self {
        Self {
            file,
            file_size,
            max_scan_bytes,
            buf: vec![0_u8; BUFFER_SIZE],
            buf_start: 0,
            buf_len: 0,
            pos: start_pos,
        }
    }

    fn ensure_can_read(&self, n: u64) -> Result<(), GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| GgufError::Corrupt("Invalid length field in GGUF metadata.".into()))?;
        if end > self.file_size {
            return Err(GgufError::Corrupt(format!(
                "Truncated GGUF metadata (needed {n} bytes at offset {}, file size {}).",
                self.pos, self.file_size
            )));
        }
        if end > self.max_scan_bytes {
            return Err(GgufError::ScanLimit("Metadata scan limit reached.".into()));
        }
        Ok(())
    }

    fn fill(&mut self, at: u64) -> Result<(), GgufError> {
        let remaining = (self.file_size.saturating_sub(at)).min(self.buf.len() as u64) as usize;
        if remaining == 0 {
            self.buf_start = at;
            self.buf_len = 0;
            return Ok(());
        }
        self.file.seek(SeekFrom::Start(at))?;
        let n = self.file.read(&mut self.buf[..remaining])?;
        if n == 0 {
            return Err(GgufError::Corrupt(format!(
                "Unexpected EOF reading GGUF at offset {at}."
            )));
        }
        self.buf_start = at;
        self.buf_len = n;
        Ok(())
    }

    fn read_bytes(&mut self, n: usize) -> Result<Vec<u8>, GgufError> {
        let n_u64 = n as u64;
        self.ensure_can_read(n_u64)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let buf_end = self.buf_start.saturating_add(self.buf_len as u64);
        if self.pos >= self.buf_start && self.pos.saturating_add(n_u64) <= buf_end {
            let start = (self.pos - self.buf_start) as usize;
            let slice = self.buf[start..start + n].to_vec();
            self.pos += n_u64;
            return Ok(slice);
        }
        if n > self.buf.len() / 2 {
            let mut out = vec![0_u8; n];
            self.file.seek(SeekFrom::Start(self.pos))?;
            self.file.read_exact(&mut out).map_err(|_| {
                GgufError::Corrupt(format!(
                    "Unexpected EOF reading GGUF at offset {}.",
                    self.pos
                ))
            })?;
            self.pos += n_u64;
            return Ok(out);
        }
        let mut out = vec![0_u8; n];
        let mut copied = 0;
        while copied < n {
            let cur_end = self.buf_start.saturating_add(self.buf_len as u64);
            if self.pos < self.buf_start || self.pos >= cur_end {
                self.fill(self.pos)?;
            }
            let avail = (self.buf_start + self.buf_len as u64 - self.pos) as usize;
            let take = avail.min(n - copied);
            let start = (self.pos - self.buf_start) as usize;
            out[copied..copied + take].copy_from_slice(&self.buf[start..start + take]);
            self.pos += take as u64;
            copied += take;
        }
        Ok(out)
    }

    fn skip(&mut self, n: u64) -> Result<(), GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| GgufError::Corrupt("Invalid skip length in GGUF metadata.".into()))?;
        if end > self.file_size {
            return Err(GgufError::Corrupt(format!(
                "Truncated GGUF metadata while skipping {n} bytes at offset {} (file size {}).",
                self.pos, self.file_size
            )));
        }
        self.pos = end;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.read_bytes(1)?[0] as i8)
    }

    fn read_u16_le(&mut self) -> Result<u16, GgufError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16_le(&mut self) -> Result<i16, GgufError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i32_le(&mut self) -> Result<i32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_le(&mut self) -> Result<f32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i64_le(&mut self) -> Result<i64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f64_le(&mut self) -> Result<f64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

impl TensorHeaderReader for BufferedFileReader {
    type Error = GgufError;

    fn position(&self) -> u64 {
        self.pos
    }

    fn read_string(
        &mut self,
        max_bytes: usize,
        capture: bool,
    ) -> Result<Option<String>, GgufError> {
        let len = self.read_u64_le()?;
        if len > max_bytes as u64 || len > self.file_size {
            return Err(GgufError::Corrupt(format!(
                "GGUF string length ({len}) exceeds safe bounds."
            )));
        }
        if !capture {
            self.skip(len)?;
            return Ok(None);
        }
        if self.pos.saturating_add(len) > self.max_scan_bytes {
            self.skip(len)?;
            return Ok(None);
        }
        let bytes = self.read_bytes(len as usize)?;
        Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
    }

    fn read_u32_le(&mut self) -> Result<u32, GgufError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_le(&mut self) -> Result<u64, GgufError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn skip_value(
    reader: &mut BufferedFileReader,
    value_type: u32,
    depth: usize,
) -> Result<(), GgufError> {
    if depth > 8 {
        return Err(GgufError::Corrupt(
            "GGUF array nesting exceeds safe limit.".into(),
        ));
    }
    if let Some(size) = scalar_size(value_type) {
        return reader.skip(size);
    }
    if value_type == TYPE_STRING {
        let _ = reader.read_string(MAX_STRING_VALUE_BYTES, false)?;
        return Ok(());
    }
    if value_type == TYPE_ARRAY {
        let elem_type = reader.read_u32_le()?;
        let count = reader.read_u64_le()?;
        if let Some(elem_size) = scalar_size(elem_type) {
            let total = count.checked_mul(elem_size).ok_or_else(|| {
                GgufError::Corrupt("GGUF array byte size overflows safe integer.".into())
            })?;
            return reader.skip(total);
        }
        if elem_type != TYPE_STRING && elem_type != TYPE_ARRAY {
            return Err(GgufError::Corrupt(format!(
                "Unknown GGUF array element type ({elem_type})."
            )));
        }
        if count > MAX_ARRAY_SKIP_COUNT {
            return Err(GgufError::ScanLimit(
                "Skipping oversized non-scalar GGUF metadata array.".into(),
            ));
        }
        for _ in 0..count {
            skip_value(reader, elem_type, depth + 1)?;
        }
        return Ok(());
    }
    Err(GgufError::Corrupt(format!(
        "Unknown GGUF metadata value type ({value_type})."
    )))
}

fn read_scalar_or_string(
    reader: &mut BufferedFileReader,
    value_type: u32,
    capture: bool,
) -> Result<Option<GgufMetadataValue>, GgufError> {
    match value_type {
        TYPE_UINT8 => Ok(Some(GgufMetadataValue::U64(reader.read_u8()? as u64))),
        TYPE_INT8 => Ok(Some(GgufMetadataValue::I64(reader.read_i8()? as i64))),
        TYPE_UINT16 => Ok(Some(GgufMetadataValue::U64(reader.read_u16_le()? as u64))),
        TYPE_INT16 => Ok(Some(GgufMetadataValue::I64(reader.read_i16_le()? as i64))),
        TYPE_UINT32 => Ok(Some(GgufMetadataValue::U64(reader.read_u32_le()? as u64))),
        TYPE_INT32 => Ok(Some(GgufMetadataValue::I64(reader.read_i32_le()? as i64))),
        TYPE_FLOAT32 => Ok(Some(GgufMetadataValue::F64(reader.read_f32_le()? as f64))),
        TYPE_BOOL => {
            let b = reader.read_u8()?;
            if b > 1 {
                return Err(GgufError::Corrupt(format!(
                    "Invalid GGUF boolean byte ({b})."
                )));
            }
            Ok(Some(GgufMetadataValue::Bool(b == 1)))
        }
        TYPE_STRING => Ok(reader
            .read_string(MAX_STRING_VALUE_BYTES, capture)?
            .map(GgufMetadataValue::String)),
        TYPE_UINT64 => Ok(Some(GgufMetadataValue::U64(reader.read_u64_le()?))),
        TYPE_INT64 => Ok(Some(GgufMetadataValue::I64(reader.read_i64_le()?))),
        TYPE_FLOAT64 => Ok(Some(GgufMetadataValue::F64(reader.read_f64_le()?))),
        TYPE_ARRAY => {
            skip_value(reader, TYPE_ARRAY, 0)?;
            Ok(None)
        }
        _ => Err(GgufError::Corrupt(format!(
            "Unknown GGUF metadata value type ({value_type})."
        ))),
    }
}

fn extract_architecture(
    file_path: &Path,
    metadata: &BTreeMap<String, GgufMetadataValue>,
) -> GgufArchitectureInfo {
    let architecture = metadata
        .get("general.architecture")
        .and_then(GgufMetadataValue::as_str)
        .map(str::to_string);
    let get_num = |suffix: &str| -> Option<u64> {
        let arch = architecture.as_deref()?;
        let key = format!("{arch}.{suffix}");
        metadata
            .get(&key)
            .and_then(GgufMetadataValue::as_positive_u64)
    };
    let has_clip_keys = metadata.keys().any(|k| k.starts_with("clip."));
    let is_mmproj =
        architecture.as_deref() == Some("clip") || has_clip_keys || is_mmproj_file(file_path);
    let expert_count = get_num("expert_count");
    let is_moe = expert_count.map(|c| c > 1);

    GgufArchitectureInfo {
        architecture: architecture.clone(),
        name: metadata
            .get("general.name")
            .and_then(GgufMetadataValue::as_str)
            .map(str::to_string),
        file_type: metadata
            .get("general.file_type")
            .and_then(GgufMetadataValue::as_non_negative_u64),
        block_count: get_num("block_count"),
        context_length: get_num("context_length"),
        embedding_length: get_num("embedding_length"),
        feed_forward_length: get_num("feed_forward_length"),
        attention_head_count: get_num("attention.head_count"),
        attention_head_count_kv: get_num("attention.head_count_kv"),
        key_length: get_num("attention.key_length"),
        value_length: get_num("attention.value_length"),
        attention_layer_count: metadata
            .get("_locode.attention_layer_count")
            .and_then(GgufMetadataValue::as_positive_u64),
        recurrent_layer_count: metadata
            .get("_locode.recurrent_layer_count")
            .and_then(GgufMetadataValue::as_positive_u64),
        sliding_window: get_num("attention.sliding_window"),
        swa_layer_count: metadata
            .get("_locode.swa_layer_count")
            .and_then(GgufMetadataValue::as_positive_u64),
        full_attention_layer_count: metadata
            .get("_locode.full_attention_layer_count")
            .and_then(GgufMetadataValue::as_non_negative_u64),
        expert_count,
        expert_used_count: get_num("expert_used_count"),
        expert_feed_forward_length: get_num("expert_feed_forward_length"),
        expert_shared_count: get_num("expert_shared_count"),
        expert_shared_feed_forward_length: get_num("expert_shared_feed_forward_length"),
        leading_dense_block_count: get_num("leading_dense_block_count"),
        layout: None,
        eager_table: None,
        is_moe,
        is_mmproj,
    }
}

fn resolve_split_info(
    file_path: &Path,
    file_size: u64,
    metadata: &BTreeMap<String, GgufMetadataValue>,
    check_shards: bool,
) -> Option<GgufSplitInfo> {
    let name_split = parse_split_file_name(file_path);
    let meta_index = metadata.get("split.no").and_then(|v| match *v {
        GgufMetadataValue::U64(n) => Some(n.saturating_add(1) as u32),
        GgufMetadataValue::I64(n) if n >= 0 => Some((n as u64).saturating_add(1) as u32),
        _ => None,
    });
    let meta_count = metadata.get("split.count").and_then(|v| match *v {
        GgufMetadataValue::U64(n) if n >= 2 => Some(n as u32),
        GgufMetadataValue::I64(n) if n >= 2 => Some(n as u32),
        _ => None,
    });

    if name_split.is_none() && meta_count.is_none() {
        return None;
    }

    let index = name_split
        .as_ref()
        .map(|s| s.index)
        .or(meta_index)
        .unwrap_or(1);
    let count = name_split
        .as_ref()
        .map(|s| s.count)
        .or(meta_count)
        .unwrap_or(1);
    let total_tensors = metadata
        .get("split.tensors.count")
        .and_then(GgufMetadataValue::as_positive_u64);

    let mut missing_shards = Vec::new();
    let mut shard_sizes = Vec::new();
    let mut total_shard_size = 0_u64;

    if check_shards {
        if let Some(split) = name_split.as_ref().filter(|s| s.count >= 2) {
            if let Some(dir) = file_path.parent() {
                for i in 1..=split.count {
                    let shard_name = format!("{}-{i:05}-of-{:05}.gguf", split.prefix, split.count);
                    if i == split.index {
                        shard_sizes.push(file_size);
                        total_shard_size = total_shard_size.saturating_add(file_size);
                        continue;
                    }
                    let shard_path = dir.join(&shard_name);
                    match fs::metadata(&shard_path) {
                        Ok(meta) if meta.is_file() && meta.len() > 0 => {
                            shard_sizes.push(meta.len());
                            total_shard_size = total_shard_size.saturating_add(meta.len());
                        }
                        _ => {
                            missing_shards.push(shard_name);
                            shard_sizes.push(0);
                        }
                    }
                }
            }
        } else {
            shard_sizes.push(file_size);
            total_shard_size = file_size;
        }
    } else {
        shard_sizes.push(file_size);
        total_shard_size = file_size;
    }

    Some(GgufSplitInfo {
        index,
        count,
        is_primary: index == 1,
        total_tensors,
        missing_shards,
        shard_sizes,
        total_shard_size,
    })
}

/// Inspects a GGUF file's header, metadata, split shards, and tensor layout.
pub fn inspect_gguf(file_path: &Path, options: GgufInspectOptions) -> Result<GgufInfo, GgufError> {
    if !has_gguf_extension(file_path) {
        return Err(GgufError::Corrupt("Choose a GGUF file.".into()));
    }
    let file_meta = fs::metadata(file_path)?;
    if !file_meta.is_file() {
        return Err(GgufError::Corrupt(
            "Selected model path is not a file.".into(),
        ));
    }
    let file_size = file_meta.len();
    if file_size < 8 {
        return Err(GgufError::Corrupt(
            "Invalid or truncated GGUF file (smaller than 8-byte header).".into(),
        ));
    }

    let mut file = File::open(file_path)?;
    let head_len = (HEADER_MIN_BYTES.min(file_size)) as usize;
    let mut header = vec![0_u8; head_len];
    let bytes_read = file.read(&mut header)?;
    if bytes_read < 8 {
        return Err(GgufError::Corrupt(
            "Invalid or truncated GGUF header.".into(),
        ));
    }

    let magic_bytes = &header[0..4];
    let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    if magic_bytes != GGUF_MAGIC
        || !(MIN_SUPPORTED_VERSION..=MAX_TOLERATED_VERSION).contains(&version)
    {
        return Err(GgufError::Corrupt(
            "Invalid or unsupported GGUF header.".into(),
        ));
    }
    let magic = String::from_utf8_lossy(magic_bytes).into_owned();

    if bytes_read < HEADER_MIN_BYTES as usize {
        if options.allow_minimal_header {
            let empty = BTreeMap::new();
            let split = resolve_split_info(file_path, file_size, &empty, options.check_shards);
            return Ok(GgufInfo {
                path: file_path.to_string_lossy().into_owned(),
                file_size,
                magic,
                version,
                tensor_count: 0,
                kv_count: 0,
                metadata: empty.clone(),
                metadata_entries_read: 0,
                metadata_truncated: true,
                arch: extract_architecture(file_path, &empty),
                split,
            });
        }
        return Err(GgufError::Corrupt(format!(
            "Truncated GGUF header (expected at least {HEADER_MIN_BYTES} bytes, got {bytes_read})."
        )));
    }

    let tensor_count = u64::from_le_bytes([
        header[8], header[9], header[10], header[11], header[12], header[13], header[14],
        header[15],
    ]);
    let kv_count = u64::from_le_bytes([
        header[16], header[17], header[18], header[19], header[20], header[21], header[22],
        header[23],
    ]);
    if tensor_count > MAX_HEADER_COUNT || kv_count > MAX_HEADER_COUNT {
        return Err(GgufError::Corrupt(
            "Corrupt GGUF header counts (file may be damaged).".into(),
        ));
    }

    let mut metadata = BTreeMap::new();
    let mut entries_read = 0_u64;
    let mut truncated = false;
    let mut layout: Option<TensorLayout> = None;

    if kv_count > 0 || tensor_count > 0 {
        let mut reader =
            BufferedFileReader::new(file, file_size, options.max_scan_bytes, HEADER_MIN_BYTES);
        let limit = kv_count.min(options.max_kv_entries);

        let parse_res: Result<(), GgufError> = (|| {
            for i in 0..limit {
                let key = reader
                    .read_string(MAX_KEY_BYTES, true)?
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| {
                        GgufError::Corrupt(format!(
                            "Empty metadata key at index {i} in GGUF header."
                        ))
                    })?;
                let value_type = reader.read_u32_le()?;

                if (key.ends_with(".attention.recurrent_layers")
                    || key.ends_with(".attention.sliding_window_pattern"))
                    && value_type == TYPE_ARRAY
                {
                    let is_swa_pattern = key.ends_with(".attention.sliding_window_pattern");
                    let elem_type = reader.read_u32_le()?;
                    let count = reader.read_u64_le()?;
                    if elem_type == TYPE_BOOL && count > 0 && count <= MAX_RECURRENT_LAYER_COUNT {
                        let bytes = reader.read_bytes(count as usize)?;
                        let mut true_count = 0_u64;
                        let mut false_count = 0_u64;
                        for flag in bytes {
                            if flag > 1 {
                                return Err(GgufError::Corrupt(format!(
                                    "Invalid GGUF boolean byte ({flag}) in {key}."
                                )));
                            }
                            if flag == 1 {
                                true_count += 1;
                            } else {
                                false_count += 1;
                            }
                        }
                        if is_swa_pattern {
                            metadata.insert(
                                "_locode.swa_layer_count".to_string(),
                                GgufMetadataValue::U64(true_count),
                            );
                            metadata.insert(
                                "_locode.full_attention_layer_count".to_string(),
                                GgufMetadataValue::U64(false_count),
                            );
                        } else {
                            metadata.insert(
                                "_locode.recurrent_layer_count".to_string(),
                                GgufMetadataValue::U64(true_count),
                            );
                            metadata.insert(
                                "_locode.attention_layer_count".to_string(),
                                GgufMetadataValue::U64(false_count),
                            );
                        }
                    } else if let Some(elem_size) = scalar_size(elem_type) {
                        let total = count.checked_mul(elem_size).ok_or_else(|| {
                            GgufError::Corrupt(
                                "GGUF array byte size overflows safe integer.".into(),
                            )
                        })?;
                        reader.skip(total)?;
                    } else {
                        if elem_type != TYPE_STRING && elem_type != TYPE_ARRAY {
                            return Err(GgufError::Corrupt(format!(
                                "Unknown GGUF array element type ({elem_type})."
                            )));
                        }
                        if count > MAX_ARRAY_SKIP_COUNT {
                            return Err(GgufError::ScanLimit(
                                "Skipping oversized non-scalar GGUF metadata array.".into(),
                            ));
                        }
                        for _ in 0..count {
                            skip_value(&mut reader, elem_type, 1)?;
                        }
                    }
                    entries_read += 1;
                    continue;
                }

                if should_capture_key(&key) {
                    if let Some(value) = read_scalar_or_string(&mut reader, value_type, true)? {
                        metadata.insert(key, value);
                    }
                } else {
                    skip_value(&mut reader, value_type, 0)?;
                }
                entries_read += 1;
            }

            if kv_count > options.max_kv_entries {
                truncated = true;
            }

            if !truncated && tensor_count > 0 && reader.position() < file_size {
                let alignment = metadata
                    .get("general.alignment")
                    .and_then(GgufMetadataValue::as_positive_u64)
                    .unwrap_or(32);
                layout = match measure_tensors(&mut reader, tensor_count, file_size, alignment) {
                    Ok(measured) => measured,
                    Err(GgufError::Corrupt(_)) | Err(GgufError::ScanLimit(_)) => None,
                    Err(other) => return Err(other),
                };
            }
            Ok(())
        })();

        match parse_res {
            Ok(()) => {}
            Err(GgufError::ScanLimit(_)) => truncated = true,
            Err(err) => return Err(err),
        }
    }

    let split = resolve_split_info(file_path, file_size, &metadata, options.check_shards);
    if let (Some(split_info), true) = (&split, options.check_shards) {
        if let Some(primary_layout) = layout.take() {
            let mut merged: Option<TensorLayout> = None;
            if let Some(name) = parse_split_file_name(file_path) {
                if split_info.missing_shards.is_empty() && split_info.count <= MAX_SPLIT_SHARD_MERGE
                {
                    if let Some(dir) = file_path.parent() {
                        let mut parts = vec![primary_layout];
                        for i in 1..=split_info.count {
                            if i == split_info.index {
                                continue;
                            }
                            let other = dir.join(format!(
                                "{}-{i:05}-of-{:05}.gguf",
                                name.prefix, split_info.count
                            ));
                            let shard_opts = GgufInspectOptions {
                                check_shards: false,
                                ..options
                            };
                            let Ok(part) = inspect_gguf(&other, shard_opts) else {
                                break;
                            };
                            let Some(part_layout) = part.arch.layout else {
                                break;
                            };
                            parts.push(part_layout);
                        }
                        if parts.len() == split_info.count as usize {
                            merged = Some(merge_layouts(&parts));
                        }
                    }
                }
            }
            if let (Some(total), Some(ref m)) = (split_info.total_tensors, &merged) {
                if m.count != total {
                    merged = None;
                }
            }
            layout = merged;
        }
    }

    let mut arch = extract_architecture(file_path, &metadata);
    arch.layout = layout;

    Ok(GgufInfo {
        path: file_path.to_string_lossy().into_owned(),
        file_size,
        magic,
        version,
        tensor_count,
        kv_count,
        metadata,
        metadata_entries_read: entries_read,
        metadata_truncated: truncated,
        arch,
        split,
    })
}

/// Validates a GGUF file and returns structured errors and warnings.
pub fn validate_gguf(file_path: &Path, options: GgufInspectOptions) -> GgufValidationResult {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    let info = match inspect_gguf(file_path, options) {
        Ok(info) => info,
        Err(err) => {
            return GgufValidationResult {
                valid: false,
                errors: vec![err.to_string()],
                warnings,
                info: None,
            };
        }
    };

    if info.version > MAX_SUPPORTED_VERSION {
        warnings.push(format!(
            "GGUF format version {} is newer than v{MAX_SUPPORTED_VERSION}; engine compatibility may vary.",
            info.version
        ));
    }

    if let Some(split) = &info.split {
        if !split.is_primary {
            errors.push(format!(
                "This is split GGUF shard {} of {}. Select shard 1 (00001-of-{:05}) to load the model.",
                split.index, split.count, split.count
            ));
        }
        if !split.missing_shards.is_empty() {
            errors.push(format!(
                "Missing split GGUF shard(s): {}. Download all parts into the same folder.",
                split.missing_shards.join(", ")
            ));
        }
    }

    if info.tensor_count == 0 && !info.metadata_truncated && info.file_size >= HEADER_MIN_BYTES {
        warnings
            .push("GGUF header reports 0 tensors; file may be metadata-only or incomplete.".into());
    }

    if info.metadata_truncated {
        warnings.push(
            "GGUF metadata scan stopped early due to size limit; memory estimate uses partial metadata."
                .into(),
        );
    }

    GgufValidationResult {
        valid: errors.is_empty(),
        errors,
        warnings,
        info: Some(info),
    }
}

/// Validates the 8-byte GGUF magic and version header.
pub fn validate_gguf_header(file_path: &Path, skip_extension_check: bool) -> Result<(), GgufError> {
    if !skip_extension_check && !has_gguf_extension(file_path) {
        return Err(GgufError::Corrupt("Choose a GGUF file.".into()));
    }
    let mut file = File::open(file_path)?;
    let mut header = [0_u8; 8];
    let bytes_read = file.read(&mut header)?;
    if bytes_read < 8 {
        return Err(GgufError::Corrupt(
            "Invalid or unsupported GGUF header.".into(),
        ));
    }
    let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    if &header[0..4] != GGUF_MAGIC
        || !(MIN_SUPPORTED_VERSION..=MAX_TOLERATED_VERSION).contains(&version)
    {
        return Err(GgufError::Corrupt(
            "Invalid or unsupported GGUF header.".into(),
        ));
    }
    Ok(())
}

/// Normalizes a canonicalized path for safe equality/containment comparisons across OSes.
pub(crate) fn normalize_compare_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    if cfg!(windows) {
        stripped.to_ascii_lowercase()
    } else {
        stripped.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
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

    enum KvSpec<'a> {
        Str(&'a str, &'a str),
        U32(&'a str, u32),
        Bool(&'a str, bool),
        U32Arr(&'a str, &'a [u32]),
        StrArr(&'a str, &'a [&'a str]),
        BoolArr(&'a str, &'a [u8]),
    }

    fn gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_gguf(
        magic: &[u8; 4],
        version: u32,
        tensor_count: u64,
        entries: &[KvSpec<'_>],
        trailing: usize,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(magic);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&tensor_count.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for entry in entries {
            match *entry {
                KvSpec::Str(k, v) => {
                    gguf_str(&mut out, k);
                    out.extend_from_slice(&TYPE_STRING.to_le_bytes());
                    gguf_str(&mut out, v);
                }
                KvSpec::U32(k, v) => {
                    gguf_str(&mut out, k);
                    out.extend_from_slice(&TYPE_UINT32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                KvSpec::Bool(k, v) => {
                    gguf_str(&mut out, k);
                    out.extend_from_slice(&TYPE_BOOL.to_le_bytes());
                    out.push(if v { 1 } else { 0 });
                }
                KvSpec::U32Arr(k, arr) => {
                    gguf_str(&mut out, k);
                    out.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
                    out.extend_from_slice(&TYPE_UINT32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for v in arr {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                KvSpec::StrArr(k, arr) => {
                    gguf_str(&mut out, k);
                    out.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
                    out.extend_from_slice(&TYPE_STRING.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        gguf_str(&mut out, s);
                    }
                }
                KvSpec::BoolArr(k, arr) => {
                    gguf_str(&mut out, k);
                    out.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
                    out.extend_from_slice(&TYPE_BOOL.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    out.extend_from_slice(arr);
                }
            }
        }
        out.resize(out.len() + trailing, 0);
        out
    }

    fn tensor_entry(out: &mut Vec<u8>, name: &str, ggml_type: u32, offset: u64) {
        gguf_str(out, name);
        out.extend_from_slice(&1_u32.to_le_bytes()); // dims
        out.extend_from_slice(&16_u64.to_le_bytes()); // elements
        out.extend_from_slice(&ggml_type.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }

    fn shard_file(layer: usize, span: usize) -> Vec<u8> {
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3_u32.to_le_bytes());
        header.extend_from_slice(&3_u64.to_le_bytes());
        header.extend_from_slice(&0_u64.to_le_bytes());
        tensor_entry(
            &mut header,
            &format!("blk.{layer}.ffn_up_exps.weight"),
            12,
            96,
        );
        tensor_entry(
            &mut header,
            &format!("blk.{layer}.ffn_up_shexp.weight"),
            0,
            0,
        );
        tensor_entry(
            &mut header,
            &format!("blk.{layer}.ffn_gate_inp.weight"),
            1,
            64,
        );
        let pad = (32 - (header.len() % 32)) % 32;
        header.resize(header.len() + pad + 96 + span, 0);
        header
    }

    #[test]
    fn parses_v3_architecture_skips_arrays_and_detects_clip_mmproj() {
        let dir = TempDir::new("locode-gguf");
        let file = dir.0.join("Qwen3-Coder-Test.gguf");
        let buf = build_gguf(
            b"GGUF",
            3,
            128,
            &[
                KvSpec::Str("general.architecture", "qwen3moe"),
                KvSpec::Str("general.name", "Qwen3 Coder 30B-A3B"),
                KvSpec::U32("general.file_type", 15),
                KvSpec::StrArr("tokenizer.ggml.tokens", &["<s>", "hello", "world"]),
                KvSpec::U32Arr("tokenizer.ggml.scores", &[1, 2, 3, 4]),
                KvSpec::U32("qwen3moe.block_count", 48),
                KvSpec::U32("qwen3moe.context_length", 262_144),
                KvSpec::U32("qwen3moe.embedding_length", 2048),
                KvSpec::U32("qwen3moe.attention.head_count", 32),
                KvSpec::U32("qwen3moe.attention.head_count_kv", 4),
                KvSpec::U32("qwen3moe.attention.key_length", 128),
                KvSpec::U32("qwen3moe.attention.value_length", 128),
                KvSpec::U32("qwen3moe.expert_count", 128),
                KvSpec::U32("qwen3moe.expert_used_count", 8),
                KvSpec::Bool("general.quantized_flag", true),
            ],
            0,
        );
        fs::write(&file, &buf).expect("write gguf");

        let info = inspect_gguf(&file, GgufInspectOptions::default()).expect("inspect ok");
        assert_eq!(info.magic, "GGUF");
        assert_eq!(info.version, 3);
        assert_eq!(info.tensor_count, 128);
        assert!(!info.metadata_truncated);
        assert_eq!(info.arch.architecture.as_deref(), Some("qwen3moe"));
        assert_eq!(info.arch.name.as_deref(), Some("Qwen3 Coder 30B-A3B"));
        assert_eq!(info.arch.block_count, Some(48));
        assert_eq!(info.arch.context_length, Some(262_144));
        assert_eq!(info.arch.expert_count, Some(128));
        assert_eq!(info.arch.expert_used_count, Some(8));
        assert_eq!(info.arch.is_moe, Some(true));
        assert!(!info.arch.is_mmproj);

        let validation = validate_gguf(&file, GgufInspectOptions::default());
        assert!(validation.valid);
        assert!(validation.errors.is_empty());

        let clip_file = dir.0.join("projector.gguf");
        fs::write(
            &clip_file,
            build_gguf(
                b"GGUF",
                3,
                0,
                &[
                    KvSpec::Str("general.architecture", "clip"),
                    KvSpec::U32("clip.vision.image_size", 336),
                ],
                0,
            ),
        )
        .expect("write clip gguf");
        let clip_info = inspect_gguf(&clip_file, GgufInspectOptions::default()).expect("clip ok");
        assert!(clip_info.arch.is_mmproj);
    }

    #[test]
    fn validates_corrupt_truncated_version_and_split_shards() {
        let dir = TempDir::new("locode-gguf-bad");

        let wrong_ext = dir.0.join("model.bin");
        fs::write(&wrong_ext, b"GGUF").expect("write");
        assert!(!validate_gguf(&wrong_ext, GgufInspectOptions::default()).valid);

        let bad_magic = dir.0.join("bad-magic.gguf");
        fs::write(&bad_magic, build_gguf(b"NOPE", 3, 0, &[], 0)).expect("write");
        assert!(
            validate_gguf(&bad_magic, GgufInspectOptions::default()).errors[0]
                .contains("Invalid or unsupported GGUF header")
        );

        let v1 = dir.0.join("v1.gguf");
        fs::write(&v1, build_gguf(b"GGUF", 1, 0, &[], 0)).expect("write");
        assert!(!validate_gguf(&v1, GgufInspectOptions::default()).valid);

        let short = dir.0.join("short.gguf");
        fs::write(&short, b"GGUF\x03\x00\x00\x00test").expect("write");
        assert!(
            validate_gguf(&short, GgufInspectOptions::default()).errors[0]
                .contains("Truncated GGUF header")
        );
        assert!(
            validate_gguf(
                &short,
                GgufInspectOptions {
                    allow_minimal_header: true,
                    ..Default::default()
                }
            )
            .valid
        );

        let mut corrupt_kv = Vec::new();
        corrupt_kv.extend_from_slice(b"GGUF");
        corrupt_kv.extend_from_slice(&3_u32.to_le_bytes());
        corrupt_kv.extend_from_slice(&10_u64.to_le_bytes());
        corrupt_kv.extend_from_slice(&1_u64.to_le_bytes());
        corrupt_kv.extend_from_slice(&999_999_u64.to_le_bytes());
        let corrupt_kv_path = dir.0.join("corrupt-kv.gguf");
        fs::write(&corrupt_kv_path, corrupt_kv).expect("write");
        assert!(!validate_gguf(&corrupt_kv_path, GgufInspectOptions::default()).valid);

        let bad_count = dir.0.join("bad-count.gguf");
        fs::write(&bad_count, build_gguf(b"GGUF", 3, 50_000_000, &[], 0)).expect("write");
        assert!(
            validate_gguf(&bad_count, GgufInspectOptions::default()).errors[0]
                .contains("Corrupt GGUF header counts")
        );

        let parsed = parse_split_file_name(Path::new("Model-Q4_K_M-00001-of-00002.gguf"))
            .expect("split name");
        assert_eq!(parsed.prefix, "Model-Q4_K_M");
        assert_eq!(parsed.index, 1);
        assert_eq!(parsed.count, 2);

        let shard1 = dir.0.join("Big-00001-of-00002.gguf");
        let shard2 = dir.0.join("Big-00002-of-00002.gguf");
        let b1 = build_gguf(
            b"GGUF",
            3,
            0,
            &[
                KvSpec::Str("general.architecture", "qwen2"),
                KvSpec::U32("split.no", 0),
                KvSpec::U32("split.count", 2),
            ],
            100,
        );
        let b2 = build_gguf(b"GGUF", 3, 0, &[], 250);
        fs::write(&shard1, &b1).expect("write s1");

        let missing = validate_gguf(&shard1, GgufInspectOptions::default());
        assert!(!missing.valid);
        assert!(missing.errors[0].contains("Missing split GGUF shard"));

        fs::write(&shard2, &b2).expect("write s2");
        let complete = validate_gguf(&shard1, GgufInspectOptions::default());
        assert!(complete.valid);
        assert_eq!(
            complete
                .info
                .and_then(|i| i.split)
                .map(|s| s.total_shard_size),
            Some((b1.len() + b2.len()) as u64)
        );

        let non_primary = validate_gguf(&shard2, GgufInspectOptions::default());
        assert!(!non_primary.valid);
        assert!(non_primary.errors[0].contains("Select shard 1"));
    }

    #[test]
    fn extracts_hybrid_recurrent_layers_and_measures_dense_and_split_tensors() {
        let dir = TempDir::new("locode-gguf-tensors");

        // Hybrid recurrent layers
        let flags: Vec<u8> = (0..40).map(|i| if i % 4 == 3 { 0 } else { 1 }).collect();
        let hybrid = dir.0.join("hybrid.gguf");
        fs::write(
            &hybrid,
            build_gguf(
                b"GGUF",
                3,
                0,
                &[
                    KvSpec::Str("general.architecture", "qwen4exp"),
                    KvSpec::U32("qwen4exp.block_count", 40),
                    KvSpec::BoolArr("qwen4exp.attention.recurrent_layers", &flags),
                ],
                0,
            ),
        )
        .expect("write hybrid");
        let h_info = inspect_gguf(&hybrid, GgufInspectOptions::default()).expect("hybrid ok");
        assert_eq!(h_info.arch.attention_layer_count, Some(10));
        assert_eq!(h_info.arch.recurrent_layer_count, Some(30));

        // Dense FFN span measurement
        let mut dense_hdr = Vec::new();
        dense_hdr.extend_from_slice(b"GGUF");
        dense_hdr.extend_from_slice(&3_u32.to_le_bytes());
        dense_hdr.extend_from_slice(&5_u64.to_le_bytes());
        dense_hdr.extend_from_slice(&0_u64.to_le_bytes());
        tensor_entry(&mut dense_hdr, "blk.0.attn_q.weight", 0, 0);
        tensor_entry(&mut dense_hdr, "blk.0.ffn_norm.weight", 0, 64);
        tensor_entry(&mut dense_hdr, "blk.0.ffn_gate.weight", 12, 96);
        tensor_entry(&mut dense_hdr, "blk.0.ffn_up.weight", 12, 224);
        tensor_entry(&mut dense_hdr, "blk.1.ffn_down.weight", 12, 352);
        let pad = (32 - (dense_hdr.len() % 32)) % 32;
        dense_hdr.resize(dense_hdr.len() + pad + 352 + 256, 0);
        let dense_path = dir.0.join("dense.gguf");
        fs::write(&dense_path, dense_hdr).expect("write dense");
        let d_info = inspect_gguf(&dense_path, GgufInspectOptions::default()).expect("dense ok");
        let layout = d_info.arch.layout.expect("dense layout");
        assert_eq!(layout.ffn, Some(vec![256, 256]));
        assert_eq!(layout.groups.get("attention"), Some(&64));
        assert_eq!(layout.groups.get("ffn"), Some(&512));
        assert_eq!(layout.groups.get("other"), Some(&32));
        assert_eq!(layout.experts, 0);

        // Mixed split shard merge
        let s1 = dir.0.join("demo-00001-of-00002.gguf");
        let s2 = dir.0.join("demo-00002-of-00002.gguf");
        fs::write(&s1, shard_file(0, 128)).expect("write s1");
        assert!(inspect_gguf(&s1, GgufInspectOptions::default())
            .expect("inspect s1")
            .arch
            .layout
            .is_none());
        fs::write(&s2, shard_file(1, 384)).expect("write s2");
        let merged = inspect_gguf(&s1, GgufInspectOptions::default())
            .expect("inspect merged")
            .arch
            .layout
            .expect("merged layout");
        assert_eq!(merged.groups.get("shared"), Some(&128));
        assert_eq!(merged.groups.get("router"), Some(&64));
        assert_eq!(merged.groups.get("experts"), Some(&512));
        assert_eq!(merged.routed, vec![128, 384]);
        assert_eq!(merged.bytes, 704);
        assert_eq!(merged.types.get("12"), Some(&512));
    }

    #[test]
    fn extracts_sliding_window_pattern_counts() {
        let dir = TempDir::new("locode-gguf-swa");
        // Matches Spark X2.6 4B: 36 layers, 3:1 SWA:full (27 SWA / 9 full), window 512.
        let pattern: Vec<u8> = (0..36).map(|i| if i % 4 == 3 { 0 } else { 1 }).collect();
        let path = dir.0.join("spark-swa.gguf");
        fs::write(
            &path,
            build_gguf(
                b"GGUF",
                3,
                0,
                &[
                    KvSpec::Str("general.architecture", "spark2_5"),
                    KvSpec::U32("spark2_5.block_count", 36),
                    KvSpec::U32("spark2_5.attention.sliding_window", 512),
                    KvSpec::BoolArr("spark2_5.attention.sliding_window_pattern", &pattern),
                ],
                0,
            ),
        )
        .expect("write swa");
        let info = inspect_gguf(&path, GgufInspectOptions::default()).expect("swa ok");
        assert_eq!(info.arch.sliding_window, Some(512));
        assert_eq!(info.arch.swa_layer_count, Some(27));
        assert_eq!(info.arch.full_attention_layer_count, Some(9));
    }

    #[test]
    fn preserves_zero_full_attention_layer_count_and_rejects_oversized_non_scalar_pattern() {
        let dir = TempDir::new("locode-gguf-swa-zero");
        let pattern: Vec<u8> = vec![1; 16];
        let zero_path = dir.0.join("all-swa.gguf");
        fs::write(
            &zero_path,
            build_gguf(
                b"GGUF",
                3,
                0,
                &[
                    KvSpec::Str("general.architecture", "spark2_5"),
                    KvSpec::U32("spark2_5.block_count", 16),
                    KvSpec::U32("spark2_5.attention.sliding_window", 512),
                    KvSpec::BoolArr("spark2_5.attention.sliding_window_pattern", &pattern),
                ],
                0,
            ),
        )
        .expect("write all-swa");
        let info = inspect_gguf(&zero_path, GgufInspectOptions::default()).expect("all-swa ok");
        assert_eq!(info.arch.swa_layer_count, Some(16));
        assert_eq!(info.arch.full_attention_layer_count, Some(0));

        // Craft a GGUF header with a string-typed sliding_window_pattern array of count > MAX_ARRAY_SKIP_COUNT.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        let key = b"spark2_5.attention.sliding_window_pattern";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
        buf.extend_from_slice(&TYPE_STRING.to_le_bytes());
        buf.extend_from_slice(&(MAX_ARRAY_SKIP_COUNT + 1).to_le_bytes());
        let bad_path = dir.0.join("bad-swa.gguf");
        fs::write(&bad_path, buf).expect("write bad-swa");
        let bad_info = inspect_gguf(&bad_path, GgufInspectOptions::default())
            .expect("scan limit marks truncated");
        assert!(bad_info.metadata_truncated);
    }
}

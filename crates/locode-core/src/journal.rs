//! Durable execution journal, snapshot persistence, and crash recovery.
//!
//! Faithful port of `src/journal/types.ts`, `src/journal/journal.ts`, and
//! `src/journal/recovery.ts` with exact JSON schema compatibility
//! (`CURRENT_JOURNAL_VERSION = 1`).
//!
//! Secret redaction is dependency-injected via [`PayloadRedactor`] so that
//! callers wire `secret_redactor::redact_value` directly with zero duplicated
//! regexes. Journals opened without a redactor operate in read-only mode and
//! fail closed if [`ExecutionJournal::record_event`] is invoked.

use std::collections::hash_map::RandomState;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

/// Schema version matching `CURRENT_JOURNAL_VERSION` in `src/journal/types.ts`.
pub const CURRENT_JOURNAL_VERSION: u32 = 1;

/// Maximum character length preserved for individual string values in journal payloads.
pub const MAX_JOURNAL_STRING_CHARS: usize = 2000;

/// Suffix appended when a string value is truncated for journal storage.
pub const TRUNCATED_SUFFIX: &str = "... [TRUNCATED_FOR_JOURNAL]";

/// Upper bound on a single JSONL line read during recovery to prevent unbounded allocations.
pub const MAX_JOURNAL_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Upper bound on the total size of `journal.jsonl` read into memory.
pub const MAX_JOURNAL_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Upper bound on `snapshot.json` file size.
pub const MAX_SNAPSHOT_FILE_BYTES: u64 = 32 * 1024 * 1024;

static UUID_COUNTER: AtomicU64 = AtomicU64::new(1);

pub use crate::util::{iso8601_now_utc, sha256_hex};

/// Recursive secret-redaction callback injected by callers (e.g. `secret_redactor::redact_value`).
pub type PayloadRedactor = Arc<dyn Fn(&Value) -> Value + Send + Sync>;

/// Errors returned by journal persistence and recovery operations.
#[derive(Debug, Error)]
pub enum JournalError {
    #[error("journal I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("journal serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("cannot record events on a read-only ExecutionJournal without a PayloadRedactor")]
    RedactorRequired,

    #[error("journal file exceeds maximum safe size ({size} > {max} bytes): {path}")]
    FileTooLarge { path: PathBuf, size: u64, max: u64 },
}

/// Verification category matching `VerificationCategory` in `src/agent/context.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerificationCategory {
    Typecheck,
    Test,
    Build,
    Custom,
}

/// Verification outcome matching `VerificationStatus` in `src/agent/verifier.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerificationStatus {
    #[serde(rename = "passed")]
    Passed,
    #[serde(rename = "failed")]
    Failed,
    #[serde(rename = "not-run")]
    NotRun,
    #[serde(rename = "inconclusive")]
    Inconclusive,
}

/// Durable journal event discriminant matching `JournalEventType` in `src/journal/types.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalEventType {
    TaskStarted,
    ModelRequestStarted,
    ModelResponseReceived,
    ToolCallProposed,
    PermissionDecided,
    ToolExecutionStarted,
    ToolExecutionCompleted,
    FileChangeRecorded,
    VerificationCompleted,
    TaskInterrupted,
    TaskCompleted,
    TaskFailed,
}

impl JournalEventType {
    /// Returns the exact wire string used in JSONL serialization and checksum input.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TaskStarted => "task_started",
            Self::ModelRequestStarted => "model_request_started",
            Self::ModelResponseReceived => "model_response_received",
            Self::ToolCallProposed => "tool_call_proposed",
            Self::PermissionDecided => "permission_decided",
            Self::ToolExecutionStarted => "tool_execution_started",
            Self::ToolExecutionCompleted => "tool_execution_completed",
            Self::FileChangeRecorded => "file_change_recorded",
            Self::VerificationCompleted => "verification_completed",
            Self::TaskInterrupted => "task_interrupted",
            Self::TaskCompleted => "task_completed",
            Self::TaskFailed => "task_failed",
        }
    }

    fn is_milestone(self) -> bool {
        matches!(
            self,
            Self::TaskCompleted
                | Self::TaskFailed
                | Self::TaskInterrupted
                | Self::VerificationCompleted
                | Self::FileChangeRecorded
        )
    }
}

/// Single append-only event record in `journal.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JournalEvent {
    pub version: u32,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub task_id: String,
    pub seq: u64,
    #[serde(default)]
    pub timestamp: String,
    #[serde(rename = "type")]
    pub event_type: JournalEventType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub payload: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checksum: Option<String>,
}

/// Payload for `task_started`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskStartedPayload {
    pub objective: String,
    pub model: String,
    pub provider: String,
    #[serde(default)]
    pub execution_profile: Map<String, Value>,
    pub cwd: String,
}

/// Payload for `model_request_started`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelRequestStartedPayload {
    pub turn: u64,
    pub message_count: u64,
    pub estimated_prompt_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projected_cost: Option<f64>,
}

/// Token usage summary inside `model_response_received`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JournalTokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

/// Payload for `model_response_received`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelResponseReceivedPayload {
    pub turn: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<JournalTokenUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconciled_cost: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_variance: Option<f64>,
    pub proposed_tool_calls_count: u64,
    pub has_text_content: bool,
}

/// Payload for `tool_call_proposed`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallProposedPayload {
    pub tool_call_id: String,
    pub tool_name: String,
    #[serde(default)]
    pub arguments: Map<String, Value>,
}

/// Permission engine decision value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PermissionDecision {
    Allow,
    Ask,
    Deny,
}

/// Payload for `permission_decided`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PermissionDecidedPayload {
    pub tool_call_id: String,
    pub tool_name: String,
    pub decision: PermissionDecision,
    pub allowed: bool,
    pub requires_prompt: bool,
    pub auto_approved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Payload for `tool_execution_started`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolExecutionStartedPayload {
    pub tool_call_id: String,
    pub tool_name: String,
    pub start_time: u64,
}

/// Terminal execution status for a tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecutionStatus {
    Success,
    ExecutionError,
    PermissionDenied,
    ValidationFailed,
    Cancelled,
    Interrupted,
}

/// Payload for `tool_execution_completed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolExecutionCompletedPayload {
    pub tool_call_id: String,
    pub tool_name: String,
    pub status: ToolExecutionStatus,
    pub is_error: bool,
    pub duration_ms: u64,
    pub output_summary: String,
}

/// Payload for `file_change_recorded`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileChangeRecordedPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_hash: Option<String>,
    pub changed: bool,
}

/// Payload for `verification_completed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerificationCompletedPayload {
    pub command: String,
    pub category: VerificationCategory,
    pub status: VerificationStatus,
    pub passed: bool,
    pub summary: String,
}

/// Payload for `task_interrupted`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskInterruptedPayload {
    pub reason: String,
    pub last_sequence: u64,
    pub interrupted_tool_calls: Vec<String>,
}

/// Final task status inside `task_completed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskFinalStatus {
    Success,
    Stopped,
}

/// Payload for `task_completed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskCompletedPayload {
    pub final_status: TaskFinalStatus,
    pub total_turns: u64,
    pub total_tool_calls: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// Payload for `task_failed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskFailedPayload {
    pub error: String,
    pub consecutive_failures: u64,
}

/// Recorded file hash transition associated with a tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DurableFileChange {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_hash: Option<String>,
    pub changed: bool,
}

/// Durable lifecycle state for a single tool call in `snapshot.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DurableToolRecord {
    pub tool_call_id: String,
    pub tool_name: String,
    pub proposed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permission_decision: Option<PermissionDecision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permission_allowed: Option<bool>,
    pub started: bool,
    pub completed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_changes: Option<Vec<DurableFileChange>>,
}

/// Durable verification result record in `snapshot.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DurableVerificationRecord {
    pub category: VerificationCategory,
    pub status: VerificationStatus,
    pub passed: bool,
    pub command: String,
    pub summary: String,
}

/// Overall task lifecycle state persisted in `snapshot.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskLifecycleState {
    #[default]
    Running,
    Completed,
    Failed,
    Interrupted,
}

/// Snapshot persisted atomically to `snapshot.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DurableJournalSnapshot {
    pub version: u32,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub task_id: String,
    pub last_seq: u64,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub objective: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub execution_profile: Map<String, Value>,
    #[serde(default)]
    pub pending_objectives: Vec<String>,
    #[serde(default)]
    pub completed_objectives: Vec<String>,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(default)]
    pub file_hashes: BTreeMap<String, String>,
    #[serde(default)]
    pub tool_calls: BTreeMap<String, DurableToolRecord>,
    #[serde(default)]
    pub verification_results: BTreeMap<String, DurableVerificationRecord>,
    #[serde(default)]
    pub task_state: TaskLifecycleState,
}

/// Optional fields merged into a snapshot by [`ExecutionJournal::create_snapshot`].
#[derive(Debug, Clone, Default)]
pub struct SnapshotUpdate {
    pub pending_objectives: Option<Vec<String>>,
    pub completed_objectives: Option<Vec<String>>,
    pub decisions: Option<Vec<String>>,
    pub checkpoint: Option<String>,
}

/// Configuration for constructing an [`ExecutionJournal`].
#[derive(Debug, Clone)]
pub struct ExecutionJournalOptions {
    pub cwd: PathBuf,
    pub journal_dir: Option<PathBuf>,
    pub session_id: Option<String>,
    pub task_id: Option<String>,
}

impl ExecutionJournalOptions {
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            journal_dir: None,
            session_id: None,
            task_id: None,
        }
    }
}

/// Result of reading `journal.jsonl`, exposing discarded malformed lines explicitly.
#[derive(Debug, Clone, PartialEq)]
pub struct JournalReadResult {
    pub events: Vec<JournalEvent>,
    pub skipped_corrupt_lines: usize,
}

/// Append-only execution journal with atomic snapshot persistence.
pub struct ExecutionJournal {
    journal_dir: PathBuf,
    journal_file_path: PathBuf,
    snapshot_file_path: PathBuf,
    session_id: String,
    task_id: String,
    seq: u64,
    snapshot: DurableJournalSnapshot,
    initialized: bool,
    redactor: Option<PayloadRedactor>,
    last_verification_command: Option<String>,
}

impl ExecutionJournal {
    /// Creates a read/write journal that redacts every recorded event payload via `redactor`.
    pub fn new(options: ExecutionJournalOptions, redactor: PayloadRedactor) -> Self {
        Self::build(options, Some(redactor))
    }

    /// Creates a read-only journal handle (used by [`JournalRecoveryManager`]).
    ///
    /// Calling [`Self::record_event`] returns [`JournalError::RedactorRequired`].
    pub fn open_read_only(options: ExecutionJournalOptions) -> Self {
        Self::build(options, None)
    }

    fn build(options: ExecutionJournalOptions, redactor: Option<PayloadRedactor>) -> Self {
        let cwd = options.cwd;
        let journal_dir = options
            .journal_dir
            .unwrap_or_else(|| cwd.join(".locode").join("journal"));
        let journal_file_path = journal_dir.join("journal.jsonl");
        let snapshot_file_path = journal_dir.join("snapshot.json");
        let session_id = options.session_id.unwrap_or_else(generate_uuid_v4);
        let task_id = options.task_id.unwrap_or_else(generate_uuid_v4);
        let snapshot = create_empty_snapshot(&session_id, &task_id);

        Self {
            journal_dir,
            journal_file_path,
            snapshot_file_path,
            session_id,
            task_id,
            seq: 0,
            snapshot,
            initialized: false,
            redactor,
            last_verification_command: None,
        }
    }

    pub fn journal_dir(&self) -> &Path {
        &self.journal_dir
    }

    pub fn journal_file_path(&self) -> &Path {
        &self.journal_file_path
    }

    pub fn snapshot_file_path(&self) -> &Path {
        &self.snapshot_file_path
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn task_id(&self) -> &str {
        &self.task_id
    }

    pub fn snapshot(&self) -> DurableJournalSnapshot {
        self.snapshot.clone()
    }

    /// Initializes the journal directory and loads the latest valid snapshot or replays events.
    pub fn init(&mut self) -> Result<(), JournalError> {
        if self.initialized {
            return Ok(());
        }

        fs::create_dir_all(&self.journal_dir).map_err(|source| JournalError::Io {
            path: self.journal_dir.clone(),
            source,
        })?;

        if let Some(existing_snapshot) = self.read_snapshot() {
            if existing_snapshot.version == CURRENT_JOURNAL_VERSION {
                let snapshot_last_seq = existing_snapshot.last_seq;
                self.seq = snapshot_last_seq;
                self.session_id = existing_snapshot.session_id.clone();
                self.task_id = existing_snapshot.task_id.clone();
                self.snapshot = existing_snapshot;
                self.last_verification_command = self
                    .snapshot
                    .verification_results
                    .keys()
                    .next_back()
                    .cloned();

                // Replay any tail events appended to journal.jsonl after snapshot.json.
                let read = self.read_events_with_stats()?;
                let mut last_verif = self.last_verification_command.clone();
                for event in &read.events {
                    if event.seq > snapshot_last_seq {
                        apply_event_to_snapshot(&mut self.snapshot, event, &mut last_verif);
                    }
                }
                self.seq = self.snapshot.last_seq;
                self.session_id = self.snapshot.session_id.clone();
                self.task_id = self.snapshot.task_id.clone();
                self.last_verification_command = last_verif;

                self.initialized = true;
                return Ok(());
            }
        }

        let read = self.read_events_with_stats()?;
        if !read.events.is_empty() {
            let (replayed, last_verif) = self.replay_events_with_last_verif(&read.events);
            self.seq = replayed.last_seq;
            self.session_id = replayed.session_id.clone();
            self.task_id = replayed.task_id.clone();
            self.snapshot = replayed;
            self.last_verification_command = last_verif;
        }

        self.initialized = true;
        Ok(())
    }

    /// Appends a sanitized, checksummed event to `journal.jsonl`.
    ///
    /// On milestone events, atomically persists `snapshot.json` via temp-write + sync + rename.
    pub fn record_event(
        &mut self,
        event_type: JournalEventType,
        raw_payload: &Value,
        tool_call_id: Option<&str>,
    ) -> Result<JournalEvent, JournalError> {
        let redactor = self
            .redactor
            .clone()
            .ok_or(JournalError::RedactorRequired)?;

        if !self.initialized {
            self.init()?;
        }

        self.seq = self.seq.saturating_add(1);
        let timestamp = iso8601_now_utc();
        let clean_payload = sanitize_payload(raw_payload, redactor.as_ref());
        let payload_json = serde_json::to_string(&clean_payload)?;
        let checksum_input = format!(
            "{}:{}:{}:{}",
            self.seq,
            event_type.as_str(),
            timestamp,
            payload_json
        );
        let checksum = sha256_hex(checksum_input.as_bytes())[..16].to_string();

        let event = JournalEvent {
            version: CURRENT_JOURNAL_VERSION,
            session_id: self.session_id.clone(),
            task_id: self.task_id.clone(),
            seq: self.seq,
            timestamp,
            event_type,
            tool_call_id: tool_call_id.map(str::to_owned),
            payload: clean_payload,
            checksum: Some(checksum),
        };

        let mut line = serde_json::to_string(&event)?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.journal_file_path)
            .map_err(|source| JournalError::Io {
                path: self.journal_file_path.clone(),
                source,
            })?;
        file.write_all(line.as_bytes())
            .map_err(|source| JournalError::Io {
                path: self.journal_file_path.clone(),
                source,
            })?;
        file.sync_data().map_err(|source| JournalError::Io {
            path: self.journal_file_path.clone(),
            source,
        })?;
        drop(file);

        let mut last_verif = self.last_verification_command.clone();
        apply_event_to_snapshot(&mut self.snapshot, &event, &mut last_verif);
        self.last_verification_command = last_verif;

        if event_type.is_milestone() {
            self.create_snapshot(None)?;
        }

        Ok(event)
    }

    /// Serializes a strongly-typed payload and delegates to [`Self::record_event`].
    pub fn record_typed_event<T: Serialize>(
        &mut self,
        event_type: JournalEventType,
        payload: &T,
        tool_call_id: Option<&str>,
    ) -> Result<JournalEvent, JournalError> {
        let value = serde_json::to_value(payload)?;
        self.record_event(event_type, &value, tool_call_id)
    }

    /// Atomically writes `snapshot.json` via write-temp-sync-rename.
    pub fn create_snapshot(
        &mut self,
        additional_state: Option<SnapshotUpdate>,
    ) -> Result<DurableJournalSnapshot, JournalError> {
        if !self.initialized {
            fs::create_dir_all(&self.journal_dir).map_err(|source| JournalError::Io {
                path: self.journal_dir.clone(),
                source,
            })?;
        }

        if let Some(update) = additional_state {
            if let Some(pending) = update.pending_objectives {
                self.snapshot.pending_objectives = pending;
            }
            if let Some(completed) = update.completed_objectives {
                self.snapshot.completed_objectives = completed;
            }
            if let Some(decisions) = update.decisions {
                self.snapshot.decisions = decisions;
            }
            if let Some(checkpoint) = update.checkpoint {
                self.snapshot.checkpoint = Some(checkpoint);
            }
        }

        self.snapshot.updated_at = iso8601_now_utc();
        let serialized = serde_json::to_string_pretty(&self.snapshot)?;

        crate::util::write_file_atomic(&self.snapshot_file_path, serialized.as_bytes(), false)
            .map_err(|source| JournalError::Io {
                path: self.snapshot_file_path.clone(),
                source,
            })?;

        Ok(self.snapshot.clone())
    }

    /// Reads and parses all valid events from `journal.jsonl`, sorted by sequence number.
    ///
    /// Trailing partial or corrupted lines (e.g. from a crash mid-append) are skipped.
    pub fn read_events(&self) -> Result<Vec<JournalEvent>, JournalError> {
        Ok(self.read_events_with_stats()?.events)
    }

    /// Reads all valid events and reports how many malformed/oversized lines were discarded.
    pub fn read_events_with_stats(&self) -> Result<JournalReadResult, JournalError> {
        let meta = match fs::metadata(&self.journal_file_path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Ok(JournalReadResult {
                    events: Vec::new(),
                    skipped_corrupt_lines: 0,
                });
            }
            Err(source) => {
                return Err(JournalError::Io {
                    path: self.journal_file_path.clone(),
                    source,
                });
            }
        };

        if meta.len() > MAX_JOURNAL_FILE_BYTES {
            return Err(JournalError::FileTooLarge {
                path: self.journal_file_path.clone(),
                size: meta.len(),
                max: MAX_JOURNAL_FILE_BYTES,
            });
        }

        let file = File::open(&self.journal_file_path).map_err(|source| JournalError::Io {
            path: self.journal_file_path.clone(),
            source,
        })?;
        let mut reader = BufReader::new(file);
        let mut buf = Vec::new();
        let mut events = Vec::new();
        let mut skipped_corrupt_lines = 0usize;

        loop {
            buf.clear();
            let mut oversized = false;
            loop {
                let remaining = MAX_JOURNAL_LINE_BYTES.saturating_sub(buf.len());
                let available = reader.fill_buf().map_err(|source| JournalError::Io {
                    path: self.journal_file_path.clone(),
                    source,
                })?;
                if available.is_empty() {
                    break;
                }
                let nl_pos = available.iter().position(|&b| b == b'\n');
                let take = nl_pos.map_or(available.len(), |i| i + 1);
                if take > remaining {
                    oversized = true;
                    reader.consume(take);
                    if nl_pos.is_some() {
                        break;
                    }
                    continue;
                }
                buf.extend_from_slice(&available[..take]);
                reader.consume(take);
                if nl_pos.is_some() {
                    break;
                }
            }

            if buf.is_empty() && !oversized {
                break;
            }

            if oversized {
                skipped_corrupt_lines += 1;
                continue;
            }

            let Ok(line) = std::str::from_utf8(&buf) else {
                skipped_corrupt_lines += 1;
                continue;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            match parse_journal_event_line(trimmed) {
                Some(event) => events.push(event),
                None => skipped_corrupt_lines += 1,
            }
        }

        events.sort_by_key(|event| event.seq);

        Ok(JournalReadResult {
            events,
            skipped_corrupt_lines,
        })
    }

    /// Reads `snapshot.json` if it exists and passes basic schema validation.
    pub fn read_snapshot(&self) -> Option<DurableJournalSnapshot> {
        let meta = fs::metadata(&self.snapshot_file_path).ok()?;
        if meta.len() > MAX_SNAPSHOT_FILE_BYTES {
            return None;
        }
        let content = fs::read_to_string(&self.snapshot_file_path).ok()?;
        let value: Value = serde_json::from_str(&content).ok()?;
        let obj = value.as_object()?;
        if !obj.get("version").is_some_and(Value::is_number) {
            return None;
        }
        if !obj.get("lastSeq").is_some_and(Value::is_number) {
            return None;
        }
        serde_json::from_value(value).ok()
    }

    /// Replays events from scratch into a deterministic snapshot.
    pub fn replay_events(&self, events: &[JournalEvent]) -> DurableJournalSnapshot {
        self.replay_events_with_last_verif(events).0
    }

    fn replay_events_with_last_verif(
        &self,
        events: &[JournalEvent],
    ) -> (DurableJournalSnapshot, Option<String>) {
        let mut replay = create_empty_snapshot(&self.session_id, &self.task_id);
        let mut last_verif = None;
        for event in events {
            apply_event_to_snapshot(&mut replay, event, &mut last_verif);
        }
        (replay, last_verif)
    }

    /// Returns the most recently recorded verification command, if known.
    pub fn last_verification_command(&self) -> Option<&str> {
        self.last_verification_command.as_deref()
    }
}

/// Validates and parses a single JSONL event line.
fn parse_journal_event_line(line: &str) -> Option<JournalEvent> {
    let value: Value = serde_json::from_str(line).ok()?;
    let obj = value.as_object()?;
    if !obj.get("version").is_some_and(Value::is_number) {
        return None;
    }
    if !obj.get("seq").is_some_and(Value::is_number) {
        return None;
    }
    if !obj.get("type").is_some_and(Value::is_string) {
        return None;
    }
    serde_json::from_value(value).ok()
}

/// Applies secret redaction and recursive string truncation to a payload value.
pub fn sanitize_payload(payload: &Value, redactor: &dyn Fn(&Value) -> Value) -> Value {
    if payload.is_null() {
        return Value::Null;
    }
    let redacted = redactor(payload);
    truncate_deep(redacted)
}

fn truncate_deep(value: Value) -> Value {
    match value {
        Value::String(s) => {
            if s.chars().count() > MAX_JOURNAL_STRING_CHARS {
                let mut truncated: String = s.chars().take(MAX_JOURNAL_STRING_CHARS).collect();
                truncated.push_str(TRUNCATED_SUFFIX);
                Value::String(truncated)
            } else {
                Value::String(s)
            }
        }
        Value::Array(items) => Value::Array(items.into_iter().map(truncate_deep).collect()),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k, truncate_deep(v));
            }
            Value::Object(out)
        }
        other => other,
    }
}

fn create_empty_snapshot(session_id: &str, task_id: &str) -> DurableJournalSnapshot {
    DurableJournalSnapshot {
        version: CURRENT_JOURNAL_VERSION,
        session_id: session_id.to_owned(),
        task_id: task_id.to_owned(),
        last_seq: 0,
        updated_at: iso8601_now_utc(),
        objective: String::new(),
        model: String::new(),
        provider: String::new(),
        execution_profile: Map::new(),
        pending_objectives: Vec::new(),
        completed_objectives: Vec::new(),
        decisions: Vec::new(),
        checkpoint: None,
        file_hashes: BTreeMap::new(),
        tool_calls: BTreeMap::new(),
        verification_results: BTreeMap::new(),
        task_state: TaskLifecycleState::Running,
    }
}

fn resolve_tool_call_id(event: &JournalEvent, payload: &Value) -> Option<String> {
    if let Some(id) = event.tool_call_id.as_deref() {
        if !id.is_empty() {
            return Some(id.to_owned());
        }
    }
    payload
        .get("toolCallId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
}

fn apply_event_to_snapshot(
    snapshot: &mut DurableJournalSnapshot,
    event: &JournalEvent,
    last_verification_command: &mut Option<String>,
) {
    snapshot.last_seq = snapshot.last_seq.max(event.seq);
    snapshot.updated_at = event.timestamp.clone();
    if !event.session_id.is_empty() {
        snapshot.session_id = event.session_id.clone();
    }
    if !event.task_id.is_empty() {
        snapshot.task_id = event.task_id.clone();
    }

    let p = &event.payload;

    match event.event_type {
        JournalEventType::TaskStarted => {
            if let Some(obj) = p.get("objective").and_then(Value::as_str) {
                if !obj.is_empty() {
                    snapshot.objective = obj.to_owned();
                }
            }
            if let Some(model) = p.get("model").and_then(Value::as_str) {
                if !model.is_empty() {
                    snapshot.model = model.to_owned();
                }
            }
            if let Some(provider) = p.get("provider").and_then(Value::as_str) {
                if !provider.is_empty() {
                    snapshot.provider = provider.to_owned();
                }
            }
            if let Some(profile) = p.get("executionProfile").and_then(Value::as_object) {
                for (k, v) in profile {
                    snapshot.execution_profile.insert(k.clone(), v.clone());
                }
            }
            snapshot.task_state = TaskLifecycleState::Running;
        }

        JournalEventType::ToolCallProposed => {
            if let Some(call_id) = resolve_tool_call_id(event, p) {
                let tool_name = p
                    .get("toolName")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let arguments = p.get("arguments").and_then(Value::as_object).cloned();
                snapshot.tool_calls.insert(
                    call_id.clone(),
                    DurableToolRecord {
                        tool_call_id: call_id,
                        tool_name,
                        proposed: true,
                        permission_decision: None,
                        permission_allowed: None,
                        started: false,
                        completed: false,
                        status: None,
                        is_error: None,
                        arguments,
                        file_changes: None,
                    },
                );
            }
        }

        JournalEventType::PermissionDecided => {
            if let Some(call_id) = resolve_tool_call_id(event, p) {
                if let Some(record) = snapshot.tool_calls.get_mut(&call_id) {
                    if let Some(decision) = p
                        .get("decision")
                        .cloned()
                        .and_then(|v| serde_json::from_value::<PermissionDecision>(v).ok())
                    {
                        record.permission_decision = Some(decision);
                    }
                    if let Some(allowed) = p.get("allowed").and_then(Value::as_bool) {
                        record.permission_allowed = Some(allowed);
                    }
                }
            }
        }

        JournalEventType::ToolExecutionStarted => {
            if let Some(call_id) = resolve_tool_call_id(event, p) {
                if let Some(record) = snapshot.tool_calls.get_mut(&call_id) {
                    record.started = true;
                } else {
                    let tool_name = p
                        .get("toolName")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    snapshot.tool_calls.insert(
                        call_id.clone(),
                        DurableToolRecord {
                            tool_call_id: call_id,
                            tool_name,
                            proposed: true,
                            permission_decision: None,
                            permission_allowed: None,
                            started: true,
                            completed: false,
                            status: None,
                            is_error: None,
                            arguments: None,
                            file_changes: None,
                        },
                    );
                }
            }
        }

        JournalEventType::ToolExecutionCompleted => {
            if let Some(call_id) = resolve_tool_call_id(event, p) {
                let status = p.get("status").and_then(Value::as_str).map(str::to_owned);
                let is_error = p.get("isError").and_then(Value::as_bool);
                if let Some(record) = snapshot.tool_calls.get_mut(&call_id) {
                    record.completed = true;
                    record.status = status;
                    record.is_error = is_error;
                } else {
                    let tool_name = p
                        .get("toolName")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    snapshot.tool_calls.insert(
                        call_id.clone(),
                        DurableToolRecord {
                            tool_call_id: call_id,
                            tool_name,
                            proposed: true,
                            permission_decision: None,
                            permission_allowed: None,
                            started: true,
                            completed: true,
                            status,
                            is_error,
                            arguments: None,
                            file_changes: None,
                        },
                    );
                }
            }
        }

        JournalEventType::FileChangeRecorded => {
            let file_path = p.get("path").and_then(Value::as_str).unwrap_or_default();
            let before_hash = p
                .get("beforeHash")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let after_hash = p
                .get("afterHash")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let changed = p.get("changed").and_then(Value::as_bool).unwrap_or(false);

            if !file_path.is_empty() {
                if let Some(hash) = after_hash.as_deref() {
                    snapshot
                        .file_hashes
                        .insert(file_path.to_owned(), hash.to_owned());
                }
            }

            if let Some(call_id) = resolve_tool_call_id(event, p) {
                if let Some(record) = snapshot.tool_calls.get_mut(&call_id) {
                    record
                        .file_changes
                        .get_or_insert_with(Vec::new)
                        .push(DurableFileChange {
                            path: file_path.to_owned(),
                            before_hash,
                            after_hash,
                            changed,
                        });
                }
            }
        }

        JournalEventType::VerificationCompleted => {
            if let Ok(verif) = serde_json::from_value::<VerificationCompletedPayload>(p.clone()) {
                if !verif.command.is_empty() {
                    *last_verification_command = Some(verif.command.clone());
                    snapshot.verification_results.insert(
                        verif.command.clone(),
                        DurableVerificationRecord {
                            category: verif.category,
                            status: verif.status,
                            passed: verif.passed,
                            command: verif.command,
                            summary: verif.summary,
                        },
                    );
                }
            }
        }

        JournalEventType::TaskInterrupted => {
            snapshot.task_state = TaskLifecycleState::Interrupted;
        }

        JournalEventType::TaskCompleted => {
            snapshot.task_state = TaskLifecycleState::Completed;
        }

        JournalEventType::TaskFailed => {
            snapshot.task_state = TaskLifecycleState::Failed;
        }

        JournalEventType::ModelRequestStarted | JournalEventType::ModelResponseReceived => {}
    }
}

// ============================================================================
// Crash Recovery (port of src/journal/recovery.ts)
// ============================================================================

/// Resolution assigned to an interrupted or uncompleted tool call during recovery inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptedToolResolution {
    Unexecuted,
    AppliedVerified,
    NotApplied,
    UncertainNonIdempotent,
    Diverged,
    PassiveInterrupted,
}

/// Reconciliation record for a single interrupted tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InterruptedToolReconciliation {
    pub tool_call_id: String,
    pub tool_name: String,
    pub resolution: InterruptedToolResolution,
    pub details: String,
    pub requires_user_confirmation: bool,
}

/// Reconciliation record for the latest verification event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerificationReconciliation {
    pub command: String,
    pub status: VerificationStatus,
    pub passed: bool,
    pub is_valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalidation_reason: Option<String>,
    pub summary: String,
}

/// Recovery recommendation returned by [`JournalRecoveryManager::inspect_workspace_and_journal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryRecommendation {
    Resume,
    ReconcileWithUser,
    Abort,
}

/// Comprehensive crash-recovery inspection report for a workspace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecoveryInspectionReport {
    pub has_journal: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub journal_version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_state: Option<TaskLifecycleState>,
    pub can_safely_resume: bool,
    pub recommendation: RecoveryRecommendation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub divergences: Vec<String>,
    pub reconciled_tools: Vec<InterruptedToolReconciliation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verification: Option<VerificationReconciliation>,
    pub pending_objectives: Vec<String>,
    pub completed_objectives: Vec<String>,
    pub decisions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<DurableJournalSnapshot>,
    #[serde(default)]
    pub skipped_corrupt_lines: usize,
}

/// Target interface implemented by an agent loop to accept validated recovery state.
pub trait RecoveryTarget {
    fn set_execution_profile(&mut self, profile: &Map<String, Value>);
    fn set_objective(&mut self, objective: &str);
    fn add_decision(&mut self, decision: &str);
}

/// Inspects persisted journal state against disk hashes to determine safe resume eligibility.
pub struct JournalRecoveryManager {
    cwd: PathBuf,
    journal: ExecutionJournal,
}

impl JournalRecoveryManager {
    pub fn new(cwd: impl Into<PathBuf>, journal_dir: Option<PathBuf>) -> Self {
        let cwd = cwd.into();
        let options = ExecutionJournalOptions {
            cwd: cwd.clone(),
            journal_dir,
            session_id: None,
            task_id: None,
        };
        Self {
            cwd,
            journal: ExecutionJournal::open_read_only(options),
        }
    }

    pub fn journal(&self) -> &ExecutionJournal {
        &self.journal
    }

    /// Inspects workspace files on disk against the durable journal state.
    pub fn inspect_workspace_and_journal(
        &mut self,
    ) -> Result<RecoveryInspectionReport, JournalError> {
        self.journal.init()?;

        let snapshot = self.journal.snapshot();
        let read = self.journal.read_events_with_stats()?;
        let events = read.events;

        if events.is_empty() && snapshot.last_seq == 0 {
            return Ok(RecoveryInspectionReport {
                has_journal: false,
                journal_version: None,
                session_id: None,
                task_id: None,
                task_state: None,
                can_safely_resume: false,
                recommendation: RecoveryRecommendation::Abort,
                reason: Some("No journal events or snapshots found in workspace.".to_owned()),
                divergences: Vec::new(),
                reconciled_tools: Vec::new(),
                last_verification: None,
                pending_objectives: Vec::new(),
                completed_objectives: Vec::new(),
                decisions: Vec::new(),
                snapshot: None,
                skipped_corrupt_lines: read.skipped_corrupt_lines,
            });
        }

        let mut divergences = Vec::new();
        let mut reconciled_tools = Vec::new();

        // 1. Compare recorded file hashes against actual disk state
        for (rel_path, recorded_hash) in &snapshot.file_hashes {
            match resolve_within_cwd(&self.cwd, rel_path) {
                None => {
                    divergences.push(format!(
                        "File \"{rel_path}\" points outside workspace root and cannot be verified."
                    ));
                }
                Some(full_path) => match fs::read(&full_path) {
                    Ok(bytes) => {
                        let disk_hash = sha256_hex(&bytes);
                        if &disk_hash != recorded_hash {
                            divergences.push(format!(
                                "File \"{rel_path}\" hash diverged from recorded journal state (recorded: {}..., disk: {}...)",
                                short_hash(recorded_hash),
                                short_hash(&disk_hash)
                            ));
                        }
                    }
                    Err(_) => {
                        divergences.push(format!(
                            "File \"{rel_path}\" was recorded in journal but does not exist on disk."
                        ));
                    }
                },
            }
        }

        // 2. Detect interrupted or uncompleted tool calls
        for (tool_call_id, record) in &snapshot.tool_calls {
            if record.completed {
                continue;
            }

            if record.proposed && !record.started {
                reconciled_tools.push(InterruptedToolReconciliation {
                    tool_call_id: tool_call_id.clone(),
                    tool_name: record.tool_name.clone(),
                    resolution: InterruptedToolResolution::Unexecuted,
                    details: format!(
                        "Tool \"{}\" was proposed but never started execution. No side effects were performed.",
                        record.tool_name
                    ),
                    requires_user_confirmation: false,
                });
                continue;
            }

            if record.started && !record.completed {
                reconciled_tools.push(self.reconcile_interrupted_tool(tool_call_id, record));
            }
        }

        // 3. Reconcile verification records (prefer latest recorded command from replay)
        let last_verification = self
            .journal
            .last_verification_command()
            .and_then(|cmd| snapshot.verification_results.get(cmd))
            .or_else(|| snapshot.verification_results.values().next_back())
            .map(|latest| {
                let has_divergences = !divergences.is_empty();
                VerificationReconciliation {
                    command: latest.command.clone(),
                    status: latest.status,
                    passed: latest.passed && !has_divergences,
                    is_valid: !has_divergences,
                    invalidation_reason: if has_divergences {
                        Some("Workspace files diverged since last verification.".to_owned())
                    } else {
                        None
                    },
                    summary: latest.summary.clone(),
                }
            });

        // 4. Determine safe resume status
        let has_uncertain_tools = reconciled_tools
            .iter()
            .any(|t| t.requires_user_confirmation);
        let has_divergent_files = !divergences.is_empty();
        let has_corrupt_lines = read.skipped_corrupt_lines > 0;
        let task_finished = matches!(
            snapshot.task_state,
            TaskLifecycleState::Completed | TaskLifecycleState::Failed
        );

        let (can_safely_resume, recommendation, reason) = if task_finished {
            let state_label = match snapshot.task_state {
                TaskLifecycleState::Completed => "completed",
                TaskLifecycleState::Failed => "failed",
                TaskLifecycleState::Running => "running",
                TaskLifecycleState::Interrupted => "interrupted",
            };
            (
                false,
                RecoveryRecommendation::Abort,
                Some(format!(
                    "Task is already marked as {state_label}. Cannot resume finished task."
                )),
            )
        } else if has_corrupt_lines || has_uncertain_tools || has_divergent_files {
            let msg = if has_corrupt_lines {
                format!(
                    "Journal contains {} corrupt/unparseable line(s). Explicit user reconciliation required before resuming.",
                    read.skipped_corrupt_lines
                )
            } else if has_uncertain_tools {
                "Interrupted non-idempotent operations or diverged files detected. Explicit user reconciliation required before continuing.".to_owned()
            } else {
                "Workspace file contents diverged from recorded journal hashes.".to_owned()
            };
            (false, RecoveryRecommendation::ReconcileWithUser, Some(msg))
        } else {
            (true, RecoveryRecommendation::Resume, None)
        };

        Ok(RecoveryInspectionReport {
            has_journal: true,
            journal_version: Some(CURRENT_JOURNAL_VERSION),
            session_id: Some(snapshot.session_id.clone()),
            task_id: Some(snapshot.task_id.clone()),
            task_state: Some(snapshot.task_state),
            can_safely_resume,
            recommendation,
            reason,
            divergences,
            reconciled_tools,
            last_verification,
            pending_objectives: snapshot.pending_objectives.clone(),
            completed_objectives: snapshot.completed_objectives.clone(),
            decisions: snapshot.decisions.clone(),
            snapshot: Some(snapshot),
            skipped_corrupt_lines: read.skipped_corrupt_lines,
        })
    }

    fn reconcile_interrupted_tool(
        &self,
        tool_call_id: &str,
        record: &DurableToolRecord,
    ) -> InterruptedToolReconciliation {
        let tool_name = record.tool_name.as_str();
        match tool_name {
            "view_file" | "list_directory" | "search_files" | "batch_read_files" => {
                InterruptedToolReconciliation {
                    tool_call_id: tool_call_id.to_owned(),
                    tool_name: record.tool_name.clone(),
                    resolution: InterruptedToolResolution::PassiveInterrupted,
                    details: format!(
                        "Read-only tool \"{tool_name}\" was interrupted mid-flight. Safe to resume."
                    ),
                    requires_user_confirmation: false,
                }
            }
            "edit_file" | "write_file" => {
                let target_rel = record
                    .arguments
                    .as_ref()
                    .and_then(|args| args.get("path"))
                    .and_then(Value::as_str);

                let Some(target_rel) = target_rel.filter(|s| !s.is_empty()) else {
                    return InterruptedToolReconciliation {
                        tool_call_id: tool_call_id.to_owned(),
                        tool_name: record.tool_name.clone(),
                        resolution: InterruptedToolResolution::Diverged,
                        details: format!(
                            "File mutation tool \"{tool_name}\" missing path argument."
                        ),
                        requires_user_confirmation: true,
                    };
                };

                self.reconcile_file_mutation(tool_call_id, tool_name, record, target_rel)
            }
            "multi_edit_file" => {
                let mut targets: Vec<String> = Vec::new();
                if let Some(args) = record.arguments.as_ref() {
                    if let Some(p) = args.get("path").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        targets.push(p.to_owned());
                    }
                    if let Some(files) = args.get("files").and_then(Value::as_array) {
                        for f in files {
                            if let Some(p) = f.get("path").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                                if !targets.iter().any(|existing| normalize_rel_key(existing) == normalize_rel_key(p)) {
                                    targets.push(p.to_owned());
                                }
                            }
                        }
                    }
                    if let Some(edits) = args.get("edits").and_then(Value::as_array) {
                        for e in edits {
                            if let Some(p) = e.get("path").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                                if !targets.iter().any(|existing| normalize_rel_key(existing) == normalize_rel_key(p)) {
                                    targets.push(p.to_owned());
                                }
                            }
                        }
                    }
                }
                if targets.is_empty() {
                    return InterruptedToolReconciliation {
                        tool_call_id: tool_call_id.to_owned(),
                        tool_name: record.tool_name.clone(),
                        resolution: InterruptedToolResolution::Diverged,
                        details: "File mutation tool \"multi_edit_file\" missing path argument."
                            .to_owned(),
                        requires_user_confirmation: true,
                    };
                }
                let mut applied_count = 0usize;
                let mut not_applied_count = 0usize;
                for target_rel in &targets {
                    let sub = self.reconcile_file_mutation(
                        tool_call_id,
                        tool_name,
                        record,
                        target_rel,
                    );
                    match sub.resolution {
                        InterruptedToolResolution::AppliedVerified => applied_count += 1,
                        InterruptedToolResolution::NotApplied => not_applied_count += 1,
                        _ => return sub,
                    }
                }
                if applied_count == targets.len() {
                    InterruptedToolReconciliation {
                        tool_call_id: tool_call_id.to_owned(),
                        tool_name: record.tool_name.clone(),
                        resolution: InterruptedToolResolution::AppliedVerified,
                        details: format!(
                            "All {} file(s) in multi_edit_file completed on disk before crash.",
                            targets.len()
                        ),
                        requires_user_confirmation: false,
                    }
                } else if not_applied_count == targets.len() {
                    InterruptedToolReconciliation {
                        tool_call_id: tool_call_id.to_owned(),
                        tool_name: record.tool_name.clone(),
                        resolution: InterruptedToolResolution::NotApplied,
                        details: format!(
                            "None of the {} file(s) in multi_edit_file were modified before interruption.",
                            targets.len()
                        ),
                        requires_user_confirmation: false,
                    }
                } else {
                    InterruptedToolReconciliation {
                        tool_call_id: tool_call_id.to_owned(),
                        tool_name: record.tool_name.clone(),
                        resolution: InterruptedToolResolution::Diverged,
                        details: format!(
                            "Partial multi_edit_file detected ({applied_count} applied, {not_applied_count} not applied out of {}).",
                            targets.len()
                        ),
                        requires_user_confirmation: true,
                    }
                }
            }
            "run_command" => {
                let command = record
                    .arguments
                    .as_ref()
                    .and_then(|args| args.get("command"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                InterruptedToolReconciliation {
                    tool_call_id: tool_call_id.to_owned(),
                    tool_name: record.tool_name.clone(),
                    resolution: InterruptedToolResolution::UncertainNonIdempotent,
                    details: format!(
                        "Command \"{command}\" was running when process terminated. Side effects are uncertain and cannot be automatically replayed."
                    ),
                    requires_user_confirmation: true,
                }
            }
            _ => InterruptedToolReconciliation {
                tool_call_id: tool_call_id.to_owned(),
                tool_name: record.tool_name.clone(),
                resolution: InterruptedToolResolution::UncertainNonIdempotent,
                details: format!(
                    "Tool \"{tool_name}\" was interrupted mid-flight. Side effects cannot be established safely."
                ),
                requires_user_confirmation: true,
            },
        }
    }

    fn reconcile_file_mutation(
        &self,
        tool_call_id: &str,
        tool_name: &str,
        record: &DurableToolRecord,
        target_rel: &str,
    ) -> InterruptedToolReconciliation {
        let Some(full_path) = resolve_within_cwd(&self.cwd, target_rel) else {
            return InterruptedToolReconciliation {
                tool_call_id: tool_call_id.to_owned(),
                tool_name: record.tool_name.clone(),
                resolution: InterruptedToolResolution::Diverged,
                details: format!(
                    "File mutation tool \"{tool_name}\" targets path outside workspace: \"{target_rel}\"."
                ),
                requires_user_confirmation: true,
            };
        };

        let target_key = normalize_rel_key(target_rel);
        match fs::read(&full_path) {
            Ok(disk_bytes) => {
                let disk_hash = sha256_hex(&disk_bytes);
                let file_change = record.file_changes.as_deref().and_then(|changes| {
                    changes
                        .iter()
                        .find(|fc| normalize_rel_key(&fc.path) == target_key)
                });
                let recorded_before = file_change.and_then(|fc| fc.before_hash.as_deref());
                let recorded_after = file_change.and_then(|fc| fc.after_hash.as_deref());

                if recorded_after == Some(disk_hash.as_str()) {
                    InterruptedToolReconciliation {
                        tool_call_id: tool_call_id.to_owned(),
                        tool_name: record.tool_name.clone(),
                        resolution: InterruptedToolResolution::AppliedVerified,
                        details: format!(
                            "File \"{target_rel}\" mutation completed on disk before process crash (hash verified: {}...). Will not duplicate edit.",
                            short_hash(&disk_hash)
                        ),
                        requires_user_confirmation: false,
                    }
                } else if recorded_before == Some(disk_hash.as_str()) {
                    InterruptedToolReconciliation {
                        tool_call_id: tool_call_id.to_owned(),
                        tool_name: record.tool_name.clone(),
                        resolution: InterruptedToolResolution::NotApplied,
                        details: format!(
                            "File \"{target_rel}\" was not modified on disk before interruption (hash matches pre-edit state: {}...).",
                            short_hash(&disk_hash)
                        ),
                        requires_user_confirmation: false,
                    }
                } else {
                    InterruptedToolReconciliation {
                        tool_call_id: tool_call_id.to_owned(),
                        tool_name: record.tool_name.clone(),
                        resolution: InterruptedToolResolution::Diverged,
                        details: format!(
                            "File \"{target_rel}\" has uncertain disk state (disk hash: {}...).",
                            short_hash(&disk_hash)
                        ),
                        requires_user_confirmation: true,
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => InterruptedToolReconciliation {
                tool_call_id: tool_call_id.to_owned(),
                tool_name: record.tool_name.clone(),
                resolution: InterruptedToolResolution::NotApplied,
                details: format!(
                    "File \"{target_rel}\" does not exist on disk. Mutation was not applied."
                ),
                requires_user_confirmation: false,
            },
            Err(err) => InterruptedToolReconciliation {
                tool_call_id: tool_call_id.to_owned(),
                tool_name: record.tool_name.clone(),
                resolution: InterruptedToolResolution::Diverged,
                details: format!(
                    "Could not read \"{target_rel}\" on disk during recovery ({err})."
                ),
                requires_user_confirmation: true,
            },
        }
    }

    /// Applies a validated recovery report onto an agent target.
    ///
    /// Returns `false` if the report indicates recovery is unsafe or lacks a snapshot.
    pub fn apply_recovery_to_agent<T: RecoveryTarget>(
        &self,
        agent: &mut T,
        report: &RecoveryInspectionReport,
    ) -> bool {
        if !report.can_safely_resume {
            return false;
        }
        let Some(snapshot) = report.snapshot.as_ref() else {
            return false;
        };

        if !snapshot.execution_profile.is_empty() {
            agent.set_execution_profile(&snapshot.execution_profile);
        }
        if !snapshot.objective.is_empty() {
            agent.set_objective(&snapshot.objective);
        }
        for decision in &snapshot.decisions {
            agent.add_decision(decision);
        }

        true
    }
}

fn short_hash(hash: &str) -> &str {
    &hash[..hash.len().min(10)]
}

fn normalize_rel_key(rel_path: &str) -> String {
    let normalized = rel_path.replace('\\', "/");
    let stripped = normalized.strip_prefix("./").unwrap_or(&normalized);
    #[cfg(windows)]
    {
        stripped.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        stripped.to_owned()
    }
}

/// Resolves `rel_path` strictly inside `cwd`, rejecting parent-directory escapes.
fn resolve_within_cwd(cwd: &Path, rel_path: &str) -> Option<PathBuf> {
    let base = fs::canonicalize(cwd)
        .map(|p| crate::security::strip_verbatim_prefix(&p))
        .unwrap_or_else(|_| normalize_lexical(&crate::security::strip_verbatim_prefix(cwd)));
    let normalized_rel = rel_path.replace('\\', "/");
    let candidate = Path::new(&normalized_rel);
    let joined = if candidate.is_absolute() {
        normalize_lexical(&crate::security::strip_verbatim_prefix(candidate))
    } else {
        normalize_lexical(&base.join(candidate))
    };

    if !path_starts_with_ci(&joined, &base) {
        return None;
    }

    let mut ancestor = joined.as_path();
    loop {
        if let Ok(resolved) = fs::canonicalize(ancestor) {
            let resolved = crate::security::strip_verbatim_prefix(&resolved);
            if !path_starts_with_ci(&resolved, &base) {
                return None;
            }
            break;
        }
        match ancestor.parent() {
            Some(parent) if parent != ancestor => ancestor = parent,
            _ => break,
        }
    }

    Some(joined)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn path_starts_with_ci(path: &Path, base: &Path) -> bool {
    #[cfg(windows)]
    {
        let p = path.to_string_lossy().to_lowercase();
        let b = base.to_string_lossy().to_lowercase();
        let p = p.trim_end_matches(['\\', '/']);
        let b = b.trim_end_matches(['\\', '/']);
        p == b
            || p.strip_prefix(b)
                .is_some_and(|rest| rest.starts_with('\\') || rest.starts_with('/'))
    }
    #[cfg(not(windows))]
    {
        path.starts_with(base)
    }
}

// ============================================================================
// Pure-Rust SHA-256 (FIPS 180-4), ISO-8601 UTC timestamp, and UUID v4 helpers
// ============================================================================

fn generate_uuid_v4() -> String {
    let mut seed = Vec::with_capacity(48);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    seed.extend_from_slice(&nanos.to_le_bytes());
    seed.extend_from_slice(&std::process::id().to_le_bytes());
    seed.extend_from_slice(&UUID_COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    let h1 = RandomState::new().build_hasher().finish();
    let h2 = RandomState::new().build_hasher().finish();
    seed.extend_from_slice(&h1.to_le_bytes());
    seed.extend_from_slice(&h2.to_le_bytes());

    let mut b = crate::util::sha256(&seed);
    b[6] = (b[6] & 0x0f) | 0x40; // version 4
    b[8] = (b[8] & 0x3f) | 0x80; // variant RFC 4122

    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static TEST_DIR_COUNTER: AtomicUsize = AtomicUsize::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let n = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let millis = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis();
            let dir =
                std::env::temp_dir().join(format!("{prefix}-{}-{millis}-{n}", std::process::id()));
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

    fn test_redactor() -> PayloadRedactor {
        Arc::new(redact_for_test)
    }

    fn redact_for_test(val: &Value) -> Value {
        redact_value_with_key(val, None)
    }

    fn is_sensitive_test_key(key: &str) -> bool {
        let lower = key.to_ascii_lowercase();
        lower.contains("secret")
            || lower.contains("password")
            || lower.contains("api_key")
            || lower.contains("apikey")
            || lower.contains("access_token")
    }

    fn redact_string_for_test(text: &str) -> String {
        let mut out = text.to_owned();
        if let Some(pos) = out.find("sk-ant-") {
            let end = out[pos..]
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
                .map_or(out.len(), |rel| pos + rel);
            if end - pos >= 20 {
                out.replace_range(pos..end, "[REDACTED_SECRET]");
            }
        }
        // Redact simple API_KEY=... lines
        let lines: Vec<String> = out
            .lines()
            .map(|line| {
                if let Some((k, _)) = line.split_once('=') {
                    if is_sensitive_test_key(k.trim()) {
                        return format!("{}=\"[REDACTED_SECRET]\"", k);
                    }
                }
                line.to_owned()
            })
            .collect();
        lines.join("\n")
    }

    fn redact_value_with_key(val: &Value, key: Option<&str>) -> Value {
        match val {
            Value::String(s) => {
                if let Some(k) = key {
                    if is_sensitive_test_key(k) && !s.is_empty() && s != "[REDACTED_SECRET]" {
                        return Value::String("[REDACTED_SECRET]".to_owned());
                    }
                }
                Value::String(redact_string_for_test(s))
            }
            Value::Array(items) => Value::Array(
                items
                    .iter()
                    .map(|v| redact_value_with_key(v, None))
                    .collect(),
            ),
            Value::Object(map) => {
                let mut out = Map::with_capacity(map.len());
                for (k, v) in map {
                    out.insert(k.clone(), redact_value_with_key(v, Some(k)));
                }
                Value::Object(out)
            }
            other => other.clone(),
        }
    }

    struct MockAgent {
        profile: Map<String, Value>,
        objective: String,
        decisions: Vec<String>,
    }

    impl RecoveryTarget for MockAgent {
        fn set_execution_profile(&mut self, profile: &Map<String, Value>) {
            self.profile = profile.clone();
        }
        fn set_objective(&mut self, objective: &str) {
            self.objective = objective.to_owned();
        }
        fn add_decision(&mut self, decision: &str) {
            self.decisions.push(decision.to_owned());
        }
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"The quick brown fox jumps over the lazy dog"),
            "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"
        );
    }

    #[test]
    fn iso8601_and_uuid_formats_are_valid() {
        let ts = iso8601_now_utc();
        assert_eq!(ts.len(), 24, "unexpected timestamp length: {ts}");
        assert!(ts.ends_with('Z'));
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[7..8], "-");
        assert_eq!(&ts[10..11], "T");
        assert_eq!(&ts[13..14], ":");
        assert_eq!(&ts[16..17], ":");
        assert_eq!(&ts[19..20], ".");

        let u1 = generate_uuid_v4();
        let u2 = generate_uuid_v4();
        assert_ne!(u1, u2);
        assert_eq!(u1.len(), 36);
        assert_eq!(&u1[14..15], "4");
    }

    #[test]
    fn records_append_only_events_atomic_snapshots_and_redacts_secrets() {
        let tmp = TempDir::new("locode-journal-test");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init journal");

        let mock_api_key = ["sk", "ant", "api03", "supersecretkey1234567890abcdef"].join("-");

        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Refactor auth controller",
                    "model": "mock-model",
                    "provider": "anthropic",
                    "executionProfile": { "safetyCeiling": 25 },
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("record task_started");

        journal
            .record_event(
                JournalEventType::ToolCallProposed,
                &serde_json::json!({
                    "toolCallId": "call_1",
                    "toolName": "write_file",
                    "arguments": {
                        "path": ".env",
                        "content": format!("API_KEY={mock_api_key}\nDEBUG=true")
                    }
                }),
                Some("call_1"),
            )
            .expect("record tool_call_proposed");

        let events = journal.read_events().expect("read events");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event_type, JournalEventType::TaskStarted);
        assert_eq!(events[1].event_type, JournalEventType::ToolCallProposed);
        assert_eq!(events[1].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(events[1].checksum.as_deref().map(str::len), Some(16));

        let jsonl = fs::read_to_string(journal.journal_file_path()).expect("read jsonl");
        assert!(!jsonl.contains(&mock_api_key));
        assert!(jsonl.contains("[REDACTED_SECRET]"));

        let snapshot = journal
            .create_snapshot(Some(SnapshotUpdate {
                pending_objectives: Some(vec!["Step 2: Add validation".to_owned()]),
                completed_objectives: Some(vec!["Step 1: Setup".to_owned()]),
                decisions: Some(vec!["Use Argon2 hashing".to_owned()]),
                checkpoint: None,
            }))
            .expect("create snapshot");

        assert_eq!(snapshot.version, CURRENT_JOURNAL_VERSION);
        assert_eq!(snapshot.last_seq, 2);
        assert_eq!(snapshot.pending_objectives[0], "Step 2: Add validation");
        assert_eq!(snapshot.decisions[0], "Use Argon2 hashing");

        let loaded = journal.read_snapshot().expect("snapshot should exist");
        assert_eq!(loaded.last_seq, 2);
        assert!(loaded.tool_calls["call_1"].proposed);
    }

    #[test]
    fn read_only_journal_refuses_record_event() {
        let tmp = TempDir::new("locode-journal-ro");
        let mut journal =
            ExecutionJournal::open_read_only(ExecutionJournalOptions::new(tmp.path()));
        let err = journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({ "objective": "fail" }),
                None,
            )
            .expect_err("read-only journal must refuse writes");
        assert!(matches!(err, JournalError::RedactorRequired));
    }

    #[test]
    fn truncates_long_utf8_strings_safely() {
        let tmp = TempDir::new("locode-journal-trunc");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        let long_text: String = "é".repeat(2500);
        let evt = journal
            .record_event(
                JournalEventType::TaskFailed,
                &serde_json::json!({
                    "error": long_text,
                    "consecutiveFailures": 3
                }),
                None,
            )
            .expect("record long utf8 payload");
        let err_str = evt.payload["error"].as_str().expect("string error");
        assert!(err_str.ends_with(TRUNCATED_SUFFIX));
        let prefix = err_str.strip_suffix(TRUNCATED_SUFFIX).expect("suffix");
        assert_eq!(prefix.chars().count(), MAX_JOURNAL_STRING_CHARS);
    }

    #[test]
    fn interruption_after_tool_proposed_before_execution() {
        let tmp = TempDir::new("locode-crash-proposed");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Update dependencies",
                    "model": "mock-model",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .record_event(
                JournalEventType::ToolCallProposed,
                &serde_json::json!({
                    "toolCallId": "call_crash_1",
                    "toolName": "edit_file",
                    "arguments": {
                        "path": "package.json",
                        "target_content": "1.0.0",
                        "replacement_content": "1.0.1"
                    }
                }),
                Some("call_crash_1"),
            )
            .expect("proposed");
        journal.create_snapshot(None).expect("snapshot");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery
            .inspect_workspace_and_journal()
            .expect("inspect recovery");

        assert!(report.has_journal);
        assert_eq!(report.reconciled_tools.len(), 1);
        assert_eq!(report.reconciled_tools[0].tool_call_id, "call_crash_1");
        assert_eq!(
            report.reconciled_tools[0].resolution,
            InterruptedToolResolution::Unexecuted
        );
        assert!(!report.reconciled_tools[0].requires_user_confirmation);
        assert!(report.can_safely_resume);
    }

    #[test]
    fn interruption_after_edit_changes_file_before_tool_result() {
        let tmp = TempDir::new("locode-crash-mid-edit");
        let file_rel = "config.json";
        let initial = r#"{"version":"1.0"}"#;
        let updated = r#"{"version":"2.0"}"#;
        fs::write(tmp.path().join(file_rel), initial).expect("write initial");

        let before_hash = sha256_hex(initial.as_bytes());
        let after_hash = sha256_hex(updated.as_bytes());

        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Bump config version",
                    "model": "mock-model",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .record_event(
                JournalEventType::ToolCallProposed,
                &serde_json::json!({
                    "toolCallId": "call_edit_1",
                    "toolName": "edit_file",
                    "arguments": { "path": file_rel }
                }),
                Some("call_edit_1"),
            )
            .expect("proposed");
        journal
            .record_event(
                JournalEventType::ToolExecutionStarted,
                &serde_json::json!({
                    "toolCallId": "call_edit_1",
                    "toolName": "edit_file",
                    "startTime": 1_700_000_000_000u64
                }),
                Some("call_edit_1"),
            )
            .expect("started");

        fs::write(tmp.path().join(file_rel), updated).expect("write updated");
        journal
            .record_event(
                JournalEventType::FileChangeRecorded,
                &serde_json::json!({
                    "toolCallId": "call_edit_1",
                    "path": file_rel,
                    "beforeHash": before_hash,
                    "afterHash": after_hash,
                    "changed": true
                }),
                Some("call_edit_1"),
            )
            .expect("file_change_recorded");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");

        assert_eq!(report.reconciled_tools.len(), 1);
        assert_eq!(
            report.reconciled_tools[0].resolution,
            InterruptedToolResolution::AppliedVerified
        );
        assert!(!report.reconciled_tools[0].requires_user_confirmation);
        assert!(report.reconciled_tools[0]
            .details
            .contains("mutation completed on disk before process crash"));
        assert!(report.can_safely_resume);
    }

    #[test]
    fn interruption_edit_not_applied_and_passive_read_tools() {
        let tmp = TempDir::new("locode-crash-not-applied");
        let file_rel = "state.txt";
        let initial = "original\n";
        fs::write(tmp.path().join(file_rel), initial).expect("write initial");
        let before_hash = sha256_hex(initial.as_bytes());
        let after_hash = sha256_hex(b"updated\n");

        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Test passive and unapplied edit",
                    "model": "mock-model",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .record_event(
                JournalEventType::ToolCallProposed,
                &serde_json::json!({
                    "toolCallId": "read_1",
                    "toolName": "view_file",
                    "arguments": { "path": file_rel }
                }),
                Some("read_1"),
            )
            .expect("proposed read");
        journal
            .record_event(
                JournalEventType::ToolExecutionStarted,
                &serde_json::json!({
                    "toolCallId": "read_1",
                    "toolName": "view_file",
                    "startTime": 1_700_000_000_001u64
                }),
                Some("read_1"),
            )
            .expect("started read");
        journal
            .record_event(
                JournalEventType::ToolCallProposed,
                &serde_json::json!({
                    "toolCallId": "edit_1",
                    "toolName": "write_file",
                    "arguments": { "path": file_rel }
                }),
                Some("edit_1"),
            )
            .expect("proposed edit");
        journal
            .record_event(
                JournalEventType::ToolExecutionStarted,
                &serde_json::json!({
                    "toolCallId": "edit_1",
                    "toolName": "write_file",
                    "startTime": 1_700_000_000_002u64
                }),
                Some("edit_1"),
            )
            .expect("started edit");
        // Record before/after hashes without adding to top-level fileHashes (simulate pre-write record)
        journal
            .create_snapshot(None)
            .expect("create snapshot baseline");

        // Manually inject fileChanges on the snapshot tool record matching TS not_applied branch
        let mut snap = journal.read_snapshot().expect("snapshot");
        snap.tool_calls
            .get_mut("edit_1")
            .expect("edit_1")
            .file_changes = Some(vec![DurableFileChange {
            path: file_rel.to_owned(),
            before_hash: Some(before_hash),
            after_hash: Some(after_hash),
            changed: true,
        }]);
        fs::write(
            journal.snapshot_file_path(),
            serde_json::to_string_pretty(&snap).expect("serialize"),
        )
        .expect("write snapshot");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");
        assert!(report.can_safely_resume);

        let read_rec = report
            .reconciled_tools
            .iter()
            .find(|r| r.tool_call_id == "read_1")
            .expect("read_1");
        assert_eq!(
            read_rec.resolution,
            InterruptedToolResolution::PassiveInterrupted
        );
        assert!(!read_rec.requires_user_confirmation);

        let edit_rec = report
            .reconciled_tools
            .iter()
            .find(|r| r.tool_call_id == "edit_1")
            .expect("edit_1");
        assert_eq!(edit_rec.resolution, InterruptedToolResolution::NotApplied);
        assert!(!edit_rec.requires_user_confirmation);
    }

    #[test]
    fn interruption_during_non_idempotent_shell_command_requires_confirmation() {
        let tmp = TempDir::new("locode-crash-cmd");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Run migration",
                    "model": "mock-model",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .record_event(
                JournalEventType::ToolCallProposed,
                &serde_json::json!({
                    "toolCallId": "call_cmd_1",
                    "toolName": "run_command",
                    "arguments": { "command": "npm run migrate:database" }
                }),
                Some("call_cmd_1"),
            )
            .expect("proposed");
        journal
            .record_event(
                JournalEventType::ToolExecutionStarted,
                &serde_json::json!({
                    "toolCallId": "call_cmd_1",
                    "toolName": "run_command",
                    "startTime": 1_700_000_000_000u64
                }),
                Some("call_cmd_1"),
            )
            .expect("started");
        journal.create_snapshot(None).expect("snapshot");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");

        assert_eq!(report.reconciled_tools.len(), 1);
        assert_eq!(
            report.reconciled_tools[0].resolution,
            InterruptedToolResolution::UncertainNonIdempotent
        );
        assert!(report.reconciled_tools[0].requires_user_confirmation);
        assert!(!report.can_safely_resume);
        assert_eq!(
            report.recommendation,
            RecoveryRecommendation::ReconcileWithUser
        );
    }

    #[test]
    fn interruption_preserves_failed_verification_status() {
        let tmp = TempDir::new("locode-crash-verif");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Implement feature",
                    "model": "mock-model",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .record_typed_event(
                JournalEventType::VerificationCompleted,
                &VerificationCompletedPayload {
                    command: "npm test".to_owned(),
                    category: VerificationCategory::Test,
                    status: VerificationStatus::Failed,
                    passed: false,
                    summary: "1 test failed".to_owned(),
                },
                None,
            )
            .expect("verification_completed");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");

        let last_verif = report.last_verification.expect("last verification");
        assert_eq!(last_verif.status, VerificationStatus::Failed);
        assert!(!last_verif.passed);
        assert_eq!(last_verif.summary, "1 test failed");
    }

    #[test]
    fn tolerates_corrupted_partial_journal_lines_and_replays_valid_events() {
        let tmp = TempDir::new("locode-corrupt-journal");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Task with abrupt power kill",
                    "model": "mock-model",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");

        // Append truncated JSON line + invalid UTF-8 bytes
        let mut f = OpenOptions::new()
            .append(true)
            .open(journal.journal_file_path())
            .expect("open append");
        f.write_all(b"{\"version\":1,\"seq\":2,\"type\":\"tool_call_proposed\",\"payloa\n")
            .expect("write corrupt json");
        f.write_all(&[0xff, 0xfe, b'\n'])
            .expect("write invalid utf8");
        drop(f);

        let read = journal.read_events_with_stats().expect("read events");
        assert_eq!(read.events.len(), 1);
        assert_eq!(read.skipped_corrupt_lines, 2);
        assert_eq!(read.events[0].seq, 1);
        assert_eq!(read.events[0].event_type, JournalEventType::TaskStarted);

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");
        assert!(report.has_journal);
        assert_eq!(report.skipped_corrupt_lines, 2);
        assert_eq!(report.snapshot.expect("snapshot").last_seq, 1);
    }

    #[test]
    fn detects_workspace_file_hash_divergence_and_invalidates_verification() {
        let tmp = TempDir::new("locode-divergence");
        let file_rel = "index.ts";
        let confirmed = "export const x = 1;";
        fs::write(tmp.path().join(file_rel), confirmed).expect("write confirmed");
        let confirmed_hash = sha256_hex(confirmed.as_bytes());

        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Track state",
                    "model": "mock-model",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .record_event(
                JournalEventType::FileChangeRecorded,
                &serde_json::json!({
                    "path": file_rel,
                    "afterHash": confirmed_hash,
                    "changed": true
                }),
                None,
            )
            .expect("file_change");
        journal
            .record_typed_event(
                JournalEventType::VerificationCompleted,
                &VerificationCompletedPayload {
                    command: "npm test".to_owned(),
                    category: VerificationCategory::Test,
                    status: VerificationStatus::Passed,
                    passed: true,
                    summary: "Tests passed".to_owned(),
                },
                None,
            )
            .expect("verification");

        fs::write(
            tmp.path().join(file_rel),
            "export const x = 999; // external edit",
        )
        .expect("external edit");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");

        assert_eq!(report.divergences.len(), 1);
        assert!(report.divergences[0].contains("hash diverged"));
        assert!(!report.can_safely_resume);
        assert_eq!(
            report.recommendation,
            RecoveryRecommendation::ReconcileWithUser
        );
        let verif = report.last_verification.expect("last verification");
        assert!(!verif.is_valid);
        assert!(!verif.passed);
    }

    #[test]
    fn rejects_traversal_paths_during_recovery_hash_check() {
        let tmp = TempDir::new("locode-traversal");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Traversal test",
                    "model": "mock",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .record_event(
                JournalEventType::FileChangeRecorded,
                &serde_json::json!({
                    "path": "../../outside-secret.txt",
                    "afterHash": "deadbeef",
                    "changed": true
                }),
                None,
            )
            .expect("file_change");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");
        assert_eq!(report.divergences.len(), 1);
        assert!(report.divergences[0].contains("outside workspace root"));
        assert!(!report.can_safely_resume);
    }

    #[test]
    fn finished_task_cannot_be_resumed() {
        let tmp = TempDir::new("locode-finished");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Done task",
                    "model": "mock",
                    "provider": "ollama",
                    "executionProfile": {},
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .record_typed_event(
                JournalEventType::TaskCompleted,
                &TaskCompletedPayload {
                    final_status: TaskFinalStatus::Success,
                    total_turns: 2,
                    total_tool_calls: 3,
                    summary: Some("All done".to_owned()),
                },
                None,
            )
            .expect("task_completed");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");
        assert!(!report.can_safely_resume);
        assert_eq!(report.recommendation, RecoveryRecommendation::Abort);
        assert!(report.reason.unwrap_or_default().contains("completed"));
    }

    #[test]
    fn end_to_end_recovery_restores_objectives_and_profile() {
        let tmp = TempDir::new("locode-e2e-recovery");
        let mut journal =
            ExecutionJournal::new(ExecutionJournalOptions::new(tmp.path()), test_redactor());
        journal.init().expect("init");
        journal
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Refactor database models",
                    "model": "mock-recovery-model",
                    "provider": "ollama",
                    "executionProfile": {
                        "safetyCeiling": 42,
                        "privacyPolicy": {
                            "allowWebAccess": false,
                            "allowFullRepoContext": false
                        }
                    },
                    "cwd": tmp.path().to_string_lossy()
                }),
                None,
            )
            .expect("task_started");
        journal
            .create_snapshot(Some(SnapshotUpdate {
                pending_objectives: Some(vec![
                    "Add foreign keys".to_owned(),
                    "Write migration".to_owned(),
                ]),
                completed_objectives: Some(vec!["Design schema".to_owned()]),
                decisions: Some(vec!["Use UUID v4 for primary keys".to_owned()]),
                checkpoint: Some("<context_checkpoint>goal</context_checkpoint>".to_owned()),
            }))
            .expect("snapshot");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");
        assert!(report.can_safely_resume);

        let mut agent = MockAgent {
            profile: Map::new(),
            objective: String::new(),
            decisions: Vec::new(),
        };
        assert!(recovery.apply_recovery_to_agent(&mut agent, &report));
        assert_eq!(agent.profile["safetyCeiling"], 42);
        assert_eq!(agent.profile["privacyPolicy"]["allowWebAccess"], false);
        assert_eq!(agent.objective, "Refactor database models");
        assert!(agent
            .decisions
            .contains(&"Use UUID v4 for primary keys".to_owned()));
        assert_eq!(
            report.snapshot.expect("snapshot").checkpoint.as_deref(),
            Some("<context_checkpoint>goal</context_checkpoint>")
        );
    }

    #[test]
    fn deserializes_typescript_generated_snapshot_fixture_and_preserves_not_run_status() {
        let tmp = TempDir::new("locode-ts-fixture");
        let journal_dir = tmp.path().join(".locode").join("journal");
        fs::create_dir_all(&journal_dir).expect("mkdir");

        let ts_snapshot = r#"{
  "version": 1,
  "sessionId": "11111111-2222-4333-8444-555555555555",
  "taskId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
  "lastSeq": 4,
  "updatedAt": "2026-12-26T12:00:00.000Z",
  "objective": "Compat check",
  "model": "qwen3",
  "provider": "llamacpp",
  "executionProfile": { "safetyCeiling": 60 },
  "pendingObjectives": ["verify"],
  "completedObjectives": [],
  "decisions": ["keep schema v1"],
  "fileHashes": {},
  "toolCalls": {
    "tc_1": {
      "toolCallId": "tc_1",
      "toolName": "edit_file",
      "proposed": true,
      "permissionDecision": "allow",
      "permissionAllowed": true,
      "started": true,
      "completed": true,
      "status": "success",
      "isError": false
    }
  },
  "verificationResults": {
    "npm test": {
      "category": "test",
      "status": "not-run",
      "passed": false,
      "command": "npm test",
      "summary": "skipped"
    }
  },
  "taskState": "running"
}"#;
        fs::write(journal_dir.join("snapshot.json"), ts_snapshot).expect("write fixture");

        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");
        assert!(report.has_journal);
        assert!(report.can_safely_resume);
        assert_eq!(
            report.session_id.as_deref(),
            Some("11111111-2222-4333-8444-555555555555")
        );
        let verif = report.last_verification.expect("verification");
        assert_eq!(verif.status, VerificationStatus::NotRun);
        assert!(!verif.passed);
    }

    #[test]
    fn empty_workspace_reports_no_journal() {
        let tmp = TempDir::new("locode-empty-journal");
        let mut recovery = JournalRecoveryManager::new(tmp.path(), None);
        let report = recovery.inspect_workspace_and_journal().expect("inspect");
        assert!(!report.has_journal);
        assert!(!report.can_safely_resume);
        assert_eq!(report.recommendation, RecoveryRecommendation::Abort);
    }

    #[test]
    fn verification_completed_payload_serializes_all_status_variants() {
        for (status, expected) in [
            (VerificationStatus::Passed, "passed"),
            (VerificationStatus::Failed, "failed"),
            (VerificationStatus::NotRun, "not-run"),
            (VerificationStatus::Inconclusive, "inconclusive"),
        ] {
            let payload = VerificationCompletedPayload {
                command: "cargo test".to_owned(),
                category: VerificationCategory::Test,
                status,
                passed: status == VerificationStatus::Passed,
                summary: "check".to_owned(),
            };
            let v = serde_json::to_value(&payload).expect("serialize");
            assert_eq!(v["status"], expected);
            assert_eq!(v["category"], "test");
            let back: VerificationCompletedPayload =
                serde_json::from_value(v).expect("deserialize");
            assert_eq!(back, payload);
        }
    }

    #[test]
    fn replays_out_of_order_events_deterministically_and_matches_checksum_formula() {
        let tmp = TempDir::new("locode-journal-replay");
        let journal_dir = tmp.path().join(".locode").join("journal");
        fs::create_dir_all(&journal_dir).expect("mkdir");

        // Write seq=2 before seq=1 to verify sorting on replay.
        let evt2 = r#"{"version":1,"sessionId":"s1","taskId":"t1","seq":2,"timestamp":"2026-12-26T00:00:02.000Z","type":"task_completed","payload":{"finalStatus":"success","totalTurns":1,"totalToolCalls":0}}"#;
        let evt1 = r#"{"version":1,"sessionId":"s1","taskId":"t1","seq":1,"timestamp":"2026-12-26T00:00:01.000Z","type":"task_started","payload":{"objective":"Replay me","model":"m","provider":"p","executionProfile":{"safetyCeiling":10},"cwd":"."}}"#;
        fs::write(
            journal_dir.join("journal.jsonl"),
            format!("{evt2}\n{evt1}\n"),
        )
        .expect("write jsonl");

        let mut ro = ExecutionJournal::open_read_only(ExecutionJournalOptions::new(tmp.path()));
        ro.init().expect("init replay");
        let snap = ro.snapshot();
        assert_eq!(snap.last_seq, 2);
        assert_eq!(snap.objective, "Replay me");
        assert_eq!(snap.execution_profile["safetyCeiling"], 10);
        assert_eq!(snap.task_state, TaskLifecycleState::Completed);

        // Verify checksum formula matches TS: sha256(`${seq}:${type}:${timestamp}:${JSON.stringify(payload)}`).slice(0,16)
        let mut rw = ExecutionJournal::new(
            ExecutionJournalOptions {
                cwd: tmp.path().to_path_buf(),
                journal_dir: Some(tmp.path().join("j2")),
                session_id: Some("s2".to_owned()),
                task_id: Some("t2".to_owned()),
            },
            test_redactor(),
        );
        let recorded = rw
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({ "a": 1 }),
                None,
            )
            .expect("record");
        let expected_input = format!(
            "{}:{}:{}:{}",
            recorded.seq,
            recorded.event_type.as_str(),
            recorded.timestamp,
            serde_json::to_string(&recorded.payload).expect("json")
        );
        assert_eq!(
            recorded.checksum.as_deref(),
            Some(&sha256_hex(expected_input.as_bytes())[..16])
        );
    }

    #[test]
    fn init_replays_tail_events_after_matching_version_snapshot_and_advances_seq() {
        let tmp = TempDir::new("locode-journal-tail-replay");
        let journal_dir = tmp.path().join(".locode").join("journal");
        fs::create_dir_all(&journal_dir).expect("mkdir");

        // Record event 1 (TaskStarted) and event 2 (FileChangeRecorded milestone -> writes snapshot.json at seq=2).
        let mut j1 = ExecutionJournal::new(
            ExecutionJournalOptions {
                cwd: tmp.path().to_path_buf(),
                journal_dir: Some(journal_dir.clone()),
                session_id: Some("sess-tail".to_owned()),
                task_id: Some("task-tail".to_owned()),
            },
            test_redactor(),
        );
        j1.init().expect("init j1");
        let e1 = j1
            .record_event(
                JournalEventType::TaskStarted,
                &serde_json::json!({
                    "objective": "Tail replay test",
                    "model": "m",
                    "provider": "p",
                    "executionProfile": {},
                    "cwd": "."
                }),
                None,
            )
            .expect("record e1");
        assert_eq!(e1.seq, 1);

        let e2 = j1
            .record_event(
                JournalEventType::FileChangeRecorded,
                &serde_json::json!({
                    "path": "a.rs",
                    "afterHash": "abc123",
                    "changed": true
                }),
                None,
            )
            .expect("record e2");
        assert_eq!(e2.seq, 2);

        // Append non-milestone tail events (seq=3, 4) that do NOT rewrite snapshot.json.
        let e3 = j1
            .record_event(
                JournalEventType::ToolCallProposed,
                &serde_json::json!({
                    "toolCallId": "tc_tail",
                    "toolName": "edit_file",
                    "arguments": { "path": "a.rs" }
                }),
                Some("tc_tail"),
            )
            .expect("record e3");
        assert_eq!(e3.seq, 3);

        let e4 = j1
            .record_event(
                JournalEventType::ToolExecutionStarted,
                &serde_json::json!({
                    "toolCallId": "tc_tail",
                    "toolName": "edit_file",
                    "startTime": 12345
                }),
                Some("tc_tail"),
            )
            .expect("record e4");
        assert_eq!(e4.seq, 4);

        // Confirm snapshot.json on disk is stale at lastSeq == 2.
        let on_disk_snap = j1.read_snapshot().expect("snapshot on disk");
        assert_eq!(on_disk_snap.version, CURRENT_JOURNAL_VERSION);
        assert_eq!(on_disk_snap.last_seq, 2);
        assert!(!on_disk_snap.tool_calls.contains_key("tc_tail"));

        // Reopen journal: init() must load snapshot (seq=2) AND replay tail events (seq=3, 4).
        let mut j2 = ExecutionJournal::new(
            ExecutionJournalOptions {
                cwd: tmp.path().to_path_buf(),
                journal_dir: Some(journal_dir),
                session_id: None,
                task_id: None,
            },
            test_redactor(),
        );
        j2.init().expect("init j2");
        let replayed = j2.snapshot();
        assert_eq!(replayed.last_seq, 4);
        assert_eq!(replayed.objective, "Tail replay test");
        assert_eq!(
            replayed.file_hashes.get("a.rs").map(String::as_str),
            Some("abc123")
        );
        let tc = replayed
            .tool_calls
            .get("tc_tail")
            .expect("tail tool call must be replayed from journal.jsonl");
        assert!(tc.proposed);
        assert!(tc.started);
        assert!(!tc.completed);

        // Next recorded event must advance strictly past seq=4 (no collision with seq=3!).
        let e5 = j2
            .record_event(
                JournalEventType::ToolExecutionCompleted,
                &serde_json::json!({
                    "toolCallId": "tc_tail",
                    "toolName": "edit_file",
                    "status": "success",
                    "isError": false,
                    "durationMs": 5,
                    "outputSummary": "ok"
                }),
                Some("tc_tail"),
            )
            .expect("record e5");
        assert_eq!(e5.seq, 5);
        assert_eq!(j2.snapshot().last_seq, 5);
        assert!(j2.snapshot().tool_calls["tc_tail"].completed);
    }

    #[test]
    fn recovery_manager_detects_interrupted_tail_tool_after_stale_snapshot_and_corrupt_line() {
        let tmp = TempDir::new("locode-journal-tail-recovery");
        let journal_dir = tmp.path().join(".locode").join("journal");
        fs::create_dir_all(&journal_dir).expect("mkdir");
        fs::write(tmp.path().join("a.rs"), "fn main() {}\n").expect("write a.rs");
        let a_hash = sha256_hex(b"fn main() {}\n");

        let mut j = ExecutionJournal::new(
            ExecutionJournalOptions {
                cwd: tmp.path().to_path_buf(),
                journal_dir: Some(journal_dir.clone()),
                session_id: Some("sess-rec".to_owned()),
                task_id: Some("task-rec".to_owned()),
            },
            test_redactor(),
        );
        j.init().expect("init");
        j.record_event(
            JournalEventType::TaskStarted,
            &serde_json::json!({
                "objective": "Recover interrupted tail",
                "model": "m",
                "provider": "p",
                "executionProfile": {},
                "cwd": "."
            }),
            None,
        )
        .expect("e1");
        j.record_event(
            JournalEventType::FileChangeRecorded,
            &serde_json::json!({
                "path": "a.rs",
                "afterHash": a_hash,
                "changed": true
            }),
            None,
        )
        .expect("e2");
        j.record_event(
            JournalEventType::ToolCallProposed,
            &serde_json::json!({
                "toolCallId": "tc_interrupted",
                "toolName": "run_command",
                "arguments": { "command": "echo hi" }
            }),
            Some("tc_interrupted"),
        )
        .expect("e3");
        j.record_event(
            JournalEventType::ToolExecutionStarted,
            &serde_json::json!({
                "toolCallId": "tc_interrupted",
                "toolName": "run_command",
                "startTime": 1000
            }),
            Some("tc_interrupted"),
        )
        .expect("e4");

        // Append a torn/corrupt trailing line simulating a crash mid-append.
        let mut f = OpenOptions::new()
            .append(true)
            .open(j.journal_file_path())
            .expect("open journal");
        f.write_all(b"{\"version\":1,\"seq\":5,\"type\":\"tool_exec")
            .expect("write torn line");
        drop(f);

        assert_eq!(j.read_snapshot().expect("snap").last_seq, 2);

        let mut mgr = JournalRecoveryManager::new(tmp.path(), Some(journal_dir));
        let report = mgr.inspect_workspace_and_journal().expect("inspect");
        assert!(report.has_journal);
        assert_eq!(report.skipped_corrupt_lines, 1);
        assert_eq!(report.snapshot.as_ref().expect("snap").last_seq, 4);
        assert_eq!(report.reconciled_tools.len(), 1);
        assert_eq!(report.reconciled_tools[0].tool_call_id, "tc_interrupted");
        assert_eq!(
            report.reconciled_tools[0].resolution,
            InterruptedToolResolution::UncertainNonIdempotent
        );
        assert!(!report.can_safely_resume);
    }

    #[test]
    fn corrupt_journal_line_blocks_safe_resume_even_without_interrupted_tools() {
        let tmp = TempDir::new("locode-journal-corrupt-block");
        let journal_dir = tmp.path().join(".locode").join("journal");
        let opts = ExecutionJournalOptions {
            cwd: tmp.path().to_path_buf(),
            journal_dir: Some(journal_dir.clone()),
            session_id: Some("sess-c".to_owned()),
            task_id: Some("task-c".to_owned()),
        };
        let mut j = ExecutionJournal::new(opts, Arc::new(|v| v.clone()));
        j.init().expect("init");
        j.record_event(
            JournalEventType::TaskStarted,
            &serde_json::json!({
                "objective": "demo",
                "model": "m",
                "provider": "p",
                "executionProfile": {},
                "cwd": tmp.path().to_string_lossy()
            }),
            None,
        )
        .expect("e1");
        let mut f = OpenOptions::new()
            .append(true)
            .open(j.journal_file_path())
            .expect("open");
        f.write_all(b"not valid json\n").expect("write corrupt");
        drop(f);

        let mut mgr = JournalRecoveryManager::new(tmp.path(), Some(journal_dir));
        let report = mgr.inspect_workspace_and_journal().expect("inspect");
        assert_eq!(report.skipped_corrupt_lines, 1);
        assert!(!report.can_safely_resume);
        assert_eq!(
            report.recommendation,
            RecoveryRecommendation::ReconcileWithUser
        );
    }

    #[test]
    fn reconcile_handles_multi_edit_file_and_normalizes_paths() {
        let tmp = TempDir::new("locode-journal-multi-edit");
        let sub = tmp.path().join("src");
        fs::create_dir_all(&sub).expect("mkdir");
        let f1 = sub.join("a.rs");
        let f2 = sub.join("b.rs");
        fs::write(&f1, b"after a").expect("write a");
        fs::write(&f2, b"after b").expect("write b");
        let h1 = sha256_hex(b"after a");
        let h2 = sha256_hex(b"after b");

        let journal_dir = tmp.path().join(".locode").join("journal");
        let opts = ExecutionJournalOptions {
            cwd: tmp.path().to_path_buf(),
            journal_dir: Some(journal_dir.clone()),
            session_id: Some("sess-m".to_owned()),
            task_id: Some("task-m".to_owned()),
        };
        let mut j = ExecutionJournal::new(opts, Arc::new(|v| v.clone()));
        j.init().expect("init");
        j.record_event(
            JournalEventType::ToolCallProposed,
            &serde_json::json!({
                "toolCallId": "tc_me",
                "toolName": "multi_edit_file",
                "arguments": {
                    "files": [
                        { "path": "src\\a.rs", "edits": [] },
                        { "path": "./src/b.rs", "edits": [] }
                    ]
                }
            }),
            Some("tc_me"),
        )
        .expect("propose");
        j.record_event(
            JournalEventType::ToolExecutionStarted,
            &serde_json::json!({
                "toolCallId": "tc_me",
                "toolName": "multi_edit_file",
                "startTime": 100
            }),
            Some("tc_me"),
        )
        .expect("start");
        j.record_event(
            JournalEventType::FileChangeRecorded,
            &serde_json::json!({
                "toolCallId": "tc_me",
                "path": "src/a.rs",
                "beforeHash": sha256_hex(b"before a"),
                "afterHash": h1,
                "changed": true
            }),
            Some("tc_me"),
        )
        .expect("fc1");
        j.record_event(
            JournalEventType::FileChangeRecorded,
            &serde_json::json!({
                "toolCallId": "tc_me",
                "path": "src\\b.rs",
                "beforeHash": sha256_hex(b"before b"),
                "afterHash": h2,
                "changed": true
            }),
            Some("tc_me"),
        )
        .expect("fc2");

        let mut mgr = JournalRecoveryManager::new(tmp.path(), Some(journal_dir));
        let report = mgr.inspect_workspace_and_journal().expect("inspect");
        let rec = report
            .reconciled_tools
            .iter()
            .find(|r| r.tool_call_id == "tc_me")
            .expect("multi_edit reconciliation");
        assert_eq!(rec.resolution, InterruptedToolResolution::AppliedVerified);
        assert!(!rec.requires_user_confirmation);
    }
}

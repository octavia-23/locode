//! Desktop persistence and estimation stores ported from `desktop/memory.ts`,
//! `desktop/prompts.ts`, `desktop/metrics.ts`, `desktop/diagnostics.ts`,
//! `desktop/image-formats.ts`, `desktop/demos.ts`, `desktop/changes.ts`,
//! `desktop/git.ts`, and `desktop/workspace.ts`.

pub mod changes;
pub mod demos;
pub mod diagnostics;
pub mod git;
pub mod host;
pub mod image_formats;
pub mod memory;
pub mod metrics;
pub mod prompts;
pub mod terminal;
pub mod workspace;

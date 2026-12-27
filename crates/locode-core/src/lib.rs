//! Core library for Locode.

pub mod agent;
pub mod config;
pub mod desktop_store;
pub mod engine;
pub mod git_checkpoint;
pub mod hardware;
pub mod journal;
pub mod mcp;
pub mod memory;
pub mod providers;
pub mod runtime;
pub mod secret_redactor;
pub mod security;
pub mod tool_parser;
pub mod tools;
pub mod types;
pub mod util;
pub mod version;

pub use version::LOCODE_VERSION;

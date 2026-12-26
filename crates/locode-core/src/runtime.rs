//! Local inference runtime, GGUF parsing, hardware planning, catalog, and tuning.

pub mod autotune;
pub mod calibration;
pub mod catalog;
pub mod discovery;
pub mod gguf;
pub mod ple;
pub mod pricing;
pub mod profiles;
pub mod recommendations;
pub mod sysmem;
pub mod tensors;

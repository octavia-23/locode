//! Runtime profiles, pricing, GGUF inspection, tensor spill, PLE discovery,
//! system memory probing, and local model discovery.

pub mod discovery;
pub mod gguf;
pub mod ple;
pub mod pricing;
pub mod profiles;
pub mod sysmem;
pub mod tensors;

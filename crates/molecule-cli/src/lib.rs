//! Reference embedder for molecule agents: `molecule run`.
pub mod cli;
pub mod config;
pub mod git;
pub mod model;

pub use cli::run;

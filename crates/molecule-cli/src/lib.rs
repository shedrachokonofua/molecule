//! Reference embedder for molecule agents: `molecule run`.
pub mod cli;
pub mod components;
pub mod config;
pub mod git;
pub mod model;
pub mod paths;
pub mod sessions;

pub use cli::run;

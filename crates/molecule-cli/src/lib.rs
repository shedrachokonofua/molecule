//! Reference embedder for molecule agents: `molecule run` and `molecule chat`.
pub mod cli;
pub mod components;
pub mod config;
pub mod git;
pub mod interactive;
pub mod model;
pub mod paths;
pub mod sessions;
pub mod trajectory;

pub use cli::run;

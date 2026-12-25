pub mod anchor;
pub mod batch;
pub(crate) mod canonical_json;
pub mod chunking;
pub mod code;
/// Every command's tier and write scope, one row each (g8). Tests only.
#[cfg(test)]
mod command_table;
pub mod config;
pub mod daemon_client;
pub mod db;
pub mod dispatch;
pub mod embedding_profile;
pub mod figures;
pub mod graph;
pub mod graphable;
pub mod home;
pub mod ingest_jobs;
pub mod ingest_routing;
pub mod palette;
pub mod persephone;
pub mod pipeline;
pub mod reading;
pub mod retrieval;
pub mod schema_apply;
pub mod service;
pub mod source_git;
/// Throwaway-database harness for write tests. Feature-gated: see the module.
#[cfg(feature = "test-support")]
pub mod test_support;
pub mod training;
pub mod workspace;
pub mod workspace_setup;

pub use config::HadesConfig;

// Compile the shared private socket fixture once for all library unit modules.
#[cfg(test)]
use db::{ArangoClient, ArangoPool};
#[cfg(test)]
#[path = "../tests/common/cursor_mock.rs"]
pub(crate) mod cursor_mock;

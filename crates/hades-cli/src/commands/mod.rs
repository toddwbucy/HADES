//! CLI subcommand definitions.
//!
//! Each module defines a clap `Subcommand` enum mirroring the
//! corresponding Python Typer command group in HADES.

pub mod codebase;
pub mod codebase_drift;
pub mod codebase_ingest;
pub mod codebase_mgmt;
mod codebase_persist;
pub mod codebase_prune;
pub mod codebase_retire;
pub mod codebase_validate;
pub mod daemon;
pub mod db;
pub mod db_graph;
pub mod db_read;
pub mod db_schema;
pub mod db_search;
pub mod db_setup;
pub mod db_write;
pub mod embed;
pub mod embed_mgmt;
pub mod graph_embed;
pub mod graph_embed_query;
pub mod graph_embed_train;
pub mod graph_embed_update;
pub mod graphable;
pub mod home_read;
pub mod ingest;
pub mod mcp_accounts;
pub mod mcp_client_certs;
pub mod mcp_clients;
pub mod mcp_server;
pub mod mcp_tls;
pub mod mcp_user_files;
pub mod output;
pub mod reading;
pub mod schema;
pub mod smell;
pub mod smell_mgmt;
pub mod system;
pub mod task;
pub mod task_mgmt;
pub mod tools;
pub mod user;
pub mod user_add;
pub mod user_agent;
pub mod user_arango;
pub mod user_certs;
pub mod user_list;
pub mod user_remove;
pub mod user_rotate;
pub mod user_secrets;
pub mod user_store;
pub mod user_transfer;

mod transport_limits;

#[cfg(test)]
use hades_core::db::{ArangoClient, ArangoPool};
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../hades-core/tests/common/cursor_mock.rs"]
mod cursor_mock;

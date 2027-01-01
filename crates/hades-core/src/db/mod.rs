//! ArangoDB client for HADES.
//!
//! Provides async HTTP access to ArangoDB over Unix domain sockets
//! (primary) or TCP (fallback).

pub mod cache;
pub mod collections;
pub mod crud;
mod error;
pub mod index;
pub mod keys;
mod pool;
pub mod query;
pub mod search_filter;
pub mod segment;
pub mod transaction;
mod transport;
pub mod vector_index;
pub mod vector_rank;

pub use error::{ArangoError, ArangoErrorKind, Route, UnavailableCause};
pub use pool::{ArangoPool, HealthStatus, RouteEndpoint, RouteHealth};
pub use transport::{ArangoClient, DIRECT_SOCKET};

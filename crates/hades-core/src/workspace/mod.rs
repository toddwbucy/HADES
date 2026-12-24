//! Workspaces: scratch surfaces in a user's own database that a person and
//! that user's agents write with one set of operations (g8).
//!
//! The collections are fixed here by design. They hold HADES's own records of
//! who wrote what, so they are not ontology that a database declares for
//! itself in `hades_schema`.

mod model;
mod store;

pub use model::*;
#[cfg(feature = "test-support")]
pub use store::decide_within;
pub use store::{decide, ensure_collections, event_hash, read, write};

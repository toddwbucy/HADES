//! A stored summary of the home folder map (g11).
//!
//! The summary is made from the other collections, so losing it costs one pass
//! and no data. Its collections come from `config/schemas/home.yaml`. Every write
//! of the map leaves a mark on the summary's head row, which is how a reader
//! knows that the counts are older than the map.

mod mark;

pub use mark::mark_old;

/// One row per folder with its counts, and the head row.
pub const GROUPS: &str = "hades_nav_groups";
/// The links between folders.
pub const LINKS: &str = "hades_nav_links";
/// The key of the head row in [`GROUPS`]: the mark, and which summary is current.
///
/// It has no field named `revision`. The rows of a summary do, and they are
/// deleted by it, which must never match the head.
pub const HEAD: &str = "head";

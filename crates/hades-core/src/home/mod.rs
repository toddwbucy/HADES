//! The home folder map: one row per folder and file of one user's home folder,
//! in that user's own database (g13 step 1).
//!
//! This module holds what every side of the map has to agree on: the names and
//! limits below, the pure [`rules`], and the wire types in [`model`]. [`apply()`]
//! is the only writer of the map. The collections come from
//! `config/schemas/home.yaml`, and the JSON in `testdata/home/` is the wire
//! contract that the writer, the reader and the front end test against.

mod apply;
pub mod model;
pub mod rules;

pub use apply::apply;

/// One row per folder.
pub const FOLDERS: &str = "home_folders";
/// One row per file, links included.
pub const FILES: &str = "home_files";
/// The edge from a folder to each thing directly in it.
pub const CONTAINS: &str = "home_contains_edges";
/// The `parent` of what lies directly in the home folder. It is not a valid key,
/// so no row can be mistaken for the home folder.
pub const ROOT_KEY: &str = "root";
/// The most ops one apply call takes.
pub const MAX_BATCH_OPS: usize = 2_000;
/// The longest name, in bytes: the Linux file name limit.
pub const MAX_NAME_BYTES: usize = 255;
/// How far a walk over the containing edges goes.
///
/// An AQL traversal needs a number. A path of 4,096 bytes holds at most 2,047
/// folders, and the mapper reads a folder by its full path, so on Linux the
/// mapper cannot make a deeper row.
pub const MAX_DEPTH: u32 = 4_096;
/// The page size of a list call that names none.
pub const LIST_DEFAULT_LIMIT: u32 = 1_000;
/// The largest page a list call may ask for.
pub const LIST_MAX_LIMIT: u32 = 2_000;
/// The size a list page is held to, in bytes.
pub const LIST_PAGE_BYTES: usize = 1024 * 1024;
/// Why the mapper did not look inside a folder.
pub const CLOSED_REASONS: &[&str] = &[
    "hidden",
    "skip_dir",
    "ignored",
    "other_filesystem",
    "unreadable",
    "settings",
];
/// What the map knows about a file's content.
pub const STATES: &[&str] = &["mapped", "current", "drifted", "gone"];

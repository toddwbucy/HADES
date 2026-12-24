//! The home folder map: one row per folder and file of one user's home folder,
//! in that user's own database (g13 step 1).
//!
//! This module holds what every side of the map has to agree on: the names and
//! limits below, the pure [`rules`] and [`choice`], and the wire types in
//! [`model`]. [`apply()`] is the only writer of the map, and [`list()`] reads it
//! page by page. [`choose()`] is the only writer of the choices of what is read,
//! and [`choices()`] reads them (g13 step 2). [`files`] is the only code that
//! touches the folder of kept copies on disk. The collections come from
//! `config/schemas/home.yaml`, and the JSON in `testdata/home/` is the wire
//! contract that the writer, the reader and the front end test against.

mod apply;
pub mod choice;
mod choose;
mod covered;
// The functions that open and write a user's folder have no caller until Task 5
// of g13 step 2 (`home::put`, `home::sweep`). Task 5 takes this line off.
#[cfg_attr(not(test), allow(dead_code))]
pub mod files;
mod list;
pub mod model;
pub mod rules;

pub use apply::apply;
pub use choose::{choices, choose};
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub use list::list_with_below_limit_for_test;
pub use list::{list, paths, revision};

use std::future::Future;
use std::sync::{Arc, Mutex};

use crate::db::{ArangoError, ArangoPool, transaction};
use crate::dispatch::HandlerError;

/// ArangoDB's "collection or view not found". A missing database or a proxy's
/// 404 carries another number, and the schema file would mend neither.
const COLLECTION_NOT_FOUND: u32 = 1203;

/// A database error of the map's reads and writes. Every one of them meets a
/// database without the map, and says so in the same words.
fn database_error(source: ArangoError, doing: &str) -> HandlerError {
    let context = match source {
        ArangoError::Api {
            error_num: COLLECTION_NOT_FOUND,
            ..
        } => {
            "this database holds no home map collections. The schema file \
             config/schemas/home.yaml creates them, applied on the backend host"
        }
        _ => doing,
    };
    HandlerError::Query {
        context: context.into(),
        source,
    }
}

/// Why the work of a transaction did not reach the commit.
enum Stop {
    Refused(HandlerError),
    Database(ArangoError),
}

impl From<ArangoError> for Stop {
    fn from(error: ArangoError) -> Self {
        Self::Database(error)
    }
}

/// Run `work` in one transaction that locks `written` exclusively. A refusal
/// drops the transaction and comes back as it was made.
///
/// Both sides of the pool that `work` gets are the transaction's own client, so
/// no query of it can run outside the locks.
async fn in_transaction<T, F, Fut>(
    pool: &ArangoPool,
    written: &[&str],
    read: &[&str],
    doing: &str,
    work: F,
) -> Result<T, HandlerError>
where
    T: Send + 'static,
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    Fut: Future<Output = Result<T, Stop>> + Send + 'static,
{
    // `transaction::run` aborts only on an `ArangoError`, which cannot carry a
    // refusal. So the refusal is handed out through this slot.
    let refusal = Arc::new(Mutex::new(None));
    let slot = refusal.clone();
    let names = |collections: &[&str]| collections.iter().map(|c| c.to_string()).collect();
    let result = transaction::run_with_reads(
        pool,
        names(written),
        names(read),
        move |client| async move {
            work(ArangoPool::new(client.clone(), client))
                .await
                .map_err(|stop| match stop {
                    Stop::Database(error) => error,
                    Stop::Refused(error) => {
                        *slot.lock().expect("no holder of this lock panics") = Some(error);
                        ArangoError::Request("home map change refused".into())
                    }
                })
        },
    )
    .await;

    let source = match result {
        Ok(value) => return Ok(value),
        Err(source) => source,
    };
    if let Some(error) = refusal
        .lock()
        .expect("no holder of this lock panics")
        .take()
    {
        return Err(error);
    }
    // Says nothing about what is stored: a commit whose answer was lost has an
    // unknown outcome, and the source error says which case this is.
    Err(database_error(source, doing))
}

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
/// The longest path a row is shown with, in bytes: the Linux path limit.
///
/// `home::apply` accepts rows that lie deeper, from any client that holds an
/// entry, so the reader cannot count on the mapper here. A row whose path would
/// be longer is listed without one.
pub const MAX_PATH_BYTES: usize = 4_096;
/// The page size of a list call that names none.
pub const LIST_DEFAULT_LIMIT: u32 = 1_000;
/// The largest page a list call may ask for.
pub const LIST_MAX_LIMIT: u32 = 2_000;
/// The size a list page is held to, in bytes.
pub const LIST_PAGE_BYTES: usize = 1024 * 1024;
/// The most memory one list call holds in the daemon, beside its request, for a
/// map whose documents are rows as [`apply()`] and the other g13 writers store
/// them. The map may be of any depth and width, and its links may be broken: a
/// ring, a missing parent, two edges into one folder, a chain that is too long.
///
/// It does not hold for a document of another shape: the text that is read of it
/// is bounded, and its parsed form can be up to 128 times that. Only an admin, or
/// someone holding the password of the database account, can store one. The sum
/// stands beside the limits that make it up, in `list.rs`.
pub const LIST_HELD_BYTES: usize = 16 * 1024 * 1024;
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
/// One row per choice of what is read (g13 step 2).
pub const CHOICES: &str = "home_choices";
/// The most choices one map holds.
pub const MAX_CHOICES: usize = 500;
/// The most entries of `set` and `remove` together that one call takes.
pub const MAX_CHOICE_EDITS: usize = 100;
/// The most patterns one choice holds.
pub const MAX_PATTERNS: usize = 16;
/// The longest pattern, in bytes.
pub const MAX_PATTERN_BYTES: usize = 64;
/// The largest file that no pipeline claims and that is still uploaded from a
/// repository (g13 step 2).
pub const MAX_LOOSE_BYTES: u64 = 1024 * 1024;

//! A stored summary of the home folder map (g11).
//!
//! The summary is made from the other collections, so losing it costs one pass
//! and no data. Its collections come from `config/schemas/home.yaml`. A write of
//! the map tries to leave a mark on the summary's head row. A mark can be lost,
//! so a reader also compares the map's revision and the row counts to know
//! whether the counts are older than the map.
//!
//! The limits of the overview and of the pass stand here, each with its sum.

mod mark;
mod model;
mod overview;
mod overview_aql;
mod pass;
mod relations;
mod tree;

pub use mark::mark_old;
pub use model::OverviewParams;
pub use overview::{Overview, overview};
pub use pass::{PassOutcome, PassStats, remake};
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub use pass::{Stage, remake_for_test};

use crate::home::{MAX_NAME_BYTES, MAX_PATH_BYTES};

/// One row per folder with its counts, and the head row.
pub const GROUPS: &str = "hades_nav_groups";
/// The links between folders.
pub const LINKS: &str = "hades_nav_links";
/// The key of the head row in [`GROUPS`]: the mark, and which summary is current.
///
/// It has no field named `revision`. The rows of a summary do, and they are
/// deleted by it, which must never match the head.
pub const HEAD: &str = "head";

/// Collections that are never a group: vectors, which nobody can read, and the
/// home map itself, whose rows are the folders and files that are shown.
pub const NEVER_GROUPS: &[&str] = &[
    "embeddings",
    "codebase_embeddings",
    "figure_embeddings",
    "saved_workspace_embeddings",
    "home_folders",
    "home_files",
    "home_choices",
];
/// Rows whose place is inside a document or a code file.
pub const HELD_ELSEWHERE: &[&str] = &["chunks", "figures", "codebase_chunks", "codebase_symbols"];
/// What a summary is made from. The head row keeps the number of rows of each, and
/// a reader compares them, so a change that left no mark is noticed.
pub(crate) const WATCHED: [&str; 9] = [
    "home_folders",
    "home_files",
    "home_reading_edges",
    "documents",
    "codebase_files",
    "chunks",
    "codebase_chunks",
    "codebase_symbols",
    "figures",
];

const MIB: usize = 1024 * 1024;

// ---------------------------------------------------------------------------
// One overview call
// ---------------------------------------------------------------------------

/// The children in a page of a call that names no `limit`.
pub const OVERVIEW_DEFAULT_LIMIT: u32 = 100;
/// The most children in one page.
pub const OVERVIEW_MAX_LIMIT: u32 = 500;
/// The relations in `links` of a call that names no `link_limit`.
pub const LINK_DEFAULT_LIMIT: u32 = 50;
/// The most relations in `links`.
pub const LINK_MAX_LIMIT: u32 = 200;
/// The longest `group`, in bytes. A collection name is at most 256, and a map id
/// is at most 45.
pub const GROUP_BYTES: usize = 600;
/// The longest `after`, in bytes. A cursor holds one name, which is at most 1,530
/// bytes of JSON, a group and a key. In base64 that is under 3,000.
pub const AFTER_BYTES: usize = 4_096;
/// The most values of `state`: each state once.
pub const MAX_STATES: usize = 4;
/// The longest value of `state`, in bytes. The longest state has seven.
pub const STATE_BYTES: usize = 16;
/// The largest single response of the database. The transport stops reading there.
pub const RESPONSE_BYTES: usize = MIB;
/// The rows in one response of the database.
pub const RESPONSE_ROWS: u32 = 100;
/// The longest child, in bytes as MCP sends it: JSON written inside a JSON string.
/// A name of 255 control characters is 1,785 of them (`\\u0001` for each).
pub const CHILD_BYTES: usize = 2_560;
/// The longest row of a collection as a child, in bytes as MCP sends it. Its id
/// has the name of the collection, which is at most 256 bytes and may hold quotes,
/// of four bytes each.
pub const ROW_BYTES: usize = 2_816;
/// The longest `links`, in bytes as MCP sends it. A relation can join as many
/// collections as there are, so the number of relations bounds nothing.
pub const LINKS_BYTES: usize = 256 * 1024;
/// The most groups above a group. The path of the folders above is held to
/// [`MAX_PATH_BYTES`], and the shortest name takes two bytes of it, one for the
/// slash.
pub const PLACE_GROUPS: usize = MAX_PATH_BYTES / 2;
/// The rows of a collection that are looked at for one page.
pub const SCAN_ROWS: u32 = 5_000;
/// How often a call reads its group while the map or the summary changes under it.
/// A try sends one query more than its reads need, to look whether that happened.
pub const OVERVIEW_TRIES: u32 = 3;
/// What the database server may hold for one query, of a call and of the pass.
pub const SERVER_BYTES: u64 = 64 * MIB as u64;
/// The largest reply. The MCP endpoint refuses a tool result of more than 2 MiB
/// (`MAX_RESPONSE` in `mcp_server.rs`).
pub const REPLY_BYTES: usize = 2 * MIB;
/// The most memory one call holds in the daemon, beside its request and the
/// envelope that the service writes. Worked out below, and not measured.
pub const OVERVIEW_HELD_BYTES: usize = 24 * MIB;

/// A group above, in bytes as MCP sends it: its id in `place` (50), and its id
/// and name in `groups` (73 with a name of one byte).
const PLACE_SENT: usize = 128;
/// The rest of a reply, as MCP sends it: the envelope, the summary, the database's
/// name twice and the order.
const REST_SENT: usize = 8 * 1024;

// The largest reply. No reply has both groups above and `links`, so this is more
// than any of them:
//   500 children of 2,560 bytes, and a comma for each    1,280,500 bytes
//   2,048 groups above of 128 bytes                         262,144
//   the group itself, as long as a child                      2,560
//   the cursor in `more`                                      4,096
//   the relations in `links`                                262,144
//   the rest                                                  8,192
//                                                         1,819,636 of 2,097,152
// Many groups with short names are the worst case: a group costs over 110 bytes
// beside its name, and a byte of a name at most 7.
// `the_largest_page_fits_one_reply` measures it.
const _: () = assert!(
    OVERVIEW_MAX_LIMIT as usize * (CHILD_BYTES + 1)
        + PLACE_GROUPS * PLACE_SENT
        + CHILD_BYTES
        + AFTER_BYTES
        + LINKS_BYTES
        + REST_SENT
        <= REPLY_BYTES
);
// The rows of a collection are longer, and only the top is above them.
const _: () = assert!(
    OVERVIEW_MAX_LIMIT as usize * (ROW_BYTES + 1)
        + PLACE_SENT
        + CHILD_BYTES
        + AFTER_BYTES
        + REST_SENT
        <= REPLY_BYTES
);
// Each byte of a name is at most 7 bytes as MCP sends it.
const _: () = assert!(7 * MAX_NAME_BYTES < CHILD_BYTES);

/// A row of a response, or a child, once it is parsed.
const PARSED_ROW: usize = 8 * 1024;
/// A group above, once it is parsed: its id and its name.
const PARSED_GROUP: usize = 512;
/// The graph definitions as text, one response at most.
const DEFINITIONS_TEXT: usize = RESPONSE_BYTES;
/// The graph definitions once they are parsed.
const DEFINITIONS_PARSED: usize = 16 * MIB;
/// The groups that each relation joins, as places in the list of collections: about
/// 8 bytes in a set for a name of at least 4 bytes in the text.
const RELATION_GROUPS: usize = 2 * DEFINITIONS_TEXT;
/// `links` once it is made: about 64 bytes for a name of at least 6 bytes.
const LINKS_MADE: usize = 12 * LINKS_BYTES;

// The sum behind `OVERVIEW_HELD_BYTES`. Every figure is worked out and not
// measured. The definitions are dropped before the children are read, so the two
// parts are never held together. The list of collections is one response too, and
// it is cut to their names before the next read. A call that starts again has
// dropped what the try before it read:
//   the graph definitions, as text and parsed               17.0 MiB
//   the groups of each relation, made from them              2.0 MiB
//   the names of the collections                             1.0 MiB
//                                                           20.0 MiB
//
//   one response, twice while the transport joins it         2.0 MiB
//   what the 100 rows of it cost parsed                      0.8 MiB
//   the children, and the one that tells of a next page      3.9 MiB
//   the groups above                                         1.0 MiB
//   the names of the collections: as they are, as children
//     and as a bind variable                                 3.0 MiB
//   the relations in `links`                                 3.0 MiB
//                                                           13.7 MiB
const _: () = assert!(
    DEFINITIONS_TEXT + DEFINITIONS_PARSED + RELATION_GROUPS + RESPONSE_BYTES <= OVERVIEW_HELD_BYTES
);
const _: () = assert!(
    2 * RESPONSE_BYTES
        + RESPONSE_ROWS as usize * PARSED_ROW
        + (OVERVIEW_MAX_LIMIT as usize + 1) * PARSED_ROW
        + PLACE_GROUPS * PARSED_GROUP
        + 3 * RESPONSE_BYTES
        + LINKS_MADE
        <= OVERVIEW_HELD_BYTES
);

// ---------------------------------------------------------------------------
// One pass
// ---------------------------------------------------------------------------

/// The most folders a summary is made of.
pub const MAX_FOLDERS: usize = 500_000;
/// What the pass holds for one folder: no name and no path. It holds nothing for
/// a file, whose row is added to its folder's counts and dropped.
pub const FOLDER_BYTES: usize = 192;
/// The rows in one response. Such a response is held to [`RESPONSE_BYTES`] too.
pub const PASS_RESPONSE_ROWS: u32 = 2_000;
/// The folders or files that one query reads. The next one goes on after the
/// last key.
pub const PASS_WINDOW: u32 = 50_000;
/// The files whose readings one query reads. Each reading costs four counts on the
/// server.
pub const PASS_READING_WINDOW: u32 = 2_000;
/// The rows in one write.
pub const PASS_WRITE_ROWS: usize = 1_000;
/// The longest row that is written, in bytes of JSON.
pub const PASS_ROW_BYTES: usize = 1_024;
/// The rows in one delete. It is repeated until none is left.
pub const PASS_DELETE_ROWS: u32 = 5_000;
/// The time of one pass, in seconds. Nothing is published after it.
pub const PASS_SECONDS: u64 = 600;
/// The most memory a pass holds in the daemon, reached at [`MAX_FOLDERS`]. Worked
/// out below, and not measured. A million files in 150,000 folders need about
/// 44 MiB of it by the same sum.
pub const PASS_HELD_BYTES: usize = 112 * MIB;

/// A short list of values, as the pass reads its rows, once it is parsed.
const PARSED_LIST: usize = 1_024;
/// The key of a file that was read, as the pass keeps it until its readings are
/// read too: at most one for each file of a window.
const READ_FILE: usize = 16;

// The sum behind `PASS_HELD_BYTES`. Every figure is worked out and not measured:
//   the folders, in one list that never grows: 500,000 x 192   91.6 MiB
//   one response, twice while the transport joins it            2.0 MiB
//   what the 2,000 rows of it cost parsed                       2.0 MiB
//   one write, as values and as text twice                      9.8 MiB
//   the files of a window that were read, three times, for a
//     list that grows holds two copies of itself                2.3 MiB
//                                                             107.6 MiB
const _: () = assert!(
    MAX_FOLDERS * FOLDER_BYTES
        + 2 * RESPONSE_BYTES
        + PASS_RESPONSE_ROWS as usize * PARSED_LIST
        + PASS_WRITE_ROWS * (PARSED_ROW + 2 * PASS_ROW_BYTES)
        + 3 * PASS_WINDOW as usize * READ_FILE
        <= PASS_HELD_BYTES
);

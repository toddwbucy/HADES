//! The user's conversations with an agent, as part of the user's own graph (g16).
//!
//! The front end reads a session file on the user's computer, takes private paths and
//! the secrets that it recognizes out of it, cuts the talk into parts, and sends them.
//! [`put()`] stores one part: a row in `documents` with chunks and vectors, the row of
//! its conversation, and its links to mapped files and pull requests. [`forget()`]
//! removes a conversation, or named parts of it. The collections come from
//! `config/schemas/home.yaml`, and the JSON in `testdata/conversations/` is the wire
//! contract that this module and the front end test against.

mod forget;
pub mod model;
mod put;

pub use forget::forget;
pub use put::put;

/// One row for each conversation.
pub const CONVERSATIONS: &str = "conversations";
/// One row for each pull request that a conversation names.
pub const PULLS: &str = "pull_requests";
/// The edge from a conversation to each of its parts.
pub const PARTS: &str = "conversation_part_edges";
/// The edge from a part to a file of the map that it changed or read.
pub const PART_FILES: &str = "conversation_file_edges";
/// The edge from a part to a pull request that it names.
pub const PART_PULLS: &str = "conversation_pull_edges";
/// Where every conversation comes from today. The field is there for later ones.
pub const SOURCE: &str = "claude_code";
/// The `kind` of a part's row in `documents`.
pub const KIND: &str = "conversation";
/// The largest body of one part, as canonical JSON.
pub const MAX_PART_BYTES: usize = 512 * 1024;
/// The most files and pull requests together that one part links to.
pub const MAX_PART_LINKS: usize = 1_000;
/// The most parts that one `conversation_forget` names.
pub const MAX_NAMED_PARTS: usize = 1_000;
/// The longest title, project, branch or repository name, in bytes.
pub const MAX_LABEL_BYTES: usize = 1_024;

/// The key of a part's row in `documents`. It holds no path and no title.
pub fn document_key(conversation: &str, part: &str) -> String {
    format!("cv_{conversation}_{part}")
}

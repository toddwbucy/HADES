//! The user's conversations with an agent, as part of the user's own graph (g16).
//!
//! The front end reads a session file on the user's computer, takes private paths and
//! the secrets that it recognizes out of it, cuts the talk into parts, and sends them.
//! [`put()`] stores one part: a row in `documents` with chunks and vectors, the row of
//! its conversation, and its links to mapped files and pull requests. [`forget()`]
//! removes a conversation, or named parts of it, and can keep a mark that the
//! conversation was forgotten. The collections come from
//! `config/schemas/home.yaml`, and the JSON in `testdata/conversations/` is the wire
//! contract that this module and the front end test against.

mod forget;
pub mod model;
mod put;

pub use forget::forget;
pub use put::put;

use serde_json::json;

use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;
use crate::home::FILES;
use crate::home::choose::statement;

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
/// One row for each conversation that the person forgot: its key, and nothing else
/// (g16, the owner's ruling). [`put()`] refuses a conversation that has one.
pub const FORGOTTEN: &str = "conversation_forgotten";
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

/// Remove the links from parts to files whose rows leave the map. A file whose row is
/// present, which it can be again since it was found gone, keeps its links.
pub(crate) async fn cut_file_links(db: &ArangoPool, files: &[&str]) -> Result<(), ArangoError> {
    if files.is_empty() {
        return Ok(());
    }
    let aql = format!(
        "FOR k IN @files FILTER DOCUMENT(CONCAT(\"{FILES}/\", k)).present != true \
           FOR e IN {PART_FILES} FILTER e._to == CONCAT(\"{FILES}/\", k) \
           REMOVE e IN {PART_FILES}"
    );
    statement(db, &aql, json!({"files": files})).await?;
    Ok(())
}

/// Whether the conversation is marked as forgotten.
async fn is_marked(db: &ArangoPool, conversation: &str) -> Result<bool, ArangoError> {
    let aql =
        format!("RETURN LENGTH(FOR m IN {FORGOTTEN} FILTER m._key == @key LIMIT 1 RETURN 1) > 0");
    Ok(statement(db, &aql, json!({"key": conversation})).await? == true)
}

/// The same outside a transaction, and `None` in a database that has no collection for
/// the marks, which one made before them has not.
async fn marked(db: &ArangoPool, conversation: &str) -> Result<Option<bool>, HandlerError> {
    match is_marked(db, conversation).await {
        Ok(marked) => Ok(Some(marked)),
        Err(error) if has_no_collection(&error) => Ok(None),
        Err(error) => Err(database_error(
            error,
            "looking for the mark of a conversation",
        )),
    }
}

/// Whether an error says that a collection is not there.
pub(crate) fn has_no_collection(error: &ArangoError) -> bool {
    matches!(
        error,
        ArangoError::Api {
            error_num: COLLECTION_NOT_FOUND,
            ..
        }
    )
}

/// ArangoDB's "collection or view not found".
const COLLECTION_NOT_FOUND: u32 = 1203;

/// A database error of the two operations, which says what a database without the
/// collections lacks.
fn database_error(source: ArangoError, doing: &str) -> HandlerError {
    let context = match source {
        _ if has_no_collection(&source) => {
            "this database holds no conversation collections. The schema file \
             config/schemas/home.yaml creates them, applied on the backend host"
        }
        _ => doing,
    };
    HandlerError::Query {
        context: context.into(),
        source,
    }
}

/// ArangoDB's "timeout waiting to lock key" and "conflict", which a write meets that
/// another call was quicker with.
const LOCK_TIMEOUT: u32 = 18;
const WRITE_CONFLICT: u32 = 1200;

/// Say `CONFLICT` where the database was busy with another call. The client tries that
/// again, and both operations can be made twice.
fn busy_is_conflict(error: HandlerError) -> HandlerError {
    match error {
        HandlerError::Query {
            context,
            source:
                ArangoError::Api {
                    error_num: LOCK_TIMEOUT | WRITE_CONFLICT,
                    ..
                },
        } => HandlerError::Conflict(format!(
            "{context}: another call held or wrote the same rows. The same call again does it"
        )),
        other => other,
    }
}

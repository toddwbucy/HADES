//! Shared command dispatch layer for CLI and daemon.
//!
//! Defines [`DaemonCommand`] — the set of commands the daemon exposes —
//! and [`dispatch`] which routes them to native Rust handlers.
//!
//! Every command has a native handler. [`dispatch`] matches exhaustively
//! with no catch-all, so adding a [`DaemonCommand`] variant without a
//! handler fails to compile instead of surfacing at runtime as a
//! NOT_IMPLEMENTED error to whichever agent called the tool.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::HadesConfig;
#[cfg(test)]
use crate::cursor_mock;
use crate::db::{ArangoError, ArangoPool};
pub(crate) use handlers::{db_graph_list, kg_create, kg_endpoint, kg_layout, kg_names};
pub(crate) use handlers::{kg_edge_row, kg_node_row};

/// Maximum value accepted for `limit` parameters in dispatch handlers.
const MAX_LIMIT: u32 = 1000;

/// `db.query`'s figures list length when the request names none (s15/g6
/// design section 7): enough for a picture question to find its figure in the
/// top 3, small enough that a text question pays little for the list.
pub const DEFAULT_FIGURE_LIMIT: u32 = 3;

/// The most figures one `db.query` lists. Rejected above rather than clamped,
/// for the same reason as `limit`. `0` is valid and turns the list off.
pub const MAX_FIGURE_LIMIT: u32 = 10;

tokio::task_local! {
    /// When the transport gives up on the request being dispatched.
    ///
    /// `service::handle_request` wraps the whole dispatch in one timeout, and
    /// an expiry there answers `INTERNAL: request timed out` with nothing
    /// else. `db.query`'s figure phase runs after the passages are finished,
    /// so it reads this to stop in time and hand the passages back rather
    /// than lose them to a slow figure scan (s15/g6). A task-local rather
    /// than a parameter: the deadline belongs to the transport, and
    /// threading it through `dispatch` would touch every command for the
    /// sake of one. Unset outside the service (the CLI, direct calls), where
    /// no outer timeout exists and the figure phase is not bounded.
    pub static REQUEST_DEADLINE: tokio::time::Instant;
}

/// Time the figure phase leaves of the request deadline, for building the
/// response once it stops. Building the envelope takes milliseconds, so two
/// seconds is generous against the 60 s MCP request timeout and still leaves
/// the figures most of what the passages did not use.
pub const FIGURE_DEADLINE_MARGIN: std::time::Duration = std::time::Duration::from_secs(2);

/// Validate `db.query`'s `limit`, rejecting rather than clamping.
///
/// `0` is rejected because `0.min(MAX_LIMIT)` is `0`: the search returned
/// `{"success": true, "result_count": 0}`, which an agent cannot tell apart from
/// "nothing matched", so it retries with new phrasings against a limit that can
/// never return anything. That is the turn-burning ambiguity #187 exists to
/// remove, arriving through a different door.
///
/// Above `MAX_LIMIT` is rejected rather than clamped because the pre-#187 CLI
/// honoured whatever `-n` was passed. Clamping would silently return exactly
/// 1000 rows with nothing in the JSON envelope or on stderr saying the result
/// had been truncated, which is the same class of quiet misreport.
fn validated_query_limit(limit: Option<u32>) -> Result<u32, HandlerError> {
    let limit = limit.unwrap_or(10);
    if limit == 0 || limit > MAX_LIMIT {
        return Err(HandlerError::InvalidLimit {
            limit,
            max: MAX_LIMIT,
        });
    }
    Ok(limit)
}

/// Work bound for exact scanning; memory is bounded independently by pages and top-K.
const MAX_SCANNED_EMBEDDINGS: u64 = 100_000;
// Conservative handler accounting: full-handler pilots peaked at 31.3 MiB (one)
// and 72.1 MiB (four). Keep headroom for allocator/input variance; see
// docs/bounded-retrieval.md. Transport queues and database RSS are separate.
const SEARCH_RESERVATION_BYTES: u32 = 128 * 1024 * 1024;
static SEARCH_BYTES: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(512 * 1024 * 1024);

// ---------------------------------------------------------------------------
// Error
// ---------------------------------------------------------------------------

/// Dispatch-level errors.
#[derive(Debug, thiserror::Error)]
pub enum DispatchError {
    /// The command has no native Rust handler.
    ///
    /// No longer produced by [`dispatch`], which is now exhaustive.
    /// Retained because it is public API and callers (see `service.rs`)
    /// still map it to the `NOT_IMPLEMENTED` error code.
    #[error("command not yet implemented natively: {0}")]
    NotImplemented(String),

    /// Handler returned an error.
    #[error(transparent)]
    Handler(#[from] HandlerError),
}

/// Errors from native command handlers (typed per CLAUDE.md convention).
#[derive(Debug, thiserror::Error)]
pub enum HandlerError {
    /// The node ID is not in `collection/key` format.
    #[error("invalid node ID '{node_id}': {reason}")]
    InvalidNodeId { node_id: String, reason: String },

    /// The requested node does not exist.
    #[error("node not found: {0}")]
    NodeNotFound(String),

    /// The requested document does not exist.
    #[error("document not found: {collection}/{key}")]
    DocumentNotFound { collection: String, key: String },

    /// The palette of a workspace was asked for, and it named none and the
    /// database has no default to read it as (s52).
    #[error("database '{database}' holds no palette")]
    NoPalette { database: String },

    /// The node exists but has no structural embedding.
    #[error("no structural embedding for {node_id} — run 'hades graph-embed train' first")]
    NoEmbedding { node_id: String },

    /// The structural embedding is present but malformed.
    #[error("invalid structural embedding for {node_id}: {reason}")]
    InvalidEmbedding { node_id: String, reason: String },

    /// A `limit` parameter is out of bounds.
    #[error("limit must be 1..={max}, got {limit}")]
    InvalidLimit { limit: u32, max: u32 },

    /// An invalid parameter was provided.
    #[error("invalid parameter '{name}': {reason}")]
    InvalidParameter { name: String, reason: String },

    /// A database query failed.
    #[error("{context}")]
    Query {
        context: String,
        #[source]
        source: ArangoError,
    },

    /// ArangoDB accepted the request but rejected one or more insert items.
    #[error(
        "insert incomplete: {succeeded} succeeded, {failed} failed; successful items remain committed; do not retry the entire batch blindly; outcomes: {outcomes}"
    )]
    InsertFailed {
        succeeded: usize,
        failed: usize,
        outcomes: Value,
    },

    /// Materialization completed with execution errors; prior writes are retained.
    #[error(
        "materialization incomplete; earlier writes, if any, remain committed; inspect report before retrying: {report}"
    )]
    MaterializationFailed { report: Value },

    /// Shared search resources are currently exhausted.
    #[error("search capacity exhausted; retry after another search completes")]
    SearchOverloaded,

    /// An external service call failed.
    #[error("service error: {0}")]
    ServiceError(String),

    /// The operation would destroy existing state it was not told to replace.
    #[error("{0}")]
    Conflict(String),

    /// `db.figure` returns no picture, for the named reason (s15/g6 design 8).
    ///
    /// One stable code, `FIGURE_REFUSED`, for every reason, so an agent can
    /// tell "this picture will not come" from a broken query. The message
    /// starts with the reason string (`outside_attach_root`, `changed`,
    /// `unavailable`, `missing`, `too_large`) and `: `. The detail names the
    /// figure key and `source_rel`, never the absolute `source_path`, because
    /// the message goes to network agents.
    #[error("{reason}: {detail}")]
    FigureRefused {
        reason: &'static str,
        detail: String,
    },

    /// The text is over [`MAX_TEXT_CHARACTERS`], or `db.text` reached the
    /// memory limit of its own query (g10 step 1, s51).
    ///
    /// Its own code, because `QUERY_FAILED` invites a retry and this text is
    /// refused each time. No `#[source]`: the caller gets this sentence alone,
    /// and the database's words go to the log.
    #[error(
        "{collection}/{key} holds more text than db_text reads. The most is {} characters, and less when the database server's memory limit stops the cut",
        MAX_TEXT_CHARACTERS
    )]
    TextTooLarge { collection: String, key: String },
}

// ---------------------------------------------------------------------------
// Response
// ---------------------------------------------------------------------------

/// Structured response from a dispatched command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonResponse {
    /// Echoed from request (null if not provided).
    pub request_id: Option<String>,
    /// Whether the command succeeded.
    pub success: bool,
    /// Result payload (null on error).
    pub data: Option<Value>,
    /// Error message (null on success).
    pub error: Option<String>,
    /// Machine-readable error code (null on success).
    pub error_code: Option<String>,
}

impl DaemonResponse {
    /// Build a success response.
    pub fn ok(data: Value) -> Self {
        Self {
            request_id: None,
            success: true,
            data: Some(data),
            error: None,
            error_code: None,
        }
    }

    /// Build an error response.
    pub fn err(code: &str, message: impl Into<String>) -> Self {
        Self {
            request_id: None,
            success: false,
            data: None,
            error: Some(message.into()),
            error_code: Some(code.to_string()),
        }
    }

    /// Set the request_id (echoed from client).
    pub fn with_request_id(mut self, id: Option<String>) -> Self {
        self.request_id = id;
        self
    }
}

// ---------------------------------------------------------------------------
// Command enum
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Param structs (deny_unknown_fields for strict wire protocol validation)
// ---------------------------------------------------------------------------

/// Params for `db.aql`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbAqlParams {
    pub aql: String,
    #[serde(default)]
    pub bind: Option<Value>,
    pub limit: Option<u32>,
}

/// Params for `db.get`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbGetParams {
    /// Explicit vertex projection; absent fields omit bulk text/vectors (#170).
    #[serde(default)]
    pub fields: Option<Vec<String>>,
    pub collection: String,
    pub key: String,
}

/// The smallest part `db.text` returns, in bytes (g10 step 1, s51). It keeps a
/// caller from reading a book in thousands of requests, and it is far above the
/// 4 bytes of the longest character, so every part moves forward.
pub const MIN_TEXT_PART: u32 = 1_024;

/// The part `db.text` returns when the request names no size.
pub const DEFAULT_TEXT_PART: u32 = 32_768;

/// The largest part `db.text` returns. Rejected above rather than clamped, for
/// the same reason as `limit`. JSON writes one byte as at most six, so such a
/// part always fits [`TEXT_REPLY_BYTES`].
pub const MAX_TEXT_PART: u32 = 262_144;

/// The longest stored text `db.text` reads, in characters. The query's memory
/// limit does not count the strings built for a cut, so this is what bounds
/// them. No text that came in through an ingest reaches it: the extractor's
/// largest message is 16 MiB (`MAX_MESSAGE_BYTES` in
/// `hades-extractor/src/service.rs`), and a character is at least one byte.
pub const MAX_TEXT_CHARACTERS: u64 = 16_777_216;

/// The most bytes of a database reply that `db.text` reads.
const TEXT_REPLY_BYTES: usize = 2 * 1024 * 1024;

/// Params for `db.text`: a stored document's text, in parts (g10 step 1, s51).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbTextParams {
    /// `_id` of the row, `documents/KEY`.
    pub document_id: String,
    /// Byte position in the text where the part starts. Absent means 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    /// The most bytes of text to return. Absent means [`DEFAULT_TEXT_PART`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u32>,
}

/// Params for `db.figure`: one stored figure's picture (s15/g6 design 8).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbFigureParams {
    /// `_key` of the row in `figures`, as `db.query` lists it.
    pub figure_key: String,
    /// Folders the source file may be read from. Never on the wire: skipped
    /// both ways, so a request naming `scope` fails as an unknown field, and
    /// `service::handle_request` sets it from the transport's policy before
    /// dispatch. Its default permits nothing.
    #[serde(skip)]
    pub scope: crate::figures::AttachScope,
}

/// Indexed equality lookup; keys remain storage identities (#173).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbLookupParams {
    pub collection: String,
    pub field: String,
    pub value: Value,
    pub limit: Option<u32>,
    pub fields: Option<Vec<String>>,
}

/// Params for `db.list`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbListParams {
    pub collection: Option<String>,
    #[serde(default)]
    pub limit: Option<u32>,
    pub paper: Option<String>,
    /// Fields to return per document. Omit for everything except the bulk text
    /// fields named in [`BULK_FIELDS`].
    ///
    /// Without this, listing documents returned whole bodies: three rows of one
    /// real corpus came to 53,555 characters because each carries the document's
    /// entire `full_text`, and eighty-three came to 2.8 million, which exceeded
    /// the caller's context and made the only enumeration-shaped call unusable
    /// for enumeration.
    #[serde(default)]
    pub fields: Option<Vec<String>>,
}

/// Params for `db.insert`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbInsertParams {
    pub collection: String,
    pub data: Value,
}

/// Create an authored graph alongside the document and code ingest collections.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KgCreateParams {
    pub name: String,
}

/// Add a vertex owned by an authored graph, never by an ingest pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KgAddNodeParams {
    pub graph: String,
    pub key: String,
    pub data: Value,
}

/// Add an authored edge between existing graph, document, or code vertices.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KgAddEdgeParams {
    pub graph: String,
    pub key: String,
    pub from: String,
    pub to: String,
    pub data: Value,
}

/// Params for `db.update`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbUpdateParams {
    pub collection: String,
    pub key: String,
    pub data: Value,
}

/// Params for `db.delete`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbDeleteParams {
    pub collection: String,
    pub key: String,
}

/// Params for `db.count`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbCountParams {
    pub collection: String,
}

/// Params for `db.health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbHealthParams {
    #[serde(default)]
    pub verbose: bool,
}

/// Params for `db.check`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbCheckParams {
    pub document_id: String,
}

/// Params for `db.recent`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbRecentParams {
    /// Explicit vertex projection; absent fields omit bulk text/vectors (#170).
    #[serde(default)]
    pub fields: Option<Vec<String>>,
    #[serde(default)]
    pub limit: Option<u32>,
}

/// Params for `db.purge`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbPurgeParams {
    pub document_id: String,
}

/// Params for `db.create_collection`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbCreateCollectionParams {
    pub name: String,
    /// "document" or "edge" (defaults to "document").
    #[serde(default)]
    pub collection_type: Option<String>,
}

/// Params for `db.create_index`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbCreateIndexParams {
    pub collection: String,
    pub dimension: u32,
    #[serde(default = "default_metric")]
    pub metric: String,
}

/// Params for `graph_embed.embed`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphEmbedEmbedParams {
    pub node_id: String,
}

/// Params for `graph_embed.neighbors`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphEmbedNeighborsParams {
    pub node_id: String,
    #[serde(default)]
    pub limit: Option<u32>,
}

/// Params for `db.graph.traverse`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbGraphTraverseParams {
    /// Explicit vertex projection; absent fields omit bulk text/vectors (#170).
    #[serde(default)]
    pub fields: Option<Vec<String>>,
    pub start: String,
    #[serde(default = "default_direction")]
    pub direction: String,
    #[serde(default = "default_one")]
    pub min_depth: u32,
    #[serde(default = "default_one")]
    pub max_depth: u32,
    #[serde(default)]
    pub limit: Option<u32>,
    pub graph: Option<String>,
}

/// Params for `db.graph.shortest_path`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbGraphShortestPathParams {
    /// Explicit vertex projection; absent fields omit bulk text/vectors (#170).
    #[serde(default)]
    pub fields: Option<Vec<String>>,
    pub source: String,
    pub target: String,
    #[serde(default = "default_direction_any")]
    pub direction: String,
    pub graph: Option<String>,
}

/// Params for `db.graph.neighbors`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbGraphNeighborsParams {
    /// Explicit vertex projection; absent fields omit bulk text/vectors (#170).
    #[serde(default)]
    pub fields: Option<Vec<String>>,
    pub vertex: String,
    #[serde(default = "default_direction_any")]
    pub direction: String,
    #[serde(default)]
    pub limit: Option<u32>,
    pub graph: Option<String>,
}

/// Params for `db.graph.create`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbGraphCreateParams {
    pub name: String,
    #[serde(default)]
    pub edge_definitions: Option<Value>,
}

/// Params for `db.graph.drop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbGraphDropParams {
    pub name: String,
    #[serde(default)]
    pub drop_collections: bool,
    /// Confirmation flag — daemon callers must set this to `true`.
    #[serde(default)]
    pub force: bool,
}

/// Params for `db.schema.init`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbSchemaInitParams {
    /// Seed name. Only "empty" is currently accepted — initializes the
    /// `hades_schema` collection with metadata only and no edge definitions.
    pub seed: String,
    /// Replace a `hades_schema` that already holds documents. Without it a
    /// populated schema is refused, because replacing it removes every edge
    /// definition and graph registration (#193). Palette rows are kept (s52).
    ///
    /// Only the admin CLI sets this: `service::handle_request` refuses it on
    /// every daemon transport, so neither the Unix socket nor MCP can wipe a
    /// schema.
    #[serde(default)]
    pub force: bool,
}

/// Params for `db.create_database`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbCreateDatabaseParams {
    /// Name of the database to create.
    pub name: String,
}

/// Params for `ingest.start`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IngestStartParams {
    /// Directory or file to ingest, on the *daemon's* filesystem.
    pub path: String,
    /// Re-ingest files whose digest is unchanged.
    #[serde(default)]
    pub force: bool,
    /// Accept failed semantic requests for a directory; rejected for a file (#179, #185).
    #[serde(default)]
    pub allow_degraded_enrichment: bool,
}

/// Params for `ingest.status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IngestStatusParams {
    /// Job id returned by `ingest.start`.
    pub job_id: String,
}

/// Params for `db.schema.show`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbSchemaShowParams {
    /// Name of the edge definition or named graph to show.
    pub name: String,
}

/// Params for `db.graph.materialize`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbGraphMaterializeParams {
    /// Filter to a single edge collection name.
    #[serde(default)]
    pub edge: Option<String>,
    /// Preview mode — count edges without inserting.
    #[serde(default)]
    pub dry_run: bool,
    /// Also create named graphs via the Gharial API.
    #[serde(default)]
    pub register: bool,
}

/// Params for `status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusParams {
    #[serde(default)]
    pub verbose: bool,
}

/// Params for `orient`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrientParams {
    pub collection: Option<String>,
}

/// Params for `task.list`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskListParams {
    #[serde(default)]
    pub status: Option<String>,
    #[serde(rename = "type")]
    pub task_type: Option<String>,
    pub parent: Option<String>,
    #[serde(default)]
    pub limit: Option<u32>,
}

/// Params for `task.show`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskShowParams {
    pub key: String,
}

/// Params for `task.create`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskCreateParams {
    pub title: String,
    pub description: Option<String>,
    #[serde(rename = "type", default = "default_task_type")]
    pub task_type: String,
    pub parent: Option<String>,
    #[serde(default = "default_priority")]
    pub priority: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Params for `task.update`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskUpdateParams {
    pub key: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub priority: Option<String>,
    pub status: Option<String>,
    #[serde(default)]
    pub add_tags: Vec<String>,
    #[serde(default)]
    pub remove_tags: Vec<String>,
}

/// Params for `task.close`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskCloseParams {
    pub key: String,
    pub message: Option<String>,
}

/// Params for `task.start`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskStartParams {
    pub key: String,
}

/// Params for `task.context`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskContextParams {
    pub key: String,
}

/// Params for `task.review`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskReviewParams {
    pub key: String,
    pub message: Option<String>,
}

/// Params for `task.approve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskApproveParams {
    pub key: String,
    #[serde(default)]
    pub human: bool,
}

/// Params for `task.block`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskBlockParams {
    pub key: String,
    pub message: Option<String>,
    pub blocker: Option<String>,
}

/// Params for `task.unblock`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskUnblockParams {
    pub key: String,
}

/// Params for `task.handoff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskHandoffParams {
    pub key: String,
    pub message: Option<String>,
}

/// Params for `task.handoff_show`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskHandoffShowParams {
    pub key: String,
}

/// Params for `task.log`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskLogParams {
    pub key: String,
    #[serde(default)]
    pub limit: Option<u32>,
}

/// Params for `task.sessions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskSessionsParams {
    pub key: String,
}

/// Params for `task.dep`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskDepParams {
    pub key: String,
    pub add: Option<String>,
    pub remove: Option<String>,
    #[serde(default)]
    pub graph: bool,
}

/// Params for `task.usage`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskUsageParams {}

/// Params for `task.graph_integration`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskGraphIntegrationParams {}

/// Params for `smell.check`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmellCheckParams {
    pub path: String,
    #[serde(default)]
    pub verbose: bool,
}

/// Params for `smell.verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmellVerifyParams {
    pub path: String,
    #[serde(default)]
    pub claims: Vec<String>,
}

/// Params for `smell.report`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmellReportParams {
    pub path: String,
}

/// Params for `link_code_smell`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkCodeSmellParams {
    pub source_id: String,
    pub smell_id: String,
    pub enforcement: String,
    #[serde(default)]
    pub methods: Vec<String>,
    pub summary: Option<String>,
}

/// Params for `codebase.stats` (no parameters).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodebaseStatsParams {}

// ---------------------------------------------------------------------------
// Command enum
// ---------------------------------------------------------------------------

/// Commands the daemon can dispatch.
///
/// Serializes with `#[serde(tag = "command", content = "params")]` so
/// JSON round-trips match the wire protocol:
/// `{"command": "db.query", "params": {"text": "...", "limit": 10}}`
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "command", content = "params")]
pub enum DaemonCommand {
    #[serde(rename = "reading.read")]
    ReadingRead(crate::reading::ReadRequest),
    #[serde(rename = "reading.capabilities")]
    ReadingCapabilities {},
    #[serde(rename = "reading.open")]
    ReadingOpen(crate::reading::OpenRequest),
    #[serde(rename = "reading.open_or_resume")]
    ReadingOpenOrResume(crate::reading::OpenRequest),
    #[serde(rename = "reading.upload")]
    ReadingUpload(crate::reading::SourceRequest),
    #[serde(rename = "reading.extract")]
    ReadingExtract { source_hash: String },
    #[serde(rename = "reading.mutate")]
    ReadingMutate(crate::reading::Mutation),
    #[serde(rename = "reading.propose")]
    ReadingPropose(crate::reading::Mutation),

    // ── Workspaces (g8) ─────────────────────────────────────────────
    #[serde(rename = "workspace.read")]
    WorkspaceRead(crate::workspace::ReadRequest),
    #[serde(rename = "workspace.write")]
    WorkspaceWrite(crate::workspace::WriteRequest),
    #[serde(rename = "workspace.decide")]
    WorkspaceDecide(crate::workspace::DecideRequest),

    // ── System ──────────────────────────────────────────────────────
    #[serde(rename = "orient")]
    Orient(OrientParams),

    #[serde(rename = "status")]
    Status(StatusParams),

    // ── Database ────────────────────────────────────────────────────
    #[serde(rename = "db.query")]
    DbQuery {
        text: String,
        #[serde(default)]
        limit: Option<u32>,
        collection: Option<String>,
        /// Hybrid keyword rerank. Omitted means hybrid wherever the database
        /// supports it and plain where it does not (a managed database ranks
        /// by exact cosine only), so the better ranking is the default without
        /// breaking a plain query on a managed database (s20). The s14 scored
        /// run put hybrid at MRR 0.77 against plain's 0.63, same hits at 5.
        #[serde(default)]
        hybrid: Option<bool>,
        #[serde(default)]
        rerank: bool,
        #[serde(default)]
        structural: bool,
        /// Figures to list beside the passages, `0..=10`; omitted means
        /// [`DEFAULT_FIGURE_LIMIT`] (s15/g6).
        #[serde(default)]
        figure_limit: Option<u32>,
    },

    #[serde(rename = "db.aql")]
    DbAql(DbAqlParams),

    #[serde(rename = "db.get")]
    DbGet(DbGetParams),

    #[serde(rename = "db.text")]
    DbText(DbTextParams),

    #[serde(rename = "db.figure")]
    DbFigure(DbFigureParams),

    #[serde(rename = "db.lookup")]
    DbLookup(DbLookupParams),

    #[serde(rename = "db.list")]
    DbList(DbListParams),

    #[serde(rename = "db.insert")]
    DbInsert(DbInsertParams),

    #[serde(rename = "kg.create")]
    KgCreate(KgCreateParams),

    #[serde(rename = "kg.add_node")]
    KgAddNode(KgAddNodeParams),

    #[serde(rename = "kg.add_edge")]
    KgAddEdge(KgAddEdgeParams),

    #[serde(rename = "db.update")]
    DbUpdate(DbUpdateParams),

    #[serde(rename = "db.delete")]
    DbDelete(DbDeleteParams),

    #[serde(rename = "db.purge")]
    DbPurge(DbPurgeParams),

    #[serde(rename = "db.create_collection")]
    DbCreateCollection(DbCreateCollectionParams),

    #[serde(rename = "db.create_index")]
    DbCreateIndex(DbCreateIndexParams),

    #[serde(rename = "db.count")]
    DbCount(DbCountParams),

    #[serde(rename = "db.collections")]
    DbCollections {},

    #[serde(rename = "db.stats")]
    DbStats {},

    #[serde(rename = "db.health")]
    DbHealth(DbHealthParams),

    #[serde(rename = "db.check")]
    DbCheck(DbCheckParams),

    #[serde(rename = "db.recent")]
    DbRecent(DbRecentParams),

    // ── Graph traversal ─────────────────────────────────────────────
    #[serde(rename = "db.graph.traverse")]
    DbGraphTraverse(DbGraphTraverseParams),

    #[serde(rename = "db.graph.shortest_path")]
    DbGraphShortestPath(DbGraphShortestPathParams),

    #[serde(rename = "db.graph.neighbors")]
    DbGraphNeighbors(DbGraphNeighborsParams),

    #[serde(rename = "db.graph.list")]
    DbGraphList {},

    #[serde(rename = "db.graph.create")]
    DbGraphCreate(DbGraphCreateParams),

    #[serde(rename = "db.graph.drop")]
    DbGraphDrop(DbGraphDropParams),

    #[serde(rename = "db.graph.materialize")]
    DbGraphMaterialize(DbGraphMaterializeParams),

    // ── Schema management ──────────────────────────────────────────
    #[serde(rename = "db.schema.init")]
    DbSchemaInit(DbSchemaInitParams),

    #[serde(rename = "db.schema.list")]
    DbSchemaList {},

    #[serde(rename = "db.schema.show")]
    DbSchemaShow(DbSchemaShowParams),

    #[serde(rename = "db.schema.version")]
    DbSchemaVersion {},

    // ── Embeddings ──────────────────────────────────────────────────
    #[serde(rename = "embed.text")]
    EmbedText { text: String },

    #[serde(rename = "graph_embed.embed")]
    GraphEmbedEmbed(GraphEmbedEmbedParams),

    #[serde(rename = "graph_embed.neighbors")]
    GraphEmbedNeighbors(GraphEmbedNeighborsParams),

    // ── Tasks ───────────────────────────────────────────────────────
    #[serde(rename = "task.list")]
    TaskList(TaskListParams),

    #[serde(rename = "task.show")]
    TaskShow(TaskShowParams),

    #[serde(rename = "task.create")]
    TaskCreate(TaskCreateParams),

    #[serde(rename = "task.update")]
    TaskUpdate(TaskUpdateParams),

    #[serde(rename = "task.close")]
    TaskClose(TaskCloseParams),

    #[serde(rename = "task.start")]
    TaskStart(TaskStartParams),

    #[serde(rename = "task.context")]
    TaskContext(TaskContextParams),

    #[serde(rename = "task.review")]
    TaskReview(TaskReviewParams),

    #[serde(rename = "task.approve")]
    TaskApprove(TaskApproveParams),

    #[serde(rename = "task.block")]
    TaskBlock(TaskBlockParams),

    #[serde(rename = "task.unblock")]
    TaskUnblock(TaskUnblockParams),

    #[serde(rename = "task.handoff")]
    TaskHandoff(TaskHandoffParams),

    #[serde(rename = "task.handoff_show")]
    TaskHandoffShow(TaskHandoffShowParams),

    #[serde(rename = "task.log")]
    TaskLog(TaskLogParams),

    #[serde(rename = "task.sessions")]
    TaskSessions(TaskSessionsParams),

    #[serde(rename = "task.dep")]
    TaskDep(TaskDepParams),

    #[serde(rename = "task.usage")]
    TaskUsage(TaskUsageParams),

    #[serde(rename = "task.graph_integration")]
    TaskGraphIntegration(TaskGraphIntegrationParams),

    // ── Smell ───────────────────────────────────────────────────────
    #[serde(rename = "smell.check")]
    SmellCheck(SmellCheckParams),

    #[serde(rename = "smell.verify")]
    SmellVerify(SmellVerifyParams),

    #[serde(rename = "smell.report")]
    SmellReport(SmellReportParams),

    #[serde(rename = "smell.stored_report")]
    SmellStoredReport(SmellReportParams),

    #[serde(rename = "link_code_smell")]
    LinkCodeSmell(LinkCodeSmellParams),

    // ── Provisioning ────────────────────────────────────────────────
    /// Create a database. Provisioning tier.
    #[serde(rename = "db.create_database")]
    DbCreateDatabase(DbCreateDatabaseParams),
    /// Start an ingest of a tree into the current database. Provisioning tier.
    ///
    /// Returns a job id immediately rather than blocking: the MCP transport caps
    /// a request at 60 seconds and real ingests run for minutes, so a blocking
    /// call would time out while the work continued, which reports failure for
    /// something that is still succeeding.
    #[serde(rename = "ingest.start")]
    IngestStart(IngestStartParams),
    /// Progress and outcome of an ingest job. Agent tier: reading a job's own
    /// status is a bounded read.
    #[serde(rename = "ingest.status")]
    IngestStatus(IngestStatusParams),

    // ── Home map (g13 step 1) ───────────────────────────────────────
    /// One page of the home folder map. Agent tier.
    #[serde(rename = "home.list")]
    HomeList(crate::home::model::ListParams),
    /// Apply one batch of changes to the home folder map. Provisioning tier.
    #[serde(rename = "home.apply")]
    HomeApply(crate::home::model::ApplyParams),

    // ── Codebase ────────────────────────────────────────────────────
    #[serde(rename = "codebase.stats")]
    CodebaseStats(CodebaseStatsParams),
}

// ---------------------------------------------------------------------------
// Access tier
// ---------------------------------------------------------------------------

/// Access tier for daemon commands.
///
/// Partitions the command vocabulary into these tiers:
///
/// - **Agent**: Safe for model/AI agent use. Bounded operations with
///   predictable cost and no raw query injection. This is the closed
///   vocabulary that models operate within — no AQL, no schema mutation,
///   no unbounded writes.
/// - **Admin**: Requires human authorization. Raw AQL, schema changes,
///   destructive operations. Never exposed to model agents.
/// - **Internal**: System bookkeeping (health, stats). Safe for any
///   caller but not part of the model-facing vocabulary.
/// - **Provisioning**, **Workspace**, **Commit**: each a tier of its own, so
///   that a transport can grant exactly it and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessTier {
    /// Safe for model/AI agents — bounded, predictable operations.
    Agent,
    /// Requires human authorization — raw queries, schema changes.
    Admin,
    /// System bookkeeping — health checks, diagnostics.
    Internal,
    /// Creating a database, and starting an ingest into one.
    ///
    /// Separated from [`AccessTier::Admin`] so a transport can grant exactly
    /// this and nothing else. An agent that builds its own graph needs to create
    /// a database and ingest a tree; it does not need raw AQL, `db.purge` or
    /// `db.graph.drop`, and folding these into Admin would have handed all of
    /// them over together.
    ///
    /// Still privileged: it writes, it does DDL, and ingest makes the daemon read
    /// paths off its own filesystem. A transport granting it supplies
    /// `ProvisioningLimits` naming which database prefixes and which directories
    /// are in bounds.
    Provisioning,
    /// Writes that land only in the four workspace collections (g8).
    ///
    /// Separated the way [`AccessTier::Provisioning`] is, so a transport can
    /// grant exactly this: a scratch surface to write on, and no write to the
    /// graph.
    Workspace,
    /// Deciding a proposal, erasing a workspace (g8), and changing a workspace's
    /// palette (s52). The first is not built yet.
    ///
    /// Separated from [`AccessTier::Workspace`] because the two go to different
    /// credentials: an agent writes a workspace, and only the credential that
    /// owns the database decides.
    Commit,
}

/// Where a command's writes land (g8). It holds an agent's credential to the
/// workspace collections, whatever tier a command was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteScope {
    /// Changes nothing in any database. A read that calls the embedder or the
    /// extractor counts as this.
    None,
    /// Writes only the `hades_ws_` collections.
    Workspace,
    /// Anything else: the graph, the task board, a schema, a collection, a database.
    /// Also work on the host, such as a scan of its files, by a command that
    /// writes no database.
    Other,
}

impl DaemonCommand {
    /// Classify this command's access tier.
    ///
    /// The tier determines whether a model agent is allowed to invoke
    /// the command. The daemon can enforce this boundary at the wire
    /// protocol level, rejecting `Admin` commands from agent sessions.
    ///
    /// # Tier assignments
    ///
    /// **Agent** — bounded reads, task management, semantic search,
    /// graph traversal, recorded code smell associations:
    /// - `db.query`, `db.get`, `db.text`, `db.figure`, `db.list`, `db.count`, `db.check`,
    ///   `db.recent`
    /// - `db.graph.traverse`, `db.graph.neighbors`, `db.graph.shortest_path`
    /// - `embed.text`, `graph_embed.embed`, `graph_embed.neighbors`
    /// - `task.*` (all task management)
    /// - `smell.stored_report`, `link_code_smell`
    /// - `orient`, `codebase.stats`
    /// - `workspace.read`
    ///
    /// **Workspace** — writes that land only in the four workspace collections:
    /// - `workspace.write`
    ///
    /// **Commit** — deciding a proposal, erasing a workspace, and changing its
    /// palette:
    /// - `workspace.decide`
    ///
    /// **Admin** — raw AQL, schema mutation, filesystem scans, destructive operations:
    /// - `smell.check`, `smell.verify`, `smell.report` (local filesystem access)
    /// - `db.aql` (arbitrary query injection)
    /// - `db.insert`, `db.update`, `db.delete`, `db.purge` (unbounded writes)
    /// - `db.create_collection`, `db.create_index` (schema changes)
    /// - `db.graph.create`, `db.graph.drop` (graph lifecycle)
    ///
    /// **Internal** — system diagnostics, no model relevance:
    /// - `status`, `db.health`, `db.stats`, `db.collections`, `db.graph.list`
    // A catch-all arm would give a new command a tier that nobody chose (g8).
    #[deny(
        clippy::wildcard_enum_match_arm,
        clippy::match_wildcard_for_single_variants
    )]
    pub fn access_tier(&self) -> AccessTier {
        match self {
            Self::ReadingRead(_) | Self::ReadingCapabilities {} => AccessTier::Agent,
            Self::ReadingPropose(_) => AccessTier::Provisioning,
            Self::ReadingOpen(_)
            | Self::ReadingOpenOrResume(_)
            | Self::ReadingUpload(_)
            | Self::ReadingExtract { .. }
            | Self::ReadingMutate(_) => AccessTier::Admin,

            // ── Workspaces (g8) ───────────────────────────────────
            Self::WorkspaceRead(_) => AccessTier::Agent,
            Self::WorkspaceWrite(_) => AccessTier::Workspace,
            Self::WorkspaceDecide(_) => AccessTier::Commit,

            // ── Agent: bounded reads ──────────────────────────────
            Self::Orient(_) => AccessTier::Agent,
            Self::DbQuery { .. } => AccessTier::Agent,
            Self::DbGet(_) => AccessTier::Agent,
            // Bounded by the part size. `db.get` already gives an agent the
            // same text whole, so this opens nothing new (g10 step 1).
            Self::DbText(_) => AccessTier::Agent,
            // A bounded read of one picture. Which files it may read is
            // authority the transport sets on the params, not the tier.
            Self::DbFigure(_) => AccessTier::Agent,
            Self::DbLookup(_) => AccessTier::Agent,
            Self::DbList(_) => AccessTier::Agent,
            Self::DbCount(_) => AccessTier::Agent,
            Self::DbCheck(_) => AccessTier::Agent,
            Self::DbRecent(_) => AccessTier::Agent,

            // ── Agent: graph traversal ────────────────────────────
            Self::DbGraphTraverse(_) => AccessTier::Agent,
            Self::DbGraphShortestPath(_) => AccessTier::Agent,
            Self::DbGraphNeighbors(_) => AccessTier::Agent,

            // ── Agent: embeddings ─────────────────────────────────
            Self::EmbedText { .. } => AccessTier::Agent,
            Self::GraphEmbedEmbed(_) => AccessTier::Agent,
            Self::GraphEmbedNeighbors(_) => AccessTier::Agent,

            // ── Agent: task management ────────────────────────────
            Self::TaskList(_) => AccessTier::Agent,
            Self::TaskShow(_) => AccessTier::Agent,
            Self::TaskCreate(_) => AccessTier::Agent,
            Self::TaskUpdate(_) => AccessTier::Agent,
            Self::TaskClose(_) => AccessTier::Agent,
            Self::TaskStart(_) => AccessTier::Agent,
            Self::TaskContext(_) => AccessTier::Agent,
            Self::TaskReview(_) => AccessTier::Agent,
            Self::TaskApprove(_) => AccessTier::Agent,
            Self::TaskBlock(_) => AccessTier::Agent,
            Self::TaskUnblock(_) => AccessTier::Agent,
            Self::TaskHandoff(_) => AccessTier::Agent,
            Self::TaskHandoffShow(_) => AccessTier::Agent,
            Self::TaskLog(_) => AccessTier::Agent,
            Self::TaskSessions(_) => AccessTier::Agent,
            Self::TaskDep(_) => AccessTier::Agent,
            Self::TaskUsage(_) => AccessTier::Agent,
            Self::TaskGraphIntegration(_) => AccessTier::Agent,

            // ── Agent: code quality ───────────────────────────────
            Self::SmellCheck(_) => AccessTier::Admin,
            Self::SmellVerify(_) => AccessTier::Admin,
            Self::SmellReport(_) => AccessTier::Admin,
            Self::SmellStoredReport(_) => AccessTier::Agent,
            Self::LinkCodeSmell(_) => AccessTier::Agent,

            // ── Agent: codebase ───────────────────────────────────
            Self::CodebaseStats(_) => AccessTier::Agent,

            // ── Provisioning ──────────────────────────────────────
            Self::DbCreateDatabase(_) => AccessTier::Provisioning,
            Self::IngestStart(_) => AccessTier::Provisioning,
            Self::KgCreate(_) | Self::KgAddNode(_) | Self::KgAddEdge(_) => AccessTier::Provisioning,
            // Reading the status of a job is a bounded read, so an agent
            // session can poll one it was given without being provisioned.
            Self::IngestStatus(_) => AccessTier::Agent,

            // ── Home map (g13 step 1) ─────────────────────────────
            // A bounded read, and the caller writes no query. Whose map it
            // may read is checked in the service, not by the tier.
            Self::HomeList(_) => AccessTier::Agent,
            // It writes, and only the mapper of the database's owner sends it.
            Self::HomeApply(_) => AccessTier::Provisioning,

            // ── Admin: raw AQL ────────────────────────────────────
            Self::DbAql(_) => AccessTier::Admin,

            // ── Admin: unbounded writes ───────────────────────────
            Self::DbInsert(_) => AccessTier::Admin,
            Self::DbUpdate(_) => AccessTier::Admin,
            Self::DbDelete(_) => AccessTier::Admin,
            Self::DbPurge(_) => AccessTier::Admin,

            // ── Admin: schema mutation ────────────────────────────
            Self::DbCreateCollection(_) => AccessTier::Admin,
            Self::DbCreateIndex(_) => AccessTier::Admin,
            Self::DbGraphCreate(_) => AccessTier::Admin,
            Self::DbGraphDrop(_) => AccessTier::Admin,
            Self::DbGraphMaterialize(_) => AccessTier::Admin,
            // Seeding belongs with creating. `create_database` tells the caller
            // to seed with this next, and at Admin tier the instruction named a
            // step the caller could not take, so a provisioned client could make
            // a database and not finish it. Writes one metadata document into an
            // empty collection; it is not schema mutation on a live graph.
            Self::DbSchemaInit(_) => AccessTier::Provisioning,

            // ── Internal: system diagnostics ──────────────────────
            Self::Status(_) => AccessTier::Internal,
            Self::DbHealth(_) => AccessTier::Internal,
            Self::DbStats {} => AccessTier::Internal,
            // Enumeration, not diagnostics. Classified Internal when the tier
            // list was written, which put the only two commands that answer
            // "what is in this database" out of reach of the sessions that most
            // need them: one survey found `codebase_symbols` by guessing the
            // name, and could not establish whether any graph existed at all.
            // Both return names and counts, never document bodies.
            Self::DbCollections {} => AccessTier::Agent,
            Self::DbGraphList {} => AccessTier::Agent,
            Self::DbSchemaList {} => AccessTier::Internal,
            Self::DbSchemaShow(_) => AccessTier::Internal,
            Self::DbSchemaVersion {} => AccessTier::Internal,
        }
    }

    /// Where this command's writes land (g8).
    ///
    /// `None` is claimed only for a handler read down to the calls it makes.
    /// When in doubt the answer is `Other`, which costs an agent's credential
    /// the command and no other caller anything.
    // A catch-all arm would let a new command through unread, as for the tier.
    #[deny(
        clippy::wildcard_enum_match_arm,
        clippy::match_wildcard_for_single_variants
    )]
    pub fn write_scope(&self) -> WriteScope {
        match self {
            // ── Workspaces (g8) ───────────────────────────────────
            Self::WorkspaceWrite(_) | Self::WorkspaceDecide(_) => WriteScope::Workspace,

            // ── Reading desk ──────────────────────────────────────
            Self::ReadingOpen(_)
            | Self::ReadingOpenOrResume(_)
            | Self::ReadingUpload(_)
            | Self::ReadingExtract { .. }
            | Self::ReadingMutate(_)
            | Self::ReadingPropose(_) => WriteScope::Other,

            // ── Database ──────────────────────────────────────────
            // `db.aql` refuses mutating keywords by scanning the text. That is
            // a filter and not a guarantee, so it does not count as a read.
            Self::DbAql(_)
            | Self::DbInsert(_)
            | Self::DbUpdate(_)
            | Self::DbDelete(_)
            | Self::DbPurge(_)
            | Self::DbCreateCollection(_)
            | Self::DbCreateIndex(_)
            | Self::DbCreateDatabase(_)
            | Self::DbSchemaInit(_)
            | Self::DbGraphCreate(_)
            | Self::DbGraphDrop(_)
            | Self::DbGraphMaterialize(_) => WriteScope::Other,

            // ── Authored graph and ingest ─────────────────────────
            Self::KgCreate(_) | Self::KgAddNode(_) | Self::KgAddEdge(_) | Self::IngestStart(_) => {
                WriteScope::Other
            }

            // ── The home map (g13 step 1) ─────────────────────────
            Self::HomeApply(_) => WriteScope::Other,

            // ── Task board ────────────────────────────────────────
            // `task.dep` only shows blockers when it names neither `add` nor
            // `remove`. The scope is the command's and not the call's.
            Self::TaskCreate(_)
            | Self::TaskUpdate(_)
            | Self::TaskClose(_)
            | Self::TaskStart(_)
            | Self::TaskReview(_)
            | Self::TaskApprove(_)
            | Self::TaskBlock(_)
            | Self::TaskUnblock(_)
            | Self::TaskHandoff(_)
            | Self::TaskDep(_) => WriteScope::Other,

            // ── Smells ────────────────────────────────────────────
            // The three scans write no database. They run work on the host,
            // which is no agent's either.
            Self::LinkCodeSmell(_)
            | Self::SmellCheck(_)
            | Self::SmellVerify(_)
            | Self::SmellReport(_) => WriteScope::Other,

            // ── Reads ─────────────────────────────────────────────
            Self::ReadingRead(_)
            | Self::ReadingCapabilities {}
            | Self::WorkspaceRead(_)
            | Self::Orient(_)
            | Self::Status(_)
            | Self::DbQuery { .. }
            | Self::DbGet(_)
            | Self::DbFigure(_)
            | Self::DbText(_)
            | Self::DbLookup(_)
            | Self::DbList(_)
            | Self::DbCount(_)
            | Self::DbCollections {}
            | Self::DbStats {}
            | Self::DbHealth(_)
            | Self::DbCheck(_)
            | Self::DbRecent(_)
            | Self::DbGraphTraverse(_)
            | Self::DbGraphShortestPath(_)
            | Self::DbGraphNeighbors(_)
            | Self::DbGraphList {}
            | Self::DbSchemaList {}
            | Self::DbSchemaShow(_)
            | Self::DbSchemaVersion {}
            | Self::EmbedText { .. }
            | Self::GraphEmbedEmbed(_)
            | Self::GraphEmbedNeighbors(_)
            | Self::TaskList(_)
            | Self::TaskShow(_)
            | Self::TaskContext(_)
            | Self::TaskHandoffShow(_)
            | Self::TaskLog(_)
            | Self::TaskSessions(_)
            | Self::TaskUsage(_)
            | Self::TaskGraphIntegration(_)
            | Self::SmellStoredReport(_)
            | Self::HomeList(_)
            | Self::IngestStatus(_)
            | Self::CodebaseStats(_) => WriteScope::None,
        }
    }

    /// The name this command has on the wire, such as `db.query`.
    ///
    /// Read back from serde, so it cannot differ from the name a request used.
    pub fn wire_name(&self) -> String {
        serde_json::to_value(self)
            .ok()
            .and_then(|sent| sent["command"].as_str().map(str::to_owned))
            .unwrap_or_default()
    }

    /// Whether this command is safe for model/AI agent invocation.
    pub fn is_agent_safe(&self) -> bool {
        self.access_tier() == AccessTier::Agent
    }
}

// Serde defaults
fn default_direction() -> String {
    "outbound".to_string()
}
fn default_direction_any() -> String {
    "any".to_string()
}
fn default_one() -> u32 {
    1
}
fn default_task_type() -> String {
    "task".to_string()
}
fn default_priority() -> String {
    "medium".to_string()
}
fn default_metric() -> String {
    "cosine".to_string()
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Route a [`DaemonCommand`] to its native handler.
///
/// Returns the handler's JSON result on success. The match is exhaustive
/// with no catch-all arm, so every variant is guaranteed to have a
/// handler at compile time.
pub async fn dispatch(
    pool: &ArangoPool,
    config: &HadesConfig,
    cmd: DaemonCommand,
) -> Result<Value, DispatchError> {
    match cmd {
        // ── Workspaces (g8) ──────────────────────────────────────────
        DaemonCommand::WorkspaceRead(p) => {
            crate::workspace::read(pool, p).await.map_err(Into::into)
        }
        DaemonCommand::WorkspaceWrite(p) => {
            crate::workspace::write(pool, p).await.map_err(Into::into)
        }
        DaemonCommand::WorkspaceDecide(p) => {
            crate::workspace::decide(pool, p).await.map_err(Into::into)
        }
        DaemonCommand::ReadingRead(p) => crate::reading::read(pool, p).await.map_err(Into::into),
        DaemonCommand::ReadingCapabilities {} => crate::reading::capabilities(config)
            .await
            .map_err(Into::into),
        DaemonCommand::ReadingOpen(p) => crate::reading::open(pool, p).await.map_err(Into::into),
        DaemonCommand::ReadingOpenOrResume(p) => crate::reading::open_or_resume(pool, p)
            .await
            .map_err(Into::into),
        DaemonCommand::ReadingUpload(p) => {
            crate::reading::upload(pool, p).await.map_err(Into::into)
        }
        DaemonCommand::ReadingExtract { source_hash } => {
            crate::reading::extract(pool, config, source_hash)
                .await
                .map_err(Into::into)
        }
        DaemonCommand::ReadingMutate(p) => crate::reading::mutate(pool, p, false)
            .await
            .map_err(Into::into),
        DaemonCommand::ReadingPropose(p) => crate::reading::mutate(pool, p, true)
            .await
            .map_err(Into::into),

        // ── Home map (g13 step 1) ──────────────────────────────────────
        DaemonCommand::HomeList(p) => crate::home::list(pool, p).await.map_err(Into::into),
        DaemonCommand::HomeApply(p) => crate::home::apply(pool, p).await.map_err(Into::into),

        DaemonCommand::GraphEmbedEmbed(params) => {
            handlers::graph_embed_embed(pool, &params.node_id)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::GraphEmbedNeighbors(params) => {
            let limit = params.limit.unwrap_or(10);
            if limit == 0 {
                return Err(DispatchError::Handler(HandlerError::InvalidLimit {
                    limit,
                    max: MAX_LIMIT,
                }));
            }
            let limit = limit.min(MAX_LIMIT);
            handlers::graph_embed_neighbors(pool, &params.node_id, limit)
                .await
                .map_err(DispatchError::Handler)
        }

        // ── Database read commands ─────────────────────────────────────
        DaemonCommand::DbGet(params) => handlers::db_get(
            pool,
            &params.collection,
            &params.key,
            params.fields.as_deref(),
        )
        .await
        .map_err(DispatchError::Handler),
        DaemonCommand::DbText(params) => handlers::db_text(
            pool,
            &params.document_id,
            params.offset.unwrap_or(0),
            params.size.unwrap_or(DEFAULT_TEXT_PART),
            MAX_TEXT_CHARACTERS,
        )
        .await
        .map_err(DispatchError::Handler),
        DaemonCommand::DbFigure(params) => {
            handlers::db_figure(pool, config, &params.figure_key, &params.scope)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbCount(params) => handlers::db_count(pool, &params.collection)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbCollections {} => handlers::db_collections(pool)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbCheck(params) => handlers::db_check(pool, &params.document_id)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbRecent(params) => {
            let limit = params.limit.unwrap_or(10).min(MAX_LIMIT);
            handlers::db_recent(pool, limit, params.fields.as_deref())
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbLookup(params) => handlers::db_lookup(pool, &params)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbList(params) => {
            let limit = params.limit.unwrap_or(20).min(MAX_LIMIT);
            handlers::db_list(
                pool,
                params.collection.as_deref(),
                limit,
                params.paper.as_deref(),
                params.fields.as_deref(),
            )
            .await
            .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbAql(params) => {
            let limit = params.limit.map(|l| l.min(MAX_LIMIT));
            handlers::db_aql(pool, &params.aql, params.bind.as_ref(), limit)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbHealth(params) => handlers::db_health(pool, params.verbose)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbStats {} => handlers::db_stats(pool)
            .await
            .map_err(DispatchError::Handler),

        // ── Database write commands ───────────��───────────────────────
        DaemonCommand::DbInsert(params) => {
            handlers::db_insert(pool, &params.collection, &params.data)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::KgCreate(params) => handlers::kg_create(pool, &params.name)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::KgAddNode(params) => handlers::kg_add_node(pool, &params)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::KgAddEdge(params) => handlers::kg_add_edge(pool, &params)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbUpdate(params) => {
            handlers::db_update(pool, &params.collection, &params.key, &params.data)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbDelete(params) => {
            handlers::db_delete(pool, &params.collection, &params.key)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbPurge(params) => handlers::db_purge(pool, &params.document_id)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbCreateCollection(params) => {
            handlers::db_create_collection(pool, &params.name, params.collection_type.as_deref())
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbCreateIndex(params) => {
            handlers::db_create_index(pool, &params.collection, params.dimension, &params.metric)
                .await
                .map_err(DispatchError::Handler)
        }

        // ── Graph read commands ────────────────────────────────────────
        DaemonCommand::DbGraphTraverse(params) => {
            let limit = params.limit.unwrap_or(100).min(MAX_LIMIT);
            handlers::db_graph_traverse(
                pool,
                &params.start,
                &params.direction,
                params.min_depth,
                params.max_depth,
                limit,
                params.graph.as_deref(),
                params.fields.as_deref(),
            )
            .await
            .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbGraphShortestPath(params) => handlers::db_graph_shortest_path(
            pool,
            &params.source,
            &params.target,
            &params.direction,
            params.graph.as_deref(),
            params.fields.as_deref(),
        )
        .await
        .map_err(DispatchError::Handler),
        DaemonCommand::DbGraphNeighbors(params) => {
            let limit = params.limit.unwrap_or(20).min(MAX_LIMIT);
            handlers::db_graph_neighbors(
                pool,
                &params.vertex,
                &params.direction,
                limit,
                params.graph.as_deref(),
                params.fields.as_deref(),
            )
            .await
            .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbGraphList {} => handlers::db_graph_list(pool)
            .await
            .map_err(DispatchError::Handler),

        // ── Graph write commands ──────────────────────────────────────
        DaemonCommand::DbGraphCreate(params) => {
            handlers::db_graph_create(pool, &params.name, params.edge_definitions.as_ref())
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbGraphDrop(params) => {
            if !params.force {
                return Err(DispatchError::Handler(HandlerError::InvalidParameter {
                    name: "force".into(),
                    reason: "graph drop requires force=true confirmation".into(),
                }));
            }
            handlers::db_graph_drop(pool, &params.name, params.drop_collections)
                .await
                .map_err(DispatchError::Handler)
        }

        DaemonCommand::DbGraphMaterialize(params) => handlers::graph_materialize(
            pool,
            params.edge.as_deref(),
            params.dry_run,
            params.register,
        )
        .await
        .map_err(DispatchError::Handler),

        // ── Schema management ───────────────────────────────────────
        DaemonCommand::DbSchemaInit(params) => {
            handlers::schema_init(pool, &params.seed, params.force)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::DbSchemaList {} => handlers::schema_list(pool)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbSchemaShow(params) => handlers::schema_show(pool, &params.name)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::DbSchemaVersion {} => handlers::schema_version(pool)
            .await
            .map_err(DispatchError::Handler),

        // ── System commands ─────────────────────────────────────────
        DaemonCommand::Status(params) => handlers::status(pool, config, params.verbose)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::Orient(params) => handlers::orient(pool, params.collection.as_deref())
            .await
            .map_err(DispatchError::Handler),

        // ── Task commands ───────────────────────────────────────────
        DaemonCommand::TaskList(params) => {
            let limit = params.limit.unwrap_or(50).min(MAX_LIMIT);
            handlers::task_list(
                pool,
                params.status.as_deref(),
                params.task_type.as_deref(),
                params.parent.as_deref(),
                limit,
            )
            .await
            .map_err(DispatchError::Handler)
        }
        DaemonCommand::TaskShow(params) => handlers::task_show(pool, &params.key)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskCreate(params) => handlers::task_create(pool, &params)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskUpdate(params) => handlers::task_update(pool, &params)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskClose(params) => {
            handlers::task_close(pool, &params.key, params.message.as_deref())
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::TaskStart(params) => handlers::task_start(pool, &params.key)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskReview(params) => {
            handlers::task_review(pool, &params.key, params.message.as_deref())
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::TaskApprove(params) => {
            handlers::task_approve(pool, &params.key, params.human)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::TaskBlock(params) => handlers::task_block(
            pool,
            &params.key,
            params.message.as_deref(),
            params.blocker.as_deref(),
        )
        .await
        .map_err(DispatchError::Handler),
        DaemonCommand::TaskUnblock(params) => handlers::task_unblock(pool, &params.key)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskHandoff(params) => {
            handlers::task_handoff(pool, &params.key, params.message.as_deref())
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::TaskHandoffShow(params) => handlers::task_handoff_show(pool, &params.key)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskContext(params) => handlers::task_context(pool, &params.key)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskLog(params) => {
            let limit = params.limit.unwrap_or(20).min(MAX_LIMIT);
            handlers::task_log(pool, &params.key, limit)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::TaskSessions(params) => handlers::task_sessions(pool, &params.key)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskDep(params) => handlers::task_dep(
            pool,
            &params.key,
            params.add.as_deref(),
            params.remove.as_deref(),
            params.graph,
        )
        .await
        .map_err(DispatchError::Handler),
        DaemonCommand::TaskUsage(_) => handlers::task_usage(pool)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::TaskGraphIntegration(_) => Ok(handlers::task_graph_integration()),

        // ── Semantic search ───────────────────────────────────────────
        DaemonCommand::DbQuery {
            text,
            limit,
            collection,
            hybrid,
            rerank,
            structural,
            figure_limit,
        } => {
            let limit = validated_query_limit(limit).map_err(DispatchError::Handler)?;
            handlers::db_query(
                pool,
                config,
                &text,
                limit,
                collection.as_deref(),
                hybrid,
                rerank,
                structural,
                figure_limit.unwrap_or(DEFAULT_FIGURE_LIMIT),
            )
            .await
            .map_err(DispatchError::Handler)
        }

        // ── Embedding ─────────────────────────────────────────────────
        DaemonCommand::EmbedText { text } => handlers::embed_text(config, &text)
            .await
            .map_err(DispatchError::Handler),

        // ── Smell & Compliance ────────────────────────────────────────
        DaemonCommand::SmellCheck(params) => {
            handlers::smell_check(pool, &params.path, params.verbose)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::SmellVerify(params) => {
            handlers::smell_verify(pool, &params.path, &params.claims)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::SmellReport(params) => handlers::smell_report(pool, config, &params.path)
            .await
            .map_err(DispatchError::Handler),
        DaemonCommand::SmellStoredReport(params) => {
            handlers::smell_stored_report(pool, &params.path)
                .await
                .map_err(DispatchError::Handler)
        }
        DaemonCommand::LinkCodeSmell(params) => handlers::link_code_smell(
            pool,
            &params.source_id,
            &params.smell_id,
            &params.enforcement,
            &params.methods,
            params.summary.as_deref(),
        )
        .await
        .map_err(DispatchError::Handler),

        // ── Provisioning ─────────────────────────────────────────────
        DaemonCommand::DbCreateDatabase(p) => handlers::db_create_database(config, &p.name)
            .await
            .map_err(Into::into),
        DaemonCommand::IngestStart(p) => {
            handlers::ingest_start(pool, config, &p.path, p.force, p.allow_degraded_enrichment)
                .await
                .map_err(Into::into)
        }
        DaemonCommand::IngestStatus(p) => handlers::ingest_status(pool, &p.job_id)
            .await
            .map_err(Into::into),

        // ── Codebase ─────────────────────────────────────────────────
        DaemonCommand::CodebaseStats(_) => handlers::codebase_stats(pool)
            .await
            .map_err(DispatchError::Handler),
        // No catch-all arm. Every `DaemonCommand` variant is handled above,
        // and it stays that way: a new variant without an arm is now a
        // compile error rather than a runtime NOT_IMPLEMENTED that only
        // shows up when an agent calls the tool. `db.query` was the last
        // unimplemented command (#187), which is what made this possible.
    }
}

// ---------------------------------------------------------------------------
// Native handlers
// ---------------------------------------------------------------------------

/// The query of `db.text`, so a test can look at the row the server returns.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub const DB_TEXT_AQL_FOR_TEST: &str = handlers::TEXT_PART_AQL;

/// The first part of a text under another bound than [`MAX_TEXT_CHARACTERS`],
/// so a test needs no text of that length. No request can set the bound.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub async fn db_text_for_test(
    pool: &ArangoPool,
    document_id: &str,
    most: u64,
) -> Result<Value, HandlerError> {
    handlers::db_text(pool, document_id, 0, DEFAULT_TEXT_PART, most).await
}

mod handlers {
    use serde_json::{Value, json};

    use super::{HandlerError, KgAddEdgeParams, KgAddNodeParams, MAX_SCANNED_EMBEDDINGS};
    use crate::db::ArangoPool;
    use crate::db::collections::CollectionProfile;
    use crate::db::crud::{self, CollectionInfo, count_collection, list_collections};
    use crate::db::index;
    use crate::db::query::{self, ExecutionTarget};

    // ── Provisioning handlers ───────────────────────────────────────

    /// Create a database.
    ///
    /// ArangoDB's `POST /_api/database` only answers in the `_system` context,
    /// so this builds a second client with the database overridden, exactly as
    /// the CLI's `db create-database` does. Socket discovery and auth come from
    /// the same config, so the two paths cannot drift in how they connect.
    pub async fn db_create_database(
        config: &crate::config::HadesConfig,
        name: &str,
    ) -> Result<Value, HandlerError> {
        // ArangoDB's own name rules, checked here so a bad name is a clear error
        // rather than a 400 wrapped in a transport failure.
        let valid = !name.is_empty()
            && name.len() <= 64
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            && name.starts_with(|c: char| c.is_ascii_alphabetic());
        if !valid {
            return Err(HandlerError::InvalidParameter {
                name: "name".into(),
                reason: format!(
                    "'{name}' must start with a letter and contain only letters, \
                     digits, underscore or hyphen, at most 64 characters"
                ),
            });
        }

        let mut system_config = config.clone();
        system_config.database.name = Some("_system".to_string());
        let client = crate::db::ArangoClient::from_config(&system_config, false)
            .map_err(|e| create_database_error("ArangoDB connect failed".into(), e))?;

        let resp = client
            .post("database", &json!({ "name": name }))
            .await
            .map_err(|e| create_database_error(format!("failed to create database '{name}'"), e))?;

        Ok(json!({ "created": true, "name": name, "response": resp }))
    }

    /// The error `db_create_database` answers for a database failure.
    ///
    /// Every `ArangoError` but the two proxy ones becomes the
    /// `ServiceError(format!("{context}: {e}"))` main has always returned, so
    /// the code (`SERVICE_ERROR`) and the text (`service error: ...`, with no
    /// source chain appended) are unchanged byte for byte (ruling S19, after
    /// S9). Only a pinned client produces `EndpointUnavailable` or
    /// `ProxyRefused`; those keep the error as a source so
    /// `service::arango_code_in_chain` answers `DATABASE_UNAVAILABLE` or
    /// `PROXY_REFUSED` (spec 2.4).
    fn create_database_error(context: String, e: crate::db::ArangoError) -> HandlerError {
        match e {
            crate::db::ArangoError::EndpointUnavailable { .. }
            | crate::db::ArangoError::ProxyRefused { .. } => {
                HandlerError::Query { context, source: e }
            }
            other => HandlerError::ServiceError(format!("{context}: {other}")),
        }
    }

    /// Start an ingest as a detached job and return its id.
    ///
    /// Spawns this same binary rather than reimplementing the pipeline: the
    /// orchestration is 4,000 lines of analyzer preflight, discovery, routing,
    /// enrichment and batching, and a second copy of it would drift from the one
    /// the CLI exercises. `current_exe` rather than a PATH lookup, so the job
    /// runs the daemon's own build and not whatever `hades` resolves to.
    pub async fn ingest_start(
        pool: &ArangoPool,
        config: &crate::config::HadesConfig,
        path: &str,
        force: bool,
        allow_degraded_enrichment: bool,
    ) -> Result<Value, HandlerError> {
        crate::ingest_jobs::records::start(pool, config, path, force, allow_degraded_enrichment)
            .await
    }

    pub async fn ingest_status(pool: &ArangoPool, job_id: &str) -> Result<Value, HandlerError> {
        crate::ingest_jobs::records::status(pool, job_id).await
    }

    // ── Database read handlers ──────────────────────────────────────

    /// Fetch a single document by collection and key.
    pub async fn db_get(
        pool: &ArangoPool,
        collection: &str,
        key: &str,
        fields: Option<&[String]>,
    ) -> Result<Value, HandlerError> {
        // Project inside ArangoDB so bulk fields never cross the socket by default (#170).
        if collection.is_empty() {
            return Err(HandlerError::InvalidParameter {
                name: "collection".into(),
                reason: "must not be empty".into(),
            });
        }
        if key.contains('/') {
            return Err(HandlerError::InvalidParameter {
                name: "key".into(),
                reason: "must be a document key, without '/'".into(),
            });
        }
        let aql = "FOR d IN @@col FILTER d._key == @key LIMIT 1 \
                   RETURN @keep == null ? UNSET(d, @drop) : KEEP(d, @keep)";
        let bind = json!({"@col":collection,"key":key,"keep":fields,"drop":BULK_FIELDS});
        let result = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|source| {
                if source.is_not_found() {
                    HandlerError::DocumentNotFound {
                        collection: collection.into(),
                        key: key.into(),
                    }
                } else {
                    HandlerError::Query {
                        context: format!("failed to get {collection}/{key}"),
                        source,
                    }
                }
            })?;
        result
            .results
            .into_iter()
            .next()
            .filter(|document| !document.is_null())
            .ok_or_else(|| HandlerError::DocumentNotFound {
                collection: collection.into(),
                key: key.into(),
            })
    }

    /// The one row the query of [`db_text`] returns.
    #[derive(serde::Deserialize)]
    struct TextRow {
        found: bool,
        held: bool,
        /// The text is longer than the bound, and was not converted or cut.
        over: bool,
        /// A float, because AQL's `/` gives one. A byte count is exact in it.
        total: Option<f64>,
        part: Option<String>,
        hash: Option<String>,
    }

    /// Cut one part out of a stored text, on the server (g10 step 1, s51).
    ///
    /// AQL has no byte count for a string, so the total is half the length of
    /// the hex form. `SUBSTRING_BYTES` gives null when a cut falls inside a
    /// character. A character is at most 4 bytes, so one of four end positions
    /// fits, and when none does it is the start that is inside a character.
    ///
    /// The length is tested first, and a text over `@most` is not converted or
    /// cut. Each test stands in the expression it guards, because the
    /// server may run a calculation before a `FILTER` above it.
    ///
    /// The hash is the one of the file the document was read from. The profiled
    /// pipeline keeps it inside `file_ingestion`. That object also holds paths,
    /// so the choice is made here and nothing else of it leaves the server.
    /// `source_sha256` is not a fallback: it is a hash of the text.
    pub(super) const TEXT_PART_AQL: &str = "\
        LET row = DOCUMENT(@id) \
        LET held = IS_STRING(row.full_text) \
        LET over = held AND LENGTH(row.full_text) > @most \
        LET total = held AND NOT over ? LENGTH(TO_HEX(row.full_text)) / 2 : null \
        LET want = total == null ? 0 : MIN([@size, total - @offset]) \
        LET part = want <= 0 ? null : FIRST( \
          FOR back IN 0..3 \
            LET cut = back < want ? SUBSTRING_BYTES(row.full_text, @offset, want - back) : null \
            FILTER cut != null \
            LIMIT 1 \
            RETURN cut) \
        RETURN { found: row != null, held, over, total, part, \
          hash: FIRST( \
            FOR hash IN [row.content_hash, row.file_ingestion.content_sha256] \
              FILTER IS_STRING(hash) AND LENGTH(hash) <= 128 \
              LIMIT 1 \
              RETURN hash) }";

    /// One part of a stored document's text (g10 step 1, s51).
    ///
    /// `offset`, `total_bytes` and `next` count bytes of UTF-8, as a chunk's
    /// `start_char` and `end_char` do. The server cuts the text, so this
    /// process never holds more than one bounded reply, whatever the size of
    /// the document. `most` is [`super::MAX_TEXT_CHARACTERS`] for every request.
    pub async fn db_text(
        pool: &ArangoPool,
        document_id: &str,
        offset: u64,
        size: u32,
        most: u64,
    ) -> Result<Value, HandlerError> {
        let invalid = |name: &str, reason: String| HandlerError::InvalidParameter {
            name: name.into(),
            reason,
        };
        // By name, not `CollectionProfile::default_profile()`: see `db_figure`.
        let profile = |name: &str| {
            CollectionProfile::get(name).ok_or_else(|| {
                HandlerError::ServiceError(format!("no collection profile is named '{name}'"))
            })
        };
        let documents = profile("default")?.metadata;
        let code_files = profile("codebase")?.metadata;

        let key = match parse_node_id(document_id) {
            Ok((collection, _)) if collection == code_files => {
                return Err(invalid(
                    "document_id",
                    "only rows of documents are read here. The text of a code file is in \
                     codebase_chunks, one row for each chunk, found by file_key"
                        .into(),
                ));
            }
            // 254 bytes is ArangoDB's own limit for a key.
            Ok((collection, key)) if collection == documents && key.len() <= 254 => key,
            _ => {
                return Err(invalid(
                    "document_id",
                    "a document id has the form documents/KEY".into(),
                ));
            }
        };
        if !(super::MIN_TEXT_PART..=super::MAX_TEXT_PART).contains(&size) {
            return Err(invalid(
                "size",
                format!(
                    "a part is {} to {} bytes",
                    super::MIN_TEXT_PART,
                    super::MAX_TEXT_PART
                ),
            ));
        }

        let not_found = || HandlerError::DocumentNotFound {
            collection: documents.into(),
            key: key.into(),
        };
        let too_large = || HandlerError::TextTooLarge {
            collection: documents.into(),
            key: key.into(),
        };
        let row = query::query_fold(
            pool,
            TEXT_PART_AQL,
            json!({"id": document_id, "offset": offset, "size": size, "most": most}),
            query::FoldLimits {
                batch_size: 1,
                response_bytes: super::TEXT_REPLY_BYTES,
                max_rows: 1,
                // Not a bound on the server's memory for one call. ArangoDB
                // counts a value when it is stored in a block's register, and
                // not the temporary strings of `TO_HEX`, `SUBSTRING_BYTES` and
                // the attribute reads.
                server_memory_bytes: 256 * 1024 * 1024,
            },
            None::<TextRow>,
            |held, row| {
                *held = Some(serde_json::from_value(row)?);
                Ok(())
            },
            (),
        )
        .await
        .map_err(|source| {
            // A database without a `documents` collection, as in `db_get`.
            if source.is_not_found() {
                not_found()
            } else if source.is_query_memory_limit() {
                tracing::warn!(%document_id, error = %source, "db.text reached its memory limit");
                too_large()
            } else {
                HandlerError::Query {
                    context: format!("failed to read the text of {document_id}"),
                    source,
                }
            }
        })?
        .filter(|row| row.found)
        .ok_or_else(not_found)?;

        if row.over {
            return Err(too_large());
        }
        let Some(total) = row.total.filter(|_| row.held).map(|total| total as u64) else {
            return Err(invalid(
                "document_id",
                format!("{document_id} holds no stored text"),
            ));
        };
        if offset > total {
            return Err(invalid(
                "offset",
                format!("{document_id} holds {total} bytes of text, and {offset} is past the end"),
            ));
        }
        let text = match row.part {
            Some(part) => part,
            None if offset == total => String::new(),
            None => {
                return Err(invalid(
                    "offset",
                    format!(
                        "{offset} is inside a character of {document_id}. The next value of a \
                         reply is always the start of one"
                    ),
                ));
            }
        };
        let end = offset + text.len() as u64;
        Ok(json!({
            "document_id": document_id,
            "content_hash": row.hash,
            "total_bytes": total,
            "offset": offset,
            "next": (end < total).then_some(end),
            "text": text,
        }))
    }

    /// A stored `source_rel`, as it may be shown to an agent: a relative path
    /// without a `..` component, or null.
    ///
    /// Ingest derives `source_rel` from the tree, but the row is only data by
    /// the time a search or `db.figure` reads it: an older ingest, a manual
    /// edit or a `--metadata` value written before that key was protected can
    /// leave an absolute path or a climb out of the corpus there. Network
    /// agents are promised `source_rel` in place of `source_path` (design
    /// section 8), so anything that is not a plain relative path is dropped
    /// rather than passed on.
    pub(crate) fn safe_source_rel(value: &Value) -> Value {
        use std::path::{Component, Path};
        match value.as_str() {
            Some(rel)
                if !rel.is_empty()
                    && Path::new(rel)
                        .components()
                        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) =>
            {
                Value::String(rel.to_string())
            }
            _ => Value::Null,
        }
    }

    /// One stored figure's picture, read fresh from its source file
    /// (s15/g6 design 8).
    ///
    /// The database holds a pointer to the picture, never its pixels, so this
    /// looks up the figure and its document's `source_path`, then has
    /// [`crate::figures::fetch_file_figure`] check the path against `scope`
    /// and the bytes against `image_sha256`. A `figure` inside a PDF is
    /// rendered by the extractor instead, through
    /// [`crate::figures::fetch_document_figure`]. A refusal names its reason, the
    /// figure key and `source_rel`. The absolute path goes to the server log
    /// only: the response and the refusal reach network agents.
    pub async fn db_figure(
        pool: &ArangoPool,
        config: &crate::config::HadesConfig,
        figure_key: &str,
        scope: &crate::figures::AttachScope,
    ) -> Result<Value, HandlerError> {
        use crate::figures::{FIGURE_BASE64_BUDGET, FigureRefusal, fetch_file_figure};
        use base64::Engine as _;

        if figure_key.is_empty() || figure_key.contains('/') {
            return Err(HandlerError::InvalidParameter {
                name: "figure_key".into(),
                reason: "must be a figure key from db_query's figures list, without '/'".into(),
            });
        }
        // `db.figure` has no collection argument: figures are stored only
        // under the profile named `default` (the codebase profile names none).
        // Chosen by name, not by `CollectionProfile::default_profile()`, which
        // follows `HADES_DEFAULT_COLLECTION`: a daemon run with that set to
        // `codebase` would otherwise fail every figure fetch.
        let profile = CollectionProfile::get("default").ok_or_else(|| {
            HandlerError::ServiceError("no collection profile is named 'default'".into())
        })?;
        let figures_col = profile.figures.ok_or_else(|| {
            HandlerError::ServiceError("the default profile names no figures collection".into())
        })?;
        let aql = "FOR f IN @@figures FILTER f._key == @key LIMIT 1 \
                   LET d = DOCUMENT(CONCAT(@metadata, '/', f[@fk])) \
                   RETURN { figure_key: f._key, parent_key: f[@fk], kind: f.kind, \
                            image_sha256: f.image_sha256, page_no: f.page_no, bbox: f.bbox, \
                            content_hash: d.content_hash, \
                            source_path: d.source_path, source_rel: d.source_rel }";
        let bind = json!({
            "@figures": figures_col,
            "metadata": profile.metadata,
            "fk": profile.foreign_key,
            "key": figure_key,
        });
        let not_found = || HandlerError::DocumentNotFound {
            collection: figures_col.into(),
            key: figure_key.into(),
        };
        let found = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|source| {
                // A database ingested before s15 has no figures collection.
                if source.is_not_found() {
                    not_found()
                } else {
                    HandlerError::Query {
                        context: format!("failed to get figure '{figure_key}'"),
                        source,
                    }
                }
            })?
            .results
            .into_iter()
            .next()
            .filter(|row| !row.is_null())
            .ok_or_else(not_found)?;

        let text = |field: &str| found.get(field).and_then(Value::as_str);
        let source_rel = safe_source_rel(&found["source_rel"]);
        let refuse = |refusal: FigureRefusal| {
            let place = match source_rel.as_str() {
                Some(rel) => format!("figure '{figure_key}' (source_rel '{rel}')"),
                None => format!("figure '{figure_key}'"),
            };
            let detail = match &refusal {
                FigureRefusal::OutsideAttachRoot => format!(
                    "{place} is not under a folder this endpoint may read pictures from \
                     (--mcp-attach-root)"
                ),
                FigureRefusal::Changed => format!(
                    "{place}: the file changed since it was ingested; re-ingest it to \
                     fetch the picture"
                ),
                // The file hash still matches, so a resync skips the file; only
                // an ingest with `force` stores its figures again (s28 review).
                FigureRefusal::PictureNotYielded => format!(
                    "{place}: the file is unchanged since it was ingested but no longer \
                     yields this picture, as after an extractor upgrade; an ingest with \
                     force stores its figures again"
                ),
                FigureRefusal::Missing => format!("{place}: the source file is gone"),
                FigureRefusal::TooLarge => format!(
                    "{place}: even scaled to {} px the picture passes the response cap",
                    crate::figures::RETURN_MAX_SIDE
                ),
                FigureRefusal::Unavailable(why) => format!("{place}: {why}"),
            };
            HandlerError::FigureRefused {
                reason: refusal.as_str(),
                detail,
            }
        };

        let fetched = match text("kind") {
            Some("file") => {
                let Some(source_path) = text("source_path") else {
                    // Its document is gone, or predates `source_path` being
                    // recorded: there is no file to read.
                    return Err(refuse(FigureRefusal::Missing));
                };
                let Some(sha) = text("image_sha256") else {
                    return Err(refuse(FigureRefusal::Unavailable(
                        "the figure row records no image_sha256, so the file cannot be checked"
                            .into(),
                    )));
                };
                fetch_file_figure(
                    std::path::Path::new(source_path),
                    sha,
                    scope,
                    FIGURE_BASE64_BUDGET,
                )
                .await
                .map_err(|refusal| (source_path, refusal))
            }
            Some("figure") => {
                let Some(source_path) = text("source_path") else {
                    return Err(refuse(FigureRefusal::Missing));
                };
                render_pdf_figure(config, &found, source_path, scope)
                    .await
                    .map_err(|refusal| (source_path, refusal))
            }
            other => {
                return Err(refuse(FigureRefusal::Unavailable(format!(
                    "unknown figure kind {}",
                    other.map_or("(none)".to_string(), |k| format!("'{k}'"))
                ))));
            }
        };
        let fetched = match fetched {
            Ok(fetched) => fetched,
            Err((source_path, refusal)) => {
                // The absolute path is for the operator, not the agent.
                tracing::info!(
                    figure_key,
                    source_path,
                    reason = refusal.as_str(),
                    "db.figure refused"
                );
                return Err(refuse(refusal));
            }
        };
        Ok(json!({
            "figure_key": found["figure_key"],
            "parent_key": found["parent_key"],
            "kind": found["kind"],
            "source_rel": source_rel,
            "mime_type": "image/jpeg",
            "width": fetched.width,
            "height": fetched.height,
            "data_base64": base64::engine::general_purpose::STANDARD.encode(&fetched.jpeg),
        }))
    }

    /// Open one figure stored from inside a document, checking in the order
    /// the design fixes: attach scope, a `content_hash` on the document, then
    /// for a PDF a `page_no` and a `bbox` with a known origin and a region
    /// render, and for any other source the picture's hash in a fresh
    /// conversion (s28).
    async fn render_pdf_figure(
        config: &crate::config::HadesConfig,
        found: &Value,
        source_path: &str,
        scope: &crate::figures::AttachScope,
    ) -> Result<crate::figures::FetchedFigure, crate::figures::FigureRefusal> {
        use crate::figures::{
            FIGURE_BASE64_BUDGET, FigureRefusal, check_attach_scope, connect_extractor,
            fetch_document_figure, fetch_embedded_figure,
        };
        use crate::persephone::extraction::BoundingBox;

        let path = std::path::Path::new(source_path);
        check_attach_scope(path, scope).await?;
        let Some(content_hash) = found["content_hash"].as_str().filter(|h| !h.is_empty()) else {
            return Err(FigureRefusal::Unavailable(
                "the document records no content_hash, so the file cannot be checked. \
                 Re-ingest it to fetch the picture"
                    .into(),
            ));
        };
        // Only a PDF can be rendered by region. Every other source is found
        // again by its picture's hash in a fresh conversion (s28): a DOCX,
        // HTML file or archive records no page, and a PPTX records its slide
        // and a box that RenderRegion cannot draw (s28 VM check).
        let is_pdf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
        if !is_pdf {
            let Some(image_sha256) = found["image_sha256"].as_str().filter(|h| !h.is_empty())
            else {
                return Err(FigureRefusal::Unavailable(
                    "the figure records no image hash".into(),
                ));
            };
            // The source is hashed before the extractor is contacted, so the
            // connect happens inside (PR 283 review).
            return fetch_embedded_figure(
                &config.extraction.service.socket,
                path,
                scope,
                content_hash,
                image_sha256,
                FIGURE_BASE64_BUDGET,
            )
            .await;
        }
        let page_no = found["page_no"]
            .as_u64()
            .and_then(|p| u32::try_from(p).ok())
            .filter(|&p| p > 0);
        // A PDF picture always records its page and region, so one without
        // is a damaged row. Converting the whole PDF again for it would be
        // extractor work the caller cannot see the cost of.
        let (Some(page_no), Some(b)) = (page_no, found["bbox"].as_object()) else {
            return Err(FigureRefusal::Unavailable(
                "the figure records no page or no region to render".into(),
            ));
        };
        // Fail closed on the origin: the extractor treats any value other
        // than BOTTOMLEFT as TOPLEFT, which would crop a mirrored region.
        let origin = b.get("coord_origin").and_then(Value::as_str);
        let coord = |name: &str| b.get(name).and_then(Value::as_f64).map(|v| v as f32);
        let (Some(origin @ ("TOPLEFT" | "BOTTOMLEFT")), Some(l), Some(t), Some(r), Some(bt)) =
            (origin, coord("l"), coord("t"), coord("r"), coord("b"))
        else {
            return Err(FigureRefusal::Unavailable(
                "the figure's region has an unknown coordinate origin or is incomplete".into(),
            ));
        };
        let bbox = BoundingBox {
            l,
            t,
            r,
            b: bt,
            coord_origin: origin.to_string(),
        };
        let client = connect_extractor(&config.extraction.service.socket).await?;
        fetch_document_figure(
            &client,
            path,
            scope,
            content_hash,
            page_no,
            bbox,
            FIGURE_BASE64_BUDGET,
        )
        .await
    }

    /// Vertex reads default to metadata: corpus text and vectors can dwarf the
    /// useful context and overflow client responses. Project these fields out on
    /// the server, before transfer; explicit fields opt back in (#170).
    pub(super) const BULK_FIELDS: &[&str] = &["full_text", "embedding", "text", "body"];

    /// Count documents in a collection.
    pub async fn db_count(pool: &ArangoPool, collection: &str) -> Result<Value, HandlerError> {
        let count = count_collection(pool, collection)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to count collection '{collection}'"),
                source: e,
            })?;
        Ok(json!({ "collection": collection, "count": count }))
    }

    /// List all non-system collections with document counts.
    pub async fn db_collections(pool: &ArangoPool) -> Result<Value, HandlerError> {
        let collections = list_collections(pool, true)
            .await
            .map_err(|e| HandlerError::Query {
                context: "failed to list collections".into(),
                source: e,
            })?;

        let mut entries = Vec::with_capacity(collections.len());
        for col in &collections {
            let count = match count_collection(pool, &col.name).await {
                Ok(n) => n,
                Err(e) if e.is_not_found() => 0,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to count collection '{}'", col.name),
                        source: e,
                    });
                }
            };
            let type_name = if col.collection_type == 3 {
                "edge"
            } else {
                "document"
            };
            entries.push(json!({
                "name": col.name,
                "type": type_name,
                "count": count,
            }));
        }

        Ok(json!({
            "database": pool.database(),
            "collections": entries,
            "total": entries.len(),
        }))
    }

    /// Refuse before opening a cursor unless a persistent leading-field index exists.
    pub async fn db_lookup(
        pool: &ArangoPool,
        params: &super::DbLookupParams,
    ) -> Result<Value, HandlerError> {
        let limit = params.limit.unwrap_or(10).min(super::MAX_LIMIT);
        if limit == 0 {
            return Err(HandlerError::InvalidLimit {
                limit,
                max: super::MAX_LIMIT,
            });
        }
        let indexes = crate::db::index::list_indexes(pool, &params.collection)
            .await
            .map_err(|source| HandlerError::Query {
                context: format!("cannot read indexes for collection '{}'", params.collection),
                source,
            })?;
        let mut available: Vec<_> = indexes
            .iter()
            .filter(|index| index.index_type == "persistent")
            .filter_map(|index| index.fields.first().cloned())
            .collect();
        available.sort();
        available.dedup();
        let hints: Vec<_> = indexes
            .iter()
            .filter(|index| {
                index.index_type == "persistent" && index.fields.first() == Some(&params.field)
            })
            .map(|index| index.name.clone())
            .filter(|name| !name.is_empty())
            .collect();
        if hints.is_empty() {
            return Err(HandlerError::InvalidParameter {
                name: "field".into(),
                reason: format!(
                    "collection '{}' has no persistent leading-field index for '{}'; indexed fields available: {:?}",
                    params.collection, params.field, available
                ),
            });
        }
        // Force the checked index even if it vanishes or is unusable (e.g. sparse/null).
        // AQL must fail rather than substitute a collection scan (#173).
        let aql = "FOR d IN @@col OPTIONS { indexHint: @indexes, forceIndexHint: true } \
                   FILTER d.@path == @value LIMIT @limit \
                   RETURN @keep == null ? UNSET(d, @drop) : KEEP(d, @keep)";
        let bind = json!({"@col": params.collection, "indexes": hints,
            "path": params.field.split('.').collect::<Vec<_>>(), "value": params.value,
            "limit": limit, "keep": params.fields, "drop": BULK_FIELDS});
        let rows = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|source| HandlerError::Query {
                context: format!(
                    "indexed lookup failed for collection '{}' field '{}'",
                    params.collection, params.field
                ),
                source,
            })?
            .results;
        Ok(json!({"collection": params.collection, "documents": rows, "count": rows.len()}))
    }

    /// Check if a document exists by its full _id (collection/key).
    pub async fn db_check(pool: &ArangoPool, document_id: &str) -> Result<Value, HandlerError> {
        let (col, key) = parse_node_id(document_id)?;
        let exists = match crud::get_document(pool, col, key).await {
            Ok(_) => true,
            Err(e) if e.is_not_found() => false,
            Err(e) => {
                return Err(HandlerError::Query {
                    context: format!("failed to check {document_id}"),
                    source: e,
                });
            }
        };
        Ok(json!({ "document_id": document_id, "exists": exists }))
    }

    /// Return recently created/updated documents across collection profiles.
    pub async fn db_recent(
        pool: &ArangoPool,
        limit: u32,
        fields: Option<&[String]>,
    ) -> Result<Value, HandlerError> {
        let profile = CollectionProfile::default_profile();
        let aql = "FOR d IN @@col \
                    SORT d.created_at DESC, d._rev DESC \
                    LIMIT @limit \
                    RETURN MERGE(@keep == null ? UNSET(d, @drop) : KEEP(d, @keep), { _collection: @col_name })";

        let bind = json!({
            "@col": profile.metadata,
            "col_name": profile.metadata,
            "keep": fields, "drop": BULK_FIELDS,
            "limit": limit,
        });

        let result =
            query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader).await;

        let result = match result {
            Ok(r) => r,
            Err(e) if e.is_not_found() => {
                return Ok(json!({
                    "collection": profile.metadata,
                    "documents": [],
                    "count": 0,
                    "note": format!("collection '{}' does not exist in this database", profile.metadata),
                }));
            }
            Err(e) => {
                return Err(HandlerError::Query {
                    context: format!("failed to query recent from '{}'", profile.metadata),
                    source: e,
                });
            }
        };

        Ok(json!({
            "collection": profile.metadata,
            "documents": result.results,
            "count": result.results.len(),
        }))
    }

    /// List documents from a collection profile with optional paper filter.
    pub async fn db_list(
        pool: &ArangoPool,
        collection: Option<&str>,
        limit: u32,
        paper: Option<&str>,
        fields: Option<&[String]>,
    ) -> Result<Value, HandlerError> {
        let profile = match collection {
            Some(name) => {
                CollectionProfile::get(name).ok_or_else(|| HandlerError::InvalidParameter {
                    name: "collection".into(),
                    reason: format!(
                        "unknown profile '{name}' — valid profiles: {}",
                        CollectionProfile::all()
                            .iter()
                            .map(|(n, _)| *n)
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                })?
            }
            None => CollectionProfile::default_profile(),
        };

        let (aql, bind) = if let Some(paper_id) = paper {
            (
                "FOR d IN @@col \
                 FILTER d.paper_id == @paper_id || d.document_id == @paper_id || d.external_id == @paper_id \
                 LIMIT @limit \
                 RETURN @keep == null ? UNSET(d, @drop) : KEEP(d, @keep)",
                json!({
                    "@col": profile.metadata,
                    "paper_id": paper_id,
                    "limit": limit,
                    "keep": fields,
                    "drop": BULK_FIELDS,
                }),
            )
        } else {
            (
                "FOR d IN @@col \
                 LIMIT @limit \
                 RETURN @keep == null ? UNSET(d, @drop) : KEEP(d, @keep)",
                json!({
                    "@col": profile.metadata,
                    "limit": limit,
                    "keep": fields,
                    "drop": BULK_FIELDS,
                }),
            )
        };

        let result =
            query::query(pool, aql, Some(&bind), None, true, ExecutionTarget::Reader).await;

        // Return empty list if the collection doesn't exist in this database.
        let result = match result {
            Ok(r) => r,
            Err(e) if e.is_not_found() => {
                return Ok(json!({
                    "collection": profile.metadata,
                    "documents": [],
                    "count": 0,
                    "full_count": 0,
                    "note": format!("collection '{}' does not exist in this database", profile.metadata),
                }));
            }
            Err(e) => {
                return Err(HandlerError::Query {
                    context: format!("failed to list from '{}'", profile.metadata),
                    source: e,
                });
            }
        };

        Ok(json!({
            "collection": profile.metadata,
            "documents": result.results,
            "count": result.results.len(),
            "full_count": result.full_count,
        }))
    }

    /// Execute a raw AQL query (read-only enforced).
    pub async fn db_aql(
        pool: &ArangoPool,
        aql: &str,
        bind: Option<&Value>,
        limit: Option<u32>,
    ) -> Result<Value, HandlerError> {
        // Reject non-object bind values — AQL bind vars must be a map.
        if let Some(v) = bind.filter(|v| !v.is_object()) {
            return Err(HandlerError::InvalidParameter {
                name: "bind".into(),
                reason: format!(
                    "bind must be an object/map of bind variables, got {}",
                    match v {
                        Value::Array(_) => "array",
                        Value::String(_) => "string",
                        Value::Number(_) => "number",
                        Value::Bool(_) => "bool",
                        Value::Null => "null",
                        _ => "non-object",
                    }
                ),
            });
        }

        // Reject mutating AQL — this handler is read-only. String literals and
        // comments are stripped first so keywords inside them, like the value
        // "INSERT TITLE", are not false positives.
        if let Some(keyword) = mutating_aql_keyword(aql) {
            return Err(HandlerError::InvalidParameter {
                name: "aql".into(),
                reason: format!(
                    "mutating AQL ({keyword}) not allowed via db.aql — use the write-specific commands"
                ),
            });
        }

        let full_aql = if let Some(lim) = limit {
            // Wrap in a subquery so LIMIT applies correctly regardless
            // of whether the user's AQL already contains RETURN.
            format!("FOR __r IN ({aql}) LIMIT {lim} RETURN __r")
        } else {
            aql.to_string()
        };

        let result = query::query(pool, &full_aql, bind, None, false, ExecutionTarget::Reader)
            .await
            .map_err(|e| HandlerError::Query {
                context: "AQL execution failed".into(),
                source: e,
            })?;

        Ok(json!({
            "results": result.results,
            "count": result.results.len(),
        }))
    }

    /// Health check — ArangoDB connectivity + optional integrity checks.
    pub async fn db_health(pool: &ArangoPool, verbose: bool) -> Result<Value, HandlerError> {
        let status = pool.health_check().await;

        let mut result = json!({
            "database": pool.database(),
            "arangodb": {
                "version": status.version,
                "reader_ok": status.reader_ok,
                "writer_ok": status.writer_ok,
                "shared_connection": status.shared,
                "route": status.route,
                "status": if status.reader_ok && status.writer_ok { "healthy" } else { "degraded" },
            },
        });

        if verbose {
            // Add per-collection info for verbose mode.
            let collections =
                list_collections(pool, true)
                    .await
                    .map_err(|e| HandlerError::Query {
                        context: "failed to list collections for health check".into(),
                        source: e,
                    })?;
            let mut col_details = Vec::new();
            for col in &collections {
                let count = match count_collection(pool, &col.name).await {
                    Ok(n) => n,
                    Err(e) if e.is_not_found() => 0,
                    Err(e) => {
                        return Err(HandlerError::Query {
                            context: format!("failed to count '{}' during health check", col.name),
                            source: e,
                        });
                    }
                };
                let indexes = match index::list_indexes(pool, &col.name).await {
                    Ok(idx) => idx,
                    Err(e) if e.is_not_found() => Vec::new(),
                    Err(e) => {
                        return Err(HandlerError::Query {
                            context: format!("failed to list indexes for '{}'", col.name),
                            source: e,
                        });
                    }
                };
                let type_name = if col.collection_type == 3 {
                    "edge"
                } else {
                    "document"
                };
                col_details.push(json!({
                    "name": col.name,
                    "type": type_name,
                    "count": count,
                    "indexes": indexes.len(),
                }));
            }
            result["collections"] = json!(col_details);
            result["collection_count"] = json!(collections.len());
        }

        Ok(result)
    }

    /// Aggregate statistics across all collection profiles.
    pub async fn db_stats(pool: &ArangoPool) -> Result<Value, HandlerError> {
        // Collection 404s are empty profiles only after the database itself exists (#164).
        pool.reader()
            .get("database/current")
            .await
            .map_err(|source| HandlerError::Query {
                context: format!("failed to inspect database '{}'", pool.database()),
                source,
            })?;
        let mut profiles_data = Vec::new();
        let mut total_docs: u64 = 0;
        let mut total_chunks: u64 = 0;
        let mut total_embeddings: u64 = 0;

        for (name, profile) in CollectionProfile::all() {
            let meta_count = match count_collection(pool, profile.metadata).await {
                Ok(n) => n,
                Err(e) if e.is_not_found() => 0,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to count '{}'", profile.metadata),
                        source: e,
                    });
                }
            };
            let chunk_count = match count_collection(pool, profile.chunks).await {
                Ok(n) => n,
                Err(e) if e.is_not_found() => 0,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to count '{}'", profile.chunks),
                        source: e,
                    });
                }
            };
            let emb_count = match count_collection(pool, profile.embeddings).await {
                Ok(n) => n,
                Err(e) if e.is_not_found() => 0,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to count '{}'", profile.embeddings),
                        source: e,
                    });
                }
            };

            total_docs += meta_count;
            total_chunks += chunk_count;
            total_embeddings += emb_count;

            profiles_data.push(json!({
                "name": name,
                "metadata_collection": profile.metadata,
                "chunks_collection": profile.chunks,
                "embeddings_collection": profile.embeddings,
                "documents": meta_count,
                "chunks": chunk_count,
                "embeddings": emb_count,
            }));
        }

        Ok(json!({
            "database": pool.database(),
            "profiles": profiles_data,
            "totals": {
                "documents": total_docs,
                "chunks": total_chunks,
                "embeddings": total_embeddings,
            },
        }))
    }

    // ── Database write handlers ──────────────────────────────────────

    fn validate_insert_response(input: &Value, response: &Value) -> Result<(), HandlerError> {
        let malformed = || {
            HandlerError::Query {
            context: "invalid insert response; write outcome is uncertain; inspect database state before retrying".into(),
            source: crate::db::ArangoError::Request("expected one typed outcome per submitted document".into()),
        }
        };
        let rows: &[Value] = if let Some(items) = input.as_array() {
            let rows = response.as_array().ok_or_else(malformed)?;
            if rows.len() != items.len() {
                return Err(malformed());
            }
            rows
        } else {
            std::slice::from_ref(response)
        };
        let mut outcomes = Vec::with_capacity(rows.len());
        let mut failed = 0;
        for (index, row) in rows.iter().enumerate() {
            if !row.is_object() {
                return Err(malformed());
            }
            match row.get("error") {
                Some(Value::Bool(true)) => {
                    failed += 1;
                    outcomes.push(json!({"index":index, "error":true,
                        "errorNum":row.get("errorNum"), "errorMessage":row.get("errorMessage")}));
                }
                None | Some(Value::Bool(false)) => {
                    for field in ["_id", "_key", "_rev"] {
                        if !row
                            .get(field)
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.is_empty())
                        {
                            return Err(malformed());
                        }
                    }
                    outcomes.push(json!({"index":index, "error":false,
                        "_id":row["_id"], "_key":row["_key"], "_rev":row["_rev"]}));
                }
                _ => return Err(malformed()),
            }
        }
        if failed > 0 {
            return Err(HandlerError::InsertFailed {
                succeeded: rows.len() - failed,
                failed,
                outcomes: Value::Array(outcomes),
            });
        }
        Ok(())
    }

    /// Insert a single document (or array) into a collection.
    pub async fn db_insert(
        pool: &ArangoPool,
        collection: &str,
        data: &Value,
    ) -> Result<Value, HandlerError> {
        if !data.is_object()
            && !data
                .as_array()
                .is_some_and(|items| items.iter().all(Value::is_object))
        {
            return Err(HandlerError::InvalidParameter {
                name: "data".into(),
                reason: "insert requires a document object or array of document objects".into(),
            });
        }
        let resp = crud::insert_document(pool, collection, data)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to insert into '{collection}'"),
                source: e,
            })?;
        validate_insert_response(data, &resp)?;
        Ok(resp)
    }

    /// Update (merge-patch) a document's fields.
    pub async fn db_update(
        pool: &ArangoPool,
        collection: &str,
        key: &str,
        data: &Value,
    ) -> Result<Value, HandlerError> {
        crud::update_document(pool, collection, key, data)
            .await
            .map_err(|e| {
                if e.is_not_found() {
                    HandlerError::DocumentNotFound {
                        collection: collection.to_string(),
                        key: key.to_string(),
                    }
                } else {
                    HandlerError::Query {
                        context: format!("failed to update {collection}/{key}"),
                        source: e,
                    }
                }
            })
    }

    /// Delete a single document by collection and key.
    pub async fn db_delete(
        pool: &ArangoPool,
        collection: &str,
        key: &str,
    ) -> Result<Value, HandlerError> {
        crud::delete_document(pool, collection, key)
            .await
            .map_err(|e| {
                if e.is_not_found() {
                    HandlerError::DocumentNotFound {
                        collection: collection.to_string(),
                        key: key.to_string(),
                    }
                } else {
                    HandlerError::Query {
                        context: format!("failed to delete {collection}/{key}"),
                        source: e,
                    }
                }
            })
    }

    /// Cascade-delete a document and its related chunks/embeddings.
    pub async fn db_purge(pool: &ArangoPool, document_id: &str) -> Result<Value, HandlerError> {
        let (col, key) = parse_node_id(document_id)?;

        // Codebase files own an extended collection set (symbols + four edge
        // collections) beyond the base metadata/chunks/embeddings triple.
        // Cascade to all of them so purge never leaves orphan symbols/edges.
        if col == crate::db::collections::CODEBASE.files {
            return db_purge_codebase_file(pool, document_id, key).await;
        }

        let profile = CollectionProfile::find_by_metadata(col).ok_or_else(|| {
            HandlerError::InvalidParameter {
                name: "document_id".into(),
                reason: format!(
                    "collection '{col}' is not a known metadata collection — \
                     valid metadata collections: {}",
                    CollectionProfile::all()
                        .iter()
                        .map(|(_, p)| p.metadata)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }
        })?;

        let fk = profile.foreign_key;
        let mut lets = vec![
            "LET meta = (FOR d IN @@meta FILTER d._key == @key REMOVE d IN @@meta RETURN 1)"
                .to_string(),
            format!(
                "LET chunks = (FOR d IN @@chunks FILTER d.{fk} == @key REMOVE d IN @@chunks RETURN 1)"
            ),
            format!(
                "LET embs = (FOR d IN @@embs FILTER d.{fk} == @key REMOVE d IN @@embs RETURN 1)"
            ),
        ];
        let mut fields = vec![
            "metadata: LENGTH(meta)".to_string(),
            "chunks: LENGTH(chunks)".to_string(),
            "embeddings: LENGTH(embs)".to_string(),
        ];
        let mut bind = json!({
            "@meta": profile.metadata,
            "@chunks": profile.chunks,
            "@embs": profile.embeddings,
            "key": key,
        });
        let mut counted = vec!["metadata", "chunks", "embeddings"];

        // A document's figures and their vectors go with it (s15), or a purged
        // image stays listed by `db_query` with its caption and OCR text, and
        // `db_figure` answers `missing` for a picture nobody stored any more.
        // Both rows carry the profile's foreign key, as `file_figure_rows`
        // writes them. A database ingested before s15 has neither collection,
        // and AQL naming a missing one fails with 1203, so each joins the
        // same single query only when it exists; one that does not counts 0.
        if let (Some(figures), Some(figure_embeddings)) =
            (profile.figures, profile.figure_embeddings)
        {
            for (field, var, collection) in [
                ("figures", "figs", figures),
                ("figure_embeddings", "fig_embs", figure_embeddings),
            ] {
                counted.push(field);
                if collection_exists(pool, collection).await? {
                    lets.push(format!(
                        "LET {var} = (FOR d IN @@{var} FILTER d.{fk} == @key REMOVE d IN @@{var} RETURN 1)"
                    ));
                    fields.push(format!("{field}: LENGTH({var})"));
                    bind[format!("@{var}")] = json!(collection);
                }
            }
        }

        // One query, so the whole cascade commits or none of it does.
        let aql = format!("{} RETURN {{ {} }}", lets.join(" "), fields.join(", "));
        let result = query::query_single(pool, &aql, Some(&bind), ExecutionTarget::Writer)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("purge AQL failed for '{document_id}'"),
                source: e,
            })?;

        let mut counts = result.unwrap_or_else(|| json!({}));
        for field in &counted {
            if counts.get(*field).is_none() {
                counts[*field] = json!(0);
            }
        }
        let total: u64 = counted
            .iter()
            .map(|field| counts[*field].as_u64().unwrap_or(0))
            .sum();

        Ok(json!({
            "document_id": document_id,
            "deleted": counts,
            "total_deleted": total,
        }))
    }

    /// Cascade-purge a `codebase_files` document.
    ///
    /// Removes the file metadata, its chunks, embeddings, symbols, and every
    /// edge (defines/calls/implements/imports) that references the file or one
    /// of its symbols. The symbol `_id`s used to match symbol-referencing edges
    /// are collected with a `LET` inside the same writer query, so reads and
    /// deletes share one transaction snapshot (no read-then-write race), and
    /// each collection is modified exactly once — like the base purge.
    async fn db_purge_codebase_file(
        pool: &ArangoPool,
        document_id: &str,
        key: &str,
    ) -> Result<Value, HandlerError> {
        use crate::db::collections::CODEBASE;

        // Delete file metadata, chunks, embeddings, symbols, and every edge
        // whose endpoint is the file or one of its symbols. The endpoint id
        // list (`ids`) is built in-query from the symbols snapshot plus the
        // file's own _id, so concurrent inserts can't slip an edge past the
        // filter. Each collection is modified exactly once.
        let aql = "\
            LET ids = APPEND( \
                (FOR s IN @@symbols FILTER s.file_key == @key RETURN s._id), \
                [CONCAT(@files_name, '/', @key)]) \
            LET meta = (FOR d IN @@files FILTER d._key == @key REMOVE d IN @@files RETURN 1) \
            LET chunks = (FOR d IN @@chunks FILTER d.file_key == @key REMOVE d IN @@chunks RETURN 1) \
            LET embs = (FOR d IN @@embs FILTER d.file_key == @key REMOVE d IN @@embs RETURN 1) \
            LET syms = (FOR d IN @@symbols FILTER d.file_key == @key REMOVE d IN @@symbols RETURN 1) \
            LET defs = (FOR e IN @@defines FILTER e._from IN ids OR e._to IN ids REMOVE e IN @@defines RETURN 1) \
            LET calls = (FOR e IN @@calls FILTER e._from IN ids OR e._to IN ids REMOVE e IN @@calls RETURN 1) \
            LET impls = (FOR e IN @@implements FILTER e._from IN ids OR e._to IN ids REMOVE e IN @@implements RETURN 1) \
            LET imps = (FOR e IN @@imports FILTER e._from IN ids OR e._to IN ids REMOVE e IN @@imports RETURN 1) \
            RETURN { metadata: LENGTH(meta), chunks: LENGTH(chunks), embeddings: LENGTH(embs), \
                     symbols: LENGTH(syms), defines_edges: LENGTH(defs), calls_edges: LENGTH(calls), \
                     implements_edges: LENGTH(impls), imports_edges: LENGTH(imps) }";

        let bind = json!({
            "@files": CODEBASE.files,
            "@chunks": CODEBASE.chunks,
            "@embs": CODEBASE.embeddings,
            "@symbols": CODEBASE.symbols,
            "@defines": CODEBASE.defines_edges,
            "@calls": CODEBASE.calls_edges,
            "@implements": CODEBASE.implements_edges,
            "@imports": CODEBASE.imports_edges,
            "files_name": CODEBASE.files,
            "key": key,
        });

        let result = query::query_single(pool, aql, Some(&bind), ExecutionTarget::Writer)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("codebase purge AQL failed for '{document_id}'"),
                source: e,
            })?;

        let counts = result.unwrap_or(json!({
            "metadata": 0, "chunks": 0, "embeddings": 0, "symbols": 0,
            "defines_edges": 0, "calls_edges": 0, "implements_edges": 0, "imports_edges": 0
        }));
        let total: u64 = [
            "metadata",
            "chunks",
            "embeddings",
            "symbols",
            "defines_edges",
            "calls_edges",
            "implements_edges",
            "imports_edges",
        ]
        .iter()
        .map(|k| counts[*k].as_u64().unwrap_or(0))
        .sum();

        Ok(json!({
            "document_id": document_id,
            "deleted": counts,
            "total_deleted": total,
        }))
    }

    /// Create a new collection.
    pub async fn db_create_collection(
        pool: &ArangoPool,
        name: &str,
        collection_type: Option<&str>,
    ) -> Result<Value, HandlerError> {
        let type_code = match collection_type {
            None | Some("document") => None, // ArangoDB defaults to document (2)
            Some("edge") => Some(3u32),
            Some(other) => {
                return Err(HandlerError::InvalidParameter {
                    name: "collection_type".into(),
                    reason: format!(
                        "unknown collection type '{other}' — expected 'document' or 'edge'"
                    ),
                });
            }
        };

        crud::create_collection(pool, name, type_code)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to create collection '{name}'"),
                source: e,
            })
    }

    /// Create a vector index on a collection.
    pub async fn db_create_index(
        pool: &ArangoPool,
        collection: &str,
        dimension: u32,
        metric: &str,
    ) -> Result<Value, HandlerError> {
        let vm = match metric {
            "cosine" => index::VectorMetric::Cosine,
            "l2" | "euclidean" => index::VectorMetric::L2,
            "dotproduct" | "innerProduct" => index::VectorMetric::InnerProduct,
            other => {
                return Err(HandlerError::InvalidParameter {
                    name: "metric".into(),
                    reason: format!(
                        "unknown metric '{other}' — expected 'cosine', 'l2', or 'dotproduct'"
                    ),
                });
            }
        };

        let info = index::create_vector_index(
            pool,
            collection,
            "embedding", // standard field name across all collection profiles
            dimension,
            None, // auto-calculate nLists
            10,   // default nProbe
            vm,
        )
        .await
        .map_err(|e| HandlerError::Query {
            context: format!("failed to create vector index on '{collection}'"),
            source: e,
        })?;

        Ok(json!({
            "id": info.id,
            "collection": collection,
            "type": info.index_type,
            "fields": info.fields,
            "params": info.params,
        }))
    }

    // ── Graph embed handlers ──────────────────────────────────────────

    fn structural_vector<'a>(
        node_id: &str,
        embedding: &'a serde_json::Value,
    ) -> Result<&'a [serde_json::Value], HandlerError> {
        let invalid = |reason: &str| HandlerError::InvalidEmbedding {
            node_id: node_id.to_owned(),
            reason: reason.to_owned(),
        };
        let values = embedding
            .as_array()
            .ok_or_else(|| invalid("not an array"))?;
        if values.is_empty() {
            return Err(invalid("empty (0 dimensions)"));
        }
        if values.iter().any(|value| {
            value
                .as_f64()
                .is_none_or(|number| !number.is_finite() || number.abs() > f32::MAX as f64)
        }) {
            return Err(invalid("components must be finite float32 numbers"));
        }
        Ok(values)
    }

    /// Look up the pre-computed structural embedding for a node.
    pub async fn graph_embed_embed(
        pool: &ArangoPool,
        node_id: &str,
    ) -> Result<serde_json::Value, HandlerError> {
        let (col, key) = parse_node_id(node_id)?;

        let aql = "FOR d IN @@col FILTER d._key == @key \
                    RETURN { _id: d._id, structural_embedding: d.structural_embedding, \
                    title: d.title, name: d.name }";

        let node = query::query_single(
            pool,
            aql,
            Some(&json!({ "@col": col, "key": key })),
            ExecutionTarget::Reader,
        )
        .await
        .map_err(|e| HandlerError::Query {
            context: "failed to query node".into(),
            source: e,
        })?
        .ok_or_else(|| HandlerError::NodeNotFound(node_id.to_string()))?;

        let embedding = node
            .get("structural_embedding")
            .filter(|v| !v.is_null())
            .ok_or_else(|| HandlerError::NoEmbedding {
                node_id: node_id.to_string(),
            })?;

        let embed_dim = structural_vector(node_id, embedding)?.len();

        let label = node
            .get("title")
            .and_then(|v| v.as_str())
            .or_else(|| node.get("name").and_then(|v| v.as_str()))
            .unwrap_or(key);

        Ok(json!({
            "node_id": node_id,
            "label": label,
            "embedding_dim": embed_dim,
            "embedding": embedding,
        }))
    }

    /// Find k-nearest structural neighbors by dot-product similarity.
    pub async fn graph_embed_neighbors(
        pool: &ArangoPool,
        node_id: &str,
        limit: u32,
    ) -> Result<serde_json::Value, HandlerError> {
        let (col, key) = parse_node_id(node_id)?;
        crate::embedding_profile::admission::require_legacy(pool, "structural similarity search")
            .await
            .map_err(|e| HandlerError::ServiceError(e.to_string()))?;

        // Fetch target embedding.
        let emb_aql = "FOR d IN @@col FILTER d._key == @key RETURN d.structural_embedding";

        let emb_value = query::query_single(
            pool,
            emb_aql,
            Some(&json!({ "@col": col, "key": key })),
            ExecutionTarget::Reader,
        )
        .await
        .map_err(|e| HandlerError::Query {
            context: "failed to query node embedding".into(),
            source: e,
        })?
        .ok_or_else(|| HandlerError::NodeNotFound(node_id.to_string()))?;

        if emb_value.is_null() {
            return Err(HandlerError::NoEmbedding {
                node_id: node_id.to_string(),
            });
        }

        let embed_dim = structural_vector(node_id, &emb_value)?.len();

        // Discover document collections.
        let collections: Vec<CollectionInfo> = list_collections(pool, true)
            .await
            .map_err(|e| HandlerError::Query {
                context: "failed to list collections".into(),
                source: e,
            })?
            .into_iter()
            .filter(|c| c.collection_type == CollectionInfo::DOCUMENT_TYPE)
            .collect();

        // Search each collection — fail fast on first error.
        let mut all_neighbors: Vec<serde_json::Value> = Vec::new();

        let search_aql = "LET te = @target_emb \
             FOR d IN @@col \
               LET candidate = IS_ARRAY(d.structural_embedding) ? d.structural_embedding : [] \
               FILTER LENGTH(candidate) == @dim \
               FILTER d._id != @target_id \
               LET valid_values = (FOR v IN candidate FILTER IS_NUMBER(v) AND ABS(v) <= @max_value RETURN 1) \
               FILTER LENGTH(valid_values) == @dim \
               LET sim = SUM(FOR i IN 0..@dim_minus_1 RETURN te[i] * candidate[i]) \
               SORT sim DESC \
               LIMIT @k \
               RETURN { \
                 id: d._id, \
                 label: NOT_NULL(d.title, d.name, d._key), \
                 collection: @col_name, \
                 similarity: sim \
               }";

        for col_info in &collections {
            let bind_vars = json!({
                "@col": col_info.name,
                "col_name": col_info.name,
                "target_emb": emb_value,
                "max_value": f32::MAX as f64,
                "dim": embed_dim,
                "dim_minus_1": embed_dim - 1,
                "target_id": node_id,
                "k": limit,
            });

            let result = query::query(
                pool,
                search_aql,
                Some(&bind_vars),
                None,
                false,
                ExecutionTarget::Reader,
            )
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("neighbor search failed on collection '{}'", col_info.name,),
                source: e,
            })?;

            all_neighbors.extend(result.results);
        }

        // Sort globally and take top-k.
        all_neighbors.sort_by(|a, b| {
            let sa = a.get("similarity").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let sb = b.get("similarity").and_then(|v| v.as_f64()).unwrap_or(0.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        all_neighbors.truncate(limit as usize);

        // Round similarity for presentation after global ordering is final.
        for neighbor in &mut all_neighbors {
            if let Some(sim) = neighbor.get("similarity").and_then(|v| v.as_f64()) {
                neighbor["similarity"] = json!((sim * 10000.0).round() / 10000.0);
            }
        }

        Ok(json!({
            "query_node": node_id,
            "k": limit,
            "neighbors": all_neighbors,
        }))
    }

    /// Strip string literals and comments from AQL so keyword detection
    /// doesn't trigger on values like `"INSERT TITLE HERE"`.
    ///
    /// Handles single-quoted, double-quoted, and backtick-quoted strings
    /// (with backslash escapes), plus `//` line comments and `/* */` block
    /// comments.  Replaced regions become spaces to preserve token boundaries.
    fn strip_aql_strings_and_comments(aql: &str) -> String {
        let mut out = String::with_capacity(aql.len());
        let bytes = aql.as_bytes();
        let len = bytes.len();
        let mut i = 0;

        while i < len {
            let b = bytes[i];

            // Line comment: // ... \n
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
                while i < len && bytes[i] != b'\n' {
                    out.push(' ');
                    i += 1;
                }
                continue;
            }

            // Block comment: /* ... */
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                out.push(' ');
                out.push(' ');
                i += 2;
                while i < len {
                    if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                        out.push(' ');
                        out.push(' ');
                        i += 2;
                        break;
                    }
                    out.push(' ');
                    i += 1;
                }
                continue;
            }

            // String literal: '...', "...", `...` (with backslash escapes)
            if b == b'\'' || b == b'"' || b == b'`' {
                let quote = b;
                out.push(' '); // replace opening quote
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' && i + 1 < len {
                        // Escaped character — skip both bytes.
                        out.push(' ');
                        out.push(' ');
                        i += 2;
                    } else if bytes[i] == quote {
                        out.push(' '); // replace closing quote
                        i += 1;
                        break;
                    } else {
                        out.push(' ');
                        i += 1;
                    }
                }
                continue;
            }

            // Non-ASCII bytes become one space each rather than one `char`
            // each. `b as char` would widen a byte >= 0x80 into a multi-byte
            // UTF-8 sequence, so the output's byte offsets would no longer line
            // up with the input's and slicing the result could land mid-char.
            // AQL keywords are ASCII, and a non-ASCII identifier has to be
            // backtick-quoted, which is already blanked above.
            out.push(if b.is_ascii() { b as char } else { ' ' });
            i += 1;
        }

        out
    }

    /// Does `aql` contain a data-modification keyword as a real token?
    ///
    /// Returns the offending keyword, or `None` for a read-only query.
    ///
    /// The predecessor split on whitespace and compared whole words, which is
    /// not AQL tokenization and let two valid mutating forms through. Confirmed
    /// against a live server via `POST /_api/explain`, which plans without
    /// executing: `FOR d IN c REMOVE(d) IN c` yields a RemoveNode and
    /// `INSERT{"a":1} INTO c` yields an InsertNode. Neither token is
    /// whitespace-delimited, so neither was ever seen.
    ///
    /// This scans identifier tokens instead, which is what AQL's own lexer
    /// splits on. `REMOVE(d)` yields `REMOVE`. Two forms are deliberately NOT
    /// keywords and are skipped by their sigil:
    ///
    /// - `d.remove` is attribute access. AQL keywords are reserved, so a bare
    ///   `remove` after `.` can only be a field name.
    /// - `@remove` is a bind parameter name, resolved before planning.
    ///
    /// A collection actually named `remove` must be backtick-quoted in AQL, and
    /// [`strip_aql_strings_and_comments`] has already blanked backtick spans.
    ///
    /// The engine-authoritative check is `_api/explain` plus a scan for
    /// modification nodes, which costs a round trip. It is not used here because
    /// the guard must reject before any server contact, and because the tests
    /// covering it run with no database. The successor backend does not need
    /// either approach: `BEGIN TRANSACTION READ ONLY` makes the defect class
    /// unrepresentable.
    fn mutating_aql_keyword(aql: &str) -> Option<&'static str> {
        const MUTATING: [&str; 5] = ["INSERT", "UPDATE", "REPLACE", "REMOVE", "UPSERT"];

        let stripped = strip_aql_strings_and_comments(aql);
        let bytes = stripped.as_bytes();
        let mut i = 0;

        while i < bytes.len() {
            let b = bytes[i];
            if !(b.is_ascii_alphabetic() || b == b'_') {
                i += 1;
                continue;
            }

            // A token preceded by '.' or '@' is a field name or a bind
            // parameter, never a keyword.
            let sigil = i
                .checked_sub(1)
                .map(|p| bytes[p] == b'.' || bytes[p] == b'@')
                .unwrap_or(false);

            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }

            if sigil {
                continue;
            }

            let token = &stripped[start..i];
            if let Some(kw) = MUTATING.iter().find(|kw| token.eq_ignore_ascii_case(kw)) {
                return Some(kw);
            }
        }

        None
    }

    /// Parse and validate a `collection/key` node ID.
    pub(super) fn parse_node_id(node_id: &str) -> Result<(&str, &str), HandlerError> {
        let (col, key) = node_id
            .split_once('/')
            .ok_or_else(|| HandlerError::InvalidNodeId {
                node_id: node_id.to_string(),
                reason: "must be in 'collection/key' format".into(),
            })?;

        if col.is_empty() {
            return Err(HandlerError::InvalidNodeId {
                node_id: node_id.to_string(),
                reason: "empty collection name".into(),
            });
        }
        if key.is_empty() {
            return Err(HandlerError::InvalidNodeId {
                node_id: node_id.to_string(),
                reason: "empty key".into(),
            });
        }
        if key.contains('/') {
            return Err(HandlerError::InvalidNodeId {
                node_id: node_id.to_string(),
                reason: "key must not contain '/'".into(),
            });
        }

        Ok((col, key))
    }

    // ── Graph handlers ─────────────────────────────────────────────

    /// Validate a graph name — must be non-empty and contain only
    /// alphanumeric, underscore, or hyphen characters (ArangoDB identifier rules).
    fn validate_graph_name(name: &str) -> Result<(), HandlerError> {
        if name.is_empty() {
            return Err(HandlerError::InvalidParameter {
                name: "name".into(),
                reason: "graph name must not be empty".into(),
            });
        }
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(HandlerError::InvalidParameter {
                name: "name".into(),
                reason: format!(
                    "graph name '{name}' contains invalid characters — \
                     only alphanumeric, underscore, and hyphen are allowed"
                ),
            });
        }
        Ok(())
    }

    /// Map lowercase direction to AQL keyword.
    pub(crate) fn validate_direction(direction: &str) -> Result<&'static str, HandlerError> {
        match direction {
            "outbound" => Ok("OUTBOUND"),
            "inbound" => Ok("INBOUND"),
            "any" => Ok("ANY"),
            other => Err(HandlerError::InvalidParameter {
                name: "direction".into(),
                reason: format!("must be 'outbound', 'inbound', or 'any', got '{other}'"),
            }),
        }
    }

    /// Resolve which named graph a traversal runs against.
    ///
    /// ArangoDB has no default graph, so the previous `unwrap_or("default")`
    /// aimed every graph-less traversal at a graph named `default` that no
    /// database here has. ArangoDB answered "graph not found", the caller saw a
    /// failed traversal, and one session read that as proof the graph held no
    /// edges and reported a corpus of 1,635 edges as having none. A wrong
    /// default is worse than a required argument, because it fails as an absence
    /// rather than as an error.
    ///
    /// So it is resolved instead of guessed: one graph needs no argument, and
    /// more than one makes the error name the choices, which is the answer the
    /// caller needed anyway.
    async fn resolve_graph(pool: &ArangoPool, graph: Option<&str>) -> Result<String, HandlerError> {
        if let Some(name) = graph {
            return Ok(name.to_string());
        }
        let listed = db_graph_list(pool).await?;
        let names: Vec<String> = listed
            .get("graphs")
            .and_then(|g| g.as_array())
            .map(|graphs| {
                graphs
                    .iter()
                    .filter_map(|g| g.get("name").and_then(|n| n.as_str()))
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();

        match names.as_slice() {
            [] => Err(HandlerError::InvalidParameter {
                name: "graph".into(),
                reason: "this database has no named graph, so there is nothing to \
                         traverse. Seed one with db.schema.init, or check the \
                         database name."
                    .into(),
            }),
            [only] => {
                tracing::debug!(graph = %only, "graph omitted, resolved the only one");
                Ok(only.clone())
            }
            many => Err(HandlerError::InvalidParameter {
                name: "graph".into(),
                reason: format!(
                    "this database has {} named graphs ({}), so the traversal has to \
                     name one. Pass it as `graph`; db.graph.list reports each graph's \
                     edge definitions.",
                    many.len(),
                    many.join(", ")
                ),
            }),
        }
    }

    /// Maximum traversal depth to prevent runaway queries.
    const MAX_TRAVERSAL_DEPTH: u32 = 20;

    /// Graph traversal from a starting vertex.
    #[allow(clippy::too_many_arguments)]
    pub async fn db_graph_traverse(
        pool: &ArangoPool,
        start: &str,
        direction: &str,
        min_depth: u32,
        max_depth: u32,
        limit: u32,
        graph: Option<&str>,
        fields: Option<&[String]>,
    ) -> Result<Value, HandlerError> {
        // Validate start vertex format.
        parse_node_id(start)?;
        let dir_kw = validate_direction(direction)?;

        if min_depth > MAX_TRAVERSAL_DEPTH {
            return Err(HandlerError::InvalidParameter {
                name: "min_depth".into(),
                reason: format!("min_depth ({min_depth}) exceeds maximum ({MAX_TRAVERSAL_DEPTH})"),
            });
        }
        let max_depth = max_depth.min(MAX_TRAVERSAL_DEPTH);

        if max_depth < min_depth {
            return Err(HandlerError::InvalidParameter {
                name: "max_depth".into(),
                reason: format!("max_depth ({max_depth}) must be >= min_depth ({min_depth})"),
            });
        }

        let graph_name = resolve_graph(pool, graph).await?;

        // Direction is interpolated as a keyword — AQL doesn't support it as
        // a bind variable.  Safe because validate_direction returns only one
        // of three compile-time strings.
        let aql = format!(
            "FOR v, e IN @min_depth..@max_depth {dir_kw} @start GRAPH @graph \
             LIMIT @limit \
             RETURN {{vertex: (@keep == null ? UNSET(v, @drop) : KEEP(v, @keep)), edge: e}}"
        );

        let bind = json!({
            "min_depth": min_depth,
            "max_depth": max_depth,
            "start": start,
            "graph": graph_name,
            "limit": limit,
            "keep": fields, "drop": BULK_FIELDS,
        });

        let result = query::query(
            pool,
            &aql,
            Some(&bind),
            None,
            false,
            ExecutionTarget::Reader,
        )
        .await
        .map_err(|e| HandlerError::Query {
            context: format!("graph traverse from '{start}'"),
            source: e,
        })?;

        Ok(json!({
            "results": result.results,
            "start": start,
            "graph": graph_name,
            "direction": direction,
        }))
    }

    /// Find shortest path between two vertices.
    pub async fn db_graph_shortest_path(
        pool: &ArangoPool,
        source: &str,
        target: &str,
        direction: &str,
        graph: Option<&str>,
        fields: Option<&[String]>,
    ) -> Result<Value, HandlerError> {
        parse_node_id(source)?;
        parse_node_id(target)?;
        let dir_kw = validate_direction(direction)?;
        let graph_name = resolve_graph(pool, graph).await?;

        let aql = format!(
            "FOR v, e IN {dir_kw} SHORTEST_PATH @from_v TO @to_v GRAPH @graph \
             RETURN {{vertex: (@keep == null ? UNSET(v, @drop) : KEEP(v, @keep)), edge: e}}"
        );

        let bind = json!({
            "from_v": source,
            "to_v": target,
            "graph": graph_name,
            "keep": fields, "drop": BULK_FIELDS,
        });

        let result = query::query(
            pool,
            &aql,
            Some(&bind),
            None,
            false,
            ExecutionTarget::Reader,
        )
        .await
        .map_err(|e| HandlerError::Query {
            context: format!("shortest path from '{source}' to '{target}'"),
            source: e,
        })?;

        Ok(json!({
            "results": result.results,
            "from": source,
            "to": target,
            "graph": graph_name,
            "direction": direction,
        }))
    }

    /// Find neighbors of a vertex (depth-1 traversal).
    pub async fn db_graph_neighbors(
        pool: &ArangoPool,
        vertex: &str,
        direction: &str,
        limit: u32,
        graph: Option<&str>,
        fields: Option<&[String]>,
    ) -> Result<Value, HandlerError> {
        let traverse_result =
            db_graph_traverse(pool, vertex, direction, 1, 1, limit, graph, fields).await?;

        Ok(json!({
            "results": traverse_result["results"],
            "vertex": vertex,
            "direction": direction,
        }))
    }

    /// List all named graphs via the Gharial API.
    pub async fn db_graph_list(pool: &ArangoPool) -> Result<Value, HandlerError> {
        let resp = pool
            .reader()
            .get("gharial")
            .await
            .map_err(|e| HandlerError::Query {
                context: "list graphs via Gharial API".into(),
                source: e,
            })?;

        let invalid = |reason: String| HandlerError::Query {
            context: "invalid graph-list response".into(),
            source: crate::db::ArangoError::Request(reason),
        };
        let graphs = resp
            .get("graphs")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("graphs must be an array".into()))?;
        let mut mapped = Vec::with_capacity(graphs.len());
        for (index, graph) in graphs.iter().enumerate() {
            let name = graph
                .get("_key")
                .or_else(|| graph.get("name"))
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| invalid(format!("graphs[{index}] requires a nonempty name")))?;
            let definitions = graph
                .get("edgeDefinitions")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    invalid(format!("graphs[{index}].edgeDefinitions must be an array"))
                })?;
            for (edge_index, definition) in definitions.iter().enumerate() {
                let collection_valid = definition
                    .get("collection")
                    .and_then(Value::as_str)
                    .is_some_and(|name| !name.is_empty());
                let endpoints_valid = ["from", "to"].iter().all(|field| {
                    definition
                        .get(*field)
                        .and_then(Value::as_array)
                        .is_some_and(|names| {
                            names
                                .iter()
                                .all(|name| name.as_str().is_some_and(|s| !s.is_empty()))
                        })
                });
                if !collection_valid || !endpoints_valid {
                    return Err(invalid(format!(
                        "graphs[{index}].edgeDefinitions[{edge_index}] requires a collection and from/to string arrays"
                    )));
                }
            }
            mapped.push(json!({"name": name, "edge_definitions": definitions}));
        }

        Ok(json!({ "graphs": mapped }))
    }

    /// Create a named graph via the Gharial API.
    pub async fn db_graph_create(
        pool: &ArangoPool,
        name: &str,
        edge_definitions: Option<&Value>,
    ) -> Result<Value, HandlerError> {
        validate_graph_name(name)?;

        let body = if let Some(defs) = edge_definitions {
            if !defs.is_array() {
                return Err(HandlerError::InvalidParameter {
                    name: "edge_definitions".into(),
                    reason: "must be a JSON array of edge definition objects".into(),
                });
            }
            json!({
                "name": name,
                "edgeDefinitions": defs,
            })
        } else {
            // Look up graph definition from the runtime schema.
            let schema = crate::graph::runtime_schema::RuntimeSchema::load(pool)
                .await
                .map_err(|e| HandlerError::Query {
                    context: "load runtime schema for graph creation".into(),
                    source: crate::db::ArangoError::Request(e.to_string()),
                })?;

            match schema.to_gharial_payload(name) {
                Some(payload) => payload,
                None => {
                    let known: Vec<&str> = schema
                        .named_graphs
                        .iter()
                        .map(|g| g.name.as_str())
                        .collect();
                    return Err(HandlerError::InvalidParameter {
                        name: "name".into(),
                        reason: format!(
                            "unknown graph '{name}' and no --edge-definitions provided — \
                             known graphs: {}",
                            known.join(", ")
                        ),
                    });
                }
            }
        };

        let edge_defs = body.get("edgeDefinitions").cloned().unwrap_or(json!([]));

        pool.writer()
            .post("gharial", &body)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("create graph '{name}'"),
                source: e,
            })?;

        Ok(json!({
            "graph": name,
            "created": true,
            "edge_definitions": edge_defs,
        }))
    }

    /// Keep authored data in graph-specific collections. The document and code
    /// vertices are linked by ID, so their ingest pipelines keep ownership of
    /// their own rows and never replace authored vertices or edges.
    pub(crate) fn kg_names(graph: &str) -> Result<(String, String), HandlerError> {
        let valid = !graph.is_empty()
            && graph.len() <= 48
            && graph.starts_with(|c: char| c.is_ascii_alphabetic())
            && graph
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if !valid {
            return Err(HandlerError::InvalidParameter {
                name: "graph".into(),
                reason: "use 1–48 ASCII letters, digits, or underscores, starting with a letter"
                    .into(),
            });
        }
        Ok((format!("{graph}_nodes"), format!("{graph}_edges")))
    }

    /// Validate stable authored vertex and edge keys before writing them.
    fn kg_key(key: &str) -> Result<(), HandlerError> {
        if key.is_empty()
            || key.len() > 128
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(HandlerError::InvalidParameter {
                name: "key".into(),
                reason: "use 1–128 ASCII letters, digits, underscores, or hyphens".into(),
            });
        }
        Ok(())
    }

    /// An edge of an authored graph ends at that graph's nodes, a document or a
    /// code file. Shape only: whether the row exists is the caller's question.
    /// `kg_add_edge` and a workspace draft share it, so the two cannot come to
    /// differ on what a graph links (g8).
    pub(crate) fn kg_endpoint(
        graph: &str,
        nodes: &str,
        field: &str,
        id: &str,
    ) -> Result<(), HandlerError> {
        let (collection, key) =
            id.split_once('/')
                .ok_or_else(|| HandlerError::InvalidParameter {
                    name: field.into(),
                    reason: "expected collection/key".into(),
                })?;
        if ![nodes, "documents", "codebase_files"].contains(&collection) {
            return Err(HandlerError::InvalidParameter {
                name: field.into(),
                reason: format!("collection '{collection}' is not in graph '{graph}'"),
            });
        }
        if key.is_empty()
            || key.len() > 254
            || key.bytes().any(|b| b == b'/' || b.is_ascii_control())
        {
            return Err(HandlerError::InvalidParameter {
                name: field.into(),
                reason: "endpoint key must be nonempty, at most 254 bytes, without '/' or control characters".into(),
            });
        }
        Ok(())
    }

    /// Accept user properties while reserving database and ownership fields.
    fn kg_data(data: &Value) -> Result<serde_json::Map<String, Value>, HandlerError> {
        let obj = data
            .as_object()
            .ok_or_else(|| HandlerError::InvalidParameter {
                name: "data".into(),
                reason: "must be a JSON object".into(),
            })?;
        if let Some(name) = ["_key", "_id", "_rev", "_from", "_to", "_hades"]
            .into_iter()
            .find(|name| obj.contains_key(*name))
        {
            return Err(HandlerError::InvalidParameter {
                name: "data".into(),
                reason: format!("'{name}' is reserved; use the tool's explicit fields"),
            });
        }
        Ok(obj.clone())
    }

    /// One row of an authored graph's node collection. `data` may hold no
    /// reserved field. `kg_add_node` and a workspace commit share it, so the two
    /// cannot come to write different rows (g8). `stamp` says which wrote it.
    pub(crate) fn kg_node_row(
        key: &str,
        data: &Value,
        stamp: Value,
    ) -> Result<Value, HandlerError> {
        kg_key(key)?;
        let mut row = kg_data(data)?;
        row.insert("_key".into(), json!(key));
        row.insert("_hades".into(), stamp);
        Ok(Value::Object(row))
    }

    /// One row of its edge collection. The caller has checked that both ends
    /// exist.
    pub(crate) fn kg_edge_row(
        key: &str,
        from: &str,
        to: &str,
        data: &Value,
        stamp: Value,
    ) -> Result<Value, HandlerError> {
        let mut row = kg_node_row(key, data, stamp)?;
        row["_from"] = json!(from);
        row["_to"] = json!(to);
        Ok(row)
    }

    /// Require the named graph to have the exact authored edge definition.
    /// This prevents writes into a similarly named collection from silently
    /// missing graph traversal or crossing a different ontology.
    pub(crate) async fn kg_layout(
        pool: &ArangoPool,
        graph: &str,
    ) -> Result<(String, String), HandlerError> {
        let (nodes, edges) = kg_names(graph)?;
        let graphs = db_graph_list(pool).await?;
        let expected = [nodes.as_str(), "documents", "codebase_files"];
        let same_endpoints = |value: &Value| {
            value.as_array().is_some_and(|names| {
                names.len() == expected.len()
                    && expected
                        .iter()
                        .all(|name| names.iter().any(|candidate| candidate == name))
            })
        };
        let valid = graphs["graphs"].as_array().is_some_and(|all| {
            all.iter().any(|g| {
                g["name"] == graph
                    && g["edge_definitions"].as_array().is_some_and(|defs| {
                        defs.len() == 1
                            && defs[0]["collection"] == edges
                            && same_endpoints(&defs[0]["from"])
                            && same_endpoints(&defs[0]["to"])
                    })
            })
        });
        if !valid {
            return Err(HandlerError::InvalidParameter {
                name: "graph".into(),
                reason: format!("'{graph}' is not an authored KG created by kg.create"),
            });
        }
        Ok((nodes, edges))
    }

    /// Create the authored graph and its collections without claiming ingest rows.
    pub async fn kg_create(pool: &ArangoPool, graph: &str) -> Result<Value, HandlerError> {
        let (nodes, edges) = kg_names(graph)?;
        let graphs = db_graph_list(pool).await?;
        if graphs["graphs"]
            .as_array()
            .is_some_and(|all| all.iter().any(|g| g["name"] == graph))
        {
            return Err(HandlerError::Conflict(format!(
                "graph '{graph}' already exists; use graph_list to inspect it"
            )));
        }
        let collections =
            list_collections(pool, false)
                .await
                .map_err(|source| HandlerError::Query {
                    context: "list collections before KG creation".into(),
                    source,
                })?;
        let required = [
            (nodes.as_str(), 2),
            ("documents", 2),
            ("codebase_files", 2),
            (edges.as_str(), 3),
        ];
        for (name, kind) in required {
            if let Some(existing) = collections.iter().find(|c| c.name == name)
                && existing.collection_type != kind
            {
                return Err(HandlerError::Conflict(format!(
                    "collection '{name}' has type {}, expected {kind}",
                    existing.collection_type
                )));
            }
        }
        for name in [&nodes, &edges] {
            if collections.iter().any(|c| c.name == *name) {
                let count =
                    count_collection(pool, name)
                        .await
                        .map_err(|source| HandlerError::Query {
                            context: format!("count existing KG collection '{name}'"),
                            source,
                        })?;
                if count > 0 {
                    return Err(HandlerError::Conflict(format!(
                        "authored collection '{name}' already contains {count} row(s)"
                    )));
                }
            }
        }
        for (name, kind) in required {
            if collections.iter().any(|c| c.name == name) {
                continue;
            }
            crud::create_collection(pool, name, Some(kind))
                .await
                .map_err(|source| match source {
                    crate::db::ArangoError::Api {
                        error_num: 1207, ..
                    } => HandlerError::Conflict(format!(
                        "collection '{name}' was created concurrently; retry kg.create"
                    )),
                    source => HandlerError::Query {
                        context: format!("create KG collection '{name}'"),
                        source,
                    },
                })?;
        }
        let endpoints = json!([nodes, "documents", "codebase_files"]);
        db_graph_create(
            pool,
            graph,
            Some(&json!([{"collection": edges, "from": endpoints, "to": endpoints}])),
        )
        .await
        .map_err(|error| match error {
            // The call that comes second is told "graph already exists" (1925),
            // a primary-key collision in _graphs (1210) or, on ArangoDB 3.12, a
            // write-write conflict there (1200). The reading desk meets the same
            // three. The first `create` of a workspace passes a conflict over, so
            // one left out here would fail that `create` (g8).
            HandlerError::Query {
                source:
                    crate::db::ArangoError::Api {
                        error_num: 1925 | 1210 | 1200,
                        ..
                    },
                ..
            } => HandlerError::Conflict(format!(
                "graph '{graph}' was created concurrently; use graph_list to inspect it"
            )),
            other => other,
        })?;
        Ok(json!({"graph": graph, "nodes": nodes, "edges": edges,
                  "linkable_collections": ["documents", "codebase_files"]}))
    }

    /// Insert a keyed node into an authored graph's vertex collection.
    pub async fn kg_add_node(
        pool: &ArangoPool,
        params: &KgAddNodeParams,
    ) -> Result<Value, HandlerError> {
        // The row checks the key too. Asked here first, a bad key is refused
        // before the graph is looked for, as it always was.
        kg_key(&params.key)?;
        let (nodes, _) = kg_layout(pool, &params.graph).await?;
        let row = kg_node_row(&params.key, &params.data, json!({"basis": "authored"}))?;
        db_insert(pool, &nodes, &row).await
    }

    /// Insert a keyed edge after confirming both graph endpoints exist.
    pub async fn kg_add_edge(
        pool: &ArangoPool,
        params: &KgAddEdgeParams,
    ) -> Result<Value, HandlerError> {
        kg_key(&params.key)?;
        let (nodes, edges) = kg_layout(pool, &params.graph).await?;
        for (field, id) in [("from", &params.from), ("to", &params.to)] {
            kg_endpoint(&params.graph, &nodes, field, id)?;
            let exists = query::query_single(
                pool,
                "RETURN DOCUMENT(@id) != null",
                Some(&json!({"id": id})),
                ExecutionTarget::Reader,
            )
            .await
            .map_err(|source| HandlerError::Query {
                context: format!("check edge {field} endpoint"),
                source,
            })?;
            if exists != Some(json!(true)) {
                return Err(HandlerError::NodeNotFound(id.clone()));
            }
        }
        let row = kg_edge_row(
            &params.key,
            &params.from,
            &params.to,
            &params.data,
            json!({"basis": "authored"}),
        )?;
        db_insert(pool, &edges, &row).await
    }

    /// Drop a named graph via the Gharial API.
    pub async fn db_graph_drop(
        pool: &ArangoPool,
        name: &str,
        drop_collections: bool,
    ) -> Result<Value, HandlerError> {
        validate_graph_name(name)?;
        let path = format!("gharial/{name}?dropCollections={drop_collections}");

        pool.writer()
            .delete(&path)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("drop graph '{name}'"),
                source: e,
            })?;

        Ok(json!({
            "graph": name,
            "dropped": true,
            "collections_dropped": drop_collections,
        }))
    }

    // ── Graph materialization ─────────────────────────────────────

    /// Materialize edges from implicit cross-reference fields.
    ///
    /// Loads edge definitions from the database's `hades_schema` collection,
    /// then scans source collections for non-null reference fields and
    /// creates explicit edge documents.
    pub async fn graph_materialize(
        pool: &ArangoPool,
        edge_filter: Option<&str>,
        dry_run: bool,
        register: bool,
    ) -> Result<Value, HandlerError> {
        use crate::db::crud;
        use crate::graph::runtime_schema::RuntimeSchema;
        use std::collections::HashSet;

        // 1. Load schema from hades_schema.
        let schema = RuntimeSchema::load(pool)
            .await
            .map_err(|e| HandlerError::Query {
                context: "load runtime schema for materialization".into(),
                source: crate::db::ArangoError::Request(e.to_string()),
            })?;

        // 2. Fetch existing collections once.
        let existing: HashSet<String> = crud::list_collections(pool, true)
            .await
            .map_err(|e| HandlerError::Query {
                context: "list collections for materialization".into(),
                source: e,
            })?
            .into_iter()
            .map(|c| c.name)
            .collect();

        // Validate --edge filter matches a known definition.
        if let Some(filter) = edge_filter
            && !schema.edge_definitions.iter().any(|e| e.name == filter)
        {
            let known: Vec<&str> = schema
                .edge_definitions
                .iter()
                .map(|e| e.name.as_str())
                .collect();
            return Err(HandlerError::InvalidParameter {
                name: "edge".into(),
                reason: format!(
                    "unknown edge definition '{filter}' — known: {}",
                    known.join(", ")
                ),
            });
        }

        let mut definitions_output = json!({});
        let mut totals = MaterializeStats::default();
        let start = std::time::Instant::now();

        // 3. Process each edge definition from the runtime schema.
        for edef in &schema.edge_definitions {
            // Apply --edge filter.
            if let Some(filter) = edge_filter
                && edef.name != filter
            {
                continue;
            }

            let def_key = format!(
                "{}:{}",
                edef.name,
                edef.source_field.as_deref().unwrap_or("(none)")
            );
            tracing::info!(definition = %def_key, "materializing");

            let mut stats = MaterializeStats::default();

            // Determine strategy from schema metadata.
            let edges = match edef.materialize_strategy.as_str() {
                "standard" => materialize_standard(pool, edef, &existing, &mut stats).await,
                "lineage" => materialize_lineage(pool, edef, &existing, &mut stats).await,
                "cross_paper" => materialize_cross_paper(pool, edef, &existing, &mut stats).await,
                other => {
                    stats.errors.push(format!(
                        "{}: unknown materialize_strategy '{other}'",
                        edef.name
                    ));
                    Vec::new()
                }
            };

            // Insert or count.
            if !dry_run && !edges.is_empty() {
                // Ensure edge collection exists.
                if !existing.contains(&edef.name)
                    && let Err(e) = crud::create_collection(pool, &edef.name, Some(3)).await
                {
                    // 1207 = duplicate name (created concurrently) — not an error.
                    let is_dup = matches!(
                        &e,
                        crate::db::ArangoError::Api {
                            error_num: 1207,
                            ..
                        }
                    );
                    if !is_dup {
                        stats
                            .errors
                            .push(format!("create collection {}: {e}", edef.name));
                    }
                }

                // Bulk upsert in chunks.
                for chunk in edges.chunks(5000) {
                    match crud::upsert_documents(pool, &edef.name, chunk).await {
                        Ok(result) => {
                            stats.edges_created += result.created + result.updated;
                            if result.errors > 0 {
                                stats.errors.push(format!(
                                    "import {}: {} of {} documents failed",
                                    edef.name,
                                    result.errors,
                                    chunk.len()
                                ));
                            }
                        }
                        Err(e) => {
                            stats.errors.push(format!("import {}: {e}", edef.name));
                        }
                    }
                }
            } else {
                stats.edges_created = edges.len() as u64;
            }

            definitions_output[&def_key] = json!({
                "edges_created": stats.edges_created,
                "edges_skipped": stats.edges_skipped,
                "collections_scanned": stats.collections_scanned,
                "collections_missing": stats.collections_missing,
                "errors": stats.errors,
            });

            totals.edges_created += stats.edges_created;
            totals.edges_skipped += stats.edges_skipped;
            totals.collections_scanned += stats.collections_scanned;
            totals.collections_missing += stats.collections_missing;
            totals.errors.extend(stats.errors);
        }

        // 4. Register named graphs if requested.
        // When --edge is set, only register graphs containing that edge definition.
        let mut graphs_registered = Vec::new();
        if register && !dry_run {
            for ng in &schema.named_graphs {
                if let Some(filter) = edge_filter
                    && !ng.edge_definitions.iter().any(|e| e == filter)
                {
                    continue;
                }
                if let Some(payload) = schema.to_gharial_payload(&ng.name) {
                    match pool.writer().post("gharial", &payload).await {
                        Ok(_) => graphs_registered.push(ng.name.clone()),
                        Err(e) => {
                            // 1925 = graph already exists.
                            let is_exists = matches!(
                                &e,
                                crate::db::ArangoError::Api {
                                    error_num: 1925,
                                    ..
                                }
                            );
                            if is_exists {
                                graphs_registered.push(ng.name.clone());
                            } else {
                                totals.errors.push(format!("create graph {}: {e}", ng.name));
                            }
                        }
                    }
                }
            }
        }

        let duration_ms = start.elapsed().as_millis() as u64;

        let failed = !totals.errors.is_empty();
        let report = json!({
            "definitions": definitions_output,
            "totals": {
                "edges_created": totals.edges_created,
                "edges_skipped": totals.edges_skipped,
                "collections_scanned": totals.collections_scanned,
                "collections_missing": totals.collections_missing,
                "errors": totals.errors,
                "duration_ms": duration_ms,
            },
            "dry_run": dry_run,
            "schema_source": if schema.from_database { "hades_schema" } else { "nl_statics_fallback" },
            "named_graphs_registered": graphs_registered,
        });
        if failed {
            Err(HandlerError::MaterializationFailed { report })
        } else {
            Ok(report)
        }
    }

    /// Stats accumulated during materialization of one edge definition.
    #[derive(Default)]
    struct MaterializeStats {
        edges_created: u64,
        edges_skipped: u64,
        collections_scanned: u64,
        collections_missing: u64,
        errors: Vec<String>,
    }

    /// Resolve a reference string to a valid `collection/key` document handle.
    /// Returns `None` for empty strings, bare keys, or malformed handles
    /// (empty collection, empty key, multiple slashes).
    fn resolve_ref(val: &Value) -> Option<&str> {
        let s = val.as_str()?;
        let (col, key) = s.split_once('/')?;
        if col.is_empty() || key.is_empty() || key.contains('/') {
            return None;
        }
        Some(s)
    }

    /// Build an edge `_key` from `_from` and `_to` IDs.
    fn edge_key(from_id: &str, to_id: &str) -> String {
        format!("{}__{}", from_id.replace('/', "_"), to_id.replace('/', "_"),)
    }

    /// Strategy A: Standard references (single or array field).
    async fn materialize_standard(
        pool: &ArangoPool,
        edef: &crate::graph::runtime_schema::RuntimeEdgeDef,
        existing: &std::collections::HashSet<String>,
        stats: &mut MaterializeStats,
    ) -> Vec<Value> {
        use crate::db::query::{self, ExecutionTarget};

        let mut edges = Vec::new();
        // Edge definitions without a source_field aren't materialize-able
        // (e.g. compliance edges authored directly via `hades link`).
        // Return empty edges so the materialize pass skips this definition.
        let field = match edef.source_field.as_deref() {
            Some(f) if !f.is_empty() => f,
            _ => return edges,
        };

        for from_coll in &edef.from_collections {
            if !existing.contains(from_coll.as_str()) {
                stats.collections_missing += 1;
                continue;
            }
            stats.collections_scanned += 1;

            // Scan for documents with the source field set.
            // Include edge_attributes in the projection so they can be copied onto edges.
            let attr_fields: String = edef
                .edge_attributes
                .iter()
                .map(|a| format!(", `{a}`: d.`{a}`"))
                .collect();
            let aql = format!(
                "FOR d IN `{from_coll}` FILTER d.`{field}` != null RETURN {{ _id: d._id, _key: d._key, ref: d.`{field}`{attr_fields} }}"
            );

            let docs =
                match query::query(pool, &aql, None, None, false, ExecutionTarget::Reader).await {
                    Ok(r) => r.results,
                    Err(e) => {
                        stats.errors.push(format!("{from_coll}: {e}"));
                        continue;
                    }
                };

            for doc in &docs {
                let from_id = match doc["_id"].as_str() {
                    Some(id) => id,
                    None => continue,
                };

                let refs: Vec<&str> = if edef.is_array {
                    doc["ref"]
                        .as_array()
                        .map(|arr| arr.iter().filter_map(resolve_ref).collect())
                        .unwrap_or_default()
                } else {
                    match resolve_ref(&doc["ref"]) {
                        Some(r) => vec![r],
                        None => {
                            stats.edges_skipped += 1;
                            continue;
                        }
                    }
                };

                for to_id in refs {
                    // Validate target collection exists and is declared in schema.
                    match to_id.split('/').next() {
                        Some(c)
                            if existing.contains(c)
                                && edef.to_collections.iter().any(|tc| tc == c) => {}
                        _ => {
                            stats.edges_skipped += 1;
                            continue;
                        }
                    }

                    let mut edge = json!({
                        "_from": from_id,
                        "_to": to_id,
                        "_key": edge_key(from_id, to_id),
                        "source_field": field,
                    });

                    // Copy edge_attributes from source doc.
                    for attr in &edef.edge_attributes {
                        if let Some(val) = doc.get(attr.as_str())
                            && !val.is_null()
                        {
                            edge[attr.as_str()] = val.clone();
                        }
                    }

                    edges.push(edge);
                }
            }
        }

        edges
    }

    /// Strategy B: Lineage chains (sequential + membership edges).
    async fn materialize_lineage(
        pool: &ArangoPool,
        edef: &crate::graph::runtime_schema::RuntimeEdgeDef,
        existing: &std::collections::HashSet<String>,
        stats: &mut MaterializeStats,
    ) -> Vec<Value> {
        use crate::db::query::{self, ExecutionTarget};

        let mut edges = Vec::new();
        let attrs = &edef.edge_attributes;

        for from_coll in &edef.from_collections {
            if !existing.contains(from_coll.as_str()) {
                stats.collections_missing += 1;
                continue;
            }
            stats.collections_scanned += 1;

            // Build RETURN clause with edge_attributes.
            let attr_fields: String = attrs.iter().map(|a| format!(", {a}: d.`{a}`")).collect();
            let aql = format!(
                "FOR d IN `{from_coll}` FILTER d.chain != null AND LENGTH(d.chain) >= 1 \
                 RETURN {{ _id: d._id, _key: d._key, chain: d.chain{attr_fields} }}"
            );

            let docs =
                match query::query(pool, &aql, None, None, false, ExecutionTarget::Reader).await {
                    Ok(r) => r.results,
                    Err(e) => {
                        stats.errors.push(format!("{from_coll}: {e}"));
                        continue;
                    }
                };

            for doc in &docs {
                let lineage_id = match doc["_id"].as_str() {
                    Some(id) => id,
                    None => continue,
                };
                let lineage_key = match doc["_key"].as_str() {
                    Some(k) => k,
                    None => continue,
                };
                let chain: Vec<&str> = match doc["chain"].as_array() {
                    Some(arr) => arr.iter().filter_map(resolve_ref).collect(),
                    None => continue,
                };
                // Membership edges: lineage_doc → each chain member.
                // Validates each member's collection exists and is in edef.to_collections.
                for (i, &member) in chain.iter().enumerate() {
                    match member.split('/').next() {
                        Some(c)
                            if existing.contains(c)
                                && edef.to_collections.iter().any(|tc| tc == c) => {}
                        _ => {
                            stats.edges_skipped += 1;
                            continue;
                        }
                    }

                    let mut edge = json!({
                        "_from": lineage_id,
                        "_to": member,
                        "_key": format!("{lineage_key}__member_{i}"),
                        "source_field": "chain",
                        "chain_position": i,
                    });
                    for attr in attrs {
                        if let Some(val) = doc.get(attr.as_str())
                            && !val.is_null()
                        {
                            edge[attr.as_str()] = val.clone();
                        }
                    }
                    edges.push(edge);
                }
            }
        }

        edges
    }

    /// Strategy C: Cross-paper edges (paired from_node/to_node fields).
    async fn materialize_cross_paper(
        pool: &ArangoPool,
        edef: &crate::graph::runtime_schema::RuntimeEdgeDef,
        existing: &std::collections::HashSet<String>,
        stats: &mut MaterializeStats,
    ) -> Vec<Value> {
        use crate::db::query::{self, ExecutionTarget};

        let mut edges = Vec::new();

        if !existing.contains("paper_edges") {
            stats.collections_missing += 1;
            return edges;
        }
        stats.collections_scanned += 1;

        let aql = "FOR d IN paper_edges FILTER d.from_node != null AND d.to_node != null RETURN d";

        let docs = match query::query(pool, aql, None, None, false, ExecutionTarget::Reader).await {
            Ok(r) => r.results,
            Err(e) => {
                stats.errors.push(format!("paper_edges: {e}"));
                return edges;
            }
        };

        for doc in &docs {
            // Validate document handles (reject empty parts, multi-slash).
            let from_node = match doc["from_node"].as_str().and_then(|s| {
                let (col, key) = s.split_once('/')?;
                if col.is_empty() || key.is_empty() || key.contains('/') {
                    None
                } else {
                    Some((s, col))
                }
            }) {
                Some((s, _)) => s,
                None => {
                    stats.edges_skipped += 1;
                    continue;
                }
            };
            let to_node = match doc["to_node"].as_str().and_then(|s| {
                let (col, key) = s.split_once('/')?;
                if col.is_empty() || key.is_empty() || key.contains('/') {
                    None
                } else {
                    Some((s, col))
                }
            }) {
                Some((s, _)) => s,
                None => {
                    stats.edges_skipped += 1;
                    continue;
                }
            };

            // Validate collections exist and are declared in the schema.
            let from_coll = from_node.split_once('/').unwrap().0;
            let to_coll = to_node.split_once('/').unwrap().0;
            if !existing.contains(from_coll)
                || !edef.from_collections.iter().any(|fc| fc == from_coll)
                || !existing.contains(to_coll)
                || !edef.to_collections.iter().any(|tc| tc == to_coll)
            {
                stats.edges_skipped += 1;
                continue;
            }
            let doc_key = match doc["_key"].as_str() {
                Some(k) => k,
                None => continue,
            };

            let mut edge = json!({
                "_from": from_node,
                "_to": to_node,
                "_key": doc_key,
                "source_field": "from_node/to_node",
            });

            // Copy edge_attributes.
            for attr in &edef.edge_attributes {
                if let Some(val) = doc.get(attr.as_str())
                    && !val.is_null()
                {
                    edge[attr.as_str()] = val.clone();
                }
            }

            edges.push(edge);
        }

        edges
    }

    // ── System handlers ────────────────────────────────────────────

    /// One `verified_providers` entry: liveness fields, or a short error. No socket or
    /// registry path appears, so status output stays portable (#225).
    pub fn verified_provider_status(
        id: &str,
        result: Result<crate::persephone::provider_registry::ProviderStatus, String>,
    ) -> Value {
        match result {
            Ok(status) => json!({
                "id": id,
                "model": status.model,
                "space": status.space,
                "loaded": status.loaded,
            }),
            Err(error) => json!({"id": id, "error": error}),
        }
    }

    /// Probe every configured verified provider with `GET /v1/status`, each bounded to
    /// the legacy probe's 5 s. Never `verify`: status must not load or observe a 9 GiB
    /// model. `None` without `registered_providers`, so the output has no entry (#225).
    pub async fn verified_providers(config: &crate::config::HadesConfig) -> Option<Value> {
        let routes = config.registered_providers.as_ref()?;
        let catalog = routes.catalog();
        let probes = routes.providers.iter().map(|provider| {
            let catalog = catalog.as_ref();
            async move {
                let result = match catalog {
                    Err(error) => Err(format!("invalid registered_providers: {error}")),
                    Ok(catalog) => match tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        catalog.status(&provider.id),
                    )
                    .await
                    {
                        Ok(result) => result.map_err(|e| e.to_string()),
                        Err(_) => Err("connection timed out (5s)".into()),
                    },
                };
                (provider.id.clone(), result)
            }
        });
        let mut results = futures::future::join_all(probes).await;
        results.sort_by(|a, b| a.0.cmp(&b.0));
        Some(Value::Array(
            results
                .into_iter()
                .map(|(id, result)| verified_provider_status(&id, result))
                .collect(),
        ))
    }

    /// Unified system status — ArangoDB, embedder, sync, config.
    pub async fn status(
        pool: &ArangoPool,
        config: &crate::config::HadesConfig,
        verbose: bool,
    ) -> Result<Value, HandlerError> {
        use crate::persephone::embedding::EmbeddingClient;

        // 1. ArangoDB health
        let health = pool.health_check().await;
        let arango_status = if health.reader_ok && health.writer_ok {
            "healthy"
        } else {
            "degraded"
        };

        // 2. Embedder probe — connect + info(), with 5-second timeout.
        // The endpoint string may be an HTTP URL (typical: http://localhost:8087/v1)
        // or a Unix socket path; EmbeddingClient::connect_at auto-detects transport
        // from the prefix. The config field and JSON output key are still named
        // `socket` for backwards compatibility with the pre-PR-#70 wire shape.
        let endpoint = &config.embedding.service.socket;
        let embedder_info = {
            match tokio::time::timeout(std::time::Duration::from_secs(5), async {
                let client = EmbeddingClient::connect_at(endpoint).await?;
                client.info().await
            })
            .await
            {
                Ok(Ok(info)) => json!({
                    "status": "running",
                    "socket": endpoint,
                    "model_name": info.model_name,
                    "dimension": info.dimension,
                    "device": info.device,
                    "model_loaded": info.model_loaded,
                }),
                Ok(Err(e)) => json!({
                    "status": "unavailable",
                    "socket": endpoint,
                    "error": e.to_string(),
                }),
                Err(_) => json!({
                    "status": "unavailable",
                    "socket": endpoint,
                    "error": "connection timed out (5s)",
                }),
            }
        };

        // 3. Config summary
        let config_info = json!({
            "database": config.effective_database().ok(),
            "arango_socket_ro": config.effective_socket(true),
            "arango_socket_rw": config.effective_socket(false),
            "embedder_socket": endpoint,
        });

        let mut result = json!({
            "database": pool.database(),
            "arangodb": {
                "version": health.version,
                "reader_ok": health.reader_ok,
                "writer_ok": health.writer_ok,
                "shared_connection": health.shared,
                "route": health.route,
                "status": arango_status,
            },
            "embedder": embedder_info,
            "config": config_info,
        });
        // Verified providers sit beside the legacy probe, which stays unchanged (#225).
        if let Some(providers) = verified_providers(config).await {
            result["verified_providers"] = providers;
        }

        // 5. Verbose: per-profile stats (reuses db_stats pattern)
        if verbose {
            let mut profiles_data = Vec::new();
            for (name, profile) in CollectionProfile::all() {
                let meta_count = match count_collection(pool, profile.metadata).await {
                    Ok(n) => n,
                    Err(e) if e.is_not_found() => 0,
                    Err(e) => {
                        return Err(HandlerError::Query {
                            context: format!("failed to count '{}'", profile.metadata),
                            source: e,
                        });
                    }
                };
                let chunk_count = match count_collection(pool, profile.chunks).await {
                    Ok(n) => n,
                    Err(e) if e.is_not_found() => 0,
                    Err(e) => {
                        return Err(HandlerError::Query {
                            context: format!("failed to count '{}'", profile.chunks),
                            source: e,
                        });
                    }
                };
                let emb_count = match count_collection(pool, profile.embeddings).await {
                    Ok(n) => n,
                    Err(e) if e.is_not_found() => 0,
                    Err(e) => {
                        return Err(HandlerError::Query {
                            context: format!("failed to count '{}'", profile.embeddings),
                            source: e,
                        });
                    }
                };
                profiles_data.push(json!({
                    "name": name,
                    "metadata_collection": profile.metadata,
                    "documents": meta_count,
                    "chunks": chunk_count,
                    "embeddings": emb_count,
                }));
            }
            result["profiles"] = json!(profiles_data);
        }

        Ok(result)
    }

    /// Metadata-first context orientation for AI agent workspace discovery.
    pub async fn orient(
        pool: &ArangoPool,
        collection: Option<&str>,
    ) -> Result<Value, HandlerError> {
        if let Some(col) = collection {
            // Single-collection detail mode
            return orient_collection(pool, col).await;
        }

        // Overview mode: all profiles with counts + recent papers
        let mut profiles_data = Vec::new();
        let mut total_docs: u64 = 0;
        let mut total_chunks: u64 = 0;
        let mut total_embeddings: u64 = 0;

        for (name, profile) in CollectionProfile::all() {
            let meta_count = match count_collection(pool, profile.metadata).await {
                Ok(n) => n,
                Err(e) if e.is_not_found() => 0,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to count '{}'", profile.metadata),
                        source: e,
                    });
                }
            };
            let chunk_count = match count_collection(pool, profile.chunks).await {
                Ok(n) => n,
                Err(e) if e.is_not_found() => 0,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to count '{}'", profile.chunks),
                        source: e,
                    });
                }
            };
            let emb_count = match count_collection(pool, profile.embeddings).await {
                Ok(n) => n,
                Err(e) if e.is_not_found() => 0,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to count '{}'", profile.embeddings),
                        source: e,
                    });
                }
            };

            // Recent papers for this profile
            let recent = recent_docs(pool, profile.metadata, 5).await?;

            total_docs += meta_count;
            total_chunks += chunk_count;
            total_embeddings += emb_count;

            profiles_data.push(json!({
                "name": name,
                "metadata_collection": profile.metadata,
                "chunks_collection": profile.chunks,
                "embeddings_collection": profile.embeddings,
                "documents": meta_count,
                "chunks": chunk_count,
                "embeddings": emb_count,
                "recent": recent,
            }));
        }

        Ok(json!({
            "database": pool.database(),
            "profiles": profiles_data,
            "totals": {
                "documents": total_docs,
                "chunks": total_chunks,
                "embeddings": total_embeddings,
            },
        }))
    }

    /// Single-collection detail: count, schema sample, recent docs, indexes.
    async fn orient_collection(pool: &ArangoPool, collection: &str) -> Result<Value, HandlerError> {
        let count = match count_collection(pool, collection).await {
            Ok(n) => n,
            Err(e) if e.is_not_found() => 0,
            Err(e) => {
                return Err(HandlerError::Query {
                    context: format!("failed to count '{collection}'"),
                    source: e,
                });
            }
        };

        // Orientation needs field names, never the sample's bulk values (#170).
        let sample_aql = "FOR d IN @@col LIMIT 1 RETURN ATTRIBUTES(d)";
        let sample_bind = json!({ "@col": collection });
        let sample = match query::query(
            pool,
            sample_aql,
            Some(&sample_bind),
            None,
            false,
            ExecutionTarget::Reader,
        )
        .await
        {
            Ok(result) => result.results.into_iter().next(),
            Err(e) if e.is_not_found() => None,
            Err(source) => {
                return Err(HandlerError::Query {
                    context: format!("orientation sample for '{collection}'"),
                    source,
                });
            }
        };

        let mut schema_fields: Vec<String> = sample
            .map(serde_json::from_value)
            .transpose()
            .map_err(|error| HandlerError::Query {
                context: format!("orientation attributes decoding for '{collection}'"),
                source: crate::db::ArangoError::Json(error),
            })?
            .unwrap_or_default();
        // ATTRIBUTES does not guarantee order; retain the prior sorted shape (#170).
        schema_fields.sort();

        // Recent docs
        let recent = recent_docs(pool, collection, 10).await?;

        // Indexes
        let indexes = match index::list_indexes(pool, collection).await {
            Ok(indexes) => indexes,
            Err(e) if e.is_not_found() => Vec::new(),
            Err(source) => {
                return Err(HandlerError::Query {
                    context: format!("orientation indexes for '{collection}'"),
                    source,
                });
            }
        };
        let index_info: Vec<Value> = indexes
            .into_iter()
            .map(|idx| {
                json!({
                    "type": idx.index_type,
                    "fields": idx.fields,
                })
            })
            .collect();

        Ok(json!({
            "database": pool.database(),
            "collection": collection,
            "count": count,
            "schema_fields": schema_fields,
            "recent": recent,
            "indexes": index_info,
        }))
    }

    /// Fetch recent documents from a collection, sorted by processing_timestamp.
    /// Missing collections are empty; other read failures remain errors.
    async fn recent_docs(
        pool: &ArangoPool,
        collection: &str,
        limit: u32,
    ) -> Result<Vec<Value>, HandlerError> {
        let aql = "FOR d IN @@col \
                    SORT d.processing_timestamp DESC, d._rev DESC \
                    LIMIT @limit \
                    RETURN { _key: d._key, title: d.title, processing_timestamp: d.processing_timestamp }";
        let bind = json!({
            "@col": collection,
            "limit": limit,
        });
        match query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader).await {
            Ok(result) => Ok(result.results),
            Err(e) if e.is_not_found() => Ok(Vec::new()),
            Err(source) => Err(HandlerError::Query {
                context: format!("orientation recent documents for '{collection}'"),
                source,
            }),
        }
    }

    // ── Task handlers ──────────────────────────────────────────────

    const TASK_COLLECTION: &str = "persephone_tasks";
    const VALID_STATUSES: &[&str] = &["open", "in_progress", "in_review", "closed", "blocked"];
    const VALID_PRIORITIES: &[&str] = &["critical", "high", "medium", "low"];
    const VALID_TYPES: &[&str] = &["task", "bug", "epic"];

    /// Validate a value against an allowed set, returning InvalidParameter on failure.
    fn validate_enum(name: &str, value: &str, allowed: &[&str]) -> Result<(), HandlerError> {
        if allowed.contains(&value) {
            Ok(())
        } else {
            Err(HandlerError::InvalidParameter {
                name: name.to_string(),
                reason: format!("must be one of {:?}, got '{value}'", allowed),
            })
        }
    }

    /// List tasks with optional filters.
    pub async fn task_list(
        pool: &ArangoPool,
        status: Option<&str>,
        task_type: Option<&str>,
        parent: Option<&str>,
        limit: u32,
    ) -> Result<Value, HandlerError> {
        if let Some(s) = status {
            validate_enum("status", s, VALID_STATUSES)?;
        }
        if let Some(t) = task_type {
            validate_enum("type", t, VALID_TYPES)?;
        }

        let mut aql = String::from("FOR doc IN @@col");
        let mut bind = json!({ "@col": TASK_COLLECTION });

        if let Some(s) = status {
            aql.push_str(" FILTER doc.status == @status");
            bind["status"] = json!(s);
        }
        if let Some(t) = task_type {
            aql.push_str(" FILTER doc.type == @task_type");
            bind["task_type"] = json!(t);
        }
        if let Some(p) = parent {
            aql.push_str(" FILTER doc.parent_key == @parent");
            bind["parent"] = json!(p);
        }
        aql.push_str(" SORT doc.created_at DESC LIMIT @limit RETURN doc");
        bind["limit"] = json!(limit);

        let result = query::query(
            pool,
            &aql,
            Some(&bind),
            None,
            false,
            ExecutionTarget::Reader,
        )
        .await
        .map_err(|e| HandlerError::Query {
            context: "task list query failed".into(),
            source: e,
        })?;

        Ok(json!({
            "tasks": result.results,
            "count": result.results.len(),
        }))
    }

    /// Get a single task by key.
    pub async fn task_show(pool: &ArangoPool, key: &str) -> Result<Value, HandlerError> {
        crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(|e| {
                if e.is_not_found() {
                    HandlerError::DocumentNotFound {
                        collection: TASK_COLLECTION.to_string(),
                        key: key.to_string(),
                    }
                } else {
                    HandlerError::Query {
                        context: format!("failed to get task '{key}'"),
                        source: e,
                    }
                }
            })
    }

    /// Create a new task.
    ///
    /// Key generation retries up to 3 times on duplicate-key conflict
    /// (24-bit key space can collide under load).
    pub async fn task_create(
        pool: &ArangoPool,
        params: &super::TaskCreateParams,
    ) -> Result<Value, HandlerError> {
        use crate::db::ArangoErrorKind;
        use rand::Rng;

        const MAX_KEY_ATTEMPTS: u32 = 3;

        validate_enum("priority", &params.priority, VALID_PRIORITIES)?;
        validate_enum("type", &params.task_type, VALID_TYPES)?;

        if params.title.trim().is_empty() {
            return Err(HandlerError::InvalidParameter {
                name: "title".into(),
                reason: "must not be empty".into(),
            });
        }

        let now = chrono::Utc::now().to_rfc3339();

        for attempt in 0..MAX_KEY_ATTEMPTS {
            let key = format!("task_{:06x}", rand::rng().random::<u32>() & 0xFFFFFF);

            let doc = json!({
                "_key": key,
                "title": params.title.trim(),
                "description": params.description,
                "status": "open",
                "priority": params.priority,
                "type": params.task_type,
                "labels": params.tags,
                "parent_key": params.parent,
                "acceptance": null,
                "minor": false,
                "block_reason": null,
                "created_at": now,
                "updated_at": now,
            });

            match crud::insert_document(pool, TASK_COLLECTION, &doc).await {
                Ok(_) => return Ok(json!({ "task": doc })),
                Err(e) if matches!(e.kind(), ArangoErrorKind::Conflict) => {
                    if attempt == MAX_KEY_ATTEMPTS - 1 {
                        return Err(HandlerError::Query {
                            context: format!(
                                "failed to create task after {MAX_KEY_ATTEMPTS} key-collision retries"
                            ),
                            source: e,
                        });
                    }
                    // Retry with a new key.
                }
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: "failed to create task".into(),
                        source: e,
                    });
                }
            }
        }

        unreachable!("loop always returns")
    }

    /// Update a task's fields.
    pub async fn task_update(
        pool: &ArangoPool,
        params: &super::TaskUpdateParams,
    ) -> Result<Value, HandlerError> {
        // Verify task exists and get current state.
        let existing = crud::get_document(pool, TASK_COLLECTION, &params.key)
            .await
            .map_err(|e| {
                if e.is_not_found() {
                    HandlerError::DocumentNotFound {
                        collection: TASK_COLLECTION.to_string(),
                        key: params.key.clone(),
                    }
                } else {
                    HandlerError::Query {
                        context: format!("failed to get task '{}'", params.key),
                        source: e,
                    }
                }
            })?;

        let mut patch = serde_json::Map::new();

        if let Some(ref title) = params.title {
            if title.trim().is_empty() {
                return Err(HandlerError::InvalidParameter {
                    name: "title".into(),
                    reason: "must not be empty".into(),
                });
            }
            patch.insert("title".into(), json!(title.trim()));
        }
        if let Some(ref desc) = params.description {
            patch.insert("description".into(), json!(desc));
        }
        if let Some(ref pri) = params.priority {
            validate_enum("priority", pri, VALID_PRIORITIES)?;
            patch.insert("priority".into(), json!(pri));
        }
        if let Some(ref status) = params.status {
            validate_enum("status", status, VALID_STATUSES)?;
            patch.insert("status".into(), json!(status));
        }

        // Tag handling: merge existing + add, then subtract remove.
        if !params.add_tags.is_empty() || !params.remove_tags.is_empty() {
            let existing_tags: Vec<String> = existing
                .get("labels")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();

            let mut tags: Vec<String> = existing_tags;
            for tag in &params.add_tags {
                if !tags.contains(tag) {
                    tags.push(tag.clone());
                }
            }
            tags.retain(|t| !params.remove_tags.contains(t));
            patch.insert("labels".into(), json!(tags));
        }

        if patch.is_empty() {
            // Nothing to update — just return existing.
            return Ok(json!({ "task": existing }));
        }

        let now = chrono::Utc::now().to_rfc3339();
        patch.insert("updated_at".into(), json!(now));

        let patch_value = Value::Object(patch);
        crud::update_document(pool, TASK_COLLECTION, &params.key, &patch_value)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to update task '{}'", params.key),
                source: e,
            })?;

        // Re-fetch to return the merged document.
        let updated = crud::get_document(pool, TASK_COLLECTION, &params.key)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to re-fetch task '{}'", params.key),
                source: e,
            })?;

        Ok(json!({ "task": updated }))
    }

    /// Close a task (set status to closed).
    pub async fn task_close(
        pool: &ArangoPool,
        key: &str,
        message: Option<&str>,
    ) -> Result<Value, HandlerError> {
        let existing = crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(|e| {
                if e.is_not_found() {
                    HandlerError::DocumentNotFound {
                        collection: TASK_COLLECTION.to_string(),
                        key: key.to_string(),
                    }
                } else {
                    HandlerError::Query {
                        context: format!("failed to get task '{key}'"),
                        source: e,
                    }
                }
            })?;

        let current_status = existing.get("status").and_then(Value::as_str).unwrap_or("");
        if current_status == "closed" {
            return Err(HandlerError::InvalidParameter {
                name: "status".into(),
                reason: format!("task '{key}' is already closed"),
            });
        }

        let now = chrono::Utc::now().to_rfc3339();
        let mut patch = json!({
            "status": "closed",
            "updated_at": now,
        });
        if let Some(msg) = message {
            patch["close_message"] = json!(msg);
        }

        crud::update_document(pool, TASK_COLLECTION, key, &patch)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to close task '{key}'"),
                source: e,
            })?;

        let updated = crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to re-fetch task '{key}'"),
                source: e,
            })?;

        Ok(json!({ "task": updated }))
    }

    /// Start a task (transition to in_progress).
    pub async fn task_start(pool: &ArangoPool, key: &str) -> Result<Value, HandlerError> {
        let existing = crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(|e| {
                if e.is_not_found() {
                    HandlerError::DocumentNotFound {
                        collection: TASK_COLLECTION.to_string(),
                        key: key.to_string(),
                    }
                } else {
                    HandlerError::Query {
                        context: format!("failed to get task '{key}'"),
                        source: e,
                    }
                }
            })?;

        let current_status = existing.get("status").and_then(Value::as_str).unwrap_or("");
        if current_status != "open" && current_status != "blocked" {
            return Err(HandlerError::InvalidParameter {
                name: "status".into(),
                reason: format!(
                    "cannot start task '{key}': current status is '{current_status}', \
                     expected 'open' or 'blocked'"
                ),
            });
        }

        let now = chrono::Utc::now().to_rfc3339();
        let patch = json!({
            "status": "in_progress",
            "updated_at": now,
            "block_reason": null,
        });

        crud::update_document(pool, TASK_COLLECTION, key, &patch)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to start task '{key}'"),
                source: e,
            })?;

        let updated = crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to re-fetch task '{key}'"),
                source: e,
            })?;

        Ok(json!({ "task": updated }))
    }

    // ── Workflow handlers ──────────────────────────────────────────

    const EDGE_COLLECTION: &str = "persephone_edges";
    const LOG_COLLECTION: &str = "persephone_logs";
    const HANDOFF_COLLECTION: &str = "persephone_handoffs";

    /// Valid state transitions: (from_status, to_status).
    pub(crate) const VALID_TRANSITIONS: &[(&str, &str)] = &[
        ("open", "in_progress"),
        ("in_progress", "in_review"),
        ("in_progress", "blocked"),
        ("in_progress", "open"),
        ("blocked", "in_progress"),
        ("blocked", "open"),
        ("in_review", "closed"),
        ("in_review", "in_progress"),
        ("closed", "open"),
    ];

    /// Get a task document or return a typed error.
    fn get_task_error(key: &str) -> impl FnOnce(crate::db::ArangoError) -> HandlerError + '_ {
        move |e| {
            if e.is_not_found() {
                HandlerError::DocumentNotFound {
                    collection: TASK_COLLECTION.to_string(),
                    key: key.to_string(),
                }
            } else {
                HandlerError::Query {
                    context: format!("failed to get task '{key}'"),
                    source: e,
                }
            }
        }
    }

    /// Best-effort activity log: insert into persephone_logs, ignoring errors.
    async fn log_activity(
        pool: &ArangoPool,
        action: &str,
        task_key: &str,
        details: Option<&Value>,
    ) {
        use rand::Rng;
        let key = format!("log_{:06x}", rand::rng().random::<u32>() & 0xFFFFFF);
        let now = chrono::Utc::now().to_rfc3339();
        let doc = json!({
            "_key": key,
            "action": action,
            "task_key": task_key,
            "session_key": null,
            "details": details,
            "created_at": now,
        });
        let _ = crud::insert_document(pool, LOG_COLLECTION, &doc).await;
    }

    /// Validate and apply a status transition, returning (updated_doc, from_status).
    ///
    /// `extra_patch` is merged into the update (e.g. `block_reason`).
    async fn transition_task(
        pool: &ArangoPool,
        key: &str,
        to_status: &str,
        extra_patch: Option<&Value>,
    ) -> Result<Value, HandlerError> {
        let existing = crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(get_task_error(key))?;

        let from_status = existing.get("status").and_then(Value::as_str).unwrap_or("");

        if !VALID_TRANSITIONS.contains(&(from_status, to_status)) {
            return Err(HandlerError::InvalidParameter {
                name: "status".into(),
                reason: format!(
                    "invalid transition for task '{key}': '{from_status}' → '{to_status}'"
                ),
            });
        }

        let now = chrono::Utc::now().to_rfc3339();
        let mut patch = json!({
            "status": to_status,
            "updated_at": now,
        });

        // Merge extra fields into the patch.
        if let Some(extra) = extra_patch
            && let Some(obj) = extra.as_object()
        {
            for (k, v) in obj {
                patch[k] = v.clone();
            }
        }

        crud::update_document(pool, TASK_COLLECTION, key, &patch)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to transition task '{key}'"),
                source: e,
            })?;

        // Best-effort activity log.
        let details = json!({
            "from_status": from_status,
            "to_status": to_status,
        });
        log_activity(pool, "task.transitioned", key, Some(&details)).await;

        // Re-fetch to return the merged document.
        let updated = crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to re-fetch task '{key}'"),
                source: e,
            })?;

        Ok(updated)
    }

    /// Submit a task for review (in_progress → in_review).
    pub async fn task_review(
        pool: &ArangoPool,
        key: &str,
        message: Option<&str>,
    ) -> Result<Value, HandlerError> {
        let updated = transition_task(pool, key, "in_review", None).await?;

        // Log review message if provided.
        if let Some(msg) = message {
            let details = json!({ "message": msg });
            log_activity(pool, "task.review_submitted", key, Some(&details)).await;
        }

        Ok(json!({ "task": updated }))
    }

    /// Approve a reviewed task (in_review → closed).
    ///
    /// The `human` flag is accepted for forward-compatibility but the
    /// different-reviewer guard is not enforced until session support
    /// lands in PR C.
    pub async fn task_approve(
        pool: &ArangoPool,
        key: &str,
        _human: bool,
    ) -> Result<Value, HandlerError> {
        let updated = transition_task(pool, key, "closed", None).await?;
        Ok(json!({ "task": updated }))
    }

    /// Block a task with a reason and optional blocker dependency.
    pub async fn task_block(
        pool: &ArangoPool,
        key: &str,
        message: Option<&str>,
        blocker: Option<&str>,
    ) -> Result<Value, HandlerError> {
        use crate::db::ArangoErrorKind;

        // Guard: block_reason is required.
        let reason = message.ok_or_else(|| HandlerError::InvalidParameter {
            name: "message".into(),
            reason: "a --message is required when blocking a task".into(),
        })?;

        // Validate blocker before any state mutation.
        if let Some(blocker_key) = blocker {
            if blocker_key == key {
                return Err(HandlerError::InvalidParameter {
                    name: "blocker".into(),
                    reason: "a task cannot depend on itself".into(),
                });
            }

            crud::get_document(pool, TASK_COLLECTION, blocker_key)
                .await
                .map_err(|e| {
                    if e.is_not_found() {
                        HandlerError::DocumentNotFound {
                            collection: TASK_COLLECTION.to_string(),
                            key: blocker_key.to_string(),
                        }
                    } else {
                        HandlerError::Query {
                            context: format!("failed to verify blocker task '{blocker_key}'"),
                            source: e,
                        }
                    }
                })?;
        }

        // Transition task to blocked.
        let extra = json!({ "block_reason": reason });
        let updated = transition_task(pool, key, "blocked", Some(&extra)).await?;

        // Create blocker dependency edge if specified.
        if let Some(blocker_key) = blocker {
            let edge_key = format!("{key}__blocked_by__{blocker_key}");
            let now = chrono::Utc::now().to_rfc3339();
            let edge = json!({
                "_key": edge_key,
                "_from": format!("{TASK_COLLECTION}/{key}"),
                "_to": format!("{TASK_COLLECTION}/{blocker_key}"),
                "type": "blocked_by",
                "created_at": now,
            });

            // Propagate errors; duplicate-edge conflicts are idempotent success.
            if let Err(e) = crud::insert_document(pool, EDGE_COLLECTION, &edge).await
                && !matches!(e.kind(), ArangoErrorKind::Conflict)
            {
                return Err(HandlerError::Query {
                    context: format!(
                        "failed to create blocked_by edge from '{key}' to '{blocker_key}'"
                    ),
                    source: e,
                });
            }
        }

        Ok(json!({ "task": updated }))
    }

    /// Unblock a task (blocked → in_progress).
    pub async fn task_unblock(pool: &ArangoPool, key: &str) -> Result<Value, HandlerError> {
        let extra = json!({ "block_reason": null });
        let updated = transition_task(pool, key, "in_progress", Some(&extra)).await?;
        Ok(json!({ "task": updated }))
    }

    /// Create a handoff context snapshot for a task.
    pub async fn task_handoff(
        pool: &ArangoPool,
        key: &str,
        message: Option<&str>,
    ) -> Result<Value, HandlerError> {
        use crate::db::ArangoErrorKind;
        use rand::Rng;

        const MAX_KEY_ATTEMPTS: u32 = 3;

        // Verify task exists.
        crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(get_task_error(key))?;

        // Require at least one content field (note via --message).
        let note = message.ok_or_else(|| HandlerError::InvalidParameter {
            name: "message".into(),
            reason: "a --message is required for handoff (at least one content field needed)"
                .into(),
        })?;

        let now = chrono::Utc::now().to_rfc3339();

        for attempt in 0..MAX_KEY_ATTEMPTS {
            let handoff_key = format!("handoff_{:06x}", rand::rng().random::<u32>() & 0xFFFFFF);

            let doc = json!({
                "_key": handoff_key,
                "task_key": key,
                "session_key": null,
                "done": [],
                "remaining": [],
                "decisions": [],
                "uncertain": [],
                "note": note,
                "git_branch": null,
                "git_sha": null,
                "git_dirty_files": null,
                "git_changed_files": [],
                "created_at": now,
            });

            match crud::insert_document(pool, HANDOFF_COLLECTION, &doc).await {
                Ok(_) => {
                    // Create handoff_for edge: handoff → task.
                    let edge_key = format!("{handoff_key}__handoff_for__{key}");
                    let edge = json!({
                        "_key": edge_key,
                        "_from": format!("{HANDOFF_COLLECTION}/{handoff_key}"),
                        "_to": format!("{TASK_COLLECTION}/{key}"),
                        "type": "handoff_for",
                        "created_at": now,
                    });

                    if let Err(e) = crud::insert_document(pool, EDGE_COLLECTION, &edge).await {
                        // Clean up the orphaned handoff document.
                        if let Err(del_err) =
                            crud::delete_document(pool, HANDOFF_COLLECTION, &handoff_key).await
                        {
                            tracing::warn!(
                                handoff_key = %handoff_key,
                                "failed to clean up orphaned handoff after edge insert failure: {del_err}"
                            );
                        }
                        return Err(HandlerError::Query {
                            context: format!(
                                "failed to create handoff_for edge for handoff '{handoff_key}'"
                            ),
                            source: e,
                        });
                    }

                    // Best-effort activity log (after both writes succeed).
                    log_activity(pool, "handoff.created", key, None).await;

                    return Ok(json!({ "handoff": doc }));
                }
                Err(e) if matches!(e.kind(), ArangoErrorKind::Conflict) => {
                    if attempt == MAX_KEY_ATTEMPTS - 1 {
                        return Err(HandlerError::Query {
                            context: format!(
                                "failed to create handoff after {MAX_KEY_ATTEMPTS} key-collision retries"
                            ),
                            source: e,
                        });
                    }
                }
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: "failed to create handoff document".into(),
                        source: e,
                    });
                }
            }
        }

        unreachable!("loop always returns")
    }

    /// Show the latest handoff for a task.
    pub async fn task_handoff_show(pool: &ArangoPool, key: &str) -> Result<Value, HandlerError> {
        let aql = "\
            FOR e IN @@edges \
                FILTER e._to == @task_id \
                FILTER e.type == \"handoff_for\" \
                FOR h IN @@handoffs \
                    FILTER h._id == e._from \
                    SORT h.created_at DESC \
                    LIMIT 1 \
                    RETURN h";

        let bind = json!({
            "@edges": EDGE_COLLECTION,
            "@handoffs": HANDOFF_COLLECTION,
            "task_id": format!("{TASK_COLLECTION}/{key}"),
        });

        let result = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to query handoffs for task '{key}'"),
                source: e,
            })?;

        let handoff = result.results.into_iter().next().unwrap_or(Value::Null);
        Ok(json!({ "handoff": handoff }))
    }

    // ── Query/meta handlers ────────────────────────────────────────

    /// Rich context dump for a task: task + handoff + sessions + deps + logs.
    pub async fn task_context(pool: &ArangoPool, key: &str) -> Result<Value, HandlerError> {
        let aql = "\
            LET task = DOCUMENT(@@tasks, @key) \
            LET latest_handoff = FIRST( \
                FOR e IN @@edges \
                    FILTER e._to == task._id \
                    FILTER e.type == \"handoff_for\" \
                    LET h = DOCUMENT(e._from) \
                    SORT h.created_at DESC \
                    LIMIT 1 \
                    RETURN h \
            ) \
            LET sessions = ( \
                FOR e IN @@edges \
                    FILTER e._to == task._id \
                    FILTER e.type IN [\"implements\", \"submitted_review\", \"approved\"] \
                    LET s = DOCUMENT(e._from) \
                    FILTER s != null \
                    SORT s.started_at DESC \
                    RETURN MERGE(s, {edge_type: e.type}) \
            ) \
            LET blockers = ( \
                FOR e IN @@edges \
                    FILTER e._from == task._id \
                    FILTER e.type == \"blocked_by\" \
                    LET blocker = DOCUMENT(e._to) \
                    FILTER blocker != null \
                    FILTER blocker.status != \"closed\" \
                    RETURN blocker \
            ) \
            LET recent_logs = ( \
                FOR log IN @@logs \
                    FILTER log.task_key == @key \
                    SORT log.created_at DESC \
                    LIMIT 5 \
                    RETURN log \
            ) \
            RETURN { \
                task: task, \
                latest_handoff: latest_handoff, \
                sessions: sessions, \
                blockers: blockers, \
                recent_logs: recent_logs \
            }";

        let bind = json!({
            "@tasks": TASK_COLLECTION,
            "@edges": EDGE_COLLECTION,
            "@logs": LOG_COLLECTION,
            "key": key,
        });

        let result = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to query context for task '{key}'"),
                source: e,
            })?;

        let ctx = result.results.into_iter().next().unwrap_or(Value::Null);

        // Check if task was found.
        if ctx.get("task").is_none_or(Value::is_null) {
            return Err(HandlerError::DocumentNotFound {
                collection: TASK_COLLECTION.to_string(),
                key: key.to_string(),
            });
        }

        Ok(ctx)
    }

    /// Activity log entries for a task.
    pub async fn task_log(pool: &ArangoPool, key: &str, limit: u32) -> Result<Value, HandlerError> {
        let aql = "\
            FOR doc IN @@col \
                FILTER doc.task_key == @key \
                SORT doc.created_at DESC \
                LIMIT @limit \
                RETURN doc";

        let bind = json!({
            "@col": LOG_COLLECTION,
            "key": key,
            "limit": limit,
        });

        let result = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to query logs for task '{key}'"),
                source: e,
            })?;

        Ok(json!({
            "logs": result.results,
            "count": result.results.len(),
        }))
    }

    /// Sessions linked to a task via edge traversal.
    pub async fn task_sessions(pool: &ArangoPool, key: &str) -> Result<Value, HandlerError> {
        let aql = "\
            FOR e IN @@edges \
                FILTER e._to == @task_id \
                FILTER e.type IN [\"implements\", \"submitted_review\", \"approved\"] \
                LET s = DOCUMENT(e._from) \
                FILTER s != null \
                SORT s.started_at DESC \
                RETURN MERGE(s, {edge_type: e.type})";

        let bind = json!({
            "@edges": EDGE_COLLECTION,
            "task_id": format!("{TASK_COLLECTION}/{key}"),
        });

        let result = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to query sessions for task '{key}'"),
                source: e,
            })?;

        Ok(json!({
            "task_key": key,
            "sessions": result.results,
            "count": result.results.len(),
        }))
    }

    /// Manage task dependencies: show blockers, add, or remove.
    pub async fn task_dep(
        pool: &ArangoPool,
        key: &str,
        add: Option<&str>,
        remove: Option<&str>,
        graph: bool,
    ) -> Result<Value, HandlerError> {
        use crate::db::ArangoErrorKind;

        // Verify the primary task exists.
        crud::get_document(pool, TASK_COLLECTION, key)
            .await
            .map_err(get_task_error(key))?;

        if let Some(dep_key) = add {
            // Add dependency.
            if dep_key == key {
                return Err(HandlerError::InvalidParameter {
                    name: "add".into(),
                    reason: "a task cannot depend on itself".into(),
                });
            }

            crud::get_document(pool, TASK_COLLECTION, dep_key)
                .await
                .map_err(|e| {
                    if e.is_not_found() {
                        HandlerError::DocumentNotFound {
                            collection: TASK_COLLECTION.to_string(),
                            key: dep_key.to_string(),
                        }
                    } else {
                        HandlerError::Query {
                            context: format!("failed to verify dependency task '{dep_key}'"),
                            source: e,
                        }
                    }
                })?;

            let edge_key = format!("{key}__blocked_by__{dep_key}");
            let now = chrono::Utc::now().to_rfc3339();
            let edge = json!({
                "_key": edge_key,
                "_from": format!("{TASK_COLLECTION}/{key}"),
                "_to": format!("{TASK_COLLECTION}/{dep_key}"),
                "type": "blocked_by",
                "created_at": now,
            });

            if let Err(e) = crud::insert_document(pool, EDGE_COLLECTION, &edge).await
                && !matches!(e.kind(), ArangoErrorKind::Conflict)
            {
                return Err(HandlerError::Query {
                    context: format!(
                        "failed to create dependency edge from '{key}' to '{dep_key}'"
                    ),
                    source: e,
                });
            }

            log_activity(
                pool,
                "task.dependency_added",
                key,
                Some(&json!({ "depends_on": dep_key })),
            )
            .await;

            return Ok(json!({
                "edge": edge_key,
                "message": format!("{key} is now blocked by {dep_key}"),
            }));
        }

        if let Some(dep_key) = remove {
            // Remove dependency.
            let edge_key = format!("{key}__blocked_by__{dep_key}");
            let removed = match crud::delete_document(pool, EDGE_COLLECTION, &edge_key).await {
                Ok(_) => true,
                Err(e) if e.is_not_found() => false,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to remove dependency edge '{edge_key}'"),
                        source: e,
                    });
                }
            };

            if removed {
                log_activity(
                    pool,
                    "task.dependency_removed",
                    key,
                    Some(&json!({ "depends_on": dep_key })),
                )
                .await;
            }

            return Ok(json!({
                "removed": removed,
                "message": if removed {
                    format!("{key} no longer blocked by {dep_key}")
                } else {
                    format!("no dependency from {key} to {dep_key}")
                },
            }));
        }

        // Default: show blockers.
        let aql = "\
            FOR e IN @@edges \
                FILTER e._from == @task_id \
                FILTER e.type == \"blocked_by\" \
                LET blocker = DOCUMENT(e._to) \
                FILTER blocker != null \
                RETURN blocker";

        let bind = json!({
            "@edges": EDGE_COLLECTION,
            "task_id": format!("{TASK_COLLECTION}/{key}"),
        });

        let result = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to query dependencies for task '{key}'"),
                source: e,
            })?;

        let mut response = json!({
            "task_key": key,
            "blocked": !result.results.is_empty(),
            "blockers": result.results,
        });

        // If --graph, add the dependency adjacency list.
        if graph {
            let graph_aql = "\
                FOR e IN @@edges \
                    FILTER e.type == \"blocked_by\" \
                    RETURN { from: e._from, to: e._to }";

            let graph_bind = json!({ "@edges": EDGE_COLLECTION });

            let graph_result = query::query(
                pool,
                graph_aql,
                Some(&graph_bind),
                None,
                false,
                ExecutionTarget::Reader,
            )
            .await
            .map_err(|e| HandlerError::Query {
                context: "failed to query dependency graph".into(),
                source: e,
            })?;

            response["dependency_graph"] = json!(graph_result.results);
        }

        Ok(response)
    }

    /// Aggregation statistics for the task system.
    pub async fn task_usage(pool: &ArangoPool) -> Result<Value, HandlerError> {
        let aql = "\
            LET by_status = ( \
                FOR doc IN @@tasks \
                    COLLECT status = doc.status WITH COUNT INTO c \
                    RETURN { status: status, count: c } \
            ) \
            LET by_priority = ( \
                FOR doc IN @@tasks \
                    COLLECT priority = doc.priority WITH COUNT INTO c \
                    RETURN { priority: priority, count: c } \
            ) \
            LET by_type = ( \
                FOR doc IN @@tasks \
                    COLLECT type = doc.type WITH COUNT INTO c \
                    RETURN { type: type, count: c } \
            ) \
            LET total = LENGTH(@@tasks) \
            RETURN { total: total, by_status: by_status, by_priority: by_priority, by_type: by_type }";

        let bind = json!({ "@tasks": TASK_COLLECTION });

        let result = query::query(pool, aql, Some(&bind), None, false, ExecutionTarget::Reader)
            .await
            .map_err(|e| HandlerError::Query {
                context: "failed to query task usage statistics".into(),
                source: e,
            })?;

        let stats = result.results.into_iter().next().unwrap_or(json!({
            "total": 0,
            "by_status": [],
            "by_priority": [],
            "by_type": [],
        }));

        Ok(stats)
    }

    /// Knowledge graph integration protocol template.
    pub fn task_graph_integration() -> Value {
        json!({
            "protocol": "graph_integration",
            "description": "Knowledge graph integration protocol for NL compliance review",
            "steps": [
                "1. Run 'hades smell check <path>' to audit code compliance",
                "2. Run 'hades smell verify' to check CS-XX references",
                "3. Run 'hades smell report' for full compliance report",
                "4. Review findings and return PASS/REJECT decision"
            ]
        })
    }

    // ── Semantic search ───────────────────────────────────────────────

    /// Resolve which collection profile a search targets, and its name.
    ///
    /// Precedence: an explicit `collection`, then `HADES_DEFAULT_COLLECTION`
    /// (passed in as `env_default` so this stays pure and testable), then
    /// `default`.
    ///
    /// An unknown name is an error at every level, including from the
    /// environment. Deliberately NOT `CollectionProfile::default_profile()`,
    /// which swallows an unknown name and hands back `default`: for search
    /// that turns a typo'd env var into a silent sweep of the wrong
    /// collections, reporting zero hits as success. Wrong-profile searches
    /// are already the most common way this tool gets misread, so the one
    /// case we can detect should be loud.
    ///
    /// Name and profile are resolved together so the `collection` reported
    /// in the response is always the one actually searched.
    fn resolve_query_profile(
        collection: Option<&str>,
        env_default: Option<&str>,
    ) -> Result<(String, &'static CollectionProfile), HandlerError> {
        let name = match collection {
            Some(name) => name.to_string(),
            None => env_default
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .unwrap_or("default")
                .to_string(),
        };
        let profile =
            CollectionProfile::get(&name).ok_or_else(|| HandlerError::InvalidParameter {
                name: "collection".into(),
                reason: format!(
                    "unknown profile '{name}' — valid profiles: {}",
                    CollectionProfile::all()
                        .iter()
                        .map(|(n, _)| *n)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            })?;
        Ok((name, profile))
    }

    /// Semantic search over a collection profile.
    ///
    /// Two-phase vector search that needs no vector index:
    /// 1. Embed the query text (`retrieval.query` task, not `passage`).
    /// 2. Fetch stored embedding vectors + keys (compact, no text).
    /// 3. Cosine-similarity in Rust, take top-K.
    /// 4. Batch-fetch chunk text + metadata for the top-K only.
    /// 5. Optional hybrid keyword rerank, then optional structural fusion.
    /// 6. Rank stored figure vectors against the same query vector into a
    ///    separate `figures` list of up to `figure_limit` entries (s15/g6).
    ///
    /// Stored vectors are folded one bounded page at a time into a top-K heap.
    /// Shared admission remains charged through cursor cleanup on cancellation.
    #[allow(clippy::too_many_arguments)]
    pub async fn db_query(
        pool: &ArangoPool,
        config: &crate::config::HadesConfig,
        text: &str,
        limit: u32,
        collection: Option<&str>,
        hybrid: Option<bool>,
        rerank: bool,
        structural: bool,
        figure_limit: u32,
    ) -> Result<Value, HandlerError> {
        use crate::persephone::embedding::EmbeddingClient;

        if rerank {
            return Err(HandlerError::InvalidParameter {
                name: "rerank".into(),
                reason: "cross-encoder reranking is not available; use hybrid \
                         and/or structural instead"
                    .into(),
            });
        }

        let _limit = super::validated_query_limit(Some(limit))?;
        if figure_limit > super::MAX_FIGURE_LIMIT {
            return Err(HandlerError::InvalidParameter {
                name: "figure_limit".into(),
                reason: format!(
                    "must be 0..={}, got {figure_limit}; 0 turns the figures list off",
                    super::MAX_FIGURE_LIMIT
                ),
            });
        }
        if text.len() > 64 * 1024 {
            return Err(HandlerError::InvalidParameter {
                name: "text".into(),
                reason: "search text exceeds 64 KiB".into(),
            });
        }
        let admission = std::sync::Arc::new(
            super::SEARCH_BYTES
                .try_acquire_many(super::SEARCH_RESERVATION_BYTES)
                .map_err(|_| HandlerError::SearchOverloaded)?,
        );

        // 1. Resolve the collection profile.
        //
        // Deliberately does NOT read `HADES_DEFAULT_COLLECTION`. This handler is
        // shared with the daemon and the MCP server, where a process-wide
        // environment variable would apply one operator's shell setting to every
        // database and every agent: a `db_query` against a document database
        // would silently search `codebase_*` collections that do not exist there
        // and return `result_count: 0` as a success. The CLI resolves the
        // variable before dispatching, which is the only surface it belongs to.
        let (profile_name, profile) = resolve_query_profile(collection, None)?;

        // The selected database chooses its model. Missing/corrupt profile
        // metadata and unavailable verification never fall back to global Jina.
        if crate::embedding_profile::admission::is_managed(pool)
            .await
            .map_err(|source| HandlerError::Query {
                context: "cannot determine database embedding policy".into(),
                source,
            })?
        {
            // Only an explicit `true` is refused: an omitted `hybrid` is plain
            // here, the one ranking a managed database supports (s20).
            if profile.metadata != "documents" || hybrid == Some(true) || structural {
                return Err(HandlerError::InvalidParameter {
                    name: "collection/hybrid/structural".into(),
                    reason: "model-bound search currently supports document passages and exact cosine ranking only; code, hybrid and structural search are unavailable".into(),
                });
            }
            let catalog = config.registered_providers.as_ref()
                .ok_or_else(|| HandlerError::ServiceError(
                    "model-bound search requires registered_providers in installation configuration; the legacy embedding endpoint is not a verified provider".into()))?
                .catalog().map_err(|e| HandlerError::ServiceError(e.to_string()))?;
            let documents =
                crate::pipeline::profiled_documents::ProfiledDocuments::connect_retaining(
                    pool.clone(),
                    &catalog,
                    admission.clone(),
                )
                .await
                .map_err(|e| HandlerError::ServiceError(e.to_string()))?;
            let result = documents
                .search_retaining(text, limit as usize, MAX_SCANNED_EMBEDDINGS, admission)
                .await
                .map_err(|e| HandlerError::ServiceError(e.to_string()))?;
            return Ok(json!({
                "query": text, "collection": profile_name,
                "model": result.binding.model, "dimension": result.binding.dimension,
                "result_count": result.items.len(), "results": result.items,
                "scanned": result.scanned, "embedding_profile_state": "ready",
                "embedding_binding": result.binding,
                "hybrid_applied": false,
                "structural_applied": false, "structural_reason": "not_requested",
                // s15/g6 design section 9: the managed path stores no figures
                // yet. The state names why the list is empty, so an agent does
                // not read it as "no picture matched".
                "figures": [], "figure_count": 0,
                "figures_state": "unsupported_profile",
            }));
        }

        // The legacy path supports the hybrid rerank, so an omitted `hybrid`
        // takes it (s20). The response says which ranking ran.
        let hybrid = hybrid.unwrap_or(true);

        // 2. Embed the query text with the adapter this profile's corpus was
        //    embedded with. The adapters do not share a vector space, so a
        //    mismatch is not a small loss: searching a `code` corpus with
        //    `retrieval.query` cut top-versus-median separation from 0.2132 to
        //    0.1405 on this repository's own graph and put an unrelated
        //    assertion at rank one. For documents the task stays
        //    `retrieval.query`, because that adapter is asymmetric and
        //    embedding a query as a passage measurably degrades retrieval.
        let client = EmbeddingClient::connect_at(&config.embedding.service.socket)
            .await
            .map_err(|e| {
                HandlerError::ServiceError(format!(
                    "failed to connect to embedding service — is it running? {e}"
                ))
            })?;
        let client = client
            .with_response_limit(256 * 1024)
            .map_err(|e| HandlerError::ServiceError(e.to_string()))?;
        let embed_result = client
            .embed(&[text.to_string()], profile.query_task, None)
            .await
            .map_err(|e| HandlerError::ServiceError(format!("failed to embed query text: {e}")))?;
        let query_vec = embed_result.embeddings.first().ok_or_else(|| {
            HandlerError::ServiceError("embedder returned empty embeddings array".into())
        })?;
        tracing::info!(
            dimension = embed_result.dimension,
            model = %embed_result.model,
            duration_ms = embed_result.duration_ms,
            "embedded query"
        );

        // Exact streaming scan: the row cap is a work budget, not a memory estimate.
        let fk = profile.foreign_key;
        let fetch_aql = format!(
            "FOR emb IN @@embeddings RETURN {{ chunk_key: emb.chunk_key, \
             {fk}: emb.{fk}, model: emb.model, dimension: emb.dimension, embedding: emb.embedding }}"
        );
        let limits = query::FoldLimits {
            batch_size: 4,
            response_bytes: 256 * 1024,
            max_rows: MAX_SCANNED_EMBEDDINGS,
            server_memory_bytes: 32 * 1024 * 1024,
        };
        let top = crate::retrieval::TopK::new(
            query_vec.clone(),
            embed_result.model.clone(),
            fk,
            limit as usize,
        )
        .map_err(|source| HandlerError::Query {
            context: "invalid query embedding".into(),
            source,
        })?;
        let top = query::query_fold(
            pool,
            &fetch_aql,
            json!({"@embeddings": profile.embeddings}),
            limits,
            top,
            |top, row| top.insert(row),
            admission.clone(),
        )
        .await
        .map_err(|source| HandlerError::Query {
            context: "bounded vector search failed".into(),
            source,
        })?;
        let items = top.into_items();

        let mut results: Vec<Value> = if items.is_empty() {
            Vec::new()
        } else {
            let detail_aql = format!(
                "FOR item IN @items \
                     LET chunk = DOCUMENT(CONCAT(@chunks_col, '/', item.chunk_key)) \
                     LET meta = DOCUMENT(CONCAT(@metadata_col, '/', item.parent_key)) \
                     RETURN {{ \
                         parent_key: item.parent_key, \
                         {fk}: item.parent_key, \
                         text: chunk.text, \
                         chunk_index: chunk.chunk_index, \
                         total_chunks: chunk.total_chunks, \
                         title: meta.title, \
                         external_id: meta.external_id, \
                         score: item.score \
                     }}"
            );
            let detail_bind = json!({
                "chunks_col": profile.chunks,
                "metadata_col": profile.metadata,
                "items": items,
            });

            let (results, _) = query::query_fold(
                pool,
                &detail_aql,
                detail_bind,
                query::FoldLimits {
                    max_rows: u64::from(limit),
                    // A valid detail row may use the full result budget.
                    // One row per page leaves bounded cursor-envelope headroom.
                    batch_size: 1,
                    response_bytes: 1024 * 1024 + 64 * 1024,
                    ..limits
                },
                (Vec::new(), 0_usize),
                |(rows, bytes), row| {
                    let size = serde_json::to_vec(&row)?.len();
                    *bytes = bytes
                        .checked_add(size)
                        .filter(|n| *n <= 1024 * 1024)
                        .ok_or_else(|| {
                            crate::db::ArangoError::Request(
                                "search result byte budget exceeded".into(),
                            )
                        })?;
                    rows.push(row);
                    Ok(())
                },
                admission.clone(),
            )
            .await
            .map_err(|source| HandlerError::Query {
                context: "bounded result retrieval failed".into(),
                source,
            })?;
            results
        };

        // 6. Optional reranking passes.
        // Whether keyword scoring ran, not whether it was asked for: an empty
        // result or a query with no usable terms is reported as plain.
        let mut hybrid_applied = false;
        if hybrid && !results.is_empty() {
            (results, hybrid_applied) = hybrid_rerank(text, results);
        }
        let structural_reason = if !structural {
            Some("not_requested")
        } else if results.is_empty() {
            Some("no_results")
        } else {
            let (ranked, reason) =
                structural_rerank(pool, profile.metadata, &results, admission.clone()).await?;
            results = ranked;
            reason
        };

        // 7. Figures, ranked by the same query vector. Hybrid and structural
        //    above touched `results` only: a picture has no passage text to
        //    match terms against, so it keeps its vector score (s15/g6).
        //
        //    Figures never cost the passages (g6 anti-goal: the s14 text
        //    scores do not drop). Any failure in this part, from the probes
        //    through the join, is reported beside the unchanged `results` as
        //    `figures_state: "failed"` with the cause, never as a failed search.
        //    Running out of the request's time limit is one such failure.
        let encoded = |v: &Vec<Value>| {
            serde_json::to_vec(v)
                .map(|b| b.len())
                .map_err(|e| HandlerError::ServiceError(e.to_string()))
        };
        let results_bytes = encoded(&results)?;
        if results_bytes > 1024 * 1024 {
            return Err(HandlerError::InvalidParameter {
                name: "limit".into(),
                reason: "search result byte budget exceeded; request fewer results".into(),
            });
        }
        let scanned = if figure_limit == 0 {
            FigureOutcome::Off
        } else {
            match (profile.figures, profile.figure_embeddings) {
                (Some(figures_col), Some(vectors_col)) => {
                    let scan = FigureScan {
                        figures_col,
                        vectors_col,
                        metadata_col: profile.metadata,
                        query: query_vec,
                        model: &embed_result.model,
                        limit: figure_limit,
                        limits,
                    };
                    // The passages are finished. Bound the figures by what the
                    // transport's timeout leaves, so a slow scan costs the
                    // figures and not the whole response.
                    let budget = figure_budget(
                        super::REQUEST_DEADLINE.try_with(|deadline| *deadline).ok(),
                        tokio::time::Instant::now(),
                    );
                    within_figure_budget(budget, async {
                        match rank_figures(pool, scan, admission.clone()).await {
                            Ok(Some(figures)) => {
                                // One budget for everything the response carries;
                                // past it, the figures go and the passages stay.
                                match encoded(&figures) {
                                    Ok(n) if results_bytes + n <= 1024 * 1024 => {
                                        FigureOutcome::Ok(figures)
                                    }
                                    Ok(_) => FigureOutcome::Failed(
                                        "figures would push the search past its 1 MiB result \
                                     budget; request fewer results or a smaller figure_limit"
                                            .into(),
                                    ),
                                    Err(e) => FigureOutcome::Failed(error_chain(&e)),
                                }
                            }
                            Ok(None) => FigureOutcome::Absent,
                            Err(e) => FigureOutcome::Failed(error_chain(&e)),
                        }
                    })
                    .await
                }
                // The codebase profile stores no figures.
                _ => FigureOutcome::Absent,
            }
        };
        let (figures, figures_state, figures_error) = match scanned {
            FigureOutcome::Off => (Vec::new(), "off", None),
            FigureOutcome::Absent => (Vec::new(), "absent", None),
            FigureOutcome::Ok(figures) => (figures, "ok", None),
            FigureOutcome::Failed(error) => {
                tracing::warn!(
                    database = %pool.database(),
                    error = %error,
                    "figure search failed; returning passages without figures"
                );
                (Vec::new(), "failed", Some(error))
            }
        };

        let mut response = json!({
            "query": text,
            "collection": profile_name,
            "model": embed_result.model,
            "dimension": embed_result.dimension,
            "embedding_profile_state": "legacy_unverified",
            "result_count": results.len(),
            "results": results,
            "hybrid_applied": hybrid_applied,
            "structural_applied": structural_reason.is_none(),
            "structural_reason": structural_reason,
            "figure_count": figures.len(),
            "figures": figures,
            "figures_state": figures_state,
        });
        if let Some(error) = figures_error {
            response["figures_error"] = json!(error);
        }
        Ok(response)
    }

    /// How long the figure phase may run: what is left before `deadline`, less
    /// [`super::FIGURE_DEADLINE_MARGIN`] for building the response. `None`
    /// without a deadline (no transport timeout to beat), and zero once the
    /// margin is reached, so a late phase stops at its first wait.
    pub(super) fn figure_budget(
        deadline: Option<tokio::time::Instant>,
        now: tokio::time::Instant,
    ) -> Option<std::time::Duration> {
        deadline.map(|deadline| {
            deadline
                .saturating_duration_since(now)
                .saturating_sub(super::FIGURE_DEADLINE_MARGIN)
        })
    }

    /// Run the figure phase within `budget`, turning an expiry into a
    /// `failed` outcome so the finished passages still go back (s15/g6).
    ///
    /// Dropping the scan at the expiry is safe: it holds only reads, and a
    /// server-side cursor it leaves open expires on the cursor's own TTL.
    pub(super) async fn within_figure_budget(
        budget: Option<std::time::Duration>,
        scan: impl std::future::Future<Output = FigureOutcome>,
    ) -> FigureOutcome {
        let Some(budget) = budget else {
            return scan.await;
        };
        match tokio::time::timeout(budget, scan).await {
            Ok(outcome) => outcome,
            Err(_) => FigureOutcome::Failed(format!(
                "the figure search ran out of time: it had {} ms of the request's time \
                 limit left after the passages, which are complete",
                budget.as_millis()
            )),
        }
    }

    /// What the figures part of a legacy search came to. Each maps to one
    /// `figures_state` value, so an agent can tell "nothing matched" (`ok`
    /// with `[]`) from "this database has no figures" (`absent`), "you asked
    /// for none" (`off`) and "the figures part broke" (`failed`).
    pub(super) enum FigureOutcome {
        Off,
        Absent,
        Ok(Vec<Value>),
        Failed(String),
    }

    /// An error and every source under it, because `HandlerError::Query`
    /// prints only its context and `figures_error` must name the cause.
    fn error_chain(error: &dyn std::error::Error) -> String {
        let mut message = error.to_string();
        let mut source = error.source();
        while let Some(cause) = source {
            message.push_str(": ");
            message.push_str(&cause.to_string());
            source = cause.source();
        }
        message
    }

    /// What one figure scan reads and how far it may go.
    struct FigureScan<'a> {
        figures_col: &'static str,
        vectors_col: &'static str,
        metadata_col: &'static str,
        query: &'a [f32],
        model: &'a str,
        limit: u32,
        limits: query::FoldLimits,
    }

    /// Whether `name` exists, from the collection's own properties response.
    ///
    /// Only 404 with 1203 (data source not found) means absent, as in
    /// `embedding_profile::admission::is_managed`; any other failure is an
    /// error, never a quiet "no figures". It takes the writer route that
    /// `is_managed` already takes on every search, so a proxy-only deployment
    /// sees no new kind of request.
    async fn collection_exists(pool: &ArangoPool, name: &str) -> Result<bool, HandlerError> {
        let client = pool
            .writer()
            .clone()
            .with_response_limit(64 * 1024)
            .map_err(|source| HandlerError::Query {
                context: "cannot check figure collections".into(),
                source,
            })?;
        match client.get(&format!("collection/{name}/properties")).await {
            Ok(_) => Ok(true),
            Err(crate::db::ArangoError::Api {
                status: 404,
                error_num: 1203,
                ..
            }) => Ok(false),
            Err(source) => Err(HandlerError::Query {
                context: format!("cannot check figure collection '{name}'"),
                source,
            }),
        }
    }

    /// Rank stored figure vectors against the query vector and join each hit
    /// to its figure row and its document's `source_rel` (s15/g6 design 7).
    ///
    /// `None` means a figure collection is absent: a database ingested before
    /// s15 has neither, and its search lists no figures. The scan reuses `TopK` and the text
    /// scan's fold limits and admission, so it is bounded and validated the
    /// same way: the fetch names `figure_key` `chunk_key`, which is the row
    /// shape `TopK::insert` checks, and a vector from another model fails the
    /// search by name exactly as a text vector would.
    async fn rank_figures(
        pool: &ArangoPool,
        scan: FigureScan<'_>,
        admission: std::sync::Arc<tokio::sync::SemaphorePermit<'static>>,
    ) -> Result<Option<Vec<Value>>, HandlerError> {
        if !collection_exists(pool, scan.vectors_col).await?
            || !collection_exists(pool, scan.figures_col).await?
        {
            return Ok(None);
        }
        // Design section 4 names the field `parent_key` on every
        // `figure_embeddings` row, whatever the profile's foreign key is.
        let fetch_aql = "FOR emb IN @@embeddings RETURN { chunk_key: emb.figure_key, \
             parent_key: emb.parent_key, model: emb.model, dimension: emb.dimension, \
             embedding: emb.embedding }";
        let top = crate::retrieval::TopK::new(
            scan.query.to_vec(),
            scan.model.to_string(),
            "parent_key",
            scan.limit as usize,
        )
        .map_err(|source| HandlerError::Query {
            context: "invalid query embedding".into(),
            source,
        })?;
        let top = query::query_fold(
            pool,
            fetch_aql,
            json!({"@embeddings": scan.vectors_col}),
            scan.limits,
            top,
            |top, row| top.insert(row),
            admission.clone(),
        )
        .await
        .map_err(|source| HandlerError::Query {
            context: "bounded figure search failed".into(),
            source,
        })?;
        let items = top.into_items();
        if items.is_empty() {
            return Ok(Some(Vec::new()));
        }
        // Network agents see `source_rel`, never the absolute `source_path`
        // (design section 8). OCR text is cut to 500 characters: enough to
        // tell a chart from a sign, without a scanned page of text riding
        // along in every search. A vector whose figure row is gone is not
        // listed, because `db_figure` could only refuse its key.
        let detail_aql = "FOR item IN @items \
                 LET fig = DOCUMENT(CONCAT(@figures_col, '/', item.chunk_key)) \
                 FILTER fig != null \
                 LET meta = DOCUMENT(CONCAT(@metadata_col, '/', item.parent_key)) \
                 RETURN { \
                     figure_key: item.chunk_key, \
                     parent_key: item.parent_key, \
                     kind: fig.kind, \
                     page_no: fig.page_no, \
                     class_name: fig.class_name, \
                     caption: fig.caption, \
                     ocr_text: IS_STRING(fig.ocr_text) ? SUBSTRING(fig.ocr_text, 0, 500) : null, \
                     chunk_key: fig.chunk_key, \
                     source_rel: meta.source_rel, \
                     openable: fig.kind == 'file' OR (IS_STRING(meta.content_hash) AND meta.content_hash != ''), \
                     not_openable: (fig.kind == 'file' OR (IS_STRING(meta.content_hash) AND meta.content_hash != '')) ? null : 'no_content_hash', \
                     score: item.score \
                 }";
        let (mut figures, _) = query::query_fold(
            pool,
            detail_aql,
            json!({
                "figures_col": scan.figures_col,
                "metadata_col": scan.metadata_col,
                "items": items,
            }),
            query::FoldLimits {
                max_rows: u64::from(scan.limit),
                batch_size: 1,
                response_bytes: 1024 * 1024 + 64 * 1024,
                ..scan.limits
            },
            (Vec::new(), 0_usize),
            |(rows, bytes), row| {
                let size = serde_json::to_vec(&row)?.len();
                *bytes = bytes
                    .checked_add(size)
                    .filter(|n| *n <= 1024 * 1024)
                    .ok_or_else(|| {
                        crate::db::ArangoError::Request("search result byte budget exceeded".into())
                    })?;
                rows.push(row);
                Ok(())
            },
            admission,
        )
        .await
        .map_err(|source| HandlerError::Query {
            context: "bounded figure retrieval failed".into(),
            source,
        })?;
        // The AQL above passes `meta.source_rel` through as stored. Checked
        // here, after the fold, so the rule lives in one Rust helper shared
        // with `db_figure` rather than a second copy in AQL. Dropping a value
        // only shrinks a row, so the byte budget the fold enforced still holds.
        for figure in &mut figures {
            if let Some(row) = figure.as_object_mut() {
                let safe = safe_source_rel(row.get("source_rel").unwrap_or(&Value::Null));
                row.insert("source_rel".into(), safe);
            }
        }
        Ok(Some(figures))
    }

    // ── Search scoring helpers ────────────────────────────────────────
    //
    // `cosine_similarity` already lives in this module (used by the
    // graph-embedding handlers), so the search path reuses it rather than
    // carrying a second copy.

    /// Element-wise mean of a set of vectors.
    fn compute_centroid(vecs: &[&Vec<f32>]) -> Vec<f32> {
        if vecs.is_empty() {
            return Vec::new();
        }
        let dim = vecs[0].len();
        let n = vecs.len() as f32;
        let mut centroid = vec![0.0f32; dim];
        for v in vecs {
            for (i, val) in v.iter().enumerate() {
                if i < dim {
                    centroid[i] += val;
                }
            }
        }
        for c in &mut centroid {
            *c /= n;
        }
        centroid
    }

    /// Tokenize into lowercase terms, dropping tokens shorter than 2 chars.
    fn tokenize(text: &str) -> Vec<String> {
        text.split(|c: char| !c.is_alphanumeric() && c != '-')
            .filter(|w| w.len() >= 2)
            .map(|w| w.to_lowercase())
            .collect()
    }

    /// Fraction of unique query terms present in the text.
    fn keyword_tf_score(query_terms: &[String], text: &str) -> f64 {
        use std::collections::HashSet;

        let text_lower = text.to_lowercase();
        let text_terms: HashSet<&str> = text_lower
            .split(|c: char| !c.is_alphanumeric() && c != '-')
            .filter(|w| w.len() >= 2)
            .collect();

        let unique_terms: HashSet<&str> = query_terms.iter().map(|s| s.as_str()).collect();
        if unique_terms.is_empty() {
            return 0.0;
        }

        let matches = unique_terms
            .iter()
            .filter(|qt| text_terms.contains(*qt))
            .count();
        matches as f64 / unique_terms.len() as f64
    }

    /// Blend vector similarity with keyword term coverage:
    /// `0.7 * vector + 0.3 * keyword`, then re-sort.
    ///
    /// The flag says whether any scoring ran. A query with no usable terms
    /// leaves the vector order alone, and `hybrid_applied` must then say so
    /// rather than echo what was asked for (PR 277 review).
    fn hybrid_rerank(query_text: &str, mut results: Vec<Value>) -> (Vec<Value>, bool) {
        let query_terms = tokenize(query_text);
        if query_terms.is_empty() {
            return (results, false);
        }

        for result in &mut results {
            let vector_score = result["score"].as_f64().unwrap_or(0.0);
            let text = result["text"].as_str().unwrap_or("");
            let keyword_score = keyword_tf_score(&query_terms, text);

            result["vector_score"] = json!(vector_score);
            result["keyword_score"] = json!(keyword_score);
            result["score"] = json!(0.7 * vector_score + 0.3 * keyword_score);
        }

        results.sort_by(|a, b| {
            let sa = a["score"].as_f64().unwrap_or(0.0);
            let sb = b["score"].as_f64().unwrap_or(0.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        (results, true)
    }

    /// Blend search scores with RGCN structural-embedding similarity.
    ///
    /// Builds a centroid from the top-3 results that carry a structural
    /// embedding, scores every result against it, and blends
    /// `0.7 * current + 0.3 * structural`. Degrades to a no-op when the
    /// graph has no structural embeddings or their dimensions disagree.
    async fn structural_rerank(
        pool: &ArangoPool,
        metadata_col: &str,
        results: &[Value],
        admission: std::sync::Arc<tokio::sync::SemaphorePermit<'static>>,
    ) -> Result<(Vec<Value>, Option<&'static str>), HandlerError> {
        use std::collections::HashMap;

        let parent_keys: Vec<&str> = results
            .iter()
            .filter_map(|r| r.get("parent_key").and_then(|v| v.as_str()))
            .collect();

        if parent_keys.is_empty() {
            return Ok((results.to_vec(), Some("no_parent_keys")));
        }

        let aql = "FOR key IN @keys \
                   LET doc = DOCUMENT(CONCAT(@col, '/', key)) \
                   RETURN { _key: key, structural_embedding: doc.structural_embedding }";
        let bind = json!({ "keys": parent_keys, "col": metadata_col });

        let emb_map: HashMap<String, Vec<f32>> = query::query_fold(
            pool,
            aql,
            bind,
            query::FoldLimits {
                batch_size: 4,
                response_bytes: 256 * 1024,
                max_rows: results.len() as u64,
                server_memory_bytes: 32 * 1024 * 1024,
            },
            HashMap::new(),
            |map, doc| {
                if doc["structural_embedding"].is_null() {
                    return Ok(());
                }
                let invalid = || {
                    crate::db::ArangoError::Request(
                        "invalid structural embedding; retrain the corpus".into(),
                    )
                };
                let key = doc["_key"]
                    .as_str()
                    .filter(|key| key.len() <= 254)
                    .ok_or_else(invalid)?;
                let arr = doc["structural_embedding"]
                    .as_array()
                    .filter(|arr| !arr.is_empty() && arr.len() <= 2048)
                    .ok_or_else(invalid)?;
                let vec = arr
                    .iter()
                    .map(|value| {
                        value
                            .as_f64()
                            .filter(|value| value.is_finite() && (*value as f32).is_finite())
                            .map(|value| value as f32)
                            .ok_or_else(invalid)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                map.insert(key.to_string(), vec);
                Ok(())
            },
            admission,
        )
        .await
        .map_err(|source| HandlerError::Query {
            context: "bounded structural retrieval failed".into(),
            source,
        })?;

        if emb_map.is_empty() {
            tracing::info!("no structural embeddings found, skipping structural fusion");
            return Ok((results.to_vec(), Some("no_structural_embeddings")));
        }

        let top_vecs: Vec<&Vec<f32>> = results
            .iter()
            .filter_map(|r| {
                let key = r.get("parent_key").and_then(|v| v.as_str())?;
                emb_map.get(key)
            })
            .take(3)
            .collect();

        if top_vecs.is_empty() {
            return Ok((results.to_vec(), Some("no_centroid_sources")));
        }

        let expected_dim = top_vecs[0].len();
        if top_vecs.iter().any(|v| v.len() != expected_dim) {
            tracing::info!("mismatched structural embedding dimensions, skipping fusion");
            return Ok((results.to_vec(), Some("dimension_mismatch")));
        }

        let centroid = compute_centroid(&top_vecs);

        let mut fused: Vec<Value> = results
            .iter()
            .map(|r| {
                let mut r = r.clone();
                let current_score = r["score"].as_f64().unwrap_or(0.0);
                let key = r.get("parent_key").and_then(|v| v.as_str()).unwrap_or("");

                let structural_sim = emb_map
                    .get(key)
                    .filter(|emb| emb.len() == expected_dim)
                    .map(|emb| cosine_similarity(&centroid, emb) as f64)
                    .unwrap_or(0.0);

                r["structural_score"] = json!(structural_sim);
                r["score"] = json!(0.7 * current_score + 0.3 * structural_sim);
                r
            })
            .collect();

        fused.sort_by(|a, b| {
            let sa = a["score"].as_f64().unwrap_or(0.0);
            let sb = b["score"].as_f64().unwrap_or(0.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        tracing::info!(
            structural_embeddings = emb_map.len(),
            centroid_sources = top_vecs.len(),
            "structural fusion applied"
        );

        Ok((fused, None))
    }

    // ── Embedding handlers ────────────────────────────────────────────

    /// Embed a single text via the gRPC embedding service.
    pub async fn embed_text(
        config: &crate::config::HadesConfig,
        text: &str,
    ) -> Result<Value, HandlerError> {
        use crate::persephone::embedding::EmbeddingClient;

        let client = EmbeddingClient::connect_at(&config.embedding.service.socket)
            .await
            .map_err(|e| HandlerError::ServiceError(e.to_string()))?;
        let result = client
            .embed(&[text.to_string()], "retrieval.passage", None)
            .await
            .map_err(|e| HandlerError::ServiceError(e.to_string()))?;

        let embedding = result.embeddings.first().ok_or_else(|| {
            HandlerError::ServiceError("embedder returned empty embeddings array".into())
        })?;
        let preview_len = 10.min(embedding.len());
        let text_preview: String = if text.chars().count() > 100 {
            let mut s: String = text.chars().take(100).collect();
            s.push_str("...");
            s
        } else {
            text.to_string()
        };

        Ok(json!({
            "text": text_preview,
            "dimension": result.dimension,
            "model": result.model,
            "embedding": embedding,
            "embedding_preview": &embedding[..preview_len],
            "embedding_truncated": embedding.len() > preview_len,
            "duration_ms": result.duration_ms,
        }))
    }

    // ── Smell & compliance handlers ──────────────────────────────────

    /// Source file extensions to scan.
    const SOURCE_EXTENSIONS: &[&str] = &[
        ".py", ".rs", ".cu", ".cpp", ".c", ".ts", ".js", ".toml", ".yaml", ".yml", ".sh", ".bash",
        ".md", ".txt", ".json",
    ];

    /// Allowed enforcement types for compliance edges.
    ///
    /// Stays as a hardcoded validator: these are the *enforcement
    /// semantics* the framework supports, not the per-smell tier
    /// classification (which is now read from each smell_spec
    /// document's `tier` field).
    const ALLOWED_ENFORCEMENT: &[&str] = &[
        "static",
        "behavioral",
        "architectural",
        "review",
        "documentation",
    ];

    pub(crate) fn comment_prefixes(ext: &str) -> &'static [&'static str] {
        match ext {
            ".py" | ".toml" | ".yaml" | ".yml" | ".sh" | ".bash" => &["#"],
            ".rs" => &["//", "///", "//!"],
            ".cu" | ".cpp" | ".c" | ".ts" | ".js" => &["//"],
            _ => &["#", "//"],
        }
    }

    pub(crate) fn is_comment_line(line: &str, ext: &str) -> bool {
        let stripped = line.trim_start();
        for prefix in comment_prefixes(ext) {
            if stripped.starts_with(prefix) {
                return true;
            }
        }
        false
    }

    /// Collect source files under a path, filtering hidden dirs and noise.
    /// Collect source files under a path, filtering hidden dirs and noise.
    ///
    /// Returns `Err` if the initial path does not exist or is unreadable.
    fn collect_source_files(
        path: &std::path::Path,
    ) -> Result<Vec<std::path::PathBuf>, std::io::Error> {
        if !path.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("path does not exist: {}", path.display()),
            ));
        }

        let mut files = Vec::new();
        if path.is_file() {
            files.push(path.to_path_buf());
            return Ok(files);
        }

        fn walk(
            dir: &std::path::Path,
            files: &mut Vec<std::path::PathBuf>,
        ) -> Result<(), std::io::Error> {
            let entries = std::fs::read_dir(dir)?;
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                // Skip hidden dirs, __pycache__, Acheron
                if name_str.starts_with('.') || name_str == "__pycache__" || name_str == "Acheron" {
                    continue;
                }
                if path.is_dir() {
                    // Subdirectory read errors are non-fatal — skip and continue.
                    let _ = walk(&path, files);
                } else if path.is_file()
                    && let Some(ext) = path.extension().and_then(|e| e.to_str())
                {
                    let dot_ext = format!(".{ext}");
                    if SOURCE_EXTENSIONS.contains(&dot_ext.as_str()) {
                        files.push(path);
                    }
                }
            }
            Ok(())
        }

        walk(path, &mut files)?;
        files.sort();
        Ok(files)
    }

    /// Extract CS-NN references from comment lines in a source file.
    fn extract_cs_refs(path: &std::path::Path) -> std::collections::HashMap<String, Vec<usize>> {
        use regex::Regex;
        use std::sync::LazyLock;

        static CS_REF_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bCS-(\d+)\b").unwrap());

        let mut refs = std::collections::HashMap::new();
        let content = match std::fs::read_to_string(path) {
            Ok(c) => c,
            Err(_) => return refs,
        };

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{e}"))
            .unwrap_or_default();

        for (line_no, line) in content.lines().enumerate() {
            if !is_comment_line(line, &ext) {
                continue;
            }
            for cap in CS_REF_RE.captures_iter(line) {
                let cs_id = format!("CS-{}", &cap[1]);
                refs.entry(cs_id).or_insert_with(Vec::new).push(line_no + 1);
            }
        }
        refs
    }

    /// Convert "CS-32" → "smell-032-" prefix for AQL LEFT match.
    pub(crate) fn smell_key_prefix(cs_number: &str) -> Option<String> {
        use regex::Regex;
        use std::sync::LazyLock;

        static CS_NUM_RE: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"(?i)^CS-(\d+)$").unwrap());

        CS_NUM_RE.captures(cs_number).and_then(|cap| {
            cap[1]
                .parse::<u32>()
                .ok()
                .map(|num| format!("smell-{num:03}-"))
        })
    }

    pub(crate) fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let mag_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mag_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if mag_a == 0.0 || mag_b == 0.0 {
            return 0.0;
        }
        dot / (mag_a * mag_b)
    }

    /// Generate read-lookup candidates, preferring the canonical root-scoped key.
    /// Legacy relative-path and basename shapes remain fallback candidates.
    /// Single-file verification tries ancestor root namespaces because its
    /// original ingest root is not available in the invocation.
    pub(crate) fn candidate_doc_keys(
        scan_root: &std::path::Path,
        path: &std::path::Path,
    ) -> Vec<String> {
        use crate::db::keys;

        let mut keys: Vec<String> = Vec::new();

        // Modern root-scoped identity first. Legacy candidates are read-only
        // compatibility hints, never keys for new graph writes.
        let root = scan_root
            .canonicalize()
            .unwrap_or_else(|_| scan_root.to_path_buf());
        let file = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        if let Ok(relative) = file.strip_prefix(&root) {
            if !relative.as_os_str().is_empty() {
                keys.push(keys::scoped_file_key(
                    &root.to_string_lossy(),
                    &relative.to_string_lossy(),
                ));
                keys.push(keys::legacy_file_key(&relative.to_string_lossy()));
            } else {
                for parent in file.ancestors().skip(1) {
                    if let Ok(relative) = file.strip_prefix(parent) {
                        keys.push(keys::scoped_file_key(
                            &parent.to_string_lossy(),
                            &relative.to_string_lossy(),
                        ));
                        keys.push(keys::legacy_file_key(&relative.to_string_lossy()));
                    }
                }
            }
        }

        // Basename-derived fallbacks (legacy / heuristic keys).
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if stem.is_empty() {
            return keys;
        }
        let ext_label = path.extension().and_then(|e| e.to_str()).unwrap_or("");

        keys.push(stem.clone());
        if !ext_label.is_empty() {
            keys.push(format!("{stem}-{ext_label}"));
        }
        // underscore → dash variant
        let dashed = stem.replace('_', "-");
        if dashed != stem {
            keys.push(dashed.clone());
            if !ext_label.is_empty() {
                keys.push(format!("{dashed}-{ext_label}"));
            }
        }
        keys
    }

    /// `hades smell check PATH` — scan source files for forbidden patterns.
    pub async fn smell_check(
        pool: &ArangoPool,
        path: &str,
        verbose: bool,
    ) -> Result<Value, HandlerError> {
        use crate::db::query::{self, ExecutionTarget};

        // Load smells with forbidden patterns from the graph.
        // The `tier` field comes from the document itself — no hardcoded
        // ID-to-tier mapping. Smells without a `tier` field default to
        // "unknown" at the consumer.
        let aql = r#"
            FOR doc IN smell_specs
                FILTER doc.forbidden_patterns != null AND LENGTH(doc.forbidden_patterns) > 0
                RETURN {
                    _key: doc._key,
                    smell_id: doc.smell_id,
                    name: doc.name,
                    tier: doc.tier,
                    forbidden_patterns: doc.forbidden_patterns,
                    scope: doc.scope
                }
        "#;
        let result = query::query(pool, aql, None, None, false, ExecutionTarget::Reader)
            .await
            .map_err(|e| HandlerError::Query {
                context: "failed to load smell definitions from collection 'smell_specs'".into(),
                source: e,
            })?;

        let smells = result.results;
        let smells_loaded = smells.len();

        // Collect source files.
        let scan_path = std::path::Path::new(path);
        let files =
            collect_source_files(scan_path).map_err(|e| HandlerError::InvalidParameter {
                name: "path".into(),
                reason: e.to_string(),
            })?;
        let files_checked = files.len();

        // Scan for forbidden patterns.
        let mut violations = Vec::new();
        let mut has_static_violation = false;

        for file in &files {
            let content = match std::fs::read_to_string(file) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let ext = file
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!(".{e}"))
                .unwrap_or_default();

            for smell in &smells {
                let patterns = match smell["forbidden_patterns"].as_array() {
                    Some(p) => p,
                    None => continue,
                };
                let smell_id = smell["smell_id"].as_i64();

                for (line_no, line) in content.lines().enumerate() {
                    // CS-13 violations are skipped in comment context
                    if smell_id == Some(13) && is_comment_line(line, &ext) {
                        continue;
                    }

                    for pattern in patterns {
                        let pat = match pattern.as_str() {
                            Some(p) => p,
                            None => continue,
                        };
                        if line.contains(pat) {
                            // Read tier directly from the smell document.
                            // Falls back to "unknown" if the document was
                            // authored without a tier field.
                            let tier = smell["tier"].as_str().unwrap_or("unknown");
                            if tier == "static" {
                                has_static_violation = true;
                            }

                            violations.push(json!({
                                "smell_key": smell["_key"],
                                "smell_id": smell_id,
                                "smell_name": smell["name"],
                                "tier": tier,
                                "file": file.display().to_string(),
                                "line": line_no + 1,
                                "pattern": pat,
                                "content": line.trim_end(),
                            }));
                        }
                    }
                }
            }
        }

        let violation_count = violations.len();
        let passed = !has_static_violation;

        let mut result = json!({
            "passed": passed,
            "violation_count": violation_count,
            "files_checked": files_checked,
            "smells_loaded": smells_loaded,
        });
        if verbose || !violations.is_empty() {
            result["violations"] = json!(violations);
        }
        Ok(result)
    }

    /// `hades smell verify PATH` — verify CS-NN references against graph.
    pub async fn smell_verify(
        pool: &ArangoPool,
        path: &str,
        claims: &[String],
    ) -> Result<Value, HandlerError> {
        use crate::db::query::{self, ExecutionTarget};

        // Build claims filter set — when non-empty, only these CS-NN refs are verified.
        let claims_filter: std::collections::HashSet<&str> =
            claims.iter().map(|s| s.as_str()).collect();

        let scan_path = std::path::Path::new(path);
        let files =
            collect_source_files(scan_path).map_err(|e| HandlerError::InvalidParameter {
                name: "path".into(),
                reason: e.to_string(),
            })?;

        // Extract all CS-NN refs from comment lines.
        let mut all_refs: Vec<(std::path::PathBuf, String, Vec<usize>)> = Vec::new();
        let mut unique_cs: std::collections::HashSet<String> = std::collections::HashSet::new();

        for file in &files {
            let refs = extract_cs_refs(file);
            for (cs_id, lines) in refs {
                // If claims filter is provided, skip refs not in the filter.
                if !claims_filter.is_empty() && !claims_filter.contains(cs_id.as_str()) {
                    continue;
                }
                unique_cs.insert(cs_id.clone());
                all_refs.push((file.clone(), cs_id, lines));
            }
        }

        // Batch-lookup smell nodes by CS number.
        let mut smell_map: std::collections::HashMap<String, Value> =
            std::collections::HashMap::new();
        for cs_id in &unique_cs {
            // Extract numeric part: "CS-32" → "32"
            let num_str = cs_id.strip_prefix("CS-").unwrap_or(cs_id);

            let aql = r#"
                FOR doc IN smell_specs
                    FILTER doc.smell_id == TO_NUMBER(@num) OR STARTS_WITH(doc.name, @prefix)
                    LIMIT 1
                    RETURN {_key: doc._key, _id: doc._id, smell_id: doc.smell_id, name: doc.name}
            "#;
            let bind_vars = json!({ "num": num_str, "prefix": format!("{cs_id}:") });
            let result = query::query(
                pool,
                aql,
                Some(&bind_vars),
                None,
                false,
                ExecutionTarget::Reader,
            )
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to look up smell for {cs_id}"),
                source: e,
            })?;

            if let Some(smell) = result.results.into_iter().next() {
                smell_map.insert(cs_id.clone(), smell);
            }
        }

        // The `verify` pass scans **files on disk** for CS-NN comments,
        // so the source of any matching compliance edge must be a file
        // document. In HADES's universal codebase ontology, files live
        // in `codebase_files`. We deliberately do NOT consult
        // `hades_schema`'s `compliance_edges.from_collections` here:
        // an edge from `codebase_symbols/foo` (a symbol) shouldn't
        // satisfy a CS claim authored in a file even if the file's
        // basename happens to be `foo`. File-on-disk verification is
        // file-collection-specific by design.
        const FILE_COLLECTION: &str = "codebase_files";

        // Verify compliance edges.
        let mut verified_refs = Vec::new();
        let mut missing_from_graph = Vec::new();
        let mut unlinked_claims = Vec::new();

        for (file, cs_id, lines) in &all_refs {
            let smell = match smell_map.get(cs_id) {
                Some(s) => s,
                None => {
                    missing_from_graph.push(json!({
                        "cs_id": cs_id,
                        "file": file.display().to_string(),
                        "lines": lines,
                        "reason": "smell node not found in graph",
                    }));
                    continue;
                }
            };

            let smell_id = smell["_id"].as_str().unwrap_or("");
            let candidate_keys = candidate_doc_keys(scan_path, file);

            // Build full `_from` candidates against the file
            // collection only. Other source collections may have
            // legitimate compliance edges (symbol-level claims,
            // memory-doc claims, etc.) but those aren't file-on-disk
            // claims and must not be matched here.
            let froms: Vec<String> = candidate_keys
                .iter()
                .map(|k| format!("{FILE_COLLECTION}/{k}"))
                .collect();

            let aql = r#"
                FOR e IN compliance_edges
                    FILTER e._to == @to AND e._from IN @froms
                    LIMIT 1
                    RETURN e
            "#;
            let bind_vars = json!({ "froms": froms, "to": smell_id });
            let result = query::query(
                pool,
                aql,
                Some(&bind_vars),
                None,
                false,
                ExecutionTarget::Reader,
            )
            .await
            .map_err(|e| HandlerError::Query {
                context: "failed to check compliance edge".into(),
                source: e,
            })?;
            let found_edge = result.results.into_iter().next();

            match found_edge {
                Some(edge) => {
                    verified_refs.push(json!({
                        "cs_id": cs_id,
                        "file": file.display().to_string(),
                        "lines": lines,
                        "smell_key": smell["_key"],
                        "smell_name": smell["name"],
                        "edge": {
                            "enforcement_type": edge["enforcement_type"],
                            "claim_summary": edge.get("summary").or(edge.get("claim_summary")),
                            "claiming_methods": edge.get("methods").or(edge.get("claiming_methods")),
                        },
                    }));
                }
                None => {
                    unlinked_claims.push(json!({
                        "cs_id": cs_id,
                        "file": file.display().to_string(),
                        "lines": lines,
                        "smell_key": smell["_key"],
                        "smell_name": smell["name"],
                        "reason": "no compliance edge",
                    }));
                }
            }
        }

        Ok(json!({
            "refs_found": all_refs.len(),
            "verified": verified_refs.len(),
            "missing": missing_from_graph.len(),
            "unlinked": unlinked_claims.len(),
            "verified_refs": verified_refs,
            "missing_from_graph": missing_from_graph,
            "unlinked_claims": unlinked_claims,
        }))
    }

    /// Read recorded file compliance associations without accessing the filesystem.
    pub async fn smell_stored_report(pool: &ArangoPool, path: &str) -> Result<Value, HandlerError> {
        if path.is_empty() || path.len() > 4096 {
            return Err(HandlerError::InvalidParameter {
                name: "path".into(),
                reason: "use an exact stored path or codebase_files ID of 1–4096 bytes".into(),
            });
        }
        // Exact database identity only: never canonicalize, stat, or read this input.
        // Include file IDs so identical relative paths across roots remain distinct.
        let aql = r#"
            LET exact_id = FIRST(
                FOR candidate IN codebase_files
                    FILTER candidate._id == @path
                    LIMIT 1
                    RETURN candidate._id
            )
            FOR f IN codebase_files
                FILTER exact_id != null ? f._id == exact_id : f.path == @path
                FOR e IN compliance_edges
                    FILTER e._from == f._id
                    FOR s IN smell_specs
                        FILTER s._id == e._to
                        SORT f._id, e._key
                        LIMIT 101
                        RETURN {file_id: f._id, edge_id: e._id, smell_id: s._id,
                                name: LEFT(TO_STRING(s.name), 256),
                                enforcement: LEFT(TO_STRING(e.enforcement_type), 64)}
        "#;
        let (mut rows, _) = query::query_fold(
            pool,
            aql,
            json!({"path": path}),
            query::FoldLimits {
                batch_size: 16,
                response_bytes: 256 * 1024,
                max_rows: 101,
                server_memory_bytes: 32 * 1024 * 1024,
            },
            (Vec::<Value>::new(), 0_usize),
            |(rows, bytes), row| {
                *bytes += row.to_string().len();
                if *bytes > 1024 * 1024 {
                    return Err(crate::db::ArangoError::Request(
                        "stored smell report exceeds byte limit".into(),
                    ));
                }
                rows.push(row);
                Ok(())
            },
            (),
        )
        .await
        .map_err(|source| HandlerError::Query {
            context: "failed to report recorded file smells".into(),
            source,
        })?;
        let truncated = rows.len() > 100;
        rows.truncate(100);
        Ok(
            json!({"path": path, "recorded_smells": rows, "truncated": truncated,
                  "source": "stored_graph"}),
        )
    }

    /// `hades smell report PATH` — combined check + verify + embedding probe.
    pub async fn smell_report(
        pool: &ArangoPool,
        config: &crate::config::HadesConfig,
        path: &str,
    ) -> Result<Value, HandlerError> {
        use crate::persephone::embedding::EmbeddingClient;

        crate::embedding_profile::admission::require_legacy(pool, "semantic smell report")
            .await
            .map_err(|e| HandlerError::ServiceError(e.to_string()))?;

        // Run check and verify.
        let check_result = smell_check(pool, path, true).await?;
        let verify_result = smell_verify(pool, path, &[]).await?;

        // Embedding probe for each verified ref.
        let client = EmbeddingClient::connect_at(&config.embedding.service.socket)
            .await
            .map_err(|e| HandlerError::ServiceError(format!("embedding connect: {e}")))?;
        let mut probes = Vec::new();

        if let Some(verified) = verify_result["verified_refs"].as_array() {
            for vref in verified {
                let cs_id = vref["cs_id"].as_str().unwrap_or("");
                let smell_name = vref["smell_name"].as_str().unwrap_or("");
                let file_path = vref["file"].as_str().unwrap_or("");

                // Read file text, truncated to 8000 chars.
                let file_text = match std::fs::read_to_string(file_path) {
                    Ok(text) => {
                        if text.chars().count() > 8000 {
                            text.chars().take(8000).collect::<String>()
                        } else {
                            text
                        }
                    }
                    Err(_) => {
                        probes.push(json!({
                            "cs_id": cs_id,
                            "smell_name": smell_name,
                            "file": file_path,
                            "error": "failed to read file",
                            "pass": null,
                        }));
                        continue;
                    }
                };

                // Embed both file text and smell name.
                match (
                    client.embed_one(&file_text, "retrieval.passage").await,
                    client.embed_one(smell_name, "retrieval.query").await,
                ) {
                    (Ok(file_emb), Ok(smell_emb)) => {
                        let sim = cosine_similarity(&file_emb, &smell_emb);
                        probes.push(json!({
                            "cs_id": cs_id,
                            "smell_name": smell_name,
                            "file": file_path,
                            "cosine_similarity": (sim * 10000.0).round() / 10000.0,
                            "pass": sim >= 0.5,
                        }));
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        probes.push(json!({
                            "cs_id": cs_id,
                            "smell_name": smell_name,
                            "file": file_path,
                            "error": e.to_string(),
                            "pass": null,
                        }));
                    }
                }
            }
        }

        let static_passed = check_result["passed"].as_bool().unwrap_or(true);
        let has_unlinked = verify_result["unlinked"].as_u64().unwrap_or(0) > 0;
        let has_missing = verify_result["missing"].as_u64().unwrap_or(0) > 0;
        // Required evidence must affirmatively pass. An unavailable probe has
        // pass:null and retains its error diagnostic; it is not evidence of compliance.
        let all_probes_passed = probes.iter().all(|p| p["pass"] == json!(true));
        let passed = static_passed && !has_missing && !has_unlinked && all_probes_passed;

        Ok(json!({
            "path": path,
            "passed": passed,
            "has_unlinked_claims": has_unlinked,
            "static_check": {
                "passed": check_result["passed"],
                "violations": check_result["violations"],
                "violation_count": check_result["violation_count"],
                "files_checked": check_result["files_checked"],
            },
            "ref_verification": {
                "refs_found": verify_result["refs_found"],
                "verified_refs": verify_result["verified_refs"],
                "missing_from_graph": verify_result["missing_from_graph"],
                "unlinked_claims": verify_result["unlinked_claims"],
            },
            "embedding_probe": probes,
        }))
    }

    /// `hades link` — create compliance edge linking document to smell.
    pub async fn link_code_smell(
        pool: &ArangoPool,
        source_id: &str,
        smell_id: &str,
        enforcement: &str,
        methods: &[String],
        summary: Option<&str>,
    ) -> Result<Value, HandlerError> {
        use crate::db::ArangoErrorKind;
        use crate::db::crud;
        use crate::db::query::{self, ExecutionTarget};

        // Validate enforcement type.
        if !ALLOWED_ENFORCEMENT.contains(&enforcement) {
            return Err(HandlerError::InvalidParameter {
                name: "enforcement".into(),
                reason: format!("must be one of: {}", ALLOWED_ENFORCEMENT.join(", "),),
            });
        }

        // Parse source_id as exactly "<collection>/<key>" — one slash,
        // no more, no less. Reject bare keys (no slash) and
        // multi-slash strings like "codebase_files/foo/bar" so the
        // input is unambiguous before reaching get_document().
        let trimmed = source_id.trim();
        let slash_count = trimmed.matches('/').count();
        if slash_count != 1 {
            return Err(HandlerError::InvalidParameter {
                name: "source_id".into(),
                reason: format!(
                    "expected '<collection>/<key>' (exactly one '/'), got {trimmed:?} \
                     with {slash_count} slash(es)"
                ),
            });
        }
        let (source_collection, source_key) = trimmed
            .split_once('/')
            .expect("slash_count == 1 guarantees split_once succeeds");
        if source_collection.is_empty() || source_key.is_empty() {
            return Err(HandlerError::InvalidParameter {
                name: "source_id".into(),
                reason: format!("empty collection or key in source_id {trimmed:?}"),
            });
        }

        // Verify source document exists in its declared collection.
        crud::get_document(pool, source_collection, source_key)
            .await
            .map_err(|e| {
                if e.is_not_found() {
                    HandlerError::DocumentNotFound {
                        collection: source_collection.into(),
                        key: source_key.into(),
                    }
                } else {
                    HandlerError::Query {
                        context: "failed to verify source document".into(),
                        source: e,
                    }
                }
            })?;

        // Find smell node — try CS-NN prefix, then exact key.
        let smell_doc = if let Some(prefix) = smell_key_prefix(smell_id) {
            let prefix_len = prefix.len() as i64;
            let aql = r#"
                FOR s IN smell_specs
                    FILTER LEFT(s._key, @prefix_len) == @prefix
                    LIMIT 1
                    RETURN s
            "#;
            let bind_vars = json!({ "prefix": prefix, "prefix_len": prefix_len });
            let result = query::query(
                pool,
                aql,
                Some(&bind_vars),
                None,
                false,
                ExecutionTarget::Reader,
            )
            .await
            .map_err(|e| HandlerError::Query {
                context: format!("failed to find smell for {smell_id}"),
                source: e,
            })?;
            result.results.into_iter().next()
        } else {
            // Treat as exact key.
            match crud::get_document(pool, "smell_specs", smell_id).await {
                Ok(doc) => Some(doc),
                Err(e) if e.is_not_found() => None,
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to look up smell {smell_id}"),
                        source: e,
                    });
                }
            }
        };

        let smell_doc = smell_doc.ok_or_else(|| HandlerError::DocumentNotFound {
            collection: "smell_specs".into(),
            key: smell_id.into(),
        })?;

        let smell_key = smell_doc["_key"].as_str().unwrap_or(smell_id);
        let smell_name = smell_doc["name"].as_str().unwrap_or("");

        // Construct edge with a collision-resistant key. The previous
        // form `{source_collection}_{source_key}__smell_specs_{smell_key}`
        // was ambiguous: `("codebase_files","foo_bar")` and
        // `("codebase","files_foo_bar")` collided. The helper hashes
        // null-separated components so the (collection, key) pair is
        // unambiguous.
        let edge_key =
            crate::db::keys::compliance_edge_key(source_collection, source_key, smell_key);
        let from_id = format!("{source_collection}/{source_key}");
        let to_id = format!("smell_specs/{smell_key}");

        let mut edge_doc = json!({
            "_key": edge_key,
            "_from": from_id,
            "_to": to_id,
            "enforcement_type": enforcement,
            "created_at": chrono::Utc::now().to_rfc3339(),
        });
        if !methods.is_empty() {
            edge_doc["methods"] = json!(methods);
        }
        if let Some(s) = summary {
            edge_doc["summary"] = json!(s);
        }

        // Insert edge — treat 409 Conflict as idempotent success.
        let already_exists = match crud::insert_document(pool, "compliance_edges", &edge_doc).await
        {
            Ok(_) => false,
            Err(e) if e.kind() == ArangoErrorKind::Conflict => true,
            Err(e) => {
                return Err(HandlerError::Query {
                    context: "failed to insert compliance edge".into(),
                    source: e,
                });
            }
        };

        Ok(json!({
            "edge_key": edge_key,
            "from": from_id,
            "to": to_id,
            "smell": smell_name,
            "enforcement": enforcement,
            "summary": summary,
            "methods": methods,
            "already_exists": already_exists,
        }))
    }

    // ── Codebase stats ─────────────────────────────────────────────

    /// `hades codebase stats` — document counts for all codebase collections.
    pub async fn codebase_stats(pool: &ArangoPool) -> Result<Value, HandlerError> {
        use crate::db::collections::CODEBASE;
        use crate::db::crud;

        let collections = [
            ("files", CODEBASE.files),
            ("symbols", CODEBASE.symbols),
            ("chunks", CODEBASE.chunks),
            ("embeddings", CODEBASE.embeddings),
            ("defines_edges", CODEBASE.defines_edges),
            ("calls_edges", CODEBASE.calls_edges),
            ("implements_edges", CODEBASE.implements_edges),
            ("imports_edges", CODEBASE.imports_edges),
        ];

        let mut counts = serde_json::Map::new();
        for (label, name) in &collections {
            let count = match crud::count_collection(pool, name).await {
                Ok(n) => json!(n),
                Err(e) if e.is_not_found() => json!(0),
                Err(e) => {
                    return Err(HandlerError::Query {
                        context: format!("failed to count {name}"),
                        source: e,
                    });
                }
            };
            counts.insert((*label).to_string(), count);
        }

        Ok(json!({
            "command": "codebase stats",
            "collections": counts,
        }))
    }

    // ── Schema management handlers ──────────────────────────────────────

    /// Initialize the `hades_schema` collection with a seed.
    ///
    /// Seeding a populated schema would replace its edge definitions and graph
    /// registrations with the seed's, and production data has no backup, so a
    /// schema that already holds documents is refused unless `force` is set
    /// (#193). A missing or empty collection is seeded as before. Palette rows
    /// are kept in every case (s52).
    pub async fn schema_init(
        pool: &ArangoPool,
        seed: &str,
        force: bool,
    ) -> Result<Value, HandlerError> {
        use crate::db::crud;
        use crate::graph::runtime_schema;

        // Validate seed name.
        let docs = match seed {
            "empty" => runtime_schema::empty_seed_documents(),
            other => {
                return Err(HandlerError::InvalidParameter {
                    name: "seed".to_string(),
                    reason: format!("unknown seed \"{other}\"; expected \"empty\""),
                });
            }
        };

        // Create hades_schema collection if not exists.
        let collections =
            crud::list_collections(pool, false)
                .await
                .map_err(|e| HandlerError::Query {
                    context: "list collections for schema init".into(),
                    source: e,
                })?;

        if !collections.iter().any(|c| c.name == "hades_schema") {
            crud::create_collection(pool, "hades_schema", None)
                .await
                .map_err(|e| HandlerError::Query {
                    context: "create hades_schema collection".into(),
                    source: e,
                })?;
        }

        let existing = crud::count_collection(pool, "hades_schema")
            .await
            .map_err(|e| HandlerError::Query {
                context: "count hades_schema before seed".into(),
                source: e,
            })?;
        if existing > 0 && !force {
            return Err(HandlerError::Conflict(format!(
                "hades_schema in database '{}' already holds {existing} document(s); \
                 seeding would replace its edge definitions and graph registrations. \
                 Refused on every daemon transport. An operator can replace it with \
                 `hades db schema init --seed {seed} --force`",
                pool.database()
            )));
        }

        // Remove only on an explicit replace. The unforced path never removes,
        // so a writer racing the count above cannot turn it into a wipe of the
        // collection.
        //
        // Not a truncate, because palettes are rows of this collection too
        // (s52). A workspace names its palette by name and version, and g10
        // promises that the row stays, so a new schema must not take it along.
        // A row with no `schema_type` compares as null and is removed.
        let mut replaced = 0;
        if force && existing > 0 {
            let removed = query::query_single(
                pool,
                "LET removed = (FOR d IN hades_schema FILTER d.schema_type != \"palette\" \
                 REMOVE d IN hades_schema RETURN 1) RETURN LENGTH(removed)",
                None,
                query::ExecutionTarget::Writer,
            )
            .await
            .and_then(|count| {
                count.as_ref().and_then(Value::as_u64).ok_or_else(|| {
                    crate::db::ArangoError::Request("the removal answered no count".into())
                })
            });
            replaced = removed.map_err(|e| HandlerError::Query {
                context: "remove the old schema from hades_schema before seed".into(),
                source: e,
            })?;
        }

        // Insert seed documents.
        let result = crud::upsert_documents(pool, "hades_schema", &docs)
            .await
            .map_err(|e| HandlerError::Query {
                context: "seed hades_schema documents".into(),
                source: e,
            })?;

        if result.errors > 0 {
            return Err(HandlerError::Query {
                context: format!(
                    "seed hades_schema: {}/{} documents failed",
                    result.errors,
                    docs.len()
                ),
                source: crate::db::ArangoError::Request(
                    "partial import failure during schema init".into(),
                ),
            });
        }

        Ok(json!({
            "command": "db.schema.init",
            "seed": seed,
            "documents_written": result.created + result.updated,
            "documents_replaced": replaced,
            "errors": result.errors,
        }))
    }

    /// List all edge definitions and named graphs in `hades_schema`.
    pub async fn schema_list(pool: &ArangoPool) -> Result<Value, HandlerError> {
        use crate::graph::runtime_schema::RuntimeSchema;

        let schema = RuntimeSchema::load(pool)
            .await
            .map_err(|e| HandlerError::Query {
                context: "load runtime schema".into(),
                source: crate::db::ArangoError::Request(e.to_string()),
            })?;

        let edge_defs: Vec<Value> = schema
            .edge_definitions
            .iter()
            .map(|e| {
                json!({
                    "name": e.name,
                    "source_field": e.source_field,
                    "strategy": e.materialize_strategy,
                    "is_array": e.is_array,
                    "from_count": e.from_collections.len(),
                    "to_count": e.to_collections.len(),
                })
            })
            .collect();

        let graphs: Vec<Value> = schema
            .named_graphs
            .iter()
            .map(|g| {
                json!({
                    "name": g.name,
                    "edge_count": g.edge_definitions.len(),
                    "description": g.description,
                })
            })
            .collect();

        Ok(json!({
            "command": "db.schema.list",
            "edge_definitions": edge_defs,
            "named_graphs": graphs,
            "source": if schema.from_database { "database" } else { "fallback" },
        }))
    }

    /// Show a single edge definition or named graph by name.
    pub async fn schema_show(pool: &ArangoPool, name: &str) -> Result<Value, HandlerError> {
        use crate::graph::runtime_schema::RuntimeSchema;

        let schema = RuntimeSchema::load(pool)
            .await
            .map_err(|e| HandlerError::Query {
                context: "load runtime schema".into(),
                source: crate::db::ArangoError::Request(e.to_string()),
            })?;

        // Collect all matching edge definitions (there can be multiple with
        // the same name but different source_field, e.g. nl_hecate_trace_edges).
        let matching_edges: Vec<&crate::graph::runtime_schema::RuntimeEdgeDef> = schema
            .edge_definitions
            .iter()
            .filter(|e| e.name == name)
            .collect();

        if !matching_edges.is_empty() {
            return Ok(json!({
                "command": "db.schema.show",
                "type": "edge_definition",
                "definitions": matching_edges,
            }));
        }

        if let Some(ng) = schema.get_named_graph(name) {
            return Ok(json!({
                "command": "db.schema.show",
                "type": "named_graph",
                "definition": ng,
            }));
        }

        Err(HandlerError::InvalidParameter {
            name: "name".to_string(),
            reason: format!("no edge definition or named graph \"{name}\" found in schema"),
        })
    }

    /// Show schema version and checksum.
    pub async fn schema_version(pool: &ArangoPool) -> Result<Value, HandlerError> {
        use crate::graph::runtime_schema::RuntimeSchema;

        let schema = RuntimeSchema::load(pool)
            .await
            .map_err(|e| HandlerError::Query {
                context: "load runtime schema".into(),
                source: crate::db::ArangoError::Request(e.to_string()),
            })?;

        Ok(json!({
            "command": "db.schema.version",
            "schema_version": schema.meta.schema_version,
            "schema_checksum": schema.meta.schema_checksum,
            "seed_name": schema.meta.seed_name,
            "num_relations": schema.meta.num_relations,
            "feature_dim": schema.meta.feature_dim,
        }))
    }

    /// `render_pdf_figure`'s checks before the extractor (PR 278 review).
    #[cfg(test)]
    mod pdf_figure_tests {
        use super::*;
        use crate::figures::{AttachScope, FigureRefusal, resolved_on, silent_listener};

        /// A figure row that passes every check up to the extractor.
        fn renderable() -> Value {
            json!({
                "content_hash": "ab".repeat(32),
                "page_no": 2,
                "bbox": {"l": 1.0, "t": 2.0, "r": 30.0, "b": 40.0, "coord_origin": "TOPLEFT"},
            })
        }

        /// The scope check ahead of the extractor connection runs on the
        /// blocking pool, like the `file` figure's.
        #[tokio::test]
        async fn the_scope_check_resolves_off_the_runtime_thread() {
            let dir = tempfile::tempdir().unwrap();
            let source = dir.path().join("paper.pdf");
            std::fs::write(&source, b"%PDF-1.7").unwrap();
            let scope = AttachScope::Roots(vec![dir.path().to_path_buf()]);
            let config = crate::config::HadesConfig::default();
            // No content_hash, so the handler stops right after the scope check.
            let refusal = render_pdf_figure(&config, &json!({}), source.to_str().unwrap(), &scope)
                .await
                .unwrap_err();
            assert!(
                matches!(refusal, FigureRefusal::Unavailable(_)),
                "{refusal:?}"
            );
            let threads = resolved_on(&source);
            assert_eq!(threads.len(), 1);
            assert_ne!(
                threads[0],
                std::thread::current().id(),
                "resolved on the runtime thread"
            );
        }

        /// With no time left for a render, the extractor is not even
        /// connected to, and the scope refusal still comes first.
        #[tokio::test]
        async fn no_time_left_refuses_before_connecting() {
            let dir = tempfile::tempdir().unwrap();
            let socket = dir.path().join("extract.sock");
            let accepted = silent_listener(&socket);
            let source = dir.path().join("paper.pdf");
            std::fs::write(&source, b"%PDF-1.7").unwrap();
            let mut config = crate::config::HadesConfig::default();
            config.extraction.service.socket = socket.display().to_string();
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(300);
            let path = source.to_str().unwrap();

            let outside = AttachScope::Roots(Vec::new());
            let refusal = crate::dispatch::REQUEST_DEADLINE
                .scope(
                    deadline,
                    render_pdf_figure(&config, &renderable(), path, &outside),
                )
                .await
                .unwrap_err();
            assert_eq!(refusal, FigureRefusal::OutsideAttachRoot);

            let scope = AttachScope::Roots(vec![dir.path().to_path_buf()]);
            let refusal = crate::dispatch::REQUEST_DEADLINE
                .scope(
                    deadline,
                    render_pdf_figure(&config, &renderable(), path, &scope),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(refusal, FigureRefusal::Unavailable(_)),
                "{refusal:?}"
            );
            tokio::task::yield_now().await;
            assert_eq!(
                accepted.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "connected to the extractor with no time left to render"
            );
        }
    }

    #[cfg(test)]
    mod search_tests {
        use super::*;
        use crate::dispatch::{MAX_LIMIT, validated_query_limit};

        #[test]
        fn tokenize_lowercases_and_splits() {
            assert_eq!(tokenize("Hello World"), vec!["hello", "world"]);
            assert_eq!(tokenize("multi-word tool"), vec!["multi-word", "tool"]);
        }

        #[test]
        fn tokenize_filters_short_tokens() {
            assert_eq!(tokenize("a an the tool"), vec!["an", "the", "tool"]);
        }

        #[test]
        fn keyword_score_full_and_partial_match() {
            let terms = tokenize("tool trait");
            assert_eq!(keyword_tf_score(&terms, "the tool trait is here"), 1.0);
            assert_eq!(keyword_tf_score(&terms, "the tool is here"), 0.5);
            assert_eq!(keyword_tf_score(&terms, "nothing relevant"), 0.0);
        }

        #[test]
        fn keyword_score_empty_terms_is_zero() {
            assert_eq!(keyword_tf_score(&[], "any text at all"), 0.0);
        }

        #[test]
        fn cosine_similarity_identical_and_orthogonal() {
            let a = vec![1.0, 0.0, 0.0];
            let b = vec![0.0, 1.0, 0.0];
            assert!((cosine_similarity(&a, &a) - 1.0).abs() < 1e-6);
            assert!(cosine_similarity(&a, &b).abs() < 1e-6);
        }

        #[test]
        fn cosine_similarity_zero_vector_is_zero_not_nan() {
            let zero = vec![0.0, 0.0, 0.0];
            let a = vec![1.0, 2.0, 3.0];
            assert_eq!(cosine_similarity(&zero, &a), 0.0);
        }

        #[test]
        fn centroid_of_single_vector_is_itself() {
            let v = vec![1.0, 2.0, 3.0];
            assert_eq!(compute_centroid(&[&v]), v);
        }

        #[test]
        fn centroid_averages_elementwise() {
            let a = vec![0.0, 2.0];
            let b = vec![2.0, 4.0];
            assert_eq!(compute_centroid(&[&a, &b]), vec![1.0, 3.0]);
        }

        #[test]
        fn centroid_of_nothing_is_empty() {
            assert!(compute_centroid(&[]).is_empty());
        }

        #[test]
        fn hybrid_rerank_reorders_by_blended_score() {
            let results = vec![
                json!({"score": 0.9, "text": "unrelated content"}),
                json!({"score": 0.8, "text": "tool trait implementation"}),
            ];
            let (reranked, scored) = hybrid_rerank("tool trait", results);
            assert!(scored);
            // 0.7*0.8 + 0.3*1.0 = 0.86 beats 0.7*0.9 + 0.3*0.0 = 0.63.
            assert_eq!(reranked[0]["text"], "tool trait implementation");
            assert_eq!(reranked[0]["vector_score"], 0.8);
            assert_eq!(reranked[0]["keyword_score"], 1.0);
        }

        #[test]
        fn hybrid_rerank_with_no_query_terms_is_a_noop() {
            let results = vec![json!({"score": 0.5, "text": "a b"})];
            let (reranked, scored) = hybrid_rerank("a", results.clone());
            assert_eq!(reranked, results);
            assert!(!scored);
        }

        // ── Profile resolution ────────────────────────────────────────

        #[test]
        fn explicit_profile_wins_over_env() {
            let (name, p) = resolve_query_profile(Some("codebase"), Some("default")).unwrap();
            assert_eq!(name, "codebase");
            assert_eq!(
                p.metadata,
                CollectionProfile::get("codebase").unwrap().metadata
            );
        }

        #[test]
        fn omitted_profile_falls_back_to_env_then_default() {
            let (name, _) = resolve_query_profile(None, None).unwrap();
            assert_eq!(name, "default");

            let (name, _) = resolve_query_profile(None, Some("codebase")).unwrap();
            assert_eq!(name, "codebase");
        }

        #[test]
        fn blank_env_is_ignored() {
            let (name, _) = resolve_query_profile(None, Some("   ")).unwrap();
            assert_eq!(name, "default");
        }

        #[test]
        fn unknown_explicit_profile_errors() {
            let err = resolve_query_profile(Some("nope"), None).unwrap_err();
            assert!(matches!(err, HandlerError::InvalidParameter { .. }));
            assert!(err.to_string().contains("unknown profile 'nope'"));
        }

        /// `limit: 0` must be an error, not an empty success (#187 review).
        ///
        /// `0.min(MAX_LIMIT)` is `0`, so the old expression truncated the
        /// candidate list to nothing and returned `success` with
        /// `result_count: 0` — indistinguishable from "your query matched
        /// nothing", which is exactly the ambiguity that made `db.query`'s
        /// previous NOT_IMPLEMENTED behaviour expensive to debug.
        #[test]
        fn zero_limit_is_rejected_not_silently_emptied() {
            let err = validated_query_limit(Some(0)).unwrap_err();
            assert!(
                matches!(err, HandlerError::InvalidLimit { limit: 0, max } if max == MAX_LIMIT),
                "expected InvalidLimit for 0, got {err:?}"
            );
        }

        /// Over-max is rejected rather than clamped.
        ///
        /// The pre-#187 CLI honoured any `-n`, so silently returning MAX_LIMIT
        /// rows would truncate without saying so in the envelope or on stderr.
        #[test]
        fn over_max_limit_is_rejected_not_clamped() {
            let err = validated_query_limit(Some(MAX_LIMIT + 1)).unwrap_err();
            assert!(matches!(err, HandlerError::InvalidLimit { .. }));
            assert_eq!(
                validated_query_limit(Some(MAX_LIMIT)).unwrap(),
                MAX_LIMIT,
                "the boundary itself stays valid"
            );
        }

        /// The documented default survives, and ordinary values pass through.
        #[test]
        fn absent_limit_defaults_to_ten() {
            assert_eq!(validated_query_limit(None).unwrap(), 10);
            assert_eq!(validated_query_limit(Some(1)).unwrap(), 1);
            assert_eq!(validated_query_limit(Some(50)).unwrap(), 50);
        }

        /// A typo in HADES_DEFAULT_COLLECTION must error rather than silently
        /// searching `default`, which would report an empty result as success.
        #[test]
        fn unknown_env_profile_errors_rather_than_falling_back() {
            let err = resolve_query_profile(None, Some("codebse")).unwrap_err();
            assert!(matches!(err, HandlerError::InvalidParameter { .. }));
            assert!(err.to_string().contains("unknown profile 'codebse'"));
        }

        /// The reported name must be the profile actually searched, not one
        /// recovered by reverse-matching a metadata collection.
        #[test]
        fn reported_name_matches_resolved_profile() {
            for expected in ["default", "codebase"] {
                let (name, p) = resolve_query_profile(Some(expected), None).unwrap();
                assert_eq!(name, expected);
                assert_eq!(
                    p.metadata,
                    CollectionProfile::get(expected).unwrap().metadata
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The rows `kg_add_node`, `kg_add_edge` and a workspace commit write (g8).
#[cfg(test)]
mod kg_row_tests {
    use super::{HandlerError, kg_edge_row, kg_node_row};
    use serde_json::{Value, json};

    fn stamp() -> Value {
        json!({"basis": "authored", "source": "workspace"})
    }

    /// The row of each builder for one key and one `data`.
    fn both(key: &str, data: &Value) -> [Result<Value, HandlerError>; 2] {
        [
            kg_node_row(key, data, stamp()),
            kg_edge_row(key, "notes_nodes/a", "documents/b", data, stamp()),
        ]
    }

    #[track_caller]
    fn refused(row: Result<Value, HandlerError>, parameter: &str) {
        match row {
            Err(HandlerError::InvalidParameter { name, .. }) => assert_eq!(name, parameter),
            other => panic!("expected a refusal of {parameter}, got {other:?}"),
        }
    }

    #[test]
    fn a_node_row_carries_its_stamp() {
        assert_eq!(
            kg_node_row("k", &json!({"label": "n"}), stamp()).unwrap(),
            json!({
                "_key": "k", "label": "n",
                "_hades": {"basis": "authored", "source": "workspace"},
            })
        );
    }

    #[test]
    fn an_edge_row_carries_its_ends_and_its_stamp() {
        let data = json!({"relation": "supports"});
        assert_eq!(
            kg_edge_row("k", "notes_nodes/a", "documents/b", &data, stamp()).unwrap(),
            json!({
                "_key": "k", "_from": "notes_nodes/a", "_to": "documents/b",
                "relation": "supports",
                "_hades": {"basis": "authored", "source": "workspace"},
            })
        );
    }

    #[test]
    fn a_row_takes_no_reserved_field() {
        for field in ["_key", "_id", "_rev", "_from", "_to", "_hades"] {
            for row in both("k", &json!({"label": "n", field: "x"})) {
                refused(row, "data");
            }
        }
    }

    #[test]
    fn a_bad_key_makes_no_row() {
        let data = json!({"label": "n"});
        for row in both(&"k".repeat(128), &data) {
            row.unwrap();
        }
        for bad in ["a/b", "", &"k".repeat(129)] {
            for row in both(bad, &data) {
                refused(row, "key");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pinned_dead_pool() -> (tempfile::TempDir, ArangoPool) {
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::HadesConfig::with_database("route_db");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = Some(dir.path().join("ro.sock").display().to_string());
        config.database.sockets.readwrite = Some(dir.path().join("rw.sock").display().to_string());
        let pool = ArangoPool::from_config(&config).unwrap();
        (dir, pool)
    }

    fn assert_route_shape(arangodb: &Value, dir: &std::path::Path) {
        let route = &arangodb["route"];
        assert_eq!(route["fallback"], false);
        assert_eq!(
            route["reader"]["socket"],
            dir.join("ro.sock").display().to_string()
        );
        assert_eq!(route["reader"]["healthy"], false);
        assert_eq!(
            route["writer"]["socket"],
            dir.join("rw.sock").display().to_string()
        );
        assert_eq!(route["writer"]["healthy"], false);
    }

    /// `kg_add_edge` and a workspace draft answer from this one rule (g8), so
    /// its names, reasons and order are held here.
    #[test]
    fn an_endpoint_is_a_row_its_graph_can_link() {
        let check = |id: &str| {
            handlers::kg_endpoint("notes", "notes_nodes", "from", id).map_err(|e| e.to_string())
        };
        let long = "k".repeat(254);
        for good in ["notes_nodes/n", "documents/a", "codebase_files/f"] {
            assert_eq!(check(good), Ok(()));
        }
        assert_eq!(check(&format!("documents/{long}")), Ok(()));

        let refused = |reason: &str| Err(format!("invalid parameter 'from': {reason}"));
        assert_eq!(check("documents"), refused("expected collection/key"));
        // The collection is judged before the key.
        for bad in ["codebase_symbols/s", "codebase_symbols/"] {
            assert_eq!(
                check(bad),
                refused("collection 'codebase_symbols' is not in graph 'notes'")
            );
        }
        for bad in ["", "a/b", "a\nb", &format!("{long}k")] {
            assert_eq!(
                check(&format!("documents/{bad}")),
                refused(
                    "endpoint key must be nonempty, at most 254 bytes, without '/' or control characters"
                )
            );
        }
    }

    #[tokio::test]
    async fn db_health_json_carries_route() {
        let (dir, pool) = pinned_dead_pool();
        let out = handlers::db_health(&pool, false).await.unwrap();
        assert_route_shape(&out["arangodb"], dir.path());
        assert_eq!(out["arangodb"]["status"], "degraded");
    }

    #[tokio::test]
    async fn status_json_carries_route() {
        let (dir, pool) = pinned_dead_pool();
        let mut config = crate::config::HadesConfig::with_database("route_db");
        config.embedding.service.socket = "http://127.0.0.1:1/v1".into();
        let out = handlers::status(&pool, &config, false).await.unwrap();
        assert_route_shape(&out["arangodb"], dir.path());
    }

    // Verify transfer shape, not only client-side filtering (#170).
    #[tokio::test]
    async fn review_followup_db_get_projects_before_transfer() {
        use cursor_mock::{Mock, Reply};
        for fields in [
            None,
            Some(vec!["title".into(), "text".into()]),
            Some(vec![]),
        ] {
            let mut mock = Mock::new(vec![Reply::page(
                serde_json::json!({"result":[{"title":"fixture"}],"hasMore":false}),
            )])
            .await;
            let result = handlers::db_get(&mock.pool, "documents", "doc", fields.as_deref())
                .await
                .unwrap();
            let (route, request) = mock.events.recv().await.unwrap();
            assert_eq!(route, "POST cursor", "db.get must project on the server");
            let aql = request["query"].as_str().unwrap();
            assert!(
                aql.contains("FOR d IN @@col") && aql.contains("KEEP(") && aql.contains("UNSET("),
                "{aql}"
            );
            assert_eq!(request["bindVars"]["keep"], serde_json::json!(fields));
            assert_eq!(
                request["bindVars"]["drop"],
                serde_json::json!(handlers::BULK_FIELDS)
            );
            assert_eq!(result, serde_json::json!({"title":"fixture"}));
        }
    }

    #[tokio::test]
    async fn review_followup_orient_transfers_only_attribute_names() {
        use cursor_mock::{Mock, Reply};
        let mut mock = Mock::new(vec![
            Reply::page(serde_json::json!({"count":1})),
            Reply::page(serde_json::json!({"result":[["title","_key","text"]],"hasMore":false})),
            Reply::page(serde_json::json!({"result":[],"hasMore":false})),
            Reply::page(serde_json::json!({"indexes":[]})),
        ])
        .await;
        let result = handlers::orient(&mock.pool, Some("documents"))
            .await
            .unwrap();
        mock.event("GET collection/documents/count").await;
        let request = mock.event("POST cursor").await;
        assert!(
            request["query"]
                .as_str()
                .unwrap()
                .contains("RETURN ATTRIBUTES(d)")
        );
        assert_eq!(
            result["schema_fields"],
            serde_json::json!(["_key", "text", "title"])
        );
    }

    /// s52: `--force` sends one removal that leaves palette rows, reports the
    /// count that the removal answers, and does not seed when it answers none.
    #[tokio::test]
    async fn a_forced_schema_init_removes_all_but_the_palettes() {
        use cursor_mock::{Mock, Reply};
        let before = || {
            vec![
                Reply::page(serde_json::json!({"result":[{"name":"hades_schema","type":2}]})),
                Reply::page(serde_json::json!({"count":9})),
            ]
        };
        let mut replies = before();
        replies.extend([
            Reply::page(serde_json::json!({"result":[7],"hasMore":false})),
            Reply::page(serde_json::json!({"error":false,"created":1,"updated":0,"errors":0})),
        ]);
        let mut mock = Mock::new(replies).await;
        let result = handlers::schema_init(&mock.pool, "empty", true)
            .await
            .unwrap();
        assert_eq!(result["documents_replaced"], 7);
        mock.event("GET collection").await;
        mock.event("GET collection/hades_schema/count").await;
        let removal = mock.event("POST cursor").await;
        let aql = removal["query"].as_str().unwrap();
        assert!(
            aql.contains("FILTER d.schema_type != \"palette\" REMOVE d IN hades_schema"),
            "{aql}"
        );

        let mut replies = before();
        replies.push(Reply::page(
            serde_json::json!({"result":[],"hasMore":false}),
        ));
        let mock = Mock::new(replies).await;
        let error = handlers::schema_init(&mock.pool, "empty", true)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("remove the old schema"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn malformed_orientation_attributes_name_the_query_stage() {
        use cursor_mock::{Mock, Reply};
        for row in [
            serde_json::json!({"title":"wrong"}),
            serde_json::json!(["title", 4]),
        ] {
            let mut mock = Mock::new(vec![
                Reply::page(serde_json::json!({"count":1})),
                Reply::page(serde_json::json!({"result":[row],"hasMore":false})),
            ])
            .await;
            let error = handlers::orient(&mock.pool, Some("documents"))
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HandlerError::Query {context,..} if context.contains("documents") && context.contains("attributes decoding")),
                "{error}"
            );
            mock.event("GET collection/documents/count").await;
            mock.event("POST cursor").await;
            assert!(mock.events.try_recv().is_err());
        }
    }

    async fn guarded_dispatch(
        pool: &ArangoPool,
        config: &HadesConfig,
        command: DaemonCommand,
    ) -> Result<Value, DispatchError> {
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            dispatch(pool, config, command),
        )
        .await
        .expect("private dispatch fixture timed out")
    }

    async fn assert_allowed_aql(aql: &str) {
        let config = HadesConfig::with_database("fixture");
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;
        let result = guarded_dispatch(
            &mock.pool,
            &config,
            DaemonCommand::DbAql(DbAqlParams {
                aql: aql.to_owned(),
                bind: None,
                limit: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(result, serde_json::json!({"results":[7],"count":1}));
        assert_eq!(mock.event("POST cursor").await["query"], aql);
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn ingest_admission_precedes_database_work_and_fails_closed() {
        let _test = crate::ingest_jobs::TEST_LOCK.lock().await;
        use cursor_mock::{Mock, Reply};
        use serde_json::json;
        use std::sync::Arc;
        use tokio::sync::Notify;

        let roots = tempfile::tempdir().unwrap();
        let mut mismatched = Mock::new(vec![]).await;
        let error = handlers::ingest_start(
            &mismatched.pool,
            &HadesConfig::with_database("wrong-database"),
            roots.path().to_str().unwrap(),
            false,
            false,
        )
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("configuration and selected database differ")
        );
        assert!(mismatched.events.try_recv().is_err());
        let mut tasks = Vec::new();
        let mut mocks = Vec::new();
        for index in 0..2 {
            let path = roots.path().join(format!("tree-{index}"));
            std::fs::create_dir(&path).unwrap();
            let mut mock =
                Mock::new(vec![Reply::blocked(json!({}), Arc::new(Notify::new()))]).await;
            let pool = mock.pool.clone();
            tasks.push(tokio::spawn(async move {
                handlers::ingest_start(
                    &pool,
                    &HadesConfig::with_database(pool.database()),
                    path.to_str().unwrap(),
                    false,
                    false,
                )
                .await
            }));
            mock.event("POST collection").await;
            mocks.push(mock);
        }
        let mut rejected = Mock::new(vec![]).await;
        let config = HadesConfig::with_database(rejected.pool.database());
        let fresh = roots.path().join("fresh");
        std::fs::create_dir(&fresh).unwrap();
        for path in [roots.path().join("tree-0"), fresh.clone()] {
            let error = handlers::ingest_start(
                &rejected.pool,
                &config,
                path.to_str().unwrap(),
                false,
                false,
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("already"), "{error}");
        }
        assert!(rejected.events.try_recv().is_err());
        for task in tasks {
            task.abort();
            assert!(task.await.unwrap_err().is_cancelled());
        }
        drop(mocks);

        // Both cancellation and admission-query failure release the slot. Two
        // sequential retries reach the database, but neither inserts or spawns.
        for _ in 0..2 {
            let mut mock = Mock::new(vec![
                Reply::page(json!({})),
                Reply {
                    status: 503,
                    body: json!({"error":true,"errorMessage":"private fixture unavailable"}),
                    gate: None,
                },
            ])
            .await;
            let error =
                handlers::ingest_start(&mock.pool, &config, fresh.to_str().unwrap(), false, false)
                    .await
                    .unwrap_err();
            assert!(
                error.to_string().contains("cannot verify ingest admission"),
                "{error}"
            );
            mock.event("POST collection").await;
            mock.event("POST cursor").await;
            assert!(mock.events.try_recv().is_err());
        }
    }

    /// The documented wire names must deserialize, since docs/daemon-protocol.md
    /// and `ingest.start`'s own `poll` field both tell clients to use them. Every
    /// other variant in this enum carries an explicit `serde(rename)`; these three
    /// shipped without one, so their wire names were the Rust identifiers and a
    /// client following the document got an unknown-command error.
    #[test]
    fn provisioning_commands_use_their_documented_wire_names() {
        for (payload, expect) in [
            (
                r#"{"command":"db.create_database","params":{"name":"bident_v9"}}"#,
                "db.create_database",
            ),
            (
                r#"{"command":"ingest.start","params":{"path":"/opt/x"}}"#,
                "ingest.start",
            ),
            (
                r#"{"command":"ingest.status","params":{"job_id":"abc"}}"#,
                "ingest.status",
            ),
        ] {
            let cmd: DaemonCommand = serde_json::from_str(payload)
                .unwrap_or_else(|e| panic!("{expect} must deserialize: {e}"));
            let back = serde_json::to_value(&cmd).expect("serializes");
            assert_eq!(back["command"], expect);
        }
    }

    /// Reading the home map is a bounded read; writing it is provisioning (g13 step 1).
    #[test]
    fn home_commands_use_their_wire_names_and_tiers() {
        let list: DaemonCommand =
            serde_json::from_str(r#"{"command":"home.list","params":{}}"#).unwrap();
        assert!(matches!(list, DaemonCommand::HomeList(_)));
        assert_eq!(list.access_tier(), AccessTier::Agent);
        assert_eq!(serde_json::to_value(&list).unwrap()["command"], "home.list");

        let apply: DaemonCommand =
            serde_json::from_str(r#"{"command":"home.apply","params":{"revision":0,"ops":[]}}"#)
                .unwrap();
        assert!(matches!(apply, DaemonCommand::HomeApply(_)));
        assert_eq!(apply.access_tier(), AccessTier::Provisioning);
        assert_eq!(
            serde_json::to_value(&apply).unwrap()["command"],
            "home.apply"
        );
    }

    #[test]
    fn test_command_roundtrip_orient_with_collection() {
        let cmd = DaemonCommand::Orient(OrientParams {
            collection: Some("test".into()),
        });
        let json = serde_json::to_value(&cmd).unwrap();
        assert_eq!(json["command"], "orient");
        assert_eq!(json["params"]["collection"], "test");

        let back: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(
            matches!(back, DaemonCommand::Orient(ref p) if p.collection.as_deref() == Some("test"))
        );
    }

    #[test]
    fn test_command_roundtrip_orient_no_collection() {
        let json = serde_json::json!({
            "command": "orient",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::Orient(ref p) if p.collection.is_none()));
    }

    #[test]
    fn test_command_roundtrip_status_defaults() {
        let json = serde_json::json!({
            "command": "status",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::Status(ref p) if !p.verbose));
    }

    #[test]
    fn test_command_roundtrip_status_verbose() {
        let cmd = DaemonCommand::Status(StatusParams { verbose: true });
        let json = serde_json::to_value(&cmd).unwrap();
        assert_eq!(json["command"], "status");
        assert_eq!(json["params"]["verbose"], true);

        let back: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(back, DaemonCommand::Status(ref p) if p.verbose));
    }

    #[test]
    fn test_deny_unknown_status() {
        let json = serde_json::json!({
            "command": "status",
            "params": { "verbose": false, "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_orient() {
        let json = serde_json::json!({
            "command": "orient",
            "params": { "collection": "test", "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_command_roundtrip_db_query() {
        let json = serde_json::json!({
            "command": "db.query",
            "params": { "text": "attention", "hybrid": true }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(
            matches!(cmd, DaemonCommand::DbQuery { ref text, hybrid: Some(true), .. } if text == "attention")
        );
    }

    /// s20: an omitted `hybrid` stays unset so the handler can choose hybrid
    /// where the database supports it; an explicit `false` still means plain.
    #[test]
    fn db_query_leaves_hybrid_unset_when_omitted() {
        let omitted: DaemonCommand = serde_json::from_value(serde_json::json!({
            "command": "db.query",
            "params": { "text": "lake" }
        }))
        .unwrap();
        assert!(matches!(
            omitted,
            DaemonCommand::DbQuery { hybrid: None, .. }
        ));
        let plain: DaemonCommand = serde_json::from_value(serde_json::json!({
            "command": "db.query",
            "params": { "text": "lake", "hybrid": false }
        }))
        .unwrap();
        assert!(matches!(
            plain,
            DaemonCommand::DbQuery {
                hybrid: Some(false),
                ..
            }
        ));
    }

    #[test]
    fn db_query_carries_figure_limit_and_leaves_it_unset_when_omitted() {
        let cmd: DaemonCommand = serde_json::from_value(serde_json::json!({
            "command": "db.query",
            "params": { "text": "lake", "figure_limit": 2 }
        }))
        .unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbQuery {
                figure_limit: Some(2),
                ..
            }
        ));
        let cmd: DaemonCommand = serde_json::from_value(serde_json::json!({
            "command": "db.query", "params": { "text": "lake" }
        }))
        .unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbQuery {
                figure_limit: None,
                ..
            }
        ));
    }

    #[test]
    fn the_figure_budget_is_what_the_deadline_leaves_past_the_margin() {
        use std::time::Duration;
        let now = tokio::time::Instant::now();
        assert_eq!(
            handlers::figure_budget(None, now),
            None,
            "no deadline, no bound"
        );
        assert_eq!(
            handlers::figure_budget(Some(now + Duration::from_secs(10)), now),
            Some(Duration::from_secs(10) - FIGURE_DEADLINE_MARGIN)
        );
        // Inside the margin, or past the deadline: no time for figures at all.
        assert_eq!(
            handlers::figure_budget(Some(now + FIGURE_DEADLINE_MARGIN / 2), now),
            Some(Duration::ZERO)
        );
        assert_eq!(
            handlers::figure_budget(Some(now), now + Duration::from_secs(1)),
            Some(Duration::ZERO)
        );
    }

    /// A figure scan still running when its budget ends becomes a `failed`
    /// figures outcome, which `db_query` reports beside the finished
    /// passages, instead of running on into the request timeout (s15/g6).
    #[tokio::test]
    async fn a_figure_scan_past_its_budget_fails_the_figures_only() {
        use std::time::Duration;
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            handlers::within_figure_budget(
                Some(Duration::from_millis(20)),
                std::future::pending::<handlers::FigureOutcome>(),
            ),
        )
        .await
        .expect("the figure budget must end the scan, not the request timeout");
        let handlers::FigureOutcome::Failed(error) = outcome else {
            panic!("an expired figure budget must be a failed outcome");
        };
        assert!(error.contains("ran out of time"), "{error}");

        // Without a budget the scan's own outcome passes through.
        let outcome =
            handlers::within_figure_budget(None, async { handlers::FigureOutcome::Absent }).await;
        assert!(matches!(outcome, handlers::FigureOutcome::Absent));
        // A scan that ends inside its budget is untouched.
        let outcome = handlers::within_figure_budget(Some(Duration::from_secs(5)), async {
            handlers::FigureOutcome::Ok(Vec::new())
        })
        .await;
        assert!(matches!(outcome, handlers::FigureOutcome::Ok(ref v) if v.is_empty()));
    }

    /// A stored `source_rel` reaches network agents, so only a plain
    /// relative path is passed on (s15/g6 review).
    #[test]
    fn source_rel_output_keeps_only_a_plain_relative_path() {
        use serde_json::json;
        for kept in [
            "corpus/lake.png",
            "lake.png",
            "./corpus/lake.png",
            "a/b..c/d.png",
        ] {
            assert_eq!(
                handlers::safe_source_rel(&json!(kept)),
                json!(kept),
                "{kept}"
            );
        }
        for dropped in [
            json!("/home/op/corpus/lake.png"),
            json!("../outside/lake.png"),
            json!("corpus/../../etc/passwd"),
            json!("corpus/.."),
            json!(""),
            json!(null),
            json!(42),
            json!(["corpus/lake.png"]),
            json!({"path": "corpus/lake.png"}),
        ] {
            assert_eq!(
                handlers::safe_source_rel(&dropped),
                Value::Null,
                "{dropped}"
            );
        }
    }

    /// The bound is checked before any admission, embedding or database call,
    /// so a dead pool is enough to see it (s15/g6).
    #[tokio::test]
    async fn db_query_refuses_a_figure_limit_over_10_before_any_io() {
        let (_dir, pool) = pinned_dead_pool();
        let config = crate::config::HadesConfig::with_database("route_db");
        let error = handlers::db_query(
            &pool,
            &config,
            "lake",
            5,
            None,
            Some(false),
            false,
            false,
            11,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(error, HandlerError::InvalidParameter { ref name, .. } if name == "figure_limit"),
            "{error:?}"
        );
        // 10 passes the bound and fails later, on the dead pool.
        let error = handlers::db_query(
            &pool,
            &config,
            "lake",
            5,
            None,
            Some(false),
            false,
            false,
            10,
        )
        .await
        .unwrap_err();
        assert!(
            !matches!(error, HandlerError::InvalidParameter { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn test_command_roundtrip_graph_embed() {
        let json = serde_json::json!({
            "command": "graph_embed.embed",
            "params": { "node_id": "hope_axioms/ax_001" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::GraphEmbedEmbed(ref p) if p.node_id == "hope_axioms/ax_001"
        ));
    }

    #[test]
    fn test_command_defaults() {
        let json = serde_json::json!({
            "command": "graph_embed.neighbors",
            "params": { "node_id": "test/1" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::GraphEmbedNeighbors(ref p) if p.limit.is_none()
        ));
    }

    #[test]
    fn test_deny_unknown_fields_graph_embed() {
        let json = serde_json::json!({
            "command": "graph_embed.embed",
            "params": { "node_id": "test/1", "extra_field": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_fields_neighbors() {
        let json = serde_json::json!({
            "command": "graph_embed.neighbors",
            "params": { "node_id": "test/1", "limit": 5, "bogus": "value" }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_response_ok() {
        let resp = DaemonResponse::ok(serde_json::json!({"count": 42}));
        assert!(resp.success);
        assert!(resp.error.is_none());
        assert_eq!(resp.data.unwrap()["count"], 42);
    }

    #[test]
    fn test_response_err() {
        let resp = DaemonResponse::err("NOT_FOUND", "node not found");
        assert!(!resp.success);
        assert_eq!(resp.error_code.as_deref(), Some("NOT_FOUND"));
        assert!(resp.data.is_none());
    }

    #[test]
    fn test_response_with_request_id() {
        let resp = DaemonResponse::ok(serde_json::json!({})).with_request_id(Some("req-1".into()));
        assert_eq!(resp.request_id.as_deref(), Some("req-1"));
    }

    /// The chat left in g9 step 2. Its commands are unknown on the wire, not
    /// commands that parse and then refuse.
    #[test]
    fn the_chat_commands_do_not_parse() {
        for frame in [
            serde_json::json!({"command": "reading.chat", "params": {}}),
            // The shape the chat accepted. The empty params above never parsed.
            serde_json::json!({"command": "reading.chat", "params": {"action": "config"}}),
            serde_json::json!({"command": "reading.exchange_context", "params": {"exchange_id": "x"}}),
        ] {
            let error = serde_json::from_value::<DaemonCommand>(frame.clone())
                .expect_err(&frame.to_string())
                .to_string();
            assert!(error.contains("unknown variant"), "{frame}: {error}");
        }
    }

    #[test]
    fn test_unknown_command_deserialize_fails() {
        let json = serde_json::json!({
            "command": "nonexistent.command",
            "params": {}
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    // -- parse_node_id -------------------------------------------------------

    #[test]
    fn test_parse_node_id_valid() {
        let (col, key) = handlers::parse_node_id("papers/p123").unwrap();
        assert_eq!(col, "papers");
        assert_eq!(key, "p123");
    }

    #[test]
    fn test_parse_node_id_no_slash() {
        assert!(handlers::parse_node_id("no_slash").is_err());
    }

    #[test]
    fn test_parse_node_id_multiple_slashes() {
        assert!(handlers::parse_node_id("a/b/c").is_err());
    }

    #[test]
    fn test_parse_node_id_empty_collection() {
        assert!(handlers::parse_node_id("/key").is_err());
    }

    #[test]
    fn test_parse_node_id_empty_key() {
        assert!(handlers::parse_node_id("col/").is_err());
    }

    // -- DB command serde roundtrips ------------------------------------------

    #[test]
    fn test_command_roundtrip_db_get() {
        let json = serde_json::json!({
            "command": "db.get",
            "params": { "collection": "sample_docs", "key": "key_001" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbGet(ref p)
                if p.collection == "sample_docs" && p.key == "key_001"
        ));
    }

    #[test]
    fn test_command_roundtrip_db_aql() {
        let json = serde_json::json!({
            "command": "db.aql",
            "params": { "aql": "RETURN 1", "limit": 5 }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbAql(ref p) if p.aql == "RETURN 1" && p.limit == Some(5)
        ));
    }

    #[test]
    fn test_command_roundtrip_db_collections() {
        let json = serde_json::json!({
            "command": "db.collections",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::DbCollections {}));
    }

    #[test]
    fn test_command_roundtrip_db_count() {
        let json = serde_json::json!({
            "command": "db.count",
            "params": { "collection": "chunks" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbCount(ref p) if p.collection == "chunks"
        ));
    }

    #[test]
    fn test_command_roundtrip_db_check() {
        let json = serde_json::json!({
            "command": "db.check",
            "params": { "document_id": "sample_docs/key_001" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbCheck(ref p) if p.document_id == "sample_docs/key_001"
        ));
    }

    #[test]
    fn test_command_roundtrip_db_recent_defaults() {
        let json = serde_json::json!({
            "command": "db.recent",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbRecent(ref p) if p.limit.is_none()
        ));
    }

    #[test]
    fn test_command_roundtrip_db_list() {
        let json = serde_json::json!({
            "command": "db.list",
            "params": { "collection": "sync", "limit": 50 }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbList(ref p)
                if p.collection.as_deref() == Some("sync") && p.limit == Some(50)
        ));
    }

    #[test]
    fn test_command_roundtrip_db_health() {
        let json = serde_json::json!({
            "command": "db.health",
            "params": { "verbose": true }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbHealth(ref p) if p.verbose
        ));
    }

    #[test]
    fn test_command_roundtrip_db_stats() {
        let json = serde_json::json!({
            "command": "db.stats",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::DbStats {}));
    }

    #[test]
    fn test_deny_unknown_fields_db_get() {
        let json = serde_json::json!({
            "command": "db.get",
            "params": { "collection": "test", "key": "k", "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_fields_db_aql() {
        let json = serde_json::json!({
            "command": "db.aql",
            "params": { "aql": "RETURN 1", "bogus": 42 }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    // -- AQL read-only enforcement --------------------------------------------

    #[tokio::test]
    async fn test_db_aql_rejects_insert() {
        let config = HadesConfig::with_database("fixture");
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let result = guarded_dispatch(
            &mock.pool,
            &config,
            DaemonCommand::DbAql(DbAqlParams {
                aql: "INSERT { foo: 1 } INTO test".to_string(),
                bind: None,
                limit: None,
            }),
        )
        .await;

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(
            err,
            DispatchError::Handler(HandlerError::InvalidParameter { .. })
        ));
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    #[tokio::test]
    async fn test_db_aql_rejects_remove() {
        let config = HadesConfig::with_database("fixture");
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let result = guarded_dispatch(
            &mock.pool,
            &config,
            DaemonCommand::DbAql(DbAqlParams {
                aql: "FOR d IN test REMOVE d IN test".to_string(),
                bind: None,
                limit: None,
            }),
        )
        .await;

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(
            err,
            DispatchError::Handler(HandlerError::InvalidParameter { .. })
        ));
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    /// The two forms that defeated the whitespace-splitting guard.
    ///
    /// Both are valid AQL and both plan to a modification node. Confirmed
    /// against a live server with `POST /_api/explain`, which plans without
    /// executing: `REMOVE(d)` yields a RemoveNode and `INSERT{...}` yields an
    /// InsertNode. Neither keyword is whitespace-delimited, so the old
    /// `split_whitespace()` comparison never saw either one.
    #[tokio::test]
    async fn test_db_aql_rejects_mutations_without_whitespace_delimiters() {
        let config = HadesConfig::with_database("fixture");
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        for aql in [
            "FOR d IN test REMOVE(d) IN test",
            r#"INSERT{"a":1} INTO test"#,
            "FOR d IN test\nREMOVE\td IN test",
        ] {
            let result = guarded_dispatch(
                &mock.pool,
                &config,
                DaemonCommand::DbAql(DbAqlParams {
                    aql: aql.to_string(),
                    bind: None,
                    limit: None,
                }),
            )
            .await;
            assert!(
                matches!(
                    result,
                    Err(DispatchError::Handler(
                        HandlerError::InvalidParameter { .. }
                    ))
                ),
                "mutating AQL was not rejected: {aql}"
            );
        }
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    /// Tightening the guard must not start rejecting read-only queries.
    ///
    /// A keyword after `.` is a field name and after `@` is a bind parameter,
    /// and a keyword embedded in a longer identifier is not a token at all.
    /// AQL reserves these words, so none of these can be a modification.
    #[tokio::test]
    async fn test_db_aql_allows_keywords_that_are_not_tokens() {
        assert_allowed_aql(r#"FOR d IN test FILTER d.remove == 1 RETURN d"#).await;
        assert_allowed_aql(r#"FOR d IN removeme RETURN d"#).await;
        assert_allowed_aql(r#"FOR d IN test FILTER d.x == @update RETURN d"#).await;
        assert_allowed_aql(r#"FOR d IN test RETURN d.insert"#).await;
    }

    /// Non-ASCII input must not panic the token scan.
    ///
    /// The stripper emits one space per non-ASCII byte precisely so its byte
    /// offsets stay aligned with the input's. Widening each byte to a `char`
    /// would desynchronize them and slicing could land mid-character.
    #[tokio::test]
    async fn test_db_aql_guard_handles_non_ascii() {
        assert_allowed_aql(r#"FOR d IN test FILTER d.name == 'Ünïcøde ünd Ümlaut' RETURN d"#).await;
    }

    #[tokio::test]
    async fn test_db_aql_rejects_update() {
        let config = HadesConfig::with_database("fixture");
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let result = guarded_dispatch(
            &mock.pool,
            &config,
            DaemonCommand::DbAql(DbAqlParams {
                aql: "FOR d IN test UPDATE d WITH { x: 1 } IN test".to_string(),
                bind: None,
                limit: None,
            }),
        )
        .await;

        assert!(result.is_err());
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    #[tokio::test]
    async fn test_db_aql_allows_return() {
        assert_allowed_aql(r#"RETURN 1"#).await;
    }

    // -- AQL string stripping -------------------------------------------------

    #[tokio::test]
    async fn test_db_aql_allows_insert_in_string() {
        assert_allowed_aql(r#"FOR d IN test FILTER d.title == "INSERT TITLE HERE" RETURN d"#).await;
    }

    #[tokio::test]
    async fn test_db_aql_allows_update_in_comment() {
        assert_allowed_aql(r#"FOR d IN test /* UPDATE note */ RETURN d"#).await;
    }

    // -- db_list profile validation -------------------------------------------

    #[tokio::test]
    async fn test_db_list_invalid_profile() {
        let config = HadesConfig::with_database("fixture");
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let result = guarded_dispatch(
            &mock.pool,
            &config,
            DaemonCommand::DbList(DbListParams {
                collection: Some("nonexistent_profile".into()),
                limit: Some(10),
                paper: None,
                fields: None,
            }),
        )
        .await;

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(
            err,
            DispatchError::Handler(HandlerError::InvalidParameter { .. })
        ));
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    // -- db_aql bind validation ------------------------------------------------

    #[tokio::test]
    async fn test_db_aql_rejects_non_object_bind() {
        let config = HadesConfig::with_database("fixture");
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let result = guarded_dispatch(
            &mock.pool,
            &config,
            DaemonCommand::DbAql(DbAqlParams {
                aql: "RETURN 1".to_string(),
                bind: Some(serde_json::json!([1, 2, 3])),
                limit: None,
            }),
        )
        .await;

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            matches!(err, DispatchError::Handler(HandlerError::InvalidParameter { ref name, .. }) if name == "bind")
        );
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    // -- Write command serde roundtrips ----------------------------------------

    #[test]
    fn test_command_roundtrip_db_insert() {
        let json = serde_json::json!({
            "command": "db.insert",
            "params": { "collection": "test", "data": {"title": "Hello"} }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::DbInsert(ref p) if p.collection == "test"));
    }

    #[test]
    fn test_command_roundtrip_db_update() {
        let json = serde_json::json!({
            "command": "db.update",
            "params": { "collection": "test", "key": "k1", "data": {"x": 1} }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbUpdate(ref p) if p.collection == "test" && p.key == "k1"
        ));
    }

    #[test]
    fn test_command_roundtrip_db_delete() {
        let json = serde_json::json!({
            "command": "db.delete",
            "params": { "collection": "test", "key": "k1" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbDelete(ref p) if p.collection == "test" && p.key == "k1"
        ));
    }

    #[test]
    fn test_command_roundtrip_db_purge() {
        let json = serde_json::json!({
            "command": "db.purge",
            "params": { "document_id": "sample_docs/key_001" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbPurge(ref p) if p.document_id == "sample_docs/key_001"
        ));
    }

    #[test]
    fn test_command_roundtrip_db_create_collection() {
        let json = serde_json::json!({
            "command": "db.create_collection",
            "params": { "name": "my_col", "collection_type": "edge" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbCreateCollection(ref p)
                if p.name == "my_col" && p.collection_type.as_deref() == Some("edge")
        ));
    }

    #[test]
    fn test_command_roundtrip_db_create_index() {
        let json = serde_json::json!({
            "command": "db.create_index",
            "params": { "collection": "embeddings", "dimension": 2048 }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbCreateIndex(ref p)
                if p.collection == "embeddings" && p.dimension == 2048 && p.metric == "cosine"
        ));
    }

    // -- deny_unknown_fields for write commands --------------------------------

    #[test]
    fn test_deny_unknown_fields_db_insert() {
        let json = serde_json::json!({
            "command": "db.insert",
            "params": { "collection": "test", "data": {}, "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_fields_db_purge() {
        let json = serde_json::json!({
            "command": "db.purge",
            "params": { "document_id": "test/1", "cascade": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    // -- Collection type parsing ----------------------------------------------

    #[tokio::test]
    async fn test_create_collection_invalid_type() {
        let mut config = HadesConfig::default();
        config.apply_cli_overrides(Some("fixture"), None);
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let result = guarded_dispatch(
            &mock.pool,
            &config,
            DaemonCommand::DbCreateCollection(DbCreateCollectionParams {
                name: "test".into(),
                collection_type: Some("invalid_type".into()),
            }),
        )
        .await;

        assert!(matches!(
            result.unwrap_err(),
            DispatchError::Handler(HandlerError::InvalidParameter { .. })
        ));
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    // ── Graph command tests ────────────────────────────────────────

    #[test]
    fn test_command_roundtrip_graph_traverse() {
        let json = serde_json::json!({
            "command": "db.graph.traverse",
            "params": {
                "start": "hope_axioms/ax_001",
                "direction": "outbound",
                "min_depth": 1,
                "max_depth": 3,
                "limit": 50,
                "graph": "nl_core"
            }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbGraphTraverse(ref p)
            if p.start == "hope_axioms/ax_001"
                && p.direction == "outbound"
                && p.min_depth == 1
                && p.max_depth == 3
                && p.limit == Some(50)
                && p.graph.as_deref() == Some("nl_core")
        ));
    }

    #[test]
    fn test_command_roundtrip_graph_traverse_defaults() {
        let json = serde_json::json!({
            "command": "db.graph.traverse",
            "params": { "start": "hope_axioms/ax_001" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbGraphTraverse(ref p)
            if p.start == "hope_axioms/ax_001"
                && p.direction == "outbound"
                && p.min_depth == 1
                && p.max_depth == 1
                && p.limit.is_none()
                && p.graph.is_none()
        ));
    }

    #[test]
    fn test_command_roundtrip_graph_shortest_path() {
        let json = serde_json::json!({
            "command": "db.graph.shortest_path",
            "params": {
                "source": "hope_axioms/ax_001",
                "target": "hope_axioms/ax_002",
                "direction": "outbound",
                "graph": "nl_core"
            }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbGraphShortestPath(ref p)
            if p.source == "hope_axioms/ax_001"
                && p.target == "hope_axioms/ax_002"
                && p.direction == "outbound"
                && p.graph.as_deref() == Some("nl_core")
        ));
    }

    #[test]
    fn test_command_roundtrip_graph_shortest_path_defaults() {
        let json = serde_json::json!({
            "command": "db.graph.shortest_path",
            "params": {
                "source": "hope_axioms/ax_001",
                "target": "hope_axioms/ax_002"
            }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbGraphShortestPath(ref p)
            if p.source == "hope_axioms/ax_001"
                && p.target == "hope_axioms/ax_002"
                && p.direction == "any"
                && p.graph.is_none()
        ));
    }

    #[test]
    fn test_command_roundtrip_graph_neighbors() {
        let json = serde_json::json!({
            "command": "db.graph.neighbors",
            "params": {
                "vertex": "hope_axioms/ax_001",
                "direction": "inbound",
                "limit": 10,
                "graph": "nl_core"
            }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbGraphNeighbors(ref p)
            if p.vertex == "hope_axioms/ax_001"
                && p.direction == "inbound"
                && p.limit == Some(10)
                && p.graph.as_deref() == Some("nl_core")
        ));
    }

    #[test]
    fn test_command_roundtrip_graph_list() {
        let json = serde_json::json!({
            "command": "db.graph.list",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::DbGraphList {}));
    }

    #[test]
    fn test_command_roundtrip_graph_create() {
        let json = serde_json::json!({
            "command": "db.graph.create",
            "params": {
                "name": "test_graph",
                "edge_definitions": [
                    {"collection": "edges", "from": ["v1"], "to": ["v2"]}
                ]
            }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbGraphCreate(ref p)
            if p.name == "test_graph" && p.edge_definitions.is_some()
        ));
    }

    #[test]
    fn test_command_roundtrip_graph_drop() {
        let json = serde_json::json!({
            "command": "db.graph.drop",
            "params": { "name": "test_graph", "drop_collections": true, "force": true }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::DbGraphDrop(ref p)
            if p.name == "test_graph" && p.drop_collections && p.force
        ));
    }

    #[test]
    fn test_deny_unknown_fields_graph_traverse() {
        let json = serde_json::json!({
            "command": "db.graph.traverse",
            "params": { "start": "col/key", "bogus": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_fields_graph_create() {
        let json = serde_json::json!({
            "command": "db.graph.create",
            "params": { "name": "test", "bogus": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_fields_graph_drop() {
        let json = serde_json::json!({
            "command": "db.graph.drop",
            "params": { "name": "test", "bogus": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_validate_direction() {
        // Valid directions.
        assert_eq!(
            handlers::validate_direction("outbound").unwrap(),
            "OUTBOUND"
        );
        assert_eq!(handlers::validate_direction("inbound").unwrap(), "INBOUND");
        assert_eq!(handlers::validate_direction("any").unwrap(), "ANY");

        // Invalid directions.
        assert!(handlers::validate_direction("backwards").is_err());
        assert!(handlers::validate_direction("OUTBOUND").is_err());
        assert!(handlers::validate_direction("").is_err());
    }

    // ── Task command tests ─────────────────────────────────────────

    #[test]
    fn test_command_roundtrip_task_list_defaults() {
        let json = serde_json::json!({
            "command": "task.list",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskList(ref p) if p.status.is_none() && p.limit.is_none()
        ));
    }

    #[test]
    fn test_command_roundtrip_task_list_filtered() {
        let json = serde_json::json!({
            "command": "task.list",
            "params": { "status": "open", "type": "bug", "limit": 20 }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskList(ref p)
                if p.status.as_deref() == Some("open")
                && p.task_type.as_deref() == Some("bug")
                && p.limit == Some(20)
        ));
    }

    #[test]
    fn test_command_roundtrip_task_show() {
        let json = serde_json::json!({
            "command": "task.show",
            "params": { "key": "task_abc123" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskShow(ref p) if p.key == "task_abc123"
        ));
    }

    #[test]
    fn test_command_roundtrip_task_create_defaults() {
        let json = serde_json::json!({
            "command": "task.create",
            "params": { "title": "Test task" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskCreate(ref p)
                if p.title == "Test task"
                && p.task_type == "task"
                && p.priority == "medium"
                && p.tags.is_empty()
        ));
    }

    #[test]
    fn test_command_roundtrip_task_update_tags() {
        let json = serde_json::json!({
            "command": "task.update",
            "params": {
                "key": "task_abc123",
                "add_tags": ["phase-7"],
                "remove_tags": ["draft"]
            }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskUpdate(ref p)
                if p.key == "task_abc123"
                && p.add_tags == vec!["phase-7"]
                && p.remove_tags == vec!["draft"]
        ));
    }

    #[test]
    fn test_command_roundtrip_task_close() {
        let json = serde_json::json!({
            "command": "task.close",
            "params": { "key": "task_abc123", "message": "Done" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskClose(ref p)
                if p.key == "task_abc123" && p.message.as_deref() == Some("Done")
        ));
    }

    #[test]
    fn test_command_roundtrip_task_start() {
        let json = serde_json::json!({
            "command": "task.start",
            "params": { "key": "task_abc123" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskStart(ref p) if p.key == "task_abc123"
        ));
    }

    #[test]
    fn test_command_roundtrip_task_context() {
        let json = serde_json::json!({
            "command": "task.context",
            "params": { "key": "task_abc123" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskContext(ref p) if p.key == "task_abc123"
        ));
    }

    #[test]
    fn test_deny_unknown_task_create() {
        let json = serde_json::json!({
            "command": "task.create",
            "params": { "title": "Test", "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_task_start() {
        let json = serde_json::json!({
            "command": "task.start",
            "params": { "key": "task_abc123", "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_task_list() {
        let json = serde_json::json!({
            "command": "task.list",
            "params": { "status": "open", "extra_field": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    // ── P7.5b: Workflow command roundtrip tests ─────────────────────

    #[test]
    fn test_command_roundtrip_task_review() {
        let json = serde_json::json!({
            "command": "task.review",
            "params": { "key": "task_abc123", "message": "ready for review" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskReview(ref p) if p.key == "task_abc123"
                && p.message.as_deref() == Some("ready for review")
        ));

        // Without message.
        let json2 = serde_json::json!({
            "command": "task.review",
            "params": { "key": "task_abc123" }
        });
        let cmd2: DaemonCommand = serde_json::from_value(json2).unwrap();
        assert!(matches!(
            cmd2,
            DaemonCommand::TaskReview(ref p) if p.message.is_none()
        ));
    }

    #[test]
    fn test_command_roundtrip_task_approve() {
        let json = serde_json::json!({
            "command": "task.approve",
            "params": { "key": "task_abc123" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskApprove(ref p) if p.key == "task_abc123" && !p.human
        ));

        // With human override.
        let json2 = serde_json::json!({
            "command": "task.approve",
            "params": { "key": "task_abc123", "human": true }
        });
        let cmd2: DaemonCommand = serde_json::from_value(json2).unwrap();
        assert!(matches!(
            cmd2,
            DaemonCommand::TaskApprove(ref p) if p.human
        ));
    }

    #[test]
    fn test_command_roundtrip_task_block() {
        let json = serde_json::json!({
            "command": "task.block",
            "params": {
                "key": "task_abc123",
                "message": "blocked by infra",
                "blocker": "task_def456"
            }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskBlock(ref p) if p.key == "task_abc123"
                && p.message.as_deref() == Some("blocked by infra")
                && p.blocker.as_deref() == Some("task_def456")
        ));

        // Without blocker.
        let json2 = serde_json::json!({
            "command": "task.block",
            "params": { "key": "task_abc123", "message": "waiting" }
        });
        let cmd2: DaemonCommand = serde_json::from_value(json2).unwrap();
        assert!(matches!(
            cmd2,
            DaemonCommand::TaskBlock(ref p) if p.blocker.is_none()
        ));
    }

    #[test]
    fn test_command_roundtrip_task_unblock() {
        let json = serde_json::json!({
            "command": "task.unblock",
            "params": { "key": "task_abc123" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskUnblock(ref p) if p.key == "task_abc123"
        ));
    }

    #[test]
    fn test_command_roundtrip_task_handoff() {
        let json = serde_json::json!({
            "command": "task.handoff",
            "params": { "key": "task_abc123", "message": "context for next session" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskHandoff(ref p) if p.key == "task_abc123"
                && p.message.as_deref() == Some("context for next session")
        ));
    }

    #[test]
    fn test_command_roundtrip_task_handoff_show() {
        let json = serde_json::json!({
            "command": "task.handoff_show",
            "params": { "key": "task_abc123" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskHandoffShow(ref p) if p.key == "task_abc123"
        ));
    }

    #[test]
    fn test_deny_unknown_task_review() {
        let json = serde_json::json!({
            "command": "task.review",
            "params": { "key": "task_abc123", "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_task_handoff() {
        let json = serde_json::json!({
            "command": "task.handoff",
            "params": { "key": "task_abc123", "message": "hi", "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_valid_transitions_contains_review() {
        use super::handlers::VALID_TRANSITIONS;
        assert!(VALID_TRANSITIONS.contains(&("in_progress", "in_review")));
    }

    #[test]
    fn test_valid_transitions_rejects_open_to_in_review() {
        use super::handlers::VALID_TRANSITIONS;
        assert!(!VALID_TRANSITIONS.contains(&("open", "in_review")));
    }

    #[test]
    fn test_valid_transitions_contains_block() {
        use super::handlers::VALID_TRANSITIONS;
        assert!(VALID_TRANSITIONS.contains(&("in_progress", "blocked")));
    }

    #[test]
    fn test_valid_transitions_rejects_closed_to_blocked() {
        use super::handlers::VALID_TRANSITIONS;
        assert!(!VALID_TRANSITIONS.contains(&("closed", "blocked")));
    }

    // ── P7.5c: Query/meta command roundtrip tests ───────────────────

    #[test]
    fn test_command_roundtrip_task_log() {
        let json = serde_json::json!({
            "command": "task.log",
            "params": { "key": "task_abc123", "limit": 10 }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskLog(ref p) if p.key == "task_abc123" && p.limit == Some(10)
        ));

        // Without limit (defaults to None).
        let json2 = serde_json::json!({
            "command": "task.log",
            "params": { "key": "task_abc123" }
        });
        let cmd2: DaemonCommand = serde_json::from_value(json2).unwrap();
        assert!(matches!(
            cmd2,
            DaemonCommand::TaskLog(ref p) if p.limit.is_none()
        ));
    }

    #[test]
    fn test_command_roundtrip_task_sessions() {
        let json = serde_json::json!({
            "command": "task.sessions",
            "params": { "key": "task_abc123" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskSessions(ref p) if p.key == "task_abc123"
        ));
    }

    #[test]
    fn test_command_roundtrip_task_dep_add() {
        let json = serde_json::json!({
            "command": "task.dep",
            "params": { "key": "task_abc123", "add": "task_def456" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskDep(ref p) if p.key == "task_abc123"
                && p.add.as_deref() == Some("task_def456")
                && p.remove.is_none()
                && !p.graph
        ));
    }

    #[test]
    fn test_command_roundtrip_task_dep_remove() {
        let json = serde_json::json!({
            "command": "task.dep",
            "params": { "key": "task_abc123", "remove": "task_def456" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskDep(ref p) if p.remove.as_deref() == Some("task_def456")
        ));
    }

    #[test]
    fn test_command_roundtrip_task_dep_show_graph() {
        let json = serde_json::json!({
            "command": "task.dep",
            "params": { "key": "task_abc123", "graph": true }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(
            cmd,
            DaemonCommand::TaskDep(ref p) if p.add.is_none() && p.remove.is_none() && p.graph
        ));
    }

    #[test]
    fn test_command_roundtrip_task_usage() {
        let json = serde_json::json!({
            "command": "task.usage",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::TaskUsage(_)));
    }

    #[test]
    fn test_command_roundtrip_task_graph_integration() {
        let json = serde_json::json!({
            "command": "task.graph_integration",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::TaskGraphIntegration(_)));
    }

    #[test]
    fn test_deny_unknown_task_log() {
        let json = serde_json::json!({
            "command": "task.log",
            "params": { "key": "task_abc123", "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    #[test]
    fn test_deny_unknown_task_dep() {
        let json = serde_json::json!({
            "command": "task.dep",
            "params": { "key": "task_abc123", "extra": true }
        });
        assert!(serde_json::from_value::<DaemonCommand>(json).is_err());
    }

    // ── Embedding command tests ───────────────────────────────────────

    #[test]
    fn test_command_roundtrip_embed_text() {
        let json = serde_json::json!({
            "command": "embed.text",
            "params": { "text": "hello world" }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        match cmd {
            DaemonCommand::EmbedText { ref text } => assert_eq!(text, "hello world"),
            other => panic!("expected EmbedText, got {other:?}"),
        }
        // Round-trip
        let serialized = serde_json::to_value(&cmd).unwrap();
        let _: DaemonCommand = serde_json::from_value(serialized).unwrap();
    }

    #[test]
    fn test_command_roundtrip_smell_check() {
        let json = serde_json::json!({
            "command": "smell.check",
            "params": { "path": "/tmp/test", "verbose": true }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        match cmd {
            DaemonCommand::SmellCheck(ref params) => {
                assert_eq!(params.path, "/tmp/test");
                assert!(params.verbose);
            }
            other => panic!("expected SmellCheck, got {other:?}"),
        }
        let serialized = serde_json::to_value(&cmd).unwrap();
        let _: DaemonCommand = serde_json::from_value(serialized).unwrap();
    }

    #[test]
    fn test_command_roundtrip_smell_verify() {
        let json = serde_json::json!({
            "command": "smell.verify",
            "params": { "path": "/tmp/test", "claims": ["CS-32", "CS-10"] }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        match cmd {
            DaemonCommand::SmellVerify(ref params) => {
                assert_eq!(params.path, "/tmp/test");
                assert_eq!(params.claims, &["CS-32", "CS-10"]);
            }
            other => panic!("expected SmellVerify, got {other:?}"),
        }
        let serialized = serde_json::to_value(&cmd).unwrap();
        let _: DaemonCommand = serde_json::from_value(serialized).unwrap();
    }

    #[test]
    fn test_command_roundtrip_link_code_smell() {
        let json = serde_json::json!({
            "command": "link_code_smell",
            "params": {
                "source_id": "conductor-rs",
                "smell_id": "CS-32",
                "enforcement": "static",
                "methods": ["method_a"],
                "summary": "test summary",
            }
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        match cmd {
            DaemonCommand::LinkCodeSmell(ref params) => {
                assert_eq!(params.source_id, "conductor-rs");
                assert_eq!(params.smell_id, "CS-32");
                assert_eq!(params.enforcement, "static");
                assert_eq!(params.methods, &["method_a"]);
                assert_eq!(params.summary.as_deref(), Some("test summary"));
            }
            other => panic!("expected LinkCodeSmell, got {other:?}"),
        }
        let serialized = serde_json::to_value(&cmd).unwrap();
        let _: DaemonCommand = serde_json::from_value(serialized).unwrap();
    }

    #[test]
    fn test_command_roundtrip_codebase_stats() {
        let json = serde_json::json!({
            "command": "codebase.stats",
            "params": {}
        });
        let cmd: DaemonCommand = serde_json::from_value(json).unwrap();
        assert!(matches!(cmd, DaemonCommand::CodebaseStats(_)));
        let serialized = serde_json::to_value(&cmd).unwrap();
        let _: DaemonCommand = serde_json::from_value(serialized).unwrap();
    }

    // test_smell_tier_classification removed in PR α: smell tier is now
    // read from each smell_spec document's `tier` field rather than
    // looked up in compile-time constants. The default-to-"unknown"
    // behavior for missing/unknown tiers is exercised inline at the
    // smell_check call site (`smell["tier"].as_str().unwrap_or("unknown")`).

    #[test]
    fn test_smell_key_prefix() {
        use super::handlers;
        assert_eq!(
            handlers::smell_key_prefix("CS-32"),
            Some("smell-032-".into())
        );
        assert_eq!(
            handlers::smell_key_prefix("CS-1"),
            Some("smell-001-".into())
        );
        assert_eq!(
            handlers::smell_key_prefix("CS-100"),
            Some("smell-100-".into())
        );
        assert_eq!(
            handlers::smell_key_prefix("cs-10"),
            Some("smell-010-".into())
        );
        assert_eq!(handlers::smell_key_prefix("not-a-smell"), None);
        assert_eq!(handlers::smell_key_prefix("CS-"), None);
        assert_eq!(handlers::smell_key_prefix(""), None);
        // Overflow: u32::MAX + 1 should return None, not "smell-000-"
        assert_eq!(handlers::smell_key_prefix("CS-99999999999"), None);
    }

    #[test]
    fn test_cosine_similarity() {
        use super::handlers;
        // Identical vectors
        let a = vec![1.0, 0.0, 0.0];
        assert!((handlers::cosine_similarity(&a, &a) - 1.0).abs() < 1e-6);
        // Orthogonal
        let b = vec![0.0, 1.0, 0.0];
        assert!(handlers::cosine_similarity(&a, &b).abs() < 1e-6);
        // Zero vector
        let z = vec![0.0, 0.0, 0.0];
        assert!(handlers::cosine_similarity(&a, &z).abs() < 1e-6);
    }

    #[test]
    fn test_is_comment_line() {
        use super::handlers;
        assert!(handlers::is_comment_line("  # comment", ".py"));
        assert!(handlers::is_comment_line("  // comment", ".rs"));
        assert!(handlers::is_comment_line("  /// doc comment", ".rs"));
        assert!(handlers::is_comment_line("  //! module doc", ".rs"));
        assert!(!handlers::is_comment_line("  let x = 1;", ".rs"));
        assert!(!handlers::is_comment_line("  x = 1", ".py"));
        assert!(handlers::is_comment_line("  // comment", ".ts"));
        assert!(handlers::is_comment_line("  # comment", ".yaml"));
    }

    #[test]
    fn test_candidate_doc_keys() {
        use super::handlers;
        use std::path::Path;

        // Single-file scan (root and file are the same): canonical key
        // is the file_key form. Basename variants follow as fallbacks.
        let keys =
            handlers::candidate_doc_keys(Path::new("conductor.rs"), Path::new("conductor.rs"));
        assert!(
            keys.contains(&"conductor_rs".into()),
            "canonical file_key form missing from {keys:?}"
        );
        assert!(keys.contains(&"conductor".into()));
        assert!(keys.contains(&"conductor-rs".into()));

        // Underscore-bearing stem: dashed-variant fallback exists.
        let keys2 =
            handlers::candidate_doc_keys(Path::new("my_module.py"), Path::new("my_module.py"));
        assert!(
            keys2.contains(&"my_module_py".into()),
            "canonical file_key form missing from {keys2:?}"
        );
        assert!(keys2.contains(&"my_module".into()));
        assert!(keys2.contains(&"my_module-py".into()));
        assert!(keys2.contains(&"my-module".into()));
        assert!(keys2.contains(&"my-module-py".into()));

        // Nested file relative to a scan root: canonical form uses the
        // relative path. This is the case that was broken before —
        // verify on `src/lib.rs` would only check `lib`/`lib-rs` and
        // never match the actually-stored `src_lib_rs` key.
        let keys3 = handlers::candidate_doc_keys(Path::new("/proj"), Path::new("/proj/src/lib.rs"));
        assert!(
            keys3.contains(&"src_lib_rs".into()),
            "canonical file_key form missing from {keys3:?}"
        );
        assert_eq!(
            keys3[0],
            crate::db::keys::scoped_file_key("/proj", "src/lib.rs")
        );
        // Basename fallbacks still present.
        assert!(keys3.contains(&"lib".into()));
        assert!(keys3.contains(&"lib-rs".into()));

        // Single-file scan with a deep absolute path: emit
        // path-suffix candidates so verify can match whichever
        // depth the file was ingested at.
        let keys4 = handlers::candidate_doc_keys(
            Path::new("/proj/src/lib.rs"), // scan_root == path
            Path::new("/proj/src/lib.rs"),
        );
        assert!(
            keys4.contains(&"lib_rs".into()),
            "shallow suffix missing from {keys4:?}"
        );
        assert!(
            keys4.contains(&"src_lib_rs".into()),
            "deeper suffix missing from {keys4:?}"
        );
        assert!(
            keys4.contains(&"proj_src_lib_rs".into()),
            "full-path suffix missing from {keys4:?}"
        );
    }

    #[test]
    fn test_access_tier_agent_safe() {
        // Spot-check representative agent-safe commands.
        let cmd = DaemonCommand::Orient(OrientParams { collection: None });
        assert_eq!(cmd.access_tier(), AccessTier::Agent);
        assert!(cmd.is_agent_safe());

        let cmd = DaemonCommand::DbGet(DbGetParams {
            fields: None,
            collection: "test".into(),
            key: "k".into(),
        });
        assert_eq!(cmd.access_tier(), AccessTier::Agent);

        let cmd = DaemonCommand::DbGraphTraverse(DbGraphTraverseParams {
            fields: None,
            start: "c/k".into(),
            direction: "outbound".into(),
            min_depth: 1,
            max_depth: 1,
            limit: None,
            graph: None,
        });
        assert_eq!(cmd.access_tier(), AccessTier::Agent);

        let cmd = DaemonCommand::TaskCreate(TaskCreateParams {
            title: "test".into(),
            description: None,
            task_type: "task".into(),
            parent: None,
            priority: "medium".into(),
            tags: vec![],
        });
        assert_eq!(cmd.access_tier(), AccessTier::Agent);
    }

    #[test]
    fn test_access_tier_admin() {
        let cmd = DaemonCommand::DbAql(DbAqlParams {
            aql: "RETURN 1".into(),
            bind: None,
            limit: None,
        });
        assert_eq!(cmd.access_tier(), AccessTier::Admin);
        assert!(!cmd.is_agent_safe());

        let cmd = DaemonCommand::DbInsert(DbInsertParams {
            collection: "test".into(),
            data: serde_json::json!({}),
        });
        assert_eq!(cmd.access_tier(), AccessTier::Admin);

        let cmd = DaemonCommand::DbGraphDrop(DbGraphDropParams {
            name: "g".into(),
            drop_collections: false,
            force: false,
        });
        assert_eq!(cmd.access_tier(), AccessTier::Admin);
    }

    #[test]
    fn test_access_tier_internal() {
        let cmd = DaemonCommand::Status(StatusParams { verbose: false });
        assert_eq!(cmd.access_tier(), AccessTier::Internal);

        let cmd = DaemonCommand::DbHealth(DbHealthParams { verbose: false });
        assert_eq!(cmd.access_tier(), AccessTier::Internal);

        let cmd = DaemonCommand::DbStats {};
        assert_eq!(cmd.access_tier(), AccessTier::Internal);
    }

    /// One verified entry per provider: liveness fields, or a short error (#225).
    #[test]
    fn verified_provider_status_shapes() {
        use crate::persephone::provider_registry::ProviderStatus;
        assert_eq!(
            handlers::verified_provider_status(
                "local-jina",
                Ok(ProviderStatus {
                    model: "jinaai/jina-embeddings-v4".into(),
                    space: "late".into(),
                    loaded: true,
                }),
            ),
            serde_json::json!({"id":"local-jina","model":"jinaai/jina-embeddings-v4","space":"late","loaded":true})
        );
        assert_eq!(
            handlers::verified_provider_status("local-jina", Err("connection refused".into())),
            serde_json::json!({"id":"local-jina","error":"connection refused"})
        );
    }

    /// The status probe sends only GET /v1/status, never POST /v1/verify; a missing
    /// socket is a short error that names no path; no section means no entry (#225).
    #[tokio::test]
    async fn verified_providers_probe_liveness_only() {
        use crate::config::{RegisteredProviderConfig, RegisteredProvidersConfig};
        use std::os::unix::fs::PermissionsExt;
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let mut config = crate::config::HadesConfig::default();
        assert!(handlers::verified_providers(&config).await.is_none());

        let directory = tempfile::tempdir().unwrap();
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let socket = directory.path().join("provider.sock");
        let listener = tokio::net::UnixListener::bind(&socket).unwrap();
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let server = tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line).await.unwrap();
                recorded.lock().unwrap().push(line.trim_end().to_string());
                loop {
                    let mut header = String::new();
                    if reader.read_line(&mut header).await.unwrap() == 0 || header == "\r\n" {
                        break;
                    }
                }
                let body = r#"{"model":"fixture/model","space":"late","loaded":false}"#;
                let wire = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = reader.get_mut().write_all(wire.as_bytes()).await;
            }
        });
        let missing = directory.path().join("absent.sock");
        config.registered_providers = Some(RegisteredProvidersConfig {
            registry_root: directory.path().join("registry"),
            providers: vec![
                RegisteredProviderConfig {
                    id: "live".into(),
                    socket: socket.clone(),
                    timeout_seconds: 120,
                    max_response_bytes: 1024 * 1024,
                },
                RegisteredProviderConfig {
                    id: "gone".into(),
                    socket: missing,
                    timeout_seconds: 120,
                    max_response_bytes: 1024 * 1024,
                },
            ],
        });
        let report = handlers::verified_providers(&config).await.unwrap();
        server.abort();
        let entries = report.as_array().unwrap();
        assert_eq!(entries.len(), 2);
        // The catalog orders providers by id.
        assert_eq!(entries[0]["id"], "gone");
        let error = entries[0]["error"].as_str().unwrap();
        assert!(!error.is_empty());
        assert!(
            !error.contains(directory.path().to_str().unwrap()),
            "{error}"
        );
        assert_eq!(
            entries[1],
            serde_json::json!({"id":"live","model":"fixture/model","space":"late","loaded":false})
        );
        assert_eq!(*requests.lock().unwrap(), ["GET /v1/status HTTP/1.1"]);
    }
}

/// `db.text` against a private socket (g10 step 1, s51). What the server does
/// with the query is proved in `tests/document_text.rs`.
#[cfg(test)]
mod db_text_tests {
    use super::*;
    use crate::service::{error_chain, handler_error_code};
    use cursor_mock::{Mock, Reply};
    use serde_json::json;

    fn row(row: Value) -> Reply {
        Reply::page(json!({"result": [row], "hasMore": false}))
    }

    async fn ask(
        mock: &Mock,
        document_id: &str,
        offset: Option<u64>,
        size: Option<u32>,
    ) -> Result<Value, HandlerError> {
        let command = DaemonCommand::DbText(DbTextParams {
            document_id: document_id.into(),
            offset,
            size,
        });
        match dispatch(&mock.pool, &HadesConfig::with_database("fixture"), command).await {
            Ok(data) => Ok(data),
            Err(DispatchError::Handler(error)) => Err(error),
            Err(other) => panic!("not a handler error: {other}"),
        }
    }

    #[test]
    fn db_text_has_its_wire_name_and_tier() {
        let command: DaemonCommand = serde_json::from_value(
            json!({"command": "db.text", "params": {"document_id": "documents/a"}}),
        )
        .unwrap();
        assert!(matches!(
            &command,
            DaemonCommand::DbText(p)
                if p.document_id == "documents/a" && p.offset.is_none() && p.size.is_none()
        ));
        assert_eq!(command.access_tier(), AccessTier::Agent);

        let with_path = json!({
            "command": "db.text", "params": {"document_id": "documents/a", "path": "/a"}
        });
        let error = serde_json::from_value::<DaemonCommand>(with_path).unwrap_err();
        assert!(
            error.to_string().contains("unknown field `path`"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn db_text_asks_the_server_to_cut() {
        let mut mock = Mock::new(vec![row(json!({
            "found": true, "held": true, "over": false, "total": 5, "part": "hello", "hash": "h"
        }))])
        .await;
        ask(&mock, "documents/a", None, None).await.unwrap();

        let body = mock.event("POST cursor").await;
        assert_eq!(body["memoryLimit"], 268_435_456_u64);
        assert_eq!(body["batchSize"], 1);
        assert_eq!(
            body["bindVars"],
            json!({"id": "documents/a", "offset": 0, "size": 32_768, "most": 16_777_216})
        );
        // The stored text may only be named as an argument of a function. A
        // query that returned it would move a whole book for one part.
        let aql = body["query"].as_str().unwrap();
        assert!(aql.contains("SUBSTRING_BYTES(row.full_text, "), "{aql}");
        for (at, _) in aql.match_indices("row.full_text") {
            assert!(aql[..at].ends_with('('), "{aql}");
        }
        assert!(!aql.contains("RETURN row"), "{aql}");
        assert!(mock.events.try_recv().is_err(), "one request, no more");
    }

    #[tokio::test]
    async fn a_reply_over_the_limit_is_refused_while_it_is_read() {
        // The row around the part puts the body just over 2 MiB. Written out,
        // not taken from `TEXT_REPLY_BYTES`, so a raised limit is seen.
        let part = "a".repeat(2 * 1024 * 1024);
        let mock = Mock::new(vec![row(json!({
            "found": true, "held": true, "over": false, "total": part.len(), "part": part, "hash": null
        }))])
        .await;
        let error = ask(&mock, "documents/a", None, None).await.unwrap_err();
        // The transport's own refusal, so the limit held before any parsing. A
        // broken connection has the same prefix, so the cause is checked too.
        let HandlerError::Query { source, .. } = &error else {
            panic!("{error:?}");
        };
        assert!(
            source
                .to_string()
                .contains("response body rejected: length limit exceeded"),
            "{source}"
        );
    }

    #[tokio::test]
    async fn a_bad_id_or_size_sends_nothing() {
        let mut mock = Mock::new(vec![]).await;
        const FORM: &str =
            "invalid parameter 'document_id': a document id has the form documents/KEY";
        const CODE: &str = "invalid parameter 'document_id': only rows of documents are read \
                            here. The text of a code file is in codebase_chunks, one row for \
                            each chunk, found by file_key";
        const SIZE: &str = "invalid parameter 'size': a part is 1024 to 262144 bytes";
        let long = format!("documents/{}", "k".repeat(255));
        for (id, size, text) in [
            ("a", None, FORM),
            ("chunks/a", None, FORM),
            ("documents/a/b", None, FORM),
            ("documents/", None, FORM),
            (long.as_str(), None, FORM),
            ("codebase_files/a", None, CODE),
            ("documents/a", Some(1_023), SIZE),
            ("documents/a", Some(262_145), SIZE),
        ] {
            let error = ask(&mock, id, None, size).await.unwrap_err();
            assert_eq!(error.to_string(), text, "{id} {size:?}");
            assert_eq!(handler_error_code(&error), "INVALID_PARAMS");
        }
        assert!(mock.events.try_recv().is_err(), "nothing may be sent");
    }

    #[tokio::test]
    async fn the_longest_key_and_both_size_limits_are_accepted() {
        let id = format!("documents/{}", "k".repeat(254));
        for size in [MIN_TEXT_PART, MAX_TEXT_PART] {
            let mock = Mock::new(vec![row(json!({
                "found": true, "held": true, "over": false, "total": 5, "part": "hello", "hash": "h"
            }))])
            .await;
            ask(&mock, &id, None, Some(size)).await.unwrap();
        }
    }

    #[tokio::test]
    async fn the_reply_has_exactly_these_fields() {
        let mock = Mock::new(vec![row(json!({
            "found": true, "held": true, "over": false, "total": 5, "part": "hello", "hash": "h"
        }))])
        .await;
        assert_eq!(
            ask(&mock, "documents/a", None, None).await.unwrap(),
            json!({
                "document_id": "documents/a", "content_hash": "h", "total_bytes": 5,
                "offset": 0, "next": null, "text": "hello"
            })
        );
    }

    /// `next` counts bytes, and AQL's division may write a whole number as `9.0`.
    #[tokio::test]
    async fn next_is_the_byte_after_the_part() {
        let mock = Mock::new(vec![row(json!({
            "found": true, "held": true, "over": false, "total": 9.0, "part": "é€", "hash": null
        }))])
        .await;
        assert_eq!(
            ask(&mock, "documents/a", Some(2), None).await.unwrap(),
            json!({
                "document_id": "documents/a", "content_hash": null, "total_bytes": 9,
                "offset": 2, "next": 7, "text": "é€"
            })
        );
    }

    #[tokio::test]
    async fn each_refusal_has_its_text_and_code() {
        let none = json!({"found": false, "held": false, "over": false, "total": null, "part": null, "hash": null});
        let no_text = json!({"found": true, "held": false, "over": false, "total": null, "part": null, "hash": "h"});
        let no_part = json!({"found": true, "held": true, "over": false, "total": 5, "part": null, "hash": "h"});
        let missing_collection = || Reply {
            status: 404,
            body: json!({
                "error": true, "code": 404, "errorNum": 1203,
                "errorMessage": "collection or view not found: documents"
            }),
            gate: None,
        };
        for (reply, offset, code, text) in [
            (row(none), 0, "NOT_FOUND", "document not found: documents/a"),
            (
                missing_collection(),
                0,
                "NOT_FOUND",
                "document not found: documents/a",
            ),
            (
                row(no_text),
                0,
                "INVALID_PARAMS",
                "invalid parameter 'document_id': documents/a holds no stored text",
            ),
            (
                row(no_part.clone()),
                6,
                "INVALID_PARAMS",
                "invalid parameter 'offset': documents/a holds 5 bytes of text, and 6 is past \
                 the end",
            ),
            (
                row(no_part),
                3,
                "INVALID_PARAMS",
                "invalid parameter 'offset': 3 is inside a character of documents/a. The next \
                 value of a reply is always the start of one",
            ),
        ] {
            let mock = Mock::new(vec![reply]).await;
            let error = ask(&mock, "documents/a", Some(offset), None)
                .await
                .unwrap_err();
            assert_eq!(error.to_string(), text);
            assert_eq!(handler_error_code(&error), code, "{text}");
        }
    }

    /// An HTTP 500 as ArangoDB answers a query that failed while it ran.
    fn failed_query(error_num: u32, message: &str) -> Reply {
        Reply {
            status: 500,
            body: json!({
                "error": true, "code": 500, "errorNum": error_num, "errorMessage": message
            }),
            gate: None,
        }
    }

    #[tokio::test]
    async fn a_text_the_server_cannot_cut_is_refused_by_name() {
        let mock = Mock::new(vec![failed_query(
            32,
            "AQL: query would use more memory than allowed (while executing)",
        )])
        .await;
        let error = ask(&mock, "documents/a", None, None).await.unwrap_err();
        assert_eq!(handler_error_code(&error), "TEXT_TOO_LARGE");
        // The whole chain, because that is what a caller gets: the database's
        // own words must not follow the refusal.
        assert_eq!(error_chain(&error), TOO_LARGE);
    }

    /// The refusal of both limits. The figure is written out, so a changed
    /// constant is seen.
    const TOO_LARGE: &str = "documents/a holds more text than db_text reads. The most is \
                             16777216 characters, and less when the database server's memory \
                             limit stops the cut";

    /// The query's memory limit does not count the strings that `TO_HEX` and
    /// `SUBSTRING_BYTES` build, so each stands behind the test of the length.
    /// In its own expression, because the server may run a calculation before
    /// a `FILTER` that stands above it.
    #[tokio::test]
    async fn the_length_is_checked_before_any_text_is_built() {
        let mut mock = Mock::new(vec![row(json!({
            "found": true, "held": true, "over": true, "total": null, "part": null, "hash": "h"
        }))])
        .await;
        let error = ask(&mock, "documents/a", None, None).await.unwrap_err();
        assert_eq!(handler_error_code(&error), "TEXT_TOO_LARGE");
        assert_eq!(error_chain(&error), TOO_LARGE);

        let body = mock.event("POST cursor").await;
        assert_eq!(body["bindVars"]["most"], 16_777_216);
        let aql = body["query"].as_str().unwrap();
        assert!(!aql.contains("16777216"), "{aql}");
        let mut rest = aql;
        for step in [
            "LET over = held AND LENGTH(row.full_text) > @most ",
            "LET total = held AND NOT over ? LENGTH(TO_HEX(row.full_text)) / 2 : null ",
            "LET want = total == null ? 0 : ",
            "LET cut = back < want ? SUBSTRING_BYTES(row.full_text, @offset, want - back) : null ",
        ] {
            let at = rest
                .find(step)
                .unwrap_or_else(|| panic!("no `{step}`, or out of order: {aql}"));
            rest = &rest[at + step.len()..];
        }
        assert_eq!(aql.matches("TO_HEX").count(), 1, "{aql}");
        assert_eq!(aql.matches("SUBSTRING_BYTES").count(), 1, "{aql}");
    }

    /// The global limit has the number and the status of the query's own
    /// limit, but there the text is not the cause.
    #[tokio::test]
    async fn another_database_failure_keeps_its_code() {
        for (error_num, message) in [
            (3, "out of memory (while executing)"),
            (32, "AQL: global memory limit exceeded (while executing)"),
        ] {
            let mock = Mock::new(vec![failed_query(error_num, message)]).await;
            let error = ask(&mock, "documents/a", None, None).await.unwrap_err();
            assert_eq!(handler_error_code(&error), "QUERY_FAILED", "{message}");
            assert_eq!(
                error_chain(&error),
                format!(
                    "failed to read the text of documents/a: ArangoDB 500: {message} \
                     (error {error_num})"
                )
            );
        }
    }

    /// `source_sha256` is a hash of the text and would read as a file's hash.
    /// The choice is made in the query, because `file_ingestion` holds paths.
    #[tokio::test]
    async fn the_query_picks_the_hash_of_the_file() {
        let mut mock = Mock::new(vec![row(json!({
            "found": true, "held": true, "over": false, "total": 5, "part": "hello", "hash": "h"
        }))])
        .await;
        ask(&mock, "documents/a", None, None).await.unwrap();

        let body = mock.event("POST cursor").await;
        let aql = body["query"].as_str().unwrap();
        assert!(aql.contains("row.content_hash"), "{aql}");
        assert!(!aql.contains("source_sha256"), "{aql}");
        let ingestion: Vec<_> = aql.match_indices("file_ingestion").collect();
        assert_eq!(ingestion.len(), 1, "{aql}");
        assert!(
            aql[ingestion[0].0..].starts_with("file_ingestion.content_sha256"),
            "{aql}"
        );
    }
}

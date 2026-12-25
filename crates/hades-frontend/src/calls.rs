//! Every tool call the viewer makes (g9 step 2).
//!
//! The viewer holds a person's credential, so what a page can make it do is
//! this file and nothing more. A page picks one of the methods of [`Calls`] and
//! gives it an id, a word or a text. It never names a tool, a field or a
//! collection to search, and what it does give is checked before anything is
//! sent. The one collection that comes from a page is the first half of a
//! document's id, and [`split_id`] holds its rule.
//!
//! `hades-core/testdata/viewer/calls.json` holds the same calls as data, and
//! `replies/` beside it what the endpoint answers. The tests here and the tests
//! of the endpoint read the same files, because this crate depends on no other
//! HADES crate.
//!
//! A reply that lacks what the page needs is an error with the code
//! `BAD_REPLY`. It is never a shorter list.

// used from the next task on (g9 step 2)
#![allow(dead_code)]

use std::collections::BTreeSet;
use std::str::FromStr;
use std::time::Instant;

use axum::http::StatusCode;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::{Semaphore, SemaphorePermit};

use crate::contract::{ChunkText, Edge, GraphDelta, INTERNAL_FIELDS, Node, label_for};
use crate::mcp_client::{McpClient, ToolError};

/// Calls in flight at once. The endpoint shares one budget between all its
/// clients, and a page that asks faster than this gets a refusal, not a queue.
const SLOTS: usize = 4;

const LIST_ROWS: u32 = 200;
const SEARCH_HITS: u32 = 10;
const NEIGHBOR_ROWS: u32 = 100;

/// The most rows `db_lookup` gives. It says neither that it stopped there nor
/// in which order the rows are.
const LOOKUP_ROWS: usize = 1000;

/// The most figures ingest stores for one document, so one lookup gives them
/// all. Without a limit the endpoint gives ten.
const DOC_FIGURES: usize = 100;

/// The largest part `db_text` gives.
const TEXT_PART_BYTES: u32 = 262_144;

const MAX_COLLECTION_BYTES: usize = 256;
/// ArangoDB's own limit for a document key.
const MAX_KEY_BYTES: usize = 254;
const MAX_GRAPH_BYTES: usize = 256;
const MAX_SEARCH_BYTES: usize = 2048;
const MAX_MESSAGE_CHARS: usize = 500;
const MAX_CODE_BYTES: usize = 64;

/// An array of numbers from this length on is an embedding vector.
const VECTOR_MIN_LEN: usize = 32;

const INVALID_PARAMS: &str = "INVALID_PARAMS";
const VIEWER_BUSY: &str = "VIEWER_BUSY";
const BAD_REPLY: &str = "BAD_REPLY";
const NOT_FOUND: &str = "NOT_FOUND";

/// What [`Calls`] needs of the MCP client. The tests hold an endpoint in memory
/// in its place.
pub(crate) trait Endpoint: Send + Sync + 'static {
    /// The caller's database.
    fn database(&self) -> &str;

    /// One tool call. Gives the `data` of the reply.
    fn call(
        &self,
        tool: &'static str,
        arguments: Value,
    ) -> impl Future<Output = Result<Value, ToolError>> + Send;
}

impl Endpoint for McpClient {
    fn database(&self) -> &str {
        McpClient::database(self)
    }

    fn call(
        &self,
        tool: &'static str,
        arguments: Value,
    ) -> impl Future<Output = Result<Value, ToolError>> + Send {
        McpClient::call(self, tool, arguments)
    }
}

// ---------------------------------------------------------------------------
// What the page gets
// ---------------------------------------------------------------------------

/// The two sets of collections that can be listed and searched. A page picks
/// one by its word, so no collection name in a list, a search or a lookup comes
/// from the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Corpus {
    Default,
    Codebase,
}

impl Corpus {
    /// The endpoint's name for it.
    fn profile(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Codebase => "codebase",
        }
    }

    /// The collection of its documents or files.
    fn parents(self) -> &'static str {
        match self {
            Self::Default => "documents",
            Self::Codebase => "codebase_files",
        }
    }

    fn chunks(self) -> &'static str {
        match self {
            Self::Default => "chunks",
            Self::Codebase => "codebase_chunks",
        }
    }

    /// The field of a chunk that holds the key of its document or file.
    fn parent_field(self) -> &'static str {
        match self {
            Self::Default => "parent_key",
            Self::Codebase => "file_key",
        }
    }

    fn list_fields(self) -> [&'static str; 4] {
        match self {
            Self::Default => ["_id", "_key", "title", "external_id"],
            Self::Codebase => ["_id", "_key", "path", "language"],
        }
    }
}

impl FromStr for Corpus {
    type Err = CallError;

    fn from_str(word: &str) -> Result<Self, CallError> {
        match word {
            "default" => Ok(Self::Default),
            "codebase" => Ok(Self::Codebase),
            _ => Err(CallError::invalid(
                "the corpus must be default or codebase".into(),
            )),
        }
    }
}

/// What the page shows before anything is opened.
#[derive(Debug, Serialize)]
pub struct Start {
    pub database: String,
    pub graphs: Vec<GraphInfo>,
    pub collections: Vec<CollectionInfo>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct GraphInfo {
    pub name: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CollectionInfo {
    pub name: String,
    /// `document` or `edge`.
    #[serde(rename = "type")]
    pub kind: String,
    pub count: u64,
}

/// Documents or files, by label.
#[derive(Debug, Serialize)]
pub struct Listing {
    pub rows: Vec<Row>,
    /// How many there are. It is more than `rows` holds when the list is cut.
    pub total: u64,
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub id: String,
    pub label: String,
}

#[derive(Debug, Serialize)]
pub struct Hit {
    pub corpus: Corpus,
    /// The key of the document or file.
    pub parent: String,
    pub parent_id: String,
    /// Which chunk of it. [`Calls::passage`] finds that chunk's id.
    pub index: Option<u32>,
    pub title: String,
    pub text: String,
}

/// The text of a document or file, by chunk.
#[derive(Debug, Serialize)]
pub struct Text {
    pub chunks: Vec<ChunkText>,
    /// False when chunks may be missing. Which ones is then unknown.
    pub whole: bool,
}

/// What the document page shows of a document before its text (g10 step 1).
#[derive(Debug, Serialize, Deserialize)]
pub struct Doc {
    #[serde(rename(deserialize = "_id"))]
    pub id: String,
    /// Native ingest writes no title.
    pub title: Option<String>,
    /// When ingest read the file.
    #[serde(rename(deserialize = "ingested_at"))]
    pub read_at: Option<String>,
    /// The field `content_hash` of the row and nothing else. The model-bound
    /// pipeline keeps the hash of the file elsewhere, and `db_text` looks there
    /// too. So this can be null where [`TextPart::content_hash`] is not, and
    /// that one is the hash to use.
    pub content_hash: Option<String>,
}

/// One part of a document's stored text. Every position counts bytes of UTF-8.
/// When the document is read again between two calls, a part of each reading can
/// be valid alone, so a caller that joins parts compares `content_hash` and
/// `total_bytes` with those of the first part.
#[derive(Debug, Serialize, Deserialize)]
pub struct TextPart {
    /// The hash of the file the document was read from, when one is stored.
    pub content_hash: Option<String>,
    /// The length of the whole text.
    pub total_bytes: u64,
    pub offset: u64,
    /// Where the next part starts. None when this part reaches the end.
    pub next: Option<u64>,
    pub text: String,
}

/// One picture of a document, without its pixels.
#[derive(Debug, Serialize, Deserialize)]
pub struct Figure {
    #[serde(rename(deserialize = "_key"))]
    pub key: String,
    /// `figure` for a picture in the document, `file` when the document is one.
    pub kind: String,
    pub index: u32,
    pub page_no: Option<u32>,
    pub caption: Option<String>,
    /// The byte of the stored text where the picture's mark starts, when known.
    pub text_offset: Option<u64>,
    pub chunk_key: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

/// The place of a passage in the stored text. Both ends count bytes of UTF-8,
/// and `end` is the first byte after it. The fields of a chunk that hold them
/// are named `start_char` and `end_char`, and they count bytes too.
#[derive(Debug, PartialEq, Serialize)]
pub struct Span {
    pub start: u64,
    pub end: u64,
}

/// Why the page gets no data. It never holds the token: [`ToolError`] holds
/// none, and the texts of this file name no input.
#[derive(Debug)]
pub struct CallError {
    pub status: StatusCode,
    pub code: String,
    pub message: String,
}

impl CallError {
    /// Both texts can come from the endpoint. The code goes into a log line, so
    /// anything but a plain word is replaced.
    fn new(code: &str, message: &str) -> Self {
        let plain = (1..=MAX_CODE_BYTES).contains(&code.len())
            && code
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        let code = if plain { code } else { "TOOL_ERROR" };
        Self {
            status: status_of(code),
            code: code.into(),
            message: message
                .chars()
                .filter(|c| !is_unseen(*c))
                .take(MAX_MESSAGE_CHARS)
                .collect(),
        }
    }

    fn invalid(message: String) -> Self {
        Self::new(INVALID_PARAMS, &message)
    }

    /// For a reply that has its fields and cannot be right. [`Calls::ask`] has
    /// logged its call as OK by then, so this writes a line of its own.
    fn bad_reply(tool: &'static str, why: &str) -> Self {
        tracing::warn!(tool, code = BAD_REPLY, "a reply was refused");
        Self::new(BAD_REPLY, &format!("the reply to {tool} {why}"))
    }
}

/// Control characters, line separators and the marks that set the direction of
/// a text. The last could make an endpoint's text read as another one.
fn is_unseen(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{61c}'
                | '\u{200e}'
                | '\u{200f}'
                | '\u{2028}'..='\u{202e}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn status_of(code: &str) -> StatusCode {
    match code {
        INVALID_PARAMS => StatusCode::BAD_REQUEST,
        "REFUSED" => StatusCode::FORBIDDEN,
        NOT_FOUND => StatusCode::NOT_FOUND,
        "MCP_RESPONSE_TOO_LARGE" | "TEXT_TOO_LARGE" => StatusCode::PAYLOAD_TOO_LARGE,
        VIEWER_BUSY | "MCP_BUSY" | "DATABASE_UNAVAILABLE" => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::BAD_GATEWAY,
    }
}

// ---------------------------------------------------------------------------
// What the endpoint sends
// ---------------------------------------------------------------------------
//
// A field that is not an `Option` is one the page cannot do without. Extra
// fields are ignored, or kept in `rest`.

#[derive(Deserialize)]
struct GraphsReply {
    graphs: Vec<GraphInfo>,
}

#[derive(Deserialize)]
struct CollectionsReply {
    collections: Vec<CollectionInfo>,
}

/// `db_list`.
#[derive(Deserialize)]
struct ListReply {
    documents: Vec<Document>,
    full_count: u64,
}

/// The place of a chunk in its document. Some rows hold it as a string of
/// digits, and the viewer read those before g9 step 2 too.
#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(try_from = "Value")]
struct ChunkIndex(u32);

impl TryFrom<Value> for ChunkIndex {
    type Error = &'static str;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let index = match &value {
            Value::Number(number) => number.as_u64().and_then(|n| u32::try_from(n).ok()),
            // `parse` alone would take a plus sign.
            Value::String(text) if text.bytes().all(|b| b.is_ascii_digit()) => text.parse().ok(),
            _ => None,
        };
        index.map(Self).ok_or("not a chunk index")
    }
}

/// `db_query`.
#[derive(Deserialize)]
struct SearchReply {
    results: Vec<HitRow>,
}

#[derive(Deserialize)]
struct HitRow {
    parent_key: String,
    chunk_index: Option<ChunkIndex>,
    text: Option<String>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct LookupReply<R> {
    documents: Vec<R>,
}

#[derive(Deserialize)]
struct ChunkId {
    #[serde(rename = "_id")]
    id: String,
    chunk_index: Option<ChunkIndex>,
}

#[derive(Deserialize)]
struct ChunkRow {
    chunk_index: ChunkIndex,
    text: String,
}

/// Where a chunk lies in the text of its document (g10 step 1). The positions
/// are plain numbers: no writer in this repository makes strings of them.
#[derive(Deserialize)]
struct PlaceRow {
    parent_key: String,
    chunk_index: Option<ChunkIndex>,
    start_char: Option<u64>,
    end_char: Option<u64>,
    /// The model-bound pipeline writes this in place of the two fields above.
    span: Option<ByteSpan>,
}

#[derive(Deserialize)]
struct ByteSpan {
    start_byte: u64,
    end_byte: u64,
}

impl PlaceRow {
    /// The place, if this is a chunk of `document`. A row that lacks an end is
    /// an error: a span from 0 would open the document at the wrong words.
    fn span_in(self, document: &str, tool: &'static str) -> Result<Span, CallError> {
        if self.parent_key != document {
            return Err(CallError::new(
                NOT_FOUND,
                "the passage is of another document",
            ));
        }
        let (start, end) = match (self.start_char, self.end_char, self.span) {
            (Some(start), Some(end), _) => (start, end),
            (None, None, Some(span)) => (span.start_byte, span.end_byte),
            _ => return Err(CallError::bad_reply(tool, "lacks the place of the passage")),
        };
        if end < start {
            return Err(CallError::bad_reply(
                tool,
                "has a passage that ends before it starts",
            ));
        }
        Ok(Span { start, end })
    }
}

#[derive(Deserialize)]
struct NeighborsReply {
    results: Vec<NeighborRow>,
}

#[derive(Deserialize)]
struct NeighborRow {
    /// Null when the edge points at a document that is gone. The function is
    /// named so that a row with no `vertex` at all is an error: serde takes a
    /// missing `Option` for a null, and the list would then be short in silence.
    #[serde(deserialize_with = "Option::deserialize")]
    vertex: Option<Document>,
    edge: EdgeRow,
}

#[derive(Deserialize)]
struct EdgeRow {
    #[serde(rename = "_id")]
    id: String,
    #[serde(rename = "_from")]
    from: String,
    #[serde(rename = "_to")]
    to: String,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Deserialize)]
struct Document {
    #[serde(rename = "_id")]
    id: String,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

impl Document {
    /// Native ingest writes no title, so the key is often the label.
    fn label(&self) -> String {
        let key = self.id.split_once('/').map_or("", |(_, key)| key);
        label_for(&self.rest, key)
    }
}

impl From<Document> for Row {
    fn from(document: Document) -> Self {
        Self {
            label: document.label(),
            id: document.id,
        }
    }
}

impl From<Document> for Node {
    fn from(document: Document) -> Self {
        Self {
            label: document.label(),
            collection: collection_of(&document.id),
            id: document.id,
            degree: 0,
            attrs: attrs(document.rest),
        }
    }
}

impl From<EdgeRow> for Edge {
    fn from(edge: EdgeRow) -> Self {
        Self {
            collection: collection_of(&edge.id),
            id: edge.id,
            source: edge.from,
            target: edge.to,
            attrs: attrs(edge.rest),
        }
    }
}

fn collection_of(id: &str) -> String {
    id.split_once('/')
        .map_or("", |(collection, _)| collection)
        .into()
}

/// The fields the page shows. The endpoint leaves out `embedding` by its name.
/// A vector under any other name (`structural_embedding`) is replaced by its
/// length here, because the page shows no more of it.
fn attrs(mut fields: Map<String, Value>) -> Map<String, Value> {
    fields.retain(|name, _| !INTERNAL_FIELDS.contains(&name.as_str()));
    for value in fields.values_mut() {
        if let Value::Array(items) = value
            && items.len() >= VECTOR_MIN_LEN
            && items.iter().all(Value::is_number)
        {
            *value = json!({"dims": items.len()});
        }
    }
    fields
}

// ---------------------------------------------------------------------------
// What a page may send
// ---------------------------------------------------------------------------

/// A document's id as its collection and its key.
///
/// A name that begins with `_` is one of ArangoDB's own collections, such as
/// `_graphs`. No list, graph or search of the viewer leads to one, so a page
/// that asks for one did not get the id from here.
fn split_id(id: &str) -> Result<(&str, &str), CallError> {
    let invalid = || CallError::invalid("the id must be collection/key".into());
    let (collection, key) = id.split_once('/').ok_or_else(invalid)?;
    let name = (1..=MAX_COLLECTION_BYTES).contains(&collection.len())
        && !collection.starts_with('_')
        && collection
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !name {
        return Err(invalid());
    }
    check_key(key)?;
    Ok((collection, key))
}

fn check_key(key: &str) -> Result<(), CallError> {
    check_text("the key", key, MAX_KEY_BYTES)?;
    if key.contains('/') {
        return Err(CallError::invalid("the key must hold no /".into()));
    }
    Ok(())
}

fn check_text(what: &str, text: &str, max: usize) -> Result<(), CallError> {
    if (1..=max).contains(&text.len()) && !text.contains(char::is_control) {
        return Ok(());
    }
    Err(CallError::invalid(format!(
        "{what} must be 1 to {max} bytes with no control character"
    )))
}

// ---------------------------------------------------------------------------
// The calls
// ---------------------------------------------------------------------------

/// The viewer's calls to one endpoint. Every method checks its input, takes one
/// slot or gives up at once, and then calls.
pub struct Calls<E> {
    endpoint: E,
    slots: Semaphore,
}

impl<E: Endpoint> Calls<E> {
    pub fn new(endpoint: E) -> Self {
        Self {
            endpoint,
            slots: Semaphore::new(SLOTS),
        }
    }

    pub fn database(&self) -> &str {
        self.endpoint.database()
    }

    /// The named graphs and the collections.
    pub async fn start(&self) -> Result<Start, CallError> {
        let _slot = self.slot()?;
        let graphs: GraphsReply = self.ask("graph_list", json!({})).await?;
        let collections: CollectionsReply = self.ask("db_collections", json!({})).await?;
        Ok(Start {
            database: self.database().into(),
            graphs: graphs.graphs,
            collections: collections.collections,
        })
    }

    /// Up to 200 documents or files, and how many there are. Which 200 is the
    /// database's choice: `db_list` has no order and no second page.
    pub async fn list(&self, corpus: Corpus) -> Result<Listing, CallError> {
        let _slot = self.slot()?;
        let reply: ListReply = self
            .ask(
                "db_list",
                json!({
                    "collection": corpus.profile(),
                    "limit": LIST_ROWS,
                    "fields": corpus.list_fields(),
                }),
            )
            .await?;
        let mut rows: Vec<Row> = reply.documents.into_iter().map(Row::from).collect();
        rows.sort_by(|a, b| (&a.label, &a.id).cmp(&(&b.label, &b.id)));
        Ok(Listing {
            rows,
            total: reply.full_count,
        })
    }

    /// The ten passages nearest to `text`, best first.
    pub async fn search(&self, corpus: Corpus, text: &str) -> Result<Vec<Hit>, CallError> {
        let text = text.trim();
        // A text may hold line breaks, so only its length is checked.
        if !(1..=MAX_SEARCH_BYTES).contains(&text.len()) {
            return Err(CallError::invalid(format!(
                "the search text must be 1 to {MAX_SEARCH_BYTES} bytes"
            )));
        }
        let _slot = self.slot()?;
        let reply: SearchReply = self
            .ask(
                "db_query",
                json!({
                    "text": text,
                    "collection": corpus.profile(),
                    "limit": SEARCH_HITS,
                    // The page shows no figures, and a search for them costs time.
                    "figure_limit": 0,
                }),
            )
            .await?;
        let hit = |row: HitRow| Hit {
            corpus,
            parent_id: format!("{}/{}", corpus.parents(), row.parent_key),
            title: label_for(&row.rest, &row.parent_key),
            parent: row.parent_key,
            index: row.chunk_index.map(|index| index.0),
            text: row.text.unwrap_or_default(),
        };
        Ok(reply.results.into_iter().map(hit).collect())
    }

    /// The id of chunk `index` of a document or file, if it is found. A search
    /// hit has no chunk id, so this is asked when a person opens one.
    ///
    /// None does not prove that there is no such chunk: the lookup stops at
    /// 1,000 rows in no order, so the chunk of a longer document can be among
    /// the rows that did not come.
    pub async fn passage(
        &self,
        corpus: Corpus,
        parent: &str,
        index: u32,
    ) -> Result<Option<String>, CallError> {
        check_key(parent)?;
        let _slot = self.slot()?;
        let rows: Vec<ChunkId> = self.lookup(corpus, parent, &["_id", "chunk_index"]).await?;
        let found = rows
            .into_iter()
            .find(|row| row.chunk_index == Some(ChunkIndex(index)));
        Ok(found.map(|row| row.id))
    }

    /// One document. The endpoint leaves the text out unless it is named, and
    /// naming fields leaves out the others, so this takes two calls.
    pub async fn node(&self, id: &str) -> Result<Node, CallError> {
        let (collection, key) = split_id(id)?;
        let _slot = self.slot()?;
        let document: Document = self
            .ask("db_get", json!({"collection": collection, "key": key}))
            .await?;
        let mut text: Map<String, Value> = self
            .ask(
                "db_get",
                json!({"collection": collection, "key": key, "fields": ["_id", "text", "body"]}),
            )
            .await?;
        let mut node = Node::from(document);
        for field in ["text", "body"] {
            if let Some(value) = text.remove(field).filter(|value| !value.is_null()) {
                node.attrs.insert(field.into(), value);
            }
        }
        Ok(node)
    }

    /// The documents one edge away in `graph`, and those edges. Up to 100. With
    /// no graph named, the endpoint takes the only one or refuses.
    pub async fn neighbors(&self, id: &str, graph: Option<&str>) -> Result<GraphDelta, CallError> {
        split_id(id)?;
        let mut arguments = json!({"vertex": id, "direction": "any", "limit": NEIGHBOR_ROWS});
        if let Some(graph) = graph {
            check_text("the graph name", graph, MAX_GRAPH_BYTES)?;
            arguments["graph"] = json!(graph);
        }
        let _slot = self.slot()?;
        let reply: NeighborsReply = self.ask("graph_neighbors", arguments).await?;
        let mut delta = GraphDelta {
            nodes: Vec::new(),
            edges: Vec::new(),
        };
        let mut held = BTreeSet::new();
        for row in reply.results {
            // The page cannot draw an edge to a document that is gone.
            let Some(vertex) = row.vertex else { continue };
            if held.insert(vertex.id.clone()) {
                delta.nodes.push(vertex.into());
            }
            delta.edges.push(row.edge.into());
        }
        Ok(delta)
    }

    /// The text of a document or file, in order.
    pub async fn text(&self, corpus: Corpus, parent: &str) -> Result<Text, CallError> {
        check_key(parent)?;
        let _slot = self.slot()?;
        let rows: Vec<ChunkRow> = self
            .lookup(corpus, parent, &["chunk_index", "text"])
            .await?;
        let whole = rows.len() < LOOKUP_ROWS;
        let mut chunks: Vec<ChunkText> = rows
            .into_iter()
            .map(|row| ChunkText {
                chunk_index: row.chunk_index.0,
                text: row.text,
            })
            .collect();
        chunks.sort_by_key(|chunk| chunk.chunk_index);
        Ok(Text { chunks, whole })
    }

    /// One document, without its text (g10 step 1).
    pub async fn doc(&self, key: &str) -> Result<Doc, CallError> {
        check_key(key)?;
        let _slot = self.slot()?;
        self.ask(
            "db_get",
            json!({
                "collection": Corpus::Default.parents(),
                "key": key,
                "fields": ["_id", "title", "ingested_at", "content_hash"],
            }),
        )
        .await
    }

    /// The part of a document's stored text that starts at byte `offset`, up to
    /// 256 KiB of it. [`TextPart::next`] is the offset of the part after it.
    ///
    /// The page joins the parts by their positions. A reply whose positions do
    /// not fit would make it ask for ever, or show half a text as the whole, so
    /// that reply is an error.
    pub async fn doc_text(&self, key: &str, offset: u64) -> Result<TextPart, CallError> {
        check_key(key)?;
        let _slot = self.slot()?;
        let part: TextPart = self
            .ask(
                "db_text",
                json!({
                    "document_id": format!("{}/{key}", Corpus::Default.parents()),
                    "offset": offset,
                    "size": TEXT_PART_BYTES,
                }),
            )
            .await?;
        let end = offset.checked_add(part.text.len() as u64);
        let fits = part.offset == offset
            && match part.next {
                Some(next) => Some(next) == end && next > offset && next < part.total_bytes,
                None => end == Some(part.total_bytes),
            };
        if !fits {
            return Err(CallError::bad_reply(
                "db_text",
                "has positions that do not fit its text",
            ));
        }
        Ok(part)
    }

    /// The figures of a document, by their number in it.
    pub async fn doc_figures(&self, key: &str) -> Result<Vec<Figure>, CallError> {
        check_key(key)?;
        let _slot = self.slot()?;
        let reply: LookupReply<Figure> = self
            .ask(
                "db_lookup",
                json!({
                    "collection": "figures",
                    "field": Corpus::Default.parent_field(),
                    "value": key,
                    "limit": DOC_FIGURES,
                    "fields": [
                        "_key", "kind", "index", "page_no", "caption", "text_offset",
                        "chunk_key", "width", "height",
                    ],
                }),
            )
            .await?;
        let mut figures = reply.documents;
        figures.sort_by_key(|figure| figure.index);
        Ok(figures)
    }

    /// Where passage `index` of a document lies in its stored text.
    ///
    /// The key of a chunk is made of its document's key and its index, so it is
    /// read by that key: one row, however long the document is. The model-bound
    /// pipeline uses digests for keys. Its chunks are found by their document,
    /// in a second call that stops at 1,000 rows.
    pub async fn doc_passage(&self, key: &str, index: u32) -> Result<Span, CallError> {
        check_key(key)?;
        // As `db::keys::chunk_key` of `hades-core` makes it.
        let chunk = format!("{key}_chunk_{index}");
        check_key(&chunk)?;
        let _slot = self.slot()?;
        let by_key: Result<PlaceRow, CallError> = self
            .ask(
                "db_get",
                json!({
                    "collection": Corpus::Default.chunks(),
                    "key": chunk,
                    "fields": ["parent_key", "start_char", "end_char"],
                }),
            )
            .await;
        match by_key {
            Err(error) if error.code == NOT_FOUND => {}
            row => return row?.span_in(key, "db_get"),
        }
        let fields = [
            "parent_key",
            "chunk_index",
            "start_char",
            "end_char",
            "span",
        ];
        let rows: Vec<PlaceRow> = self.lookup(Corpus::Default, key, &fields).await?;
        let cut = rows.len() >= LOOKUP_ROWS;
        let found = rows
            .into_iter()
            .find(|row| row.chunk_index == Some(ChunkIndex(index)));
        match found {
            Some(row) => row.span_in(key, "db_lookup"),
            None if cut => Err(CallError::new(
                NOT_FOUND,
                &format!(
                    "the passage is not among the {LOOKUP_ROWS} that one lookup gives, and \
                     may lie beyond them"
                ),
            )),
            None => Err(CallError::new(
                NOT_FOUND,
                "the document has no such passage",
            )),
        }
    }

    /// The chunks of one document or file, in no order.
    async fn lookup<R: DeserializeOwned>(
        &self,
        corpus: Corpus,
        parent: &str,
        fields: &[&'static str],
    ) -> Result<Vec<R>, CallError> {
        let arguments = json!({
            "collection": corpus.chunks(),
            "field": corpus.parent_field(),
            "value": parent,
            "limit": LOOKUP_ROWS,
            "fields": fields,
        });
        let reply: LookupReply<R> = self.ask("db_lookup", arguments).await?;
        Ok(reply.documents)
    }

    /// Taken without waiting. It comes back when it is dropped, and so also when
    /// the page goes away and the future of its request is dropped.
    fn slot(&self) -> Result<SemaphorePermit<'_>, CallError> {
        self.slots.try_acquire().map_err(|_| {
            CallError::new(
                VIEWER_BUSY,
                &format!("{SLOTS} calls are running, the most at once"),
            )
        })
    }

    /// One tool call and its log line. The line holds no argument and no
    /// message, because an endpoint's text can repeat what a person searched.
    async fn ask<R: DeserializeOwned>(
        &self,
        tool: &'static str,
        arguments: Value,
    ) -> Result<R, CallError> {
        let started = Instant::now();
        let result = match self.endpoint.call(tool, arguments).await {
            // serde's own text can quote the reply, so it is left out.
            Ok(data) => serde_json::from_value(data).map_err(|_| {
                CallError::new(
                    BAD_REPLY,
                    &format!("the reply to {tool} lacks a field the viewer needs"),
                )
            }),
            Err(error) => Err(CallError::new(&error.code, &error.message)),
        };
        let code = result.as_ref().map_or_else(|e| e.code.as_str(), |_| "OK");
        let elapsed_ms = started.elapsed().as_millis() as u64;
        tracing::info!(tool, code = %code, elapsed_ms, "tool call");
        result
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use tokio::task::JoinHandle;

    use super::*;

    const CALLS: &str = include_str!("../../hades-core/testdata/viewer/calls.json");

    /// The content of a reply file, as the endpoint's `data`.
    macro_rules! reply_file {
        ($name:literal) => {
            serde_json::from_str::<Value>(include_str!(concat!(
                "../../hades-core/testdata/viewer/replies/",
                $name
            )))
            .unwrap()
        };
    }

    // --- the endpoint in memory ---

    type Answer = dyn Fn(&str, &Value) -> Result<Value, ToolError> + Send + Sync;

    /// An endpoint that records each call and answers it from a function.
    struct Fake {
        seen: Arc<Mutex<Vec<(&'static str, Value)>>>,
        /// Each call takes one permit for good before it is answered.
        gate: Arc<Semaphore>,
        answer: Box<Answer>,
    }

    impl Endpoint for Fake {
        fn database(&self) -> &str {
            "laptop_kb"
        }

        async fn call(&self, tool: &'static str, arguments: Value) -> Result<Value, ToolError> {
            let answer = (self.answer)(tool, &arguments);
            self.seen.lock().unwrap().push((tool, arguments));
            self.gate.acquire().await.unwrap().forget();
            answer
        }
    }

    impl Calls<Fake> {
        fn seen(&self) -> Vec<(&'static str, Value)> {
            self.endpoint.seen.lock().unwrap().clone()
        }

        /// Waits until the endpoint has received `count` calls in all.
        async fn received(&self, count: usize) {
            let arrived = async {
                while self.seen().len() < count {
                    tokio::task::yield_now().await;
                }
            };
            tokio::time::timeout(Duration::from_secs(10), arrived)
                .await
                .expect("the calls did not arrive");
            assert_eq!(self.seen().len(), count);
        }
    }

    fn fake(
        permits: usize,
        answer: impl Fn(&str, &Value) -> Result<Value, ToolError> + Send + Sync + 'static,
    ) -> Arc<Calls<Fake>> {
        Arc::new(Calls::new(Fake {
            seen: Arc::default(),
            gate: Arc::new(Semaphore::new(permits)),
            answer: Box::new(answer),
        }))
    }

    /// Answers each tool with the content of its reply file. The calls for the
    /// document page share two tools with older ones, and are told apart by what
    /// they ask for.
    fn from_files(tool: &str, arguments: &Value) -> Result<Value, ToolError> {
        let asks_for = |field: &str| {
            let fields = arguments["fields"].as_array();
            fields.is_some_and(|fields| fields.contains(&json!(field)))
        };
        Ok(match tool {
            "db_text" => reply_file!("doc_text.json"),
            "db_lookup" if arguments["collection"] == "figures" => reply_file!("doc_figures.json"),
            "db_get" if asks_for("content_hash") => reply_file!("doc.json"),
            "db_get" if asks_for("start_char") => reply_file!("doc_passage.json"),
            "graph_list" => reply_file!("graph_list.json"),
            "db_collections" => reply_file!("db_collections.json"),
            "db_list" => reply_file!("db_list.json"),
            "db_query" => reply_file!("db_query.json"),
            "db_lookup" => reply_file!("db_lookup.json"),
            "db_get" => reply_file!("db_get.json"),
            "graph_neighbors" => reply_file!("graph_neighbors.json"),
            other => panic!("no reply file for {other}"),
        })
    }

    fn healthy() -> Arc<Calls<Fake>> {
        fake(Semaphore::MAX_PERMITS, from_files)
    }

    /// An endpoint that gives every call this one reply.
    fn answers(data: Value) -> Arc<Calls<Fake>> {
        fake(Semaphore::MAX_PERMITS, move |_, _| Ok(data.clone()))
    }

    fn fails(code: &str, message: &str) -> Arc<Calls<Fake>> {
        let (code, message) = (code.to_string(), message.to_string());
        fake(Semaphore::MAX_PERMITS, move |_, _| {
            Err(ToolError {
                code: code.clone(),
                message: message.clone(),
            })
        })
    }

    // --- what is sent ---

    #[tokio::test]
    async fn the_calls_are_the_fixture() {
        let entries: Vec<Value> = serde_json::from_str(CALLS).unwrap();
        let sent = |entry: &Value| (entry["tool"].clone(), entry["arguments"].clone());
        let named = |name: &str| {
            let entry = entries.iter().find(|entry| entry["name"] == name);
            sent(entry.unwrap_or_else(|| panic!("calls.json has no {name}")))
        };
        // `node` and `node_text` are the two calls of one method, and the file
        // names another document in each. This is `name`'s entry for the
        // document of `other`.
        let for_document_of = |name: &str, other: &Value| {
            let (tool, mut arguments) = named(name);
            for field in ["collection", "key"] {
                arguments[field] = other[field].clone();
            }
            (tool, arguments)
        };

        // The loop below follows the file, so it cannot miss an entry that is
        // gone. This list can.
        let mut names: Vec<_> = entries.iter().map(|e| e["name"].as_str()).collect();
        names.sort();
        assert_eq!(
            names,
            [
                "collections",
                "doc",
                "doc_figures",
                "doc_passage",
                "doc_passage_lookup",
                "doc_text",
                "graphs",
                "list_documents",
                "list_files",
                "neighbors",
                "node",
                "node_text",
                "passage",
                "search_code",
                "search_documents",
                "text_document",
                "text_file",
            ]
            .map(Some)
        );

        for entry in &entries {
            let mut calls = healthy();
            let arguments = &entry["arguments"];
            let text = |field: &str| {
                let value = arguments[field].as_str();
                value.unwrap_or_else(|| panic!("no {field} in {entry}"))
            };
            // The page says which corpus it wants, never which collection.
            let corpus = || text("collection").parse::<Corpus>().unwrap();
            let id = || format!("{}/{}", text("collection"), text("key"));
            let name = entry["name"].as_str().unwrap();
            let expected = match name {
                "graphs" | "collections" => {
                    calls.start().await.unwrap();
                    vec![named("graphs"), named("collections")]
                }
                "list_documents" | "list_files" => {
                    calls.list(corpus()).await.unwrap();
                    vec![sent(entry)]
                }
                "search_documents" | "search_code" => {
                    calls.search(corpus(), text("text")).await.unwrap();
                    vec![sent(entry)]
                }
                "passage" => {
                    // The shared reply has no `_id`, so only the call counts.
                    let _ = calls.passage(Corpus::Default, text("value"), 0).await;
                    vec![sent(entry)]
                }
                "node" => {
                    calls.node(&id()).await.unwrap();
                    vec![sent(entry), for_document_of("node_text", arguments)]
                }
                "node_text" => {
                    calls.node(&id()).await.unwrap();
                    vec![for_document_of("node", arguments), sent(entry)]
                }
                "neighbors" => {
                    let graph = Some(text("graph"));
                    calls.neighbors(text("vertex"), graph).await.unwrap();
                    vec![sent(entry)]
                }
                "text_document" => {
                    calls.text(Corpus::Default, text("value")).await.unwrap();
                    vec![sent(entry)]
                }
                "text_file" => {
                    calls.text(Corpus::Codebase, text("value")).await.unwrap();
                    vec![sent(entry)]
                }
                "doc" => {
                    calls.doc(text("key")).await.unwrap();
                    vec![sent(entry)]
                }
                "doc_text" => {
                    // The page has the key, and the endpoint wants the id.
                    let key = text("document_id").strip_prefix("documents/").unwrap();
                    let offset = arguments["offset"].as_u64().unwrap();
                    calls.doc_text(key, offset).await.unwrap();
                    vec![sent(entry)]
                }
                "doc_figures" => {
                    calls.doc_figures(text("value")).await.unwrap();
                    vec![sent(entry)]
                }
                "doc_passage" => {
                    calls.doc_passage("paper_a", 0).await.unwrap();
                    vec![sent(entry)]
                }
                "doc_passage_lookup" => {
                    // Asked only when the read by key finds nothing.
                    calls = fails("NOT_FOUND", "no such row");
                    calls.doc_passage(text("value"), 0).await.unwrap_err();
                    vec![named("doc_passage"), sent(entry)]
                }
                other => panic!("no method makes the call {other}"),
            };
            let seen: Vec<_> = calls
                .seen()
                .into_iter()
                .map(|(tool, arguments)| (json!(tool), arguments))
                .collect();
            assert_eq!(seen, expected, "{name}");
        }

        // The one choice the file does not show: with no graph, no key for it.
        let calls = healthy();
        calls.neighbors("documents/paper_a", None).await.unwrap();
        let (tool, mut arguments) = named("neighbors");
        arguments.as_object_mut().unwrap().remove("graph");
        let (seen_tool, seen_arguments) = calls.seen().remove(0);
        assert_eq!((json!(seen_tool), seen_arguments), (tool, arguments));
    }

    #[tokio::test]
    async fn a_bad_id_sends_nothing() {
        let calls = healthy();
        let long_key = format!("documents/{}", "k".repeat(255));
        let long_collection = format!("{}/a", "c".repeat(257));
        for id in [
            "",
            "a",
            "a/b/c",
            "a b/c",
            "/a",
            "documents/",
            "d\u{f6}c/a",
            "documents/a\nb",
            // ArangoDB's own collections.
            "_graphs/papers",
            &long_key,
            &long_collection,
        ] {
            for refused in [
                calls.node(id).await.err(),
                calls.neighbors(id, Some("papers")).await.err(),
            ] {
                let error = refused.unwrap_or_else(|| panic!("{id:?} was accepted"));
                assert_eq!(error.code, "INVALID_PARAMS", "{id:?}");
                assert_eq!(error.status, StatusCode::BAD_REQUEST, "{id:?}");
            }
        }
        for parent in ["", "a/b", "a\nb", &"k".repeat(255)] {
            for refused in [
                calls.text(Corpus::Default, parent).await.err(),
                calls.passage(Corpus::Default, parent, 0).await.err(),
                calls.doc(parent).await.err(),
                calls.doc_text(parent, 0).await.err(),
                calls.doc_figures(parent).await.err(),
                calls.doc_passage(parent, 0).await.err(),
            ] {
                assert_eq!(refused.unwrap().code, "INVALID_PARAMS", "{parent:?}");
            }
        }
        // The key passes, and the key of its chunk would be too long.
        let refused = calls.doc_passage(&"k".repeat(247), 0).await.err();
        assert_eq!(refused.unwrap().code, "INVALID_PARAMS");
        for text in ["", " \n ", &"t".repeat(2049)] {
            let refused = calls.search(Corpus::Default, text).await.err();
            assert_eq!(refused.unwrap().code, "INVALID_PARAMS", "{text:?}");
        }
        for graph in ["", "a\nb", &"g".repeat(257)] {
            let refused = calls.neighbors("documents/a", Some(graph)).await.err();
            assert_eq!(refused.unwrap().code, "INVALID_PARAMS", "{graph:?}");
        }
        assert_eq!(calls.seen(), []);

        // The longest of each passes. The spaces around a text do not count.
        let id = format!("{}/{}", "c".repeat(256), "k".repeat(254));
        calls.neighbors(&id, Some(&"g".repeat(256))).await.unwrap();
        let text = format!("  {}\n", "t".repeat(2048));
        calls.search(Corpus::Default, &text).await.unwrap();
        assert_eq!(calls.seen()[1].1["text"], "t".repeat(2048));
    }

    #[test]
    fn an_unknown_corpus_is_refused() {
        assert_eq!("default".parse::<Corpus>().unwrap(), Corpus::Default);
        assert_eq!("codebase".parse::<Corpus>().unwrap(), Corpus::Codebase);
        for word in ["", "Default", "documents", "codebase_files", "default "] {
            let error = word.parse::<Corpus>().unwrap_err();
            assert_eq!(error.code, "INVALID_PARAMS", "{word:?}");
            assert_eq!(error.status, StatusCode::BAD_REQUEST, "{word:?}");
        }
    }

    // --- what comes back ---

    #[tokio::test]
    async fn every_reply_file_is_read() {
        // The folder is listed when the test runs, so a file that is added and
        // not read here fails the test.
        let folder =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../hades-core/testdata/viewer/replies");
        let mut files = 0;
        for file in std::fs::read_dir(folder).unwrap() {
            files += 1;
            let calls = healthy();
            match file.unwrap().file_name().to_str().unwrap() {
                // `McpClient::connect` makes this call, not this module. The
                // listener of `mcp_client::tests` answers `orient` with this
                // file, and `connect_learns_the_database_and_every_call_names_it`
                // pins the name the client reads from it. Here: it is the
                // database of the other files.
                "orient.json" => {
                    let database = &reply_file!("orient.json")["database"];
                    assert_eq!(database, &reply_file!("db_collections.json")["database"]);
                }
                "graph_list.json" => {
                    let start = calls.start().await.unwrap();
                    assert_eq!(start.database, "laptop_kb");
                    let names: Vec<_> = start.graphs.iter().map(|g| &g.name).collect();
                    assert_eq!(names, ["codebase_graph", "papers"]);
                }
                "db_collections.json" => {
                    let start = calls.start().await.unwrap();
                    assert_eq!(start.collections.len(), 14);
                    assert_eq!(
                        json!([start.collections[0], start.collections[13]]),
                        json!([
                            {"name": "chunks", "type": "document", "count": 3},
                            {"name": "paper_chunk_edges", "type": "edge", "count": 1}
                        ])
                    );
                }
                "db_list.json" => {
                    let listing = calls.list(Corpus::Default).await.unwrap();
                    // By label. `paper_b` has no title, so its key is its label.
                    assert_eq!(
                        json!(listing),
                        json!({"rows": [
                            {"id": "documents/paper_a", "label": "Pooling after the window"},
                            {"id": "documents/paper_b", "label": "paper_b"}
                        ], "total": 2})
                    );
                }
                "db_query.json" => {
                    let hits = calls.search(Corpus::Default, "windows").await.unwrap();
                    // In the endpoint's order, which is by score.
                    assert_eq!(
                        json!(hits),
                        json!([
                            {"corpus": "default", "parent": "paper_a",
                             "parent_id": "documents/paper_a", "index": 0,
                             "title": "Pooling after the window",
                             "text": "Late chunking reads the whole window first."},
                            {"corpus": "default", "parent": "paper_b",
                             "parent_id": "documents/paper_b", "index": 0,
                             "title": "paper_b",
                             "text": "A reader opens each page in order."},
                            {"corpus": "default", "parent": "paper_a",
                             "parent_id": "documents/paper_a", "index": 1,
                             "title": "Pooling after the window",
                             "text": "Each passage is then pooled from its own tokens."}
                        ])
                    );
                }
                "db_lookup.json" => {
                    let text = calls.text(Corpus::Default, "paper_a").await.unwrap();
                    assert_eq!(
                        json!(text),
                        json!({"chunks": [
                            {"chunk_index": 0,
                             "text": "Late chunking reads the whole window first."},
                            {"chunk_index": 1,
                             "text": "Each passage is then pooled from its own tokens."}
                        ], "whole": true})
                    );
                }
                "db_get.json" => {
                    // Both replies are this file, and it holds no text.
                    let node = calls.node("documents/paper_a").await.unwrap();
                    assert_eq!(
                        json!(node),
                        json!({"id": "documents/paper_a", "collection": "documents",
                        "label": "Pooling after the window", "degree": 0,
                        "attrs": {
                            "title": "Pooling after the window",
                            "external_id": "example-0001",
                            "source_rel": "papers/paper_a.md",
                            "chunk_count": 2,
                            "status": "PROCESSED",
                            "processing_timestamp": "2026-12-20T09:14:03.120000+00:00",
                            "ingested_at": "2026-12-20T09:14:03.120000+00:00",
                            "content_hash": "sha256:example"
                        }})
                    );
                }
                "doc.json" => {
                    let doc = calls.doc("paper_a").await.unwrap();
                    assert_eq!(
                        json!(doc),
                        json!({"id": "documents/paper_a", "title": "Pooling after the window",
                            "read_at": "2026-12-20T09:14:03.120000+00:00",
                            "content_hash": "sha256:example"})
                    );
                }
                "doc_text.json" => {
                    let part = calls.doc_text("paper_a", 0).await.unwrap();
                    assert_eq!(
                        json!(part),
                        json!({"content_hash": "sha256:example", "total_bytes": 109,
                            "offset": 0, "next": null,
                            "text": "Late chunking reads the whole window first.\n\n\
                                     <!-- image -->\n\n\
                                     Each passage is then pooled from its own tokens."})
                    );
                }
                "doc_figures.json" => {
                    let figures = calls.doc_figures("paper_a").await.unwrap();
                    assert_eq!(
                        json!(figures),
                        json!([{"key": "paper_a_fig_0", "kind": "figure", "index": 0,
                            "page_no": 1, "caption": "Figure 1: one window, two passages",
                            "text_offset": 45, "chunk_key": "paper_a_chunk_0",
                            "width": 640, "height": 480}])
                    );
                    // The files describe one document, so the places agree.
                    let part = calls.doc_text("paper_a", 0).await.unwrap();
                    assert!(part.text[45..].starts_with("<!-- image -->"));
                }
                "doc_passage.json" => {
                    let span = calls.doc_passage("paper_a", 0).await.unwrap();
                    assert_eq!(span, Span { start: 0, end: 43 });
                    let part = calls.doc_text("paper_a", 0).await.unwrap();
                    assert_eq!(
                        &part.text[..43],
                        "Late chunking reads the whole window first."
                    );
                }
                "graph_neighbors.json" => {
                    let delta = calls.neighbors("documents/paper_a", None).await.unwrap();
                    assert_eq!(
                        json!(delta),
                        json!({
                            "nodes": [{"id": "chunks/paper_a_chunk_0", "collection": "chunks",
                                "label": "paper_a_chunk_0", "degree": 0,
                                "attrs": {"doc_key": "paper_a", "parent_key": "paper_a",
                                    "chunk_index": 0, "total_chunks": 2,
                                    "start_char": 0, "end_char": 43}}],
                            "edges": [{"id": "paper_chunk_edges/paper_a_has_chunk_0",
                                "source": "documents/paper_a",
                                "target": "chunks/paper_a_chunk_0",
                                "collection": "paper_chunk_edges",
                                "attrs": {"relation": "has_chunk"}}]
                        })
                    );
                }
                other => panic!("no method reads replies/{other}"),
            }
        }
        assert_eq!(files, 12, "a reply file is gone");
    }

    // --- the document page (g10 step 1) ---

    /// What `db_text` gives.
    fn part(offset: u64, text: &str, next: Option<u64>, total: u64) -> Value {
        json!({"document_id": "documents/a", "content_hash": null, "total_bytes": total,
            "offset": offset, "next": next, "text": text})
    }

    #[tokio::test]
    async fn the_parts_of_a_text_are_asked_and_given_by_byte() {
        for (offset, text, next, total) in [
            (0, "a\u{20ac}", Some(4), 5),
            (4, "b", None, 5),
            // At the end there is an empty part, and an empty text is one.
            (5, "", None, 5),
            (0, "", None, 0),
        ] {
            let calls = answers(part(offset, text, next, total));
            let got = calls.doc_text("a", offset).await.unwrap();
            assert_eq!((got.offset, got.next), (offset, next));
            assert_eq!((got.text.as_str(), got.total_bytes), (text, total));
            assert_eq!(got.content_hash, None);
            assert_eq!(calls.seen()[0].1["offset"], offset);
        }
    }

    #[tokio::test]
    async fn a_part_that_does_not_fit_is_refused() {
        let mut no_next = part(0, "ab", None, 5);
        no_next.as_object_mut().unwrap().remove("next");
        for (asked, reply) in [
            // Another part than the one asked for.
            (0, part(2, "ab", None, 4)),
            // A gap, an overlap, and characters counted in place of bytes.
            (0, part(0, "ab", Some(3), 5)),
            (0, part(0, "ab", Some(1), 5)),
            (0, part(0, "a\u{20ac}", Some(2), 5)),
            // It stops before the end.
            (0, part(0, "ab", None, 5)),
            (0, no_next),
            (0, part(0, "", None, 5)),
            // The page would ask for the same part for ever.
            (2, part(2, "", Some(2), 5)),
            // A next part at the end, and more text than there is.
            (0, part(0, "ab", Some(2), 2)),
            (5, part(5, "", Some(5), 5)),
            (0, part(0, "abc", None, 2)),
            (6, part(6, "", None, 5)),
            (u64::MAX, part(u64::MAX, "ab", None, 5)),
        ] {
            let error = answers(reply.clone()).doc_text("a", asked).await;
            let error = error.err().unwrap_or_else(|| panic!("{reply} was taken"));
            assert_eq!(error.code, "BAD_REPLY", "{reply}");
        }
    }

    #[tokio::test]
    async fn figures_come_back_in_order_and_may_lack_a_place() {
        let calls = answers(json!({"documents": [
            {"_key": "a_fig_10", "kind": "figure", "index": 10, "text_offset": 0},
            {"_key": "a_fig_2", "kind": "figure", "index": 2},
            {"_key": "a_fig_0", "kind": "file", "index": 0, "caption": null}
        ]}));
        let figures = calls.doc_figures("a").await.unwrap();
        let places: Vec<_> = figures
            .iter()
            .map(|figure| (figure.key.as_str(), figure.text_offset))
            .collect();
        // The start of the text is a place, and is not the same as none.
        assert_eq!(
            places,
            [("a_fig_0", None), ("a_fig_2", None), ("a_fig_10", Some(0))]
        );

        // A document with no figure is not an error.
        let calls = answers(json!({"documents": []}));
        assert!(calls.doc_figures("a").await.unwrap().is_empty());
        // A place that is no position is, and so is a row without its number.
        for row in [
            json!({"_key": "a_fig_0", "kind": "figure", "index": 0, "text_offset": -1}),
            json!({"_key": "a_fig_0", "kind": "figure"}),
        ] {
            let calls = answers(json!({"documents": [row]}));
            assert_eq!(calls.doc_figures("a").await.unwrap_err().code, "BAD_REPLY");
        }
    }

    /// A database whose schema file was not applied again has no index for the
    /// lookup, and an older one has no figures at all. The page then shows the
    /// text alone, so it must not take either for a document without figures.
    #[tokio::test]
    async fn a_refused_figure_lookup_is_an_error_with_its_text() {
        for (code, status, message) in [
            (
                "INVALID_PARAMS",
                400,
                "collection 'figures' has no persistent leading-field index for 'parent_key'",
            ),
            ("NOT_FOUND", 404, "cannot read indexes for collection"),
        ] {
            let error = fails(code, message).doc_figures("a").await.unwrap_err();
            assert_eq!(
                (error.code.as_str(), error.message.as_str()),
                (code, message)
            );
            assert_eq!(error.status.as_u16(), status);
        }
    }

    /// The endpoint has no row under the key, and `rows` for the document.
    fn no_row_by_key(rows: Vec<Value>) -> Arc<Calls<Fake>> {
        fake(Semaphore::MAX_PERMITS, move |tool, _| match tool {
            "db_get" => Err(ToolError {
                code: "NOT_FOUND".into(),
                message: "document not found".into(),
            }),
            _ => Ok(json!({"documents": rows.clone()})),
        })
    }

    #[tokio::test]
    async fn a_passage_of_another_document_is_not_found() {
        let calls = answers(json!({"parent_key": "b", "start_char": 0, "end_char": 5}));
        let error = calls.doc_passage("a", 0).await.unwrap_err();
        assert_eq!(error.code, "NOT_FOUND");
        assert_eq!(error.status, StatusCode::NOT_FOUND);
        // The row is there, so no second call looks for it.
        assert_eq!(calls.seen().len(), 1);
    }

    #[tokio::test]
    async fn a_passage_with_no_row_under_its_key_is_looked_up_by_its_document() {
        let calls = no_row_by_key(vec![
            json!({"parent_key": "a", "chunk_index": 1,
                "span": {"start_byte": 40, "end_byte": 90, "body_tokens": 9}}),
            json!({"parent_key": "a"}),
            json!({"parent_key": "a", "chunk_index": 0,
                "span": {"start_byte": 0, "end_byte": 50, "body_tokens": 9}}),
            json!({"parent_key": "a", "chunk_index": "2", "start_char": 90, "end_char": 95}),
        ]);
        for (index, start, end) in [(0, 0, 50), (1, 40, 90), (2, 90, 95)] {
            let span = calls.doc_passage("a", index).await.unwrap();
            assert_eq!(span, Span { start, end });
        }
        let error = calls.doc_passage("a", 3).await.unwrap_err();
        assert_eq!(error.code, "NOT_FOUND");
        assert!(!error.message.contains("1000"), "{}", error.message);

        // The lookup stops at 1,000 rows, so then the passage may still exist.
        let rows = |count: u32| {
            (0..count)
                .map(|i| json!({"parent_key": "a", "chunk_index": i}))
                .collect()
        };
        for (count, cut) in [(999, false), (1000, true)] {
            let calls = no_row_by_key(rows(count));
            let error = calls.doc_passage("a", 5000).await.unwrap_err();
            assert_eq!(error.code, "NOT_FOUND");
            assert_eq!(error.message.contains("1000"), cut, "{}", error.message);
        }
    }

    #[tokio::test]
    async fn only_a_missing_row_leads_to_the_second_call() {
        for code in ["DATABASE_UNAVAILABLE", "INVALID_PARAMS", "TRANSPORT"] {
            let calls = fails(code, "why");
            assert_eq!(calls.doc_passage("a", 0).await.unwrap_err().code, code);
            assert_eq!(calls.seen().len(), 1, "{code}");
        }
        // The answer of the second call is the one the page gets.
        let calls = fake(Semaphore::MAX_PERMITS, |tool, _| {
            let code = if tool == "db_get" {
                "NOT_FOUND"
            } else {
                "INVALID_PARAMS"
            };
            Err(ToolError {
                code: code.into(),
                message: "no index".into(),
            })
        });
        let error = calls.doc_passage("a", 0).await.unwrap_err();
        assert_eq!(
            (error.code.as_str(), error.message.as_str()),
            ("INVALID_PARAMS", "no index")
        );
    }

    #[tokio::test]
    async fn a_passage_without_both_ends_is_refused() {
        for place in [
            json!({}),
            json!({"start_char": 3}),
            json!({"end_char": 5}),
            json!({"start_char": null, "end_char": null, "span": null}),
            json!({"start_char": 5, "end_char": 3}),
            json!({"start_char": -1, "end_char": 3}),
            json!({"start_char": "0", "end_char": "3"}),
            json!({"span": {"start_byte": 0}}),
            json!({"span": {"start_byte": 5, "end_byte": 3}}),
        ] {
            let mut row = place.clone();
            row["parent_key"] = json!("a");
            row["chunk_index"] = json!(0);
            for calls in [answers(row.clone()), no_row_by_key(vec![row.clone()])] {
                let error = calls.doc_passage("a", 0).await.err();
                let error = error.unwrap_or_else(|| panic!("{place} was taken"));
                assert_eq!(error.code, "BAD_REPLY", "{place}");
            }
        }
        // An empty passage has a place.
        let calls = answers(json!({"parent_key": "a", "start_char": 3, "end_char": 3}));
        let span = calls.doc_passage("a", 0).await.unwrap();
        assert_eq!(span, Span { start: 3, end: 3 });
    }

    #[tokio::test]
    async fn a_passage_is_the_chunk_with_that_index() {
        let calls = answers(json!({"documents": [
            {"_id": "chunks/b", "chunk_index": 1},
            {"_id": "chunks/lost"},
            {"_id": "chunks/a", "chunk_index": 0}
        ]}));
        for (index, expected) in [(0, Some("chunks/a")), (1, Some("chunks/b")), (2, None)] {
            let found = calls.passage(Corpus::Default, "paper_a", index).await;
            assert_eq!(found.unwrap().as_deref(), expected);
        }
    }

    #[tokio::test]
    async fn a_chunk_index_is_a_number_or_a_number_in_a_string() {
        let reply = |index: Value| {
            let row = json!({"_id": "chunks/a", "parent_key": "a", "text": "words",
                "chunk_index": index});
            answers(json!({"documents": [row.clone()], "results": [row]}))
        };
        for index in [json!(7), json!("7"), json!("007")] {
            let calls = reply(index.clone());
            let hits = calls.search(Corpus::Default, "a").await.unwrap();
            assert_eq!(hits[0].index, Some(7), "{index}");
            let found = calls.passage(Corpus::Default, "a", 7).await.unwrap();
            assert_eq!(found.as_deref(), Some("chunks/a"), "{index}");
            let text = calls.text(Corpus::Default, "a").await.unwrap();
            assert_eq!(text.chunks[0].chunk_index, 7, "{index}");
        }
        for index in [
            json!("seven"),
            json!(""),
            json!("+7"),
            json!("4294967296"),
            json!(4294967296_u64),
            json!(-1),
            json!(1.5),
            json!([7]),
        ] {
            let calls = reply(index.clone());
            for refused in [
                calls.search(Corpus::Default, "a").await.err(),
                calls.passage(Corpus::Default, "a", 7).await.err(),
                calls.text(Corpus::Default, "a").await.err(),
            ] {
                let error = refused.unwrap_or_else(|| panic!("{index} was accepted"));
                assert_eq!(error.code, "BAD_REPLY", "{index}");
            }
        }
    }

    #[tokio::test]
    async fn a_node_gets_its_text_from_the_second_reply() {
        let calls = fake(Semaphore::MAX_PERMITS, |_, arguments| {
            Ok(if arguments.get("fields").is_some() {
                json!({"_id": "chunks/a", "text": "the words", "body": null})
            } else {
                json!({"_id": "chunks/a", "_key": "a", "chunk_index": 0,
                    "structural_embedding": vec![0.5; 64], "bbox": [1, 2, 3, 4]})
            })
        });
        let node = calls.node("chunks/a").await.unwrap();
        // A vector no list of fields kept out is only its length.
        assert_eq!(
            Value::Object(node.attrs),
            json!({"chunk_index": 0, "text": "the words",
                "structural_embedding": {"dims": 64}, "bbox": [1, 2, 3, 4]})
        );
    }

    #[tokio::test]
    async fn each_neighbor_comes_once_and_a_lost_one_not_at_all() {
        let row = |vertex: Value, edge: &str| {
            json!({"vertex": vertex, "edge": {"_id": edge,
                "_from": "documents/a", "_to": "chunks/x"}})
        };
        let vertex = json!({"_id": "chunks/x", "_key": "x"});
        let calls = answers(json!({"results": [
            row(vertex.clone(), "has/1"),
            row(Value::Null, "has/2"),
            row(vertex, "cites/3")
        ]}));
        let delta = calls.neighbors("documents/a", None).await.unwrap();
        let nodes: Vec<_> = delta.nodes.iter().map(|n| &n.id).collect();
        let edges: Vec<_> = delta.edges.iter().map(|e| &e.id).collect();
        assert_eq!(nodes, ["chunks/x"]);
        assert_eq!(edges, ["has/1", "cites/3"]);
    }

    #[tokio::test]
    async fn a_reply_without_what_the_page_needs_is_an_error() {
        async fn code_of<T>(call: impl Future<Output = Result<T, CallError>>) -> String {
            let error = call.await.err().expect("this reply must be refused");
            assert_eq!(error.status, StatusCode::BAD_GATEWAY);
            error.code
        }
        for reply in [
            Value::Null,
            json!([]),
            json!({}),
            // The lists are there under each name, and a row is not usable.
            json!({"graphs": [{}], "documents": [{}], "results": [{}], "full_count": 1}),
            json!({"graphs": "a", "documents": "a", "results": "a", "full_count": 1}),
            // The rows are good, and the total is missing.
            json!({"graphs": [], "documents": [{"_id": "documents/a"}],
                "results": [{"vertex": {"_id": "chunks/x"}}]}),
        ] {
            let calls = answers(reply.clone());
            assert_eq!(code_of(calls.start()).await, "BAD_REPLY", "{reply}");
            assert_eq!(code_of(calls.list(Corpus::Default)).await, "BAD_REPLY");
            assert_eq!(
                code_of(calls.search(Corpus::Default, "a")).await,
                "BAD_REPLY"
            );
            assert_eq!(code_of(calls.text(Corpus::Default, "a")).await, "BAD_REPLY");
            assert_eq!(code_of(calls.node("documents/a")).await, "BAD_REPLY");
            assert_eq!(code_of(calls.doc("a")).await, "BAD_REPLY");
            assert_eq!(code_of(calls.doc_text("a", 0)).await, "BAD_REPLY");
            assert_eq!(code_of(calls.doc_figures("a")).await, "BAD_REPLY");
            assert_eq!(code_of(calls.doc_passage("a", 0)).await, "BAD_REPLY");
            assert_eq!(
                code_of(calls.neighbors("documents/a", None)).await,
                "BAD_REPLY"
            );
        }
        // No vertex is not the same as a null one, whose row is dropped.
        let edge = json!({"_id": "has/1", "_from": "documents/a", "_to": "chunks/x"});
        let calls = answers(json!({"results": [{"edge": edge}]}));
        assert_eq!(
            code_of(calls.neighbors("documents/a", None)).await,
            "BAD_REPLY"
        );
        let calls = answers(json!({"documents": [{"chunk_index": 0}]}));
        assert_eq!(
            code_of(calls.passage(Corpus::Default, "a", 0)).await,
            "BAD_REPLY"
        );
    }

    #[tokio::test]
    async fn a_thousand_chunks_are_not_whole() {
        for (rows, whole) in [(1000, false), (999, true)] {
            // 7 divides neither count, so this is every index once, mixed.
            let documents: Vec<_> = (0..rows)
                .map(|i| i * 7 % rows)
                .map(|i| json!({"chunk_index": i, "text": format!("part {i}")}))
                .collect();
            assert_ne!(documents[1]["chunk_index"], 1);
            let calls = answers(json!({"documents": documents}));
            let text = calls.text(Corpus::Codebase, "src_search_rs").await.unwrap();
            assert_eq!(text.whole, whole, "{rows}");
            assert_eq!(text.chunks.len(), rows);
            for (i, chunk) in text.chunks.iter().enumerate() {
                assert_eq!(chunk.chunk_index as usize, i);
                assert_eq!(chunk.text, format!("part {i}"));
            }
        }
    }

    // --- the slots ---

    type Running = JoinHandle<Result<Vec<Hit>, CallError>>;

    fn spawn_search(calls: &Arc<Calls<Fake>>) -> Running {
        let calls = calls.clone();
        tokio::spawn(async move { calls.search(Corpus::Default, "windows").await })
    }

    /// The next call must be refused at once, and not reach the endpoint.
    async fn assert_busy(calls: &Calls<Fake>) {
        let sent = calls.seen().len();
        let fifth = calls.list(Corpus::Default);
        let error = tokio::time::timeout(Duration::from_secs(10), fifth)
            .await
            .expect("a fifth call waits")
            .expect_err("a fifth call ran");
        assert_eq!(error.code, "VIEWER_BUSY");
        assert_eq!(error.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(calls.seen().len(), sent);
    }

    #[tokio::test]
    async fn a_fifth_call_is_busy_and_a_slot_comes_back() {
        let calls = fake(0, from_files);
        // `node` makes two calls. It keeps its one slot between them.
        let two_calls = {
            let calls = calls.clone();
            tokio::spawn(async move { calls.node("documents/paper_a").await })
        };
        calls.received(1).await;
        let mut others: Vec<Running> = (0..3).map(|_| spawn_search(&calls)).collect();
        calls.received(4).await;
        assert_busy(&calls).await;

        // The gate lets the first call in line pass, which is `node`'s.
        calls.endpoint.gate.add_permits(1);
        calls.received(5).await;
        assert_eq!(calls.seen()[4].0, "db_get");
        assert_busy(&calls).await;

        // One search ends, and one more call fits.
        calls.endpoint.gate.add_permits(1);
        others.remove(0).await.unwrap().unwrap();
        others.push(spawn_search(&calls));
        calls.received(6).await;
        assert_busy(&calls).await;

        calls.endpoint.gate.add_permits(4);
        two_calls.await.unwrap().unwrap();
        for other in others {
            other.await.unwrap().unwrap();
        }

        // A call that fails gives its slot back too.
        let calls = fails("TRANSPORT", "gone");
        for _ in 0..5 {
            let error = calls.list(Corpus::Default).await.unwrap_err();
            assert_eq!(error.code, "TRANSPORT");
        }
    }

    #[tokio::test]
    async fn both_calls_for_a_passage_run_under_one_slot() {
        let calls = fake(0, |tool, arguments| match tool {
            "db_get" => Err(ToolError {
                code: "NOT_FOUND".into(),
                message: "document not found".into(),
            }),
            "db_lookup" => Ok(json!({"documents": [
                {"parent_key": "a", "chunk_index": 0, "start_char": 0, "end_char": 5}
            ]})),
            _ => from_files(tool, arguments),
        });
        let passage = {
            let calls = calls.clone();
            tokio::spawn(async move { calls.doc_passage("a", 0).await })
        };
        calls.received(1).await;
        let others: Vec<Running> = (0..3).map(|_| spawn_search(&calls)).collect();
        calls.received(4).await;
        assert_busy(&calls).await;

        // The first call is answered, and the second needs no slot of its own.
        calls.endpoint.gate.add_permits(1);
        calls.received(5).await;
        assert_eq!(calls.seen()[4].0, "db_lookup");
        assert_busy(&calls).await;

        calls.endpoint.gate.add_permits(4);
        assert_eq!(passage.await.unwrap().unwrap(), Span { start: 0, end: 5 });
        for other in others {
            other.await.unwrap().unwrap();
        }
    }

    #[tokio::test]
    async fn a_cancelled_call_gives_its_slot_back() {
        let calls = fake(0, from_files);
        let cancelled: Vec<Running> = (0..4).map(|_| spawn_search(&calls)).collect();
        calls.received(4).await;
        assert_busy(&calls).await;
        for running in cancelled {
            running.abort();
            assert!(running.await.unwrap_err().is_cancelled());
        }
        let after: Vec<Running> = (0..4).map(|_| spawn_search(&calls)).collect();
        calls.received(8).await;
        calls.endpoint.gate.add_permits(4);
        for running in after {
            running.await.unwrap().unwrap();
        }
    }

    // --- the errors and the log ---

    #[tokio::test]
    async fn an_error_text_is_short_and_plain() {
        let long = format!("\u{1b}[31m\u{9b}a\r\n{}", "\u{e9}".repeat(10_000));
        let error = fails("QUERY_FAILED", &long)
            .list(Corpus::Default)
            .await
            .unwrap_err();
        assert_eq!(error.message.chars().count(), 500);
        assert!(!error.message.contains(char::is_control));
        assert!(error.message.starts_with("[31ma\u{e9}"));

        // Marks that nobody sees and that can reorder the text around them.
        let marks = "\u{61c}\u{200e}\u{200f}\u{2028}\u{2029}\u{202a}\u{202b}\u{202c}\
                     \u{202d}\u{202e}\u{2066}\u{2067}\u{2068}\u{2069}";
        assert_eq!(marks.chars().count(), 14);
        for mark in marks.chars() {
            let error = fails("QUERY_FAILED", &format!("a{mark}b"))
                .list(Corpus::Default)
                .await
                .unwrap_err();
            assert_eq!(error.message, "ab", "{}", mark.escape_unicode());
        }

        // The code goes into a log line and to the page, so it is a plain word.
        for odd in ["", "a word", "X\nY", "caf\u{e9}", &"X".repeat(65)] {
            let error = fails(odd, "no").list(Corpus::Default).await.unwrap_err();
            assert_eq!(error.code, "TOOL_ERROR", "{odd:?}");
        }
    }

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);

    impl Write for Log {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_log_line_holds_no_argument() {
        const MARKER: &str = "zanzibar";
        // While only one subscriber exists, tracing asks the thread that first
        // reaches a log line whether it is on. A test beside this one has none,
        // so it would turn the line off for good. With a second subscriber,
        // which wants nothing, tracing asks them all.
        let _silent = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::level_filters::LevelFilter::OFF)
                .finish(),
        );
        let log = Log::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        let _capture = tracing::subscriber::set_default(subscriber);

        healthy().search(Corpus::Default, MARKER).await.unwrap();
        // The endpoint repeats the argument in its text.
        let error = fails("QUERY_FAILED", &format!("no index for {MARKER}"))
            .search(Corpus::Default, MARKER)
            .await
            .unwrap_err();
        assert!(error.message.contains(MARKER));
        // The call was answered, and the page still gets an error.
        answers(json!({MARKER: 1}))
            .search(Corpus::Default, MARKER)
            .await
            .unwrap_err();
        // Refused here, so there was no call and there is no line.
        let bad = format!("{MARKER} /a");
        healthy().node(&bad).await.unwrap_err();

        let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        assert!(!text.contains(MARKER), "{text}");
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        for (line, code) in lines.iter().zip(["OK", "QUERY_FAILED", "BAD_REPLY"]) {
            assert!(line.contains("tool=\"db_query\""), "{line}");
            assert!(line.contains(&format!("code={code} ")), "{line}");
            assert!(line.contains("elapsed_ms="), "{line}");
        }
    }

    #[tokio::test]
    async fn each_code_has_its_status() {
        for (code, status) in [
            ("INVALID_PARAMS", 400),
            ("REFUSED", 403),
            ("NOT_FOUND", 404),
            ("MCP_RESPONSE_TOO_LARGE", 413),
            ("TEXT_TOO_LARGE", 413),
            ("VIEWER_BUSY", 503),
            ("MCP_BUSY", 503),
            ("DATABASE_UNAVAILABLE", 503),
            ("TRANSPORT", 502),
            ("RPC_ERROR", 502),
            ("TOOL_ERROR", 502),
            ("QUERY_FAILED", 502),
        ] {
            let error = fails(code, "why").list(Corpus::Default).await.unwrap_err();
            assert_eq!(error.status.as_u16(), status, "{code}");
            assert_eq!((error.code.as_str(), error.message.as_str()), (code, "why"));
        }
    }
}

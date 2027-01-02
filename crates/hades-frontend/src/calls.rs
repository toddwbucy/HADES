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

use std::collections::BTreeSet;
use std::str::FromStr;
use std::time::Instant;

use axum::http::StatusCode;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::{Semaphore, SemaphorePermit};

use crate::contract::{Edge, GraphDelta, INTERNAL_FIELDS, Node, label_for};
use crate::mcp_client::{McpClient, ToolError};
use crate::original::{self, Original};
use crate::passages::{Passage, Text, join};

/// Calls in flight at once. The endpoint shares one budget between all its
/// clients, and a page that asks faster than this gets a refusal, not a queue.
const SLOTS: usize = 4;

const LIST_ROWS: u32 = 200;
const SEARCH_HITS: u32 = 10;
const NEIGHBOR_ROWS: u32 = 100;

/// The most rows `db_lookup` gives. It says neither that it stopped there nor
/// in which order the rows are.
const LOOKUP_ROWS: usize = 1000;

const MAX_COLLECTION_BYTES: usize = 256;
/// ArangoDB's own limit for a document key.
/// The most folders above a file.
const MAX_DEPTH: usize = 64;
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

const NO_LOOKUP_INDEX: &str = "no persistent leading-field index";
const NO_PASSAGES: &str = "This database has no index for finding the passages of a document or \
     file. The backend's operator adds it by applying a schema file to the database: \
     config/schemas/codebase.yaml, or config/schemas/home.yaml for a database that holds a home map.";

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

/// So that the folder screen and the calls share one client.
impl<E: Endpoint> Endpoint for std::sync::Arc<E> {
    fn database(&self) -> &str {
        E::database(self)
    }

    fn call(
        &self,
        tool: &'static str,
        arguments: Value,
    ) -> impl Future<Output = Result<Value, ToolError>> + Send {
        E::call(self, tool, arguments)
    }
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
    /// What the graph links by. The page does not get it.
    #[serde(default, skip_serializing)]
    edge_definitions: Vec<EdgeDefinition>,
}

#[derive(Debug, Deserialize)]
struct EdgeDefinition {
    collection: String,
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
    pub(crate) fn new(code: &str, message: &str) -> Self {
        let plain = (1..=MAX_CODE_BYTES).contains(&code.len())
            && code
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        let code = if plain { code } else { "TOOL_ERROR" };
        Self {
            status: status_of(code),
            code: code.into(),
            message: seen_text(message),
        }
    }

    pub(crate) fn invalid(message: String) -> Self {
        Self::new(INVALID_PARAMS, &message)
    }
}

/// A text from the endpoint as a person may be shown it: short, and with none of
/// the characters of [`is_unseen`].
pub(crate) fn seen_text(message: &str) -> String {
    message
        .chars()
        .filter(|c| !is_unseen(*c))
        .take(MAX_MESSAGE_CHARS)
        .collect()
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
        "NOT_FOUND" | "NO_ORIGINAL" => StatusCode::NOT_FOUND,
        // Not a conflict, which the page reads as another database.
        "ORIGINAL_GONE" | "ORIGINAL_CHANGED" => StatusCode::GONE,
        "MCP_RESPONSE_TOO_LARGE" => StatusCode::PAYLOAD_TOO_LARGE,
        // Each says something about this moment, so the page says "try again".
        VIEWER_BUSY
        | "MCP_BUSY"
        | "MCP_SHUTTING_DOWN"
        | "SEARCH_OVERLOADED"
        | "DATABASE_UNAVAILABLE" => StatusCode::SERVICE_UNAVAILABLE,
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
    /// Any value is taken: a row whose offsets are of no use is still shown.
    #[serde(default)]
    start_char: Value,
    #[serde(default)]
    end_char: Value,
}

impl From<ChunkRow> for Passage {
    fn from(row: ChunkRow) -> Self {
        let offset = |value: Value| value.as_u64().and_then(|n| usize::try_from(n).ok());
        Self {
            index: row.chunk_index.0,
            text: row.text,
            start: offset(row.start_char),
            end: offset(row.end_char),
        }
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
        let collections = collections.collections;
        let mut graphs = graphs.graphs;
        // The page opens the first one, so a graph that links nothing yet goes last.
        graphs.sort_by_key(|graph| {
            !graph.edge_definitions.iter().any(|links| {
                collections
                    .iter()
                    .any(|held| held.name == links.collection && held.count > 0)
            })
        });
        Ok(Start {
            database: self.database().into(),
            graphs,
            collections,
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
            rows: reply.results.len(),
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
        let fields = ["chunk_index", "text", "start_char", "end_char"];
        let rows: Vec<ChunkRow> = self.lookup(corpus, parent, &fields).await?;
        let whole = rows.len() < LOOKUP_ROWS;
        let rows = rows.into_iter().map(Passage::from).collect();
        Ok(join(rows, corpus == Corpus::Codebase, whole))
    }

    /// Where the original of a document is: its file row in the map of the home
    /// folder has the document's own key, and each folder names the one above it.
    pub async fn original(&self, parent: &str) -> Result<Original, CallError> {
        #[derive(Deserialize)]
        struct Read {
            source: Option<String>,
            content_hash: Option<String>,
        }
        #[derive(Deserialize)]
        struct Named {
            name: String,
            parent: String,
        }
        check_key(parent)?;
        let _slot = self.slot()?;
        let row = |collection: &str, key: &str, fields: &[&str]| json!({"collection": collection, "key": key, "fields": fields});
        // A row that is not there, or is not one of a map, is no error to show.
        let none = |error: CallError| match error.code.as_str() {
            "NOT_FOUND" | BAD_REPLY => original::none(),
            _ => error,
        };
        let asked = row("documents", parent, &["source", "content_hash"]);
        let read: Read = self.ask("db_get", asked).await.map_err(none)?;
        let hash = match (read.source.as_deref(), read.content_hash) {
            (Some("home_map"), Some(hash)) => hash,
            _ => return Err(original::none()),
        };
        let mut names = Vec::new();
        let (mut collection, mut key) = ("home_files", parent.to_owned());
        while key != "root" {
            // A ring of folders would never end.
            if names.len() == MAX_DEPTH || check_key(&key).is_err() {
                return Err(original::none());
            }
            let asked = row(collection, &key, &["name", "parent"]);
            let named: Named = self.ask("db_get", asked).await.map_err(none)?;
            names.push(named.name);
            (collection, key) = ("home_folders", named.parent);
        }
        names.reverse();
        Ok(Original { names, hash })
    }

    /// The chunks of one document or file, in no order.
    async fn lookup<R: DeserializeOwned>(
        &self,
        corpus: Corpus,
        parent: &str,
        fields: &[&str],
    ) -> Result<Vec<R>, CallError> {
        let arguments = json!({
            "collection": corpus.chunks(),
            "field": corpus.parent_field(),
            "value": parent,
            "limit": LOOKUP_ROWS,
            "fields": fields,
        });
        let reply: Result<LookupReply<R>, _> = self.ask("db_lookup", arguments).await;
        let reply = reply.map_err(|error| {
            // The endpoint has one code for every bad argument. These words of
            // `db_lookup` in hades-core/src/dispatch.rs name this one, and
            // `viewer_replies` there holds them.
            if error.code == INVALID_PARAMS && error.message.contains(NO_LOOKUP_INDEX) {
                return CallError::new("NO_PASSAGE_INDEX", NO_PASSAGES);
            }
            error
        })?;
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
pub(crate) mod tests {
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
    pub(crate) struct Fake {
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
        pub(crate) fn seen(&self) -> Vec<(&'static str, Value)> {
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

    pub(crate) fn fake(
        permits: usize,
        answer: impl Fn(&str, &Value) -> Result<Value, ToolError> + Send + Sync + 'static,
    ) -> Arc<Calls<Fake>> {
        Arc::new(Calls::new(Fake {
            seen: Arc::default(),
            gate: Arc::new(Semaphore::new(permits)),
            answer: Box::new(answer),
        }))
    }

    /// Answers each tool with the content of its reply file.
    pub(crate) fn from_files(tool: &str, _: &Value) -> Result<Value, ToolError> {
        Ok(match tool {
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

    pub(crate) fn healthy() -> Arc<Calls<Fake>> {
        fake(Semaphore::MAX_PERMITS, from_files)
    }

    /// An endpoint that gives every call this one reply.
    fn answers(data: Value) -> Arc<Calls<Fake>> {
        fake(Semaphore::MAX_PERMITS, move |_, _| Ok(data.clone()))
    }

    pub(crate) fn fails(code: &str, message: &str) -> Arc<Calls<Fake>> {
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
            let calls = healthy();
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
            ] {
                assert_eq!(refused.unwrap().code, "INVALID_PARAMS", "{parent:?}");
            }
        }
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
    async fn the_original_is_named_from_the_home_folder_down() {
        let calls = |source: &'static str, top: &'static str| {
            fake(1000, move |tool, arguments| {
                assert_eq!(tool, "db_get");
                let key = arguments["key"].as_str().unwrap();
                match (arguments["collection"].as_str().unwrap(), key) {
                    ("documents", "f1") => Ok(json!({"source": source, "content_hash": "ab"})),
                    ("home_files", "f1") => Ok(json!({"name": "a.pdf", "parent": "d2"})),
                    ("home_folders", "d2") => Ok(json!({"name": "new", "parent": "d1"})),
                    ("home_folders", "d1") => Ok(json!({"name": "papers", "parent": top})),
                    _ => Err(ToolError {
                        code: "NOT_FOUND".into(),
                        message: "no such document".into(),
                    }),
                }
            })
        };
        let found = calls("home_map", "root").original("f1").await.unwrap();
        assert_eq!(found.names, ["papers", "new", "a.pdf"]);
        assert_eq!(found.hash, "ab");
        // Another source, a row that is not there, and a ring of folders.
        for (calls, key) in [
            (calls("upload", "root"), "f1"),
            (calls("home_map", "root"), "f9"),
            (calls("home_map", "d2"), "f1"),
            (calls("home_map", "d9"), "f1"),
        ] {
            let error = calls.original(key).await.unwrap_err();
            assert_eq!(error.code, "NO_ORIGINAL");
            assert_eq!(error.status, StatusCode::NOT_FOUND);
        }
    }

    #[tokio::test]
    async fn a_graph_that_links_nothing_yet_is_not_the_first() {
        let graph = |name: &str, links: &str| json!({"name": name, "edge_definitions": [{"collection": links}]});
        let held = |name: &str, count: u64| json!({"name": name, "type": "edge", "count": count});
        let calls = answers(json!({
            "graphs": [graph("code", "calls"), {"name": "bare"}, graph("papers", "parts"), graph("home", "holds")],
            "collections": [held("calls", 0), held("parts", 3), held("holds", 9)],
        }));
        let start = serde_json::to_value(calls.start().await.unwrap()).unwrap();
        // The page gets the names alone, and two of a kind stay in order.
        let names = ["papers", "home", "code", "bare"].map(|name| json!({ "name": name }));
        assert_eq!(start["graphs"], json!(names));
    }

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
                    // The code graph of the files links nothing, so it is not first.
                    assert_eq!(names, ["papers", "codebase_graph"]);
                }
                "db_collections.json" => {
                    let start = calls.start().await.unwrap();
                    assert_eq!(start.collections.len(), 13);
                    assert_eq!(
                        json!([start.collections[0], start.collections[12]]),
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
                             "text": "window first. Each passage is then pooled."}
                        ])
                    );
                }
                "db_lookup.json" => {
                    let text = calls.text(Corpus::Default, "paper_a").await.unwrap();
                    assert_eq!(
                        json!(text),
                        json!({"text": "Late chunking reads the whole window first. \
                                        Each passage is then pooled.",
                            "whole": true, "overlap": false, "gap": false, "spacing": false})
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
                            "processing_timestamp": "2026-12-20T09:14:03.120000+00:00"
                        }})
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
                                "attrs": {"relation": "has_chunk"}}],
                            "rows": 1
                        })
                    );
                }
                other => panic!("no method reads replies/{other}"),
            }
        }
        assert_eq!(files, 8, "a reply file is gone");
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
            // Its place counts: six passages before it did not come.
            assert_eq!(text.text, "[…]\n\nwords", "{index}");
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
        // The lost one still counts towards the endpoint's limit.
        assert_eq!(delta.rows, 3);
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

    /// Without this index a document cannot be read, and only the operator can
    /// add it. The endpoint's own words name a field and not what to do.
    #[tokio::test]
    async fn a_missing_index_says_what_is_missing_and_who_adds_it() {
        let words = "invalid parameter 'field': collection 'chunks' has no persistent \
                     leading-field index for 'parent_key'; indexed fields available: []";
        let calls = fails("INVALID_PARAMS", words);
        for error in [
            calls.text(Corpus::Default, "a").await.err(),
            calls.passage(Corpus::Default, "a", 0).await.err(),
        ] {
            let error = error.unwrap();
            assert_eq!(error.code, "NO_PASSAGE_INDEX");
            assert_eq!(error.status, StatusCode::BAD_GATEWAY);
            assert!(error.message.contains("config/schemas/codebase.yaml"));
        }
        let other = fails("INVALID_PARAMS", "another reason");
        let error = other.text(Corpus::Default, "a").await.err().unwrap();
        assert_eq!(error.code, "INVALID_PARAMS");
    }

    #[tokio::test]
    async fn a_thousand_chunks_are_not_whole() {
        for (rows, whole) in [(1000, false), (999, true)] {
            // 7 divides neither count, so this is every index once, mixed.
            let documents: Vec<_> = (0..rows)
                .map(|i| i * 7 % rows)
                .map(|i| json!({"chunk_index": i, "text": format!("part {i}\n")}))
                .collect();
            assert_ne!(documents[1]["chunk_index"], 1);
            let calls = answers(json!({"documents": documents}));
            let text = calls.text(Corpus::Codebase, "src_search_rs").await.unwrap();
            assert_eq!(text.whole, whole, "{rows}");
            let parts: String = (0..rows).map(|i| format!("part {i}\n")).collect();
            assert_eq!(text.text, parts);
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
            ("VIEWER_BUSY", 503),
            ("MCP_BUSY", 503),
            ("MCP_SHUTTING_DOWN", 503),
            ("SEARCH_OVERLOADED", 503),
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

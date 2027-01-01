//! The replies the graph viewer reads, checked against the handlers that make
//! them (g9 step 2).
//!
//! `testdata/viewer/` is all the viewer and the endpoint share, because
//! `hades-frontend` depends on no other HADES crate. `calls.json` holds what
//! the viewer sends. Each file in `replies/` holds the envelope's `data` for
//! one of those calls over the rows [`seed`] writes. Use a separate ArangoDB
//! server; ARANGO_TESTS=1 makes prerequisites strict.
use std::collections::BTreeSet;
use std::future::Future;

use hades_core::chunking::prechunk::prechunk;
use hades_core::chunking::{ChunkingStrategy, SlidingWindowChunking, TextChunk, TokenChunking};
use hades_core::code::AstChunking;
use hades_core::config::HadesConfig;
use hades_core::db::{ArangoPool, crud, index};
use hades_core::dispatch::{DispatchError, HandlerError, dispatch};
use hades_core::schema_apply::{self, ApplyOptions};
use hades_core::service::handler_error_code;
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};
#[path = "common/embedding_mock.rs"]
mod embedding_mock;
/// The viewer's own joining, so that it meets the chunkers it has to undo. It is
/// a file of this repository and no dependency between the crates.
#[path = "../../hades-frontend/src/passages.rs"]
mod passages;

const CALLS: &str = include_str!("../testdata/viewer/calls.json");
/// The model name `embedding_mock` answers with. A search refuses a stored
/// vector that names another one.
const MODEL: &str = "jinaai/jina-embeddings-v4";
const DIMENSION: usize = 2048;

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------

/// `value` with every scalar replaced by the name of its JSON type.
///
/// An array becomes the shape of every item, sorted, and repeats are kept. A
/// document with a title and one without differ in shape, and the server
/// chooses the order of rows, graphs and collections, so the first item alone
/// would hide the others and could change between runs. Without the repeats, a
/// row that lost its title would pass as one more row that never had one. So a
/// file holds as many rows as the reply. A null is a type of its own and
/// matches only a null.
fn shape(value: &Value) -> Value {
    match value {
        Value::Null => json!("null"),
        Value::Bool(_) => json!("bool"),
        Value::Number(_) => json!("number"),
        Value::String(_) => json!("string"),
        Value::Array(items) => {
            let mut shapes: Vec<Value> = items.iter().map(shape).collect();
            shapes.sort_by_key(Value::to_string);
            Value::Array(shapes)
        }
        Value::Object(map) => map.iter().map(|(k, v)| (k.clone(), shape(v))).collect(),
    }
}

/// The path of every null, empty array and empty object under `value`. Those
/// are the places where [`shape`] cannot say what belongs there.
fn gaps(value: &Value) -> BTreeSet<String> {
    fn walk(value: &Value, path: &str, out: &mut BTreeSet<String>) {
        match value {
            Value::Null => {
                out.insert(path.to_string());
            }
            Value::Array(items) if items.is_empty() => {
                out.insert(path.to_string());
            }
            Value::Object(map) if map.is_empty() => {
                out.insert(path.to_string());
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, &format!("{path}[]"), out);
                }
            }
            Value::Object(map) => {
                for (key, inner) in map {
                    walk(inner, &format!("{path}.{key}"), out);
                }
            }
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    walk(value, "", &mut out);
    out
}

#[test]
fn a_shape_tells_a_renamed_key_another_type_and_a_null_apart() {
    let base = json!({"rows": [{"id": "a", "n": 1}]});
    assert_eq!(shape(&base), shape(&json!({"rows": [{"n": 7, "id": "b"}]})));
    for other in [
        json!({"rows": [{"key": "a", "n": 1}]}),
        json!({"rows": [{"id": "a"}]}),
        json!({"rows": [{"id": "a", "n": "1"}]}),
        json!({"rows": [{"id": "a", "n": null}]}),
        json!({"rows": []}),
    ] {
        assert_ne!(shape(&base), shape(&other), "{other}");
    }

    // Two rows with a title and one without, as `db_query` returns them.
    let mixed = json!([{"id": "a", "t": "x"}, {"id": "a", "t": "x"}, {"id": "b", "t": null}]);
    assert_eq!(
        shape(&mixed),
        shape(&json!([{"id": "b", "t": null}, {"id": "a", "t": "x"}, {"id": "c", "t": "y"}])),
        "the order of rows is not part of a shape"
    );
    for other in [
        // Either kind of row loses a key.
        json!([{"id": "a", "t": "x"}, {"id": "a"}, {"id": "b", "t": null}]),
        json!([{"id": "a", "t": "x"}, {"id": "a", "t": "x"}, {"t": null}]),
        // One row turns into the other kind. Both kinds are still there.
        json!([{"id": "a", "t": "x"}, {"id": "a", "t": null}, {"id": "b", "t": null}]),
        // A row is missing.
        json!([{"id": "a", "t": "x"}, {"id": "b", "t": null}]),
        json!([{"id": "a", "t": "x"}, {"id": "a", "t": "x"}]),
    ] {
        assert_ne!(shape(&mixed), shape(&other), "{other}");
    }

    assert!(gaps(&base).is_empty());
    assert_eq!(
        gaps(&json!({"rows": [{"id": null}], "none": [], "empty": {}})),
        BTreeSet::from([".rows[].id".into(), ".none".into(), ".empty".into()])
    );
}

// ---------------------------------------------------------------------------
// The database
// ---------------------------------------------------------------------------

/// A vector of [`DIMENSION`] with these first two numbers. The mock embeds the
/// query as `[1, 0, ...]`, so `x` is the score when `x² + y² = 1`.
fn vector(x: f64, y: f64) -> Vec<f64> {
    let mut vector = vec![0.0; DIMENSION];
    (vector[0], vector[1]) = (x, y);
    vector
}

const PAPER_A: &str = "Late chunking reads the whole window first. Each passage is then pooled.";
const PAPER_B: &str = "A reader opens each page in order.";
const SEARCH_RS: &str = "pub fn window(text: &str) -> usize { text.len() }\n\n\
     pub fn pool(rows: &[f32]) -> f32 { rows.iter().sum() }\n";

/// Ingest's own chunker, with passages short enough for these texts.
fn cut(text: &str) -> Vec<TextChunk> {
    TokenChunking {
        chunk_size: 7,
        overlap: 2,
    }
    .chunk(text)
}

/// The passage of [`SEARCH_RS`] that starts with `start`, as the code ingest
/// cuts it: without the white space around it.
fn definition(index: usize, start: &str) -> TextChunk {
    let from = SEARCH_RS.find(start).unwrap();
    let text = SEARCH_RS[from..].lines().next().unwrap();
    TextChunk {
        text: text.to_string(),
        start_char: from,
        end_char: from + text.len(),
        chunk_index: index,
        total_chunks: 2,
    }
}

/// The viewer cuts what two passages share by these offsets, so the file has to
/// hold what the chunker makes. This part needs no server.
#[test]
fn the_passages_of_the_lookup_file_are_the_chunkers() {
    let file: Value =
        serde_json::from_str(include_str!("../testdata/viewer/replies/db_lookup.json")).unwrap();
    let cut: Vec<Value> = cut(PAPER_A)
        .iter()
        .map(|chunk| {
            json!({"chunk_index": chunk.chunk_index, "text": chunk.text,
                "start_char": chunk.start_char, "end_char": chunk.end_char})
        })
        .collect();
    assert_eq!(file["documents"], json!(cut));
}

/// What the viewer shows of these passages, in the shape of its route's reply.
fn joined(chunks: &[TextChunk], code: bool) -> passages::Text {
    let rows = chunks.iter().map(|chunk| passages::Passage {
        index: chunk.chunk_index as u32,
        text: chunk.text.clone(),
        start: Some(chunk.start_char),
        end: Some(chunk.end_char),
    });
    passages::join(rows.collect(), code, true)
}

#[test]
fn the_viewer_joins_what_ingest_cuts() {
    let line = "Le café 🦀 est naïve; 👩\u{200d}🔬 lit\tla  fenêtre entière.\n\u{c}\n";
    let long = line.repeat(400);
    let source = long.trim();
    let by_words = TokenChunking::default().chunk(source);
    let by_letters = SlidingWindowChunking::default().chunk(source);
    let (by_bytes, _) = prechunk(by_words.clone(), 1000, 300).unwrap();
    for chunks in [by_words, by_letters, by_bytes] {
        assert!(chunks.len() > 3 && chunks[1].start_char < chunks[0].end_char);
        let text = joined(&chunks, false);
        assert_eq!(text.text, source);
        assert!(!text.gap && !text.overlap && !text.spacing);
    }

    // One definition too long for a passage, cut at its lines.
    let body: String = (0..2000)
        .map(|i| format!("    x_{i} = {i}  # é\n"))
        .collect();
    let code = format!("def big():\n{body}");
    let lines = AstChunking::new(Vec::new()).chunk(&code);
    let (parts, _) = prechunk(lines.clone(), 1000, 300).unwrap();
    assert!(lines.len() > 3 && parts.len() > lines.len());
    // The last line break of all is lost, with nothing after it.
    assert_eq!(joined(&lines, true).text, code.trim_end());
    assert_eq!(joined(&parts, true).text, code.trim_end());
    let carriage = AstChunking::new(Vec::new()).chunk(&code.replace('\n', "\r\n"));
    let text = joined(&carriage, true);
    assert_eq!(text.text, code.trim_end());
    assert!(text.spacing);
}

/// One chunk row and its embedding row, with the key names the ingest writes.
async fn insert_chunk(
    pool: &ArangoPool,
    (chunks, embeddings, key_field): (&str, &str, &str),
    parent: &str,
    passage: &TextChunk,
    vector: Vec<f64>,
) {
    let index = passage.chunk_index;
    let key = format!("{parent}_chunk_{index}");
    let mut chunk = json!({
        "_key": key, "chunk_index": index, "total_chunks": passage.total_chunks,
        "text": passage.text, "start_char": passage.start_char, "end_char": passage.end_char,
    });
    chunk[key_field] = json!(parent);
    if key_field == "parent_key" {
        // Only the document pipeline writes `doc_key` beside the foreign key.
        chunk["doc_key"] = json!(parent);
    }
    let mut embedding = json!({
        "_key": format!("{key}_emb"), "chunk_key": key, "chunk_index": index,
        "model": MODEL, "dimension": DIMENSION, "embedding": vector,
    });
    embedding[key_field] = json!(parent);
    insert(pool, chunks, chunk).await;
    insert(pool, embeddings, embedding).await;
}

async fn insert(pool: &ArangoPool, collection: &str, row: Value) {
    crud::insert_document(pool, collection, &row)
        .await
        .unwrap_or_else(|e| panic!("seeding {collection}: {e}"));
}

/// Two documents, one code file, their chunks, and the graph `papers` with one
/// edge from the first document to its first chunk.
///
/// `paper_a` has the title that `--metadata` or an older ingest gave it.
/// `paper_b` has what the native ingest writes and so has no title, no
/// `external_id` and no `processing_timestamp`. Every document ingested with
/// no `--metadata` is like it, and a parser that requires a title must fail on
/// these files.
async fn seed(pool: &ArangoPool) {
    // The shipped file declares no field of either profile, and `orient` lists the
    // declared ones: one for each, so that the lists have a shape.
    for (collection, field) in [("documents", "source_rel"), ("codebase_files", "language")] {
        index::ensure_lookup_index(pool, collection, field)
            .await
            .expect("declare a lookup field");
    }
    insert(
        pool,
        "documents",
        json!({
            "_key": "paper_a",
            "title": "Pooling after the window",
            "external_id": "example-0001",
            "source_rel": "papers/paper_a.md",
            "chunk_count": 2,
            "status": "PROCESSED",
            "processing_timestamp": "2026-12-20T09:14:03.120000+00:00",
            // Absent from db_get.json: a bulk field is not sent unasked.
            "full_text": PAPER_A,
        }),
    )
    .await;
    // The fields `Pipeline::store` writes, then the ones `hades ingest` adds.
    insert(
        pool,
        "documents",
        json!({
            "_key": "paper_b",
            "full_text": PAPER_B,
            "tables": 0,
            "equations": 0,
            "images": 0,
            "chunk_count": 1,
            "embedding_model": MODEL,
            "embedding_dimension": DIMENSION,
            "embedding_window_plan": null,
            "extractor_metadata": {"extractor": "docling"},
            "source": "local",
            "source_git": null,
            "source_path": "/corpus/papers/paper_b.md",
            "source_rel": "papers/paper_b.md",
            "content_hash": "sha256:example",
            "ingested_at": "2026-12-21T11:30:00.000000+00:00",
            "status": "PROCESSED",
        }),
    )
    .await;
    // No title and no processing_timestamp, as the code ingest writes it.
    insert(
        pool,
        "codebase_files",
        json!({
            "_key": "src_search_rs",
            "path": "src/search.rs",
            "language": "rust",
            "chunk_count": 2,
            "status": "PROCESSED",
        }),
    )
    .await;

    let document = ("chunks", "embeddings", "parent_key");
    let code = ("codebase_chunks", "codebase_embeddings", "file_key");
    let paper_a = cut(PAPER_A);
    assert_eq!(paper_a.len(), 2);
    let paper_b = &cut(PAPER_B)[0];
    let window = definition(0, "pub fn window");
    let pooled = definition(1, "pub fn pool");
    for (names, parent, passage, vector) in [
        (document, "paper_a", &paper_a[0], vector(1.0, 0.0)),
        (document, "paper_a", &paper_a[1], vector(0.6, 0.8)),
        (document, "paper_b", paper_b, vector(0.8, 0.6)),
        (code, "src_search_rs", &window, vector(1.0, 0.0)),
        (code, "src_search_rs", &pooled, vector(0.6, 0.8)),
    ] {
        insert_chunk(pool, names, parent, passage, vector).await;
    }

    pool.writer()
        .post(
            "gharial",
            &json!({"name": "papers", "edgeDefinitions": [
                {"collection": "paper_chunk_edges", "from": ["documents"], "to": ["chunks"]},
            ]}),
        )
        .await
        .expect("create the graph papers and its edge collection");
    insert(
        pool,
        "paper_chunk_edges",
        json!({
            "_key": "paper_a_has_chunk_0",
            "_from": "documents/paper_a",
            "_to": "chunks/paper_a_chunk_0",
            "relation": "has_chunk",
        }),
    )
    .await;
}

/// A fresh database with the shipped `codebase.yaml` applied and [`seed`]'s
/// rows in it. The file is applied, not copied, so the lookups run on the
/// indexes a user's database has.
async fn with_seed<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    with_temp_db(tag, Fixtures::Empty, |pool| async move {
        let schema = schema_apply::parse(include_str!("../../../config/schemas/codebase.yaml"))
            .expect("codebase.yaml must parse");
        schema_apply::apply(&pool, &schema, ApplyOptions::default())
            .await
            .expect("codebase.yaml must apply to an empty database");
        seed(&pool).await;
        f(pool).await;
    })
    .await;
}

// ---------------------------------------------------------------------------
// The calls and the replies
// ---------------------------------------------------------------------------

/// The daemon frame of the call `name` in `calls.json`.
fn command(name: &str) -> Value {
    let calls: Vec<Value> = serde_json::from_str(CALLS).unwrap();
    calls
        .iter()
        .find(|call| call["name"] == name)
        .unwrap_or_else(|| panic!("calls.json has no call {name}"))["command"]
        .clone()
}

/// Run one daemon frame through `dispatch()`, with an embedder that lives as
/// long as the call when the frame is a search.
async fn answer(pool: &ArangoPool, frame: Value) -> Result<Value, DispatchError> {
    let mut config = HadesConfig::with_database(pool.database());
    let dir = tempfile::tempdir().unwrap();
    let mut embedder = None;
    if frame["command"] == "db.query" {
        let socket = dir.path().join("embed.sock");
        embedder = Some(embedding_mock::start_embedder(&socket, 1).await);
        config.embedding.service.socket = socket.to_string_lossy().into_owned();
    }
    let reply = dispatch(pool, &config, serde_json::from_value(frame).unwrap()).await;
    if let Some(embedder) = embedder {
        embedder.abort();
    }
    reply
}

/// The reply to `frame` over the seed has the shape of `file`, and `open` is
/// every path that is null or empty, in the file and in the reply alike. A gap
/// that is not named fails, because it would hide what a parser reads there.
async fn check(tag: &str, file: &str, frame: Value, open: &[&str]) {
    let want: Value = serde_json::from_str(file).unwrap();
    let open: BTreeSet<String> = open.iter().map(|path| path.to_string()).collect();
    // Before the database, so a gap in the file fails on every machine.
    assert_eq!(gaps(&want), open, "gaps in the file");
    with_seed(tag, |pool| async move {
        let got = answer(&pool, frame).await.unwrap();
        assert_eq!(gaps(&got), open, "gaps in the reply: {got:#}");
        assert_eq!(shape(&got), shape(&want), "{got:#}");
    })
    .await;
}

#[tokio::test]
async fn orient_has_the_shape_of_its_file() {
    check(
        "viewer_orient",
        include_str!("../testdata/viewer/replies/orient.json"),
        // Not in calls.json: the client asks this once, when it connects, to
        // learn the name of its database.
        json!({"command": "orient", "params": {"collection": null}}),
        // `paper_b` and the code file have neither field. The row of
        // `paper_a` pins the type both have when they are there.
        &[
            ".profiles[].recent[].processing_timestamp",
            ".profiles[].recent[].title",
        ],
    )
    .await;
}

#[tokio::test]
async fn graph_list_has_the_shape_of_its_file() {
    check(
        "viewer_graph_list",
        include_str!("../testdata/viewer/replies/graph_list.json"),
        command("graphs"),
        &[],
    )
    .await;
}

#[tokio::test]
async fn db_collections_has_the_shape_of_its_file() {
    check(
        "viewer_collections",
        include_str!("../testdata/viewer/replies/db_collections.json"),
        command("collections"),
        &[],
    )
    .await;
}

#[tokio::test]
async fn db_list_has_the_shape_of_its_file() {
    check(
        "viewer_list",
        include_str!("../testdata/viewer/replies/db_list.json"),
        command("list_documents"),
        // No gap for `paper_b`: a field that a row lacks is left out of it.
        &[],
    )
    .await;
}

#[tokio::test]
async fn db_query_has_the_shape_of_its_file() {
    check(
        "viewer_query",
        include_str!("../testdata/viewer/replies/db_query.json"),
        command("search_documents"),
        // The viewer asks for no figures, so the list is always empty. A
        // search sends null for a field that the document lacks, where a
        // list leaves the key out.
        &[".figures", ".results[].external_id", ".results[].title"],
    )
    .await;
}

#[tokio::test]
async fn db_lookup_has_the_shape_of_its_file() {
    check(
        "viewer_lookup",
        include_str!("../testdata/viewer/replies/db_lookup.json"),
        command("text_document"),
        &[],
    )
    .await;
}

#[tokio::test]
async fn db_get_has_the_shape_of_its_file() {
    check(
        "viewer_get",
        include_str!("../testdata/viewer/replies/db_get.json"),
        command("node"),
        &[],
    )
    .await;
}

#[tokio::test]
async fn graph_neighbors_has_the_shape_of_its_file() {
    check(
        "viewer_neighbors",
        include_str!("../testdata/viewer/replies/graph_neighbors.json"),
        command("neighbors"),
        &[],
    )
    .await;
}

/// Five calls have no reply file of their own: they share a tool with one that
/// has. This is what shows that their collections, indexes and fields exist.
#[tokio::test]
async fn the_calls_without_a_file_are_answered_with_the_rows_they_name() {
    with_seed("viewer_calls", |pool| async move {
        let list = answer(&pool, command("list_files")).await.unwrap();
        assert_eq!(
            list["documents"],
            json!([{
                "_id": "codebase_files/src_search_rs", "_key": "src_search_rs",
                "path": "src/search.rs", "language": "rust",
            }])
        );

        let found = answer(&pool, command("search_code")).await.unwrap();
        let rows = found["results"].as_array().unwrap();
        assert_eq!(rows.len(), 2, "{found:#}");
        for row in rows {
            // Both names carry the file's key, so a parser needs only one.
            assert_eq!(row["parent_key"], "src_search_rs", "{row}");
            assert_eq!(row["file_key"], "src_search_rs", "{row}");
            assert!(row["title"].is_null(), "{row}");
        }

        // The offsets that the viewer joins by are where the texts stand.
        let mut text = answer(&pool, command("text_document")).await.unwrap();
        let rows = text["documents"].as_array_mut().unwrap();
        rows.sort_by_key(|row| row["start_char"].as_u64());
        for row in rows.iter() {
            let at = |name: &str| row[name].as_u64().unwrap() as usize;
            assert_eq!(row["text"], PAPER_A[at("start_char")..at("end_char")]);
        }
        assert!(rows[1]["start_char"].as_u64() < rows[0]["end_char"].as_u64());

        // An index lookup promises no order, so the rows are sorted here.
        let mut passage = answer(&pool, command("passage")).await.unwrap();
        let rows = passage["documents"].as_array_mut().unwrap();
        rows.sort_by_key(|row| row["chunk_index"].as_u64());
        assert_eq!(
            passage["documents"],
            json!([
                {"_id": "chunks/paper_a_chunk_0", "chunk_index": 0},
                {"_id": "chunks/paper_a_chunk_1", "chunk_index": 1},
            ])
        );

        // The chunk has no `body`, so the reply has none and no null for it.
        assert_eq!(
            answer(&pool, command("node_text")).await.unwrap(),
            json!({
                "_id": "chunks/paper_a_chunk_0",
                "text": "Late chunking reads the whole window first.",
            })
        );

        let text = answer(&pool, command("text_file")).await.unwrap();
        assert_eq!(text["count"], 2, "{text:#}");
        for row in text["documents"].as_array().unwrap() {
            assert_eq!(
                shape(row),
                json!({"chunk_index": "number", "text": "string",
                    "start_char": "number", "end_char": "number"})
            );
        }
    })
    .await;
}

/// A database made without a schema file has the collections and no lookup
/// index, so the viewer must expect this answer instead of a text.
#[tokio::test]
async fn a_file_without_a_chunk_index_is_refused_by_lookup() {
    with_temp_db("viewer_no_index", Fixtures::Empty, |pool| async move {
        for collection in ["documents", "chunks", "embeddings"] {
            crud::create_collection(&pool, collection, None)
                .await
                .unwrap();
        }
        let error = answer(&pool, command("text_document")).await.unwrap_err();
        let DispatchError::Handler(error) = error else {
            panic!("not a handler error: {error}");
        };
        assert_eq!(handler_error_code(&error), "INVALID_PARAMS", "{error}");
        // The field, not the limit or another argument the code also covers.
        assert!(
            matches!(&error, HandlerError::InvalidParameter { name, reason }
                if name == "field" && reason.contains("no persistent leading-field index")),
            "{error}"
        );
    })
    .await;
}

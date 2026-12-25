//! `db.text` against a real server, one fresh database per test (g10 step 1,
//! s51). The server cuts the text, so only a server can prove the cut. Use a
//! separate ArangoDB server; ARANGO_TESTS=1 makes prerequisites strict.
use std::collections::BTreeSet;
use std::future::Future;
use std::time::Instant;

use hades_core::chunking::{ChunkingStrategy, TextChunk, TokenChunking};
use hades_core::config::HadesConfig;
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoPool, crud, keys};
use hades_core::dispatch::{
    DB_TEXT_AQL_FOR_TEST, DaemonCommand, DbLookupParams, DbTextParams, DispatchError, HandlerError,
    MAX_TEXT_PART, db_text_for_test, dispatch,
};
use hades_core::schema_apply::{self, ApplyOptions};
use hades_core::service::{error_chain, handler_error_code};
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

/// The sizes the joining test reads at: four in a row, so that the ends of
/// parts fall at every distance from the start of a character.
const SIZES: [u32; 4] = [1_024, 1_025, 1_026, 1_027];

/// Exactly `bytes` bytes that mix characters of 1, 2, 3 and 4 bytes.
///
/// The order is irregular but fixed. A short repeated unit falls into step
/// with the part size, and then some cuts never happen.
fn mixed_text(bytes: usize) -> String {
    let mut text = String::with_capacity(bytes);
    let mut state: u32 = 51;
    while text.len() + 4 <= bytes {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        text.push(['a', 'é', '€', '😀'][(state >> 16) as usize % 4]);
    }
    while text.len() < bytes {
        text.push('a');
    }
    text
}

/// A text beyond ASCII and what the chunker of `hades ingest` makes of it.
///
/// It starts with a 3-byte space, so even the first chunk has a character
/// beyond ASCII before it. Each word is numbered, so no chunk's words appear
/// at a second place.
fn chunked_text() -> (String, Vec<TextChunk>) {
    let mut text = String::from("\u{3000}");
    for n in 0..200 {
        text.push_str(&format!("naïve{n} 漢字{n} 😀{n} plain{n}. "));
    }
    let chunks = TokenChunking {
        chunk_size: 40,
        overlap: 10,
    }
    .chunk(&text);
    (text, chunks)
}

/// Runs without a server: the texts below can show what they are used for.
#[test]
fn the_fixtures_can_tell_a_wrong_cut() {
    let text = mixed_text(200_000);
    assert_eq!(text.len(), 200_000);
    let mut backs = BTreeSet::new();
    for size in SIZES {
        let mut offset = 0;
        while offset < text.len() {
            let want = (size as usize).min(text.len() - offset);
            let back = (0..4)
                .find(|back| text.is_char_boundary(offset + want - back))
                .unwrap();
            backs.insert(back);
            offset += want - back;
        }
    }
    assert_eq!(
        backs,
        BTreeSet::from([0, 1, 2, 3]),
        "every end position of the query is needed"
    );

    let (text, chunks) = chunked_text();
    assert!(chunks.len() > 10, "{}", chunks.len());
    for chunk in &chunks {
        let characters = text[..chunk.start_char].chars().count();
        assert!(
            !text
                .get(characters..)
                .is_some_and(|rest| rest.starts_with(&chunk.text)),
            "chunk {} is also found at a character count",
            chunk.chunk_index
        );
        assert_ne!(chunk.text.chars().count(), chunk.text.len());
    }
}

/// A fresh database that holds `rows` in `documents`.
async fn with_documents<F, Fut>(tag: &str, rows: Vec<Value>, f: F)
where
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    with_temp_db(tag, Fixtures::Empty, |pool| async move {
        insert(&pool, "documents", &rows).await;
        f(pool).await;
    })
    .await;
}

async fn insert(pool: &ArangoPool, collection: &str, rows: &[Value]) {
    crud::create_collection(pool, collection, Some(2))
        .await
        .unwrap();
    let result = crud::insert_documents(pool, collection, rows, false)
        .await
        .unwrap();
    assert_eq!(result.created, rows.len() as u64);
}

async fn ask(
    pool: &ArangoPool,
    document_id: &str,
    offset: u64,
    size: Option<u32>,
) -> Result<Value, HandlerError> {
    let command = DaemonCommand::DbText(DbTextParams {
        document_id: document_id.into(),
        offset: Some(offset),
        size,
    });
    let config = HadesConfig::with_database(pool.database());
    match dispatch(pool, &config, command).await {
        Ok(data) => Ok(data),
        Err(DispatchError::Handler(error)) => Err(error),
        Err(other) => panic!("not a handler error: {other}"),
    }
}

async fn refused(pool: &ArangoPool, document_id: &str, offset: u64) -> (&'static str, String) {
    let error = ask(pool, document_id, offset, None).await.unwrap_err();
    (handler_error_code(&error), error.to_string())
}

/// Read a text to its end by following `next`, and join the parts.
async fn read_whole(pool: &ArangoPool, document_id: &str, size: u32, total: usize) -> String {
    let mut whole = String::new();
    let mut next = Some(0);
    while let Some(offset) = next {
        let reply = ask(pool, document_id, offset, Some(size)).await.unwrap();
        assert_eq!(reply["offset"], offset);
        assert_eq!(reply["total_bytes"], total);
        let text = reply["text"].as_str().unwrap();
        assert!(!text.is_empty() && text.len() <= size as usize);
        whole.push_str(text);
        next = reply["next"].as_u64();
        assert!(
            next.is_none_or(|next| next == whole.len() as u64),
            "{next:?}"
        );
    }
    whole
}

#[tokio::test]
async fn parts_join_to_the_stored_text() {
    let text = mixed_text(200_000);
    let row = json!({"_key": "mixed", "full_text": text, "content_hash": "abc"});
    with_documents("text_joins", vec![row], |pool| async move {
        for size in SIZES {
            let whole = read_whole(&pool, "documents/mixed", size, text.len()).await;
            // Not `assert_eq!`: a failure would print both texts.
            assert!(whole == text, "size {size} lost or changed a byte");
        }
        let reply = ask(&pool, "documents/mixed", 0, None).await.unwrap();
        assert_eq!(reply["content_hash"], "abc");
    })
    .await;
}

#[tokio::test]
async fn a_text_over_the_reply_limit_is_read_whole() {
    let text = mixed_text(3 * 1024 * 1024);
    let row = json!({"_key": "long", "full_text": text});
    with_documents("text_long", vec![row], |pool| async move {
        let whole = read_whole(&pool, "documents/long", MAX_TEXT_PART, text.len()).await;
        assert!(whole == text, "the parts are not the stored text");
    })
    .await;
}

/// The server's documentation does not say whether a text of this size fits the
/// memory limit of the query. The CI server cut all three parts, so a refusal
/// is a regression. The isolated runner keeps the printed lines in the log of
/// its CI artifact.
#[tokio::test]
async fn a_text_of_16_mib_is_cut() {
    let text = mixed_text(16 * 1024 * 1024);
    let row = json!({"_key": "large", "full_text": text});
    with_documents("text_16_mib", vec![row], |pool| async move {
        let size = MAX_TEXT_PART as usize;
        let middle = (0..4)
            .map(|back| text.len() / 2 - back)
            .find(|at| text.is_char_boundary(*at))
            .unwrap();
        let last = (0..4)
            .map(|on| text.len() - size + on)
            .find(|at| text.is_char_boundary(*at))
            .unwrap();
        // libtest leaves its own line open under `--nocapture`.
        println!();
        for (name, offset) in [("first", 0), ("middle", middle), ("last", last)] {
            let started = Instant::now();
            let answer = ask(&pool, "documents/large", offset as u64, Some(MAX_TEXT_PART)).await;
            let ms = started.elapsed().as_millis();
            let reply =
                answer.unwrap_or_else(|error| panic!("{name} part: {}", error_chain(&error)));
            let end = (0..4)
                .map(|back| (offset + size).min(text.len()) - back)
                .find(|at| text.is_char_boundary(*at))
                .unwrap();
            let part = reply["text"].as_str().unwrap();
            assert_eq!(part.len(), end - offset, "{name} part");
            // Not `assert_eq!`: a failure would print both texts.
            assert!(
                part == &text[offset..end],
                "the {name} part is not the text"
            );
            assert_eq!(reply["total_bytes"], text.len(), "{name} part");
            let next = (name != "last").then_some(end);
            assert_eq!(reply["next"], json!(next), "{name} part");
            println!("16 MiB text, {name} part: cut in {ms} ms");
        }
    })
    .await;
}

/// The bound counts characters, not bytes: the text at the bound is three
/// times as long in bytes. One of its characters is two units of UTF-16.
#[tokio::test]
async fn a_text_over_the_bound_is_refused_before_it_is_built() {
    let rows = vec![
        json!({"_key": "at", "full_text": "é€😀"}),
        json!({"_key": "over", "full_text": "é€😀a"}),
    ];
    with_documents("text_bound", rows, |pool| async move {
        let reply = db_text_for_test(&pool, "documents/at", 3).await.unwrap();
        assert_eq!(reply["text"], "é€😀");
        assert_eq!(reply["total_bytes"], 9);

        let error = db_text_for_test(&pool, "documents/over", 3)
            .await
            .unwrap_err();
        assert_eq!(handler_error_code(&error), "TEXT_TOO_LARGE");
        assert_eq!(
            error_chain(&error),
            "documents/over holds more text than db_text reads. The most is 16777216 characters, \
             and less when the database server's memory limit stops the cut"
        );

        // The row the server gives for it: no length in bytes, which needs the
        // hex form, and no part.
        let bind = json!({"id": "documents/over", "offset": 0, "size": 32_768, "most": 3});
        let rows = query::query(
            &pool,
            DB_TEXT_AQL_FOR_TEST,
            Some(&bind),
            None,
            false,
            ExecutionTarget::Reader,
        )
        .await
        .unwrap()
        .results;
        assert_eq!(
            rows,
            [json!({
                "found": true, "held": true, "over": true, "total": null, "part": null,
                "hash": null
            })]
        );
    })
    .await;
}

/// The hash `db.text` gives for a document that holds `fields`.
async fn hash_of(tag: &str, mut fields: Value, expected: Value) {
    fields["_key"] = json!("paper");
    fields["full_text"] = json!("a€b");
    with_documents(tag, vec![fields], |pool| async move {
        let reply = ask(&pool, "documents/paper", 0, None).await.unwrap();
        assert_eq!(reply["content_hash"], expected);
    })
    .await;
}

#[tokio::test]
async fn a_stored_content_hash_wins() {
    let fields = json!({
        "content_hash": "file", "file_ingestion": {"content_sha256": "other"}
    });
    hash_of("text_hash_own", fields, json!("file")).await;
}

#[tokio::test]
async fn a_profiled_document_gives_the_hash_of_its_file() {
    let fields = json!({
        "file_ingestion": {"content_sha256": "file"}, "source_sha256": "text"
    });
    hash_of("text_hash_profiled", fields, json!("file")).await;
    // Over 128 characters, so it counts as absent.
    let fields = json!({
        "content_hash": "h".repeat(129), "file_ingestion": {"content_sha256": "file"}
    });
    hash_of("text_hash_long", fields, json!("file")).await;
}

#[tokio::test]
async fn a_document_not_read_from_a_file_has_no_hash() {
    hash_of(
        "text_hash_none",
        json!({"source_sha256": "text"}),
        Value::Null,
    )
    .await;
}

#[tokio::test]
async fn an_offset_inside_a_character_is_refused() {
    let row = json!({"_key": "euro", "full_text": "a€b"});
    with_documents("text_inside", vec![row], |pool| async move {
        for offset in [2, 3] {
            assert_eq!(
                refused(&pool, "documents/euro", offset).await,
                (
                    "INVALID_PARAMS",
                    format!(
                        "invalid parameter 'offset': {offset} is inside a character of \
                         documents/euro. The next value of a reply is always the start of one"
                    )
                )
            );
        }
        // The two sides of the character are both good starts.
        for (offset, text) in [(1, "€b"), (4, "b")] {
            let reply = ask(&pool, "documents/euro", offset, None).await.unwrap();
            assert_eq!(reply["text"], text);
        }
    })
    .await;
}

#[tokio::test]
async fn an_offset_past_the_end_is_refused() {
    let row = json!({"_key": "euro", "full_text": "a€b"});
    with_documents("text_past", vec![row], |pool| async move {
        for offset in [6, u64::MAX] {
            assert_eq!(
                refused(&pool, "documents/euro", offset).await,
                (
                    "INVALID_PARAMS",
                    format!(
                        "invalid parameter 'offset': documents/euro holds 5 bytes of text, \
                         and {offset} is past the end"
                    )
                )
            );
        }
    })
    .await;
}

#[tokio::test]
async fn the_end_is_an_empty_part() {
    let row = json!({"_key": "euro", "full_text": "a€b"});
    with_documents("text_end", vec![row], |pool| async move {
        assert_eq!(
            ask(&pool, "documents/euro", 5, None).await.unwrap(),
            json!({
                "document_id": "documents/euro", "content_hash": null, "total_bytes": 5,
                "offset": 5, "next": null, "text": ""
            })
        );
    })
    .await;
}

#[tokio::test]
async fn an_empty_text_and_no_text_differ() {
    let rows = vec![
        json!({"_key": "empty", "full_text": ""}),
        json!({"_key": "none", "title": "no text"}),
    ];
    with_documents("text_empty", rows, |pool| async move {
        let reply = ask(&pool, "documents/empty", 0, None).await.unwrap();
        assert_eq!(reply["total_bytes"], 0);
        assert_eq!(reply["text"], "");
        assert_eq!(reply["next"], Value::Null);
        assert_eq!(
            refused(&pool, "documents/none", 0).await,
            (
                "INVALID_PARAMS",
                "invalid parameter 'document_id': documents/none holds no stored text".into()
            )
        );
    })
    .await;
}

#[tokio::test]
async fn a_missing_row_and_a_missing_collection_are_not_found() {
    let expected = || ("NOT_FOUND", "document not found: documents/gone".to_owned());
    with_documents(
        "text_no_row",
        vec![json!({"_key": "here"})],
        move |pool| async move {
            assert_eq!(refused(&pool, "documents/gone", 0).await, expected());
        },
    )
    .await;
    with_temp_db("text_no_col", Fixtures::Empty, move |pool| async move {
        assert_eq!(refused(&pool, "documents/gone", 0).await, expected());
    })
    .await;
}

/// A document ingest makes `figures` with no index, so a database that exists
/// lists the figures of a document only after its schema file is applied again
/// with `force`. The shipped file is applied, because the index is declared
/// there and nowhere else.
#[tokio::test]
async fn figures_are_listed_by_document() {
    with_temp_db("text_figures", Fixtures::Empty, |pool| async move {
        let row = json!({
            "_key": keys::figure_key("paper", 0), "parent_key": "paper",
            "kind": "figure", "index": 0, "text_offset": 6,
        });
        insert(&pool, "figures", &[row]).await;
        let config = HadesConfig::with_database(pool.database());
        let list = || {
            DaemonCommand::DbLookup(DbLookupParams {
                collection: "figures".into(),
                field: "parent_key".into(),
                value: json!("paper"),
                limit: Some(100),
                fields: Some(vec!["_key".into(), "text_offset".into()]),
            })
        };
        let error = dispatch(&pool, &config, list()).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has no persistent leading-field index for 'parent_key'"),
            "{error}"
        );

        let schema = schema_apply::parse(include_str!("../../../config/schemas/codebase.yaml"))
            .expect("codebase.yaml must parse");
        let options = ApplyOptions {
            dry_run: false,
            force: true,
        };
        schema_apply::apply(&pool, &schema, options).await.unwrap();

        assert_eq!(
            dispatch(&pool, &config, list()).await.unwrap(),
            json!({
                "collection": "figures", "count": 1,
                "documents": [{"_key": "paper_fig_0", "text_offset": 6}]
            })
        );
    })
    .await;
}

/// `start_char` and `end_char` are byte positions despite their names, and so
/// is an offset of `db.text`. A front end opens a passage by that agreement.
#[tokio::test]
async fn a_chunk_position_is_a_text_position() {
    let (text, chunks) = chunked_text();
    let row = json!({"_key": "paper", "full_text": text});
    with_documents("text_chunks", vec![row], |pool| async move {
        // The fields that ingest writes (`chunk_doc` in pipeline/orchestrator.rs).
        let rows: Vec<Value> = chunks
            .iter()
            .map(|chunk| {
                json!({
                    "_key": keys::chunk_key("paper", chunk.chunk_index),
                    "doc_key": "paper",
                    "parent_key": "paper",
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "total_chunks": chunk.total_chunks,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                })
            })
            .collect();
        insert(&pool, "chunks", &rows).await;

        let stored = query::query(
            &pool,
            "FOR c IN chunks FILTER c.parent_key == 'paper' SORT c.chunk_index RETURN c",
            None,
            None,
            false,
            ExecutionTarget::Reader,
        )
        .await
        .unwrap()
        .results;
        assert_eq!(stored.len(), chunks.len());
        for chunk in &stored {
            let words = chunk["text"].as_str().unwrap();
            let start = chunk["start_char"].as_u64().unwrap();
            let end = chunk["end_char"].as_u64().unwrap();
            assert_eq!(end - start, words.len() as u64, "{}", chunk["_key"]);
            let reply = ask(&pool, "documents/paper", start, None).await.unwrap();
            assert!(
                reply["text"].as_str().unwrap().starts_with(words),
                "{} is not at byte {start}",
                chunk["_key"]
            );
        }
    })
    .await;
}

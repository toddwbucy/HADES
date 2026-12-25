//! The summary of the home folder map against a real server, one fresh database
//! per test (g11, s55). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoError, ArangoPool, crud, keys};
use hades_core::dispatch::HandlerError;
use hades_core::home::{self, model::ApplyParams};
use hades_core::nav::{
    self, GROUPS, HEAD, LINKS, Overview, OverviewParams, PassOutcome, PassStats, Stage,
};
use hades_core::schema_apply::{self, ApplyOptions};
use hades_core::service::handler_error_code;
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

/// A fresh database with the shipped `home.yaml` applied, so a test cannot pass
/// on a layout that no user's database has.
async fn with_nav<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    with_temp_db(tag, Fixtures::Empty, |pool| async move {
        let schema = schema_apply::parse(include_str!("../../../config/schemas/home.yaml"))
            .expect("home.yaml must parse");
        schema_apply::apply(&pool, &schema, ApplyOptions::default())
            .await
            .expect("home.yaml must apply to an empty database");
        f(pool).await;
    })
    .await;
}

fn key(n: u32) -> String {
    format!("{n:032x}")
}

/// An op that adds an open folder directly in the home folder.
fn add_folder(n: u32, name: &str) -> Value {
    json!({
        "op": "add", "key": key(n), "parent": "root", "name": name,
        "node": {"kind": "folder", "dev": "66306", "ino": n.to_string(), "repo": false},
    })
}

async fn send(pool: &ArangoPool, revision: u64, ops: Vec<Value>) -> Result<Value, HandlerError> {
    let params = ApplyParams {
        revision,
        ops,
        caller: None,
    };
    home::apply(pool, params).await
}

async fn head(pool: &ArangoPool) -> Option<Value> {
    match crud::get_document(pool, GROUPS, HEAD).await {
        Ok(row) => Some(row),
        Err(error) if error.is_not_found() => None,
        Err(error) => panic!("{error}"),
    }
}

#[tokio::test]
async fn a_map_write_marks_the_summary() {
    with_nav("nav_mark", |pool| async move {
        assert!(head(&pool).await.is_none());
        send(&pool, 0, vec![add_folder(1, "notes")]).await.unwrap();
        let first = head(&pool).await.expect("the first map write left no mark");
        assert_eq!(first["mark"], 1);
        assert_eq!(first["next"], 1);
        assert!(first.get("revision").is_none(), "{first}");

        send(&pool, 1, vec![add_folder(2, "papers")]).await.unwrap();
        let second = head(&pool).await.unwrap();
        assert_eq!(second["mark"], 2);
        assert_eq!(second["next"], 1);
        let time = |row: &Value| row["marked_at"].as_u64().unwrap();
        assert!(time(&second) >= time(&first), "{first} {second}");
    })
    .await;
}

#[tokio::test]
async fn a_batch_that_changes_nothing_leaves_no_mark() {
    with_nav("nav_unchanged", |pool| async move {
        // Making the root row is a change, so an empty first batch marks.
        send(&pool, 0, vec![]).await.unwrap();
        assert_eq!(head(&pool).await.unwrap()["mark"], 1);

        let ops = vec![add_folder(1, "notes")];
        send(&pool, 1, ops.clone()).await.unwrap();
        let before = head(&pool).await.unwrap();
        assert_eq!(before["mark"], 2);
        let reply = send(&pool, 2, ops).await.unwrap();
        assert_eq!(
            reply,
            json!({
                "revision": 2,
                "applied": {"add": 0, "move": 0, "change": 0, "gone": 0, "back": 0},
                "unchanged": 1,
            })
        );
        // The whole row, `_rev` included: nothing wrote to it.
        assert_eq!(head(&pool).await.unwrap(), before);
    })
    .await;
}

#[tokio::test]
async fn a_map_write_works_without_the_summary_collections() {
    // A database whose schema file was not applied again has neither.
    with_nav("nav_absent", |pool| async move {
        for name in [GROUPS, LINKS] {
            crud::drop_collection(&pool, name, false).await.unwrap();
        }
        let reply = send(&pool, 0, vec![add_folder(1, "notes")]).await.unwrap();
        assert_eq!(reply["revision"], 1);
        let stored = crud::get_document(&pool, home::FOLDERS, &key(1))
            .await
            .unwrap();
        assert_eq!(stored["name"], "notes");
    })
    .await;
}

#[tokio::test]
async fn a_refused_batch_leaves_no_mark() {
    with_nav("nav_refused", |pool| async move {
        let orphan = json!({
            "op": "add", "key": key(2), "parent": key(9), "name": "lost",
            "node": {"kind": "folder", "dev": "66306", "ino": "2", "repo": false},
        });
        let error = send(&pool, 0, vec![add_folder(1, "notes"), orphan])
            .await
            .unwrap_err();
        assert!(
            matches!(error, HandlerError::InvalidParameter { .. }),
            "{error:?}"
        );
        assert!(head(&pool).await.is_none());

        send(&pool, 0, vec![add_folder(1, "notes")]).await.unwrap();
        let before = head(&pool).await.unwrap();
        let error = send(&pool, 0, vec![add_folder(2, "papers")])
            .await
            .unwrap_err();
        assert!(matches!(error, HandlerError::Conflict(_)), "{error:?}");
        assert_eq!(head(&pool).await.unwrap(), before);
    })
    .await;
}

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

const T1: &str = "2026-12-24T10:11:12.123456789Z";
const LEASE: Duration = Duration::from_secs(180);

async fn rows(pool: &ArangoPool, aql: &str, bind: Value) -> Vec<Value> {
    query::query(
        pool,
        aql,
        Some(&bind),
        Some(10_000),
        false,
        ExecutionTarget::Reader,
    )
    .await
    .unwrap()
    .results
}

async fn insert(pool: &ArangoPool, collection: &str, docs: &[Value]) {
    for docs in docs.chunks(5_000) {
        let result = crud::insert_documents(pool, collection, docs, false)
            .await
            .unwrap();
        assert_eq!(result.created, docs.len() as u64, "{collection}");
    }
}

/// A folder as `home::apply` stores it.
fn folder_row(n: u32, parent: &str, name: &str) -> Value {
    json!({
        "_key": key(n), "parent": parent, "name": name, "entry": format!("{parent}/{name}"),
        "dev": "66306", "ino": n.to_string(), "btime": T1, "repo": false,
        "first_seen": T1, "present": true,
    })
}

/// A file as `home::apply` stores it, in the state that a reading gave it.
fn file_row(n: u32, parent: &str, name: &str, size: u64, route: &str, state: &str) -> Value {
    json!({
        "_key": key(n), "parent": parent, "name": name, "entry": format!("{parent}/{name}"),
        "dev": "66306", "ino": n.to_string(), "btime": T1, "size": size, "mtime": T1,
        "link": false, "ext": name.rsplit('.').next(), "route": route, "state": state,
        "first_seen": T1, "present": true,
    })
}

/// A reading. Its own key is given, because nothing says what it looks like.
fn reading(edge: &str, file: u32, target: &str) -> Value {
    json!({"_key": edge, "_from": format!("home_files/{}", key(file)), "_to": target})
}

/// A document with its passages and figures, as the document pipeline stores them.
async fn insert_document(pool: &ArangoPool, doc: &str, passages: usize, figures: usize) {
    let row = json!({
        "_key": doc, "full_text": "text", "tables": 0, "equations": 0, "images": figures,
        "chunk_count": passages, "embedding_model": "test", "embedding_dimension": 2048,
    });
    insert(pool, "documents", &[row]).await;
    let chunks: Vec<Value> = (0..passages)
        .map(|i| {
            json!({
                "_key": keys::chunk_key(doc, i), "doc_key": doc, "parent_key": doc,
                "text": "text", "chunk_index": i, "total_chunks": passages,
                "start_char": i, "end_char": i + 1, "parent_chunk_index": i,
            })
        })
        .collect();
    insert(pool, "chunks", &chunks).await;
    let figures: Vec<Value> = (0..figures)
        .map(|i| {
            json!({
                "_key": keys::figure_key(doc, i), "parent_key": doc, "kind": "figure",
                "index": i, "image_sha256": "0", "width": 1, "height": 1,
                "mime_type": "image/jpeg", "page_no": 1,
            })
        })
        .collect();
    insert(pool, "figures", &figures).await;
}

/// A code file with its symbols and passages, as `codebase ingest` stores them.
async fn insert_code_file(pool: &ArangoPool, file: &str, symbols: usize, passages: usize) {
    let row = json!({
        "_key": file, "file_key_version": 2, "path": "main.rs", "rel_path": "main.rs",
        "kind": "file", "language": "rust", "content_hash": "0", "symbol_hash": "0",
        "symbol_count": symbols, "chunk_count": passages, "relationships_pending": false,
    });
    insert(pool, "codebase_files", &[row]).await;
    let symbols: Vec<Value> = (0..symbols)
        .map(|i| {
            json!({
                "_key": keys::symbol_key(file, &format!("f{i}"), i), "file_key": file,
                "file_path": "main.rs", "name": format!("f{i}"), "qualified_name": format!("f{i}"),
                "kind": "callable", "lang_kind": "function", "start_line": i, "end_line": i,
                "analysis_tier": "semantic", "analyzer": "test",
            })
        })
        .collect();
    insert(pool, "codebase_symbols", &symbols).await;
    let chunks: Vec<Value> = (0..passages)
        .map(|i| {
            json!({
                "_key": keys::chunk_key(file, i), "file_key": file, "chunk_index": i,
                "parent_chunk_index": i, "total_chunks": passages, "text": "text",
                "start_char": i, "end_char": i + 1, "symbols": [],
                "analysis_tier": "semantic", "analyzer": "test",
            })
        })
        .collect();
    insert(pool, "codebase_chunks", &chunks).await;
}

/// The home folder with two files, folder 1 in it, and folder 2 in that.
///
/// ```text
/// x.zip 4000, y.zip 50000
/// 1 work/        main.rs 20, drifted, 4 symbols and 2 passages
///                old.md 3, gone
///   2 papers/    a.md 100, current, 3 passages and 1 figure
///   3 node_modules/ (closed)
/// ```
///
/// Each size has a digit of its own, so a sum shows which files are in it.
async fn insert_three_levels(pool: &ArangoPool) {
    // An empty first batch makes the root row and revision 1.
    send(pool, 0, vec![]).await.unwrap();
    let mut closed = folder_row(3, &key(1), "node_modules");
    closed["closed"] = json!("skip_dir");
    let folders = [
        folder_row(1, "root", "work"),
        folder_row(2, &key(1), "papers"),
        closed,
    ];
    insert(pool, "home_folders", &folders).await;
    let mut gone = file_row(13, &key(1), "old.md", 3, "document", "gone");
    gone["present"] = json!(false);
    gone["gone_at"] = json!(T1);
    gone.as_object_mut().unwrap().remove("entry");
    let files = [
        file_row(11, &key(2), "a.md", 100, "document", "current"),
        file_row(12, &key(1), "main.rs", 20, "code", "drifted"),
        gone,
        file_row(14, "root", "x.zip", 4_000, "unrouted", "mapped"),
        file_row(15, "root", "y.zip", 50_000, "unrouted", "mapped"),
    ];
    insert(pool, "home_files", &files).await;
    insert_document(pool, &key(11), 3, 1).await;
    insert_code_file(pool, "main_rs", 4, 2).await;
    let edges = [
        reading("Zebra:1", 11, &format!("documents/{}", key(11))),
        reading("a-1", 12, "codebase_files/main_rs"),
    ];
    insert(pool, "home_reading_edges", &edges).await;
}

/// The rows of every summary, without the head row.
async fn stored(pool: &ArangoPool) -> Vec<Value> {
    let aql = "FOR d IN hades_nav_groups FILTER d._key != \"head\" \
               SORT d._key RETURN UNSET(d, \"_id\", \"_rev\")";
    rows(pool, aql, json!({})).await
}

/// The numbers of the summaries that have rows.
async fn numbers(pool: &ArangoPool) -> Vec<u64> {
    let mut numbers: Vec<u64> = stored(pool)
        .await
        .iter()
        .map(|row| row["revision"].as_u64().unwrap())
        .collect();
    numbers.sort_unstable();
    numbers.dedup();
    numbers
}

fn published(outcome: PassOutcome) -> (u64, PassStats) {
    match outcome {
        PassOutcome::Published { revision, stats } => (revision, stats),
        other => panic!("{other:?}"),
    }
}

/// The counts of the top, of the current summary.
async fn top(pool: &ArangoPool) -> Value {
    let current = head(pool).await.unwrap()["current"].as_u64().unwrap();
    let row = crud::get_document(pool, GROUPS, &format!("{current}_root")).await;
    row.unwrap()["counts"].clone()
}

#[tokio::test]
async fn a_map_of_three_levels_has_the_known_counts() {
    with_nav("nav_known", |pool| async move {
        insert_three_levels(&pool).await;
        let (revision, stats) = published(nav::remake(&pool).await.unwrap());
        assert_eq!(revision, 1);
        assert_eq!(
            PassStats {
                elapsed: Duration::ZERO,
                ..stats
            },
            PassStats {
                folders: 3,
                files: 5,
                readings: 2,
                unplaced: 0,
                rows_written: 3,
                elapsed: Duration::ZERO,
            }
        );

        // The closed folder has no row.
        assert_eq!(
            stored(&pool).await,
            [
                json!({"_key": format!("1_{}", key(1)), "revision": 1, "counts": {
                    "folders": 2, "files": 3, "bytes": 123, "closed": 1,
                    "state": {"mapped": 0, "current": 1, "drifted": 1, "gone": 1},
                    "route": {"code": 1, "document": 2, "unrouted": 0},
                    "documents": 1, "code_files": 1, "passages": 5, "symbols": 4, "figures": 1,
                }}),
                json!({"_key": format!("1_{}", key(2)), "revision": 1, "counts": {
                    "folders": 0, "files": 1, "bytes": 100, "closed": 0,
                    "state": {"mapped": 0, "current": 1, "drifted": 0, "gone": 0},
                    "route": {"code": 0, "document": 1, "unrouted": 0},
                    "documents": 1, "code_files": 0, "passages": 3, "symbols": 0, "figures": 1,
                }}),
                json!({"_key": "1_root", "revision": 1, "counts": {
                    "folders": 3, "files": 5, "bytes": 54_123, "closed": 1,
                    "state": {"mapped": 2, "current": 1, "drifted": 1, "gone": 1},
                    "route": {"code": 1, "document": 2, "unrouted": 2},
                    "documents": 1, "code_files": 1, "passages": 5, "symbols": 4, "figures": 1,
                }}),
            ]
        );

        let mut head = head(&pool).await.unwrap();
        for field in ["_id", "_rev", "marked_at", "computed_at"] {
            let value = head.as_object_mut().unwrap().remove(field);
            assert!(value.is_some_and(|v| !v.is_null()), "{field}");
        }
        assert_eq!(
            head,
            json!({
                "_key": "head", "mark": 1, "next": 2,
                "current": 1, "previous": null, "leftover": null, "pass": null, "refused": null,
                "made_mark": 1, "map_revision": 1,
                // The home folder's own row is among the folders here.
                "rows": {
                    "home_folders": 4, "home_files": 5, "home_reading_edges": 2,
                    "documents": 1, "codebase_files": 1, "chunks": 3, "codebase_chunks": 2,
                    "codebase_symbols": 4, "figures": 1,
                },
                "outside": {"documents": 0, "codebase_files": 0},
            })
        );
    })
    .await;
}

#[tokio::test]
async fn the_counts_match_a_direct_count() {
    with_nav("nav_direct", |pool| async move {
        // Folder n lies in folder n / 3, and the first two in the home folder.
        let mut ops: Vec<Value> = (1..=40)
            .map(|n| {
                let mut op = add_folder(n, &format!("f{n}"));
                if n > 2 {
                    op["parent"] = json!(key(n / 3));
                }
                op
            })
            .collect();
        ops.extend((0..300).map(|i| {
            json!({
                "op": "add", "key": key(1_000 + i), "parent": key(1 + i * 7 % 40),
                "name": format!("{i}.md"),
                "node": {
                    "kind": "file", "dev": "66306", "ino": (1_000 + i).to_string(),
                    "size": i * i + 1, "mtime": T1, "link": false,
                },
            })
        }));
        send(&pool, 0, ops).await.unwrap();
        let (number, stats) = published(nav::remake(&pool).await.unwrap());
        assert_eq!((stats.folders, stats.files), (40, 300));

        let aql = "FOR f IN home_folders \
             LET inside = (FOR v IN 1..100 OUTBOUND f home_contains_edges \
               FILTER IS_SAME_COLLECTION(\"home_files\", v) RETURN v.size) \
             RETURN [f._key, LENGTH(inside), SUM(inside)]";
        let direct = rows(&pool, aql, json!({})).await;
        let summary = stored(&pool).await;
        assert_eq!((direct.len(), summary.len()), (41, 41));
        for folder in direct {
            let of = format!("{number}_{}", folder[0].as_str().unwrap());
            let row = summary.iter().find(|row| row["_key"] == of).unwrap();
            assert_eq!(row["counts"]["files"], folder[1], "{of}");
            // The server sums numbers as doubles.
            assert_eq!(row["counts"]["bytes"].as_f64(), folder[2].as_f64(), "{of}");
        }
    })
    .await;
}

#[tokio::test]
async fn rows_outside_the_map_are_counted() {
    with_nav("nav_outside", |pool| async move {
        insert_three_levels(&pool).await;
        insert_document(&pool, "loose_1", 2, 0).await;
        insert_document(&pool, "loose_2", 2, 1).await;
        insert_code_file(&pool, "loose_rs", 1, 1).await;
        published(nav::remake(&pool).await.unwrap());
        let head = head(&pool).await.unwrap();
        assert_eq!(
            head["outside"],
            json!({"documents": 2, "codebase_files": 1})
        );
        // What they hold is in no count of the map.
        let top = top(&pool).await;
        assert_eq!(
            (&top["documents"], &top["passages"]),
            (&json!(1), &json!(5))
        );
    })
    .await;
}

#[tokio::test]
async fn a_reading_without_its_row_or_its_file_counts_nothing() {
    with_nav("nav_dangling", |pool| async move {
        insert_three_levels(&pool).await;
        insert_document(&pool, "orphan", 7, 0).await;
        // A passage without an owner, which no reading may pick up.
        insert(&pool, "chunks", &[json!({"_key": "lost", "text": "text"})]).await;
        let edges = [
            reading("gone_document", 13, "documents/not_there"),
            reading("gone_code_file", 13, "codebase_files/not_there"),
            reading("no_such_file", 99, "documents/orphan"),
        ];
        insert(&pool, "home_reading_edges", &edges).await;
        // A file in a folder that is not in the map.
        let lost = file_row(16, &key(98), "lost.md", 600_000, "document", "mapped");
        insert(&pool, "home_files", &[lost]).await;

        let (_, stats) = published(nav::remake(&pool).await.unwrap());
        assert_eq!(stats.unplaced, 4);
        assert_eq!(
            top(&pool).await,
            json!({
                "folders": 3, "files": 5, "bytes": 54_123, "closed": 1,
                "state": {"mapped": 2, "current": 1, "drifted": 1, "gone": 1},
                "route": {"code": 1, "document": 2, "unrouted": 2},
                "documents": 1, "code_files": 1, "passages": 5, "symbols": 4, "figures": 1,
            })
        );
        // No mapped file was read into `orphan`.
        let head = head(&pool).await.unwrap();
        assert_eq!(
            head["outside"],
            json!({"documents": 1, "codebase_files": 0})
        );
    })
    .await;
}

#[tokio::test]
async fn windows_meet_without_a_gap() {
    // One file more than a window holds. The keys are spread over the whole range,
    // and rows with other keys lie between them, in capitals too: the server can
    // order those one way and compare them another way.
    const FILES: u128 = nav::PASS_WINDOW as u128 + 1;
    with_nav("nav_windows", |pool| async move {
        send(&pool, 0, vec![]).await.unwrap();
        let spread = |n: u128| n.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835);
        let mut files: Vec<Value> = (1..=FILES)
            .map(|n| {
                json!({
                    "_key": format!("{:032x}", spread(n)), "parent": "root",
                    "name": format!("{n}.zip"), "size": 1, "route": "unrouted",
                    "state": "mapped", "present": true,
                })
            })
            .collect();
        let odd: Vec<Value> = ["0", "7F", "Zebra", "aB", "b-1", "e_", "f"]
            .map(|key| json!({"_key": key, "parent": "root", "size": 1}))
            .into();
        let count = odd.len() as u64;
        files.extend(odd);
        insert(&pool, "home_files", &files).await;

        let (_, stats) = published(nav::remake(&pool).await.unwrap());
        assert_eq!((stats.files, stats.unplaced), (FILES as u64, count));
        let top = top(&pool).await;
        assert_eq!(top["files"], json!(FILES as u64));
        assert_eq!(top["bytes"], json!(FILES as u64));
    })
    .await;
}

#[tokio::test]
async fn a_watched_collection_that_is_missing_counts_zero() {
    with_nav("nav_no_figures", |pool| async move {
        insert_three_levels(&pool).await;
        crud::drop_collection(&pool, "figures", false)
            .await
            .unwrap();
        published(nav::remake(&pool).await.unwrap());
        assert_eq!(head(&pool).await.unwrap()["rows"]["figures"], 0);
        let top = top(&pool).await;
        assert_eq!((&top["figures"], &top["passages"]), (&json!(0), &json!(5)));
    })
    .await;
}

#[tokio::test]
async fn only_two_summaries_are_kept() {
    with_nav("nav_two", |pool| async move {
        insert_three_levels(&pool).await;
        for number in 1..=3 {
            let (revision, _) = published(nav::remake(&pool).await.unwrap());
            assert_eq!(revision, number);
        }
        assert_eq!(numbers(&pool).await, [2, 3]);
        assert_eq!(stored(&pool).await.len(), 6);
        let head = head(&pool).await.expect("the head row was removed");
        assert_eq!(
            (&head["current"], &head["previous"]),
            (&json!(3), &json!(2))
        );
        assert_eq!(
            (&head["leftover"], &head["next"]),
            (&Value::Null, &json!(4))
        );
    })
    .await;
}

#[tokio::test]
async fn of_two_passes_one_is_busy() {
    with_nav("nav_busy", |pool| async move {
        insert_three_levels(&pool).await;
        let second = Arc::new(Mutex::new(None));
        let first = nav::remake_for_test(&pool, LEASE, |stage| {
            let (pool, second) = (pool.clone(), second.clone());
            async move {
                if stage == Stage::Counted {
                    let outcome = nav::remake(&pool).await.unwrap();
                    *second.lock().unwrap() = Some(outcome);
                }
                true
            }
        })
        .await
        .unwrap();
        assert_eq!(*second.lock().unwrap(), Some(PassOutcome::Busy));
        assert_eq!(published(first.unwrap()).0, 1);
        // The second one took no number and wrote nothing.
        assert_eq!(numbers(&pool).await, [1]);
        assert_eq!(head(&pool).await.unwrap()["next"], 2);
    })
    .await;
}

#[tokio::test]
async fn a_dead_pass_is_taken_over_and_its_rows_are_removed() {
    with_nav("nav_dead", |pool| async move {
        insert_three_levels(&pool).await;
        published(nav::remake(&pool).await.unwrap());
        let dead = nav::remake_for_test(&pool, Duration::from_secs(1), |stage| async move {
            stage != Stage::Written
        })
        .await
        .unwrap();
        assert_eq!(dead, None);
        let left = head(&pool).await.unwrap();
        assert_eq!(
            (&left["current"], &left["leftover"]),
            (&json!(1), &json!(2))
        );
        assert!(left["pass"]["id"].is_string(), "{left}");
        assert_eq!(numbers(&pool).await, [1, 2]);

        tokio::time::sleep(Duration::from_millis(1_500)).await;
        let (revision, _) = published(nav::remake(&pool).await.unwrap());
        assert_eq!(revision, 3);
        assert_eq!(numbers(&pool).await, [1, 3]);
        let head = head(&pool).await.unwrap();
        assert_eq!(
            (&head["current"], &head["previous"]),
            (&json!(3), &json!(1))
        );
    })
    .await;
}

#[tokio::test]
async fn a_pass_that_lost_its_lease_publishes_nothing() {
    with_nav("nav_lost", |pool| async move {
        insert_three_levels(&pool).await;
        published(nav::remake(&pool).await.unwrap());
        let outcome = nav::remake_for_test(&pool, LEASE, |stage| {
            let pool = pool.clone();
            async move {
                if stage == Stage::Written {
                    assert_eq!(numbers(&pool).await, [1, 2]);
                    let other = json!({"pass": {"id": "other", "until": 9_999_999_999_999_u64}});
                    crud::update_document(&pool, GROUPS, HEAD, &other)
                        .await
                        .unwrap();
                }
                true
            }
        })
        .await
        .unwrap();
        assert_eq!(outcome, Some(PassOutcome::Busy));
        let head = head(&pool).await.unwrap();
        assert_eq!(head["current"], 1);
        assert_eq!(head["pass"]["id"], "other", "the other lease was touched");
        assert_eq!(numbers(&pool).await, [1]);
    })
    .await;
}

#[tokio::test]
async fn a_map_that_changes_during_a_pass_is_not_published() {
    with_nav("nav_changed", |pool| async move {
        insert_three_levels(&pool).await;
        let outcome = nav::remake_for_test(&pool, LEASE, |stage| {
            let pool = pool.clone();
            async move {
                if stage == Stage::Counted {
                    send(&pool, 1, vec![add_folder(4, "new")]).await.unwrap();
                }
                true
            }
        })
        .await
        .unwrap();
        assert_eq!(outcome, Some(PassOutcome::MapChanged));
        let left = head(&pool).await.unwrap();
        assert!(left.get("current").is_none(), "{left}");
        assert_eq!(left["pass"], Value::Null);
        assert!(stored(&pool).await.is_empty());

        // The lease was given back, so the next pass does not wait for its end.
        published(nav::remake(&pool).await.unwrap());
        assert_eq!(top(&pool).await["folders"], 4);
    })
    .await;
}

#[tokio::test]
async fn a_restored_summary_with_later_rows_is_cleaned() {
    with_nav("nav_restored", |pool| async move {
        insert_three_levels(&pool).await;
        // The head row says that number 1 is next.
        let row = |key: &str, revision: u64| json!({"_key": key, "revision": revision});
        insert(&pool, GROUPS, &[row("1_old", 1), row("7_old", 7)]).await;
        insert(&pool, LINKS, &[row("1_old", 1)]).await;
        let (revision, _) = published(nav::remake(&pool).await.unwrap());
        assert_eq!(revision, 1);
        let keys: Vec<Value> = stored(&pool)
            .await
            .iter()
            .map(|row| row["_key"].clone())
            .collect();
        assert_eq!(
            keys,
            [
                json!(format!("1_{}", key(1))),
                json!(format!("1_{}", key(2))),
                json!("1_root"),
            ]
        );
        let links = rows(&pool, "FOR d IN hades_nav_links RETURN d", json!({})).await;
        assert!(links.is_empty(), "{links:?}");
    })
    .await;
}

#[tokio::test]
async fn a_pass_without_the_collections_is_an_error_and_makes_none() {
    with_nav("nav_pass_absent", |pool| async move {
        for name in [GROUPS, LINKS] {
            crud::drop_collection(&pool, name, false).await.unwrap();
        }
        let error = nav::remake(&pool).await.unwrap_err();
        assert!(
            matches!(
                error,
                ArangoError::Api {
                    error_num: 1203,
                    ..
                }
            ),
            "{error:?}"
        );
        let there = crud::list_collections(&pool, true).await.unwrap();
        assert!(!there.iter().any(|c| c.name.starts_with("hades_nav")));
    })
    .await;
}

#[tokio::test]
async fn an_error_gives_the_lease_back() {
    with_nav("nav_error", |pool| async move {
        insert_three_levels(&pool).await;
        // The lease is taken before the first row of this collection is touched.
        crud::drop_collection(&pool, LINKS, false).await.unwrap();
        let error = nav::remake(&pool).await.unwrap_err();
        assert!(error.to_string().contains(LINKS), "{error}");
        let head = head(&pool).await.unwrap();
        assert_eq!(head.get("pass"), Some(&Value::Null), "{head}");
        assert_eq!(head["next"], 1);
    })
    .await;
}

// ---------------------------------------------------------------------------
// The read of the map
// ---------------------------------------------------------------------------

/// Make a summary of what is stored now. Returns its number.
async fn summarize(pool: &ArangoPool) -> u64 {
    published(nav::remake(pool).await.unwrap()).0
}

async fn open(pool: &ArangoPool, params: Value) -> Result<Overview, HandlerError> {
    let params: OverviewParams = serde_json::from_value(params).unwrap();
    nav::overview(pool, params).await
}

/// The reply to a call that is not refused.
async fn seen(pool: &ArangoPool, params: Value) -> Value {
    open(pool, params).await.unwrap().reply
}

/// The code and the text of a call that is refused.
async fn refused(pool: &ArangoPool, params: Value) -> (&'static str, String) {
    let error = open(pool, params).await.unwrap_err();
    (handler_error_code(&error), error.to_string())
}

fn folder_id(n: u32) -> String {
    format!("home_folders/{}", key(n))
}

fn file_id(n: u32) -> String {
    format!("home_files/{}", key(n))
}

fn children(reply: &Value) -> &Vec<Value> {
    reply["children"].as_array().unwrap()
}

/// One field of each child, in the order of the page.
fn each(reply: &Value, field: &str) -> Vec<String> {
    children(reply)
        .iter()
        .map(|child| child[field].as_str().unwrap().to_owned())
        .collect()
}

/// Every page of a call, one after the other.
async fn pages(pool: &ArangoPool, mut params: Value) -> Vec<Value> {
    let mut pages = Vec::new();
    loop {
        let page = seen(pool, params.clone()).await;
        params["after"] = page["more"].clone();
        let last = page["more"].is_null();
        pages.push(page);
        if last {
            return pages;
        }
        assert!(pages.len() < 100, "the pages do not end");
    }
}

/// A mapped file of 7 bytes that was not read.
fn plain_file(n: u32, parent: &str, name: &str) -> Value {
    file_row(n, parent, name, 7, "unrouted", "mapped")
}

fn mapped_child(n: u32, name: &str, size: u64) -> Value {
    json!({
        "id": file_id(n), "kind": "file", "name": name, "state": "mapped",
        "route": "unrouted", "size": size, "mtime": T1,
    })
}

#[tokio::test]
async fn overview_gives_the_known_counts_at_each_of_three_levels() {
    with_nav("nav_levels", |pool| async move {
        insert_three_levels(&pool).await;
        summarize(&pool).await;
        let work = json!({
            "folders": 2, "files": 3, "bytes": 123, "closed": 1,
            "state": {"mapped": 0, "current": 1, "drifted": 1, "gone": 1},
            "route": {"code": 1, "document": 2, "unrouted": 0},
            "documents": 1, "code_files": 1, "passages": 5, "symbols": 4, "figures": 1,
        });
        let papers = json!({
            "folders": 0, "files": 1, "bytes": 100, "closed": 0,
            "state": {"mapped": 0, "current": 1, "drifted": 0, "gone": 0},
            "route": {"code": 0, "document": 1, "unrouted": 0},
            "documents": 1, "code_files": 0, "passages": 3, "symbols": 0, "figures": 1,
        });

        let top = open(&pool, json!({})).await.unwrap();
        assert!(!top.wants_pass);
        let mut top = top.reply;
        let made = top["summary"]["computed_at"].take();
        assert!(made.as_str().is_some_and(|t| t.ends_with('Z')), "{made}");
        let database = pool.database();
        assert_eq!(
            top,
            json!({
                "database": database,
                "grouping": "map",
                "summary": {"revision": 1, "computed_at": null, "stale": false},
                "group": {
                    "id": "top", "kind": "top", "name": database, "place": [],
                    "counts": {
                        "folders": 3, "files": 5, "bytes": 54_123, "closed": 1,
                        "state": {"mapped": 2, "current": 1, "drifted": 1, "gone": 1},
                        "route": {"code": 1, "document": 2, "unrouted": 2},
                        "documents": 1, "code_files": 1, "passages": 5, "symbols": 4,
                        "figures": 1,
                    },
                },
                "groups": {},
                // Each document and code file was read from a mapped file, so none
                // is beside the map.
                "children": [
                    {"id": folder_id(1), "kind": "folder", "name": "work", "counts": work},
                    mapped_child(14, "x.zip", 4_000),
                    mapped_child(15, "y.zip", 50_000),
                ],
                "children_total": 3,
                "order": "folders, then files, then collections, each by name",
                "more": null,
            })
        );
        for name in ["top", "home_folders/root"] {
            let again = seen(&pool, json!({"group": name})).await;
            assert_eq!(again["children"], top["children"], "{name}");
        }

        let reply = seen(&pool, json!({"group": folder_id(1)})).await;
        assert_eq!(
            reply["group"],
            json!({
                "id": folder_id(1), "kind": "folder", "name": "work", "place": ["top"],
                "counts": work,
            })
        );
        assert_eq!(reply["groups"], json!({"top": {"name": database}}));
        assert_eq!(
            reply["children"],
            json!([
                {"id": folder_id(3), "kind": "folder", "name": "node_modules", "closed": "skip_dir"},
                {"id": folder_id(2), "kind": "folder", "name": "papers", "counts": papers},
                {
                    "id": file_id(12), "kind": "file", "name": "main.rs", "state": "drifted",
                    "route": "code", "size": 20, "mtime": T1, "reading": "codebase_files/main_rs",
                    "counts": {"passages": 2, "symbols": 4, "figures": 0},
                },
                {
                    "id": file_id(13), "kind": "file", "name": "old.md", "state": "gone",
                    "route": "document", "size": 3, "mtime": T1,
                },
            ])
        );
        assert_eq!(reply["children_total"], 4);
        assert_eq!(reply["order"], "folders, then files, each by name");

        let reply = seen(&pool, json!({"group": folder_id(2)})).await;
        assert_eq!(reply["group"]["place"], json!(["top", folder_id(1)]));
        assert_eq!(reply["group"]["counts"], papers);
        assert_eq!(
            reply["groups"],
            json!({"top": {"name": database}, folder_id(1): {"name": "work"}})
        );
        assert_eq!(
            reply["children"],
            json!([{
                "id": file_id(11), "kind": "file", "name": "a.md", "state": "current",
                "route": "document", "size": 100, "mtime": T1,
                "reading": format!("documents/{}", key(11)),
                "counts": {"passages": 3, "symbols": 0, "figures": 1},
            }])
        );
        assert_eq!(reply["children_total"], 1);
    })
    .await;
}

#[tokio::test]
async fn a_folder_of_1200_files_pages_in_name_order_in_three_calls() {
    with_nav("nav_pages", |pool| async move {
        send(&pool, 0, vec![add_folder(1, "many")]).await.unwrap();
        // The keys run against the names, so an order by key would show.
        let files: Vec<Value> = (0..1_200)
            .map(|n| plain_file(9_000 - n, &key(1), &format!("{n:04}.zip")))
            .collect();
        insert(&pool, "home_files", &files).await;

        let pages = pages(&pool, json!({"group": folder_id(1), "limit": 500})).await;
        let sizes: Vec<usize> = pages.iter().map(|page| children(page).len()).collect();
        assert_eq!(sizes, [500, 500, 200]);
        let names: Vec<String> = pages.iter().flat_map(|page| each(page, "name")).collect();
        let expected: Vec<String> = (0..1_200).map(|n| format!("{n:04}.zip")).collect();
        assert_eq!(names, expected);
        assert!(pages.iter().all(|page| page["children_total"] == 1_200));
    })
    .await;
}

#[tokio::test]
async fn names_that_sort_as_equal_page_once_each() {
    with_nav("nav_equal", |pool| async move {
        send(&pool, 0, vec![add_folder(1, "odd")]).await.unwrap();
        let names = ["a", "a\u{1}", "a\u{2}", "A", "a b", "\u{e9}", "e\u{301}"];
        for (kind, collection) in [("folder", "home_folders"), ("file", "home_files")] {
            let rows: Vec<Value> = (100..)
                .zip(names)
                .map(|(n, name)| match kind {
                    "folder" => folder_row(n, &key(1), name),
                    _ => plain_file(n, &key(1), name),
                })
                .collect();
            insert(&pool, collection, &rows).await;
        }
        let pages = pages(&pool, json!({"group": folder_id(1), "limit": 1})).await;
        assert_eq!(pages.len(), 14);
        assert!(pages.iter().all(|page| children(page).len() == 1));
        let ids: Vec<String> = pages.iter().flat_map(|page| each(page, "id")).collect();
        for (part, id) in [
            (&ids[..7], folder_id as fn(u32) -> String),
            (&ids[7..], file_id),
        ] {
            let mut part = part.to_vec();
            part.sort_unstable();
            let expected: Vec<String> = (100..107).map(id).collect();
            assert_eq!(part, expected);
        }
    })
    .await;
}

#[tokio::test]
async fn a_name_that_is_too_long_neither_breaks_a_page_nor_repeats() {
    with_nav("nav_long_name", |pool| async move {
        send(&pool, 0, vec![add_folder(1, "damaged")])
            .await
            .unwrap();
        // Three names that differ only after the cut, one between them that is no
        // text, and texts elsewhere that nobody writes.
        let long = |end: &str| format!("{}{end}", "\u{1f5c2}".repeat(3_000));
        let mut rows = vec![
            plain_file(100, &key(1), &long("c")),
            plain_file(101, &key(1), &long("a")),
            plain_file(102, &key(1), &long("b")),
            plain_file(103, &key(1), "z"),
        ];
        rows[3]["name"] = Value::Null;
        for field in ["state", "route", "mtime"] {
            rows[3][field] = json!("x".repeat(10_000));
        }
        rows[3]["size"] = json!("x".repeat(10_000));
        insert(&pool, "home_files", &rows).await;
        let mut closed = folder_row(5, &key(1), "shut");
        closed["closed"] = json!("x".repeat(10_000));
        insert(&pool, "home_folders", &[closed]).await;

        let pages = pages(&pool, json!({"group": folder_id(1), "limit": 1})).await;
        let ids: Vec<String> = pages.iter().flat_map(|page| each(page, "id")).collect();
        // The three share one cut name, so their keys decide.
        assert_eq!(
            ids,
            [
                folder_id(5),
                file_id(103),
                file_id(100),
                file_id(101),
                file_id(102)
            ]
        );
        assert_eq!(children(&pages[0])[0]["closed"], "x".repeat(16));
        assert_eq!(
            children(&pages[1])[0],
            json!({
                "id": file_id(103), "kind": "file", "name": "", "state": "drifted",
                "route": "unrouted", "size": 0,
            })
        );
        assert_eq!(children(&pages[2])[0]["name"], "\u{1f5c2}".repeat(255));
    })
    .await;
}

#[tokio::test]
async fn a_page_goes_on_after_its_last_row_was_removed() {
    with_nav("nav_removed", |pool| async move {
        send(&pool, 0, vec![add_folder(1, "some")]).await.unwrap();
        let files: Vec<Value> = (0..6)
            .map(|n| plain_file(10 + n, &key(1), &format!("{n}.zip")))
            .collect();
        insert(&pool, "home_files", &files).await;
        let first = seen(&pool, json!({"group": folder_id(1), "limit": 3})).await;
        assert_eq!(each(&first, "name"), ["0.zip", "1.zip", "2.zip"]);
        crud::delete_document(&pool, "home_files", &key(12))
            .await
            .unwrap();
        let params = json!({"group": folder_id(1), "limit": 3, "after": first["more"]});
        let second = seen(&pool, params).await;
        assert_eq!(each(&second, "name"), ["3.zip", "4.zip", "5.zip"]);
        assert_eq!(second["more"], Value::Null);
        assert_eq!(second["children_total"], 5);
    })
    .await;
}

#[tokio::test]
async fn a_moved_folder_is_stale_until_the_next_pass() {
    with_nav("nav_moved", |pool| async move {
        let mut inner = add_folder(3, "inner");
        inner["parent"] = json!(key(1));
        let file = json!({
            "op": "add", "key": key(10), "parent": key(3), "name": "a.zip",
            "node": {
                "kind": "file", "dev": "66306", "ino": "10", "size": 5, "mtime": T1, "link": false,
            },
        });
        let ops = vec![add_folder(1, "from"), add_folder(2, "to"), inner, file];
        send(&pool, 0, ops).await.unwrap();
        summarize(&pool).await;
        let files = |reply: &Value| -> Vec<u64> {
            children(reply)
                .iter()
                .map(|child| child["counts"]["files"].as_u64().unwrap())
                .collect()
        };
        let before = open(&pool, json!({})).await.unwrap();
        assert_eq!(each(&before.reply, "name"), ["from", "to"]);
        assert_eq!(files(&before.reply), [1, 0]);
        assert_eq!(before.reply["summary"]["stale"], false);
        assert!(!before.wants_pass);

        let to = json!({"op": "move", "key": key(3), "parent": key(2), "name": "inner"});
        send(&pool, 1, vec![to]).await.unwrap();
        let moved = open(&pool, json!({})).await.unwrap();
        assert_eq!(moved.reply["summary"]["stale"], true);
        assert!(moved.wants_pass);
        assert_eq!(files(&moved.reply), [1, 0]);

        summarize(&pool).await;
        let after = open(&pool, json!({})).await.unwrap();
        assert_eq!(after.reply["summary"]["stale"], false);
        assert!(!after.wants_pass);
        let aql = "FOR f IN home_folders FILTER f.parent == \"root\" SORT f.name \
             RETURN LENGTH(FOR v IN 1..10 OUTBOUND f home_contains_edges \
               FILTER IS_SAME_COLLECTION(\"home_files\", v) RETURN 1)";
        let direct = rows(&pool, aql, json!({})).await;
        assert_eq!(json!(files(&after.reply)), json!(direct));
        assert_eq!(files(&after.reply), [0, 1]);
    })
    .await;
}

#[tokio::test]
async fn a_change_without_a_mark_reads_as_stale() {
    with_nav("nav_unmarked", |pool| async move {
        insert_three_levels(&pool).await;
        let chunk = json!({"_key": "late", "parent_key": key(11), "text": "text"});
        for (collection, row) in [
            ("home_files", plain_file(20, "root", "late.zip")),
            ("chunks", chunk),
        ] {
            summarize(&pool).await;
            let before = head(&pool).await.unwrap();
            assert_eq!(seen(&pool, json!({})).await["summary"]["stale"], false);
            insert(&pool, collection, &[row]).await;
            let after = open(&pool, json!({})).await.unwrap();
            assert_eq!(after.reply["summary"]["stale"], true, "{collection}");
            assert!(after.wants_pass, "{collection}");
            // The read itself wrote nothing.
            assert_eq!(head(&pool).await.unwrap(), before);
        }
    })
    .await;
}

#[tokio::test]
async fn with_no_summary_the_top_lists_folders_without_counts() {
    with_nav("nav_none", |pool| async move {
        insert_three_levels(&pool).await;
        let top = open(&pool, json!({})).await.unwrap();
        assert!(top.wants_pass);
        assert_eq!(top.reply["summary"], json!({"missing": true}));
        assert!(top.reply["group"].get("counts").is_none());
        // Nobody knows yet whether a mapped file was read into these rows.
        assert_eq!(
            top.reply["children"],
            json!([
                {"id": folder_id(1), "kind": "folder", "name": "work"},
                mapped_child(14, "x.zip", 4_000),
                mapped_child(15, "y.zip", 50_000),
                {"id": "codebase_files", "kind": "collection", "name": "codebase_files"},
                {"id": "documents", "kind": "collection", "name": "documents"},
            ])
        );
        assert_eq!(top.reply["children_total"], 5);
    })
    .await;
}

#[tokio::test]
async fn a_new_folder_has_no_counts_and_the_reply_says_stale() {
    with_nav("nav_new", |pool| async move {
        send(&pool, 0, vec![add_folder(1, "old")]).await.unwrap();
        summarize(&pool).await;
        send(&pool, 1, vec![add_folder(2, "young")]).await.unwrap();
        let top = seen(&pool, json!({})).await;
        assert_eq!(each(&top, "name"), ["old", "young"]);
        assert_eq!(children(&top)[0]["counts"]["files"], 0);
        assert!(children(&top)[1].get("counts").is_none(), "{top}");
        assert_eq!(top["summary"]["stale"], true);
        let young = seen(&pool, json!({"group": folder_id(2)})).await;
        assert!(young["group"].get("counts").is_none(), "{young}");
    })
    .await;
}

#[tokio::test]
async fn a_folder_that_is_gone_says_so() {
    with_nav("nav_gone", |pool| async move {
        send(&pool, 0, vec![]).await.unwrap();
        let mut gone = folder_row(1, "root", "was_here");
        gone["present"] = json!(false);
        insert(&pool, "home_folders", &[gone]).await;
        let top = seen(&pool, json!({})).await;
        assert_eq!(
            top["children"],
            json!([{
                "id": folder_id(1), "kind": "folder", "name": "was_here", "present": false,
            }])
        );
        let opened = seen(&pool, json!({"group": folder_id(1)})).await;
        assert_eq!(opened["group"]["present"], false);
    })
    .await;
}

#[tokio::test]
async fn state_keeps_files_and_the_folders_that_hold_them() {
    with_nav("nav_state", |pool| async move {
        insert_three_levels(&pool).await;
        insert(&pool, "home_folders", &[folder_row(4, "root", "empty")]).await;
        // A state that nobody writes is drifted, in the counts and here.
        let mut odd = plain_file(16, "root", "odd.zip");
        odd["state"] = json!("new");
        insert(&pool, "home_files", &[odd]).await;
        crud::create_collection(&pool, "notes_nodes", None)
            .await
            .unwrap();
        insert(&pool, "notes_nodes", &[json!({"name": "n"})]).await;
        summarize(&pool).await;

        for (group, states, names) in [
            // `current` is only in a folder two levels down.
            ("top".to_owned(), vec!["current"], vec!["work"]),
            ("top".to_owned(), vec!["mapped"], vec!["x.zip", "y.zip"]),
            ("top".to_owned(), vec!["drifted"], vec!["work", "odd.zip"]),
            (
                "top".to_owned(),
                vec!["mapped", "gone"],
                vec!["work", "x.zip", "y.zip"],
            ),
            (folder_id(1), vec!["gone"], vec!["old.md"]),
            (folder_id(1), vec!["current"], vec!["papers"]),
            (folder_id(2), vec!["gone"], vec![]),
        ] {
            let params = json!({"group": group, "state": states});
            let reply = seen(&pool, params.clone()).await;
            assert_eq!(each(&reply, "name"), names, "{params}");
            assert_eq!(reply["children_total"], names.len(), "{params}");
        }
        // The cursor works under the same filter.
        let params = json!({"state": ["mapped", "gone"], "limit": 1});
        let pages = pages(&pool, params).await;
        let names: Vec<String> = pages.iter().flat_map(|page| each(page, "name")).collect();
        assert_eq!(names, ["work", "x.zip", "y.zip"]);
        assert!(pages.iter().all(|page| page["children_total"] == 3));
    })
    .await;
}

#[tokio::test]
async fn state_without_a_summary_is_refused() {
    with_nav("nav_state_none", |pool| async move {
        insert_three_levels(&pool).await;
        let text = "state keeps folders by the stored summary, and this database has none yet";
        for group in ["top".to_owned(), folder_id(1)] {
            let params = json!({"group": group, "state": ["gone"]});
            assert_eq!(refused(&pool, params).await, ("CONFLICT", text.into()));
        }
    })
    .await;
}

#[tokio::test]
async fn a_closed_folder_shows_its_reason_and_no_counts() {
    with_nav("nav_closed", |pool| async move {
        insert_three_levels(&pool).await;
        summarize(&pool).await;
        let reply = seen(&pool, json!({"group": folder_id(1)})).await;
        let closed = json!({
            "id": folder_id(3), "kind": "folder", "name": "node_modules", "closed": "skip_dir",
        });
        assert_eq!(children(&reply)[0], closed);

        let opened = seen(&pool, json!({"group": folder_id(3)})).await;
        let mut group = closed;
        group["place"] = json!(["top", folder_id(1)]);
        assert_eq!(opened["group"], group);
        assert_eq!(opened["children"], json!([]));
        assert_eq!(opened["children_total"], 0);
        assert_eq!(opened["more"], Value::Null);
    })
    .await;
}

#[tokio::test]
async fn the_top_shows_collections_outside_the_map() {
    with_nav("nav_beside", |pool| async move {
        insert_three_levels(&pool).await;
        insert_document(&pool, "loose", 2, 1).await;
        for (name, kind) in [("notes_nodes", 2), ("notes_empty", 2), ("notes_edges", 3)] {
            crud::create_collection(&pool, name, Some(kind))
                .await
                .unwrap();
        }
        insert(&pool, "notes_nodes", &[json!({}), json!({})]).await;
        let edge = json!({"_from": "notes_nodes/a", "_to": "notes_nodes/b"});
        insert(&pool, "notes_edges", &[edge]).await;
        insert(&pool, "home_choices", &[json!({"node": "root"})]).await;
        summarize(&pool).await;

        let collection = |name: &str, rows: u64| {
            json!({"id": name, "kind": "collection", "name": name, "counts": {"rows": rows}})
        };
        let top = seen(&pool, json!({})).await;
        assert_eq!(
            children(&top)[3..],
            [collection("documents", 1), collection("notes_nodes", 2)]
        );
        assert_eq!(top["children_total"], 5);

        // The pages go on from the files into the collections, and between them.
        let pages = pages(&pool, json!({"limit": 1})).await;
        let names: Vec<String> = pages.iter().flat_map(|page| each(page, "name")).collect();
        assert_eq!(names, ["work", "x.zip", "y.zip", "documents", "notes_nodes"]);

        // Collections are at the top only.
        let work = seen(&pool, json!({"group": folder_id(1)})).await;
        assert!(!each(&work, "kind").contains(&"collection".to_owned()));
    })
    .await;
}

#[tokio::test]
async fn a_folder_that_does_not_reach_home_is_refused() {
    with_nav("nav_lost_folder", |pool| async move {
        send(&pool, 0, vec![]).await.unwrap();
        let mut folders = vec![
            // A ring of two, and a folder whose parent is not there.
            folder_row(1, &key(2), "a"),
            folder_row(2, &key(1), "b"),
            folder_row(3, &key(99), "c"),
        ];
        // A chain of 20 names of 255 bytes: over 4,096 bytes from the 18th on.
        for n in 0..20 {
            let parent = if n == 0 { "root".into() } else { key(99 + n) };
            folders.push(folder_row(100 + n, &parent, &"n".repeat(255)));
        }
        insert(&pool, "home_folders", &folders).await;

        // Folder 116 has 16 folders above it: 4,095 bytes of path.
        let deep = seen(&pool, json!({"group": folder_id(116)})).await;
        let mut place = vec!["top".to_owned()];
        place.extend((100..116).map(folder_id));
        assert_eq!(deep["group"]["place"], json!(place));

        for n in [1, 3, 117, 119] {
            let started = Instant::now();
            let id = folder_id(n);
            let text = format!(
                "invalid parameter 'group': the folders above {id} do not reach the home \
                 folder within 4096 bytes of path"
            );
            let answer = refused(&pool, json!({"group": id})).await;
            assert_eq!(answer, ("INVALID_PARAMS", text));
            let took = started.elapsed();
            assert!(took < Duration::from_secs(5), "{n}: {took:?}");
        }
    })
    .await;
}

#[tokio::test]
async fn what_is_not_in_the_map_is_refused() {
    with_nav("nav_unknown", |pool| async move {
        insert_three_levels(&pool).await;
        for id in [folder_id(77), file_id(77)] {
            let answer = refused(&pool, json!({"group": id})).await;
            assert_eq!(answer, ("NOT_FOUND", format!("node not found: {id}")));
        }
        let id = file_id(14);
        let text = format!(
            "invalid parameter 'group': {id} is mapped and was not read, so it holds nothing"
        );
        let answer = refused(&pool, json!({"group": id})).await;
        assert_eq!(answer, ("INVALID_PARAMS", text));
    })
    .await;
}

#[tokio::test]
async fn the_map_without_the_summary_collections_still_lists() {
    with_nav("nav_no_store", |pool| async move {
        insert_three_levels(&pool).await;
        for name in [LINKS, GROUPS] {
            crud::drop_collection(&pool, name, false).await.unwrap();
            let top = open(&pool, json!({})).await.unwrap();
            assert!(!top.wants_pass, "without {name}");
            assert_eq!(top.reply["summary"], json!({"missing": true}));
            assert_eq!(each(&top.reply, "name")[..3], ["work", "x.zip", "y.zip"]);
        }
        let work = seen(&pool, json!({"group": folder_id(1)})).await;
        assert_eq!(work["children_total"], 4);
        let (code, _) = refused(&pool, json!({"state": ["gone"]})).await;
        assert_eq!(code, "CONFLICT");
    })
    .await;
}

#[tokio::test]
async fn a_watched_collection_that_is_missing_reads_as_it_was_counted() {
    with_nav("nav_read_no_figures", |pool| async move {
        insert_three_levels(&pool).await;
        crud::drop_collection(&pool, "figures", false)
            .await
            .unwrap();
        summarize(&pool).await;
        let papers = seen(&pool, json!({"group": folder_id(2)})).await;
        assert_eq!(papers["summary"]["stale"], false);
        assert_eq!(
            children(&papers)[0]["counts"],
            json!({"passages": 3, "symbols": 0, "figures": 0})
        );
    })
    .await;
}

#[tokio::test]
async fn a_reading_without_its_document_is_not_shown() {
    with_nav("nav_read_dangling", |pool| async move {
        insert_three_levels(&pool).await;
        let edge = reading("lost", 14, "documents/not_there");
        insert(&pool, "home_reading_edges", &[edge]).await;
        let top = seen(&pool, json!({})).await;
        assert_eq!(children(&top)[1], mapped_child(14, "x.zip", 4_000));
    })
    .await;
}

#[tokio::test]
async fn a_map_with_too_many_folders_says_so() {
    with_nav("nav_too_many", |pool| async move {
        send(&pool, 0, vec![add_folder(1, "notes")]).await.unwrap();
        let refusal = json!({
            "refused": {"folders": 500_001, "mark": 1, "map_revision": 1},
        });
        crud::update_document(&pool, GROUPS, HEAD, &refusal)
            .await
            .unwrap();
        let top = open(&pool, json!({})).await.unwrap();
        assert!(!top.wants_pass);
        assert_eq!(
            top.reply["summary"],
            json!({
                "missing": true,
                "reason": "the map holds 500001 folders, and a summary is made of at most 500000",
            })
        );
        assert_eq!(each(&top.reply, "name"), ["notes"]);

        // After the next change of the map it may hold fewer.
        send(&pool, 1, vec![add_folder(2, "papers")]).await.unwrap();
        let top = open(&pool, json!({})).await.unwrap();
        assert!(top.wants_pass);
        assert_eq!(top.reply["summary"], json!({"missing": true}));
    })
    .await;
}

#[tokio::test]
async fn a_damaged_summary_still_lists_and_the_next_pass_mends_it() {
    with_nav("nav_damaged", |pool| async move {
        insert_three_levels(&pool).await;
        let number = summarize(&pool).await;
        // Each is twice what one response may hold.
        let long = "x".repeat(2 * 1024 * 1024);
        let row = format!("{number}_{}", key(1));
        for (key, damage) in [
            (row.as_str(), json!({"counts": {"files": long}})),
            (HEAD, json!({"rows": {"chunks": long}})),
            (HEAD, json!({"outside": {"documents": long}})),
            (HEAD, json!({"refused": {"mark": long}, "made_mark": long})),
        ] {
            crud::update_document(&pool, GROUPS, key, &damage)
                .await
                .unwrap();
        }
        let top = open(&pool, json!({})).await.unwrap();
        assert_eq!(top.reply["summary"]["stale"], true);
        assert!(top.wants_pass);
        // The number outside the map is not known, as before the first pass.
        assert_eq!(
            each(&top.reply, "name"),
            ["work", "x.zip", "y.zip", "documents"]
        );
        assert!(children(&top.reply)[0].get("counts").is_none());
        assert_eq!(top.reply["group"]["counts"]["files"], 5);
        let work = seen(&pool, json!({"group": folder_id(1)})).await;
        assert!(work["group"].get("counts").is_none());

        summarize(&pool).await;
        let top = open(&pool, json!({})).await.unwrap();
        assert_eq!(top.reply["summary"]["stale"], false);
        assert!(!top.wants_pass);
        assert_eq!(children(&top.reply)[0]["counts"]["files"], 3);
        assert_eq!(each(&top.reply, "name"), ["work", "x.zip", "y.zip"]);
    })
    .await;
}

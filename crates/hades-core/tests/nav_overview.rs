//! The summary of the home folder map against a real server, one fresh database
//! per test (g11, s55). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoError, ArangoPool, crud, keys};
use hades_core::dispatch::HandlerError;
use hades_core::home::{self, model::ApplyParams};
use hades_core::nav::{self, GROUPS, HEAD, LINKS, PassOutcome, PassStats, Stage};
use hades_core::schema_apply::{self, ApplyOptions};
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

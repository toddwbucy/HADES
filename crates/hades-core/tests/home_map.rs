//! The home folder map against a real server, one fresh database per test
//! (g13 step 1). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::collections::HashMap;
use std::future::Future;
use std::time::{Duration, Instant};

use hades_core::config::HadesConfig;
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoError, ArangoPool, crud, index, transaction};
use hades_core::dispatch::{DaemonCommand, HandlerError, dispatch};
use hades_core::graph::{self, RuntimeSchema};
use hades_core::home::{
    self,
    model::{ApplyParams, ListParams},
};
use hades_core::schema_apply::{self, ApplyOptions, SchemaFile};
use hades_core::service::{error_chain, handler_error_code};
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

fn home_schema() -> SchemaFile {
    schema_apply::parse(include_str!("../../../config/schemas/home.yaml"))
        .expect("home.yaml must parse")
}

/// A fresh database with `home.yaml` applied.
///
/// The shipped file is applied, not a list of collections written out here, so
/// a test cannot pass on a layout that no user's database has.
async fn with_home<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    with_temp_db(tag, Fixtures::Empty, |pool| async move {
        schema_apply::apply(&pool, &home_schema(), ApplyOptions::default())
            .await
            .expect("home.yaml must apply to an empty database");
        f(pool).await;
    })
    .await;
}

#[tokio::test]
async fn home_yaml_applies_to_an_empty_database() {
    with_home("home_applies", |pool| async move {
        let schema = RuntimeSchema::load(&pool).await.unwrap();
        assert_eq!(schema.meta.num_relations, 4);
        // No relation index means no training load scans the collection.
        assert_eq!(schema.relation_index("home_contains_edges"), None);
        assert_eq!(schema.relation_index("home_reading_edges"), None);

        for (collection, fields) in [
            ("home_folders", &["entry", "parent"][..]),
            (
                "home_files",
                &["entry", "parent", "content_hash", "state"][..],
            ),
        ] {
            let indexes = index::list_indexes(&pool, collection).await.unwrap();
            for field in fields {
                assert!(
                    indexes
                        .iter()
                        .any(|i| i.index_type == "persistent" && i.fields == [*field]),
                    "{collection} has no persistent index on {field}: {indexes:?}"
                );
            }
        }

        let config = HadesConfig::with_database(pool.database());
        let listed = dispatch(&pool, &config, DaemonCommand::DbGraphList {})
            .await
            .unwrap();
        let graph = listed["graphs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["name"] == "home_map")
            .unwrap_or_else(|| panic!("home_map is not listed: {listed}"));
        // Sorted, because the server chooses the order it reports them in.
        let mut relations: Vec<&str> = graph["edge_definitions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["collection"].as_str().unwrap())
            .collect();
        relations.sort_unstable();
        assert_eq!(
            relations,
            [
                "conversation_file_edges",
                "conversation_part_edges",
                "conversation_pull_edges",
                "home_contains_edges",
                "home_reading_edges",
            ]
        );

        // An empty map is not "in use", so a second apply needs no force.
        let again = schema_apply::apply(
            &pool,
            &home_schema(),
            ApplyOptions {
                dry_run: false,
                force: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(again.collections_created, 0);
    })
    .await;
}

// ---------------------------------------------------------------------------
// `home::apply`
// ---------------------------------------------------------------------------

const FOLDERS: &str = "home_folders";
const FILES: &str = "home_files";
const CONTAINS: &str = "home_contains_edges";
const NOTHING: &str = "Nothing was applied";
const T1: &str = "2026-12-24T10:11:12.123456789Z";
const T2: &str = "2026-12-24T11:00:00.000000000Z";

fn key(n: u32) -> String {
    format!("{n:032x}")
}

fn folder(ino: u32) -> Value {
    json!({"kind": "folder", "dev": "66306", "ino": ino.to_string(), "btime": T1, "repo": false})
}

fn closed_folder(ino: u32, reason: &str) -> Value {
    json!({
        "kind": "folder", "dev": "66306", "ino": ino.to_string(),
        "closed": reason, "repo": false,
    })
}

fn file(ino: u32, size: u64) -> Value {
    json!({
        "kind": "file", "dev": "66306", "ino": ino.to_string(), "btime": T1,
        "size": size, "mtime": T1, "link": false,
    })
}

fn add(n: u32, parent: &str, name: &str, node: Value) -> Value {
    json!({"op": "add", "key": key(n), "parent": parent, "name": name, "node": node})
}

fn move_to(n: u32, parent: &str, name: &str) -> Value {
    json!({"op": "move", "key": key(n), "parent": parent, "name": name})
}

fn change(n: u32, node: Value) -> Value {
    json!({"op": "change", "key": key(n), "node": node})
}

fn gone(n: u32) -> Value {
    json!({"op": "gone", "key": key(n)})
}

fn back(n: u32, node: Value) -> Value {
    json!({"op": "back", "key": key(n), "node": node})
}

async fn send(pool: &ArangoPool, revision: u64, ops: Vec<Value>) -> Result<Value, HandlerError> {
    let params = ApplyParams {
        revision,
        ops,
        caller: None,
        files: None,
    };
    home::apply(pool, params).await
}

/// Send a batch in which every op must change the map.
async fn applied(pool: &ArangoPool, revision: u64, ops: Vec<Value>) {
    let count = ops.len() as u64;
    let reply = send(pool, revision, ops).await.unwrap();
    assert_eq!(reply["revision"], json!(revision + 1), "{reply}");
    assert_eq!(reply["unchanged"], 0, "{reply}");
    let sum: u64 = reply["applied"]
        .as_object()
        .unwrap()
        .values()
        .map(|n| n.as_u64().unwrap())
        .sum();
    assert_eq!(sum, count, "{reply}");
}

/// Send a batch that must be refused, and check that nothing in the map moved.
async fn refusal(pool: &ArangoPool, revision: u64, ops: Vec<Value>) -> String {
    let before = dump(pool).await;
    let error = send(pool, revision, ops).await.unwrap_err();
    assert_eq!(dump(pool).await, before, "a refused batch left something");
    error.to_string()
}

fn op_refusal(i: usize, op: &str, reason: &str) -> String {
    format!("invalid parameter 'ops': op {i} ({op}): {reason}. {NOTHING}")
}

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

async fn all(pool: &ArangoPool, collection: &str) -> Vec<Value> {
    let aql = "FOR d IN @@c SORT d._key RETURN d";
    rows(pool, aql, json!({"@c": collection})).await
}

/// Every row and edge of the map, `_rev` included, so an equal dump means that
/// nothing was written.
async fn dump(pool: &ArangoPool) -> [Vec<Value>; 3] {
    [
        all(pool, FOLDERS).await,
        all(pool, FILES).await,
        all(pool, CONTAINS).await,
    ]
}

async fn find(pool: &ArangoPool, collection: &str, key: &str) -> Option<Value> {
    match crud::get_document(pool, collection, key).await {
        Ok(row) => Some(row),
        Err(error) if error.is_not_found() => None,
        Err(error) => panic!("{error}"),
    }
}

async fn row(pool: &ArangoPool, collection: &str, n: u32) -> Value {
    find(pool, collection, &key(n))
        .await
        .unwrap_or_else(|| panic!("{collection} holds no {n}"))
}

async fn revision(pool: &ArangoPool) -> u64 {
    let root = find(pool, FOLDERS, "root").await.unwrap();
    root["revision"].as_u64().unwrap()
}

async fn insert(pool: &ArangoPool, collection: &str, docs: &[Value]) {
    let result = crud::insert_documents(pool, collection, docs, false)
        .await
        .unwrap();
    assert_eq!(result.created, docs.len() as u64);
}

/// Store a file that something was read from, with its edge. No op of this step
/// makes such a row.
async fn insert_read_file(pool: &ArangoPool, n: u32, parent: &str, name: &str) {
    let doc = json!({
        "_key": key(n), "parent": parent, "name": name, "entry": format!("{parent}/{name}"),
        "dev": "66306", "ino": n.to_string(), "btime": T1, "first_seen": T1, "present": true,
        "size": 10, "mtime": T1, "ext": "md", "route": "document", "state": "current",
        "link": false,
    });
    insert(pool, FILES, &[doc]).await;
    insert(pool, CONTAINS, &[edge(FILES, n, parent)]).await;
}

fn edge(collection: &str, n: u32, parent: &str) -> Value {
    json!({
        "_key": key(n),
        "_from": format!("{FOLDERS}/{parent}"),
        "_to": format!("{collection}/{}", key(n)),
    })
}

/// The names of a row's fields, without the two that the server adds.
fn fields(row: &Value) -> Vec<&str> {
    let mut names: Vec<&str> = row
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .filter(|name| !["_id", "_rev"].contains(name))
        .collect();
    names.sort_unstable();
    names
}

#[tokio::test]
async fn the_first_batch_makes_the_root_and_revision_one() {
    with_home("home_first", |pool| async move {
        assert!(find(&pool, FOLDERS, "root").await.is_none());
        let reply = send(
            &pool,
            0,
            vec![
                add(1, "root", "notes", folder(1)),
                add(2, &key(1), "a.md", file(2, 5)),
            ],
        )
        .await
        .unwrap();
        assert_eq!(
            reply,
            json!({
                "revision": 1,
                "applied": {"add": 2, "move": 0, "change": 0, "gone": 0, "back": 0},
                "unchanged": 0,
            })
        );
        let root = find(&pool, FOLDERS, "root").await.unwrap();
        assert_eq!(root["revision"], 1);
        assert_eq!(root["name"], "");
        assert_eq!(root["present"], true);
        assert_eq!(root["applied_by"], "local");
        assert!(find(&pool, CONTAINS, "root").await.is_none());

        let stored = row(&pool, FILES, 2).await;
        assert_eq!(stored["parent"], json!(key(1)));
        assert_eq!(stored["entry"], json!(format!("{}/a.md", key(1))));
        assert_eq!(stored["ext"], "md");
        assert_eq!(stored["route"], "document");
        assert_eq!(stored["state"], "mapped");
        let stored = row(&pool, CONTAINS, 2).await;
        assert_eq!(stored["_from"], json!(format!("{FOLDERS}/{}", key(1))));
        assert_eq!(stored["_to"], json!(format!("{FILES}/{}", key(2))));
    })
    .await;
}

#[tokio::test]
async fn the_same_batch_twice_changes_nothing_the_second_time() {
    with_home("home_twice", |pool| async move {
        let ops = vec![
            add(1, "root", "notes", folder(1)),
            add(2, &key(1), "a.md", file(2, 5)),
            add(3, "root", "b.md", file(3, 6)),
        ];
        applied(&pool, 0, ops.clone()).await;
        let before = dump(&pool).await;
        let reply = send(&pool, 1, ops).await.unwrap();
        assert_eq!(reply["revision"], 1);
        assert_eq!(reply["unchanged"], 3);
        assert_eq!(dump(&pool).await, before);
    })
    .await;
}

#[tokio::test]
async fn a_stale_revision_is_refused_whole() {
    with_home("home_stale", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "a", folder(1))]).await;
        for given in [0, 2] {
            let before = dump(&pool).await;
            let error = send(&pool, given, vec![add(2, "root", "b", folder(2))])
                .await
                .unwrap_err();
            assert!(matches!(error, HandlerError::Conflict(_)), "{error:?}");
            assert_eq!(
                error.to_string(),
                format!(
                    "the map is at revision 1 and this batch was made against revision {given}. \
                     {NOTHING}"
                )
            );
            assert_eq!(dump(&pool).await, before);
        }
        assert!(find(&pool, FOLDERS, &key(2)).await.is_none());
    })
    .await;
}

#[tokio::test]
async fn one_bad_op_refuses_the_whole_batch() {
    with_home("home_bad_op", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "a", folder(1))]).await;
        let text = refusal(
            &pool,
            1,
            vec![
                add(2, "root", "good", file(2, 1)),
                add(3, "root", "a/b", file(3, 1)),
                add(4, "root", "also good", file(4, 1)),
            ],
        )
        .await;
        assert!(
            text.starts_with("invalid parameter 'ops': op 1 (add):"),
            "{text}"
        );
        assert!(text.ends_with(NOTHING), "{text}");
        assert!(find(&pool, FILES, &key(2)).await.is_none());
        assert_eq!(revision(&pool).await, 1);
    })
    .await;
}

#[tokio::test]
async fn names_of_any_spelling_are_stored_whole() {
    with_home("home_names", |pool| async move {
        let names = [
            "my notes.md",
            "R&D.txt",
            "na\u{ef}ve caf\u{e9}.pdf",
            "...",
            "a.b",
            "a_b",
            "2501.12345v2",
            "2501.12345",
        ];
        let mut ops = vec![add(1, "root", "papers", folder(1))];
        for (n, name) in (10..).zip(names) {
            ops.push(add(n, &key(1), name, file(n, 1)));
        }
        applied(&pool, 0, ops).await;
        assert_eq!(all(&pool, FILES).await.len(), names.len());
        for (n, name) in (10..).zip(names) {
            let stored = row(&pool, FILES, n).await;
            let entry = format!("{}/{name}", key(1));
            assert_eq!(stored["name"], json!(name));
            assert_eq!(stored["entry"], json!(entry));
            let found = rows(
                &pool,
                "FOR d IN @@c FILTER d.entry == @entry RETURN d._key",
                json!({"@c": FILES, "entry": entry}),
            )
            .await;
            assert_eq!(found, [json!(key(n))], "{name}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_second_row_at_one_place_is_refused() {
    with_home("home_place", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "d", folder(1)),
                add(2, &key(1), "x", file(2, 1)),
            ],
        )
        .await;
        let reason = format!("'x' is already in folder {} as {}", key(1), key(2));
        for node in [file(3, 1), folder(3)] {
            let text = refusal(&pool, 1, vec![add(3, &key(1), "x", node)]).await;
            assert_eq!(text, op_refusal(0, "add", &reason));
        }
        // Within one batch, and by a move.
        let text = refusal(
            &pool,
            1,
            vec![add(3, "root", "y", file(3, 1)), move_to(3, &key(1), "x")],
        )
        .await;
        assert_eq!(text, op_refusal(1, "move", &reason));
    })
    .await;
}

#[tokio::test]
async fn a_reused_key_at_another_place_is_refused() {
    with_home("home_key", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "d", folder(1)),
                add(2, "root", "x", file(2, 1)),
            ],
        )
        .await;
        let reason = format!("key {} is already in the map at another place", key(2));
        for op in [
            add(2, &key(1), "x", file(2, 1)),
            add(2, "root", "y", file(2, 1)),
            add(2, "root", "x", folder(2)),
        ] {
            let text = refusal(&pool, 1, vec![op]).await;
            assert_eq!(text, op_refusal(0, "add", &reason));
        }
    })
    .await;
}

#[tokio::test]
async fn a_gone_row_frees_its_place() {
    with_home("home_free", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "d", folder(1))]).await;
        insert_read_file(&pool, 2, &key(1), "x.md").await;
        applied(&pool, 1, vec![gone(2)]).await;
        let stored = row(&pool, FILES, 2).await;
        assert_eq!(stored["present"], false);
        assert!(stored.get("entry").is_none(), "{stored}");
        assert_eq!(stored["parent"], json!(key(1)));
        assert_eq!(stored["name"], "x.md");

        applied(&pool, 2, vec![add(3, &key(1), "x.md", folder(3))]).await;
        let text = refusal(&pool, 3, vec![back(2, file(2, 10))]).await;
        let reason = format!("'x.md' is already in folder {} as {}", key(1), key(3));
        assert_eq!(text, op_refusal(0, "back", &reason));
    })
    .await;
}

#[tokio::test]
async fn an_add_under_a_closed_folder_is_refused() {
    with_home("home_closed", |pool| async move {
        applied(
            &pool,
            0,
            vec![add(1, "root", ".cache", closed_folder(1, "hidden"))],
        )
        .await;
        // Closed, not in the map, no key at all, and a file.
        applied(&pool, 1, vec![add(2, "root", "f", file(2, 1))]).await;
        for parent in [key(1), key(9), "nowhere".to_string(), key(2)] {
            let text = refusal(&pool, 2, vec![add(3, &parent, "x", file(3, 1))]).await;
            let reason = format!("parent {parent} is not an open folder in the map");
            assert_eq!(text, op_refusal(0, "add", &reason));
        }
    })
    .await;
}

#[tokio::test]
async fn a_file_move_keeps_its_key_and_changes_parent_name_entry_and_edge() {
    with_home("home_file_move", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "d", folder(1)),
                add(2, "root", "x.txt", file(2, 1)),
            ],
        )
        .await;
        let mut expected = row(&pool, FILES, 2).await;
        applied(&pool, 1, vec![move_to(2, &key(1), "main.rs")]).await;
        let stored = row(&pool, FILES, 2).await;
        for (field, value) in [
            ("parent", json!(key(1))),
            ("name", json!("main.rs")),
            ("entry", json!(format!("{}/main.rs", key(1)))),
            // Both are made from the name, so they follow it.
            ("ext", json!("rs")),
            ("route", json!("code")),
            ("_rev", stored["_rev"].clone()),
        ] {
            expected[field] = value;
        }
        assert_eq!(stored, expected);
        let stored = row(&pool, CONTAINS, 2).await;
        assert_eq!(stored["_from"], json!(format!("{FOLDERS}/{}", key(1))));
        assert_eq!(stored["_to"], json!(format!("{FILES}/{}", key(2))));

        // Its old place is free, and the same move again does nothing.
        let reply = send(&pool, 2, vec![move_to(2, &key(1), "main.rs")])
            .await
            .unwrap();
        assert_eq!(reply["unchanged"], 1);
        assert_eq!(reply["revision"], 2);
        applied(&pool, 2, vec![add(3, "root", "x.txt", file(3, 1))]).await;
    })
    .await;
}

/// The folders of [`folder_move_tree`].
const A: u32 = 1;
const B: u32 = 2;
const AB: u32 = 3;
const A_B: u32 = 4;
const ETE: u32 = 5;
const Z: u32 = 6;

/// A folder `a` with folders and files in it, siblings whose names start like
/// its name, and a folder `z` for it to move to.
fn folder_move_tree() -> Vec<Value> {
    vec![
        add(A, "root", "a", folder(A)),
        add(B, &key(A), "b", folder(B)),
        add(AB, "root", "ab", folder(AB)),
        add(A_B, "root", "a b", folder(A_B)),
        add(ETE, &key(A), "\u{e9}t\u{e9}", folder(ETE)),
        add(Z, "root", "z", folder(Z)),
        add(10, &key(B), "c.txt", file(10, 1)),
        add(11, &key(A), "d.txt", file(11, 1)),
        add(12, &key(AB), "e.txt", file(12, 1)),
        add(13, &key(A_B), "f.txt", file(13, 1)),
        add(14, &key(ETE), "g.txt", file(14, 1)),
    ]
}

#[tokio::test]
async fn a_folder_move_writes_one_row_and_one_edge() {
    with_home("home_folder_move", |pool| async move {
        let (a, z) = (A, Z);
        applied(&pool, 0, folder_move_tree()).await;
        // The root row holds the revision, so it is written by every batch.
        let others = |[folders, files, edges]: [Vec<Value>; 3]| {
            let moved = |row: &Value| row["_key"] == json!(key(a));
            let folders: Vec<Value> = folders
                .into_iter()
                .filter(|row| !moved(row) && row["_key"] != "root")
                .collect();
            let edges: Vec<Value> = edges.into_iter().filter(|row| !moved(row)).collect();
            [folders, files, edges]
        };
        let before = others(dump(&pool).await);
        assert_eq!(before.each_ref().map(Vec::len), [5, 5, 10]);

        applied(&pool, 1, vec![move_to(a, &key(z), "a2")]).await;
        let stored = row(&pool, FOLDERS, a).await;
        assert_eq!(stored["parent"], json!(key(z)));
        assert_eq!(stored["name"], "a2");
        assert_eq!(stored["entry"], json!(format!("{}/a2", key(z))));
        let stored = row(&pool, CONTAINS, a).await;
        assert_eq!(stored["_from"], json!(format!("{FOLDERS}/{}", key(z))));
        assert_eq!(stored["_to"], json!(format!("{FOLDERS}/{}", key(a))));
        assert_eq!(others(dump(&pool).await), before);
    })
    .await;
}

#[tokio::test]
async fn a_folder_cannot_move_into_itself() {
    with_home("home_ring", |pool| async move {
        // a/b/c, and x and y beside it.
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "a", folder(1)),
                add(2, &key(1), "b", folder(2)),
                add(3, &key(2), "c", folder(3)),
                add(4, "root", "x", folder(4)),
                add(5, "root", "y", folder(5)),
            ],
        )
        .await;
        let reason = "a folder cannot move into itself";
        for parent in [1, 3] {
            let text = refusal(&pool, 1, vec![move_to(1, &key(parent), "a")]).await;
            assert_eq!(text, op_refusal(0, "move", reason));
        }
        let text = refusal(
            &pool,
            1,
            vec![move_to(4, &key(5), "x"), move_to(5, &key(4), "y")],
        )
        .await;
        assert_eq!(text, op_refusal(1, "move", reason));
        // Through a folder that the same batch adds below the moved one.
        let text = refusal(
            &pool,
            1,
            vec![add(6, &key(3), "d", folder(6)), move_to(1, &key(6), "a")],
        )
        .await;
        assert_eq!(text, op_refusal(1, "move", reason));
        // The way up is long and does not meet the folder: this one is fine.
        applied(&pool, 1, vec![move_to(4, &key(3), "x")]).await;
    })
    .await;
}

/// Store folders `numbers` by hand, the first in folder `parent` and each other
/// one in the one before. No batch can make a chain past the bound.
async fn insert_chain(pool: &ArangoPool, numbers: std::ops::RangeInclusive<u32>, parent: &str) {
    let first = *numbers.start();
    let above = |n: u32| {
        if n == first {
            parent.to_string()
        } else {
            key(n - 1)
        }
    };
    let docs: Vec<Value> = numbers
        .clone()
        .map(|n| {
            let parent = above(n);
            json!({
                "_key": key(n), "parent": parent, "name": "d", "entry": format!("{parent}/d"),
                "dev": "66306", "ino": n.to_string(), "first_seen": T1, "present": true,
                "repo": false,
            })
        })
        .collect();
    insert(pool, FOLDERS, &docs).await;
    let docs: Vec<Value> = numbers.map(|n| edge(FOLDERS, n, &above(n))).collect();
    insert(pool, CONTAINS, &docs).await;
}

/// A folder is a parent only within 4,096 folders of the home folder (g13 step 1).
#[tokio::test]
async fn nothing_is_put_below_a_chain_past_the_bound() {
    with_home("home_too_deep", |pool| async move {
        // An empty first batch makes the home folder's row.
        applied(&pool, 0, vec![]).await;
        insert_chain(&pool, 1..=4_096, "root").await;
        // Folder 4,096 is the deepest parent there is, for each op that places
        // a row. The file 9,002 is gone, and its last place is below folder 9,000.
        applied(
            &pool,
            1,
            vec![
                add(9_000, &key(4_096), "deep", folder(1)),
                add(9_001, "root", "a.md", file(2, 1)),
            ],
        )
        .await;
        insert_read_file(&pool, 9_002, &key(9_000), "b.md").await;
        applied(
            &pool,
            2,
            vec![gone(9_002), move_to(9_001, &key(4_096), "a.md")],
        )
        .await;

        let reason = format!(
            "parent {} does not reach the home folder within 4096 folders",
            key(9_000)
        );
        for (kind, op) in [
            ("add", add(9_003, &key(9_000), "x", folder(3))),
            ("add", add(9_003, &key(9_000), "x", file(3, 1))),
            ("move", move_to(9_001, &key(9_000), "x")),
            ("back", back(9_002, file(9_002, 10))),
        ] {
            // A good op before it is not applied either.
            let ops = vec![add(9_004, "root", "good.md", file(4, 1)), op];
            let text = refusal(&pool, 3, ops).await;
            assert_eq!(text, op_refusal(1, kind, &reason));
        }
        assert_eq!(revision(&pool).await, 3);
    })
    .await;
}

/// The moved folder can lie farther above its new parent than the walk goes. The
/// walk then has not shown that there is no ring, and the move is refused.
#[tokio::test]
async fn a_ring_cannot_hide_behind_a_chain_past_the_bound() {
    with_home("home_deep_ring", |pool| async move {
        applied(&pool, 0, vec![]).await;
        insert_chain(&pool, 1..=4_200, "root").await;
        let text = refusal(&pool, 1, vec![move_to(1, &key(4_200), "d")]).await;
        let reason = format!(
            "parent {} does not reach the home folder within 4096 folders",
            key(4_200)
        );
        assert_eq!(text, op_refusal(0, "move", &reason));
        // Folder 200 is 4,000 folders above it, and is met.
        let text = refusal(&pool, 1, vec![move_to(200, &key(4_200), "d")]).await;
        let reason = "a folder cannot move into itself";
        assert_eq!(text, op_refusal(0, "move", reason));
        assert_eq!(revision(&pool).await, 1);
    })
    .await;
}

/// A folder on the way up from one op's parent can be the subject of another op.
#[tokio::test]
async fn a_batch_may_name_a_folder_on_the_way_up() {
    with_home("home_on_the_way", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "a", folder(1)),
                add(2, &key(1), "b", folder(2)),
                add(3, &key(2), "c", folder(3)),
                add(4, &key(3), "d", folder(4)),
            ],
        )
        .await;
        // Another inode number, so that the change of folder 2 is one.
        let ops = vec![change(2, folder(20)), add(10, &key(4), "f1", file(10, 1))];
        applied(&pool, 1, ops).await;
        let ops = vec![add(11, &key(4), "f2", file(11, 1)), change(2, folder(21))];
        applied(&pool, 2, ops).await;
        let ops = vec![add(12, &key(4), "f3", file(12, 1)), move_to(2, "root", "b")];
        applied(&pool, 3, ops).await;
        for (n, path) in [(10, "b/c/d/f1"), (11, "b/c/d/f2"), (12, "b/c/d/f3")] {
            let reply = listed(&pool, json!({"path": path})).await;
            assert_eq!(column(&reply, "_key"), [key(n)]);
        }
        // Folder 4 is below folder 2, also with folder 3 named in between.
        let ops = vec![change(3, folder(30)), move_to(2, &key(4), "b")];
        let text = refusal(&pool, 4, ops).await;
        let reason = "a folder cannot move into itself";
        assert_eq!(text, op_refusal(1, "move", reason));
    })
    .await;
}

/// Two names that are equal by Unicode's rules and differ in their bytes are two
/// names on Linux. The map keeps them apart whether or not the server's `==`
/// does, and the test prints which it is.
#[tokio::test]
async fn two_spellings_of_one_accented_name_are_two_rows() {
    with_home("home_spellings", |pool| async move {
        // One letter, and the plain letter with a combining accent after it.
        let (one, two) = ("caf\u{e9}.md", "cafe\u{301}.md");
        applied(&pool, 0, vec![add(1, "root", one, file(1, 1))]).await;
        // In a batch of its own, so the place is looked up in the database.
        applied(&pool, 1, vec![add(2, "root", two, file(2, 1))]).await;

        let aql = "FOR d IN @@c FILTER d.entry == @entry SORT d._key RETURN d._key";
        let bind = json!({"@c": FILES, "entry": format!("root/{one}")});
        let equal = rows(&pool, aql, bind).await;
        println!(
            "home map: == on entry returned {} for one of two names that are equal by \
             Unicode's rules",
            if equal.len() == 1 {
                "one row"
            } else {
                "both rows"
            }
        );
        assert!(equal.contains(&json!(key(1))), "{equal:?}");

        // Each is found by its own bytes, and holds its own place.
        for (name, holder) in [(one, 1), (two, 2)] {
            let reply = listed(&pool, json!({"path": name})).await;
            assert_eq!(column(&reply, "_key"), [key(holder)]);
            assert_eq!(column(&reply, "path"), [name]);
            let text = refusal(&pool, 2, vec![add(3, "root", name, file(3, 1))]).await;
            let reason = format!("'{name}' is already in folder root as {}", key(holder));
            assert_eq!(text, op_refusal(0, "add", &reason));
        }
        let reply = listed(&pool, json!({"folder": "root"})).await;
        assert_eq!(column(&reply, "_key"), [key(1), key(2)]);

        // When one goes, the other stays, and only the place of the first is free.
        applied(&pool, 2, vec![gone(1)]).await;
        not_found(
            try_list(&pool, json!({"path": one})).await,
            &format!("home map row at path '{one}'"),
        );
        let reply = listed(&pool, json!({"path": two})).await;
        assert_eq!(column(&reply, "_key"), [key(2)]);
        applied(&pool, 3, vec![add(4, "root", one, file(4, 1))]).await;
        let reply = listed(&pool, json!({"path": one})).await;
        assert_eq!(column(&reply, "_key"), [key(4)]);
    })
    .await;
}

/// More spellings of one name than any limit in the query lets through. If the
/// server's index takes them for equal, each is still found by its own path.
#[tokio::test]
async fn each_of_32_spellings_of_one_name_is_found_by_its_path() {
    with_home("home_32_spellings", |pool| async move {
        // Five letters, each as one character or as two.
        let name = |n: u32| -> String {
            let letter = |bit: u32| {
                if (n >> bit) & 1 == 0 {
                    "\u{e9}"
                } else {
                    "e\u{301}"
                }
            };
            (0..5).map(letter).collect()
        };
        let mut ops = Vec::new();
        for n in 0..32 {
            ops.push(add(100 + n, "root", &name(n), folder(100 + n)));
            ops.push(add(200 + n, &key(100 + n), &name(n), file(200 + n, 1)));
        }
        applied(&pool, 0, ops).await;
        for n in 0..32 {
            let path = format!("{}/{}", name(n), name(n));
            let reply = listed(&pool, json!({"path": path})).await;
            assert_eq!(column(&reply, "_key"), [key(200 + n)]);
            assert_eq!(column(&reply, "path"), [path]);
        }
    })
    .await;
}

/// How many files the big folder below holds.
///
/// One transaction holds 32 MiB (`db/transaction.rs`). One of these rows is 784
/// bytes of JSON, because `entry` holds the 200-byte name a second time, so
/// 100,000 rows are 78.4 MB (75 MiB), more than twice the budget, before the
/// 15.2 MB of their edges. A move that wrote every row below would fail here.
const ROWS_BELOW: u32 = 100_000;
const ROWS_IN_ONE_INSERT: u32 = 5_000;

fn big_file(n: u32, parent: &str) -> Value {
    let name = format!("{n:0>196}.txt");
    json!({
        "_key": key(n), "parent": parent, "name": name, "entry": format!("{parent}/{name}"),
        "dev": "66306", "ino": n.to_string(), "btime": T1, "first_seen": T1, "present": true,
        "size": 10, "mtime": T1, "ext": "txt", "route": "document", "state": "mapped",
        "link": false,
    })
}

/// `_key` and `_rev` of every file row and every edge directly below a folder.
async fn revs_below(pool: &ArangoPool, folder: &str) -> [HashMap<String, String>; 2] {
    let mut found = Vec::new();
    for (aql, bind) in [
        (
            "FOR d IN @@c FILTER d.parent == @in RETURN [d._key, d._rev]",
            json!({"@c": FILES, "in": folder}),
        ),
        (
            "FOR d IN @@c FILTER d._from == @in RETURN [d._key, d._rev]",
            json!({"@c": CONTAINS, "in": format!("{FOLDERS}/{folder}")}),
        ),
    ] {
        let revs: HashMap<String, String> = rows(pool, aql, bind)
            .await
            .into_iter()
            .map(|pair| serde_json::from_value::<(String, String)>(pair).unwrap())
            .collect();
        found.push(revs);
    }
    found.try_into().unwrap()
}

#[tokio::test]
async fn a_folder_move_with_more_below_than_one_transaction_holds() {
    with_home("home_big_move", |pool| async move {
        let (big, to) = (1, 2);
        applied(
            &pool,
            0,
            vec![
                add(big, "root", "big", folder(big)),
                add(to, "root", "to", folder(to)),
            ],
        )
        .await;
        // Made one chunk at a time, so the test never holds them all.
        let first = 1_000;
        for start in (first..first + ROWS_BELOW).step_by(ROWS_IN_ONE_INSERT as usize) {
            let numbers = start..start + ROWS_IN_ONE_INSERT;
            let docs: Vec<Value> = numbers.clone().map(|n| big_file(n, &key(big))).collect();
            insert(&pool, FILES, &docs).await;
            let docs: Vec<Value> = numbers.map(|n| edge(FILES, n, &key(big))).collect();
            insert(&pool, CONTAINS, &docs).await;
        }
        let before = revs_below(&pool, &key(big)).await;
        assert_eq!(
            before.each_ref().map(HashMap::len),
            [ROWS_BELOW as usize; 2]
        );

        applied(&pool, 1, vec![move_to(big, &key(to), "moved")]).await;
        let stored = row(&pool, FOLDERS, big).await;
        assert_eq!(stored["parent"], json!(key(to)));
        assert_eq!(stored["name"], "moved");
        assert_eq!(stored["entry"], json!(format!("{}/moved", key(to))));
        let stored = row(&pool, CONTAINS, big).await;
        assert_eq!(stored["_from"], json!(format!("{FOLDERS}/{}", key(to))));
        // Not `assert_eq!`: a failure would print every row.
        assert!(
            revs_below(&pool, &key(big)).await == before,
            "a row below the moved folder was written"
        );
        assert_eq!(revision(&pool).await, 2);
        measure_below(&pool, &key(big)).await;
    })
    .await;
}

/// Read a page of the walk below a folder of [`ROWS_BELOW`] rows under falling
/// server memory limits, and print the smallest that was enough. The limit that
/// `home::list` sets, 256 MiB, has to be enough.
async fn measure_below(pool: &ArangoPool, folder: &str) {
    let mut smallest = None;
    let mut refusal = "none was refused".to_string();
    for mib in [256_u64, 128, 64, 32, 16, 8] {
        let params = json!({"folder": folder, "below": true, "limit": 2000, "paths": false});
        let params: ListParams = serde_json::from_value(params).unwrap();
        match home::list_with_below_limit_for_test(pool, params, mib * 1024 * 1024).await {
            Ok(reply) => {
                assert!(!reply["rows"].as_array().unwrap().is_empty());
                smallest = Some(mib);
            }
            Err(error) => {
                assert_eq!(handler_error_code(&error), "QUERY_FAILED", "{error:?}");
                let HandlerError::Query { source, .. } = &error else {
                    panic!("{error:?}");
                };
                assert!(matches!(source, ArangoError::Api { .. }), "{source:?}");
                refusal = format!("{mib} MiB: {source}");
                break;
            }
        }
    }
    let smallest = smallest.unwrap_or_else(|| panic!("256 MiB is not enough: {refusal}"));
    println!(
        "home map below walk over {ROWS_BELOW} rows: smallest server memory limit that passed: \
         {smallest} MiB ({refusal})"
    );
}

/// Each of the `stored` rows lies in the folder that its `parent` names by
/// exactly one containing edge, and a `removed` row has neither row nor edge.
async fn field_and_edge_agree(pool: &ArangoPool, stored: &[u32], removed: &[u32]) {
    for n in stored.iter().chain(removed) {
        let mut parents = Vec::new();
        let mut starts = Vec::new();
        for collection in [FOLDERS, FILES] {
            if let Some(row) = find(pool, collection, &key(*n)).await {
                let parent = row["parent"].as_str().unwrap();
                parents.push(json!(format!("{FOLDERS}/{parent}")));
            }
            let aql = "FOR e IN @@c FILTER e._to == @to RETURN e._from";
            let to = format!("{collection}/{}", key(*n));
            starts.extend(rows(pool, aql, json!({"@c": CONTAINS, "to": to})).await);
        }
        assert_eq!(parents.len(), usize::from(stored.contains(n)), "row {n}");
        assert_eq!(starts, parents, "row {n}");
    }
}

#[tokio::test]
async fn the_parent_field_and_the_containing_edge_agree_after_each_op() {
    with_home("home_agree", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "a", folder(1)),
                add(2, "root", "b", folder(2)),
                add(3, &key(1), "sub", folder(3)),
                add(4, &key(1), "x.md", file(4, 1)),
            ],
        )
        .await;
        field_and_edge_agree(&pool, &[1, 2, 3, 4], &[]).await;

        applied(
            &pool,
            1,
            vec![
                move_to(3, &key(2), "sub"),
                move_to(4, &key(3), "y.md"),
                // A new name in the folder it is in.
                move_to(1, "root", "a2"),
            ],
        )
        .await;
        for (collection, n, parent) in [(FOLDERS, 3, 2), (FILES, 4, 3)] {
            assert_eq!(row(&pool, collection, n).await["parent"], key(parent));
        }
        field_and_edge_agree(&pool, &[1, 2, 3, 4], &[]).await;

        applied(
            &pool,
            2,
            vec![
                change(1, closed_folder(1, "ignored")),
                change(4, file(4, 2)),
            ],
        )
        .await;
        field_and_edge_agree(&pool, &[1, 4], &[]).await;

        // A read file and its folder are kept, and a mapped file is not.
        insert_read_file(&pool, 5, &key(3), "read.md").await;
        applied(&pool, 3, vec![gone(4), gone(5), gone(3)]).await;
        assert_eq!(row(&pool, FILES, 5).await["present"], false);
        assert_eq!(row(&pool, FOLDERS, 3).await["present"], false);
        field_and_edge_agree(&pool, &[3, 5], &[4]).await;

        applied(&pool, 4, vec![back(3, folder(3)), back(5, file(5, 10))]).await;
        assert_eq!(row(&pool, FILES, 5).await["present"], true);
        field_and_edge_agree(&pool, &[3, 5], &[]).await;

        // An empty folder that nothing was read from is removed.
        applied(&pool, 5, vec![gone(1)]).await;
        field_and_edge_agree(&pool, &[2], &[1]).await;
    })
    .await;
}

#[tokio::test]
async fn gone_removes_a_mapped_file_and_keeps_a_read_one() {
    with_home("home_gone", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "d", folder(1)),
                add(2, &key(1), "mapped.md", file(2, 1)),
            ],
        )
        .await;
        insert_read_file(&pool, 3, &key(1), "read.md").await;
        applied(&pool, 1, vec![gone(2), gone(3)]).await;
        assert!(find(&pool, FILES, &key(2)).await.is_none());
        assert!(find(&pool, CONTAINS, &key(2)).await.is_none());
        let stored = row(&pool, FILES, 3).await;
        assert_eq!(stored["present"], false);
        assert_eq!(stored["state"], "gone");
        assert!(stored["gone_at"].is_string());
        assert!(stored.get("entry").is_none(), "{stored}");
        row(&pool, CONTAINS, 3).await;

        // Gone again, and a key the map never held: nothing to do.
        let reply = send(&pool, 2, vec![gone(2), gone(3), gone(9)])
            .await
            .unwrap();
        assert_eq!(reply["unchanged"], 3);
        assert_eq!(reply["revision"], 2);

        applied(&pool, 2, vec![back(3, file(3, 10))]).await;
        let stored = row(&pool, FILES, 3).await;
        assert_eq!(stored["present"], true);
        assert_eq!(stored["state"], "drifted");
        assert_eq!(stored["entry"], json!(format!("{}/read.md", key(1))));
        assert!(stored.get("gone_at").is_none(), "{stored}");
    })
    .await;
}

#[tokio::test]
async fn a_folder_with_present_rows_cannot_go_or_close() {
    with_home("home_holds", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "files", folder(1)),
                add(2, &key(1), "f", file(2, 1)),
                add(3, "root", "folders", folder(3)),
                add(4, &key(3), "sub", folder(4)),
                add(5, "root", "read", folder(5)),
            ],
        )
        .await;
        insert_read_file(&pool, 6, &key(5), "r.md").await;
        for n in [1, 3, 5] {
            let reason = format!("folder {} still holds present rows", key(n));
            let text = refusal(&pool, 1, vec![gone(n)]).await;
            assert_eq!(text, op_refusal(0, "gone", &reason));
            let text = refusal(&pool, 1, vec![change(n, closed_folder(n, "ignored"))]).await;
            assert_eq!(text, op_refusal(0, "change", &reason));
        }
        // Emptied first, in the same batch, each of them goes.
        applied(
            &pool,
            1,
            vec![gone(2), gone(1), gone(4), gone(3), gone(6), gone(5)],
        )
        .await;
        for n in [1, 3, 4] {
            assert!(find(&pool, FOLDERS, &key(n)).await.is_none());
            assert!(find(&pool, CONTAINS, &key(n)).await.is_none());
        }
        // The kept row names folder 5 as its last place, so that one is kept.
        let stored = row(&pool, FOLDERS, 5).await;
        assert_eq!(stored["present"], false);
        assert!(stored["gone_at"].is_string());
        assert!(stored.get("entry").is_none(), "{stored}");
        assert!(stored.get("state").is_none(), "{stored}");
        let text = refusal(&pool, 2, vec![move_to(5, "root", "z")]).await;
        let reason = format!("key {} is gone from the home folder", key(5));
        assert_eq!(text, op_refusal(0, "move", &reason));
    })
    .await;
}

#[tokio::test]
async fn a_change_refreshes_metadata_and_drifts_a_read_file() {
    with_home("home_change", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "d", folder(1)),
                add(2, &key(1), "mapped.md", file(2, 1)),
            ],
        )
        .await;
        insert_read_file(&pool, 3, &key(1), "read.md").await;

        // Another inode alone says nothing about the content.
        applied(&pool, 1, vec![change(3, file(33, 10))]).await;
        let stored = row(&pool, FILES, 3).await;
        assert_eq!(stored["ino"], "33");
        assert_eq!(stored["state"], "current");

        let mut newer = file(3, 11);
        newer["mtime"] = json!(T2);
        newer.as_object_mut().unwrap().remove("btime");
        let mut repo = closed_folder(1, "ignored");
        repo.as_object_mut().unwrap().remove("closed");
        repo["repo"] = json!(true);
        applied(
            &pool,
            2,
            vec![
                change(1, repo.clone()),
                change(2, newer.clone()),
                change(3, newer.clone()),
            ],
        )
        .await;
        for (n, state) in [(2, "mapped"), (3, "drifted")] {
            let stored = row(&pool, FILES, n).await;
            assert_eq!(stored["size"], 11);
            assert_eq!(stored["mtime"], T2);
            assert!(stored.get("btime").is_none(), "{stored}");
            assert_eq!(stored["state"], state);
        }
        let stored = row(&pool, FOLDERS, 1).await;
        assert_eq!(stored["repo"], true);
        assert!(stored.get("btime").is_none(), "{stored}");

        let reply = send(&pool, 3, vec![change(1, repo), change(3, newer)])
            .await
            .unwrap();
        assert_eq!(reply["unchanged"], 2);
        assert_eq!(reply["revision"], 3);

        for (op, reason) in [
            (change(1, file(1, 1)), format!("key {} is a folder", key(1))),
            (
                change(9, file(9, 1)),
                format!("key {} is not in the map", key(9)),
            ),
        ] {
            let text = refusal(&pool, 3, vec![op]).await;
            assert_eq!(text, op_refusal(0, "change", &reason));
        }
    })
    .await;
}

#[tokio::test]
async fn stored_rows_hold_exactly_these_fields() {
    with_home("home_fields", |pool| async move {
        let mut link = file(5, 7);
        link["link"] = json!(true);
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "open", folder(1)),
                add(2, "root", "closed", closed_folder(2, "skip_dir")),
                add(4, &key(1), "a.md", file(4, 1)),
                add(5, &key(1), "link.pdf", link),
            ],
        )
        .await;
        insert_read_file(&pool, 6, &key(1), "gone.md").await;
        applied(&pool, 1, vec![gone(6)]).await;

        let root = find(&pool, FOLDERS, "root").await.unwrap();
        assert_eq!(
            fields(&root),
            [
                "_key",
                "applied_at",
                "applied_by",
                "first_seen",
                "name",
                "present",
                "revision",
            ]
        );
        assert_eq!(
            fields(&row(&pool, FOLDERS, 1).await),
            [
                "_key",
                "btime",
                "dev",
                "entry",
                "first_seen",
                "ino",
                "name",
                "parent",
                "present",
                "repo",
            ]
        );
        // This one was sent without a `btime`, so it has none, and not `null`.
        assert_eq!(
            fields(&row(&pool, FOLDERS, 2).await),
            [
                "_key",
                "closed",
                "dev",
                "entry",
                "first_seen",
                "ino",
                "name",
                "parent",
                "present",
                "repo",
            ]
        );
        for n in [4, 5] {
            assert_eq!(
                fields(&row(&pool, FILES, n).await),
                [
                    "_key",
                    "btime",
                    "dev",
                    "entry",
                    "ext",
                    "first_seen",
                    "ino",
                    "link",
                    "mtime",
                    "name",
                    "parent",
                    "present",
                    "route",
                    "size",
                    "state",
                ]
            );
        }
        assert_eq!(row(&pool, FILES, 5).await["route"], "unrouted");
        assert_eq!(
            fields(&row(&pool, FILES, 6).await),
            [
                "_key",
                "btime",
                "dev",
                "ext",
                "first_seen",
                "gone_at",
                "ino",
                "link",
                "mtime",
                "name",
                "parent",
                "present",
                "route",
                "size",
                "state",
            ]
        );
        assert_eq!(
            fields(&row(&pool, CONTAINS, 4).await),
            ["_from", "_key", "_to"]
        );
        for row in dump(&pool).await.iter().flatten() {
            assert!(row.get("path").is_none(), "{row}");
        }
    })
    .await;
}

#[tokio::test]
async fn the_caller_is_recorded_on_the_root_row() {
    with_home("home_caller", |pool| async move {
        let params = ApplyParams {
            revision: 0,
            ops: vec![add(1, "root", "a", folder(1))],
            caller: Some("laptop".into()),
            files: None,
        };
        home::apply(&pool, params).await.unwrap();
        let root = find(&pool, FOLDERS, "root").await.unwrap();
        assert_eq!(root["applied_by"], "laptop");
        assert!(root["applied_at"].is_string());
    })
    .await;
}

/// docs/ with a.md and docs/sub/ with b.md, and c.md beside them.
async fn small_map(pool: &ArangoPool) {
    applied(
        pool,
        0,
        vec![
            add(1, "root", "docs", folder(1)),
            add(2, &key(1), "sub", folder(2)),
            add(3, &key(1), "a.md", file(3, 1)),
            add(4, &key(2), "b.md", file(4, 1)),
            add(5, "root", "c.md", file(5, 1)),
        ],
    )
    .await;
}

fn command(name: &str, params: Value) -> DaemonCommand {
    serde_json::from_value(json!({"command": name, "params": params})).unwrap()
}

/// The vertices of a graph reply, after a check that each came over its own
/// containing edge.
fn vertices(reply: &Value) -> Vec<String> {
    let mut ids: Vec<String> = reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| {
            let (vertex, edge) = (&result["vertex"], &result["edge"]);
            let id = edge["_id"].as_str().unwrap();
            assert!(id.starts_with("home_contains_edges/"), "{id}");
            assert_eq!(edge["_key"], vertex["_key"]);
            vertex["_id"].as_str().unwrap().to_owned()
        })
        .collect();
    ids.sort_unstable();
    ids
}

#[tokio::test]
async fn a_traversal_over_the_named_graph_returns_the_map() {
    with_home("home_traverse", |pool| async move {
        small_map(&pool).await;
        let config = HadesConfig::with_database(pool.database());
        let walk = |graph: Option<&str>| {
            command(
                "db.graph.traverse",
                json!({
                    "start": "home_folders/root", "direction": "outbound",
                    "min_depth": 1, "max_depth": 5, "graph": graph,
                }),
            )
        };
        let reply = dispatch(&pool, &config, walk(Some("home_map")))
            .await
            .unwrap();
        assert_eq!(
            vertices(&reply),
            [
                format!("{FILES}/{}", key(3)),
                format!("{FILES}/{}", key(4)),
                format!("{FILES}/{}", key(5)),
                format!("{FOLDERS}/{}", key(1)),
                format!("{FOLDERS}/{}", key(2)),
            ]
        );

        let near = command(
            "db.graph.neighbors",
            json!({
                "vertex": format!("{FOLDERS}/{}", key(1)), "direction": "outbound",
                "graph": "home_map",
            }),
        );
        let reply = dispatch(&pool, &config, near).await.unwrap();
        assert_eq!(
            vertices(&reply),
            [
                format!("{FILES}/{}", key(3)),
                format!("{FOLDERS}/{}", key(2)),
            ]
        );

        // Two named graphs, so a call that names none is refused with both.
        let text = dispatch(&pool, &config, walk(None))
            .await
            .unwrap_err()
            .to_string();
        assert!(text.contains("codebase_graph"), "{text}");
        assert!(text.contains("home_map"), "{text}");
    })
    .await;
}

#[tokio::test]
async fn a_graph_load_holds_no_map_node() {
    with_home("home_load", |pool| async move {
        small_map(&pool).await;
        insert(&pool, "codebase_files", &[json!({"_key": "f"})]).await;
        insert(
            &pool,
            "codebase_symbols",
            &[json!({"_key": "s", "file_key": "f"})],
        )
        .await;
        insert(
            &pool,
            "codebase_defines_edges",
            &[json!({
                "_key": "e", "_from": "codebase_files/f", "_to": "codebase_symbols/s",
                "file_key": "f",
            })],
        )
        .await;
        let schema = RuntimeSchema::load(&pool).await.unwrap();
        assert_eq!(schema.meta.num_relations, 4);
        let (loaded, id_map) = graph::load(&pool, &schema).await.unwrap();
        assert_eq!(loaded.num_nodes, 2);
        assert_eq!(loaded.num_edges, 1);
        let groups = id_map.nodes_by_collection();
        assert!(
            groups.keys().all(|name| !name.starts_with("home_")),
            "{groups:?}"
        );
    })
    .await;
}

/// What a batch gets while another one holds the locks of its database for longer
/// than the 5 seconds it waits. Costs about 8 seconds.
#[tokio::test]
async fn a_batch_that_cannot_get_the_locks_fails_and_writes_nothing() {
    with_home("home_locks", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "d", folder(1))]).await;
        let before = dump(&pool).await;

        let (locked, is_locked) = tokio::sync::oneshot::channel();
        let holder = tokio::spawn({
            let pool = pool.clone();
            async move {
                let collections = [FOLDERS, FILES, CONTAINS].map(String::from).to_vec();
                transaction::run(&pool, collections, move |_| async move {
                    locked.send(()).expect("the test waits for the locks");
                    // 3 seconds to spare, for a begin that reaches a slow server late.
                    tokio::time::sleep(Duration::from_secs(8)).await;
                    Ok(())
                })
                .await
            }
        });
        is_locked.await.expect("the locks were free");

        let batch = || vec![add(2, &key(1), "a.md", file(2, 1))];
        let started = Instant::now();
        let error = send(&pool, 1, batch()).await.unwrap_err();
        let waited = started.elapsed();
        // The server's own words, which no test on a mock can show.
        let text = error_chain(&error);
        println!("home map batch without its locks, after {waited:?}: {text}");
        assert!(
            waited > Duration::from_secs(4) && !holder.is_finished(),
            "{waited:?}"
        );
        assert_eq!(handler_error_code(&error), "QUERY_FAILED", "{error:?}");
        let HandlerError::Query { source, .. } = &error else {
            panic!("{error:?}");
        };
        // An answer of the server, and not a time limit on this side.
        assert!(matches!(source, ArangoError::Api { .. }), "{source:?}");
        assert!(
            text.starts_with("applying a batch to the home map: "),
            "{text}"
        );

        holder.await.unwrap().unwrap();
        assert_eq!(dump(&pool).await, before, "a failed batch left something");
        // No lock and no turn was left behind.
        applied(&pool, 1, batch()).await;
    })
    .await;
}

#[tokio::test]
async fn two_batches_at_once_only_one_is_applied() {
    with_home("home_race", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "d", folder(1))]).await;
        let batch = |n| vec![add(n, &key(1), "same.md", file(n, 1))];
        let (two, three) = tokio::join!(send(&pool, 1, batch(2)), send(&pool, 1, batch(3)));
        let (winner, refused) = match (two, three) {
            (Ok(reply), Err(error)) => {
                assert_eq!(reply["revision"], 2);
                (2, error)
            }
            (Err(error), Ok(reply)) => {
                assert_eq!(reply["revision"], 2);
                (3, error)
            }
            other => panic!("exactly one batch must be applied: {other:?}"),
        };
        assert!(matches!(refused, HandlerError::Conflict(_)), "{refused:?}");
        assert_eq!(
            refused.to_string(),
            format!(
                "the map is at revision 2 and this batch was made against revision 1. {NOTHING}"
            )
        );
        let held = rows(
            &pool,
            "FOR d IN @@c FILTER d.parent == @in AND d.name == 'same.md' AND d.present \
             RETURN d._key",
            json!({"@c": FILES, "in": key(1)}),
        )
        .await;
        assert_eq!(held, [json!(key(winner))]);
        let keys = |docs: Vec<Value>| -> Vec<Value> {
            docs.into_iter().map(|doc| doc["_key"].clone()).collect()
        };
        assert_eq!(keys(all(&pool, FILES).await), [json!(key(winner))]);
        assert_eq!(
            keys(all(&pool, CONTAINS).await),
            [json!(key(1)), json!(key(winner))]
        );
        assert_eq!(revision(&pool).await, 2);
    })
    .await;
}

#[tokio::test]
async fn a_write_that_fails_part_way_leaves_no_row() {
    with_home("home_half", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "d", folder(1))]).await;
        // An edge with no row for it. The checks read rows and not edges, so
        // only the database can refuse the second edge with this key, and by
        // then both file rows are written.
        insert(&pool, CONTAINS, &[edge(FILES, 3, "root")]).await;
        let before = dump(&pool).await;
        let good = add(2, &key(1), "good.md", file(2, 1));
        let ops = vec![good.clone(), add(3, &key(1), "bad.md", file(3, 1))];
        let error = send(&pool, 1, ops).await.unwrap_err();
        // 1210 is a second document with one key: the write itself failed.
        assert!(
            matches!(
                &error,
                HandlerError::Query {
                    source: ArangoError::Api {
                        error_num: 1210,
                        ..
                    },
                    ..
                }
            ),
            "{error:?}"
        );
        assert!(find(&pool, FILES, &key(2)).await.is_none());
        assert!(find(&pool, CONTAINS, &key(2)).await.is_none());
        assert!(find(&pool, FILES, &key(3)).await.is_none());
        assert_eq!(revision(&pool).await, 1);
        assert_eq!(dump(&pool).await, before);
        // The first op was good, and the failed batch holds no lock on it.
        applied(&pool, 1, vec![good]).await;
    })
    .await;
}

/// The two refusals that come before the transaction, a batch of the full size,
/// and a database without the map.
#[tokio::test]
async fn a_batch_too_large_or_unreadable_or_without_a_map_is_refused() {
    with_home("home_limits", |pool| async move {
        let error = send(&pool, 0, vec![gone(1); 2_001]).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "invalid parameter 'ops': a batch holds at most 2000 ops and this one holds \
                 2001. {NOTHING}"
            )
        );
        let ops = vec![gone(1), json!({"op": "erase", "key": key(2)})];
        let text = send(&pool, 0, ops).await.unwrap_err().to_string();
        assert!(
            text.starts_with("invalid parameter 'ops': op 1: "),
            "{text}"
        );
        assert!(text.ends_with(NOTHING), "{text}");
        assert!(find(&pool, FOLDERS, "root").await.is_none());
        // A full batch is read and written in a handful of requests.
        let ops = (1..=2_000)
            .map(|n| add(n, "root", &format!("f{n}"), file(n, 1)))
            .collect();
        applied(&pool, 0, ops).await;
    })
    .await;
    with_temp_db("home_absent", Fixtures::Empty, |pool| async move {
        let error = send(&pool, 0, vec![]).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "this database holds no home map collections. The schema file \
             config/schemas/home.yaml creates them, applied on the backend host"
        );
        assert!(
            matches!(&error, HandlerError::Query { source, .. } if source.is_not_found()),
            "{error:?}"
        );
    })
    .await;
}

// ---------------------------------------------------------------------------
// `home::list`, `home::paths` and `home::revision`
// ---------------------------------------------------------------------------

async fn try_list(pool: &ArangoPool, params: Value) -> Result<Value, HandlerError> {
    let params: ListParams = serde_json::from_value(params).unwrap();
    home::list(pool, params).await
}

async fn listed(pool: &ArangoPool, params: Value) -> Value {
    try_list(pool, params).await.unwrap()
}

/// The rows of a reply that must be the last page.
fn page(reply: &Value) -> Vec<Value> {
    assert_eq!(reply["next"], Value::Null, "{reply}");
    reply["rows"].as_array().unwrap().clone()
}

/// One field of every row of a last page, in the order of the page.
fn column(reply: &Value, field: &str) -> Vec<String> {
    page(reply)
        .iter()
        .map(|row| row[field].as_str().unwrap().to_owned())
        .collect()
}

fn not_found(result: Result<Value, HandlerError>, what: &str) {
    match result {
        Err(HandlerError::NodeNotFound(text)) => assert_eq!(text, what),
        other => panic!("{what} must not be found: {other:?}"),
    }
}

#[tokio::test]
async fn list_pages_the_whole_map_without_the_root() {
    with_home("home_pages", |pool| async move {
        // 5 folders, and 20 files in the first of them.
        let mut ops: Vec<Value> = (1..=5)
            .map(|n| add(n, "root", &format!("d{n}"), folder(n)))
            .collect();
        ops.extend((6..=25).map(|n| add(n, &key(1), &format!("f{n}"), file(n, 1))));
        applied(&pool, 0, ops).await;

        let mut found = Vec::new();
        let mut cursor = Value::Null;
        for (size, kind_of_last) in [(10, Some("files")), (10, Some("files")), (5, None)] {
            let reply = listed(&pool, json!({"limit": 10, "cursor": cursor})).await;
            assert_eq!(reply["revision"], 1);
            assert_eq!(
                reply["limits"],
                json!({"batch_ops": 2000, "list_limit": 2000})
            );
            let rows = reply["rows"].as_array().unwrap();
            assert_eq!(rows.len(), size);
            for row in rows {
                found.push((row["kind"].clone(), row["_key"].clone()));
            }
            let last = rows.last().unwrap()["_key"].as_str().unwrap();
            let next = kind_of_last.map(|kind| format!("{kind}:{last}"));
            assert_eq!(reply["next"], json!(next));
            cursor = reply["next"].clone();
        }
        // Folders in key order, then files in key order, and never the root.
        let expected: Vec<(Value, Value)> = (1..=25)
            .map(|n| (json!(if n <= 5 { "folder" } else { "file" }), json!(key(n))))
            .collect();
        assert_eq!(found, expected);

        // A page that ends on the last folder still names the files after it.
        let reply = listed(&pool, json!({"limit": 5})).await;
        assert_eq!(reply["next"], json!(format!("folders:{}", key(5))));
        let reply = listed(&pool, json!({"cursor": reply["next"]})).await;
        assert_eq!(page(&reply).len(), 20);
    })
    .await;
}

#[tokio::test]
async fn list_gives_what_a_folder_holds_by_key_and_by_path() {
    with_home("home_holds_list", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "caf\u{e9} projects", folder(1)),
                add(2, &key(1), "my notes", folder(2)),
                add(3, &key(2), "sub", folder(3)),
                add(4, &key(2), "a.md", file(4, 1)),
                add(5, &key(3), "deeper.md", file(5, 1)),
                add(6, "root", "beside.md", file(6, 1)),
            ],
        )
        .await;
        let folder_path = "caf\u{e9} projects/my notes";
        let by_key = listed(&pool, json!({"folder": key(2)})).await;
        let by_path = listed(&pool, json!({"path": folder_path})).await;
        assert_eq!(by_key, by_path);
        assert_eq!(column(&by_key, "_key"), [key(3), key(4)]);
        for row in page(&by_key) {
            let name = row["name"].as_str().unwrap();
            assert_eq!(row["path"], json!(format!("{folder_path}/{name}")));
        }
        // The home folder, by its key and by its path.
        for call in [json!({"folder": "root"}), json!({"path": ""})] {
            let reply = listed(&pool, call).await;
            assert_eq!(column(&reply, "path"), ["caf\u{e9} projects", "beside.md"]);
        }
        // An unknown key, a file's key, and text that is no key.
        for folder in [key(9), key(4), "nowhere".to_string()] {
            let result = try_list(&pool, json!({"folder": folder})).await;
            not_found(result, &format!("{FOLDERS}/{folder}"));
        }
    })
    .await;
}

#[tokio::test]
async fn a_path_that_names_a_file_gives_that_one_row() {
    with_home("home_file_path", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "a", folder(1)),
                add(2, &key(1), "b", folder(2)),
                add(3, &key(2), "c", folder(3)),
                add(4, &key(3), "x.md", file(4, 1)),
                add(5, &key(3), "y.md", file(5, 1)),
            ],
        )
        .await;
        // The filters do not hide the file that the path names.
        for call in [
            json!({"path": "a/b/c/x.md"}),
            json!({"path": "a/b/c/x.md", "kind": "folder", "name": "zzz", "below": true}),
        ] {
            let reply = listed(&pool, call).await;
            assert_eq!(reply["revision"], 1);
            assert_eq!(column(&reply, "_key"), [key(4)]);
            assert_eq!(column(&reply, "path"), ["a/b/c/x.md"]);
            assert_eq!(column(&reply, "kind"), ["file"]);
        }
        for wrong in [
            "a/wrong/c/x.md",
            "a/b/c/x.txt",
            "a/b/c/x.md/more",
            "/a",
            "a/",
            "root",
        ] {
            let result = try_list(&pool, json!({"path": wrong})).await;
            not_found(result, &format!("home map row at path '{wrong}'"));
        }
    })
    .await;
}

#[tokio::test]
async fn list_below_a_folder_takes_only_its_subtree() {
    with_home("home_below", |pool| async move {
        applied(&pool, 0, folder_move_tree()).await;
        let whole = [key(B), key(ETE), key(10), key(11), key(14)];
        for call in [
            json!({"folder": key(A), "below": true}),
            json!({"path": "a", "below": true}),
        ] {
            assert_eq!(column(&listed(&pool, call).await, "_key"), whole);
        }
        // Paged, the walk gives the same rows in the same order.
        let mut found = Vec::new();
        let mut cursor = Value::Null;
        loop {
            let call = json!({"path": "a", "below": true, "limit": 2, "cursor": cursor});
            let reply = listed(&pool, call).await;
            for row in reply["rows"].as_array().unwrap() {
                found.push(row["_key"].as_str().unwrap().to_owned());
            }
            cursor = reply["next"].clone();
            if cursor.is_null() {
                break;
            }
            assert!(found.len() < whole.len(), "the pages do not end");
        }
        assert_eq!(found, whole);

        let files = json!({"path": "a", "below": true, "kind": "file"});
        assert_eq!(
            column(&listed(&pool, files).await, "path"),
            ["a/b/c.txt", "a/d.txt", "a/\u{e9}t\u{e9}/g.txt"]
        );
        // Below the home folder is everything, however the call names it.
        for call in [
            json!({"path": "", "below": true}),
            json!({"below": true}),
            json!({}),
        ] {
            assert_eq!(page(&listed(&pool, call).await).len(), 11);
        }
    })
    .await;
}

#[tokio::test]
async fn a_row_below_a_moved_folder_lists_at_its_new_path() {
    with_home("home_list_moved", |pool| async move {
        applied(&pool, 0, folder_move_tree()).await;
        applied(&pool, 1, vec![move_to(A, &key(Z), "a2")]).await;
        let reply = listed(
            &pool,
            json!({"path": "z/a2", "below": true, "kind": "file"}),
        )
        .await;
        assert_eq!(reply["revision"], 2);
        assert_eq!(
            column(&reply, "path"),
            ["z/a2/b/c.txt", "z/a2/d.txt", "z/a2/\u{e9}t\u{e9}/g.txt"]
        );
        assert_eq!(column(&reply, "_key"), [key(10), key(11), key(14)]);
        let result = try_list(&pool, json!({"path": "a"})).await;
        not_found(result, "home map row at path 'a'");
        for (path, n) in [("ab/e.txt", 12), ("a b/f.txt", 13)] {
            let reply = listed(&pool, json!({"path": path})).await;
            assert_eq!(column(&reply, "_key"), [key(n)]);
            assert_eq!(column(&reply, "path"), [path]);
        }
    })
    .await;
}

#[tokio::test]
async fn rows_hold_no_entry_and_paths_can_be_left_out() {
    with_home("home_no_entry", |pool| async move {
        small_map(&pool).await;
        for call in [
            json!({}),
            json!({"folder": key(1)}),
            json!({"folder": key(1), "below": true}),
            json!({"path": "docs/a.md"}),
        ] {
            for paths in [true, false] {
                let mut call = call.clone();
                call["paths"] = json!(paths);
                let rows = page(&listed(&pool, call.clone()).await);
                assert!(!rows.is_empty(), "{call}");
                for row in rows {
                    for hidden in ["entry", "_id", "_rev"] {
                        assert!(row.get(hidden).is_none(), "{row}");
                    }
                    assert!(row["kind"].is_string(), "{row}");
                    assert_eq!(row.get("path").is_some(), paths, "{row}");
                }
            }
        }
    })
    .await;
}

#[tokio::test]
async fn a_gone_row_lists_at_its_last_place() {
    with_home("home_list_gone", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "docs", folder(1)),
                add(2, &key(1), "old", folder(2)),
            ],
        )
        .await;
        insert_read_file(&pool, 3, &key(2), "read.md").await;
        applied(&pool, 1, vec![gone(3), gone(2)]).await;

        // In the folder it was in, which is gone too and still names a folder.
        let reply = listed(&pool, json!({"folder": key(2)})).await;
        assert_eq!(column(&reply, "path"), ["docs/old/read.md"]);
        assert_eq!(page(&reply)[0]["present"], false);
        assert_eq!(page(&reply)[0]["state"], "gone");
        let reply = listed(&pool, json!({"path": "docs", "below": true})).await;
        assert_eq!(column(&reply, "path"), ["docs/old", "docs/old/read.md"]);
        // A path leads only through present rows.
        for path in ["docs/old", "docs/old/read.md"] {
            let result = try_list(&pool, json!({"path": path})).await;
            not_found(result, &format!("home map row at path '{path}'"));
        }
    })
    .await;
}

#[tokio::test]
async fn paths_for_a_page_of_2000_folders_ten_deep() {
    with_home("home_deep_paths", |pool| async move {
        let mut ops = vec![add(1, "root", "d1", folder(1))];
        ops.extend((2..=10).map(|n| add(n, &key(n - 1), &format!("d{n}"), folder(n))));
        applied(&pool, 0, ops).await;
        let numbers = 100..2_100;
        let docs: Vec<Value> = numbers
            .clone()
            .map(|n| {
                json!({
                    "_key": key(n), "parent": key(10), "name": format!("f{n}"),
                    "entry": format!("{}/f{n}", key(10)), "dev": "66306",
                    "ino": n.to_string(), "first_seen": T1, "present": true, "repo": false,
                })
            })
            .collect();
        insert(&pool, FOLDERS, &docs).await;
        let docs: Vec<Value> = numbers
            .clone()
            .map(|n| edge(FOLDERS, n, &key(10)))
            .collect();
        insert(&pool, CONTAINS, &docs).await;

        let mut keys: Vec<String> = numbers.clone().map(key).collect();
        let found = home::paths(&pool, &keys).await.unwrap();
        assert_eq!(found.len(), 2_000);
        for n in numbers {
            let path = &found[&key(n)];
            assert_eq!(path, &format!("d1/d2/d3/d4/d5/d6/d7/d8/d9/d10/f{n}"));
        }

        // The home folder has the empty path, and an unknown key has none.
        keys = vec!["root".into(), key(3), key(9_999), "no key".into()];
        let found = home::paths(&pool, &keys).await.unwrap();
        let expected = [("root".to_string(), ""), (key(3), "d1/d2/d3")];
        assert_eq!(
            found,
            expected.map(|(key, path)| (key, path.to_string())).into()
        );
    })
    .await;
}

/// The deepest map a path can name: 2,045 folders with one-byte names, 2,000
/// folders in the last of them, and one file in each of those (g13 step 1).
#[tokio::test]
async fn a_page_at_the_largest_depth_is_cut_before_its_paths_are_made() {
    with_home("home_deepest", |pool| async move {
        let mut ops = vec![add(1, "root", "d", folder(1))];
        ops.extend((2..=2_045).map(|n| add(n, &key(n - 1), "d", folder(n))));
        let numbers = 0..2_000;
        ops.extend(
            numbers
                .clone()
                .map(|n| add(10_000 + n, &key(2_045), &format!("{n:03x}"), folder(n))),
        );
        ops.extend(numbers.map(|n| add(20_000 + n, &key(10_000 + n), "f", file(n, 1))));
        // The path of this one would be 4,097 bytes, and of the other 4,096.
        ops.push(add(30_000, &key(10_000), "fff", file(1, 1)));
        ops.push(add(30_001, &key(10_000), "ff", file(1, 1)));
        for (revision, batch) in (0..).zip(ops.chunks(2_000)) {
            applied(&pool, revision, batch.to_vec()).await;
        }

        let reply = listed(&pool, json!({"kind": "file", "limit": 2000})).await;
        assert_eq!(reply["revision"], 4);
        let rows = reply["rows"].as_array().unwrap();
        let size = serde_json::to_string(rows).unwrap().len();
        assert!(size <= 1024 * 1024, "{size}");
        // Full to within one row.
        assert!(size > 1024 * 1024 - 5_000, "{size}");
        let trunk = ["d"; 2_045].join("/");
        for (n, row) in rows.iter().enumerate() {
            assert_eq!(row["_key"], json!(key(20_000 + n as u32)));
            assert_eq!(row["path"], json!(format!("{trunk}/{n:03x}/f")));
        }
        let last = key(20_000 + rows.len() as u32 - 1);
        assert_eq!(reply["next"], json!(format!("files:{last}")));

        let reply = listed(&pool, json!({"folder": key(10_000)})).await;
        let rows = page(&reply);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1]["_key"], json!(key(30_000)));
        assert!(rows[1].get("path").is_none(), "{}", rows[1]);
        assert_eq!(rows[2]["path"].as_str().unwrap().len(), 4_096);
    })
    .await;
}

/// Rows that `home::apply` does not make, put into the database by hand.
#[tokio::test]
async fn a_broken_chain_ends_and_gives_no_path() {
    with_home("home_broken", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "a", folder(1)),
                add(2, "root", "b", folder(2)),
                add(3, &key(1), "two", folder(3)),
            ],
        )
        .await;
        let stored = |n: u32, parent: u32| {
            json!({
                "_key": key(n), "parent": key(parent), "name": format!("f{n}"),
                "entry": format!("{}/f{n}", key(parent)), "dev": "66306",
                "ino": n.to_string(), "first_seen": T1, "present": true, "repo": false,
            })
        };
        // A ring of two, and a folder in one that is not there.
        let docs = [stored(10, 11), stored(11, 10), stored(12, 99)];
        insert(&pool, FOLDERS, &docs).await;
        let mut second = edge(FOLDERS, 3, &key(2));
        second["_key"] = json!(key(50));
        let docs = [
            edge(FOLDERS, 10, &key(11)),
            edge(FOLDERS, 11, &key(10)),
            edge(FOLDERS, 12, &key(99)),
            // A second containing edge that ends at folder 3.
            second,
        ];
        insert(&pool, CONTAINS, &docs).await;

        let keys: Vec<String> = [3, 10, 11, 12].map(key).into();
        let found = home::paths(&pool, &keys).await.unwrap();
        assert_eq!(found, HashMap::from([(key(3), "a/two".to_string())]));

        let rows = page(&listed(&pool, json!({})).await);
        let paths: Vec<Option<&str>> = rows.iter().map(|row| row["path"].as_str()).collect();
        assert_eq!(
            paths,
            [Some("a"), Some("b"), Some("a/two"), None, None, None]
        );
        // The walk down a ring ends too. Both rows are in it, and neither has a
        // path.
        let below = json!({"folder": key(10), "below": true});
        let rows = page(&listed(&pool, below).await);
        let keys: Vec<&Value> = rows.iter().map(|row| &row["_key"]).collect();
        assert_eq!(keys, [&json!(key(10)), &json!(key(11))]);
        assert!(rows.iter().all(|row| row.get("path").is_none()));
    })
    .await;
}

#[tokio::test]
async fn list_filters_by_name_part_extension_state_kind_and_dates() {
    with_home("home_filters", |pool| async move {
        let mut late = file(4, 1);
        late["mtime"] = json!(T2);
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "Report folder", folder(1)),
                add(2, "root", "other", folder(2)),
                add(3, "root", "my REPORT.MD", file(3, 1)),
                add(4, &key(1), "100%_done.txt", late),
                add(5, &key(1), "1000 done.txt", file(5, 1)),
                add(6, "root", "LICENSE", file(6, 1)),
                add(7, "root", "back\\slash.txt", file(7, 1)),
            ],
        )
        .await;
        insert_read_file(&pool, 8, &key(2), "read.md").await;
        insert_read_file(&pool, 9, &key(2), "gone.md").await;
        applied(&pool, 1, vec![gone(9)]).await;

        for (call, expected) in [
            (json!({"name": "rEpOrT"}), &[1, 3][..]),
            (json!({"name": ""}), &[1, 2, 3, 4, 5, 6, 7, 8, 9]),
            // Not patterns.
            (json!({"name": "%"}), &[4]),
            (json!({"name": "_"}), &[4]),
            (json!({"name": "\\"}), &[7]),
            (json!({"name": "100%"}), &[4]),
            (json!({"ext": "md"}), &[3, 8, 9]),
            (json!({"ext": "MD", "name": "report"}), &[3]),
            (json!({"ext": ""}), &[6]),
            (json!({"state": "mapped"}), &[3, 4, 5, 6, 7]),
            (json!({"state": "current"}), &[8]),
            (json!({"state": "gone"}), &[9]),
            (json!({"kind": "folder"}), &[1, 2]),
            (json!({"kind": "file", "folder": key(1)}), &[4, 5]),
            // A folder has no state, so this asks for nothing that exists.
            (json!({"kind": "folder", "state": "mapped"}), &[]),
            (
                json!({"folder": key(1), "below": true, "kind": "folder", "ext": "md"}),
                &[],
            ),
            // `from` is included and `to` is not, and a part of a time will do.
            (json!({"date_field": "mtime", "from": T2}), &[4]),
            (
                json!({"date_field": "mtime", "to": T2}),
                &[3, 5, 6, 7, 8, 9],
            ),
            (
                json!({"date_field": "mtime", "from": "2026-12-24T11", "to": "2026-12-25"}),
                &[4],
            ),
            (
                json!({"date_field": "mtime", "from": "2026-12", "name": "done"}),
                &[4, 5],
            ),
            // The rows inserted by hand were first seen at T1.
            (
                json!({
                    "date_field": "first_seen",
                    "from": "2026-12-24T10:11:12.1", "to": "2026-12-24T10:11:12.2",
                }),
                &[8, 9],
            ),
            // Only a gone row has the date, so `to` alone finds no other.
            (json!({"date_field": "gone_at", "to": "9999"}), &[9]),
            (json!({"date_field": "gone_at"}), &[9]),
            (
                json!({"folder": key(1), "below": true, "name": "DONE", "ext": "txt"}),
                &[4, 5],
            ),
        ] {
            let expected: Vec<String> = expected.iter().copied().map(key).collect();
            let reply = listed(&pool, call.clone()).await;
            assert_eq!(column(&reply, "_key"), expected, "{call}");
            assert_eq!(reply["revision"], 2, "{call}");
        }
        // A cursor goes on inside a filter.
        let reply = listed(&pool, json!({"state": "mapped", "limit": 2})).await;
        assert_eq!(reply["next"], json!(format!("files:{}", key(4))));
        let call = json!({"state": "mapped", "cursor": reply["next"]});
        assert_eq!(
            column(&listed(&pool, call).await, "_key"),
            [key(5), key(6), key(7)]
        );
    })
    .await;
}

#[tokio::test]
async fn a_page_never_passes_one_mebibyte() {
    with_home("home_page_bytes", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "d", folder(1))]).await;
        let numbers = 100..2_100;
        let docs: Vec<Value> = numbers
            .clone()
            .map(|n| {
                let mut doc = big_file(n, &key(1));
                let name = format!("{n:0>251}.txt");
                doc["entry"] = json!(format!("{}/{name}", key(1)));
                doc["name"] = json!(name);
                doc
            })
            .collect();
        insert(&pool, FILES, &docs).await;
        let docs: Vec<Value> = numbers.map(|n| edge(FILES, n, &key(1))).collect();
        insert(&pool, CONTAINS, &docs).await;

        let first = listed(&pool, json!({"folder": key(1), "limit": 2000})).await;
        let rows = first["rows"].as_array().unwrap();
        let size = serde_json::to_string(rows).unwrap().len();
        assert!(size <= 1024 * 1024, "{size}");
        // Full to within one row, so the page was cut by its size.
        assert!(size > 1024 * 1024 - 2_000, "{size}");
        let last = rows.last().unwrap()["_key"].as_str().unwrap();
        assert_eq!(first["next"], json!(format!("files:{last}")));

        // The next page starts at the first row that was cut off.
        let call = json!({"folder": key(1), "limit": 2000, "cursor": first["next"]});
        let second = page(&listed(&pool, call).await);
        assert_eq!(rows.len() + second.len(), 2_000);
        assert_eq!(second[0]["_key"], json!(key(100 + rows.len() as u32)));
    })
    .await;
}

#[tokio::test]
async fn list_on_a_database_without_the_schema_names_the_schema_file() {
    with_temp_db("home_list_absent", Fixtures::Empty, |pool| async move {
        let below = json!({"folder": key(1), "below": true});
        let mut errors = vec![
            home::revision(&pool).await.unwrap_err(),
            home::paths(&pool, &[key(1)]).await.unwrap_err(),
        ];
        for call in [
            json!({}),
            json!({"folder": key(1)}),
            json!({"path": "a"}),
            below,
        ] {
            errors.push(try_list(&pool, call).await.unwrap_err());
        }
        for error in errors {
            assert_eq!(
                error.to_string(),
                "this database holds no home map collections. The schema file \
                 config/schemas/home.yaml creates them, applied on the backend host"
            );
            // What the service turns into the code `NOT_FOUND`.
            assert!(
                matches!(&error, HandlerError::Query { source, .. } if source.is_not_found()),
                "{error:?}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn revision_is_zero_before_the_first_batch_and_follows_apply() {
    with_home("home_revision", |pool| async move {
        assert_eq!(home::revision(&pool).await.unwrap(), 0);
        // The home folder is there before its row is.
        for call in [json!({}), json!({"path": ""}), json!({"folder": "root"})] {
            let reply = listed(&pool, call).await;
            assert_eq!(reply["revision"], 0);
            assert!(page(&reply).is_empty());
        }
        for n in 1..=2 {
            let ops = vec![add(n, "root", &format!("f{n}"), file(n, 1))];
            applied(&pool, u64::from(n) - 1, ops).await;
            assert_eq!(home::revision(&pool).await.unwrap(), u64::from(n));
            assert_eq!(listed(&pool, json!({})).await["revision"], n);
        }
    })
    .await;
}

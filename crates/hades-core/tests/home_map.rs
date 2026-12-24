//! The home folder map against a real server, one fresh database per test
//! (g13 step 1). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::collections::HashMap;
use std::future::Future;

use hades_core::config::HadesConfig;
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoError, ArangoPool, crud, index};
use hades_core::dispatch::{DaemonCommand, HandlerError, dispatch};
use hades_core::graph::{self, RuntimeSchema};
use hades_core::home::{self, model::ApplyParams};
use hades_core::schema_apply::{self, ApplyOptions, SchemaFile};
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
        assert_eq!(relations, ["home_contains_edges", "home_reading_edges"]);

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

#[tokio::test]
async fn a_folder_move_writes_one_row_and_one_edge() {
    with_home("home_folder_move", |pool| async move {
        let (a, b, ab, a_b, ete, z) = (1, 2, 3, 4, 5, 6);
        applied(
            &pool,
            0,
            vec![
                add(a, "root", "a", folder(a)),
                add(b, &key(a), "b", folder(b)),
                add(ab, "root", "ab", folder(ab)),
                add(a_b, "root", "a b", folder(a_b)),
                add(ete, &key(a), "\u{e9}t\u{e9}", folder(ete)),
                add(z, "root", "z", folder(z)),
                add(10, &key(b), "c.txt", file(10, 1)),
                add(11, &key(a), "d.txt", file(11, 1)),
                add(12, &key(ab), "e.txt", file(12, 1)),
                add(13, &key(a_b), "f.txt", file(13, 1)),
                add(14, &key(ete), "g.txt", file(14, 1)),
            ],
        )
        .await;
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

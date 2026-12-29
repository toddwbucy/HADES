//! What a read of the chosen files takes and records, against a real server, one
//! fresh database per test (g13 step 3). Use a separate ArangoDB server;
//! ARANGO_TESTS=1 makes prerequisites strict.
use std::future::Future;

use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoPool, crud};
use hades_core::home::{
    self,
    choice::{Choice, Rule},
    model::{ApplyParams, ChooseParams},
    reading::{self, NotRead, ReadPlan, Reading, Recorded, ToRead, Which},
};
use hades_core::schema_apply::{self, ApplyOptions, SchemaFile};
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

const FOLDERS: &str = "home_folders";
const FILES: &str = "home_files";
const CONTAINS: &str = "home_contains_edges";
const READING: &str = "home_reading_edges";
const T1: &str = "2026-12-24T10:11:12.123456789Z";
const T2: &str = "2026-12-25T10:11:12.123456789Z";

fn home_schema() -> SchemaFile {
    schema_apply::parse(include_str!("../../../config/schemas/home.yaml"))
        .expect("home.yaml must parse")
}

/// A fresh database with the shipped `home.yaml` applied.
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

fn key(n: u32) -> String {
    format!("{n:032x}")
}

fn hash(n: u32) -> String {
    format!("{n:064x}")
}

fn folder(ino: u32, repo: bool) -> Value {
    json!({"kind": "folder", "dev": "66306", "ino": ino.to_string(), "btime": T1, "repo": repo})
}

fn file(ino: u32) -> Value {
    json!({
        "kind": "file", "dev": "66306", "ino": ino.to_string(), "btime": T1,
        "size": 5, "mtime": T1, "link": false,
    })
}

fn add(n: u32, parent: &str, name: &str, node: Value) -> Value {
    json!({"op": "add", "key": key(n), "parent": parent, "name": name, "node": node})
}

/// Send a batch at the map's revision, in which every op must change the map.
async fn applied(pool: &ArangoPool, ops: Vec<Value>) {
    let revision = home::revision(pool).await.unwrap();
    let params: ApplyParams =
        serde_json::from_value(json!({"revision": revision, "ops": ops})).unwrap();
    let reply = home::apply(pool, params).await.unwrap();
    assert_eq!(reply["unchanged"], 0, "{reply}");
}

async fn choose(pool: &ArangoPool, nodes: &[&str]) {
    let set = nodes.iter().map(|node| Choice {
        node: node.to_string(),
        rule: Rule::Include,
        patterns: vec![],
    });
    let params = ChooseParams {
        set: set.collect(),
        ..ChooseParams::default()
    };
    home::choose(pool, params).await.unwrap();
}

async fn rows(pool: &ArangoPool, aql: &str, bind: Value) -> Vec<Value> {
    query::query(
        pool,
        aql,
        Some(&bind),
        Some(10_000),
        false,
        ExecutionTarget::Writer,
    )
    .await
    .unwrap()
    .results
}

/// Stamp these files as `home::put` does, each with the content `hash(n)`.
async fn kept(pool: &ArangoPool, files: impl IntoIterator<Item = u32>) {
    for n in files {
        let aql = format!(
            "FOR d IN {FILES} FILTER d._key == @key UPDATE d WITH {{ content_hash: @hash, \
               hashed_size: d.size, hashed_mtime: d.mtime, kept_at: @now }} IN {FILES} RETURN 1"
        );
        let bind = json!({"key": key(n), "hash": hash(n), "now": T1});
        assert_eq!(rows(pool, &aql, bind).await.len(), 1);
    }
}

async fn get(pool: &ArangoPool, collection: &str, key: &str) -> Value {
    let aql = "FOR d IN @@c FILTER d._key == @key RETURN d";
    let mut found = rows(pool, aql, json!({"@c": collection, "key": key})).await;
    found.pop().unwrap_or_default()
}

async fn state(pool: &ArangoPool, n: u32) -> String {
    let row = get(pool, FILES, &key(n)).await;
    row["state"].as_str().unwrap_or("no row").into()
}

async fn all(pool: &ArangoPool, collection: &str) -> Vec<Value> {
    let aql = "FOR d IN @@c SORT d._key RETURN d";
    rows(pool, aql, json!({"@c": collection})).await
}

/// The row that the pipelines store at this id.
async fn store(pool: &ArangoPool, id: &str) {
    let (collection, key) = id.split_once('/').unwrap();
    crud::insert_documents(pool, collection, &[json!({"_key": key})], true)
        .await
        .unwrap();
}

fn document(n: u32, content: u32) -> Reading {
    Reading {
        file: key(n),
        to: reading::document_id(&key(n)),
        hash: hash(content),
        root: None,
        job: "j".into(),
    }
}

fn code(n: u32, content: u32, root: u32, names: &[&str]) -> Reading {
    let names: Vec<String> = names.iter().map(|name| name.to_string()).collect();
    Reading {
        to: reading::code_id(&key(root), &names),
        root: Some(key(root)),
        ..document(n, content)
    }
}

/// Store and record a reading, as a job does.
async fn read(pool: &ArangoPool, one: Reading) -> Recorded {
    let refused = reading::intend(pool, std::slice::from_ref(&one)).await;
    assert!(refused.unwrap().is_empty());
    store(pool, &one.to).await;
    reading::record(pool, one).await.unwrap()
}

async fn plan(pool: &ArangoPool, only: Option<&[u32]>, limit: usize) -> ReadPlan {
    let which = Which {
        only: only.map(|only| only.iter().map(|n| key(*n)).collect()),
        older_than: None,
    };
    reading::plan_within(pool, &which, None, limit)
        .await
        .unwrap()
}

fn keys(files: &[ToRead]) -> Vec<u32> {
    let number = |file: &ToRead| u32::from_str_radix(&file.key, 16).unwrap();
    files.iter().map(number).collect()
}

/// A repository `app` (1) with `src` (2) in it, and a folder `Papers` (3), both
/// chosen.
async fn home_with_code_and_papers(pool: &ArangoPool) {
    applied(
        pool,
        vec![
            add(1, "root", "app", folder(1, true)),
            add(2, &key(1), "src", folder(2, false)),
            add(3, "root", "Papers", folder(3, false)),
            add(10, &key(1), "main.py", file(10)),
            add(11, &key(2), "lib.py", file(11)),
            add(12, &key(1), "Makefile", file(12)),
            add(20, &key(3), "a.md", file(20)),
        ],
    )
    .await;
    choose(pool, &[&key(1), &key(3)]).await;
    kept(pool, [10, 11, 12, 20]).await;
}

#[tokio::test]
async fn one_file_makes_the_whole_code_root_run_and_no_document() {
    with_home("read_root", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let first = plan(&pool, None, 100).await;
        assert_eq!(keys(&first.documents), [20]);
        assert_eq!(first.documents[0].names, ["a.md"]);
        let [root] = first.code.as_slice() else {
            panic!("one code root: {:?}", first.code)
        };
        assert_eq!(root.root, key(1));
        assert_eq!(keys(&root.files), [10, 11]);
        assert_eq!(root.files[1].names, ["src", "lib.py"]);
        assert_eq!(root.files[1].content_hash, hash(11));
        assert!(root.context.is_empty());
        assert!(first.counts.complete);
        assert_eq!(first.counts.unrouted, [(String::new(), 1)].into());

        assert_eq!(read(&pool, document(20, 20)).await, Recorded::Current);
        for one in [
            code(10, 10, 1, &["main.py"]),
            code(11, 11, 1, &["src", "lib.py"]),
        ] {
            assert_eq!(read(&pool, one).await, Recorded::Current);
        }
        for n in [10, 11, 20] {
            assert_eq!(state(&pool, n).await, "current");
        }
        let counts = reading::count(&pool, None, None).await.unwrap();
        assert_eq!((counts.current, counts.chosen), (3, 4));
        assert_eq!(
            (counts.documents, counts.code_files, counts.left),
            (0, 0, 0)
        );

        // One file has other bytes. The other one is there to link to.
        let aql = format!("UPDATE @key WITH {{content_hash: @hash}} IN {FILES}");
        rows(&pool, &aql, json!({"key": key(11), "hash": hash(99)})).await;
        let second = plan(&pool, None, 100).await;
        assert!(second.documents.is_empty());
        assert_eq!(keys(&second.code[0].files), [11]);
        assert_eq!(keys(&second.code[0].context), [10]);

        // A code row that waits for its links is no whole reading.
        let id = code(10, 10, 1, &["main.py"]).to;
        let aql = "UPDATE @key WITH {relationships_pending: true} IN codebase_files";
        rows(&pool, aql, json!({"key": id.split_once('/').unwrap().1})).await;
        let third = plan(&pool, None, 100).await;
        assert_eq!(keys(&third.code[0].files), [10, 11]);
    })
    .await;
}

#[tokio::test]
async fn named_files_are_planned_alone() {
    with_home("read_named", |pool| async move {
        let mut ops = vec![add(1, "root", "Papers", folder(1, false))];
        for n in 10..20 {
            ops.push(add(n, &key(1), &format!("{n}.md"), file(n)));
        }
        applied(&pool, ops).await;
        choose(&pool, &[&key(1)]).await;
        kept(&pool, 10..20).await;
        let named = plan(&pool, Some(&[17, 12]), 100).await;
        assert_eq!(keys(&named.documents), [17, 12]);
        assert_eq!((named.counts.left, named.counts.chosen), (0, 2));
        assert!(named.not_read.is_empty() && named.code.is_empty());

        // `settle` for one of two rows that say too much.
        for n in [12, 13] {
            read(&pool, document(n, n)).await;
            let aql = format!("UPDATE @key WITH {{state: \"drifted\"}} IN {FILES}");
            rows(&pool, &aql, json!({"key": key(n)})).await;
        }
        let only = [key(12)];
        assert_eq!(reading::settle(&pool, Some(&only)).await.unwrap(), 1);
        assert_eq!(state(&pool, 12).await, "current");
        assert_eq!(state(&pool, 13).await, "drifted");
        assert_eq!(reading::settle(&pool, None).await.unwrap(), 1);

        // Each named file that is not read is named, in the order it was given.
        let keys = [key(12), key(1), key(99), key(14)];
        let (read, not_read) = reading::named(&pool, &keys, None).await.unwrap();
        assert_eq!(read, [key(14)]);
        let not = |n, reason| NotRead {
            key: key(n),
            reason,
        };
        assert_eq!(
            not_read,
            [
                not(12, "current"),
                not(1, "not_mapped"),
                not(99, "not_mapped")
            ]
        );
    })
    .await;
}

#[tokio::test]
async fn a_named_code_file_has_only_read_files_as_context() {
    with_home("read_context", |pool| async move {
        applied(
            &pool,
            vec![
                add(1, "root", "app", folder(1, true)),
                add(10, &key(1), "a.py", file(10)),
                add(11, &key(1), "b.py", file(11)),
                add(12, &key(1), "c.py", file(12)),
            ],
        )
        .await;
        choose(&pool, &[&key(1)]).await;
        kept(&pool, [10, 11, 12]).await;
        read(&pool, code(10, 10, 1, &["a.py"])).await;
        let named = plan(&pool, Some(&[11]), 100).await;
        assert_eq!(keys(&named.code[0].files), [11]);
        assert_eq!(keys(&named.code[0].context), [10]);
        assert_eq!(named.counts.left, 0);

        // Both together count, and a root too large alone fails.
        let small = plan(&pool, Some(&[11]), 1).await;
        assert!(small.code.is_empty());
        assert_eq!(small.failed[0].reason, "root_too_large");

        // Read again on request, and not its own context.
        let which = Which {
            only: Some(vec![key(10)]),
            older_than: Some("2999-01-01T00:00:00.000000000Z".into()),
        };
        let again = reading::plan(&pool, &which, None).await.unwrap();
        assert_eq!(keys(&again.code[0].files), [10]);
        assert!(again.code[0].context.is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_full_job_leaves_the_rest() {
    with_home("read_full", |pool| async move {
        let mut ops = vec![
            add(1, "root", "app", folder(1, true)),
            add(3, "root", "Papers", folder(3, false)),
        ];
        for n in 10..13 {
            ops.push(add(n, &key(1), &format!("m{n}.py"), file(n)));
        }
        for n in 20..25 {
            ops.push(add(n, &key(3), &format!("{n}.md"), file(n)));
        }
        applied(&pool, ops).await;
        choose(&pool, &["root"]).await;
        kept(&pool, (10..13).chain(20..25)).await;

        let first = plan(&pool, None, 5).await;
        assert_eq!(keys(&first.code[0].files), [10, 11, 12]);
        assert_eq!(keys(&first.documents), [20, 21]);
        assert_eq!(first.counts.left, 3);
        for n in 10..13 {
            read(&pool, code(n, n, 1, &[&format!("m{n}.py")])).await;
        }
        for n in [20, 21] {
            read(&pool, document(n, n)).await;
        }
        let second = plan(&pool, None, 5).await;
        assert!(second.code.is_empty(), "{:?}", second.code);
        assert_eq!(keys(&second.documents), [22, 23, 24]);
        assert_eq!(second.counts.left, 0);
    })
    .await;
}

#[tokio::test]
async fn a_file_that_left_the_map_during_the_read_leaves_no_reading() {
    with_home("read_left", |pool| async move {
        home_with_code_and_papers(&pool).await;
        assert_eq!(keys(&plan(&pool, None, 100).await.documents), [20]);
        // Nothing was read from it yet, so its row goes with it.
        applied(&pool, vec![json!({"op": "gone", "key": key(20)})]).await;
        let recorded = reading::record(&pool, document(20, 20)).await.unwrap();
        assert_eq!(recorded, Recorded::LeftTheMap);
        assert!(all(&pool, READING).await.is_empty());
        let refused = reading::intend(&pool, &[document(20, 20), document(10, 10)]).await;
        assert_eq!(refused.unwrap(), [(key(20), Recorded::LeftTheMap)].into());
        assert_eq!(all(&pool, READING).await.len(), 1);
    })
    .await;
}

#[tokio::test]
async fn a_record_with_another_id_keeps_the_old_one_on_the_edge() {
    with_home("read_moved", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let (before, after) = (
            code(11, 11, 1, &["src", "lib.py"]),
            code(11, 11, 1, &["lib.py"]),
        );
        let planned = reading::intend(&pool, std::slice::from_ref(&before)).await;
        assert!(planned.unwrap().is_empty());
        let edge = get(&pool, READING, &key(11)).await;
        assert_eq!(
            (&edge["_to"], &edge["hash"]),
            (&json!(before.to), &Value::Null)
        );
        // It is no reading yet, and the state says so.
        assert_eq!(reading::settle(&pool, None).await.unwrap(), 0);
        assert_eq!(state(&pool, 11).await, "mapped");
        read(&pool, before.clone()).await;
        let edge = get(&pool, READING, &key(11)).await;
        assert_eq!(edge["hash"], hash(11));
        assert_eq!(edge["_from"], format!("{FILES}/{}", key(11)));
        assert_eq!(edge["root"], key(1));

        let moved = json!({"op": "move", "key": key(11), "parent": key(1), "name": "lib.py"});
        applied(&pool, vec![moved]).await;
        let again = plan(&pool, None, 100).await;
        assert_eq!(keys(&again.code[0].files), [10, 11]);
        // Said before it is stored, and the reading that is there stays on the edge.
        reading::intend(&pool, std::slice::from_ref(&after))
            .await
            .unwrap();
        let edge = get(&pool, READING, &key(11)).await;
        assert_eq!(
            (&edge["_to"], &edge["next"]),
            (&json!(before.to), &json!(after.to))
        );
        read(&pool, after.clone()).await;
        let edge = get(&pool, READING, &key(11)).await;
        assert_eq!(edge["_to"], after.to);
        assert_eq!(edge["old"], json!([before.to]));
        assert!(edge["next"].is_null());
        // The code row says whose reading it is.
        let row = get(&pool, "codebase_files", after.to.split_once('/').unwrap().1).await;
        assert_eq!(row["home_file"], key(11));
    })
    .await;
}

#[tokio::test]
async fn a_touched_file_is_current_again_without_a_read() {
    with_home("read_touched", |pool| async move {
        home_with_code_and_papers(&pool).await;
        read(&pool, document(20, 20)).await;
        let mut touched = file(20);
        touched["mtime"] = json!(T2);
        let change = json!({"op": "change", "key": key(20), "node": touched});
        applied(&pool, vec![change]).await;
        assert_eq!(state(&pool, 20).await, "drifted");
        assert_eq!(plan(&pool, None, 100).await.counts.needs_bytes, 1);
        kept(&pool, [20]).await;
        assert_eq!(reading::settle(&pool, None).await.unwrap(), 1);
        assert_eq!(state(&pool, 20).await, "current");
        assert!(plan(&pool, None, 100).await.documents.is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_gone_file_that_is_read_stays_gone() {
    with_home("read_gone", |pool| async move {
        home_with_code_and_papers(&pool).await;
        read(&pool, document(20, 20)).await;
        applied(&pool, vec![json!({"op": "gone", "key": key(20)})]).await;
        assert_eq!(state(&pool, 20).await, "gone");
        let recorded = reading::record(&pool, document(20, 21)).await.unwrap();
        assert_eq!(recorded, Recorded::Drifted);
        assert_eq!(get(&pool, READING, &key(20)).await["hash"], hash(21));
        assert_eq!(state(&pool, 20).await, "gone");
        assert_eq!(reading::settle(&pool, None).await.unwrap(), 0);
        // The map itself is untouched by all of it.
        assert_eq!(all(&pool, FOLDERS).await.len(), 4);
        assert_eq!(all(&pool, CONTAINS).await.len(), 7);
    })
    .await;
}

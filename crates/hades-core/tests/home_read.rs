//! What a read of the chosen files takes and records, against a real server, one
//! fresh database per test (g13 step 3). Use a separate ArangoDB server;
//! ARANGO_TESTS=1 makes prerequisites strict.
use std::future::Future;
use std::os::unix::fs::PermissionsExt;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use hades_core::HadesConfig;
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoPool, crud, keys as db_keys};
use hades_core::dispatch::HandlerError;
use hades_core::home::{
    self,
    choice::{Choice, Rule},
    fault::Fault,
    files::{FileLimits, UserFiles},
    links::{self, Tried},
    model::{ApplyParams, ChooseParams, ForgetParams, IngestParams, PutParams, Unchoose},
    reading::{self, NotRead, ReadPlan, Reading, Recorded, ToRead, Which},
};
use hades_core::schema_apply::{self, ApplyOptions, SchemaFile};
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_core::workspace::event_hash;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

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

/// The front end knew the file again by the hash of its bytes, and says so with a
/// `back` that names the new place.
#[tokio::test]
async fn a_file_that_came_back_elsewhere_is_current_without_a_read() {
    with_home("read_returned", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let (_dir, files) = user_files(&pool);
        let bytes = b"a paper";
        let sha256: String = Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let reading = Reading {
            hash: sha256.clone(),
            ..document(20, 20)
        };
        read(&pool, reading).await;
        applied(&pool, vec![went(20)]).await;
        assert_eq!(state(&pool, 20).await, "gone");
        let id = format!("documents/{}", key(20));
        let before = get(&pool, "documents", &key(20)).await;

        let mut node = file(99);
        (node["size"], node["mtime"]) = (json!(bytes.len()), json!(T2));
        let back = |parent: String, name: &str| {
            json!({"op": "back", "key": key(20), "parent": parent, "name": name, "node": node})
        };
        applied(&pool, vec![back(key(1), "moved.md")]).await;
        assert_eq!(state(&pool, 20).await, "drifted");
        let edge = get(&pool, CONTAINS, &key(20)).await;
        assert_eq!(edge["_from"], format!("{FOLDERS}/{}", key(1)));

        let put = PutParams {
            key: key(20),
            sha256,
            size: bytes.len() as u64,
            mtime: T2.into(),
            offset: Some(0),
            data: Some(STANDARD.encode(bytes)),
            files: Some(files.clone()),
        };
        assert_eq!(home::put(&pool, put).await.unwrap()["held"], true);
        reading::settle(&pool, None).await.unwrap();
        assert_eq!(state(&pool, 20).await, "current");
        assert!(plan(&pool, None, 100).await.documents.is_empty());
        assert_eq!(get(&pool, "documents", &key(20)).await, before, "{id}");
        assert_eq!(get(&pool, READING, &key(20)).await["_to"], id);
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

/// The user's folder for these databases, in a files dir of the test's own.
fn user_files(pool: &ArangoPool) -> (tempfile::TempDir, UserFiles) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
    let limits = FileLimits {
        max_file: 1 << 20,
        max_user: 1 << 20,
        reserve: 0,
    };
    let files = UserFiles::for_database(dir.path(), pool.database(), limits).unwrap();
    (dir, files)
}

/// Ask for a read. A child that this starts is this test program with an option it
/// does not know, so it ends at once and reads nothing.
async fn ask(pool: &ArangoPool, files: &UserFiles, params: Value) -> Result<Value, HandlerError> {
    let mut config = HadesConfig::default();
    config.database.name = Some(pool.database().into());
    let mut params: IngestParams = serde_json::from_value(params).unwrap();
    params.user_files = Some(files.clone());
    home::ingest(pool, &config, params).await
}

/// Every row of every collection of the user's.
async fn dump(pool: &ArangoPool) -> Vec<(String, Vec<Value>)> {
    let names = "FOR c IN COLLECTIONS() FILTER !STARTS_WITH(c.name, \"_\") \
                   SORT c.name RETURN c.name";
    let mut dump = Vec::new();
    for name in rows(pool, names, json!({})).await {
        let name = name.as_str().unwrap().to_owned();
        let held = all(pool, &name).await;
        dump.push((name, held));
    }
    dump
}

async fn jobs(pool: &ArangoPool) -> usize {
    let there = "RETURN LENGTH(FOR c IN COLLECTIONS() FILTER c.name == \"hades_ingest_jobs\" \
                   RETURN 1)";
    if rows(pool, there, json!({})).await == [json!(0)] {
        return 0;
    }
    all(pool, "hades_ingest_jobs").await.len()
}

#[tokio::test]
async fn a_dry_run_writes_nothing() {
    with_home("read_dry", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let (dir, files) = user_files(&pool);
        let before = dump(&pool).await;
        let all_files = ask(&pool, &files, json!({"dry_run": true})).await.unwrap();
        assert_eq!(all_files["counts"]["documents"], 1, "{all_files}");
        assert_eq!(all_files["counts"]["code_files"], 2, "{all_files}");
        assert_eq!(all_files["counts"]["complete"], true, "{all_files}");
        assert!(all_files.get("not_read").is_none(), "{all_files}");
        let params = json!({"dry_run": true, "files": [key(20), key(12)]});
        let named = ask(&pool, &files, params).await.unwrap();
        assert_eq!(named["counts"]["documents"], 1, "{named}");
        assert_eq!(named["counts"]["code_files"], 0, "{named}");
        assert_eq!(
            named["not_read"],
            json!([{"key": key(12), "reason": "unrouted"}])
        );
        assert_eq!(dump(&pool).await, before);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    })
    .await;
}

#[tokio::test]
async fn each_file_that_is_not_read_is_named() {
    with_home("read_reasons", |pool| async move {
        let mut link = file(12);
        link["link"] = json!(true);
        applied(
            &pool,
            vec![
                add(1, "root", "Papers", folder(1, false)),
                add(10, &key(1), "read.md", file(10)),
                add(11, &key(1), "gone.md", file(11)),
                add(12, &key(1), "link.md", link),
                add(13, &key(1), "data.xyz", file(13)),
                add(14, &key(1), "new.md", file(14)),
                add(15, &key(1), "current.md", file(15)),
                add(16, "root", "other.md", file(16)),
            ],
        )
        .await;
        choose(&pool, &[&key(1)]).await;
        kept(&pool, [10, 11, 15]).await;
        for n in [11, 15] {
            read(&pool, document(n, n)).await;
        }
        applied(&pool, vec![json!({"op": "gone", "key": key(11)})]).await;
        let (_dir, files) = user_files(&pool);
        let asked: Vec<String> = [99, 11, 16, 12, 13, 14, 15, 10].map(key).to_vec();
        let reply = ask(&pool, &files, json!({"files": asked})).await.unwrap();
        assert!(reply["job_id"].is_string(), "{reply}");
        let not = |n, reason| json!({"key": key(n), "reason": reason});
        assert_eq!(
            reply["not_read"],
            json!([
                not(99, "not_mapped"),
                not(11, "gone"),
                not(16, "not_chosen"),
                not(12, "not_taken"),
                not(13, "unrouted"),
                not(14, "needs_bytes"),
                not(15, "current"),
            ])
        );
        let job = get(
            &pool,
            "hades_ingest_jobs",
            reply["job_id"].as_str().unwrap(),
        )
        .await;
        assert_eq!(job["files"], json!([key(10)]));
    })
    .await;
}

#[tokio::test]
async fn nothing_to_read_starts_no_job() {
    with_home("read_nothing", |pool| async move {
        home_with_code_and_papers(&pool).await;
        read(&pool, document(20, 20)).await;
        let (_dir, files) = user_files(&pool);
        // Also while another read runs, which this one does not have to wait for.
        let running = files.read_lock().unwrap().expect("nothing reads");
        let named = json!({"files": [key(20)]});
        let reply = ask(&pool, &files, named.clone()).await.unwrap();
        assert_eq!(
            reply,
            json!({
                "job_id": null, "status": "nothing_to_read", "database": pool.database(),
                "not_read": [{"key": key(20), "reason": "current"}],
            })
        );
        assert_eq!(jobs(&pool).await, 0);
        let refused = ask(&pool, &files, json!({})).await.unwrap_err();
        assert_eq!(
            refused.to_string(),
            "busy: a read of this user's chosen files is running"
        );
        assert_eq!(jobs(&pool).await, 0);
        drop(running);

        // With a time, a reading that is older is made again.
        let mut again = named;
        again["older_than"] = json!("2999-01-01T00:00:00.000000000Z");
        let reply = ask(&pool, &files, again).await.unwrap();
        assert!(reply["job_id"].is_string(), "{reply}");
        assert_eq!(reply["not_read"], json!([]));
    })
    .await;
}

#[tokio::test]
async fn the_counts_name_100_extensions_and_other() {
    with_home("read_extensions", |pool| async move {
        let mut ops = vec![add(1, "root", "app", folder(1, true))];
        for n in 0..103 {
            ops.push(add(100 + n, &key(1), &format!("f.x{n:03}"), file(100 + n)));
        }
        applied(&pool, ops).await;
        choose(&pool, &[&key(1)]).await;
        let (_dir, files) = user_files(&pool);
        let reply = ask(&pool, &files, json!({"dry_run": true})).await.unwrap();
        let unrouted = reply["counts"]["unrouted"].as_object().unwrap();
        assert_eq!(unrouted.len(), 101, "{reply}");
        let told: u64 = unrouted.values().map(|n| n.as_u64().unwrap()).sum();
        assert_eq!((told, &unrouted["other"]), (103, &json!(3)));
    })
    .await;
}

#[tokio::test]
async fn a_dead_read_is_closed_and_does_not_block() {
    with_home("read_dead", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let (_dir, files) = user_files(&pool);
        let dead = "0d".repeat(16);
        let row = json!({
            "_key": dead, "kind": "home", "status": "running", "owner_instance": "another",
            "database": pool.database(),
        });
        crud::create_collection(&pool, "hades_ingest_jobs", Some(2))
            .await
            .unwrap();
        crud::insert_document(&pool, "hades_ingest_jobs", &row)
            .await
            .unwrap();
        drop(files.open_view(&dead).unwrap());
        // By its name: the empty file of the read lock lies beside it and stays.
        let tree = files.home().with_file_name(format!("view-{dead}"));
        assert!(tree.is_dir());
        let reply = ask(&pool, &files, json!({})).await.unwrap();
        assert!(reply["job_id"].is_string(), "{reply}");
        let closed = get(&pool, "hades_ingest_jobs", &dead).await;
        assert_eq!(closed["status"], "failed", "{closed}");
        assert!(!tree.exists());
        assert_eq!(jobs(&pool).await, 2);
    })
    .await;
}

// What the user's settings take back

/// Send a batch with the user's folder, as the endpoint does.
async fn sent(pool: &ArangoPool, files: &UserFiles, ops: Vec<Value>) -> Value {
    let revision = home::revision(pool).await.unwrap();
    let mut params: ApplyParams =
        serde_json::from_value(json!({"revision": revision, "ops": ops})).unwrap();
    params.files = Some(files.clone());
    home::apply(pool, params).await.unwrap()
}

fn taken_back(n: u32) -> Value {
    json!({"op": "gone", "key": key(n), "reason": "private"})
}

/// The document and the code file as the pipelines leave them, with their parts, and
/// a document of somebody else.
async fn store_with_parts(pool: &ArangoPool) -> String {
    let code_id = code(10, 10, 1, &["main.py"]).to;
    let code_key = code_id.split_once('/').unwrap().1.to_owned();
    let symbol = db_keys::symbol_key(&code_key, "Payroll::next", 3);
    let chunk = db_keys::chunk_key(&code_key, 0);
    for (collection, row) in [
        ("documents", json!({"_key": key(20), "source": "home_map"})),
        ("documents", json!({"_key": "paper", "title": "Mine"})),
        (
            "codebase_files",
            json!({"_key": code_key, "ingest_root": key(1), "home_file": key(10)}),
        ),
        (
            "chunks",
            json!({"_key": "c20", "parent_key": key(20), "text": "secret"}),
        ),
        (
            "chunks",
            json!({"_key": "c_paper", "parent_key": "paper", "text": "mine"}),
        ),
        (
            "embeddings",
            json!({"_key": "e20", "parent_key": key(20), "chunk_key": "c20"}),
        ),
        (
            "codebase_symbols",
            json!({"_key": symbol, "file_key": code_key}),
        ),
        (
            "codebase_chunks",
            json!({"_key": chunk, "file_key": code_key}),
        ),
        (
            "codebase_embeddings",
            json!({"_key": "v10", "file_key": code_key, "chunk_key": chunk}),
        ),
    ] {
        let kind = crud::create_collection(pool, collection, Some(2)).await;
        drop(kind);
        crud::insert_documents(pool, collection, &[row], true)
            .await
            .unwrap();
    }
    crud::create_collection(pool, "cites", Some(3))
        .await
        .unwrap();
    let links = [
        json!({"_key": "to_document", "_from": "documents/paper", "_to": format!("documents/{}", key(20))}),
        json!({"_key": "to_symbol", "_from": "documents/paper", "_to": format!("codebase_symbols/{symbol}"), "note": "mine"}),
        json!({"_key": "elsewhere", "_from": "documents/paper", "_to": "documents/paper"}),
    ];
    crud::insert_documents(pool, "cites", &links, false)
        .await
        .unwrap();
    code_id
}

/// The rows and readings of `app` (1) and `Papers` (3), one of them deleted before.
async fn read_with_parts(pool: &ArangoPool) -> String {
    home_with_code_and_papers(pool).await;
    for one in [document(20, 20), code(10, 10, 1, &["main.py"])] {
        assert!(
            reading::intend(pool, std::slice::from_ref(&one))
                .await
                .unwrap()
                .is_empty()
        );
        store(pool, &one.to).await;
        reading::record(pool, one).await.unwrap();
    }
    store_with_parts(pool).await
}

#[tokio::test]
async fn what_the_settings_take_back_leaves_no_row_and_no_text() {
    with_home("read_private", |pool| async move {
        let code_id = read_with_parts(&pool).await;
        let (_dir, files) = user_files(&pool);
        // Deleted first: the reading stays, and so does the name.
        let gone = json!({"op": "gone", "key": key(20)});
        let reply = sent(&pool, &files, vec![gone]).await;
        assert!(reply.get("withheld").is_none(), "{reply}");
        assert_eq!(state(&pool, 20).await, "gone");
        assert_ne!(get(&pool, "documents", &key(20)).await, Value::Null);

        let ops = [20, 3, 10, 11, 2, 12, 1].map(taken_back).to_vec();
        let reply = sent(&pool, &files, ops).await;
        assert_eq!(
            reply["withheld"],
            json!({"rows": 7, "readings": 2, "links_cut": 2})
        );
        // The one that was gone before is not counted as going now.
        assert_eq!(reply["applied"]["gone"], 6, "{reply}");
        assert!(reply.get("readings_left").is_none(), "{reply}");

        assert!(all(&pool, FILES).await.is_empty());
        assert!(all(&pool, READING).await.is_empty());
        assert!(all(&pool, CONTAINS).await.is_empty());
        for collection in [
            "embeddings",
            "codebase_files",
            "codebase_symbols",
            "codebase_chunks",
            "codebase_embeddings",
        ] {
            assert!(all(&pool, collection).await.is_empty(), "{collection}");
        }
        let left = |rows: Vec<Value>| -> Vec<Value> {
            rows.into_iter().map(|row| row["_key"].clone()).collect()
        };
        // Somebody's own rows, and the links that were made by hand.
        assert_eq!(left(all(&pool, "documents").await), ["paper"]);
        assert_eq!(left(all(&pool, "chunks").await), ["c_paper"]);
        assert_eq!(all(&pool, "cites").await.len(), 3);
        let link = get(&pool, "cites", "to_symbol").await;
        assert_eq!(
            (&link["_from"], &link["note"]),
            (&json!("documents/paper"), &json!("mine"))
        );
        let end = link["_to"].as_str().unwrap();
        let new = end.strip_prefix("codebase_symbols/removed_");
        assert_eq!(new.map(str::len), Some(32), "{end}");
        assert_no_name(&pool, &["Papers", "a.md", "secret", &code_id]).await;
    })
    .await;
}

/// No row of the database has one of these texts, or what the key of a code row or a
/// symbol holds of `main.py`.
async fn assert_no_name(pool: &ArangoPool, more: &[&str]) {
    for (name, rows) in dump(pool).await {
        let text = json!(rows).to_string();
        for hidden in ["main.py", "main_py", "Payroll"].iter().chain(more) {
            assert!(!text.contains(hidden), "{name} has {hidden}: {text}");
        }
    }
}

/// The key of a code row holds a part of the file's name, and rows that somebody made
/// hold that key. They all stay, without the name.
#[tokio::test]
async fn rows_that_somebody_made_about_a_private_file_lose_its_name() {
    with_home("read_private_names", |pool| async move {
        let code_id = read_with_parts(&pool).await;
        let (_dir, files) = user_files(&pool);
        let code_key = code_id.split_once('/').unwrap().1;
        let symbol = db_keys::symbol_key(code_key, "Payroll::next", 3);
        let link_key = db_keys::compliance_edge_key("codebase_symbols", &symbol, "CS_01");
        assert!(link_key.contains("main_py") && !link_key.contains(code_key));
        // Gone since an edit, so no row tells of it.
        let earlier = db_keys::symbol_key(code_key, "Payroll::first", 9);
        for (collection, kind, row) in [
            (
                "compliance_edges",
                3,
                // As `hades link` makes it, which cuts the key of the end in the middle.
                json!({"_key": link_key,
                    "_from": format!("codebase_symbols/{symbol}"), "_to": "smell_specs/CS_01",
                    "summary": "kept"}),
            ),
            (
                "cites",
                3,
                json!({"_key": "to_earlier", "_from": "documents/paper",
                    "_to": format!("codebase_symbols/{earlier}")}),
            ),
            // An agent can write any field, also one that is named like the file.
            (
                "cites",
                3,
                json!({"_key": "by_field", "_from": "documents/paper", "_to": "documents/paper",
                    code_key: "kept"}),
            ),
            (
                "hades_ws_entries",
                2,
                json!({"_key": "of_link", "workspace": "w",
                    "target": format!("compliance_edges/{link_key}")}),
            ),
            (
                "codebase_calls_edges",
                3,
                json!({"_key": "of_another", "_from": "codebase_symbols/other",
                    "_to": format!("codebase_symbols/{earlier}")}),
            ),
            (
                "codebase_calls_edges",
                3,
                json!({"_key": "elsewhere", "_from": "codebase_symbols/other",
                    "_to": "codebase_symbols/another"}),
            ),
            (
                "hades_ws_entries",
                2,
                json!({"_key": "e", "workspace": "w", "target": code_id, "note": "kept"}),
            ),
            (
                "hades_ws_workspaces",
                2,
                json!({"_key": "w", "name": "kept", "last_event_hash": ""}),
            ),
            (
                "hades_reading_sessions",
                2,
                json!({"_key": "s", "state": {"title": "kept", "last_event_hash": "",
                    "proposals": {"p": {"draft": {"to": format!("codebase_symbols/{symbol}")}}}}}),
            ),
        ] {
            drop(crud::create_collection(&pool, collection, Some(kind)).await);
            crud::insert_document(&pool, collection, &row)
                .await
                .unwrap();
        }
        // Two logs of 120 events, and one event of each names the file.
        for (events, of, heads, last) in [
            (
                "hades_ws_events",
                "workspace",
                "hades_ws_workspaces",
                "last_event_hash",
            ),
            (
                "hades_reading_events",
                "session",
                "hades_reading_sessions",
                "state",
            ),
        ] {
            crud::create_collection(&pool, events, Some(2))
                .await
                .unwrap();
            let which = if of == "workspace" { "w" } else { "s" };
            let (mut rows_of, mut before) = (Vec::new(), String::new());
            for n in 1..=120 {
                let target = if n == 60 { &code_id } else { "documents/paper" };
                let mut event = json!({"_key": format!("{n}"), "sequence": n, "request_hash": "h",
                    "request": {"target": target}, "previous_hash": before});
                event[of] = json!(which);
                before = event_hash(&event);
                event["event_hash"] = json!(before);
                rows_of.push(event);
            }
            crud::insert_documents(&pool, events, &rows_of, false)
                .await
                .unwrap();
            let head = match last {
                "state" => json!({"state": {"last_event_hash": before}}),
                _ => json!({"last_event_hash": before}),
            };
            let aql = "UPDATE @key WITH @head IN @@heads";
            rows(
                &pool,
                aql,
                json!({"key": which, "head": head, "@heads": heads}),
            )
            .await;
        }

        let reply = sent(&pool, &files, vec![taken_back(10)]).await;
        // The links to rows that were there: from `cites` and from `compliance_edges`.
        assert_eq!(reply["withheld"]["links_cut"], 2, "{reply}");
        assert!(reply.get("readings_left").is_none(), "{reply}");
        assert_no_name(&pool, &[]).await;

        let compliance = all(&pool, "compliance_edges").await;
        assert_eq!(compliance.len(), 1);
        assert_eq!(compliance[0]["summary"], "kept");
        assert_eq!(compliance[0]["_to"], "smell_specs/CS_01");
        let entry = get(&pool, "hades_ws_entries", "of_link").await;
        assert_eq!(entry["target"], compliance[0]["_id"]);
        assert_eq!(all(&pool, "cites").await.len(), 5);
        let by_field = get(&pool, "cites", "by_field").await;
        assert_eq!(by_field.as_object().unwrap().len(), 6, "{by_field}");
        let calls = all(&pool, "codebase_calls_edges").await;
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0]["_key"], "elsewhere");
        let entry = get(&pool, "hades_ws_entries", "e").await;
        assert_eq!(entry["note"], "kept");
        let target = entry["target"].as_str().unwrap();
        assert!(target.starts_with("codebase_files/removed_"), "{target}");
        for (events, head, last) in [
            (
                "hades_ws_events",
                ("hades_ws_workspaces", "w"),
                "/last_event_hash",
            ),
            (
                "hades_reading_events",
                ("hades_reading_sessions", "s"),
                "/state/last_event_hash",
            ),
        ] {
            let aql = "FOR e IN @@events SORT e.sequence RETURN e";
            let log = rows(&pool, aql, json!({"@events": events})).await;
            assert_eq!(log.len(), 120);
            let mut before = json!("");
            for event in &log {
                assert_eq!(event["previous_hash"], before, "{event}");
                assert_eq!(event["event_hash"], event_hash(event), "{event}");
                assert_eq!(event["names_removed"] == true, event["sequence"] == 60);
                before = event["event_hash"].clone();
            }
            let head = get(&pool, head.0, head.1).await;
            assert_eq!(head.pointer(last), Some(&before), "{head}");
            assert!(head.to_string().contains("kept"), "{head}");
        }
    })
    .await;
}

/// A workspace write or decision of the person who owns the database.
async fn try_of_person(
    pool: &ArangoPool,
    request_id: &str,
    operation: Value,
) -> Result<Value, HandlerError> {
    use hades_core::workspace::{self, Caller, CallerRole, DecideRequest, WriteRequest};
    let caller = Some(Caller {
        name: "laptop".into(),
        role: CallerRole::Person,
        user: Some("laptop".into()),
    });
    let decision = matches!(
        operation["op"].as_str(),
        Some("commit" | "decline" | "retract")
    );
    let request = json!({"request_id": request_id, "operation": operation});
    if decision {
        let mut request: DecideRequest = serde_json::from_value(request).unwrap();
        request.caller = caller;
        workspace::decide(pool, request).await
    } else {
        let mut request: WriteRequest = serde_json::from_value(request).unwrap();
        request.caller = caller;
        workspace::write(pool, request).await
    }
}

async fn of_person(pool: &ArangoPool, request_id: &str, operation: Value) -> Value {
    try_of_person(pool, request_id, operation).await.unwrap()
}

/// A forget renames the key of a code file in workspace rows (g8). A commit compares
/// each copy of the evidence with the live entry, so both get the same new key: a
/// pending proposal is still committed, and a committed one is still retracted. The
/// note that a commit wrote holds a copy too, and it loses the name with them.
#[tokio::test]
async fn a_forget_leaves_proposals_that_can_be_decided() {
    with_home("read_forget_proposals", |pool| async move {
        let code_id = read_with_parts(&pool).await;
        let created = of_person(&pool, "create", json!({"op": "create", "name": "n"})).await;
        let workspace = created["workspace"].as_str().unwrap().to_owned();
        let item = json!({"kind": "item", "target": code_id});
        let add = json!({"op": "add", "workspace": workspace, "entries": [item]});
        let added = of_person(&pool, "add", add).await;
        let entry = added["entries"][0]["id"].as_str().unwrap().to_owned();
        let propose = |link: &str| {
            json!({"op": "propose", "workspace": workspace, "draft": {
                "kind": "node", "label": "Claim", "evidence": [entry],
                "links": [{"to": link, "relation": "found_in"}],
            }})
        };
        let done = of_person(&pool, "p1", propose(&code_id)).await;
        let done = done["proposal"].as_str().unwrap().to_owned();
        let commit = json!({"op": "commit", "proposal": done, "revision": 1});
        of_person(&pool, "c1", commit).await;
        // Its link ends at a row that stays: a commit refuses an end that is gone.
        let waits = of_person(&pool, "p2", propose("documents/paper")).await;
        let waits = waits["proposal"].as_str().unwrap().to_owned();

        applied(&pool, vec![json!({"op": "gone", "key": key(10)})]).await;
        let (_dir, files) = user_files(&pool);
        let params: ForgetParams = serde_json::from_value(json!({"with_links": true})).unwrap();
        let params = ForgetParams {
            files: Some(files),
            ..params
        };
        let reply = home::forget(&pool, params).await.unwrap();
        assert_eq!(reply["removed"], 1, "{reply}");
        assert!(reply.get("names_left").is_none(), "{reply}");

        // The key was renamed, so this is not a forget that found nothing to do.
        let held = get(&pool, "hades_ws_entries", &entry).await;
        let target = held["target"].as_str().unwrap();
        assert!(target.starts_with("codebase_files/removed_"), "{target}");

        let commit = json!({"op": "commit", "proposal": waits, "revision": 1});
        of_person(&pool, "c2", commit).await;
        for name in [
            "hades_ws_entries",
            "hades_ws_events",
            "hades_ws_proposals",
            "notes_nodes",
            "notes_edges",
        ] {
            let text = json!(all(&pool, name).await).to_string();
            for hidden in ["main.py", "main_py", "Payroll"] {
                assert!(!text.contains(hidden), "{name} has {hidden}: {text}");
            }
        }
        for (request, proposal) in [("r1", &done), ("r2", &waits)] {
            let retract = json!({"op": "retract", "proposal": proposal, "revision": 1});
            of_person(&pool, request, retract).await;
        }
        assert!(all(&pool, "notes_nodes").await.is_empty());
        assert!(all(&pool, "notes_edges").await.is_empty());
    })
    .await;
}

/// A workspace with one pending note that cites and links the files of `targets`.
/// Returns the proposal's id.
async fn pending_note_about(pool: &ArangoPool, targets: &[&str]) -> String {
    let created = of_person(pool, "create", json!({"op": "create", "name": "n"})).await;
    let workspace = created["workspace"].as_str().unwrap().to_owned();
    let items: Vec<Value> = targets
        .iter()
        .map(|target| json!({"kind": "item", "target": target}))
        .collect();
    let add = json!({"op": "add", "workspace": workspace, "entries": items});
    let added = of_person(pool, "add", add).await;
    let entries: Vec<&Value> = added["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| &entry["id"])
        .collect();
    let draft = json!({"kind": "node", "label": "Claim", "evidence": entries,
        "links": [{"to": "documents/paper", "relation": "found_in"}]});
    let propose = json!({"op": "propose", "workspace": workspace, "draft": draft});
    let receipt = of_person(pool, "p1", propose).await;
    receipt["proposal"].as_str().unwrap().to_owned()
}

/// One forget over two files that a proposal cites renames both in the entries and in
/// the copies, so the proposal is still committed.
#[tokio::test]
async fn a_forget_of_two_files_leaves_one_proposal_that_cites_both() {
    with_home("read_forget_two", |pool| async move {
        let first = read_with_parts(&pool).await;
        read(&pool, code(11, 11, 1, &["src", "lib.py"])).await;
        let second = code(11, 11, 1, &["src", "lib.py"]).to;
        // A row that does not name its file is somebody else's, and a forget leaves it.
        let (files_of_code, second_key) = second.split_once('/').unwrap();
        let row = json!({"_key": second_key, "ingest_root": key(1), "home_file": key(11)});
        crud::insert_documents(&pool, files_of_code, &[row], true)
            .await
            .unwrap();
        let proposal = pending_note_about(&pool, &[&first, &second]).await;
        applied(&pool, vec![went(10), went(11)]).await;
        let (_dir, files) = user_files(&pool);

        let reply = forget(&pool, &files, json!({"with_links": true})).await;
        assert_eq!(reply["removed"], 2, "{reply}");
        assert!(reply.get("names_left").is_none(), "{reply}");
        let commit = json!({"op": "commit", "proposal": proposal, "revision": 1});
        of_person(&pool, "c1", commit).await;
        for name in ["hades_ws_entries", "hades_ws_proposals", "notes_nodes"] {
            let text = json!(all(&pool, name).await).to_string();
            assert!(
                !text.contains("main_py") && !text.contains("lib_py"),
                "{name}: {text}"
            );
        }
    })
    .await;
}

/// A forget that stops between the entries and the proposals. The entry has a new key and
/// the copy has the old one, so a commit is refused. The next forget takes the old key out
/// of the copy, but with another new key, so the commit is still refused. A revise takes a
/// new copy of the evidence, and that revision is committed.
#[tokio::test]
async fn a_forget_that_stops_at_the_proposals_leaves_one_to_revise() {
    with_home("read_forget_half", |pool| async move {
        let code_id = read_with_parts(&pool).await;
        let proposal = pending_note_about(&pool, &[&code_id]).await;
        applied(&pool, vec![went(10)]).await;
        let (_dir, files) = user_files(&pool);
        // No proposal can be written.
        let place = "collection/hades_ws_proposals/properties";
        let rule = json!({"level": "strict", "message": "stuck",
            "rule": {"properties": {"format": {"enum": [0]}}}});
        pool.writer()
            .put(place, &json!({"schema": rule}))
            .await
            .unwrap();

        let reply = forget(&pool, &files, json!({"with_links": true})).await;
        assert_eq!(reply["names_left"], true, "{reply}");
        let entries = json!(all(&pool, "hades_ws_entries").await).to_string();
        assert!(!entries.contains("main_py"), "{entries}");
        let held = json!(all(&pool, "hades_ws_proposals").await).to_string();
        assert!(held.contains("main_py"), "{held}");
        pool.writer()
            .put(place, &json!({"schema": null}))
            .await
            .unwrap();
        let commit = json!({"op": "commit", "proposal": proposal, "revision": 1});
        let refused = try_of_person(&pool, "c1", commit.clone())
            .await
            .unwrap_err()
            .to_string();
        assert!(refused.contains("changed after revision 1"), "{refused}");

        let again = forget(&pool, &files, json!({"with_links": true})).await;
        assert!(again.get("names_left").is_none(), "{again}");
        let held = json!(all(&pool, "hades_ws_proposals").await).to_string();
        assert!(!held.contains("main_py"), "{held}");
        let refused = try_of_person(&pool, "c2", commit).await.unwrap_err();
        let refused = refused.to_string();
        assert!(refused.contains("changed after revision 1"), "{refused}");

        // The same draft, so only the copy of the evidence is new.
        let row = all(&pool, "hades_ws_proposals").await.remove(0);
        let revise = json!({"op": "revise", "proposal": proposal, "revision": 1,
            "draft": row["draft"]});
        let revised = of_person(&pool, "v1", revise).await;
        assert_eq!(revised["revision"], 2, "{revised}");
        let commit = json!({"op": "commit", "proposal": proposal, "revision": 2});
        of_person(&pool, "c3", commit).await;
    })
    .await;
}

/// A row that cannot be rewritten: an event of a log says of which log it is, and this one
/// does not.
async fn stuck_event(pool: &ArangoPool, target: &str) {
    for (name, kind) in [("hades_ws_events", 2), ("hades_ws_workspaces", 2)] {
        drop(crud::create_collection(pool, name, Some(kind)).await);
    }
    let event = json!({"_key": "stuck", "sequence": 1, "request": {"target": target}});
    crud::insert_document(pool, "hades_ws_events", &event)
        .await
        .unwrap();
}

/// As the pipeline stores code rows, so that they count as rows of the map.
async fn rooted(pool: &ArangoPool) {
    let aql = "FOR f IN codebase_files UPDATE f WITH {ingest_root: @root} IN codebase_files";
    rows(pool, aql, json!({"root": key(1)})).await;
}

/// The text of every private file is out also when the name of one cannot be. Only that
/// file is tried again, and it says so until it went well.
#[tokio::test]
async fn a_name_that_cannot_go_keeps_no_text_and_no_other_name() {
    with_home("read_private_stuck", |pool| async move {
        let code_id = read_with_parts(&pool).await;
        read(&pool, code(11, 11, 1, &["src", "lib.py"])).await;
        rooted(&pool).await;
        let other = code(11, 11, 1, &["src", "lib.py"]).to;
        let link = json!({"_key": "to_other", "_from": "documents/paper", "_to": other});
        crud::insert_document(&pool, "cites", &link).await.unwrap();
        let (_dir, files) = user_files(&pool);
        stuck_event(&pool, &code_id).await;

        let reply = sent(&pool, &files, [10, 11, 20].map(taken_back).to_vec()).await;
        assert_eq!(reply["withheld"]["readings"], 3, "{reply}");
        assert_eq!(reply["names_left"], true, "{reply}");
        assert!(reply.get("readings_left").is_none(), "{reply}");
        for collection in ["codebase_files", "codebase_symbols", "codebase_chunks"] {
            assert!(all(&pool, collection).await.is_empty(), "{collection}");
        }
        assert_eq!(get(&pool, "documents", &key(20)).await, Value::Null);
        let cites = json!(all(&pool, "cites").await).to_string();
        assert!(
            !cites.contains("main_py") && !cites.contains("lib_py"),
            "{cites}"
        );
        let edges = all(&pool, READING).await;
        assert_eq!(edges.len(), 1, "{edges:?}");
        assert_eq!(
            (&edges[0]["_key"], &edges[0]["leaving"]),
            (&json!(key(10)), &json!(true))
        );

        assert!(home::reconcile_for_test(&pool, &files).await.is_err());
        rows(
            &pool,
            "UPDATE \"stuck\" WITH {workspace: \"w\"} IN hades_ws_events",
            json!({}),
        )
        .await;
        home::reconcile_for_test(&pool, &files).await.unwrap();
        assert!(all(&pool, READING).await.is_empty());
        assert_no_name(&pool, &["lib_py"]).await;
    })
    .await;
}

/// After a move the edge does not know the old place, so its name goes with the old row.
#[tokio::test]
async fn an_old_place_leaves_no_name_when_its_row_goes() {
    with_home("read_moved_name", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let old = code(10, 10, 1, &["main.py"]);
        read(&pool, old.clone()).await;
        let entry = json!({"_key": "e", "target": old.to, "note": "kept"});
        drop(crud::create_collection(&pool, "hades_ws_entries", Some(2)).await);
        crud::insert_document(&pool, "hades_ws_entries", &entry)
            .await
            .unwrap();
        stuck_event(&pool, &old.to).await;
        let moved = json!({"op": "move", "key": key(10), "parent": key(1), "name": "new.py"});
        applied(&pool, vec![moved]).await;
        read(&pool, code(10, 10, 1, &["new.py"])).await;

        rooted(&pool).await;
        // While the name is somewhere, the edge knows it.
        let left = links::purge_old(&pool, None, &mut Tried::default())
            .await
            .unwrap();
        assert!(left.names_left && left.kept_for_links == 0);
        assert_eq!(get(&pool, READING, &key(10)).await["old"], json!([old.to]));
        rows(&pool, "REMOVE \"stuck\" IN hades_ws_events", json!({})).await;
        let left = links::purge_old(&pool, None, &mut Tried::default())
            .await
            .unwrap();
        assert!(!left.names_left);
        assert_eq!(get(&pool, READING, &key(10)).await["old"], json!([]));
        assert_no_name(&pool, &[]).await;
        let entry = get(&pool, "hades_ws_entries", "e").await;
        assert_eq!(entry["note"], "kept");
    })
    .await;
}

/// The same for a file that is there and not chosen: its edge goes, and nothing knows the
/// old key when the file is made private later.
#[tokio::test]
async fn a_forgotten_file_that_is_not_chosen_leaves_no_name_in_links() {
    with_home("forget_not_chosen_name", |pool| async move {
        read_with_parts(&pool).await;
        let (_dir, files) = user_files(&pool);
        unchoose(&pool, &key(1)).await;
        let told = forget(&pool, &files, json!({"with_links": true})).await;
        assert_eq!(told["removed"], 1, "{told}");
        assert!(told.get("names_left").is_none(), "{told}");
        let cites = all(&pool, "cites").await;
        assert_eq!(cites.len(), 3);
        assert!(!json!(cites).to_string().contains("main_py"), "{cites:?}");
        assert_eq!(state(&pool, 10).await, "mapped");
    })
    .await;
}

/// Its text is out, so its state says so, also while a name of it is still somewhere. The
/// next reads take that out, and then nothing is left.
#[tokio::test]
async fn a_forgotten_file_whose_name_is_left_is_only_mapped() {
    with_home("forget_name_left", |pool| async move {
        let code_id = read_with_parts(&pool).await;
        rooted(&pool).await;
        stuck_event(&pool, &code_id).await;
        let (_dir, files) = user_files(&pool);
        assert_eq!(state(&pool, 10).await, "current");
        unchoose(&pool, &key(1)).await;
        let told = forget(&pool, &files, json!({"with_links": true})).await;
        assert_eq!(told["names_left"], true, "{told}");
        assert_eq!(state(&pool, 10).await, "mapped");
        reading::settle(&pool, None).await.unwrap();
        assert_eq!(state(&pool, 10).await, "mapped");
        let edge = get(&pool, READING, &key(10)).await;
        assert_eq!(
            (&edge["hash"], &edge["old"]),
            (&Value::Null, &json!([code_id]))
        );

        let purge = async || {
            let left = links::purge_old(&pool, None, &mut Tried::default()).await;
            links::drop_empty(&pool).await.unwrap();
            left.unwrap().names_left
        };
        assert!(purge().await);
        assert_eq!(get(&pool, READING, &key(10)).await["old"], json!([code_id]));
        rows(&pool, "REMOVE \"stuck\" IN hades_ws_events", json!({})).await;
        assert!(!purge().await);
        assert_eq!(get(&pool, READING, &key(10)).await, Value::Null);
        assert_eq!(state(&pool, 10).await, "mapped");
    })
    .await;
}

/// A proposal that cannot be written holds the old id of a link. Then the link keeps its
/// key, and so an entry must keep that id too.
#[tokio::test]
async fn no_entry_gets_the_new_id_of_a_link_that_stays() {
    with_home("read_link_waits", |pool| async move {
        let code_id = read_with_parts(&pool).await;
        rooted(&pool).await;
        let (_dir, files) = user_files(&pool);
        let (waits, moves) = ("cites/waits-f2_main_py", "cites/moves-f2_main_py");
        for (collection, kind, row) in [
            (
                "cites",
                3,
                json!({"_key": "waits-f2_main_py", "_from": "documents/paper", "_to": code_id}),
            ),
            (
                "cites",
                3,
                json!({"_key": "moves-f2_main_py", "_from": "documents/paper", "_to": code_id}),
            ),
            ("hades_ws_entries", 2, json!({"_key": "a", "target": waits})),
            ("hades_ws_entries", 2, json!({"_key": "b", "target": moves})),
            (
                "hades_ws_proposals",
                2,
                json!({"_key": "stuck", "target": waits}),
            ),
            (
                "hades_ws_proposals",
                2,
                json!({"_key": "free", "target": moves}),
            ),
        ] {
            drop(crud::create_collection(&pool, collection, Some(kind)).await);
            crud::insert_document(&pool, collection, &row)
                .await
                .unwrap();
        }
        // No row that names the first link can be written.
        let schema = |rule: Value| json!({"schema": rule});
        let rule = json!({"level": "strict", "message": "stuck",
            "rule": {"properties": {"target": {"not": {"pattern": "waits"}}}}});
        let place = "collection/hades_ws_proposals/properties";
        // Its new id holds `waits-` too.
        pool.writer().put(place, &schema(rule)).await.unwrap();

        let reply = sent(&pool, &files, vec![taken_back(10)]).await;
        assert_eq!(reply["names_left"], true, "{reply}");
        let link = get(&pool, "cites", "waits-f2_main_py").await;
        assert_eq!(link["_to"], json!(code_id), "{link}");
        assert_eq!(get(&pool, "hades_ws_entries", "a").await["target"], waits);
        // The other link does not wait for it.
        assert_eq!(get(&pool, "cites", "moves-f2_main_py").await, Value::Null);
        let moved = get(&pool, "hades_ws_entries", "b").await["target"].clone();
        assert!(
            moved.as_str().unwrap().starts_with("cites/moves-removed_"),
            "{moved}"
        );
        assert_eq!(
            get(&pool, "hades_ws_proposals", "free").await["target"],
            moved
        );

        pool.writer()
            .put(place, &schema(Value::Null))
            .await
            .unwrap();
        home::reconcile_for_test(&pool, &files).await.unwrap();
        let moved = get(&pool, "hades_ws_entries", "a").await["target"].clone();
        let key = moved.as_str().unwrap().strip_prefix("cites/").unwrap();
        assert!(key.starts_with("waits-removed_"), "{moved}");
        assert!(get(&pool, "cites", key).await.is_object());
        assert_eq!(
            get(&pool, "hades_ws_proposals", "stuck").await["target"],
            moved
        );
        assert_no_name(&pool, &[]).await;
    })
    .await;
}

/// Another project has a file at the same place, and somebody's links are named after the
/// place. Not one byte of what is about the other file changes. And a run that stopped
/// before the links is finished by the next one, with the key that it had noted.
#[tokio::test]
async fn what_is_of_the_same_place_in_another_project_stays_as_it_is() {
    with_home("read_same_place", |pool| async move {
        let code_id = read_with_parts(&pool).await;
        let (_dir, files) = user_files(&pool);
        let code_key = code_id.split_once('/').unwrap().1;
        let other = format!("{}{}", &code_key[..code_key.len() - 64], "ab".repeat(32));
        let symbol = db_keys::symbol_key(&other, "main", 1);
        let place = "f2_main_py";
        assert!(other.starts_with(place));
        let other_link = db_keys::compliance_edge_key("codebase_files", &other, "CS_01");
        let noted = format!("noted-removed_{}", "0c".repeat(16));
        let about_other = [
            format!("codebase_files/{other}"),
            format!("codebase_symbols/{symbol}"),
            format!("compliance_edges/{other_link}"),
            // Ids that only look like the one of the link that changes.
            format!("cites/paper-{place}_2"),
            format!("my_cites/paper-{place}"),
        ];
        let mut others: Vec<(&str, u32, Value)> = vec![
            (
                "codebase_files",
                2,
                json!({"_key": other, "path": "src/main.py"}),
            ),
            (
                "codebase_symbols",
                2,
                json!({"_key": symbol, "file_key": other}),
            ),
            (
                "codebase_calls_edges",
                3,
                json!({"_key": "of_other",
                "_from": format!("codebase_symbols/{symbol}"),
                "_to": format!("codebase_symbols/{symbol}")}),
            ),
            (
                "compliance_edges",
                3,
                json!({"_key": other_link,
                "_from": format!("codebase_files/{other}"), "_to": "smell_specs/CS_01"}),
            ),
            (
                "cites",
                3,
                json!({"_key": format!("of_other-{place}"),
                "_from": "documents/paper", "_to": format!("codebase_files/{other}")}),
            ),
            (
                "hades_reading_sessions",
                2,
                json!({"_key": "of_other",
                "state": {"last_event_hash": "h", "at": about_other}}),
            ),
            (
                "hades_reading_events",
                2,
                json!({"_key": "of_other", "session": "of_other",
                "sequence": 1, "request": {"at": about_other}, "event_hash": "h"}),
            ),
            (
                "hades_ws_workspaces",
                2,
                json!({"_key": "of_other", "last_event_hash": "h"}),
            ),
            (
                "hades_ws_events",
                2,
                json!({"_key": "of_other", "workspace": "of_other",
                "sequence": 1, "request": {"at": about_other}, "event_hash": "h"}),
            ),
        ];
        for (n, target) in about_other.iter().enumerate() {
            let entry = json!({"_key": format!("of_other_{n}"), "target": target, target: n});
            others.push(("hades_ws_entries", 2, entry));
        }
        let ours = [
            (
                "cites",
                3,
                json!({"_key": format!("paper-{place}"), "_from": "documents/paper",
                "_to": code_id}),
            ),
            (
                "cites",
                3,
                json!({"_key": format!("noted-{place}"), "_from": "documents/paper",
                "_to": code_id, "hades_new_key": noted}),
            ),
            (
                "hades_ws_entries",
                2,
                json!({"_key": "ours",
                "target": format!("cites/paper-{place}")}),
            ),
            (
                "hades_ws_entries",
                2,
                json!({"_key": "done", "target": format!("cites/{noted}")}),
            ),
        ];
        for (collection, kind, row) in others.iter().chain(&ours) {
            drop(crud::create_collection(&pool, collection, Some(*kind)).await);
            crud::insert_document(&pool, collection, row).await.unwrap();
        }
        let all_of_other = async || {
            let mut found = Vec::new();
            for (collection, _, row) in &others {
                let row = get(&pool, collection, row["_key"].as_str().unwrap()).await;
                assert!(row.is_object(), "{collection}: {row}");
                found.push(row);
            }
            found
        };
        let before = all_of_other().await;

        let reply = sent(&pool, &files, vec![taken_back(10)]).await;
        assert!(reply.get("names_left").is_none(), "{reply}");
        // With `_rev`, so none was written.
        assert_eq!(all_of_other().await, before);

        let removed = "FOR d IN cites FILTER d._to LIKE \"codebase_files/removed_%\" \
                       SORT d._key RETURN d";
        let links = rows(&pool, removed, json!({})).await;
        assert_eq!(links.len(), 2, "{links:?}");
        assert_eq!(links[0]["_key"], json!(noted));
        assert!(
            links[1]["_key"]
                .as_str()
                .unwrap()
                .starts_with("paper-removed_")
        );
        assert!(
            links.iter().all(|link| link["hades_new_key"].is_null()),
            "{links:?}"
        );
        assert_eq!(
            get(&pool, "hades_ws_entries", "ours").await["target"],
            links[1]["_id"]
        );
        assert_eq!(
            get(&pool, "hades_ws_entries", "done").await["target"],
            links[0]["_id"]
        );
    })
    .await;
}

// Files that fail

fn file_to_read(n: u32) -> ToRead {
    ToRead {
        key: key(n),
        names: vec![],
        content_hash: hash(n),
        size: 1,
        alone: false,
    }
}

async fn tried(pool: &ArangoPool, before: Option<u32>, n: u32, job: &str) {
    let before = before.map(key);
    reading::trying(pool, before.as_deref(), &key(n), &hash(n), job)
        .await
        .unwrap();
}

/// A file that failed waits no more, so its project is read and the next files get their
/// turn. Each read names it.
#[tokio::test]
async fn a_failed_file_is_named_and_holds_up_nothing() {
    with_home("read_failed", |pool| async move {
        home_with_code_and_papers(&pool).await;
        for one in [document(20, 20), code(10, 10, 1, &["main.py"])] {
            reading::intend(&pool, &[one]).await.unwrap();
        }
        read(&pool, code(11, 11, 1, &["src", "lib.py"])).await;
        let failed = async |n, reason, fault| {
            reading::note_failure(&pool, &file_to_read(n), reason, "why", fault)
                .await
                .unwrap();
        };
        failed(10, "not_utf8", Fault::File).await;
        failed(20, "extract", Fault::Doubt).await;
        links::drop_empty(&pool).await.unwrap();
        let next = plan(&pool, None, 100).await;
        assert!(
            next.code.is_empty() && next.documents.is_empty(),
            "{next:?}"
        );
        assert_eq!((next.counts.cannot_read, next.failed_documents), (2, 1));
        assert_eq!(next.counts.left, 0);
        let mut told: Vec<_> = next
            .failed
            .iter()
            .map(|one| (&*one.key, one.reason))
            .collect();
        told.sort();
        assert_eq!(told, [(&*key(10), "not_utf8"), (&*key(20), "extract")]);
        assert_eq!(next.failed[0].detail, "why");

        // Named, with other bytes, and a day later for the one in doubt.
        assert_eq!(keys(&plan(&pool, Some(&[20]), 100).await.documents), [20]);
        let aql = format!(
            "UPDATE @key WITH {{failed: {{at: \"2020-01-01T00:00:00.000000000Z\"}}}} IN {READING}"
        );
        for n in [10, 20] {
            rows(&pool, &aql, json!({"key": key(n)})).await;
        }
        let next = plan(&pool, None, 100).await;
        assert_eq!(keys(&next.documents), [20]);
        assert!(next.code.is_empty());
        let aql = format!("UPDATE @key WITH {{content_hash: @hash}} IN {FILES}");
        rows(&pool, &aql, json!({"key": key(10), "hash": hash(99)})).await;
        assert_eq!(keys(&plan(&pool, None, 100).await.code[0].files), [10]);

        // What failed from outside waits, and a reading that is stored clears it all.
        failed(20, "embed", Fault::Outside).await;
        assert_eq!(get(&pool, READING, &key(20)).await["failed"], Value::Null);
        failed(20, "extract", Fault::File).await;
        read(&pool, document(20, 20)).await;
        let edge = get(&pool, READING, &key(20)).await;
        for field in ["failed", "trying", "lost"] {
            assert_eq!(edge[field], Value::Null, "{edge}");
        }
    })
    .await;
}

/// The file at which a read died is named by the next one, and the others go on.
#[tokio::test]
async fn the_file_at_which_a_read_died_is_blamed() {
    with_home("read_died", |pool| async move {
        home_with_code_and_papers(&pool).await;
        for one in [
            document(20, 20),
            code(10, 10, 1, &["main.py"]),
            code(11, 11, 1, &["src", "lib.py"]),
        ] {
            reading::intend(&pool, &[one]).await.unwrap();
        }
        tried(&pool, None, 10, "j1").await;
        tried(&pool, Some(10), 11, "j1").await;
        assert_eq!(get(&pool, READING, &key(10)).await["trying"], Value::Null);
        reading::blame_the_last(&pool).await.unwrap();
        let next = plan(&pool, None, 100).await;
        assert_eq!(
            (&*next.failed[0].key, next.failed[0].reason),
            (&*key(11), "stopped")
        );
        assert_eq!(keys(&next.code[0].files), [10]);
        assert_eq!(keys(&next.documents), [20]);
        assert_eq!(
            keys(&plan(&pool, Some(&[11]), 100).await.code[0].files),
            [11]
        );

        // A read that was ended from outside blames nobody the first time.
        tried(&pool, None, 10, "j2").await;
        reading::ended_from_outside(&pool, "j1").await.unwrap();
        assert_eq!(get(&pool, READING, &key(10)).await["trying"]["job"], "j2");
        reading::ended_from_outside(&pool, "j2").await.unwrap();
        reading::blame_the_last(&pool).await.unwrap();
        assert_eq!(keys(&plan(&pool, None, 100).await.code[0].files), [10]);
        // It was tried once more.
        tried(&pool, None, 10, "j3").await;
        reading::ended_from_outside(&pool, "j3").await.unwrap();
        assert!(plan(&pool, None, 100).await.code.is_empty());
        // Twice from outside proves nothing, so a day later it is tried again.
        let failed = get(&pool, READING, &key(10)).await["failed"].clone();
        assert_eq!(
            (&failed["reason"], &failed["doubt"]),
            (&json!("stopped"), &json!(true))
        );
    })
    .await;
}

/// The links are made for a project as a whole, so a read that dies there names all its
/// files, and the next one reads the others.
#[tokio::test]
async fn a_project_at_whose_links_a_read_died_is_named_and_the_others_are_read() {
    with_home("read_died_linking", |pool| async move {
        home_with_code_and_papers(&pool).await;
        for one in [
            document(20, 20),
            code(10, 10, 1, &["main.py"]),
            code(11, 11, 1, &["src", "lib.py"]),
        ] {
            reading::intend(&pool, &[one]).await.unwrap();
        }
        let (keys_of, hashes) = ([key(10), key(11)], [hash(10), hash(11)]);
        let project: Vec<(&str, &str)> = keys_of
            .iter()
            .zip(&hashes)
            .map(|(key, hash)| (key.as_str(), hash.as_str()))
            .collect();
        reading::linking(&pool, &project, "j1").await.unwrap();
        // Stopped from outside: it is tried again.
        reading::ended_from_outside(&pool, "j1").await.unwrap();
        reading::blame_the_last(&pool).await.unwrap();
        assert_eq!(keys(&plan(&pool, None, 100).await.code[0].files), [10, 11]);

        reading::linking(&pool, &project, "j2").await.unwrap();
        reading::blame_the_last(&pool).await.unwrap();
        let next = plan(&pool, None, 100).await;
        assert!(next.code.is_empty(), "{next:?}");
        assert_eq!(keys(&next.documents), [20]);
        assert_eq!((next.counts.cannot_read, next.counts.left), (2, 0));
        for one in &next.failed {
            assert_eq!(one.reason, "stopped");
            assert!(
                one.detail.contains("the links between the files"),
                "{}",
                one.detail
            );
        }
        let failed = get(&pool, READING, &key(10)).await["failed"].clone();
        // One kill proves nothing of a single file.
        assert_eq!(failed["doubt"], true);
        assert!(next.failed[0].detail.contains("after a day"));
        assert_eq!(
            keys(&plan(&pool, Some(&[10]), 100).await.code[0].files),
            [10]
        );
        let aql = format!(
            "FOR e IN {READING} FILTER e.failed != null \
               UPDATE e WITH {{failed: {{at: \"2020-01-01T00:00:00.000000000Z\"}}}} IN {READING}"
        );
        rows(&pool, &aql, json!({})).await;
        assert_eq!(keys(&plan(&pool, None, 100).await.code[0].files), [10, 11]);
    })
    .await;
}

/// Documents are read side by side. Nobody can tell which of them ended the read, so
/// each is taken alone once.
#[tokio::test]
async fn of_two_files_at_once_none_is_blamed_before_it_was_alone() {
    with_home("read_died_beside", |pool| async move {
        let mut ops = vec![add(1, "root", "Papers", folder(1, false))];
        ops.extend((20..23).map(|n| add(n, &key(1), &format!("{n}.md"), file(n))));
        applied(&pool, ops).await;
        choose(&pool, &[&key(1)]).await;
        kept(&pool, 20..23).await;
        for n in 20..23 {
            reading::intend(&pool, &[document(n, n)]).await.unwrap();
        }
        for n in [20, 21] {
            tried(&pool, None, n, "j1").await;
        }
        reading::blame_the_last(&pool).await.unwrap();
        let next = plan(&pool, None, 100).await;
        assert!(next.failed.is_empty(), "{next:?}");
        let alone: Vec<bool> = next.documents.iter().map(|one| one.alone).collect();
        assert_eq!(
            (keys(&next.documents), alone),
            (vec![20, 21, 22], vec![true, true, false])
        );
        // One goes well, and the other ends its read again.
        tried(&pool, None, 20, "j2").await;
        reading::untry(&pool, &key(20)).await.unwrap();
        tried(&pool, None, 21, "j2").await;
        reading::blame_the_last(&pool).await.unwrap();
        let next = plan(&pool, None, 100).await;
        assert_eq!(keys(&next.documents), [20, 22]);
        assert!(!next.documents[0].alone);
        assert_eq!(next.failed[0].key, key(21));
    })
    .await;
}

/// The first read of a file was cut off, and then the file was deleted. The map has no
/// row for it any more, and what the read had stored goes in the background.
#[tokio::test]
async fn what_a_cut_off_read_left_of_a_gone_file_goes_when_no_read_runs() {
    with_home("read_cut_off_gone", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let (_dir, files) = user_files(&pool);
        reading::intend(&pool, &[document(20, 20)]).await.unwrap();
        let row = json!({"_key": key(20), "source": "home_map", "text": "secret"});
        drop(crud::create_collection(&pool, "documents", Some(2)).await);
        crud::insert_documents(&pool, "documents", &[row], true)
            .await
            .unwrap();
        applied(&pool, vec![went(20)]).await;
        assert_eq!(state(&pool, 20).await, "no row");
        let running = files.read_lock().unwrap().expect("nothing reads");
        assert!(home::reconcile_for_test(&pool, &files).await.is_err());
        assert_ne!(get(&pool, "documents", &key(20)).await, Value::Null);
        drop(running);
        home::reconcile_for_test(&pool, &files).await.unwrap();
        assert_eq!(get(&pool, "documents", &key(20)).await, Value::Null);
        assert_eq!(get(&pool, READING, &key(20)).await, Value::Null);
    })
    .await;
}

/// At one place there can be one file after another. The row that is there is then no
/// reading of the first one, and leads to it from no search.
#[tokio::test]
async fn a_code_row_belongs_to_the_file_that_it_names() {
    with_home("read_replaced", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let one = code(10, 10, 1, &["main.py"]);
        read(&pool, one.clone()).await;
        assert_eq!(plan(&pool, None, 100).await.counts.current, 1);
        let code_key = one.to.split_once('/').unwrap().1;
        rows(
            &pool,
            "UPDATE @key WITH {home_file: @file} IN codebase_files",
            json!({"key": code_key, "file": key(11)}),
        )
        .await;
        let next = plan(&pool, None, 100).await;
        assert_eq!(keys(&next.code[0].files), [10, 11]);
        let mut hits = [json!({"parent_key": code_key, "home_file": key(10)})];
        home::place::add_places_for_test(&pool, &mut hits, "codebase_files").await;
        assert_eq!(hits[0]["source_rel"], Value::Null, "{hits:?}");
    })
    .await;
}

#[tokio::test]
async fn a_reading_that_is_taken_back_during_a_read_goes_when_the_read_ends() {
    with_home("read_private_busy", |pool| async move {
        read_with_parts(&pool).await;
        let (_dir, files) = user_files(&pool);
        let running = files.read_lock().unwrap().expect("nothing reads");
        let reply = sent(&pool, &files, vec![taken_back(20)]).await;
        assert_eq!(reply["withheld"]["readings"], 1, "{reply}");
        assert_eq!(reply["readings_left"], true, "{reply}");
        assert_eq!(get(&pool, "documents", &key(20)).await, Value::Null);
        // The edge stays with its mark, because the read may store the file once more.
        let edge = get(&pool, READING, &key(20)).await;
        assert_eq!(edge["leaving"], true, "{edge}");
        crud::insert_documents(
            &pool,
            "documents",
            &[json!({"_key": key(20), "source": "home_map"})],
            true,
        )
        .await
        .unwrap();
        assert!(home::reconcile_for_test(&pool, &files).await.is_err());
        assert_eq!(get(&pool, "documents", &key(20)).await, Value::Null);
        drop(running);
        home::reconcile_for_test(&pool, &files).await.unwrap();
        assert_eq!(get(&pool, READING, &key(20)).await, Value::Null);
        // The other file's reading is as it was.
        assert_eq!(all(&pool, "codebase_symbols").await.len(), 1);
        assert_eq!(all(&pool, READING).await.len(), 1);
    })
    .await;
}

/// An edge can be put there by hand. What it ends at goes only when that row says
/// itself that it was read from this file.
#[tokio::test]
async fn a_row_that_is_not_of_this_map_is_never_removed() {
    with_home("read_foreign", |pool| async move {
        read_with_parts(&pool).await;
        let (_dir, files) = user_files(&pool);
        let foreign = [
            json!({"_key": "ingested", "ingest_root": "/srv/tree", "path": "main.py"}),
            json!({"_key": "of_another", "ingest_root": key(1), "home_file": key(11)}),
        ];
        crud::insert_documents(&pool, "codebase_files", &foreign, false)
            .await
            .unwrap();
        let aql = format!("UPDATE @key WITH {{_to: @to, old: @old}} IN {READING}");
        let bind = json!({
            "key": key(10), "to": "codebase_files/ingested",
            "old": ["codebase_files/of_another", "documents/paper"],
        });
        rows(&pool, &aql, bind).await;
        // This document was there before, and an ingest wrote it.
        let aql = "UPDATE @key WITH {source: \"/srv/tree/a.md\"} IN documents";
        rows(&pool, aql, json!({"key": key(20)})).await;
        let before = all(&pool, "documents").await;

        let reply = sent(&pool, &files, vec![taken_back(10), taken_back(20)]).await;
        assert_eq!(
            reply["withheld"],
            json!({"rows": 2, "readings": 0, "links_cut": 0})
        );
        assert_eq!(all(&pool, "documents").await, before);
        assert_eq!(all(&pool, "codebase_files").await.len(), 3);
        assert_eq!(all(&pool, "chunks").await.len(), 2);
    })
    .await;
}

// Where a reading's file is now

#[tokio::test]
async fn places_stop_at_their_budget_and_follow_a_move() {
    with_home("read_places", |pool| async move {
        // Sixteen folders with long names, and 200 folders with one file each in them.
        let long = "n".repeat(250);
        let mut ops: Vec<Value> = (1..=16)
            .map(|n| {
                let parent = if n == 1 { "root".into() } else { key(n - 1) };
                add(n, &parent, &long, folder(n, n == 1))
            })
            .collect();
        let name = |n: u32, ext: &str| format!("{n}.{ext}");
        for n in 0..200 {
            ops.push(add(
                1_000 + n,
                &key(16),
                &n.to_string(),
                folder(1_000 + n, false),
            ));
            ops.push(add(
                2_000 + n,
                &key(1_000 + n),
                &name(n, "md"),
                file(2_000 + n),
            ));
        }
        ops.push(add(3_000, &key(1), "a.py", file(3_000)));
        applied(&pool, ops).await;
        choose(&pool, &[&key(1)]).await;
        for n in 0..200 {
            read(&pool, document(2_000 + n, n)).await;
        }
        let of_code = code(3_000, 1, 1, &["a.py"]);
        read(&pool, of_code.clone()).await;

        let mut hits: Vec<Value> = (0..200)
            .map(|n| json!({"parent_key": key(2_000 + n)}))
            .collect();
        hits.push(json!({"parent_key": "a_paper"}));
        let state = home::place::add_places_for_test(&pool, &mut hits, "documents").await;
        assert_eq!(state, "cut");
        let held: Vec<usize> = hits
            .iter()
            .map(|hit| hit["source_rel"].as_str().map_or(0, str::len))
            .collect();
        assert!(held.iter().sum::<usize>() <= home::place::PLACE_BYTES);
        assert!(held[..60].iter().all(|bytes| *bytes > 4_000), "{held:?}");
        for (n, hit) in hits[..200].iter().enumerate() {
            assert_eq!(hit["home_file"], key(2_000 + n as u32));
        }
        assert_eq!(hits[199]["source_rel"], Value::Null);
        assert_eq!(hits[200], json!({"parent_key": "a_paper"}));

        let code_key = of_code.to.split_once('/').unwrap().1;
        // The search brings `home_file` along from the row of the code file.
        let hit = json!({"parent_key": code_key, "home_file": key(3_000)});
        for folder in [long.as_str(), "Renamed"] {
            if folder == "Renamed" {
                let moved = json!({"op": "move", "key": key(1), "parent": "root", "name": folder});
                applied(&pool, vec![moved]).await;
            }
            let mut hits = [hit.clone()];
            let state = home::place::add_places_for_test(&pool, &mut hits, "codebase_files").await;
            assert_eq!(state, "ok");
            assert_eq!(hits[0]["source_rel"], format!("{folder}/a.py"));
        }
    })
    .await;
}

#[tokio::test]
async fn a_database_without_a_map_has_no_places() {
    with_temp_db("read_no_map", Fixtures::Empty, |pool| async move {
        for hits in [
            vec![],
            vec![json!({"parent_key": "paper"})],
            vec![json!({"parent_key": key(20)})],
        ] {
            let mut rows = hits.clone();
            let state = home::place::add_places_for_test(&pool, &mut rows, "documents").await;
            assert_eq!((state, rows), ("absent", hits));
        }
    })
    .await;
}

// Forgetting

async fn forget(pool: &ArangoPool, files: &UserFiles, params: Value) -> Value {
    try_forget(pool, files, params).await.unwrap()
}

async fn try_forget(
    pool: &ArangoPool,
    files: &UserFiles,
    params: Value,
) -> Result<Value, HandlerError> {
    let mut params: ForgetParams = serde_json::from_value(params).unwrap();
    params.files = Some(files.clone());
    home::forget(pool, params).await
}

async fn unchoose(pool: &ArangoPool, node: &str) {
    let params = ChooseParams {
        remove: vec![Unchoose {
            node: node.into(),
            rule: None,
        }],
        ..ChooseParams::default()
    };
    home::choose(pool, params).await.unwrap();
}

fn went(n: u32) -> Value {
    json!({"op": "gone", "key": key(n)})
}

#[tokio::test]
async fn a_deleted_file_is_gone_with_its_reading_until_it_is_forgotten() {
    with_home("forget_deleted", |pool| async move {
        read_with_parts(&pool).await;
        let (_dir, files) = user_files(&pool);
        rows(&pool, "FOR e IN cites REMOVE e IN cites", json!({})).await;
        // The folder went with its file, and neither name leaves the map yet.
        applied(&pool, vec![went(20), went(3)]).await;
        assert_eq!(state(&pool, 20).await, "gone");
        assert_eq!(get(&pool, FOLDERS, &key(3)).await["present"], false);
        assert_eq!(all(&pool, "chunks").await.len(), 2);

        let revision = home::revision(&pool).await.unwrap();
        let told = forget(&pool, &files, json!({"gone_only": true})).await;
        let id = format!("documents/{}", key(20));
        assert_eq!(
            told,
            json!({
                "dry_run": false, "removed": 1, "kept_for_links": 0, "next": null,
                "readings": [{"file": key(20), "reading": id, "name": "a.md", "why": "gone",
                    "links": {}, "done": true}],
            })
        );
        assert_eq!(home::revision(&pool).await.unwrap(), revision + 1);
        for (collection, key) in [
            (FILES, key(20)),
            (FOLDERS, key(3)),
            (CONTAINS, key(20)),
            (CONTAINS, key(3)),
            (READING, key(20)),
            ("documents", key(20)),
            ("chunks", "c20".into()),
            ("embeddings", "e20".into()),
        ] {
            assert_eq!(
                get(&pool, collection, &key).await,
                Value::Null,
                "{collection}"
            );
        }
        for (name, rows) in dump(&pool).await {
            let text = json!(rows).to_string();
            assert!(
                !text.contains("a.md") && !text.contains("Papers"),
                "{name}: {text}"
            );
        }
        // Nothing of the files that are there.
        assert_eq!(state(&pool, 10).await, "current");
        assert_eq!(all(&pool, "codebase_symbols").await.len(), 1);
        assert_eq!(get(&pool, "documents", "paper").await["title"], "Mine");
    })
    .await;
}

#[tokio::test]
async fn a_chosen_file_is_never_forgotten_and_one_not_chosen_is_mapped_again() {
    with_home("forget_chosen", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let (_dir, files) = user_files(&pool);
        for one in [document(20, 20), code(10, 10, 1, &["main.py"])] {
            read(&pool, one).await;
        }
        // A home read is what the daemon can prove to be its own.
        let aql = "UPDATE @key WITH {source: \"home_map\"} IN documents";
        rows(&pool, aql, json!({"key": key(20)})).await;
        let before = dump(&pool).await;
        let told = forget(&pool, &files, json!({})).await;
        assert_eq!(told["readings"], json!([]));
        assert_eq!(dump(&pool).await, before);

        unchoose(&pool, &key(3)).await;
        let told = forget(&pool, &files, json!({"gone_only": true})).await;
        assert_eq!(told["readings"], json!([]));
        let told = forget(&pool, &files, json!({})).await;
        assert_eq!(told["readings"][0]["why"], "not_chosen", "{told}");
        assert_eq!((&told["removed"], &told["next"]), (&json!(1), &Value::Null));
        assert_eq!(state(&pool, 20).await, "mapped");
        assert_eq!(get(&pool, "documents", &key(20)).await, Value::Null);
        assert_eq!(get(&pool, READING, &key(20)).await, Value::Null);
        assert_eq!(state(&pool, 10).await, "current");
        assert_eq!(all(&pool, "codebase_files").await.len(), 1);
    })
    .await;
}

#[tokio::test]
async fn a_removal_does_nothing_when_the_choices_changed_after_the_look() {
    with_home("forget_late_choice", |pool| async move {
        home_with_code_and_papers(&pool).await;
        for one in [document(20, 20), code(10, 10, 1, &["main.py"])] {
            read(&pool, one).await;
        }
        let aql = "UPDATE @key WITH {source: \"home_map\"} IN documents";
        rows(&pool, aql, json!({"key": key(20)})).await;
        // A code row counts as read from the map only when it names its folder and file.
        let aql = "FOR d IN codebase_files \
                     UPDATE d WITH {ingest_root: @root, home_file: @file} IN codebase_files";
        rows(&pool, aql, json!({"root": key(1), "file": key(10)})).await;
        // The document and the code file each have their own removal query.
        for (file, taken, folder) in [(20, "documents", 3), (10, "codebase_files", 1)] {
            let id = get(&pool, READING, &key(file)).await["_to"].clone();
            let id = id.as_str().unwrap();
            let before = dump(&pool).await;
            let changed = async { unchoose(&pool, &key(folder)).await };
            let purged = home::purge_after_for_test(&pool, &key(file), id, changed).await;
            assert_eq!(purged.unwrap(), links::Purged::Outdated, "{id}");
            // Nothing of the reading is gone. The choice is all that changed.
            assert_eq!(all(&pool, taken).await.len(), 1);
            let but_choices = |mut dump: Vec<(String, Vec<Value>)>| {
                dump.retain(|(name, _)| name != "home_choices");
                dump
            };
            assert_eq!(but_choices(dump(&pool).await), but_choices(before));
            let purged = home::purge_after_for_test(&pool, &key(file), id, async {}).await;
            assert_eq!(purged.unwrap(), links::Purged::Removed(0), "{id}");
            assert_eq!(all(&pool, taken).await.len(), 0);
        }
    })
    .await;
}

#[tokio::test]
async fn a_dry_run_of_forget_writes_nothing() {
    with_home("forget_dry", |pool| async move {
        read_with_parts(&pool).await;
        let (dir, files) = user_files(&pool);
        applied(&pool, vec![went(20)]).await;
        unchoose(&pool, &key(1)).await;
        let before = dump(&pool).await;
        let told = forget(&pool, &files, json!({"dry_run": true, "with_links": true})).await;
        assert_eq!(told["removed"], 0, "{told}");
        assert_eq!(told["readings"].as_array().unwrap().len(), 2, "{told}");
        assert_eq!(dump(&pool).await, before);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    })
    .await;
}

#[tokio::test]
async fn a_reading_with_links_stays_until_the_call_says_so() {
    with_home("forget_links", |pool| async move {
        read_with_parts(&pool).await;
        let (_dir, files) = user_files(&pool);
        let link = json!({"_from": "documents/paper", "_to": "chunks/c20"});
        crud::insert_document(&pool, "cites", &link).await.unwrap();
        applied(&pool, vec![went(20), went(10)]).await;
        let before = dump(&pool).await;
        for dry_run in [true, false] {
            let told = forget(&pool, &files, json!({"dry_run": dry_run})).await;
            assert_eq!(
                (&told["removed"], &told["kept_for_links"]),
                (&json!(0), &json!(2))
            );
            let links: Vec<&Value> = told["readings"]
                .as_array()
                .unwrap()
                .iter()
                .map(|one| &one["links"])
                .collect();
            assert_eq!(links, [&json!({"cites": 1}), &json!({"cites": 2})]);
            assert_eq!(dump(&pool).await, before);
        }
        let told = forget(&pool, &files, json!({"with_links": true})).await;
        assert_eq!(
            (&told["removed"], &told["kept_for_links"]),
            (&json!(2), &json!(0))
        );
        assert!(all(&pool, READING).await.is_empty());
        assert!(all(&pool, "codebase_symbols").await.is_empty());
        assert_eq!(all(&pool, "documents").await.len(), 1);
        // Three made here and in the fixture, and one that has nothing to do with it.
        assert_eq!(all(&pool, "cites").await.len(), 4);
    })
    .await;
}

#[tokio::test]
async fn forget_goes_on_after_a_stop() {
    with_home("forget_stopped", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let (_dir, files) = user_files(&pool);
        for n in [20, 10] {
            read(&pool, document(n, n)).await;
        }
        applied(&pool, vec![went(20), went(10)]).await;
        // One was stopped before its edge went, the other after it.
        rows(&pool, "FOR d IN documents REMOVE d IN documents", json!({})).await;
        let aql = format!("REMOVE @key IN {READING}");
        rows(&pool, &aql, json!({"key": key(10)})).await;
        let told = forget(&pool, &files, json!({})).await;
        assert_eq!(told["removed"], 2, "{told}");
        assert_eq!(get(&pool, FILES, &key(20)).await, Value::Null);
        assert_eq!(get(&pool, FILES, &key(10)).await, Value::Null);
        assert!(all(&pool, READING).await.is_empty());
        assert_eq!(
            forget(&pool, &files, json!({})).await["readings"],
            json!([])
        );
    })
    .await;
}

#[tokio::test]
async fn fifty_one_readings_take_two_calls() {
    with_home("forget_pages", |pool| async move {
        let mut ops = vec![add(1, "root", "Papers", folder(1, false))];
        ops.extend((10..61).map(|n| add(n, &key(1), &format!("{n}.md"), file(n))));
        applied(&pool, ops).await;
        for n in 10..61 {
            read(&pool, document(n, n)).await;
        }
        applied(&pool, (10..61).map(went).collect()).await;
        let (_dir, files) = user_files(&pool);
        let first = forget(&pool, &files, json!({})).await;
        assert_eq!(
            (&first["removed"], &first["next"]),
            (&json!(50), &json!(key(59)))
        );
        let second = forget(&pool, &files, json!({"cursor": first["next"]})).await;
        assert_eq!(
            (&second["removed"], &second["next"]),
            (&json!(1), &Value::Null)
        );
        assert!(all(&pool, FILES).await.is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_running_read_makes_forget_busy() {
    with_home("forget_busy", |pool| async move {
        home_with_code_and_papers(&pool).await;
        let (_dir, files) = user_files(&pool);
        read(&pool, document(20, 20)).await;
        applied(&pool, vec![went(20)]).await;
        let _running = files.read_lock().unwrap().expect("nothing reads");
        let before = dump(&pool).await;
        let refused = try_forget(&pool, &files, json!({})).await.unwrap_err();
        let text = "busy: a read of this user's chosen files is running";
        assert_eq!(refused.to_string(), text);
        assert_eq!(dump(&pool).await, before);
    })
    .await;
}

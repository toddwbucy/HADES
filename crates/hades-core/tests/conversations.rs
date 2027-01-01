//! Storing and removing the parts of a conversation, against a real server, one fresh
//! database per test (g16). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;

use hades_core::HadesConfig;
use hades_core::conversations::model::{ForgetParams, PartBody, PutParams, hash_of};
use hades_core::conversations::{self, MAX_PART_BYTES, document_key};
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoPool, crud};
use hades_core::home;
use hades_core::home::files::{FileLimits, UserFiles};
use hades_core::home::model::ApplyParams;
use hades_core::schema_apply::{self, ApplyOptions};
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

#[allow(dead_code)]
#[path = "common/embedding_mock.rs"]
mod embedding_mock;

const T1: &str = "2026-12-24T10:11:12.123456789Z";
const T2: &str = "2026-12-25T10:11:12.123456789Z";
const ONE: &str = "00000000000000000000000000000001";
const TWO: &str = "00000000000000000000000000000002";

struct Talk {
    pool: ArangoPool,
    config: HadesConfig,
    embedder: tokio::task::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

impl Talk {
    async fn put(&self, conversation: &str, part: &str, body: &Value) -> Value {
        conversations::put(&self.pool, &self.config, call(conversation, part, body))
            .await
            .unwrap()
    }

    async fn forget(&self, params: Value) -> Value {
        let params: ForgetParams = serde_json::from_value(params).unwrap();
        conversations::forget(&self.pool, params).await.unwrap()
    }

    async fn rows(&self, aql: &str, bind: Value) -> Vec<Value> {
        let answer = query::query(
            &self.pool,
            aql,
            Some(&bind),
            Some(10_000),
            false,
            ExecutionTarget::Writer,
        );
        answer.await.unwrap().results
    }

    async fn get(&self, id: &str) -> Value {
        let mut rows = self.rows("RETURN DOCUMENT(@id)", json!({"id": id})).await;
        rows.pop().unwrap_or_default()
    }

    /// Every row of the database, by its id, that is no part of the schema.
    async fn everything(&self) -> BTreeMap<String, Value> {
        let mut found = BTreeMap::new();
        for collection in crud::list_collections(&self.pool, true).await.unwrap() {
            if collection.name == "hades_schema" {
                continue;
            }
            let aql = "FOR d IN @@c RETURN d";
            for row in self.rows(aql, json!({"@c": collection.name})).await {
                found.insert(row["_id"].as_str().unwrap().to_owned(), row);
            }
        }
        found
    }

    /// The ids of rows that hold this text anywhere.
    async fn holding(&self, text: &str) -> BTreeSet<String> {
        let rows = self.everything().await.into_iter();
        rows.filter(|(_, row)| row.to_string().contains(text))
            .map(|(id, _)| id)
            .collect()
    }
}

/// A fresh database with the shipped `home.yaml`, two files on its map (10 and 11), and
/// an embedder that gives every text one vector.
async fn with_talk<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(Talk) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    with_temp_db(tag, Fixtures::Empty, |pool| async move {
        let file = include_str!("../../../config/schemas/home.yaml");
        let file = schema_apply::parse(file).unwrap();
        schema_apply::apply(&pool, &file, ApplyOptions::default())
            .await
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("embed.sock");
        let embedder = embedding_mock::start_embedder(&socket, 1_000).await;
        let mut config = HadesConfig::with_database(pool.database());
        config.embedding.service.socket = socket.to_str().unwrap().to_owned();
        let add = |n: u32| {
            json!({"op": "add", "key": key(n), "parent": "root", "name": format!("{n}.md"),
                "node": {"kind": "file", "dev": "1", "ino": n.to_string(), "btime": T1,
                    "size": 5, "mtime": T1, "link": false}})
        };
        apply(&pool, 0, json!([add(10), add(11)])).await;
        f(Talk {
            pool,
            config,
            embedder,
            _dir: dir,
        })
        .await;
    })
    .await;
}

async fn apply(pool: &ArangoPool, revision: u64, ops: Value) -> Value {
    let params = json!({"revision": revision, "ops": ops});
    let params: ApplyParams = serde_json::from_value(params).unwrap();
    home::apply(pool, params).await.unwrap()
}

fn key(n: u32) -> String {
    format!("{n:032x}")
}

fn call(conversation: &str, part: &str, body: &Value) -> PutParams {
    let body: PartBody = serde_json::from_value(body.clone()).unwrap();
    PutParams {
        conversation: conversation.into(),
        part: part.into(),
        sha256: hash_of(&body),
        body: Some(body),
    }
}

fn link(n: u32) -> Value {
    json!({"key": key(n), "how": "changed", "count": 2, "last_at": T1})
}

fn pull(number: u64) -> Value {
    json!({"repository": "example/demo", "number": number})
}

fn body(text: &str, files: Value, pulls: Value) -> Value {
    json!({"title": "Why a map", "project": "demo", "branch": "main", "started_at": T1,
        "ended_at": T1, "speaker": "talk", "text": text, "files": files, "pulls": pulls})
}

/// A text of so many chunks and more, each line with this word.
fn long(word: &str) -> String {
    (0..900)
        .map(|n| format!("{word} says line {n}.\n"))
        .collect()
}

fn of(collection: &str, rows: &BTreeMap<String, Value>) -> usize {
    let prefix = format!("{collection}/");
    rows.keys().filter(|id| id.starts_with(&prefix)).count()
}

#[tokio::test]
async fn a_part_is_a_document_with_chunks_and_links() {
    with_talk("talk_part", |talk| async move {
        let sent = body(&long("map"), json!([link(10)]), json!([pull(7)]));
        let reply = talk.put(ONE, "t0001", &sent).await;
        let chunks = reply["chunks"].as_u64().unwrap();
        assert!(chunks > 1, "{reply}");
        assert_eq!(
            reply,
            json!({"held": false, "stored": true, "chunks": chunks, "links": 2, "not_on_map": 0})
        );

        let id = format!("documents/{}", document_key(ONE, "t0001"));
        let row = talk.get(&id).await;
        for (field, value) in [
            ("kind", "conversation"),
            ("source", "claude_code"),
            ("project", "demo"),
            ("speaker", "talk"),
            ("branch", "main"),
            ("started_at", T1),
            ("ended_at", T1),
            ("title", "Why a map"),
            ("conversation", ONE),
            ("part", "t0001"),
        ] {
            assert_eq!(row[field], value, "{field}");
        }
        assert_eq!(row["full_text"], sent["text"]);
        let rows = talk.everything().await;
        assert_eq!(of("chunks", &rows) as u64, chunks);
        assert_eq!(of("embeddings", &rows) as u64, chunks);

        let edge = |collection: &str| {
            let found = rows.iter().find(|(id, _)| id.starts_with(collection));
            found.unwrap().1.clone()
        };
        let part = edge("conversation_part_edges/");
        assert_eq!(part["_from"], format!("conversations/{ONE}"));
        assert_eq!(part["_to"], id);
        let file = edge("conversation_file_edges/");
        assert_eq!(file["_from"], id);
        assert_eq!(file["_to"], format!("home_files/{}", key(10)));
        assert_eq!(
            (&file["how"], &file["count"]),
            (&json!("changed"), &json!(2))
        );
        assert_eq!(file["last_at"], T1);
        let named = talk
            .get(edge("conversation_pull_edges/")["_to"].as_str().unwrap())
            .await;
        assert_eq!(
            (&named["repository"], &named["number"]),
            (&json!("example/demo"), &json!(7))
        );

        // The row of the conversation is about all of its parts.
        let mut later = body("Later.", json!([]), json!([]));
        later["title"] = json!("Renamed");
        later["started_at"] = json!(T2);
        later["ended_at"] = json!(T2);
        talk.put(ONE, "t0002", &later).await;
        later["speaker"] = json!("helper");
        later["title"] = json!("Of a report");
        talk.put(ONE, "h0001", &later).await;
        let row = talk.get(&format!("conversations/{ONE}")).await;
        assert_eq!(row["title"], "Renamed");
        assert_eq!(
            (&row["started_at"], &row["ended_at"]),
            (&json!(T1), &json!(T2))
        );
        assert_eq!(
            (&row["source"], &row["parts"]),
            (&json!("claude_code"), &json!(3))
        );
    })
    .await;
}

#[tokio::test]
async fn the_same_hash_again_writes_nothing() {
    with_talk("talk_again", |talk| async move {
        let sent = body("One text.", json!([link(10)]), json!([pull(7)]));
        let mut ask = call(ONE, "t0001", &sent);
        ask.body = None;
        let reply = conversations::put(&talk.pool, &talk.config, ask.clone()).await;
        let not_held =
            json!({"held": false, "stored": false, "chunks": 0, "links": 0, "not_on_map": 0});
        assert_eq!(reply.unwrap(), not_held);
        talk.put(ONE, "t0001", &sent).await;

        // The embedder is gone, so a second embedding would fail.
        talk.embedder.abort();
        let before = talk.everything().await;
        let reply = talk.put(ONE, "t0001", &sent).await;
        assert_eq!(
            (&reply["held"], &reply["stored"]),
            (&json!(true), &json!(false))
        );
        let reply = conversations::put(&talk.pool, &talk.config, ask.clone()).await;
        assert_eq!(reply.unwrap()["held"], true);
        // Another part with the same hash is another part.
        ask.part = "t0002".into();
        let reply = conversations::put(&talk.pool, &talk.config, ask).await;
        assert_eq!(reply.unwrap(), not_held);
        assert_eq!(talk.everything().await, before);
    })
    .await;
}

#[tokio::test]
async fn a_changed_part_replaces_its_own_rows() {
    with_talk("talk_changed", |talk| async move {
        let old = body(
            &long("before"),
            json!([link(10)]),
            json!([pull(7), pull(8)]),
        );
        talk.put(ONE, "t0001", &old).await;
        talk.put(
            ONE,
            "t0002",
            &body("Beside it.", json!([]), json!([pull(8)])),
        )
        .await;
        let new = body("After.", json!([link(11)]), json!([pull(9)]));
        let reply = talk.put(ONE, "t0001", &new).await;
        assert_eq!(reply["chunks"], 1);
        assert_eq!(talk.holding("before").await, BTreeSet::new());
        let rows = talk.everything().await;
        assert_eq!(of("chunks", &rows), 2);
        assert_eq!(of("embeddings", &rows), 2);
        assert_eq!(of("conversation_file_edges", &rows), 1);
        // 7 has no part any more. 8 still has one.
        let numbers: BTreeSet<u64> = rows
            .iter()
            .filter(|(id, _)| id.starts_with("pull_requests/"))
            .map(|(_, row)| row["number"].as_u64().unwrap())
            .collect();
        assert_eq!(numbers, BTreeSet::from([8, 9]));
        let new = body("Shorter still.", json!([]), json!([]));
        talk.put(ONE, "t0001", &new).await;
        assert_eq!(of("conversation_file_edges", &talk.everything().await), 0);
    })
    .await;
}

#[tokio::test]
async fn a_link_to_a_file_that_is_not_mapped_is_counted_and_not_made() {
    with_talk("talk_unmapped", |talk| async move {
        let sent = body("Text.", json!([link(10), link(99)]), json!([]));
        let reply = talk.put(ONE, "t0001", &sent).await;
        assert_eq!(
            (&reply["links"], &reply["not_on_map"]),
            (&json!(1), &json!(1))
        );
        assert_eq!(of("conversation_file_edges", &talk.everything().await), 1);
    })
    .await;
}

#[tokio::test]
async fn a_failed_embedding_leaves_the_old_part() {
    with_talk("talk_no_embedder", |talk| async move {
        let old = body("Before.", json!([link(10)]), json!([pull(7)]));
        talk.put(ONE, "t0001", &old).await;
        let before = talk.everything().await;
        talk.embedder.abort();
        let new = call(ONE, "t0001", &body("planted words", json!([]), json!([])));
        let error = conversations::put(&talk.pool, &talk.config, new).await;
        let error = error.unwrap_err().to_string();
        assert!(!error.contains("planted"), "{error}");
        assert_eq!(talk.everything().await, before);
    })
    .await;
}

/// What a database holds of the marks.
async fn marks(talk: &Talk) -> Vec<Value> {
    talk.rows("FOR d IN conversation_forgotten RETURN d", json!({}))
        .await
}

#[tokio::test]
async fn a_forget_of_the_person_keeps_one_row_with_the_id() {
    with_talk("talk_mark", |talk| async move {
        let sent = body(
            "A secret word: zircon.",
            json!([link(10)]),
            json!([pull(7)]),
        );
        talk.put(ONE, "t0001", &sent).await;
        talk.put(TWO, "t0001", &sent).await;
        let keep = json!({"conversation": ONE, "mark": "keep", "dry_run": true});
        assert_eq!(talk.forget(keep).await["forgotten"], false);
        assert!(marks(&talk).await.is_empty());

        let keep = json!({"conversation": ONE, "mark": "keep"});
        let reply = talk.forget(keep.clone()).await;
        assert_eq!(
            (&reply["removed"], &reply["forgotten"]),
            (&json!(true), &json!(true))
        );
        let held = marks(&talk).await;
        assert_eq!(held.len(), 1);
        let fields: Vec<&String> = held[0].as_object().unwrap().keys().collect();
        assert_eq!(fields, ["_id", "_key", "_rev"]);
        assert_eq!(held[0]["_key"], ONE);
        // Nothing but the mark names it.
        assert_eq!(
            talk.holding(ONE).await,
            BTreeSet::from([format!("conversation_forgotten/{ONE}")])
        );

        // The question and the body are refused, and nothing is written.
        let before = talk.everything().await;
        let mut question = call(ONE, "t0001", &sent);
        question.body = None;
        for params in [call(ONE, "t0001", &sent), question] {
            let error = conversations::put(&talk.pool, &talk.config, params)
                .await
                .unwrap_err();
            assert_eq!(
                hades_core::service::handler_error_code(&error),
                "CONVERSATION_FORGOTTEN"
            );
        }
        assert_eq!(talk.everything().await, before);
        // A second time, and for one that was never stored.
        assert_eq!(talk.forget(keep).await["forgotten"], true);

        let look = json!({"conversation": ONE, "dry_run": true});
        assert_eq!(talk.forget(look).await["forgotten"], true);
        let lift = json!({"conversation": ONE, "mark": "lift"});
        assert_eq!(talk.forget(lift).await["forgotten"], false);
        assert!(marks(&talk).await.is_empty());
        assert_eq!(talk.put(ONE, "t0001", &sent).await["stored"], true);
    })
    .await;
}

#[tokio::test]
async fn a_removal_that_asks_for_no_mark_leaves_no_trace() {
    with_talk("talk_no_mark", |talk| async move {
        let sent = body("One text.", json!([]), json!([]));
        talk.put(ONE, "t0001", &sent).await;
        talk.put(ONE, "t0002", &sent).await;
        talk.forget(json!({"conversation": ONE, "parts": ["t0001"]}))
            .await;
        talk.forget(json!({"conversation": ONE})).await;
        assert!(talk.holding(ONE).await.is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_database_without_the_collection_of_marks_works_as_before() {
    with_talk("talk_old_schema", |talk| async move {
        crud::drop_collection(&talk.pool, "conversation_forgotten", false)
            .await
            .unwrap();
        let sent = body("One text.", json!([]), json!([]));
        assert_eq!(talk.put(ONE, "t0001", &sent).await["stored"], true);
        let reply = talk
            .forget(json!({"conversation": ONE, "mark": "keep"}))
            .await;
        assert_eq!(
            (&reply["removed"], &reply["forgotten"]),
            (&json!(true), &json!(false))
        );
        assert!(talk.holding(ONE).await.is_empty());
        let lift = json!({"conversation": ONE, "mark": "lift"});
        assert_eq!(talk.forget(lift).await["forgotten"], false);
    })
    .await;
}

#[tokio::test]
async fn forget_leaves_no_row() {
    with_talk("talk_forget", |talk| async move {
        let clean = talk.everything().await;
        for part in ["t0001", "t0002", "h0001"] {
            let sent = body(&long(part), json!([link(10)]), json!([pull(7)]));
            talk.put(ONE, part, &sent).await;
        }
        let reply = talk.forget(json!({"conversation": ONE})).await;
        assert_eq!(
            reply,
            json!({"conversation": ONE, "parts": 3, "keys": ["h0001", "t0001", "t0002"],
                "links": {}, "removed": true, "forgotten": false})
        );
        assert_eq!(talk.holding(ONE).await, BTreeSet::new());
        assert_eq!(talk.everything().await, clean);
        // Once more there is nothing to remove, and that is no error.
        let reply = talk.forget(json!({"conversation": ONE})).await;
        assert_eq!(
            (&reply["parts"], &reply["removed"]),
            (&json!(0), &json!(false))
        );
    })
    .await;
}

#[tokio::test]
async fn forget_takes_a_conversation_of_many_parts() {
    with_talk("talk_many", |talk| async move {
        for n in 1..=120 {
            let sent = body(&format!("Part {n}."), json!([link(10)]), json!([]));
            talk.put(ONE, &format!("t{n:04}"), &sent).await;
        }
        talk.put(TWO, "t0001", &body("Another.", json!([]), json!([])))
            .await;
        let reply = talk.forget(json!({"conversation": ONE})).await;
        assert_eq!(reply["parts"], 120);
        assert_eq!(reply["keys"].as_array().unwrap().len(), 120);
        assert_eq!(talk.holding(ONE).await, BTreeSet::new());
        assert_eq!(talk.holding("Another.").await.len(), 2);
    })
    .await;
}

/// More parts than one answer holds the ids of, and more pull requests in one group of
/// parts than one answer holds. The rows are put in by hand, without an embedder.
#[tokio::test]
async fn forget_takes_a_conversation_of_about_1500_parts() {
    with_talk("talk_long", |talk| async move {
        let clean = talk.everything().await;
        let part = "CONCAT(\"cv_\", @c, \"_t\", RIGHT(CONCAT(\"0000\", n), 4))";
        for aql in [
            format!(
                "FOR n IN 1..1500 LET key = {part} \
                   INSERT {{_key: key, kind: \"conversation\", conversation: @c}} INTO documents"
            ),
            format!(
                "FOR n IN 1..1500 LET key = {part} \
                   INSERT {{_key: key, _from: CONCAT(\"conversations/\", @c), \
                     _to: CONCAT(\"documents/\", key)}} INTO conversation_part_edges"
            ),
            // 30 pull requests of its own for each of the first 50 parts.
            format!(
                "FOR n IN 1..50 FOR m IN 1..30 LET key = {part} \
                   LET pull = MD5(CONCAT(n, \"-\", m)) \
                   INSERT {{_key: pull, repository: \"example/demo\", number: n * 100 + m}} \
                     INTO pull_requests \
                   INSERT {{_key: CONCAT(key, \"_\", pull), _from: CONCAT(\"documents/\", key), \
                     _to: CONCAT(\"pull_requests/\", pull)}} INTO conversation_pull_edges"
            ),
        ] {
            talk.rows(&aql, json!({"c": ONE})).await;
        }
        let reply = talk
            .forget(json!({"conversation": ONE, "dry_run": true}))
            .await;
        assert_eq!(reply["parts"], 1_500);
        let reply = talk.forget(json!({"conversation": ONE})).await;
        assert_eq!(
            (&reply["parts"], &reply["removed"]),
            (&json!(1_500), &json!(true))
        );
        assert_eq!(talk.everything().await, clean);
    })
    .await;
}

#[tokio::test]
async fn forget_of_named_parts_keeps_the_others() {
    with_talk("talk_named", |talk| async move {
        let mut second = body("Second.", json!([]), json!([]));
        second["ended_at"] = json!(T2);
        talk.put(
            ONE,
            "t0001",
            &body("First.", json!([link(10)]), json!([pull(7)])),
        )
        .await;
        talk.put(ONE, "t0002", &second).await;
        // One that is not there is not counted.
        let parts = json!({"conversation": ONE, "parts": ["t0002", "t0009"]});
        let reply = talk.forget(parts).await;
        assert_eq!(
            (&reply["parts"], &reply["keys"]),
            (&json!(1), &json!(["t0002"]))
        );
        assert_eq!(talk.holding("Second.").await, BTreeSet::new());
        assert_eq!(talk.holding("First.").await.len(), 2);
        let row = talk.get(&format!("conversations/{ONE}")).await;
        assert_eq!((&row["parts"], &row["ended_at"]), (&json!(1), &json!(T1)));
        // The last part takes the row of the conversation along.
        talk.forget(json!({"conversation": ONE, "parts": ["t0001"]}))
            .await;
        assert_eq!(talk.holding(ONE).await, BTreeSet::new());
        assert_eq!(of("pull_requests", &talk.everything().await), 0);
    })
    .await;
}

#[tokio::test]
async fn a_dry_run_changes_nothing() {
    with_talk("talk_dry", |talk| async move {
        talk.put(
            ONE,
            "t0001",
            &body("First.", json!([link(10)]), json!([pull(7)])),
        )
        .await;
        let before = talk.everything().await;
        for params in [
            json!({"conversation": ONE, "dry_run": true}),
            json!({"conversation": ONE, "parts": ["t0001"], "dry_run": true}),
        ] {
            let reply = talk.forget(params).await;
            assert_eq!(
                (&reply["parts"], &reply["removed"]),
                (&json!(1), &json!(false))
            );
        }
        assert_eq!(talk.everything().await, before);
    })
    .await;
}

#[tokio::test]
async fn an_authored_link_to_a_part_is_counted() {
    with_talk("talk_authored", |talk| async move {
        talk.put(
            ONE,
            "t0001",
            &body("First.", json!([link(10)]), json!([pull(7)])),
        )
        .await;
        crud::create_collection(&talk.pool, "kg_demo_edges", Some(3))
            .await
            .unwrap();
        let id = format!("documents/{}", document_key(ONE, "t0001"));
        let edge = json!({"_key": "a", "_from": id, "_to": "documents/other"});
        crud::insert_documents(&talk.pool, "kg_demo_edges", &[edge], false)
            .await
            .unwrap();
        for dry_run in [true, false] {
            let reply = talk
                .forget(json!({"conversation": ONE, "dry_run": dry_run}))
                .await;
            assert_eq!(reply["links"], json!({"kg_demo_edges": 1}));
        }
        // It is somebody's own, so it stays and leads to nothing.
        assert!(!talk.get("kg_demo_edges/a").await.is_null());
    })
    .await;
}

#[tokio::test]
async fn a_file_that_becomes_private_loses_its_conversation_links() {
    with_talk("talk_private", |talk| async move {
        let sent = body("First.", json!([link(10), link(11)]), json!([]));
        talk.put(ONE, "t0001", &sent).await;
        let gone = |n: u32, reason: Value| {
            let mut op = json!({"op": "gone", "key": key(n)});
            if !reason.is_null() {
                op["reason"] = reason;
            }
            json!([op])
        };
        apply(&talk.pool, 1, gone(10, json!("private"))).await;
        let rows = talk.everything().await;
        assert_eq!(of("conversation_file_edges", &rows), 1);
        assert!(rows.values().all(|row| !row.to_string().contains(&key(10))));
        // The row of a file that was never read goes when it is deleted, and the link
        // must not lead to nothing.
        apply(&talk.pool, 2, gone(11, Value::Null)).await;
        assert_eq!(of("conversation_file_edges", &talk.everything().await), 0);
        assert_eq!(talk.holding("First.").await.len(), 2);
    })
    .await;
}

/// A key can come back as a folder in the batch that takes its file off.
#[tokio::test]
async fn a_file_that_becomes_a_folder_loses_its_conversation_links() {
    with_talk("talk_to_folder", |talk| async move {
        let sent = body("First.", json!([link(10), link(11)]), json!([]));
        talk.put(ONE, "t0001", &sent).await;
        let folder = json!({"kind": "folder", "dev": "1", "ino": "10", "btime": T1,
            "closed": null, "repo": false});
        let ops = json!([
            {"op": "gone", "key": key(10), "reason": "private"},
            {"op": "add", "key": key(10), "parent": "root", "name": "Work", "node": folder},
        ]);
        apply(&talk.pool, 1, ops).await;
        assert_eq!(of("conversation_file_edges", &talk.everything().await), 1);
    })
    .await;
}

/// A database from before conversations still takes such a batch.
#[tokio::test]
async fn a_map_without_conversations_takes_a_private_file_off() {
    with_temp_db("talk_older", Fixtures::Empty, |pool| async move {
        let file = include_str!("../../../config/schemas/home.yaml");
        let mut file = schema_apply::parse(file).unwrap();
        let newer = |name: &str| name.starts_with("conversation") || name == "pull_requests";
        file.collections.retain(|one| !newer(&one.name));
        file.edge_definitions.retain(|one| !newer(&one.name));
        for graph in &mut file.named_graphs {
            graph.edges.retain(|name| !newer(name));
        }
        schema_apply::apply(&pool, &file, ApplyOptions::default())
            .await
            .unwrap();
        let node = json!({"kind": "file", "dev": "1", "ino": "1", "btime": T1, "size": 5,
            "mtime": T1, "link": false});
        let add = json!({"op": "add", "key": key(1), "parent": "root", "name": "a", "node": node});
        apply(&pool, 0, json!([add])).await;
        let gone = json!({"op": "gone", "key": key(1), "reason": "private"});
        apply(&pool, 1, json!([gone])).await;
        let params = PutParams {
            body: None,
            ..call(ONE, "t0001", &body("x", json!([]), json!([])))
        };
        let config = HadesConfig::with_database(pool.database());
        let reply = conversations::put(&pool, &config, params).await.unwrap();
        assert_eq!(reply["held"], false);
        let params = serde_json::from_value(json!({"conversation": ONE})).unwrap();
        let error = conversations::forget(&pool, params).await.unwrap_err();
        assert!(error.to_string().contains("home.yaml"), "{error}");
    })
    .await;
}

/// A gone file whose reading stayed keeps its row and the links to it, until the person
/// forgets the reading. Then the row goes, and no edge may lead to where it was (g16).
#[tokio::test]
async fn home_forget_of_a_gone_file_takes_its_conversation_links() {
    with_talk("talk_gone_read", |talk| async move {
        let sent = body("First.", json!([link(10), link(11)]), json!([]));
        talk.put(ONE, "t0001", &sent).await;
        // A reading of file 10, as the reader of the map leaves it.
        let document = json!({"_key": key(10), "source": "home_map", "full_text": "Read."});
        crud::insert_documents(&talk.pool, "documents", &[document], false)
            .await
            .unwrap();
        let reading = json!({"_key": key(10), "_from": format!("home_files/{}", key(10)),
            "_to": format!("documents/{}", key(10))});
        crud::insert_documents(&talk.pool, "home_reading_edges", &[reading], false)
            .await
            .unwrap();
        // A gone file keeps its row only when its state says that it was read.
        let aql = "UPDATE @key WITH {state: \"current\"} IN home_files";
        let bind = json!({"key": key(10)});
        query::query(
            &talk.pool,
            aql,
            Some(&bind),
            None,
            false,
            ExecutionTarget::Writer,
        )
        .await
        .unwrap();
        apply(&talk.pool, 1, json!([{"op": "gone", "key": key(10)}])).await;
        assert_eq!(of("conversation_file_edges", &talk.everything().await), 2);

        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(
            dir.path(),
            std::os::unix::fs::PermissionsExt::from_mode(0o700),
        )
        .unwrap();
        let limits = FileLimits {
            max_file: 1_000,
            max_user: 1 << 20,
            reserve: 0,
        };
        let files = UserFiles::for_database(dir.path(), talk.pool.database(), limits).unwrap();
        let params = home::model::ForgetParams {
            user_files: Some(files),
            ..Default::default()
        };
        let told = home::forget(&talk.pool, params).await.unwrap();
        assert_eq!(told["removed"], 1, "{told}");
        assert!(talk.get(&format!("home_files/{}", key(10))).await.is_null());
        let rows = talk.everything().await;
        // The link to the other file and the part itself stay.
        assert_eq!(of("conversation_file_edges", &rows), 1);
        assert!(
            rows.values()
                .all(|row| row["_to"] != format!("home_files/{}", key(10)))
        );
        assert_eq!(talk.holding("First.").await.len(), 2);
    })
    .await;
}

/// A database that had the map before conversations gets their edges into its graph.
#[tokio::test]
async fn a_forced_apply_extends_the_graph_of_an_older_map() {
    with_temp_db("talk_graph", Fixtures::Empty, |pool| async move {
        let file = include_str!("../../../config/schemas/home.yaml");
        let file = schema_apply::parse(file).unwrap();
        let newer = |name: &str| name.starts_with("conversation") || name == "pull_requests";
        let mut older = file.clone();
        older.collections.retain(|one| !newer(&one.name));
        older.edge_definitions.retain(|one| !newer(&one.name));
        for graph in &mut older.named_graphs {
            graph.edges.retain(|name| !newer(name));
        }
        schema_apply::apply(&pool, &older, ApplyOptions::default())
            .await
            .unwrap();
        let options = ApplyOptions {
            force: true,
            ..ApplyOptions::default()
        };
        let result = schema_apply::apply(&pool, &file, options.clone())
            .await
            .unwrap();
        let added = [
            "home_map/conversation_part_edges",
            "home_map/conversation_file_edges",
            "home_map/conversation_pull_edges",
        ];
        assert_eq!(result.named_graph_edges_added, added);
        assert!(result.named_graph_edges_differing.is_empty());
        let graph = pool.reader().get("gharial/home_map").await.unwrap();
        let definitions = graph["graph"]["edgeDefinitions"].as_array().unwrap();
        assert_eq!(definitions.len(), 5);
        // Once more there is nothing to add.
        let again = schema_apply::apply(&pool, &file, options).await.unwrap();
        assert!(again.named_graph_edges_added.is_empty());
        assert!(again.named_graph_edges_differing.is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_home_read_and_home_forget_leave_conversations_alone() {
    with_talk("talk_home", |talk| async move {
        talk.put(
            ONE,
            "t0001",
            &body("First.", json!([link(10)]), json!([pull(7)])),
        )
        .await;
        let before = talk.holding(ONE).await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(
            dir.path(),
            std::os::unix::fs::PermissionsExt::from_mode(0o700),
        )
        .unwrap();
        let limits = FileLimits {
            max_file: 1_000,
            max_user: 1 << 20,
            reserve: 0,
        };
        let files = UserFiles::for_database(dir.path(), talk.pool.database(), limits).unwrap();
        let plan = home::reading::plan(&talk.pool, &Default::default(), None).await;
        assert!(plan.unwrap().documents.is_empty());
        let params = home::model::ForgetParams {
            with_links: true,
            user_files: Some(files),
            ..Default::default()
        };
        home::forget(&talk.pool, params).await.unwrap();
        assert_eq!(talk.holding(ONE).await, before);
    })
    .await;
}

/// The largest call that the shape allows is stored in one transaction.
#[tokio::test]
async fn the_largest_part_is_stored() {
    with_talk("talk_large", |talk| async move {
        let text = "word and ".repeat((MAX_PART_BYTES - 200_000) / 9);
        let pulls: Vec<Value> = (0..1_000).map(pull).collect();
        let reply = talk
            .put(ONE, "t0001", &body(&text, json!([]), json!(pulls)))
            .await;
        assert_eq!(
            (&reply["stored"], &reply["links"]),
            (&json!(true), &json!(1_000))
        );
        let reply = talk.forget(json!({"conversation": ONE})).await;
        assert_eq!(reply["removed"], true);
        assert_eq!(of("pull_requests", &talk.everything().await), 0);
    })
    .await;
}

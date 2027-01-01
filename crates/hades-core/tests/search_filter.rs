//! A search that is limited by declared fields, against a real server, one fresh
//! database per test (g16). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::collections::BTreeSet;
use std::future::Future;

use hades_core::HadesConfig;
use hades_core::db::search_filter::declared_fields;
use hades_core::db::{ArangoPool, crud, index};
use hades_core::dispatch::{DaemonCommand, dispatch};
use hades_core::schema_apply::{self, ApplyOptions};
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

#[allow(dead_code)]
#[path = "common/embedding_mock.rs"]
mod embedding_mock;

const MODEL: &str = "jinaai/jina-embeddings-v4";

struct Library {
    pool: ArangoPool,
    config: HadesConfig,
    _embedder: tokio::task::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

/// The row of a document, how near it is to every query, and its key.
type Row = (&'static str, f32, Value);

/// A vector that has this cosine to the one that the fake embedder gives each query.
fn near(cosine: f32) -> Vec<f32> {
    let mut vector = vec![0.0; 2048];
    vector[0] = cosine;
    vector[1] = (1.0 - cosine * cosine).sqrt();
    vector
}

impl Library {
    async fn insert(&self, collection: &str, rows: &[Value]) {
        crud::insert_documents(&self.pool, collection, rows, false)
            .await
            .unwrap();
    }

    async fn add(&self, rows: Vec<Row>) {
        for (key, cosine, mut row) in rows {
            row["_key"] = json!(key);
            self.insert("documents", &[row]).await;
            let chunk = json!({"_key": format!("{key}_c"), "parent_key": key, "text": key,
                "chunk_index": 0, "total_chunks": 1});
            self.insert("chunks", &[chunk]).await;
            let vector = json!({"_key": format!("{key}_v"), "parent_key": key,
                "chunk_key": format!("{key}_c"), "model": MODEL, "dimension": 2048,
                "embedding": near(cosine)});
            self.insert("embeddings", &[vector]).await;
        }
    }

    async fn ask(&self, mut params: Value) -> Result<Value, String> {
        params["text"] = json!("a question");
        params["hybrid"] = json!(false);
        let command = json!({"command": "db.query", "params": params});
        let command: DaemonCommand = serde_json::from_value(command).unwrap();
        dispatch(&self.pool, &self.config, command)
            .await
            .map_err(|error| error.to_string())
    }

    /// The documents that a filter leaves, the best first.
    async fn found(&self, filter: Value) -> Vec<String> {
        let reply = self
            .ask(json!({"filter": filter, "limit": 50}))
            .await
            .unwrap();
        assert_eq!(reply["filter"], filter);
        assert_eq!(
            (&reply["ranking"], &reply["ranking_reason"]),
            (&json!("exact"), &json!("filter"))
        );
        let rows = reply["results"].as_array().unwrap().iter();
        rows.map(|row| row["parent_key"].as_str().unwrap().to_owned())
            .collect()
    }
}

async fn with_library<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(Library) -> Fut + Send + 'static,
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
        f(Library {
            pool,
            config,
            _embedder: embedder,
            _dir: dir,
        })
        .await;
    })
    .await;
}

fn part(project: &str, speaker: &str, at: &str) -> Value {
    json!({"kind": "conversation", "project": project, "speaker": speaker, "started_at": at})
}

/// Two projects, a report, and a file that has none of these fields.
fn shelf() -> Vec<Row> {
    vec![
        (
            "a",
            0.9,
            part("one", "talk", "2026-11-30T10:00:00.000000000Z"),
        ),
        (
            "b",
            0.8,
            part("two", "talk", "2026-12-01T00:00:00.000000000Z"),
        ),
        (
            "c",
            0.7,
            part("two", "helper", "2026-12-15T10:00:00.000000000Z"),
        ),
        (
            "d",
            0.6,
            part("three", "talk", "2027-01-01T10:00:00.000000000Z"),
        ),
        ("file", 0.5, json!({"title": "A file"})),
    ]
}

#[tokio::test]
async fn one_project_alone() {
    with_library("filter_one", |library| async move {
        let rows: Vec<Value> = (0..200)
            .map(|n| {
                let mut row = part("loud", "talk", "2026-12-01T10:00:00.000000000Z");
                row["_key"] = json!(format!("loud{n}"));
                row
            })
            .collect();
        library.insert("documents", &rows).await;
        let vectors: Vec<Value> = (0..200)
            .map(|n| {
                json!({"_key": format!("v{n}"), "parent_key": format!("loud{n}"),
                    "chunk_key": format!("c{n}"), "model": MODEL, "dimension": 2048,
                    "embedding": near(0.9)})
            })
            .collect();
        library.insert("embeddings", &vectors).await;
        let quiet = part("quiet", "talk", "2026-12-01T10:00:00.000000000Z");
        library.add(vec![("q", 0.1, quiet)]).await;
        assert_eq!(library.found(json!({"project": "quiet"})).await, ["q"]);
        let all = library.ask(json!({"limit": 10})).await.unwrap();
        let keys = all["results"].as_array().unwrap().iter();
        assert!(keys.clone().count() == 10 && keys.into_iter().all(|row| row["parent_key"] != "q"));
    })
    .await;
}

#[tokio::test]
async fn each_form_of_a_condition() {
    with_library("filter_forms", |library| async move {
        library.add(shelf()).await;
        for (filter, expected) in [
            // Two filters must both hold.
            (json!({"project": "two", "speaker": "talk"}), vec!["b"]),
            // Any of two values.
            (json!({"project": ["one", "three"]}), vec!["a", "d"]),
            // A `not` also gives rows without the field.
            (
                json!({"speaker": {"not": "helper"}}),
                vec!["a", "b", "d", "file"],
            ),
            // `from` is included and `to` is not.
            (
                json!({"started_at": {"from": "2026-12-01", "to": "2027-01-01"}}),
                vec!["b", "c"],
            ),
            (
                json!({"started_at": {"from": "2026-12-01T00:00:00.000000000Z"}}),
                vec!["b", "c", "d"],
            ),
            (
                json!({"started_at": {"to": "2026-12-01T00:00:00.000000000Z"}}),
                vec!["a"],
            ),
            // A number is below every text, and is no date.
            (json!({"started_at": {"from": 1}}), vec![]),
            (json!({"project": 1}), vec![]),
        ] {
            assert_eq!(library.found(filter.clone()).await, expected, "{filter}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_declared_list_field_matches_one_of_its_values() {
    with_library("filter_list", |library| async move {
        let file = "collections:\n  - name: documents\n    type: document\n    \
                    lookup_fields: ['tags[*]']\n";
        let file = schema_apply::parse(file).unwrap();
        let force = ApplyOptions {
            force: true,
            ..ApplyOptions::default()
        };
        schema_apply::apply(&library.pool, &file, force)
            .await
            .unwrap();
        library
            .add(vec![
                ("a", 0.9, json!({"tags": ["red", "blue"]})),
                ("b", 0.8, json!({"tags": ["green"]})),
                ("c", 0.7, json!({"tags": "red"})),
                ("d", 0.6, json!({})),
            ])
            .await;
        assert_eq!(library.found(json!({"tags": "blue"})).await, ["a"]);
        assert_eq!(
            library.found(json!({"tags": ["blue", "green"]})).await,
            ["a", "b"]
        );
        assert_eq!(
            library.found(json!({"tags": {"not": "blue"}})).await,
            ["b", "c", "d"]
        );
        let refused = library
            .ask(json!({"filter": {"tags": {"from": "a"}}}))
            .await;
        assert!(refused.unwrap_err().contains("list"));

        // The lookup of single rows knows such a field too.
        let lookup = json!({"command": "db.lookup",
            "params": {"collection": "documents", "field": "tags", "value": "blue"}});
        let lookup: DaemonCommand = serde_json::from_value(lookup).unwrap();
        let reply = dispatch(&library.pool, &library.config, lookup)
            .await
            .unwrap();
        assert_eq!(reply["count"], 1);
        assert_eq!(reply["documents"][0]["_key"], "a");
    })
    .await;
}

#[tokio::test]
async fn a_field_that_a_schema_declares_later_can_be_used_at_once() {
    with_library("filter_later", |library| async move {
        let row = |mood: &str| json!({"mood": mood});
        library
            .add(vec![("a", 0.9, row("glad")), ("b", 0.8, row("calm"))])
            .await;
        let refused = library.ask(json!({"filter": {"mood": "calm"}})).await;
        assert!(refused.unwrap_err().contains("mood"));
        index::ensure_lookup_index(&library.pool, "documents", "mood")
            .await
            .unwrap();
        assert_eq!(library.found(json!({"mood": "calm"})).await, ["b"]);
    })
    .await;
}

#[tokio::test]
async fn an_undeclared_field_is_refused_and_the_declared_ones_are_named() {
    with_library("filter_undeclared", |library| async move {
        let error = library
            .ask(json!({"filter": {"full_text": "x"}}))
            .await
            .unwrap_err();
        for name in ["full_text", "project", "speaker", "started_at", "kind"] {
            assert!(error.contains(name), "{error}");
        }
        let fields = declared_fields(&library.pool, "documents").await.unwrap();
        let fields: BTreeSet<&str> = fields.iter().map(String::as_str).collect();
        let shipped = [
            "branch",
            "kind",
            "project",
            "source",
            "speaker",
            "started_at",
        ];
        assert_eq!(fields, BTreeSet::from(shipped));
        let none = declared_fields(&library.pool, "not_there").await.unwrap();
        assert!(none.is_empty());

        let orient = json!({"command": "orient", "params": {}});
        let orient: DaemonCommand = serde_json::from_value(orient).unwrap();
        let reply = dispatch(&library.pool, &library.config, orient)
            .await
            .unwrap();
        let profiles = reply["profiles"].as_array().unwrap();
        let default = profiles
            .iter()
            .find(|one| one["name"] == "default")
            .unwrap();
        assert_eq!(default["filter_fields"], json!(shipped));
    })
    .await;
}

#[tokio::test]
async fn a_filter_on_the_code_profile_uses_the_fields_of_codebase_files() {
    with_library("filter_code", |library| async move {
        // The shipped file declares none there, so one is declared here.
        let field = "language".to_owned();
        index::ensure_lookup_index(&library.pool, "codebase_files", &field)
            .await
            .unwrap();
        let fields = declared_fields(&library.pool, "codebase_files")
            .await
            .unwrap();
        assert!(fields.contains(&field), "{fields:?}");
        for (key, value) in [("a", "x"), ("b", "y")] {
            let row = json!({"_key": key, field.as_str(): value});
            library.insert("codebase_files", &[row]).await;
            let vector = json!({"_key": key, "file_key": key, "chunk_key": key, "model": MODEL,
                "dimension": 2048, "embedding": near(0.5)});
            library.insert("codebase_embeddings", &[vector]).await;
        }
        let ask = json!({"collection": "codebase", "filter": {field.as_str(): "y"}});
        let reply = library.ask(ask).await.unwrap();
        assert_eq!(reply["result_count"], 1);
        assert_eq!(reply["results"][0]["file_key"], "b");
        let refused = library
            .ask(json!({"collection": "codebase", "filter": {"speaker": "talk"}}))
            .await;
        assert!(refused.unwrap_err().contains("codebase_files"));
    })
    .await;
}

#[tokio::test]
async fn figures_follow_the_filter() {
    with_library("filter_figures", |library| async move {
        for name in ["figures", "figure_embeddings"] {
            crud::create_collection(&library.pool, name, Some(2))
                .await
                .unwrap();
        }
        library.add(shelf()).await;
        for key in ["a", "b"] {
            let figure = json!({"_key": format!("{key}_f"), "parent_key": key, "kind": "file"});
            library.insert("figures", &[figure]).await;
            let vector = json!({"_key": format!("{key}_f"), "parent_key": key,
                "figure_key": format!("{key}_f"), "model": MODEL, "dimension": 2048,
                "embedding": near(0.5)});
            library.insert("figure_embeddings", &[vector]).await;
        }
        let reply = library
            .ask(json!({"filter": {"project": "two"}}))
            .await
            .unwrap();
        assert_eq!(reply["figures_state"], "ok", "{reply}");
        assert_eq!(reply["figure_count"], 1);
        assert_eq!(reply["figures"][0]["parent_key"], "b");
        assert_eq!(reply["figures_ranking_reason"], "filter");
    })
    .await;
}

#[tokio::test]
async fn a_filter_that_matches_nothing_gives_no_result_and_no_error() {
    with_library("filter_nothing", |library| async move {
        library.add(shelf()).await;
        assert!(
            library
                .found(json!({"project": "nowhere"}))
                .await
                .is_empty()
        );
    })
    .await;
}

#[tokio::test]
async fn without_a_filter_the_request_and_the_answer_are_as_before() {
    with_library("filter_none", |library| async move {
        library.add(shelf()).await;
        let reply = library.ask(json!({"limit": 5})).await.unwrap();
        assert_eq!(reply["result_count"], 5);
        assert!(reply.get("filter").is_none());
        assert_ne!(reply["ranking_reason"], "filter");
        let command = json!({"command": "db.query", "params": {"text": "x"}});
        let command: DaemonCommand = serde_json::from_value(command).unwrap();
        let sent = serde_json::to_value(command).unwrap();
        assert!(sent["params"].get("filter").is_none());
    })
    .await;
}

#[tokio::test]
async fn without_a_filter_both_come_by_rank() {
    with_library("filter_both", |library| async move {
        library.add(shelf()).await;
        let reply = library.ask(json!({"limit": 5})).await.unwrap();
        let rows = reply["results"].as_array().unwrap();
        let keys: Vec<&str> = rows
            .iter()
            .map(|r| r["parent_key"].as_str().unwrap())
            .collect();
        assert_eq!(keys, ["a", "b", "c", "d", "file"]);
    })
    .await;
}

#[tokio::test]
async fn a_hit_of_a_conversation_shows_its_date() {
    with_library("filter_hit", |library| async move {
        let mut said = part("one", "talk", "2026-11-30T10:00:00.000000000Z");
        said["ended_at"] = json!("2026-11-30T11:00:00.000000000Z");
        said["title"] = json!("A talk");
        said["conversation"] = json!("5d41402abc4b2a76b9719d911017c592");
        said["part"] = json!("t0001");
        said["sha256"] = json!("0".repeat(64));
        let file = json!({"title": "A file", "speaker": "nobody"});
        library
            .add(vec![("said", 0.9, said.clone()), ("file", 0.5, file)])
            .await;
        let reply = library.ask(json!({})).await.unwrap();
        let hit = &reply["results"][0];
        for field in [
            "kind",
            "speaker",
            "project",
            "title",
            "conversation",
            "part",
            "started_at",
            "ended_at",
        ] {
            assert_eq!(hit[field], said[field], "{field}");
        }
        assert!(hit.get("sha256").is_none());
        let other = &reply["results"][1];
        assert_eq!(other["title"], "A file");
        assert!(other.get("speaker").is_none() && other.get("kind").is_none());
    })
    .await;
}

#[tokio::test]
async fn only_files_with_a_not() {
    with_library("filter_files", |library| async move {
        library.add(shelf()).await;
        let files = json!({"kind": {"not": "conversation"}});
        assert_eq!(library.found(files).await, ["file"]);
    })
    .await;
}

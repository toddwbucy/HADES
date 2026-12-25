//! The summary of the home folder map against a real server, one fresh database
//! per test (g11, s55). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::future::Future;

use hades_core::db::{ArangoPool, crud};
use hades_core::dispatch::HandlerError;
use hades_core::home::{self, model::ApplyParams};
use hades_core::nav::{GROUPS, HEAD, LINKS};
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

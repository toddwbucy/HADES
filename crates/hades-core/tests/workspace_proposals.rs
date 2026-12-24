//! Workspace proposals and the authored graph they commit into, against a
//! disposable database (g8).
use std::collections::BTreeMap;

use hades_core::db::{ArangoPool, crud, index};
use hades_core::dispatch::{DaemonCommand, dispatch};
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_core::workspace::{self, Caller, CallerRole, DEFAULT_GRAPH, PROPOSALS, WriteRequest};
use serde_json::{Value, json};

fn person() -> Caller {
    Caller {
        name: "laptop".into(),
        role: CallerRole::Person,
        user: Some("laptop".into()),
    }
}

/// Create a workspace and return its id.
async fn create(pool: &ArangoPool, request_id: &str) -> String {
    let mut request: WriteRequest = serde_json::from_value(
        json!({"request_id": request_id, "operation": {"op": "create", "name": "n"}}),
    )
    .unwrap();
    request.caller = Some(person());
    let receipt = workspace::write(pool, request).await.unwrap();
    receipt["workspace"].as_str().unwrap().to_owned()
}

/// The names `db.graph.list` returns.
async fn graphs(pool: &ArangoPool) -> Vec<String> {
    let listed = dispatch(pool, &Default::default(), DaemonCommand::DbGraphList {})
        .await
        .unwrap();
    listed["graphs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|graph| graph["name"].as_str().unwrap().to_owned())
        .collect()
}

/// Every collection that is not a system one, with its type.
async fn collections(pool: &ArangoPool) -> BTreeMap<String, u32> {
    crud::list_collections(pool, true)
        .await
        .unwrap()
        .into_iter()
        .map(|c| (c.name, c.collection_type))
        .collect()
}

#[tokio::test]
async fn the_first_workspace_makes_the_notes_graph() {
    with_temp_db("ws_proposals", Fixtures::Empty, |pool| async move {
        let first = create(&pool, "r1").await;
        assert_eq!(graphs(&pool).await, [DEFAULT_GRAPH]);
        let made = collections(&pool).await;
        assert_eq!(made.get("notes_nodes"), Some(&2));
        assert_eq!(made.get("notes_edges"), Some(&3));
        for field in ["workspace", "status"] {
            let indexes = index::list_indexes(&pool, PROPOSALS).await.unwrap();
            assert_eq!(
                indexes.iter().filter(|i| i.fields == [field]).count(),
                1,
                "{field}"
            );
        }

        assert_ne!(create(&pool, "r2").await, first);
        assert_eq!(graphs(&pool).await, [DEFAULT_GRAPH]);
        assert_eq!(collections(&pool).await, made);
    })
    .await;
}

/// The two calls meet in every step of making the collections and the graph.
/// Neither may fail for coming second.
#[tokio::test]
async fn two_first_workspaces_at_once_share_one_notes_graph() {
    with_temp_db("ws_proposals", Fixtures::Empty, |pool| async move {
        let (first, second) = tokio::join!(create(&pool, "r1"), create(&pool, "r2"));
        assert_ne!(first, second);
        assert_eq!(graphs(&pool).await, [DEFAULT_GRAPH]);
    })
    .await;
}

#[tokio::test]
async fn a_taken_name_does_not_stop_a_workspace() {
    with_temp_db("ws_proposals", Fixtures::Empty, |pool| async move {
        crud::create_collection(&pool, "notes_nodes", Some(2))
            .await
            .unwrap();
        crud::insert_document(
            &pool,
            "notes_nodes",
            &json!({"_key": "mine", "title": "not a graph row"}),
        )
        .await
        .unwrap();
        let row = || crud::get_document(&pool, "notes_nodes", "mine");
        let before: Value = row().await.unwrap();

        create(&pool, "r1").await;
        // The whole row, `_rev` included, so a rewrite with equal fields shows.
        assert_eq!(row().await.unwrap(), before);
        assert_eq!(
            crud::count_collection(&pool, "notes_nodes").await.unwrap(),
            1
        );
        assert!(graphs(&pool).await.is_empty());
        assert!(!collections(&pool).await.contains_key("notes_edges"));
    })
    .await;
}

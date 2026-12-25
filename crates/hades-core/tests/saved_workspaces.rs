//! Saved workspaces in the graph, against a disposable database (g12).
use std::future::Future;

use hades_core::db::{ArangoPool, crud};
use hades_core::dispatch::{DaemonCommand, dispatch};
use hades_core::schema_apply::{self, ApplyOptions, ApplyResult, SchemaFile};
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_core::workspace::{
    self, Caller, CallerRole, DEFAULT_GRAPH, SAVED_EDGES, SAVED_GRAPH, SAVED_NODES, SAVED_VECTORS,
    WriteRequest,
};
use serde_json::{Value, json};

/// The node collection of the authored graph `notes`.
const NOTES_NODES: &str = "notes_nodes";

fn home_schema() -> SchemaFile {
    schema_apply::parse(include_str!("../../../config/schemas/home.yaml"))
        .expect("home.yaml must parse")
}

/// `home.yaml` as it was before it held saved workspaces.
fn home_schema_without_saves() -> SchemaFile {
    let mut file = home_schema();
    let layer = [SAVED_NODES, SAVED_EDGES, SAVED_VECTORS, NOTES_NODES];
    file.collections
        .retain(|c| !layer.contains(&c.name.as_str()));
    file.edge_definitions.retain(|e| e.name != SAVED_EDGES);
    file.named_graphs.retain(|g| g.name != SAVED_GRAPH);
    file
}

async fn apply(pool: &ArangoPool, file: &SchemaFile, force: bool) -> ApplyResult {
    let options = ApplyOptions {
        dry_run: false,
        force,
    };
    schema_apply::apply(pool, file, options).await.unwrap()
}

/// Run `f` on a fresh database with `home.yaml` applied.
///
/// The shipped file is applied, so a test cannot pass on a layout that no
/// user's database has.
async fn with_saved<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    with_temp_db(tag, Fixtures::Empty, |pool| async move {
        apply(&pool, &home_schema(), false).await;
        f(pool).await;
    })
    .await;
}

/// Create a workspace as the person.
async fn create(pool: &ArangoPool, request_id: &str) {
    let mut request: WriteRequest = serde_json::from_value(
        json!({"request_id": request_id, "operation": {"op": "create", "name": "n"}}),
    )
    .unwrap();
    request.caller = Some(Caller {
        name: "laptop".into(),
        role: CallerRole::Person,
        user: Some("laptop".into()),
    });
    workspace::write(pool, request).await.unwrap();
}

/// The edge definitions of the graph `name` as `db.graph.list` shows them, or
/// `None` when it lists no such graph.
async fn graph(pool: &ArangoPool, name: &str) -> Option<Vec<Value>> {
    let listed = dispatch(pool, &Default::default(), DaemonCommand::DbGraphList {})
        .await
        .unwrap();
    let graphs = listed["graphs"].as_array().unwrap();
    let found = graphs.iter().find(|graph| graph["name"] == name)?;
    Some(found["edge_definitions"].as_array().unwrap().clone())
}

/// Sorted, because the server chooses the order it reports them in.
fn sorted(names: &Value) -> Vec<&str> {
    let mut names: Vec<&str> = names
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    names.sort_unstable();
    names
}

#[tokio::test]
async fn the_layer_applies_to_a_new_database() {
    with_saved("saved_new", |pool| async move {
        let definitions = graph(&pool, SAVED_GRAPH).await.expect("the graph is made");
        assert_eq!(definitions.len(), 1, "{definitions:?}");
        assert_eq!(definitions[0]["collection"], SAVED_EDGES);
        assert_eq!(sorted(&definitions[0]["from"]), [SAVED_NODES]);
        assert_eq!(
            sorted(&definitions[0]["to"]),
            [
                "codebase_files",
                "codebase_symbols",
                "documents",
                "home_files",
                "home_folders",
                NOTES_NODES,
                SAVED_NODES,
            ]
        );
    })
    .await;
}

#[tokio::test]
async fn the_layer_applies_on_top_of_an_older_database() {
    with_temp_db("saved_older", Fixtures::Empty, |pool| async move {
        apply(&pool, &home_schema_without_saves(), false).await;
        create(&pool, "r1").await;
        assert!(graph(&pool, SAVED_GRAPH).await.is_none());
        let notes = graph(&pool, DEFAULT_GRAPH).await;
        assert!(notes.is_some());

        let mut before = Vec::new();
        for collection in [NOTES_NODES, "documents", "home_files"] {
            crud::insert_document(&pool, collection, &json!({"_key": "mine", "title": "t"}))
                .await
                .unwrap();
            let row = crud::get_document(&pool, collection, "mine").await.unwrap();
            before.push((collection, row));
        }

        let applied = apply(&pool, &home_schema(), true).await;
        // The three of a save. `notes_nodes` was there: the workspace made it.
        assert_eq!(applied.collections_created, 3);
        assert_eq!(applied.named_graphs_created, 1);

        // The whole row, `_rev` included, so a rewrite with equal fields shows.
        for (collection, row) in before {
            let after = crud::get_document(&pool, collection, "mine").await.unwrap();
            assert_eq!(after, row, "{collection}");
        }
        assert!(graph(&pool, SAVED_GRAPH).await.is_some());
        assert_eq!(graph(&pool, DEFAULT_GRAPH).await, notes);
    })
    .await;
}

/// The schema file makes `notes_nodes` first, so `kg_create` meets it here
/// where it made it itself before (g12).
#[tokio::test]
async fn the_first_workspace_still_makes_the_notes_graph() {
    with_saved("saved_notes", |pool| async move {
        assert!(graph(&pool, DEFAULT_GRAPH).await.is_none());
        create(&pool, "r1").await;
        assert!(graph(&pool, DEFAULT_GRAPH).await.is_some());
    })
    .await;
}

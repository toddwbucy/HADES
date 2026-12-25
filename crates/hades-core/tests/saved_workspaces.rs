//! Saved workspaces in the graph, against a disposable database (g12).
use std::collections::BTreeMap;
use std::future::Future;

use hades_core::db::{ArangoPool, crud};
use hades_core::dispatch::{DaemonCommand, HandlerError, dispatch};
use hades_core::schema_apply::{self, ApplyOptions, ApplyResult, SchemaFile};
use hades_core::service::handler_error_code;
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_core::workspace::{
    self, Caller, CallerRole, DEFAULT_GRAPH, ENTRIES, MAX_TEXT_BYTES, SAVED_EDGES, SAVED_GRAPH,
    SAVED_NODES, SAVED_VECTORS, WORKSPACES, WriteRequest,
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

/// `home.yaml` with one part of the saved layer left out: a collection, or the
/// graph. The graph goes with a collection, because it cannot stand without it.
fn home_schema_lacking(part: &str) -> SchemaFile {
    let mut file = home_schema();
    file.collections.retain(|c| c.name != part);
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

fn person() -> Caller {
    Caller {
        name: "laptop".into(),
        role: CallerRole::Person,
        user: Some("laptop".into()),
    }
}

fn agent() -> Caller {
    Caller {
        name: "reader".into(),
        role: CallerRole::Agent,
        user: Some("laptop".into()),
    }
}

async fn try_write(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    operation: Value,
) -> Result<Value, HandlerError> {
    let mut request: WriteRequest =
        serde_json::from_value(json!({"request_id": request_id, "operation": operation})).unwrap();
    request.caller = Some(caller);
    workspace::write(pool, request).await
}

async fn write(pool: &ArangoPool, caller: Caller, request_id: &str, operation: Value) -> Value {
    try_write(pool, caller, request_id, operation)
        .await
        .unwrap()
}

async fn read(pool: &ArangoPool, operation: Value) -> Value {
    let request = serde_json::from_value(json!({"operation": operation})).unwrap();
    workspace::read(pool, request).await.unwrap()
}

/// Create a workspace as the person, and return its id.
async fn create(pool: &ArangoPool, request_id: &str) -> String {
    let operation = json!({"op": "create", "name": "Reading list"});
    let receipt = write(pool, person(), request_id, operation).await;
    receipt["workspace"].as_str().unwrap().to_owned()
}

/// Add entries as the person. Their ids count on from the workspace's last.
async fn add(pool: &ArangoPool, request_id: &str, ws: &str, entries: Value) {
    let operation = json!({"op": "add", "workspace": ws, "entries": entries});
    write(pool, person(), request_id, operation).await;
}

async fn rename(pool: &ArangoPool, caller: Caller, request_id: &str, ws: &str, name: &str) {
    let operation = json!({"op": "rename", "workspace": ws, "name": name});
    write(pool, caller, request_id, operation).await;
}

/// Two documents with a passage of the first, and a workspace: an item on each
/// document, a note on the first item, a note on the workspace and a pin. They
/// are entries 1 to 5, and the last event is 3. Returns the workspace's id.
async fn setup(pool: &ArangoPool) -> String {
    for (collection, row) in [
        ("documents", json!({"_key": "paper-1", "title": "paper-1"})),
        ("documents", json!({"_key": "paper-2", "title": "paper-2"})),
        (
            "chunks",
            json!({"_key": "paper-1-c1", "parent_key": "paper-1", "text": "t"}),
        ),
    ] {
        crud::insert_document(pool, collection, &row).await.unwrap();
    }
    let ws = create(pool, "setup-1").await;
    let items = json!([
        {"kind": "item", "target": "documents/paper-1"},
        {"kind": "item", "target": "documents/paper-2"},
    ]);
    add(pool, "setup-2", &ws, items).await;
    let others = json!([
        {"kind": "note", "text": "on the first", "on": format!("{ws}-1")},
        {"kind": "note", "text": "on the whole"},
        {"kind": "pin", "target": "documents/paper-1", "note": "see 4"},
    ]);
    add(pool, "setup-3", &ws, others).await;
    ws
}

async fn state(pool: &ArangoPool, ws: &str) -> Value {
    read(pool, json!({"op": "state", "workspace": ws})).await
}

async fn event_seq(pool: &ArangoPool, ws: &str) -> u64 {
    state(pool, ws).await["workspace"]["event_seq"]
        .as_u64()
        .unwrap()
}

/// Propose a save that names the event `sequence`.
async fn save_at(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    ws: &str,
    sequence: u64,
) -> Result<Value, HandlerError> {
    let draft = json!({"kind": "workspace", "sequence": sequence});
    let operation = json!({"op": "propose", "workspace": ws, "draft": draft});
    try_write(pool, caller, request_id, operation).await
}

/// Read the workspace, and propose a save of what was read.
async fn save(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    ws: &str,
) -> Result<Value, HandlerError> {
    let sequence = event_seq(pool, ws).await;
    save_at(pool, caller, request_id, ws, sequence).await
}

/// Read the workspace, and record a pending save again as it now is.
async fn revise(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    proposal: &str,
    revision: u64,
) -> Value {
    let ws = workspace::proposal_workspace(proposal).unwrap();
    let draft = json!({"kind": "workspace", "sequence": event_seq(pool, ws).await});
    let operation =
        json!({"op": "revise", "proposal": proposal, "revision": revision, "draft": draft});
    write(pool, caller, request_id, operation).await
}

/// The pending proposals of a workspace, oldest first.
async fn pending(pool: &ArangoPool, ws: &str) -> Vec<Value> {
    let reply = read(pool, json!({"op": "proposals", "workspace": ws})).await;
    reply["proposals"].as_array().unwrap().clone()
}

async fn count(pool: &ArangoPool, collection: &str) -> u64 {
    crud::count_collection(pool, collection).await.unwrap()
}

/// How many rows each collection of the database holds. A collection that is
/// made shows here too.
async fn all_counts(pool: &ArangoPool) -> BTreeMap<String, u64> {
    let mut counts = BTreeMap::new();
    for collection in crud::list_collections(pool, true).await.unwrap() {
        let rows = count(pool, &collection.name).await;
        counts.insert(collection.name, rows);
    }
    counts
}

#[track_caller]
fn conflict(result: Result<Value, HandlerError>, message: &str) {
    let error = result.unwrap_err();
    assert_eq!(handler_error_code(&error), "CONFLICT", "{error:?}");
    assert_eq!(error.to_string(), message);
}

/// An entry row as the store writes it, with the fields of its kind.
fn stored(ws: &str, number: u64, fields: Value) -> Value {
    let mut row = json!({
        "_key": format!("{ws}-{number}"), "format": 1, "workspace": ws, "seq": number,
        "added_by": person(), "label": null, "added_at": "2026-12-24T00:00:00.000000Z",
        "revision": 1, "removed": false, "removed_by": null, "removed_at": null,
        "changed_by": null, "changed_at": null,
    });
    row.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    row
}

/// Notes numbered from `first` that hold `bytes` as JSON the way a save holds
/// them.
fn notes_of(ws: &str, first: u64, on: Option<u64>, bytes: usize) -> Vec<Value> {
    let on = on.map(|number| format!("{ws}-{number}"));
    let note = |number: u64, text: String| {
        stored(ws, number, json!({"kind": "note", "text": text, "on": on}))
    };
    let held = |rows: &[Value]| {
        let notes: Vec<Value> = rows
            .iter()
            .map(|row| {
                json!({
                    "entry": row["_key"], "text": row["text"], "added_by": row["added_by"],
                    "added_at": row["added_at"],
                })
            })
            .collect();
        json_bytes(&json!(notes))
    };
    let mut rows: Vec<Value> = (first..first + 5)
        .map(|number| note(number, "n".repeat(MAX_TEXT_BYTES)))
        .collect();
    rows.push(note(first + 5, String::new()));
    let room = bytes - held(&rows);
    assert!(room <= MAX_TEXT_BYTES, "{room}");
    rows[5]["text"] = json!("n".repeat(room));
    assert_eq!(held(&rows), bytes);
    rows
}

fn json_bytes(value: &Value) -> usize {
    serde_json::to_vec(value).unwrap().len()
}

/// An item whose excerpt is `bytes` long.
fn item_of(ws: &str, number: u64, bytes: usize) -> Value {
    let excerpt = "x".repeat(bytes);
    let target = "documents/paper-1";
    let fields = json!({"kind": "item", "target": target, "excerpt": excerpt});
    stored(ws, number, fields)
}

/// Items that a save counts as `bytes`: each one's row and 2,048 for its edge.
fn items_of(ws: &str, bytes: usize) -> Vec<Value> {
    let measure = |row: &Value| json_bytes(row) + 2_048;
    // Every number has four digits, so the full rows are of one size.
    let each = measure(&item_of(ws, 1_000, MAX_TEXT_BYTES));
    let full = bytes / each - 1;
    let last = 1_000 + full as u64;
    let mut rows: Vec<Value> = (1_000..last)
        .map(|number| item_of(ws, number, MAX_TEXT_BYTES))
        .collect();
    // What the full rows leave is shared by two, so that neither excerpt is
    // over its own limit.
    let bare = measure(&item_of(ws, last, 0));
    let room = bytes - full * each - 2 * bare;
    rows.push(item_of(ws, last, room / 2));
    rows.push(item_of(ws, last + 1, room - room / 2));
    assert_eq!(rows.iter().map(measure).sum::<usize>(), bytes);
    rows
}

/// Put entries into a workspace that has none, and set its counters to match.
async fn plant(pool: &ArangoPool, ws: &str, rows: &[Value]) {
    for some in rows.chunks(200) {
        crud::insert_documents(pool, ENTRIES, some, false)
            .await
            .unwrap();
    }
    let last = &rows[rows.len() - 1]["seq"];
    let counters = json!({"entry_seq": last, "live_entries": rows.len()});
    crud::update_document(pool, WORKSPACES, ws, &counters)
        .await
        .unwrap();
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

#[tokio::test]
async fn a_save_holds_what_the_workspace_held() {
    with_saved("saved", |pool| async move {
        let ws = setup(&pool).await;
        let receipt = save(&pool, agent(), "s1", &ws).await.unwrap();
        assert_eq!(
            (&receipt["kind"], &receipt["entry_count"]),
            (&json!("workspace"), &json!(3))
        );
        rename(&pool, person(), "s2", &ws, "Another name").await;
        let row = pending(&pool, &ws).await[0].clone();
        let held = &row["draft"]["held"];
        assert_eq!(held["name"], "Reading list");
        assert_eq!(
            held["entries"],
            json!([format!("{ws}-1"), format!("{ws}-2"), format!("{ws}-3")])
        );
        assert_eq!(held["entry_count"], 3);
        assert_eq!(held["notes"].as_array().unwrap().len(), 1);
        assert_eq!(held["notes"][0]["entry"], format!("{ws}-4"));
        assert_eq!(held["notes"][0]["text"], "on the whole");
        assert_eq!(held["notes"][0]["added_by"]["name"], "laptop");
        assert_eq!(
            row["proposed_by"],
            json!({"name": "reader", "role": "agent", "user": "laptop"})
        );
        for collection in [SAVED_NODES, SAVED_EDGES, SAVED_VECTORS] {
            assert_eq!(count(&pool, collection).await, 0, "{collection}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_save_of_a_workspace_that_moved_is_refused() {
    with_saved("saved_moved", |pool| async move {
        let ws = setup(&pool).await;
        add(&pool, "a1", &ws, json!([{"kind": "note", "text": "later"}])).await;
        let before = all_counts(&pool).await;
        conflict(
            save_at(&pool, agent(), "s1", &ws, 3).await,
            &format!("workspace '{ws}' changed at event 4, after event 3 that the draft names"),
        );
        match save_at(&pool, agent(), "s2", &ws, 5).await {
            Err(HandlerError::InvalidParameter { name, reason }) => assert_eq!(
                (name.as_str(), reason),
                (
                    "draft.sequence",
                    format!("workspace '{ws}' is at event 4, and the draft names event 5")
                )
            ),
            other => panic!("expected a refusal, got {other:?}"),
        }
        assert_eq!(all_counts(&pool).await, before);

        // No save holds a pin, so event 4 is still what the proposer read.
        let pin = json!([{"kind": "pin", "target": "documents/paper-2"}]);
        add(&pool, "a2", &ws, pin).await;
        assert_eq!(event_seq(&pool, &ws).await, 5);
        save_at(&pool, agent(), "s3", &ws, 4).await.unwrap();
        assert_eq!(pending(&pool, &ws).await[0]["draft"]["sequence"], 4);
    })
    .await;
}

/// Review Focus 4. A database made before the layer, then one with each part of
/// it left out.
#[tokio::test]
async fn a_database_without_the_layer_is_refused_by_name() {
    let no_graph =
        format!("graph '{SAVED_GRAPH}' with edges from '{SAVED_NODES}' in '{SAVED_EDGES}'");
    let collection = |name: &str| format!("collection '{name}'");
    for (file, what) in [
        (None, collection(SAVED_NODES)),
        (
            Some(home_schema_lacking(SAVED_NODES)),
            collection(SAVED_NODES),
        ),
        (
            Some(home_schema_lacking(SAVED_VECTORS)),
            collection(SAVED_VECTORS),
        ),
        (
            Some(home_schema_lacking(SAVED_EDGES)),
            collection(SAVED_EDGES),
        ),
        (Some(home_schema_lacking(SAVED_GRAPH)), no_graph),
    ] {
        with_temp_db("saved_none", Fixtures::Empty, |pool| async move {
            if let Some(file) = file {
                apply(&pool, &file, false).await;
            }
            let ws = create(&pool, "r1").await;
            let before = all_counts(&pool).await;
            conflict(
                save(&pool, agent(), "s1", &ws).await,
                &format!(
                    "database '{}' takes no saved workspace: {what} is missing. config/schemas/home.yaml declares it, and an operator applies that file on the backend host",
                    pool.database()
                ),
            );
            assert_eq!(all_counts(&pool).await, before);
            assert!(graph(&pool, SAVED_GRAPH).await.is_none());

            let node = json!({"kind": "node", "label": "Claim"});
            let operation = json!({"op": "propose", "workspace": ws, "draft": node});
            write(&pool, agent(), "s2", operation).await;
        })
        .await;
    }
}

/// Each bound one byte over. `save.rs` tests that the byte before is taken.
#[tokio::test]
async fn each_bound_of_a_save_is_refused_before_a_write() {
    with_saved("saved_bounds", |pool| async move {
        /// The entries of the workspace whose id is given.
        type Rows = fn(&str) -> Vec<Value>;
        let cases: [(&str, Rows, &str); 3] = [
            (
                "s1",
                |ws| notes_of(ws, 1, None, 65_537),
                "the notes on workspace '{ws}' hold 65537 bytes as JSON, and one save holds at most 65536",
            ),
            (
                "s2",
                |ws| {
                    let mut rows = vec![item_of(ws, 1, 0)];
                    rows.extend(notes_of(ws, 2, Some(1), 65_537));
                    rows
                },
                "the notes on entry '{ws}-1' hold 65537 bytes as JSON, and one save holds at most 65536 on one entry",
            ),
            (
                "s3",
                |ws| items_of(ws, 16_777_217),
                "a save of workspace '{ws}' passes 16777216 bytes, counted as each entry's stored row and 2048 bytes for its edge",
            ),
        ];
        for (request_id, rows, message) in cases {
            let ws = create(&pool, &format!("{request_id}-create")).await;
            plant(&pool, &ws, &rows(&ws)).await;
            let before = all_counts(&pool).await;
            conflict(
                save(&pool, agent(), request_id, &ws).await,
                &message.replace("{ws}", &ws),
            );
            assert_eq!(all_counts(&pool).await, before, "{request_id}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_revise_records_the_save_again() {
    with_saved("saved_revise", |pool| async move {
        let ws = setup(&pool).await;
        let proposal = format!("{ws}-p1");
        save(&pool, agent(), "s1", &ws).await.unwrap();
        let item = json!([{"kind": "item", "target": "chunks/paper-1-c1"}]);
        add(&pool, "a1", &ws, item).await;

        let receipt = revise(&pool, person(), "s2", &proposal, 1).await;
        assert_eq!(
            (
                &receipt["changed"],
                &receipt["revision"],
                &receipt["entry_count"]
            ),
            (&json!(true), &json!(2), &json!(4))
        );
        let rows = pending(&pool, &ws).await;
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0]["draft"]["held"]["entries"],
            json!([
                format!("{ws}-1"),
                format!("{ws}-2"),
                format!("{ws}-3"),
                format!("{ws}-6")
            ])
        );
        assert_eq!(rows[0]["revised_by"]["name"], "laptop");

        // The event of the revise itself is nothing that a save holds.
        let before = all_counts(&pool).await;
        let receipt = revise(&pool, person(), "s3", &proposal, 2).await;
        assert_eq!(
            (&receipt["changed"], &receipt["revision"]),
            (&json!(false), &json!(2))
        );
        assert_eq!(all_counts(&pool).await, before);
        assert_eq!(pending(&pool, &ws).await, rows);
    })
    .await;
}

#[tokio::test]
async fn two_saves_can_be_pending() {
    with_saved("saved_two", |pool| async move {
        let ws = setup(&pool).await;
        save(&pool, agent(), "s1", &ws).await.unwrap();
        save(&pool, person(), "s2", &ws).await.unwrap();
        let rows = pending(&pool, &ws).await;
        let proposers: Vec<_> = rows.iter().map(|row| &row["proposed_by"]["name"]).collect();
        assert_eq!(proposers, ["reader", "laptop"]);
        assert_eq!(rows[0]["draft"], rows[1]["draft"]);

        // A node beside them shows that its head stays as it was.
        let node = json!({"kind": "node", "label": "Claim"});
        let operation = json!({"op": "propose", "workspace": ws, "draft": node});
        write(&pool, agent(), "s3", operation).await;
        let heads = state(&pool, &ws).await["proposals"].clone();
        for at in [0, 1] {
            assert_eq!(
                (&heads[at]["name"], &heads[at]["entry_count"]),
                (&json!("Reading list"), &json!(3))
            );
            assert!(heads[at].get("held").is_none());
        }
        assert_eq!(heads[2]["label"], "Claim");
        for field in ["name", "entry_count"] {
            assert!(heads[2].get(field).is_none(), "{field}");
        }
    })
    .await;
}

//! Palette rows against a real server, one fresh database per test (g10, s52).
//! Use a separate ArangoDB server; ARANGO_TESTS=1 makes prerequisites strict.
use std::future::Future;

use hades_core::config::HadesConfig;
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoPool, crud};
use hades_core::dispatch::{
    DaemonCommand, DbSchemaInitParams, DispatchError, HandlerError, dispatch,
};
use hades_core::graph::RuntimeSchema;
use hades_core::palette::{self, Held, Palette, PaletteError};
use hades_core::schema_apply::{self, ApplyOptions};
use hades_core::service::handler_error_code;
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_core::workspace::{
    self, Caller, CallerRole, DecideRequest, ReadRequest, WORKSPACES, WriteRequest,
};
use serde_json::{Value, json};

const FOURTH: &str = include_str!("fixtures/palette_fourth.yaml");

/// The fourth palette: made-up words that no code holds.
fn fourth() -> Palette {
    palette::parse(FOURTH).unwrap()
}

fn named(name: &str, version: u32) -> Palette {
    Palette {
        palette: name.into(),
        version,
        ..fourth()
    }
}

/// The names, versions and marks of a list, in its order.
fn outline(held: &[Held]) -> Vec<(&str, u32, bool)> {
    held.iter()
        .map(|row| {
            (
                row.palette.palette.as_str(),
                row.palette.version,
                row.default,
            )
        })
        .collect()
}

async fn apply_codebase_schema(pool: &ArangoPool, force: bool) {
    let file = schema_apply::parse(include_str!("../../../config/schemas/codebase.yaml"))
        .expect("codebase.yaml must parse");
    let options = ApplyOptions {
        dry_run: false,
        force,
    };
    schema_apply::apply(pool, &file, options)
        .await
        .expect("codebase.yaml must apply");
}

/// A fresh database with the shipped `codebase.yaml` applied.
async fn with_schema<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    with_temp_db(tag, Fixtures::Empty, |pool| async move {
        apply_codebase_schema(&pool, false).await;
        f(pool).await;
    })
    .await;
}

/// Every row of `hades_schema`, whole. `_rev` is in it, so a row that was
/// written again with the same fields is not equal.
async fn all_rows(pool: &ArangoPool) -> Vec<Value> {
    query::query(
        pool,
        "FOR d IN hades_schema SORT d._key RETURN d",
        None,
        None,
        false,
        ExecutionTarget::Reader,
    )
    .await
    .unwrap()
    .results
}

fn palettes_of(rows: &[Value]) -> Vec<Value> {
    rows.iter()
        .filter(|row| row["schema_type"] == "palette")
        .cloned()
        .collect()
}

#[tokio::test]
async fn a_palette_is_added_and_read_back() {
    with_schema("palette_added", |pool| async move {
        assert_eq!(palette::held(&pool).await.unwrap(), []);

        // The first one takes the mark without the flag.
        let first = palette::apply(&pool, &fourth(), false).await.unwrap();
        assert!(first.added && first.default && first.changed, "{first:?}");
        let held = palette::held(&pool).await.unwrap();
        assert_eq!(held.len(), 1);
        assert_eq!(held[0].palette, fourth());
        assert!(held[0].default);
        let rows = palettes_of(&all_rows(&pool).await);
        assert_eq!(rows[0]["_key"], "palette__lab-notes__1");
        assert!(rows[0]["applied_at"].is_string(), "{}", rows[0]);

        // The same file again writes nothing.
        let again = palette::apply(&pool, &fourth(), false).await.unwrap();
        assert!(!again.added && again.default && !again.changed, "{again:?}");
        assert_eq!(palettes_of(&all_rows(&pool).await), rows);

        // A name up, then the newest version first. The mark stays.
        for (name, version) in [("lab-notes", 2), ("lab-notes", 10), ("atlas", 1)] {
            let applied = palette::apply(&pool, &named(name, version), false)
                .await
                .unwrap();
            assert!(applied.added && !applied.default, "{applied:?}");
        }
        assert_eq!(
            outline(&palette::held(&pool).await.unwrap()),
            [
                ("atlas", 1, false),
                ("lab-notes", 10, false),
                ("lab-notes", 2, false),
                ("lab-notes", 1, true),
            ]
        );

        // The mark moves to a row that is held, and then to a new one.
        let moved = palette::apply(&pool, &named("atlas", 1), true)
            .await
            .unwrap();
        assert!(!moved.added && moved.default && moved.changed, "{moved:?}");
        assert_eq!(
            outline(&palette::held(&pool).await.unwrap()),
            [
                ("atlas", 1, true),
                ("lab-notes", 10, false),
                ("lab-notes", 2, false),
                ("lab-notes", 1, false),
            ]
        );
        palette::apply(&pool, &named("atlas", 2), true)
            .await
            .unwrap();
        let held = palette::held(&pool).await.unwrap();
        assert_eq!(
            outline(&held)[..2],
            [("atlas", 2, true), ("atlas", 1, false)]
        );
        // Moving the mark changed no kind.
        assert!(held.iter().all(|row| row.palette.kinds == fourth().kinds));
    })
    .await;
}

#[tokio::test]
async fn a_refused_file_writes_nothing() {
    with_schema("palette_refused", |pool| async move {
        palette::apply(&pool, &fourth(), false).await.unwrap();
        palette::apply(&pool, &named("atlas", 1), false)
            .await
            .unwrap();
        let count = crud::count_collection(&pool, "hades_schema").await.unwrap();
        let before = all_rows(&pool).await;

        let mut broken = named("atlas", 2);
        broken.kinds.truncate(1);
        // It would take the mark, so a write before the refusal shows.
        let mut other_kinds = named("atlas", 1);
        other_kinds.kinds[0].meaning = "Something else.".into();
        for refused in [broken, other_kinds] {
            let error = palette::apply(&pool, &refused, true).await.unwrap_err();
            assert!(matches!(error, PaletteError::Refused(_)), "{error:?}");
            assert_eq!(
                crud::count_collection(&pool, "hades_schema").await.unwrap(),
                count
            );
            assert_eq!(all_rows(&pool).await, before);
        }
    })
    .await;
}

#[tokio::test]
async fn two_applies_at_once_leave_one_default() {
    with_schema("palette_race", |pool| async move {
        // Once can pass by luck of the order.
        for version in 1..=4 {
            let (atlas, notes) = (named("atlas", version), named("lab-notes", version));
            let (a, b) = tokio::join!(
                palette::apply(&pool, &atlas, true),
                palette::apply(&pool, &notes, true)
            );
            for applied in [a.unwrap(), b.unwrap()] {
                assert!(applied.added && applied.default, "{applied:?}");
            }
            let held = palette::held(&pool).await.unwrap();
            assert_eq!(held.len(), 2 * version as usize);
            let marked: Vec<_> = held.iter().filter(|row| row.default).collect();
            assert_eq!(marked.len(), 1, "{:?}", outline(&held));
            assert_eq!(marked[0].palette.version, version);
        }
    })
    .await;
}

#[tokio::test]
async fn palettes_do_not_disturb_the_schema() {
    async fn schema(pool: &ArangoPool) -> Value {
        let mut schema = RuntimeSchema::load(pool).await.unwrap();
        // The load has no order of its own.
        schema
            .edge_definitions
            .sort_by_key(|e| (e.name.clone(), e.source_field.clone()));
        schema.named_graphs.sort_by_key(|g| g.name.clone());
        json!({
            "meta": schema.meta,
            "edges": schema.edge_definitions,
            "graphs": schema.named_graphs,
        })
    }
    with_schema("palette_schema", |pool| async move {
        let before = schema(&pool).await;
        assert!(!before["edges"].as_array().unwrap().is_empty());
        assert!(!before["graphs"].as_array().unwrap().is_empty());
        palette::apply(&pool, &fourth(), false).await.unwrap();
        palette::apply(&pool, &named("atlas", 1), true)
            .await
            .unwrap();
        assert_eq!(schema(&pool).await, before);
    })
    .await;
}

#[tokio::test]
async fn schema_apply_keeps_the_palettes() {
    with_schema("palette_reapply", |pool| async move {
        palette::apply(&pool, &fourth(), false).await.unwrap();
        palette::apply(&pool, &named("atlas", 1), true)
            .await
            .unwrap();
        let before = palettes_of(&all_rows(&pool).await);
        assert_eq!(before.len(), 2);
        apply_codebase_schema(&pool, true).await;
        assert_eq!(palettes_of(&all_rows(&pool).await), before);
    })
    .await;
}

#[tokio::test]
async fn schema_init_with_force_keeps_the_palettes() {
    with_schema("palette_init", |pool| async move {
        palette::apply(&pool, &fourth(), false).await.unwrap();
        palette::apply(&pool, &named("atlas", 1), true)
            .await
            .unwrap();
        // A type nobody knows, no type, and a null one.
        for row in [
            json!({"_key": "unknown_type", "schema_type": "something_else"}),
            json!({"_key": "no_type", "name": "x"}),
            json!({"_key": "null_type", "schema_type": null}),
        ] {
            crud::insert_document(&pool, "hades_schema", &row)
                .await
                .unwrap();
        }
        let before = all_rows(&pool).await;
        let palettes = palettes_of(&before);
        assert_eq!(palettes.len(), 2);
        for kind in ["edge_definition", "named_graph", "schema_meta"] {
            assert!(
                before.iter().any(|row| row["schema_type"] == kind),
                "{kind}"
            );
        }

        let config = HadesConfig::with_database(pool.database());
        let init = |force| {
            let params = DbSchemaInitParams {
                seed: "empty".into(),
                force,
            };
            dispatch(&pool, &config, DaemonCommand::DbSchemaInit(params))
        };
        let error = init(false).await.unwrap_err();
        assert!(
            matches!(error, DispatchError::Handler(HandlerError::Conflict(_))),
            "{error:?}"
        );
        assert_eq!(all_rows(&pool).await, before);

        let forced = init(true).await.unwrap();
        // Everything but the two palettes, and no palette in the count.
        assert_eq!(forced["documents_replaced"], before.len() - 2, "{forced}");

        // What is left is the seed's one row and the palettes, untouched.
        let after = all_rows(&pool).await;
        let keys: Vec<_> = after
            .iter()
            .map(|row| row["_key"].as_str().unwrap())
            .collect();
        assert_eq!(keys, ["meta", "palette__atlas__1", "palette__lab-notes__1"]);
        assert_eq!(after[0]["relation_order"], json!([]));
        assert_eq!(palettes_of(&after), palettes);
        assert_eq!(
            outline(&palette::held(&pool).await.unwrap()),
            [("atlas", 1, true), ("lab-notes", 1, false)]
        );
    })
    .await;
}

#[tokio::test]
async fn a_database_with_no_schema_is_refused() {
    with_temp_db("palette_bare", Fixtures::Empty, |pool| async move {
        let refusal = format!(
            "database '{}' has no schema yet. Its schema is applied first, with hades schema apply",
            pool.database()
        );
        // First with no collection, and then with one that holds no meta row.
        for made in [false, true] {
            if made {
                crud::create_collection(&pool, "hades_schema", None)
                    .await
                    .unwrap();
            }
            assert_eq!(palette::held(&pool).await.unwrap(), []);
            let error = palette::apply(&pool, &fourth(), true).await.unwrap_err();
            assert!(matches!(error, PaletteError::Refused(_)), "{error:?}");
            assert_eq!(error.to_string(), refusal);
            let collections = crud::list_collections(&pool, true).await.unwrap();
            assert_eq!(collections.iter().any(|c| c.name == "hades_schema"), made);
        }
        assert!(all_rows(&pool).await.is_empty());
    })
    .await;
}

// The palette of a workspace.

fn person() -> Option<Caller> {
    Some(Caller {
        name: "laptop".into(),
        role: CallerRole::Person,
        user: Some("laptop".into()),
    })
}

async fn try_write(
    pool: &ArangoPool,
    request_id: &str,
    operation: Value,
) -> Result<Value, HandlerError> {
    let request = json!({"request_id": request_id, "operation": operation});
    let mut request: WriteRequest = serde_json::from_value(request).unwrap();
    request.caller = person();
    workspace::write(pool, request).await
}

async fn try_set(
    pool: &ArangoPool,
    request_id: &str,
    workspace: &str,
    name: &str,
    version: Option<u32>,
) -> Result<Value, HandlerError> {
    let request = json!({"request_id": request_id, "operation": {
        "op": "palette_set", "workspace": workspace, "palette": name, "palette_version": version,
    }});
    let mut request: DecideRequest = serde_json::from_value(request).unwrap();
    request.caller = person();
    workspace::decide(pool, request).await
}

async fn try_read(pool: &ArangoPool, operation: Value) -> Result<Value, HandlerError> {
    let request: ReadRequest = serde_json::from_value(json!({"operation": operation})).unwrap();
    workspace::read(pool, request).await
}

async fn read(pool: &ArangoPool, op: &str, workspace: &str) -> Value {
    try_read(pool, json!({"op": op, "workspace": workspace}))
        .await
        .unwrap()
}

/// Make a workspace with `pick`, the palette fields of the call, and return its
/// id. The receipt names the palette `stored`, and so does the workspace.
async fn create(pool: &ArangoPool, request_id: &str, pick: Value, stored: Value) -> String {
    let mut operation = json!({"op": "create", "name": "n"});
    operation
        .as_object_mut()
        .unwrap()
        .extend(pick.as_object().unwrap().clone());
    let receipt = try_write(pool, request_id, operation).await.unwrap();
    assert_eq!(receipt["palette"], stored, "{receipt}");
    let id = receipt["workspace"].as_str().unwrap().to_owned();
    assert_eq!(
        read(pool, "state", &id).await["workspace"]["palette"],
        stored
    );
    id
}

fn stored(name: &str, version: u32) -> Value {
    json!({"name": name, "version": version})
}

/// The name and version that a read of the workspace's palette gives.
async fn palette_of(pool: &ArangoPool, workspace: &str) -> Value {
    let read = read(pool, "palette", workspace).await;
    assert_eq!(read["workspace"], workspace);
    json!({"name": read["palette"], "version": read["version"]})
}

fn labels(kinds: &Value) -> Vec<&str> {
    kinds
        .as_array()
        .unwrap()
        .iter()
        .map(|kind| kind["label"].as_str().unwrap())
        .collect()
}

#[track_caller]
fn fails(result: Result<Value, HandlerError>, code: &str, text: &str) {
    let error = result.unwrap_err();
    assert_eq!(handler_error_code(&error), code, "{error:?}");
    assert_eq!(error.to_string(), text);
}

#[tokio::test]
async fn a_workspace_with_no_pick_gets_the_default() {
    with_schema("palette_ws_default", |pool| async move {
        palette::apply(&pool, &fourth(), false).await.unwrap();
        let first = create(&pool, "r1", json!({}), stored("lab-notes", 1)).await;
        palette::apply(&pool, &named("atlas", 1), true)
            .await
            .unwrap();
        // It stored the name, so another default does not reach it.
        assert_eq!(palette_of(&pool, &first).await, stored("lab-notes", 1));
        create(&pool, "r2", json!({}), stored("atlas", 1)).await;
        let listed = try_read(&pool, json!({"op": "list"})).await.unwrap();
        let mut listed: Vec<_> = listed["workspaces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["palette"]["name"].as_str().unwrap())
            .collect();
        listed.sort();
        assert_eq!(listed, ["atlas", "lab-notes"]);
    })
    .await;
}

#[tokio::test]
async fn a_workspace_keeps_the_palette_it_names() {
    with_schema("palette_ws_named", |pool| async move {
        let reading =
            palette::parse(include_str!("../../../config/palettes/reading-v1.yaml")).unwrap();
        palette::apply(&pool, &fourth(), false).await.unwrap();
        palette::apply(&pool, &reading, false).await.unwrap();
        let pick = json!({"palette": "reading-v1"});
        let id = create(&pool, "r1", pick, stored("reading-v1", 1)).await;
        assert_eq!(palette_of(&pool, &id).await, stored("reading-v1", 1));
        let kinds = read(&pool, "palette", &id).await["kinds"].clone();
        assert_eq!(labels(&kinds), ["node", "is", "is_not", "question"]);
        assert_eq!(kinds[2]["field"], "is_not");
    })
    .await;
}

#[tokio::test]
async fn a_row_with_no_palette_reads_as_the_default() {
    with_schema("palette_ws_old", |pool| async move {
        palette::apply(&pool, &fourth(), false).await.unwrap();
        let id = create(&pool, "r1", json!({}), stored("lab-notes", 1)).await;
        // As a row that was made before the field was there.
        let row = query::query_single(
            &pool,
            "FOR w IN @@workspaces FILTER w._key == @id \
             REPLACE w WITH UNSET(w, \"palette\") IN @@workspaces RETURN NEW",
            Some(&json!({"@workspaces": WORKSPACES, "id": id})),
            ExecutionTarget::Writer,
        )
        .await
        .unwrap()
        .unwrap();
        assert!(row.get("palette").is_none(), "{row}");

        assert_eq!(palette_of(&pool, &id).await, stored("lab-notes", 1));
        let state = read(&pool, "state", &id).await;
        assert_eq!(state["workspace"]["palette"], Value::Null);
        // It names none, so it follows the mark.
        palette::apply(&pool, &named("atlas", 1), true)
            .await
            .unwrap();
        assert_eq!(palette_of(&pool, &id).await, stored("atlas", 1));
    })
    .await;
}

#[tokio::test]
async fn a_database_with_no_palette_still_makes_workspaces() {
    with_temp_db("palette_ws_none", Fixtures::Empty, |pool| async move {
        let none = format!("database '{}' holds no palette", pool.database());
        let id = create(&pool, "r1", json!({}), Value::Null).await;
        fails(
            try_read(&pool, json!({"op": "palette", "workspace": id})).await,
            "NOT_FOUND",
            &none,
        );
        assert_eq!(
            try_read(&pool, json!({"op": "palette_list"}))
                .await
                .unwrap(),
            json!({"palettes": [], "database": pool.database()})
        );
        let refused = format!("invalid parameter 'palette': {none}");
        let named = json!({"op": "create", "name": "n", "palette": "lab-notes"});
        fails(
            try_write(&pool, "r2", named).await,
            "INVALID_PARAMS",
            &refused,
        );
        fails(
            try_set(&pool, "r3", &id, "lab-notes", None).await,
            "INVALID_PARAMS",
            &refused,
        );
        // The refused calls made no workspace and no event.
        let listed = try_read(&pool, json!({"op": "list"})).await.unwrap();
        assert_eq!(listed["workspaces"].as_array().unwrap().len(), 1);
        assert_eq!(listed["workspaces"][0]["event_seq"], 1);
    })
    .await;
}

#[tokio::test]
async fn the_person_changes_the_palette() {
    with_schema("palette_ws_set", |pool| async move {
        palette::apply(&pool, &fourth(), false).await.unwrap();
        palette::apply(&pool, &named("atlas", 1), false)
            .await
            .unwrap();
        let id = create(&pool, "r1", json!({}), stored("lab-notes", 1)).await;
        let note = json!({"op": "add", "workspace": id,
            "entries": [{"kind": "note", "text": "t"}]});
        try_write(&pool, "r2", note).await.unwrap();
        let entries = read(&pool, "state", &id).await["entries"].clone();
        assert_eq!(entries.as_array().unwrap().len(), 1);

        let changed = json!({
            "workspace": id, "sequence": 3, "changed": true, "palette": stored("atlas", 1),
        });
        assert_eq!(
            try_set(&pool, "r3", &id, "atlas", None).await.unwrap(),
            changed
        );
        assert_eq!(palette_of(&pool, &id).await, stored("atlas", 1));
        assert_eq!(read(&pool, "state", &id).await["entries"], entries);
        let history = read(&pool, "history", &id).await["events"].clone();
        let events = history.as_array().unwrap();
        assert_eq!(events.len(), 3);
        let event = &events[2];
        assert_eq!(event["operation"], "palette_set");
        assert_eq!(event["caller"]["name"], "laptop");
        assert_eq!(event["receipt"], changed);
        assert_eq!(event["event_hash"], workspace::event_hash(event));
        assert_eq!(event["previous_hash"], events[1]["event_hash"]);

        // The palette it already names writes nothing.
        assert_eq!(
            try_set(&pool, "r4", &id, "atlas", Some(1)).await.unwrap(),
            json!({
                "workspace": id, "sequence": 3, "changed": false, "palette": stored("atlas", 1),
            })
        );
        assert_eq!(read(&pool, "history", &id).await["events"], history);

        // A repeat gives the first result, also after a later change.
        try_set(&pool, "r5", &id, "lab-notes", None).await.unwrap();
        assert_eq!(
            try_set(&pool, "r3", &id, "atlas", None).await.unwrap(),
            changed
        );
        assert_eq!(palette_of(&pool, &id).await, stored("lab-notes", 1));
    })
    .await;
}

#[tokio::test]
async fn a_name_alone_is_the_newest_version() {
    with_schema("palette_ws_newest", |pool| async move {
        palette::apply(&pool, &fourth(), false).await.unwrap();
        let pick = || json!({"palette": "lab-notes"});
        let first = create(&pool, "r1", pick(), stored("lab-notes", 1)).await;
        palette::apply(&pool, &named("lab-notes", 2), false)
            .await
            .unwrap();
        create(&pool, "r2", pick(), stored("lab-notes", 2)).await;
        let older = json!({"palette": "lab-notes", "palette_version": 1});
        create(&pool, "r3", older, stored("lab-notes", 1)).await;
        // The first one stays where it was made, until it is moved.
        assert_eq!(palette_of(&pool, &first).await, stored("lab-notes", 1));
        try_set(&pool, "r4", &first, "lab-notes", None)
            .await
            .unwrap();
        assert_eq!(palette_of(&pool, &first).await, stored("lab-notes", 2));

        fails(
            try_set(&pool, "r5", &first, "lab-notes", Some(3)).await,
            "INVALID_PARAMS",
            &format!(
                "invalid parameter 'palette_version': database '{}' holds palette 'lab-notes' \
                 in version 2, 1, and not in version 3",
                pool.database()
            ),
        );
    })
    .await;
}

#[tokio::test]
async fn a_discarded_workspace_keeps_its_palette() {
    with_schema("palette_ws_discarded", |pool| async move {
        palette::apply(&pool, &fourth(), false).await.unwrap();
        palette::apply(&pool, &named("atlas", 1), false)
            .await
            .unwrap();
        let pick = json!({"palette": "atlas"});
        let id = create(&pool, "r1", pick, stored("atlas", 1)).await;
        let discard = json!({"op": "discard", "workspace": id});
        try_write(&pool, "r2", discard).await.unwrap();
        assert_eq!(palette_of(&pool, &id).await, stored("atlas", 1));
        fails(
            try_set(&pool, "r3", &id, "lab-notes", None).await,
            "CONFLICT",
            &format!("workspace '{id}' is discarded and takes no write until it is restored"),
        );
        let restore = json!({"op": "restore", "workspace": id});
        try_write(&pool, "r4", restore).await.unwrap();
        assert_eq!(palette_of(&pool, &id).await, stored("atlas", 1));
    })
    .await;
}

#[tokio::test]
async fn a_fourth_palette_needs_no_code() {
    with_schema("palette_ws_fourth", |pool| async move {
        palette::apply(&pool, &named("atlas", 1), false)
            .await
            .unwrap();
        palette::apply(&pool, &fourth(), false).await.unwrap();
        // The file's kinds, as the file has them. Each one has its parameter, so
        // no null is added.
        let kinds = json!(fourth().kinds);
        assert_eq!(labels(&kinds), ["keepsake", "hunch", "rests_on"]);
        let listed = try_read(&pool, json!({"op": "palette_list"}))
            .await
            .unwrap();
        assert_eq!(
            listed["palettes"][1],
            json!({"palette": "lab-notes", "version": 1, "default": false, "kinds": kinds})
        );
        let pick = json!({"palette": "lab-notes", "palette_version": 1});
        let id = create(&pool, "r1", pick, stored("lab-notes", 1)).await;
        assert_eq!(
            read(&pool, "palette", &id).await,
            json!({"workspace": id, "palette": "lab-notes", "version": 1, "kinds": kinds})
        );
    })
    .await;
}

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
use hades_core::test_support::{Fixtures, with_temp_db};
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

//! The home folder map against a real server, one fresh database per test
//! (g13 step 1). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::future::Future;

use hades_core::config::HadesConfig;
use hades_core::db::{ArangoPool, index};
use hades_core::dispatch::{DaemonCommand, dispatch};
use hades_core::graph::RuntimeSchema;
use hades_core::schema_apply::{self, ApplyOptions, SchemaFile};
use hades_core::test_support::{Fixtures, with_temp_db};

fn home_schema() -> SchemaFile {
    schema_apply::parse(include_str!("../../../config/schemas/home.yaml"))
        .expect("home.yaml must parse")
}

/// A fresh database with `home.yaml` applied.
///
/// The shipped file is applied, not a list of collections written out here, so
/// a test cannot pass on a layout that no user's database has.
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

#[tokio::test]
async fn home_yaml_applies_to_an_empty_database() {
    with_home("home_applies", |pool| async move {
        let schema = RuntimeSchema::load(&pool).await.unwrap();
        assert_eq!(schema.meta.num_relations, 4);
        // No relation index means no training load scans the collection.
        assert_eq!(schema.relation_index("home_contains_edges"), None);
        assert_eq!(schema.relation_index("home_reading_edges"), None);

        for (collection, fields) in [
            ("home_folders", &["entry", "parent"][..]),
            (
                "home_files",
                &["entry", "parent", "content_hash", "state"][..],
            ),
        ] {
            let indexes = index::list_indexes(&pool, collection).await.unwrap();
            for field in fields {
                assert!(
                    indexes
                        .iter()
                        .any(|i| i.index_type == "persistent" && i.fields == [*field]),
                    "{collection} has no persistent index on {field}: {indexes:?}"
                );
            }
        }

        let config = HadesConfig::with_database(pool.database());
        let listed = dispatch(&pool, &config, DaemonCommand::DbGraphList {})
            .await
            .unwrap();
        let graph = listed["graphs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["name"] == "home_map")
            .unwrap_or_else(|| panic!("home_map is not listed: {listed}"));
        // Sorted, because the server chooses the order it reports them in.
        let mut relations: Vec<&str> = graph["edge_definitions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["collection"].as_str().unwrap())
            .collect();
        relations.sort_unstable();
        assert_eq!(relations, ["home_contains_edges", "home_reading_edges"]);

        // An empty map is not "in use", so a second apply needs no force.
        let again = schema_apply::apply(
            &pool,
            &home_schema(),
            ApplyOptions {
                dry_run: false,
                force: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(again.collections_created, 0);
    })
    .await;
}

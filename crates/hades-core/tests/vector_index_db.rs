//! s32 contract: the vector index is built by rule, and search through it
//! matches the scan. Disposable database only.

use hades_core::config::VectorIndexConfig;
use hades_core::db::index::{self, VectorIndexSpec, VectorMetric};
use hades_core::db::vector_index::{self, Action, IndexReport, VECTOR_FIELD};
use hades_core::db::{ArangoPool, crud};
use hades_core::embedding_profile::store::COLLECTION;
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

const MODEL: &str = "fixture-model";
const EMBEDDINGS: &str = "embeddings";
const DIM: usize = 16;

/// Clustered, as in `tests/retrieval_benchmark.rs`: eight one-hot centers, and
/// each row is its center plus a small offset of its own. The rows nearest a
/// center share lists, and their order by cosine is strict.
fn row(i: usize, dim: usize, model: &str) -> Value {
    let (center, step) = (i % 8, i / 8);
    let mut v = vec![0.0_f32; dim];
    v[center] = 1.0;
    v[8 + step % (dim - 8)] = 0.01 * (step + 1) as f32;
    json!({"_key": format!("e{i:05}"), "chunk_key": format!("c{i:05}"), "parent_key": format!("p{i:05}"),
           "model": model, "dimension": dim, "embedding": v})
}

fn cfg(min_vectors: u64) -> VectorIndexConfig {
    VectorIndexConfig {
        min_vectors,
        probe_percent: 25,
    }
}

async fn add(pool: &ArangoPool, rows: std::ops::Range<usize>) {
    let docs: Vec<Value> = rows.map(|i| row(i, DIM, MODEL)).collect();
    crud::insert_documents(pool, EMBEDDINGS, &docs, false)
        .await
        .unwrap();
}

async fn remove(pool: &ArangoPool, rows: std::ops::Range<usize>) {
    for i in rows {
        pool.writer()
            .delete(&format!("document/{EMBEDDINGS}/e{i:05}"))
            .await
            .unwrap();
    }
}

/// `embeddings` holding `rows` fixture rows.
async fn embeddings(pool: &ArangoPool, rows: usize) {
    crud::create_collection(pool, EMBEDDINGS, None)
        .await
        .unwrap();
    add(pool, 0..rows).await;
}

/// The names of the vector indexes on `embeddings`.
async fn names(pool: &ArangoPool) -> Vec<String> {
    index::list_indexes(pool, EMBEDDINGS)
        .await
        .unwrap()
        .into_iter()
        .filter(|index| index.index_type == "vector")
        .map(|index| index.name)
        .collect()
}

/// `ensure` on `embeddings` with a bar of 64.
async fn ensure(pool: &ArangoPool, force: bool) -> IndexReport {
    let report = vector_index::ensure(pool, &cfg(64), EMBEDDINGS, force).await;
    // The database exists only on a strict or explicitly named test server, so
    // a server that cannot build an index at all is a broken prerequisite.
    if let Some(reason) = &report.reason {
        assert!(
            !reason.contains("vector index feature is not enabled"),
            "the test server needs --experimental-vector-index=true"
        );
    }
    report
}

fn told(report: &IndexReport) -> (&'static str, Option<&str>) {
    (report.outcome, report.reason.as_deref())
}

#[tokio::test]
async fn the_bar_decides_and_the_name_carries_the_count() {
    with_temp_db("vector_bar", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 63).await;
        let report = ensure(&pool, false).await;
        assert_eq!(told(&report), ("none", Some("below_threshold")));
        assert!(names(&pool).await.is_empty());

        add(&pool, 63..64).await;
        let report = ensure(&pool, false).await;

        // Which release CI runs, and whether it reports a training state, is
        // not known when this is written. The log line answers both.
        let version = pool.reader().get("version").await.unwrap();
        let listed = pool
            .reader()
            .get(&format!("index?collection={EMBEDDINGS}"))
            .await
            .unwrap();
        let built = listed["indexes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|index| index["type"] == "vector")
            .cloned()
            .unwrap_or_default();
        eprintln!(
            "s32 server facts: version={} index={built}",
            version["version"]
        );

        assert_eq!(told(&report), ("built", None));
        assert_eq!(report.index.as_deref(), Some("hades_vec_64"));
        assert_eq!((report.vectors, report.n_lists), (64, Some(8)));

        let status = vector_index::status(&pool, &cfg(64), EMBEDDINGS)
            .await
            .unwrap();
        assert!(status.present);
        assert_eq!(status.index.as_deref(), Some("hades_vec_64"));
        assert_eq!((status.dimension, status.trained), (Some(16), Some(64)));
        assert_eq!(status.action, Action::Keep);
        assert!(status.other_vector_indexes.is_empty());

        let report = ensure(&pool, false).await;
        assert_eq!(told(&report), ("kept", None));
        assert_eq!(names(&pool).await, ["hades_vec_64"]);
    })
    .await;
}

#[tokio::test]
async fn doubling_rebuilds_and_leaves_one_index() {
    with_temp_db("vector_double", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 64).await;
        assert_eq!(told(&ensure(&pool, false).await), ("built", None));

        add(&pool, 64..128).await;
        let report = ensure(&pool, false).await;
        assert_eq!(told(&report), ("rebuilt", None));
        assert_eq!(report.index.as_deref(), Some("hades_vec_128"));
        assert_eq!(names(&pool).await, ["hades_vec_128"]);
    })
    .await;
}

#[tokio::test]
async fn mixed_rows_refuse_the_build_and_a_halved_collection_drops_it() {
    with_temp_db("vector_mixed", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 64).await;
        crud::insert_documents(&pool, EMBEDDINGS, &[row(64, DIM, "other-model")], false)
            .await
            .unwrap();
        let report = ensure(&pool, false).await;
        assert_eq!(told(&report), ("failed", Some("mixed_rows")));
        assert!(names(&pool).await.is_empty());

        remove(&pool, 64..65).await;
        assert_eq!(told(&ensure(&pool, false).await), ("built", None));

        remove(&pool, 32..64).await;
        let report = ensure(&pool, false).await;
        assert_eq!(told(&report), ("dropped", Some("below_threshold")));
        assert!(names(&pool).await.is_empty());
    })
    .await;
}

#[tokio::test]
async fn force_builds_below_the_bar_and_replaces_an_index_hades_did_not_name() {
    with_temp_db("vector_force", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 32).await;
        let foreign = index::create_vector_index(
            &pool,
            EMBEDDINGS,
            &VectorIndexSpec {
                name: None,
                field: VECTOR_FIELD,
                dimension: DIM as u32,
                n_lists: 2,
                default_n_probe: 1,
                metric: VectorMetric::Cosine,
                in_background: false,
                request_timeout: None,
            },
        )
        .await
        .unwrap();

        let report = ensure(&pool, false).await;
        assert_eq!(told(&report), ("none", Some("below_threshold")));
        assert_eq!(names(&pool).await, [foreign.name]);

        assert_eq!(told(&ensure(&pool, true).await), ("built", None));
        assert_eq!(names(&pool).await, ["hades_vec_32"]);
    })
    .await;
}

#[tokio::test]
async fn a_managed_database_is_skipped_even_when_forced() {
    with_temp_db("vector_managed", Fixtures::Empty, |pool| async move {
        // Its presence alone is what reserves a database for profiles.
        crud::create_collection(&pool, COLLECTION, None)
            .await
            .unwrap();
        embeddings(&pool, 64).await;
        for force in [false, true] {
            let report = ensure(&pool, force).await;
            assert_eq!(told(&report), ("skipped", Some("managed_database")));
            assert!(names(&pool).await.is_empty());
        }
    })
    .await;
}

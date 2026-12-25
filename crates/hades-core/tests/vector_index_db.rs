//! s32 contract: the vector index is built by rule, and search through it
//! matches the scan. Disposable database only.

use hades_core::config::{HadesConfig, VectorIndexConfig};
use hades_core::db::collections::CollectionProfile;
use hades_core::db::index::{self, VectorIndexSpec, VectorMetric};
use hades_core::db::vector_index::{
    self, Action, IndexReport, VECTOR_FIELD, VectorSource, trained_count,
};
use hades_core::db::vector_rank::{self, RankRequest, Ranked, Ranking, VerifyError, verify};
use hades_core::db::{ArangoError, ArangoPool, crud};
use hades_core::embedding_profile::store::COLLECTION;
use hades_core::pipeline::profiled_documents::DocumentInput;
use hades_core::service::{ConnectionPolicy, handle_request};
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

#[path = "common/embedding_mock.rs"]
mod embedding_mock;
#[allow(dead_code)]
#[path = "common/profiled_provider.rs"]
mod provider;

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

/// The rows each of them was trained on, read from its name. The name's last part
/// is drawn anew for each build (s32).
async fn counts(pool: &ArangoPool) -> Vec<Option<u64>> {
    let names = names(pool).await;
    names.iter().map(|name| trained_count(name)).collect()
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
        let name = report.index.unwrap();
        assert_eq!(trained_count(&name), Some(64), "{name}");
        assert_eq!((report.vectors, report.n_lists), (64, Some(8)));

        let status = vector_index::status(&pool, &cfg(64), EMBEDDINGS)
            .await
            .unwrap();
        assert!(status.present);
        assert_eq!(status.index.as_ref(), Some(&name));
        assert_eq!((status.dimension, status.trained), (Some(16), Some(64)));
        assert_eq!(status.action, Action::Keep);
        assert!(status.other_vector_indexes.is_empty());

        let report = ensure(&pool, false).await;
        assert_eq!(told(&report), ("kept", None));
        assert_eq!(names(&pool).await, [name]);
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
        assert_eq!(names(&pool).await, [report.index.unwrap()]);
        assert_eq!(counts(&pool).await, [Some(128)]);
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
        assert_eq!(counts(&pool).await, [Some(32)]);
    })
    .await;
}

/// Which of two ready indexes stays goes by the number in the id, the greatest
/// one. A forced rebuild wins over the index it replaces only as long as the
/// server gives a later index a greater number (s32).
#[tokio::test]
async fn a_later_index_has_a_greater_id() {
    with_temp_db("vector_order", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 64).await;
        let make = async |n_lists| {
            let spec = VectorIndexSpec {
                name: None,
                field: VECTOR_FIELD,
                dimension: DIM as u32,
                n_lists,
                default_n_probe: 1,
                metric: VectorMetric::Cosine,
                in_background: false,
                request_timeout: None,
            };
            let made = index::create_vector_index(&pool, EMBEDDINGS, &spec).await;
            let id = made.unwrap().id;
            let number: u64 = id.split_once('/').unwrap().1.parse().unwrap();
            (id, number)
        };
        let (_, first) = make(2).await;
        let (second_id, second) = make(4).await;
        assert!(second > first, "{first} then {second}");
        // Also once the greatest one is gone.
        index::drop_index(&pool, &second_id).await.unwrap();
        let (_, third) = make(8).await;
        assert!(third > second, "{second} then {third}");
    })
    .await;
}

/// The new index has the definition of the old one here, only the name differs.
/// Whether the server makes it beside the old one or hands the old one back,
/// the end is the same (s32).
#[tokio::test]
async fn a_forced_rebuild_at_an_unchanged_count_leaves_one_index() {
    with_temp_db("vector_again", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 64).await;
        let old = ensure(&pool, false).await;
        assert_eq!(told(&old), ("built", None));

        let new = ensure(&pool, true).await;
        assert_eq!(told(&new), ("rebuilt", None));
        assert_ne!(new.index, old.index);
        assert_eq!(names(&pool).await, [new.index.unwrap()]);
        assert_eq!(counts(&pool).await, [Some(64)]);
        let status = vector_index::status(&pool, &cfg(64), EMBEDDINGS)
            .await
            .unwrap();
        // A server before 3.12.9 reports no state.
        let state = status.training_state.as_deref().unwrap_or("ready");
        assert_eq!((state, status.action), ("ready", Action::Keep));
    })
    .await;
}

/// The way to an embedder of another dimension, as the deployment notes give it:
/// an index fixes the vector length, and only an empty collection loses it (s32).
#[tokio::test]
async fn an_emptied_collection_drops_its_index_and_takes_another_length() {
    with_temp_db("vector_length", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 64).await;
        assert_eq!(told(&ensure(&pool, false).await), ("built", None));

        crud::truncate_collection(&pool, EMBEDDINGS, false)
            .await
            .unwrap();
        // Truncating alone leaves the index, and with it the vector length.
        assert_eq!(counts(&pool).await, [Some(64)]);
        let report = ensure(&pool, false).await;
        assert_eq!(told(&report), ("dropped", Some("below_threshold")));
        assert_eq!(report.vectors, 0);
        assert!(names(&pool).await.is_empty());

        let longer = [row(0, DIM * 2, MODEL)];
        let write = crud::insert_documents(&pool, EMBEDDINGS, &longer, false)
            .await
            .unwrap();
        assert_eq!((write.created, write.errors), (1, 0));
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

// ── Search through the index (s32 design 5.4, 5.5, 5.9) ─────────────────────

/// The width in use today, and the model the fixed embedder names.
const WIDE: usize = 2048;
const SERVED_MODEL: &str = "jinaai/jina-embeddings-v4";

/// A one-hot query.
fn unit(axis: usize, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0; dim];
    v[axis] = 1.0;
    v
}

/// Rank `embeddings` for `query`, as the search handler does.
async fn ask(
    pool: &ArangoPool,
    query: &[f32],
    limit: u32,
    ranking: Ranking,
) -> Result<Ranked, ArangoError> {
    let source = VectorSource::text(CollectionProfile::get("default").unwrap());
    let request = RankRequest {
        query,
        model: MODEL,
        limit,
        ranking,
    };
    vector_rank::rank(pool, &cfg(64), &source, request, ())
        .await
        .map_err(|error| error.source)
}

fn how(ranked: &Ranked) -> (&'static str, &'static str) {
    (ranked.ranking, ranked.reason)
}

fn holds(ranked: &Ranked, chunk_key: &str) -> bool {
    ranked
        .items
        .iter()
        .any(|item| item["chunk_key"] == chunk_key)
}

/// 304 rows under a ready index that a search has just gone through. What a
/// test then adds is met on the index path and not on a scan nobody noticed.
async fn indexed(pool: &ArangoPool) {
    embeddings(pool, 304).await;
    assert_eq!(told(&ensure(pool, false).await), ("built", None));
    let before = ask(pool, &unit(0, DIM), 10, Ranking::Auto).await.unwrap();
    assert_eq!(how(&before), ("index", "index_ready"));
}

/// Insert one row pointing the way of `unit(0, DIM)`, with `extra` laid over it.
async fn add_nearest(pool: &ArangoPool, chunk_key: &str, extra: Value) {
    let mut row = json!({"_key": "added", "chunk_key": chunk_key, "parent_key": "added",
        "model": MODEL, "dimension": DIM, "embedding": unit(0, DIM)});
    let extra = extra.as_object().unwrap().clone();
    row.as_object_mut().unwrap().extend(extra);
    let result = crud::insert_documents(pool, EMBEDDINGS, &[row], false)
        .await
        .unwrap();
    assert_eq!((result.created, result.errors), (1, 0));
}

/// Insert in small batches: a wide row is a large request.
async fn insert_all(pool: &ArangoPool, collection: &str, rows: Vec<Value>) {
    for batch in rows.chunks(64) {
        crud::insert_documents(pool, collection, batch, false)
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn index_and_scan_return_the_same_top_rows() {
    with_temp_db("rank_same", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 304).await;
        assert_eq!(told(&ensure(&pool, false).await), ("built", None));

        let query = unit(0, DIM);
        let by_index = ask(&pool, &query, 10, Ranking::Auto).await.unwrap();
        let by_scan = ask(&pool, &query, 10, Ranking::Exact).await.unwrap();
        assert_eq!(how(&by_index), ("index", "index_ready"));
        assert_eq!(how(&by_scan), ("exact", "requested"));
        assert_eq!(by_index.items, by_scan.items);
        assert_eq!(by_index.items.len(), 10);
        assert_eq!(by_index.items[0]["chunk_key"], "c00000");
    })
    .await;
}

/// A rebuild that outlived its wait leaves two ready indexes, and search has to
/// keep going through them (s32). With 16 lists the query's six probes fit both
/// indexes. With 2 they are more than that index has lists, which is what a
/// collection that grew many times over between two builds brings about.
#[tokio::test]
async fn two_ready_indexes_give_the_scans_top_rows() {
    with_temp_db("rank_two", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 304).await;
        assert_eq!(told(&ensure(&pool, false).await), ("built", None));
        let query = unit(0, DIM);
        let by_scan = ask(&pool, &query, 10, Ranking::Exact).await.unwrap();
        assert_eq!(by_scan.items.len(), 10);

        for n_lists in [16, 2] {
            // In the foreground, so it is ready when the call returns.
            let second = index::create_vector_index(
                &pool,
                EMBEDDINGS,
                &VectorIndexSpec {
                    name: Some("hades_vec_300"),
                    field: VECTOR_FIELD,
                    dimension: DIM as u32,
                    n_lists,
                    default_n_probe: 1,
                    metric: VectorMetric::Cosine,
                    in_background: false,
                    request_timeout: None,
                },
            )
            .await
            .unwrap();
            let mut listed = counts(&pool).await;
            listed.sort();
            assert_eq!(listed, [Some(300), Some(304)], "{n_lists}");

            let by_index = ask(&pool, &query, 10, Ranking::Auto).await.unwrap();
            assert_eq!(how(&by_index), ("index", "index_ready"), "{n_lists} lists");
            assert_eq!(by_index.items, by_scan.items, "{n_lists} lists");
            index::drop_index(&pool, &second.id).await.unwrap();
        }
    })
    .await;
}

#[tokio::test]
async fn a_row_added_after_the_build_is_found() {
    with_temp_db("rank_added", Fixtures::Empty, |pool| async move {
        indexed(&pool).await;
        add_nearest(&pool, "c99999", json!({})).await;
        let found = ask(&pool, &unit(0, DIM), 10, Ranking::Auto).await.unwrap();
        assert_eq!(how(&found), ("index", "index_ready"));
        assert_eq!(found.items[0]["chunk_key"], "c99999");
    })
    .await;
}

#[tokio::test]
async fn a_foreign_model_row_among_the_candidates_fails_the_search() {
    with_temp_db("rank_foreign", Fixtures::Empty, |pool| async move {
        indexed(&pool).await;
        add_nearest(&pool, "c99999", json!({"model": "other-model"})).await;
        for ranking in [Ranking::Auto, Ranking::Exact] {
            let error = ask(&pool, &unit(0, DIM), 10, ranking).await.unwrap_err();
            assert!(
                error.to_string().contains("incompatible with the query"),
                "{ranking:?}: {error}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn a_candidate_with_the_wrong_dimension_fails_the_search() {
    with_temp_db("rank_dimension", Fixtures::Empty, |pool| async move {
        indexed(&pool).await;
        // Only the recorded dimension is wrong. The vector keeps the indexed
        // length, so the server takes the write.
        add_nearest(&pool, "c99999", json!({"dimension": DIM / 2})).await;
        for ranking in [Ranking::Auto, Ranking::Exact] {
            let error = ask(&pool, &unit(0, DIM), 10, ranking).await.unwrap_err();
            assert!(
                error.to_string().contains("incompatible with the query"),
                "{ranking:?}: {error}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn a_row_with_a_wrong_length_vector_cannot_come_back() {
    with_temp_db("rank_length", Fixtures::Empty, |pool| async move {
        indexed(&pool).await;
        let short = json!({"_key": "added", "chunk_key": "c88888", "parent_key": "added",
            "model": MODEL, "dimension": DIM, "embedding": unit(0, DIM - 1)});
        // Whether the server takes this write is not known when this is
        // written. The log line answers it, and both answers are held to.
        let write = crud::insert_documents(&pool, EMBEDDINGS, &[short], false).await;
        let accepted = write.is_ok_and(|result| result.created == 1);
        eprintln!("s32 server facts: wrong-length vector write accepted={accepted}");

        let query = unit(0, DIM);
        if let Ok(found) = ask(&pool, &query, 10, Ranking::Auto).await {
            assert!(!holds(&found, "c88888"), "{found:?}");
        }
        let by_scan = ask(&pool, &query, 10, Ranking::Exact).await;
        assert_eq!(by_scan.is_err(), accepted, "{by_scan:?}");
    })
    .await;
}

#[tokio::test]
async fn a_short_index_answer_falls_back_to_the_scan() {
    with_temp_db("rank_short", Fixtures::Empty, |pool| async move {
        embeddings(&pool, 64).await;
        assert_eq!(told(&ensure(&pool, false).await), ("built", None));
        remove(&pool, 40..64).await;
        let found = ask(&pool, &unit(0, DIM), 50, Ranking::Auto).await.unwrap();
        assert_eq!(how(&found), ("exact", "index_short"));
        assert_eq!(found.items.len(), 40);
    })
    .await;
}

#[tokio::test]
async fn a_limit_of_1000_ranks_through_the_index() {
    with_temp_db("rank_1000", Fixtures::Empty, |pool| async move {
        crud::create_collection(&pool, EMBEDDINGS, None)
            .await
            .unwrap();
        let rows = (0..1_100).map(|i| row(i, WIDE, MODEL)).collect();
        insert_all(&pool, EMBEDDINGS, rows).await;
        assert_eq!(told(&ensure(&pool, false).await), ("built", None));

        let query = unit(0, WIDE);
        let by_index = ask(&pool, &query, 1_000, Ranking::Auto).await.unwrap();
        let by_scan = ask(&pool, &query, 1_000, Ranking::Exact).await.unwrap();
        assert_eq!(how(&by_index), ("index", "index_ready"));
        assert_eq!(by_index.items.len(), 1_000);
        // Rows past the query's own cluster all score zero, and which of them
        // the index hands back is not fixed.
        assert_eq!(by_index.items[..100], by_scan.items[..100]);
    })
    .await;
}

/// A configuration whose embedder is the fixed one on `socket`, with a bar of 64.
fn search_config(pool: &ArangoPool, socket: &std::path::Path) -> HadesConfig {
    let mut config = HadesConfig::with_database(pool.database());
    config.embedding.service.socket = socket.to_string_lossy().into_owned();
    config.vector_index = cfg(64);
    config
}

/// `db.query` through the service envelope, as an agent.
async fn search(pool: &ArangoPool, config: &HadesConfig, params: Value) -> Value {
    let response = handle_request(
        pool,
        config,
        ConnectionPolicy::agent_only(),
        &serde_json::to_vec(&json!({"command": "db.query", "params": params})).unwrap(),
        std::time::Duration::from_secs(30),
    )
    .await;
    assert!(response.success, "{response:?}");
    response.data.unwrap()
}

#[tokio::test]
async fn db_query_says_which_ranking_ran() {
    with_temp_db("rank_db_query", Fixtures::Empty, |pool| async move {
        for collection in ["documents", "chunks", EMBEDDINGS] {
            crud::create_collection(&pool, collection, None)
                .await
                .unwrap();
        }
        let rows = |make: &dyn Fn(usize) -> Value| (0..304).map(make).collect::<Vec<_>>();
        insert_all(&pool, EMBEDDINGS, rows(&|i| row(i, WIDE, SERVED_MODEL))).await;
        let documents = rows(&|i| json!({"_key": format!("p{i:05}"), "title": "fixture"}));
        insert_all(&pool, "documents", documents).await;
        let chunks = rows(&|i| {
            json!({"_key": format!("c{i:05}"), "text": format!("fixture {i}"),
                   "chunk_index": 0, "total_chunks": 1})
        });
        insert_all(&pool, "chunks", chunks).await;

        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("embedder.sock");
        let (embedder, log) =
            embedding_mock::start_embedder_recording(&socket, 3, &["text", "image"]).await;
        let config = search_config(&pool, &socket);
        let mut params = json!({"text": "fixture", "limit": 5, "hybrid": false, "figure_limit": 0});

        let before = search(&pool, &config, params.clone()).await;
        assert_eq!(before["ranking"], "exact");
        assert_eq!(before["ranking_reason"], "no_index");

        let reports = vector_index::ensure_all(&pool, &config.vector_index, false).await;
        let built: Vec<_> = reports.iter().filter(|r| r.outcome == "built").collect();
        assert_eq!(built.len(), 1, "{reports:?}");
        let after = search(&pool, &config, params.clone()).await;
        assert_eq!(after["ranking"], "index");
        assert_eq!(after["ranking_reason"], "index_ready");

        params["ranking"] = json!("exact");
        let exact = search(&pool, &config, params).await;
        assert_eq!(exact["ranking"], "exact");
        assert_eq!(exact["ranking_reason"], "requested");
        assert_eq!(after["results"].as_array().unwrap().len(), 5);
        assert_eq!(after["results"], exact["results"]);
        // Figures were off, so no figure ranking is claimed.
        for field in ["figures_ranking", "figures_ranking_reason"] {
            assert!(exact.get(field).is_none(), "{exact}");
        }

        // The query is embedded with the adapter of the profile it searches.
        embedder.await.unwrap();
        let requests = log.lock().unwrap();
        assert_eq!(requests.len(), 3);
        for request in requests.iter() {
            assert_eq!(request["task"], "retrieval.query", "{request}");
        }
    })
    .await;
}

#[tokio::test]
async fn figures_are_ranked_through_their_own_index() {
    with_temp_db("rank_figures", Fixtures::Empty, |pool| async move {
        let profile = CollectionProfile::get("default").unwrap();
        let figures = profile.figures.unwrap();
        let vectors = profile.figure_embeddings.unwrap();
        for collection in ["documents", "chunks", EMBEDDINGS, figures, vectors] {
            crud::create_collection(&pool, collection, None)
                .await
                .unwrap();
        }
        let figure_vectors = (0..64)
            .map(|i| {
                let mut row = row(i, WIDE, SERVED_MODEL);
                row["figure_key"] = json!(format!("f{i:05}"));
                row
            })
            .collect();
        insert_all(&pool, vectors, figure_vectors).await;
        // The nearest vector's figure row is gone, so it is never listed.
        let figure_rows = (1..64)
            .map(|i| json!({"_key": format!("f{i:05}"), "kind": "file"}))
            .collect();
        insert_all(&pool, figures, figure_rows).await;

        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("embedder.sock");
        let embedder = embedding_mock::start_embedder(&socket, 2).await;
        let config = search_config(&pool, &socket);
        let params = json!({"text": "fixture", "figure_limit": 3});

        let before = search(&pool, &config, params.clone()).await;
        assert_eq!(before["figures_state"], "ok", "{before}");
        assert_eq!(before["figures_ranking"], "exact");
        assert_eq!(before["figures_ranking_reason"], "no_index");

        let report = vector_index::ensure(&pool, &config.vector_index, vectors, false).await;
        assert_eq!(told(&report), ("built", None));
        let after = search(&pool, &config, params).await;
        assert_eq!(after["figures_ranking"], "index", "{after}");
        assert_eq!(after["figures_ranking_reason"], "index_ready");
        // The passages have no index of their own, and say so.
        assert_eq!(after["ranking"], "exact");
        assert_eq!(after["ranking_reason"], "no_index");

        assert_eq!(after["figures"], before["figures"]);
        let listed: Vec<_> = after["figures"]
            .as_array()
            .unwrap()
            .iter()
            .map(|figure| figure["figure_key"].as_str().unwrap())
            .collect();
        assert_eq!(listed, ["f00008", "f00016"]);
        embedder.await.unwrap();
    })
    .await;
}

/// A managed database keeps the exact scan, and says that is why.
#[tokio::test]
async fn a_managed_search_says_it_ranked_by_the_scan() {
    with_temp_db("rank_managed", Fixtures::Empty, |pool| async move {
        let fixture = provider::Fixture::new(2);
        fixture.install(&pool).await;
        let peer = provider::Peer::new(&fixture);
        let documents = fixture.connect(&pool, &peer).await;
        let input = DocumentInput {
            source_id: "notes".into(),
            text: "apple".into(),
        };
        let prepared = documents.prepare(input, false).await.unwrap();
        documents.commit(prepared).await.unwrap();

        let mut config = HadesConfig::with_database(pool.database());
        config.registered_providers = Some(peer.configuration());
        let answer = search(&pool, &config, json!({"text": "apple", "limit": 1})).await;
        assert_eq!(answer["result_count"], 1);
        assert_eq!(answer["ranking"], "exact");
        assert_eq!(answer["ranking_reason"], "managed_database");
        for field in ["figures_ranking", "figures_ranking_reason"] {
            assert!(answer.get(field).is_none(), "{answer}");
        }
    })
    .await;
}

#[tokio::test]
async fn verify_compares_both_paths_and_refuses_when_there_is_no_index() {
    with_temp_db("rank_verify", Fixtures::Empty, |pool| async move {
        let source = VectorSource::text(CollectionProfile::get("default").unwrap());
        embeddings(&pool, 304).await;
        let refused = verify(&pool, &cfg(64), &source, 8, 10, 0.95).await;
        assert!(
            matches!(
                refused,
                Err(VerifyError::NoIndex {
                    reason: "no_index",
                    ..
                })
            ),
            "{refused:?}"
        );

        assert_eq!(told(&ensure(&pool, false).await), ("built", None));
        let report = verify(&pool, &cfg(64), &source, 8, 10, 0.95).await.unwrap();
        assert_eq!(
            (report.probes, report.fallbacks, report.vectors),
            (8, 0, 304)
        );
        assert!(report.pass && report.mean_overlap >= 0.95, "{report:?}");
        assert_eq!(trained_count(&report.index), Some(304), "{report:?}");
        // The check leaves the index as it was.
        assert_eq!(names(&pool).await, [report.index]);
    })
    .await;
}

/// The name is what matters here: tests run in the order of their full names, and
/// this one has to come first. On a server that never trained a background index
/// every other test would wait for its build to the end of the budget, and the
/// runner would stop the target before the timelines below were printed (s32).
mod a0_server {
    use super::*;
    use std::time::{Duration, Instant};

    const LIMIT: Duration = Duration::from_secs(30);

    /// Create an index and look at both index lists until it is ready, with no
    /// write after the create call. Gives whether it became ready in time, and
    /// each change of what the server says of it.
    async fn timeline(pool: &ArangoPool, name: &str, in_background: bool) -> (bool, String) {
        let started = Instant::now();
        let created = index::create_vector_index(
            pool,
            EMBEDDINGS,
            &VectorIndexSpec {
                name: Some(name),
                field: VECTOR_FIELD,
                dimension: DIM as u32,
                n_lists: 8,
                default_n_probe: 8,
                metric: VectorMetric::Cosine,
                in_background,
                request_timeout: Some(LIMIT),
            },
        )
        .await
        .unwrap();
        let mut changes = vec![json!({
            "ms": started.elapsed().as_millis() as u64,
            "created": {
                "isNewlyCreated": created.is_newly_created,
                "trainingState": created.training_state,
                "errorMessage": created.error_message,
            },
        })];

        let mut last = Value::Null;
        let mut ready = false;
        while started.elapsed() < LIMIT {
            let of = |list: Vec<index::IndexInfo>| list.into_iter().find(|i| i.id == created.id);
            let all = of(index::list_indexes_with_building(pool, EMBEDDINGS)
                .await
                .unwrap());
            let plain = of(index::list_indexes(pool, EMBEDDINGS).await.unwrap()).is_some();
            let state = all.as_ref().and_then(|i| i.training_state.clone());
            let now = json!({
                "listed": all.is_some(),
                "inPlainList": plain,
                "trainingState": state,
                "errorMessage": all.as_ref().and_then(|i| i.error_message.clone()),
            });
            if now != last {
                let mut change = now.clone();
                change["ms"] = json!(started.elapsed().as_millis() as u64);
                changes.push(change);
                last = now;
            }
            // Before 3.12.9 there is no state, and the plain list holds only
            // indexes that are done.
            ready |= state.as_deref() == Some("ready") || (state.is_none() && plain);
            if ready && plain {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        index::drop_index(pool, &created.id).await.unwrap();
        (ready, Value::from(changes).to_string())
    }

    #[tokio::test]
    async fn the_server_trains_a_background_index_without_further_writes() {
        with_temp_db("vector_training", Fixtures::Empty, |pool| async move {
            embeddings(&pool, 64).await;
            let (background, seen) = timeline(&pool, "s32_background", true).await;
            eprintln!("s32 server facts: background timeline={seen}");
            let (foreground, seen_foreground) = timeline(&pool, "s32_foreground", false).await;
            eprintln!("s32 server facts: foreground timeline={seen_foreground}");
            assert!(background, "not ready in {LIMIT:?}: {seen}");
            assert!(foreground, "not ready in {LIMIT:?}: {seen_foreground}");
        })
        .await;
    }
}

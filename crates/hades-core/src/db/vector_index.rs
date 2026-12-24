//! Vector index rules (s32).
//!
//! The bar, the list count, the probe count, the index name and the choice to
//! build, keep, rebuild or drop, as pure functions. Search, the ingest and the
//! check command all have to agree on these, so they are decided here once and
//! can be tested without a database.

use std::time::Duration;

use serde::Serialize;

use super::collections::CollectionProfile;
use super::error::ArangoError;
use super::pool::ArangoPool;
use crate::config::VectorIndexConfig;

/// Start of the name of every vector index HADES builds.
pub const INDEX_NAME_PREFIX: &str = "hades_vec_";

/// The document field a vector index is built over.
pub const VECTOR_FIELD: &str = "embedding";

/// How many rows past the asked-for limit an index query fetches.
const SPARE_CANDIDATES: u32 = 16;

/// The name of an index trained on `trained` rows.
///
/// The count lives in the name so that growth since the last build can be read
/// from the index list alone, with no second record to keep in step.
pub fn index_name(trained: u64) -> String {
    format!("{INDEX_NAME_PREFIX}{trained}")
}

/// The row count an index was trained on, or `None` for a name HADES did not give.
pub fn trained_count(name: &str) -> Option<u64> {
    let digits = name.strip_prefix(INDEX_NAME_PREFIX)?;
    // `u64::from_str` accepts a leading `+`, which `index_name` never writes.
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The list count for an index over `rows` vectors: the square root, rounded to
/// nearest, at least 1.
pub fn n_lists(rows: u64) -> u32 {
    let floor = rows.isqrt();
    // (floor + 0.5)^2 is floor^2 + floor + 0.25, so a whole remainder above
    // `floor` is what rounds up.
    let nearest = floor + u64::from(rows - floor * floor > floor);
    u32::try_from(nearest.max(1)).unwrap_or(u32::MAX)
}

/// How many rows an index query asks for when the caller wants `limit`.
pub fn candidates(limit: u32) -> u32 {
    limit.saturating_add(SPARE_CANDIDATES)
}

/// How many lists a query probes.
///
/// The larger of two amounts: `probe_percent` of the lists, and as many lists as
/// hold four times `candidates` at the average list size. The second is what
/// stops a large limit on a small collection coming back short.
pub fn n_probe(n_lists: u32, trained: u64, candidates: u32, probe_percent: u32) -> u32 {
    let lists = u64::from(n_lists.max(1));
    let share = (lists * u64::from(probe_percent.clamp(1, 100))).div_ceil(100);
    let cover = (u64::from(candidates) * 4)
        .saturating_mul(lists)
        .div_ceil(trained.max(1));
    // Held to `lists`, which came from a `u32`.
    share.max(cover).clamp(1, lists) as u32
}

/// What to do with a collection's vector index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Leave,
    Build,
    Keep,
    Rebuild,
    Drop,
}

/// Decide from the row count, the bar and the rows the current index was trained
/// on (`None` when there is no index).
///
/// An existing index is rebuilt once the collection has doubled or halved. The
/// bar only decides a first build and whether a shrunken collection keeps an
/// index at all, so one built by hand below the bar is not dropped at once.
pub fn plan(rows: u64, min_vectors: u64, trained: Option<u64>) -> Action {
    let Some(trained) = trained else {
        return if rows >= min_vectors {
            Action::Build
        } else {
            Action::Leave
        };
    };
    if rows == 0 {
        Action::Drop
    } else if rows >= trained.saturating_mul(2) {
        Action::Rebuild
    } else if rows.saturating_mul(2) <= trained {
        if rows >= min_vectors {
            Action::Rebuild
        } else {
            Action::Drop
        }
    } else {
        Action::Keep
    }
}

/// A collection that holds vectors, and the fields that lead back from a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorSource {
    pub collection: &'static str,
    /// Field naming the row the vector was made from.
    pub key_field: &'static str,
    /// Field naming that row's parent document or file.
    pub foreign_key: &'static str,
}

impl VectorSource {
    /// The profile's text vectors.
    pub fn text(profile: &CollectionProfile) -> Self {
        Self {
            collection: profile.embeddings,
            key_field: "chunk_key",
            foreign_key: profile.foreign_key,
        }
    }

    /// The profile's figure vectors, when it holds any.
    pub fn figures(profile: &CollectionProfile) -> Option<Self> {
        profile.figure_embeddings.map(|collection| Self {
            collection,
            key_field: "figure_key",
            foreign_key: "parent_key",
        })
    }
}

/// Every vector collection the profiles name.
pub fn vector_sources() -> Vec<VectorSource> {
    CollectionProfile::all()
        .iter()
        .flat_map(|(_, profile)| {
            std::iter::once(VectorSource::text(profile)).chain(VectorSource::figures(profile))
        })
        .collect()
}

/// Longest wait for one build. The proxy in front of ArangoDB cuts a request at
/// 120 seconds, and HADES has to give up first to tell a slow build from a
/// failed one.
pub const BUILD_TIMEOUT: Duration = Duration::from_secs(110);

/// What is on one vector collection, and what the rule would do next.
#[derive(Debug, Clone, Serialize)]
pub struct IndexStatus {
    pub collection: String,
    /// Whether the collection exists.
    pub present: bool,
    pub vectors: u64,
    /// The index HADES built, by name.
    pub index: Option<String>,
    /// Rows that index was trained on.
    pub trained: Option<u64>,
    pub n_lists: Option<u32>,
    pub dimension: Option<u64>,
    pub training_state: Option<String>,
    /// Ids of every other vector index on the same field.
    pub other_vector_indexes: Vec<String>,
    pub action: Action,
}

/// What one [`ensure`] call did.
#[derive(Debug, Clone, Serialize)]
pub struct IndexReport {
    pub collection: String,
    pub vectors: u64,
    pub outcome: &'static str,
    pub reason: Option<String>,
    /// The index that was built, kept, or is still building.
    pub index: Option<String>,
    pub n_lists: Option<u32>,
    pub duration_ms: u64,
}

/// Read what is on a collection. Changes nothing.
pub async fn status(
    _pool: &ArangoPool,
    _cfg: &VectorIndexConfig,
    collection: &str,
) -> Result<IndexStatus, ArangoError> {
    // s32 stub
    Ok(IndexStatus {
        collection: collection.to_string(),
        present: false,
        vectors: 0,
        index: None,
        trained: None,
        n_lists: None,
        dimension: None,
        training_state: None,
        other_vector_indexes: Vec::new(),
        action: Action::Leave,
    })
}

/// Build, rebuild, drop or keep one collection's vector index by the rule.
///
/// Never an error: an ingest calls this last, and a failed build must not fail
/// an ingest whose rows are stored. The report says what happened.
pub async fn ensure(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    collection: &str,
    force: bool,
) -> IndexReport {
    ensure_within(pool, cfg, collection, force, BUILD_TIMEOUT).await
}

/// [`ensure`] over every vector collection the profiles name.
pub async fn ensure_all(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    force: bool,
) -> Vec<IndexReport> {
    let mut reports = Vec::new();
    for source in vector_sources() {
        reports.push(ensure(pool, cfg, source.collection, force).await);
    }
    reports
}

/// [`ensure`] with its build budget as a parameter, so a test of the timeout
/// does not take 110 seconds.
async fn ensure_within(
    _pool: &ArangoPool,
    _cfg: &VectorIndexConfig,
    collection: &str,
    _force: bool,
    _budget: Duration,
) -> IndexReport {
    // s32 stub
    IndexReport {
        collection: collection.to_string(),
        vectors: 0,
        outcome: "stub",
        reason: None,
        index: None,
        n_lists: None,
        duration_ms: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::index::IndexInfo;
    use serde_json::{Value, json};

    #[test]
    fn the_name_carries_the_trained_count() {
        assert_eq!(index_name(2048), "hades_vec_2048");
        assert_eq!(trained_count("hades_vec_2048"), Some(2048));
        for other in [
            "idx_123",
            "hades_vec_",
            "hades_vec_12x",
            "hades_vec_+5",
            "HADES_VEC_5",
            "",
        ] {
            assert_eq!(trained_count(other), None, "{other}");
        }
    }

    #[test]
    fn lists_are_the_square_root_of_the_rows() {
        for (rows, lists) in [
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 2),
            (300, 17),
            (1024, 32),
            (2000, 45),
            (100_000, 316),
        ] {
            assert_eq!(n_lists(rows), lists, "{rows}");
        }
    }

    #[test]
    fn probes_are_a_share_of_the_lists() {
        assert_eq!((candidates(10), candidates(1000)), (26, 1016));
        // (lists, trained, candidates, percent) -> probes
        for ((lists, trained, wanted, percent), probes) in [
            ((16, 1024, 26, 25), 4), // the benchmark pilot's setting
            ((45, 2000, 26, 25), 12),
            ((316, 100_000, 26, 25), 79),
            ((316, 100_000, 26, 0), 4), // the percent is held to 1..=100
            ((316, 100_000, 26, 250), 316),
            ((1, 5, 26, 25), 1),
        ] {
            assert_eq!(
                n_probe(lists, trained, wanted, percent),
                probes,
                "{lists} {trained} {wanted} {percent}"
            );
        }
    }

    #[test]
    fn n_probe_covers_a_large_limit() {
        assert_eq!(n_probe(17, 300, 26, 25), 6);
        assert_eq!(n_probe(45, 2000, 1016, 25), 45);
        assert_eq!(n_probe(316, 100_000, 1016, 25), 79);
    }

    #[test]
    fn the_plan_builds_keeps_rebuilds_and_drops() {
        use Action::*;
        // (rows, bar, rows at the last build) -> action
        for ((rows, bar, trained), action) in [
            ((1999, 2000, None), Leave),
            ((2000, 2000, None), Build),
            ((3999, 2000, Some(2000)), Keep),
            ((4000, 2000, Some(2000)), Rebuild),
            ((2500, 2000, Some(5000)), Rebuild),
            ((1500, 2000, Some(2000)), Keep),
            ((1000, 2000, Some(2000)), Drop),
            ((0, 2000, Some(0)), Drop),
            ((300, 2000, Some(300)), Keep), // built by hand below the bar
            ((600, 2000, Some(300)), Rebuild),
        ] {
            assert_eq!(plan(rows, bar, trained), action, "{rows} {bar} {trained:?}");
        }
    }

    #[test]
    fn vector_sources_come_from_the_profiles() {
        let mut got: Vec<_> = vector_sources()
            .iter()
            .map(|s| (s.collection, s.key_field, s.foreign_key))
            .collect();
        got.sort();
        assert_eq!(
            got,
            [
                ("codebase_embeddings", "chunk_key", "file_key"),
                ("embeddings", "chunk_key", "parent_key"),
                ("figure_embeddings", "figure_key", "parent_key"),
            ]
        );
    }

    #[test]
    fn vector_index_defaults_and_a_file_with_the_old_keys() {
        let default = VectorIndexConfig::default();
        assert_eq!((default.min_vectors, default.probe_percent), (2_000, 25));

        // A config file written before s32 must still load.
        let old: VectorIndexConfig =
            serde_yaml::from_str("default_n_probe: 10\nmetric: cosine\nauto_n_lists: true\n")
                .unwrap();
        assert_eq!((old.min_vectors, old.probe_percent), (2_000, 25));
    }

    #[test]
    fn index_info_reads_the_training_state() {
        let info: IndexInfo = serde_json::from_value(json!({
            "id": "embeddings/1", "type": "vector", "fields": ["embedding"],
            "isNewlyCreated": true,
            "trainingState": "unusable",
            "errorMessage": "too few rows",
        }))
        .unwrap();
        assert_eq!(info.is_newly_created, Some(true));
        assert_eq!(info.training_state.as_deref(), Some("unusable"));
        assert_eq!(info.error_message.as_deref(), Some("too few rows"));

        let bare: IndexInfo = serde_json::from_value(json!({
            "id": "embeddings/0", "type": "primary", "fields": ["_key"],
        }))
        .unwrap();
        assert_eq!(bare.is_newly_created, None);
        assert_eq!(bare.training_state, None);
        assert_eq!(bare.error_message, None);
    }

    // -- ensure (s32) ------------------------------------------------------

    /// A pool whose two sockets do not exist.
    fn dead_pool() -> (tempfile::TempDir, ArangoPool) {
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::HadesConfig::with_database("route_db");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = Some(dir.path().join("ro.sock").display().to_string());
        config.database.sockets.readwrite = Some(dir.path().join("rw.sock").display().to_string());
        let pool = ArangoPool::from_config(&config).unwrap();
        (dir, pool)
    }

    const LONG: Duration = Duration::from_secs(20);
    const COUNT: &str = "GET collection/embeddings/count";
    const LIST: &str = "GET index?collection=embeddings&withHidden=true";
    const CREATE: &str = "POST index?collection=embeddings";
    const SHAPE: &str = "POST cursor";

    fn cfg(min_vectors: u64) -> VectorIndexConfig {
        VectorIndexConfig {
            min_vectors,
            probe_percent: 25,
        }
    }

    fn count(rows: u64) -> Reply {
        Reply::page(json!({"count": rows}))
    }

    /// One model and one dimension, as the shape query answers.
    fn one_shape(rows: u64) -> Reply {
        Reply::page(json!({"hasMore": false,
            "result": [[{"model": "fixture-model", "dimension": 16, "rows": rows}]]}))
    }

    /// A vector index as the server lists it, with `extra` laid over it.
    fn vector(id: u32, name: &str, extra: Value) -> Value {
        let mut index = json!({
            "id": format!("embeddings/{id}"), "name": name, "type": "vector",
            "fields": ["embedding"],
            "params": {"metric": "cosine", "dimension": 16, "nLists": 8},
        });
        let extra = extra.as_object().unwrap().clone();
        index.as_object_mut().unwrap().extend(extra);
        index
    }

    fn listed(vectors: &[Value]) -> Reply {
        let mut indexes = vec![json!({
            "id": "embeddings/0", "name": "primary", "type": "primary", "fields": ["_key"],
        })];
        indexes.extend_from_slice(vectors);
        Reply::page(json!({"indexes": indexes}))
    }

    fn created(id: u32, name: &str, new: bool) -> Reply {
        Reply::page(vector(id, name, json!({"isNewlyCreated": new})))
    }

    fn dropped() -> Reply {
        Reply::page(json!({"error": false, "code": 200}))
    }

    fn refused(status: u16, number: u32, message: &str) -> Reply {
        let mut reply = Reply::page(json!({
            "error": true, "code": status, "errorNum": number, "errorMessage": message,
        }));
        reply.status = status;
        reply
    }

    /// Run `ensure` on `embeddings` against scripted replies. Gives the report
    /// and every request the server saw, in order.
    async fn scripted(
        replies: Vec<Reply>,
        min_vectors: u64,
        force: bool,
        budget: Duration,
    ) -> (IndexReport, Vec<String>) {
        let mut mock = Mock::new(replies).await;
        let report =
            ensure_within(&mock.pool, &cfg(min_vectors), "embeddings", force, budget).await;
        let mut seen = Vec::new();
        while let Ok((request, _)) = mock.events.try_recv() {
            seen.push(request);
        }
        (report, seen)
    }

    #[tokio::test]
    async fn a_failed_build_is_reported_not_raised() {
        let (_dir, pool) = dead_pool();
        let report = ensure(&pool, &VectorIndexConfig::default(), "embeddings", false).await;
        assert_eq!(report.outcome, "failed");
        assert!(report.reason.is_some_and(|r| !r.is_empty()));
        assert_eq!(
            ensure_all(&pool, &VectorIndexConfig::default(), false)
                .await
                .len(),
            vector_sources().len()
        );
    }

    #[test]
    fn a_request_timeout_is_told_apart() {
        assert!(ArangoError::Request("request timed out after 110s".into()).is_request_timeout());
        assert!(!ArangoError::Request("other".into()).is_request_timeout());
    }

    #[tokio::test]
    async fn an_empty_collection_is_never_built_over() {
        for (bar, force) in [(0, false), (0, true), (2_000, true)] {
            let (report, seen) = scripted(vec![count(0), listed(&[])], bar, force, LONG).await;
            assert_eq!(
                (report.outcome, report.reason.as_deref()),
                ("none", Some("below_threshold")),
                "bar {bar} force {force}"
            );
            assert_eq!(seen, [COUNT, LIST]);
        }
    }

    #[tokio::test]
    async fn a_rebuild_drops_the_old_index_only_after_the_new_one_is_ready() {
        let old = vector(1, "hades_vec_64", json!({}));
        let training = vector(2, "hades_vec_128", json!({"trainingState": "training"}));
        let ready = vector(2, "hades_vec_128", json!({"trainingState": "ready"}));
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(std::slice::from_ref(&old)),
                one_shape(128),
                created(2, "hades_vec_128", true),
                listed(&[old.clone(), training]),
                listed(&[old, ready]),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "rebuilt", "{report:?}");
        assert_eq!(report.index.as_deref(), Some("hades_vec_128"));
        assert_eq!(report.n_lists, Some(11));
        assert_eq!(
            seen,
            [
                COUNT,
                LIST,
                SHAPE,
                CREATE,
                LIST,
                LIST,
                "DELETE index/embeddings/1"
            ]
        );
    }

    #[tokio::test]
    async fn a_build_that_times_out_is_pending_and_keeps_the_old_index() {
        let gate = std::sync::Arc::new(tokio::sync::Notify::new());
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(&[vector(1, "hades_vec_64", json!({}))]),
                one_shape(128),
                Reply::blocked(json!({}), gate),
            ],
            64,
            false,
            Duration::from_millis(300),
        )
        .await;
        assert_eq!(
            (report.outcome, report.reason.as_deref()),
            ("pending", Some("build_timed_out"))
        );
        assert_eq!(report.index.as_deref(), Some("hades_vec_128"));
        assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE]);
    }

    #[tokio::test]
    async fn an_index_still_building_is_waited_for_and_not_built_twice() {
        let old = vector(1, "hades_vec_64", json!({}));
        let building = vector(
            2,
            "hades_vec_128",
            json!({"isBuilding": true, "progress": 40}),
        );
        let done = vector(2, "hades_vec_128", json!({}));

        // Still building when the budget ends, and `force` starts no second one.
        let (report, seen) = scripted(
            vec![
                count(130),
                listed(&[old.clone(), building.clone()]),
                listed(&[old.clone(), building.clone()]),
            ],
            64,
            true,
            Duration::ZERO,
        )
        .await;
        assert_eq!(
            (report.outcome, report.reason.as_deref()),
            ("pending", Some("build_timed_out"))
        );
        assert!(!seen.iter().any(|r| r == CREATE), "{seen:?}");

        // Done during the wait: kept, and the index it replaces goes.
        let (report, seen) = scripted(
            vec![
                count(130),
                listed(&[old.clone(), building]),
                listed(&[old.clone(), done.clone()]),
                count(130),
                listed(&[old, done]),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "kept", "{report:?}");
        assert_eq!(report.index.as_deref(), Some("hades_vec_128"));
        assert_eq!(
            seen,
            [COUNT, LIST, LIST, COUNT, LIST, "DELETE index/embeddings/1"]
        );
    }

    #[tokio::test]
    async fn a_finished_rebuild_of_a_halved_collection_is_kept() {
        // The largest trained count is the index to replace here, not the one
        // that replaces it. Choosing by size alone would build a second time.
        let (report, seen) = scripted(
            vec![
                count(100),
                listed(&[
                    vector(1, "hades_vec_256", json!({})),
                    vector(2, "hades_vec_100", json!({})),
                ]),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "kept", "{report:?}");
        assert_eq!(report.index.as_deref(), Some("hades_vec_100"));
        assert_eq!(seen, [COUNT, LIST, "DELETE index/embeddings/1"]);
    }

    #[tokio::test]
    async fn an_old_index_in_the_way_is_dropped_and_the_build_runs_once_more() {
        let old = vector(1, "hades_vec_64", json!({}));
        for in_the_way in [
            created(1, "hades_vec_64", false),
            refused(409, 1207, "duplicate name"),
        ] {
            let (report, seen) = scripted(
                vec![
                    count(64),
                    listed(std::slice::from_ref(&old)),
                    one_shape(64),
                    in_the_way,
                    dropped(),
                    created(2, "hades_vec_64", true),
                    listed(&[vector(2, "hades_vec_64", json!({}))]),
                ],
                64,
                true,
                LONG,
            )
            .await;
            assert_eq!(report.outcome, "rebuilt", "{report:?}");
            assert_eq!(
                seen,
                [
                    COUNT,
                    LIST,
                    SHAPE,
                    CREATE,
                    "DELETE index/embeddings/1",
                    CREATE,
                    LIST
                ]
            );
        }
    }

    #[tokio::test]
    async fn a_failure_no_drop_can_cure_leaves_the_old_index() {
        for failure in [
            refused(403, 11, "not allowed"),
            refused(500, 4, "internal"),
            refused(503, 503, "try later"),
        ] {
            let status = failure.status;
            let (report, seen) = scripted(
                vec![
                    count(128),
                    listed(&[vector(1, "hades_vec_64", json!({}))]),
                    one_shape(128),
                    failure,
                ],
                64,
                false,
                LONG,
            )
            .await;
            assert_eq!(report.outcome, "failed", "{status}");
            assert!(
                report
                    .reason
                    .is_some_and(|r| r.contains(&status.to_string()))
            );
            assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE], "{status}");
        }
    }

    #[tokio::test]
    async fn an_unusable_new_index_is_dropped_and_the_old_one_stays() {
        let old = vector(1, "hades_vec_64", json!({}));
        let unusable = vector(
            2,
            "hades_vec_128",
            json!({"trainingState": "unusable", "errorMessage": "too few rows"}),
        );
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(std::slice::from_ref(&old)),
                one_shape(128),
                created(2, "hades_vec_128", true),
                listed(&[old, unusable]),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(
            (report.outcome, report.reason.as_deref()),
            ("failed", Some("too few rows"))
        );
        assert_eq!(
            seen,
            [
                COUNT,
                LIST,
                SHAPE,
                CREATE,
                LIST,
                "DELETE index/embeddings/2"
            ]
        );
    }

    #[tokio::test]
    async fn an_unusable_index_of_ours_is_dropped_before_the_plan() {
        let unusable = vector(1, "hades_vec_64", json!({"trainingState": "unusable"}));
        let (report, seen) = scripted(
            vec![
                count(63),
                listed(&[unusable]),
                dropped(),
                count(63),
                listed(&[]),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(
            (report.outcome, report.reason.as_deref()),
            ("none", Some("below_threshold"))
        );
        assert_eq!(
            seen,
            [COUNT, LIST, "DELETE index/embeddings/1", COUNT, LIST]
        );
    }
}

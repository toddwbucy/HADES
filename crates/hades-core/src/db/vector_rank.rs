//! Ranking stored vectors against a query, through the index or the scan (s32).
//!
//! One function, [`rank`], decides which of the two answers and always says
//! which it was and why. The index only picks candidates: every row it returns
//! goes through the same [`TopK`] the scan uses, so scores, tie order and the
//! checks on a stored row do not depend on the path.

use std::collections::{BTreeSet, HashSet};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::warn;

use super::crud;
use super::error::ArangoError;
use super::index::{self, IndexInfo, VectorMetric};
use super::pool::ArangoPool;
use super::query::{self, ExecutionTarget, FoldLimits};
use super::search_filter::Matching;
use super::vector_index::{VECTOR_FIELD, VectorSource, candidates, n_probe, trained_count};
use crate::config::VectorIndexConfig;
use crate::embedding_profile::admission;
use crate::retrieval::TopK;

/// Work bound for exact scanning; memory is bounded independently by pages and top-K.
pub const MAX_SCANNED_EMBEDDINGS: u64 = 100_000;

/// Page and memory bounds of the scan. The row cap is a work budget, not a
/// memory estimate.
pub(crate) const SCAN_LIMITS: FoldLimits = FoldLimits {
    batch_size: 4,
    response_bytes: 256 * 1024,
    max_rows: MAX_SCANNED_EMBEDDINGS,
    server_memory_bytes: 32 * 1024 * 1024,
};

/// How a caller wants the stored vectors ranked.
///
/// There is no value that forces the index: a search that cannot use it still
/// has an answer from the scan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Ranking {
    /// Through the vector index where one is ready, by the scan where none is.
    #[default]
    Auto,
    /// By reading every stored vector.
    Exact,
}

/// Which way one search goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankPath {
    /// With several indexes on the field, the most lists and the fewest trained
    /// rows among them.
    Index {
        n_lists: u32,
        trained: u64,
    },
    Scan {
        reason: &'static str,
    },
}

/// What to rank, and for how many rows.
#[derive(Debug, Clone, Copy)]
pub struct RankRequest<'a> {
    pub query: &'a [f32],
    /// The model that made `query`. A stored row from another one fails the search.
    pub model: &'a str,
    pub limit: u32,
    pub ranking: Ranking,
}

/// The ranked rows, and how they were ranked.
#[derive(Debug, Clone)]
pub struct Ranked {
    /// `{chunk_key, parent_key, score}`, best first.
    pub items: Vec<Value>,
    /// `index` or `exact`.
    pub ranking: &'static str,
    pub reason: &'static str,
}

/// Why a ranking failed.
#[derive(Debug, thiserror::Error)]
#[error("ranking stored vectors failed{}", index_note(*.not_indexed))]
pub struct RankError {
    /// Why the index was not used, when the scan that stood in for it is what
    /// failed. A collection too large to scan fails with the scan's own row
    /// budget, which says nothing of the index that needs repair (s32).
    pub not_indexed: Option<&'static str>,
    pub source: ArangoError,
}

impl From<ArangoError> for RankError {
    fn from(source: ArangoError) -> Self {
        Self {
            not_indexed: None,
            source,
        }
    }
}

/// What an error message adds about the index, or nothing.
pub(crate) fn index_note(not_indexed: Option<&str>) -> String {
    not_indexed.map_or_else(String::new, |reason| {
        format!("; the vector index was not used ({reason})")
    })
}

/// Choose the path from what the caller asked for and the collection's index list.
///
/// Only an index HADES built itself, with the scan's metric and the query's
/// dimension, stands in for the scan. A rebuild puts two on the field, and one
/// that outlived its wait leaves them there until the rule is next applied.
/// ArangoDB leaves the choice between them undefined, but each holds every row,
/// so either answer will do once all of them are usable and ready. Scanning
/// instead would refuse every search of a collection too large to scan (s32).
pub fn choose_path(ranking: Ranking, indexes: &[IndexInfo], query_dimension: usize) -> RankPath {
    let scan = |reason| RankPath::Scan { reason };
    if ranking == Ranking::Exact {
        return scan("requested");
    }
    let mut shape: Option<(u32, u64)> = None;
    let mut all_ready = true;
    for index in on_field(indexes) {
        let Some((n_lists, trained)) = usable_shape(index, query_dimension) else {
            return scan("index_mismatch");
        };
        // Before 3.12.9 the server reports no state, and lists only indexes it
        // has finished building.
        all_ready &= matches!(index.training_state.as_deref(), None | Some("ready"));
        // A query carries one probe count, and which index it meets is not
        // known. The count grows with the lists and shrinks with the trained
        // rows, so the most lists and the fewest rows give at least the probes
        // that the rule promises for either index alone.
        shape = Some(shape.map_or((n_lists, trained), |(lists, rows)| {
            (lists.max(n_lists), rows.min(trained))
        }));
    }
    match shape {
        None => scan("no_index"),
        Some(_) if !all_ready => scan("index_not_ready"),
        Some((n_lists, trained)) => RankPath::Index { n_lists, trained },
    }
}

/// The vector indexes on the field HADES searches.
fn on_field(indexes: &[IndexInfo]) -> impl Iterator<Item = &IndexInfo> {
    indexes
        .iter()
        .filter(|index| index.index_type == "vector" && index.fields == [VECTOR_FIELD])
}

/// The list count and the trained rows of an index a query of this dimension
/// can use, once it is ready.
fn usable_shape(index: &IndexInfo, query_dimension: usize) -> Option<(u32, u64)> {
    let param = |name| index.params.as_ref().and_then(|params| params.get(name));
    let number = |name| param(name).and_then(Value::as_u64);
    let trained = trained_count(&index.name)?;
    let n_lists = u32::try_from(number("nLists")?).ok()?;
    let fits = param("metric").and_then(Value::as_str) == Some(VectorMetric::Cosine.as_str())
        && number("dimension") == Some(query_dimension as u64);
    fits.then_some((n_lists, trained))
}

/// ArangoDB's error number for a vector index that is not trained yet.
const VECTOR_INDEX_NOT_TRAINED: u32 = 1555;

/// Why the scan takes over after an index query failed, or `None` when the
/// search has to fail.
///
/// Only the server's own refusal falls back. A stored row that failed its
/// check must fail the search here as it does on the scan, or the index would
/// hide a corpus that needs repair.
pub fn fallback_reason(error: &ArangoError) -> Option<&'static str> {
    match error {
        ArangoError::Api {
            error_num: VECTOR_INDEX_NOT_TRAINED,
            ..
        } => Some("index_not_ready"),
        ArangoError::Api { .. } => Some("index_failed"),
        _ => None,
    }
}

/// Rank the vectors of `source` against a query.
///
/// The index list is read on every search. A cached one would have to hear
/// about every rebuild. `guard` is held by whichever query is running until its
/// cursor is cleaned up, as in [`query::query_fold`].
pub async fn rank<G: Clone + Send + 'static>(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    source: &VectorSource,
    request: RankRequest<'_>,
    guard: G,
) -> Result<Ranked, RankError> {
    // Why the index list could not be read. The scan does not need it, so that
    // alone does not fail a search (s32).
    let mut unreadable = None;
    let indexes = match request.ranking {
        Ranking::Exact => Vec::new(),
        Ranking::Auto => match index::list_indexes_via(pool.writer(), source.collection).await {
            // 1203 is "no such collection". The scan then reports it, as it
            // does for a caller who never asked about an index.
            Err(ArangoError::Api {
                status: 404,
                error_num: 1203,
                ..
            }) => Vec::new(),
            // The scan takes the same route, so it could not answer either.
            Err(error @ (ArangoError::Transport(_) | ArangoError::EndpointUnavailable { .. })) => {
                return Err(error.into());
            }
            Err(error) => {
                unreadable = Some(error.to_string());
                Vec::new()
            }
            Ok(indexes) => indexes,
        },
    };
    let path = match unreadable {
        Some(_) => RankPath::Scan {
            reason: "index_failed",
        },
        None => choose_path(request.ranking, &indexes, request.query.len()),
    };
    let (reason, detail) = match path {
        RankPath::Scan { reason } => (reason, unreadable),
        RankPath::Index { n_lists, trained } => {
            let wanted = candidates(request.limit);
            let probes = n_probe(n_lists, trained, wanted, cfg.probe_percent);
            match by_index(pool, source, &request, wanted, probes, guard.clone()).await {
                Ok(items) if items.len() as u64 >= u64::from(request.limit).min(trained) => {
                    return Ok(Ranked {
                        items,
                        ranking: "index",
                        reason: "index_ready",
                    });
                }
                Ok(items) => {
                    let found = format!("{} of {} rows", items.len(), request.limit);
                    ("index_short", Some(found))
                }
                Err(error) => {
                    let Some(reason) = fallback_reason(&error) else {
                        return Err(error.into());
                    };
                    (reason, Some(error.to_string()))
                }
            }
        }
    };
    // An index that is there and was not used needs somebody's attention, and
    // the caller of a search may not be the one to give it. No index at all is
    // the normal state of a small collection.
    if !matches!(reason, "requested" | "no_index") {
        warn!(
            database = %pool.database(),
            collection = source.collection,
            reason,
            detail = detail.as_deref(),
            "the vector index was not used; ranking by the scan"
        );
    }
    let items = scan(pool, source, &request, guard)
        .await
        .map_err(|source| RankError {
            not_indexed: (request.ranking == Ranking::Auto).then_some(reason),
            source,
        })?;
    Ok(Ranked {
        items,
        ranking: "exact",
        reason,
    })
}

/// Rank the `wanted` rows the index names, from `probes` of its lists.
async fn by_index<G: Send + 'static>(
    pool: &ArangoPool,
    source: &VectorSource,
    request: &RankRequest<'_>,
    wanted: u32,
    probes: u32,
    guard: G,
) -> Result<Vec<Value>, ArangoError> {
    let aql = format!(
        "FOR emb IN @@embeddings \
         SORT APPROX_NEAR_COSINE(emb.{VECTOR_FIELD}, @query, {{ nProbe: @n_probe }}) DESC \
         LIMIT @candidates RETURN {}",
        row_shape(source)
    );
    let bind = json!({
        "@embeddings": source.collection,
        "query": request.query,
        "n_probe": probes,
        "candidates": wanted,
    });
    let limits = FoldLimits {
        max_rows: u64::from(wanted),
        ..SCAN_LIMITS
    };
    fold(pool, &aql, bind, limits, source, request, guard).await
}

/// Rank by reading every stored vector.
async fn scan<G: Send + 'static>(
    pool: &ArangoPool,
    source: &VectorSource,
    request: &RankRequest<'_>,
    guard: G,
) -> Result<Vec<Value>, ArangoError> {
    let aql = format!("FOR emb IN @@embeddings RETURN {}", row_shape(source));
    let bind = json!({"@embeddings": source.collection});
    fold(pool, &aql, bind, SCAN_LIMITS, source, request, guard).await
}

/// Rank only the vectors of the rows that a filter matches (g16).
///
/// The filter comes first and the ranking after it. The other way round a few best rows
/// of the whole collection would be filtered down to none. So the index on the vectors,
/// which picks such rows, is not used, and the bounds of the scan hold.
pub(crate) async fn rank_matching<G: Send + 'static>(
    pool: &ArangoPool,
    source: &VectorSource,
    request: RankRequest<'_>,
    matching: &Matching,
    guard: G,
) -> Result<Ranked, RankError> {
    // The keys as one list: with an index on the foreign key each is looked up, and
    // without one the vectors are read once.
    let aql = format!(
        "LET matching = {} FOR emb IN @@embeddings FILTER emb.{} IN matching RETURN {}",
        matching.keys,
        source.foreign_key,
        row_shape(source)
    );
    let mut bind = matching.bind.clone();
    bind.insert("@embeddings".into(), json!(source.collection));
    let bind = Value::Object(bind);
    let items = fold(pool, &aql, bind, SCAN_LIMITS, source, &request, guard).await?;
    Ok(Ranked {
        items,
        ranking: "exact",
        reason: "filter",
    })
}

/// Score every row `aql` returns. Each call starts its own [`TopK`], so nothing
/// an index query saw before it failed reaches the scan that follows.
async fn fold<G: Send + 'static>(
    pool: &ArangoPool,
    aql: &str,
    bind: Value,
    limits: FoldLimits,
    source: &VectorSource,
    request: &RankRequest<'_>,
    guard: G,
) -> Result<Vec<Value>, ArangoError> {
    let top = TopK::new(
        request.query.to_vec(),
        request.model.to_string(),
        source.foreign_key,
        request.limit as usize,
    )?;
    let top = query::query_fold(
        pool,
        aql,
        bind,
        limits,
        top,
        |top, row| top.insert(row),
        guard,
    )
    .await?;
    Ok(top.into_items())
}

/// The row [`TopK::insert`] checks. Both paths return it.
fn row_shape(source: &VectorSource) -> String {
    let VectorSource {
        key_field,
        foreign_key,
        ..
    } = source;
    format!(
        "{{ chunk_key: emb.{key_field}, {foreign_key}: emb.{foreign_key}, model: emb.model, \
         dimension: emb.dimension, embedding: emb.{VECTOR_FIELD} }}"
    )
}

/// The most probes one [`verify`] runs. Each reads the whole collection once
/// for its scan (s32).
pub const MAX_VERIFY_PROBES: u32 = 200;

/// How far the index's answers are from the scan's, over the probes that ran.
#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub collection: String,
    pub vectors: u64,
    /// The index that was checked, by name. Every one of them, separated by
    /// commas, when a rebuild left two: the server does not say which it used.
    pub index: String,
    /// Probes that ran: fewer than asked for on a collection with fewer rows.
    pub probes: u32,
    pub limit: u32,
    /// Probes whose two answers were the same rows in the same order.
    pub identical: u32,
    /// Probes the scan answered although the index was asked.
    pub fallbacks: u32,
    pub mean_overlap: f64,
    pub min_overlap: f64,
    /// Median time of the calls that asked for the index. A fallback's time
    /// includes the scan that stood in.
    pub index_ms_median: u64,
    pub scan_ms_median: u64,
    pub required_overlap: f64,
    pub pass: bool,
}

/// Why [`verify`] has no report to give.
#[derive(Debug, thiserror::Error)]
pub enum VerifyError {
    #[error(
        "'{collection}' has no vector index that a search would use ({reason}), \
         so there is nothing to compare with the scan"
    )]
    NoIndex {
        collection: String,
        reason: &'static str,
    },
    #[error(
        "'{collection}' holds {vectors} vectors and a scan reads at most \
         {MAX_SCANNED_EMBEDDINGS}, so there is no scan to compare the index with"
    )]
    AboveScanCap { collection: String, vectors: u64 },
    #[error(
        "the vector index of '{collection}' changed during the check, so the answers \
         are not all from the index the check began with; run it again"
    )]
    IndexChanged { collection: String },
    #[error("reading the stored vectors failed")]
    Db(#[from] ArangoError),
    /// Kept whole: it says why the index was not used when the scan that stood
    /// in for it failed.
    #[error(transparent)]
    Rank(#[from] RankError),
}

/// The share of the scan's rows that the index returned too.
///
/// Counted by `chunk_key`, which has to be unique within an answer. It is
/// because every writer of a vector row derives the row's `_key` from that key
/// (`keys::embedding_key`, `keys::figure_embedding_key`, and the same value on
/// the managed paths), so a second row for one chunk replaces the first or is
/// refused. No index on the collection enforces it: a row inserted by hand
/// could repeat a key.
pub fn overlap(by_index: &[Value], by_scan: &[Value]) -> f64 {
    if by_scan.is_empty() {
        return 1.0;
    }
    fn key(item: &Value) -> Option<&str> {
        item["chunk_key"].as_str()
    }
    let found: HashSet<_> = by_index.iter().filter_map(key).collect();
    let shared = by_scan
        .iter()
        .filter_map(key)
        .filter(|key| found.contains(key))
        .count();
    shared as f64 / by_scan.len() as f64
}

/// A stored row used as a query.
#[derive(Deserialize)]
struct Probe {
    model: String,
    embedding: Vec<f32>,
}

/// The row at `offset` in key order.
async fn probe_at(
    pool: &ArangoPool,
    source: &VectorSource,
    offset: u64,
) -> Result<Probe, ArangoError> {
    let aql = format!(
        "FOR e IN @@embeddings SORT e._key LIMIT @offset, 1 \
         RETURN {{ model: e.model, embedding: e.{VECTOR_FIELD} }}"
    );
    let bind = json!({"@embeddings": source.collection, "offset": offset});
    let found = query::query(
        pool,
        &aql,
        Some(&bind),
        None,
        false,
        ExecutionTarget::Writer,
    )
    .await?;
    let row = found.results.into_iter().next().ok_or_else(|| {
        ArangoError::Request(format!(
            "no stored row at position {offset}: rows were removed while the check ran"
        ))
    })?;
    serde_json::from_value(row).map_err(|error| {
        ArangoError::Request(format!(
            "the stored row at position {offset} has no usable model or vector: {error}"
        ))
    })
}

/// How far under the bar a mean overlap may be and still meet it.
///
/// Adding floats can leave a mean that is exactly the bar a hair under it, 2e-16
/// or so. One row missing from one answer lowers the mean by 5e-6 or more (200
/// probes of 1,000 rows), so the tolerance hides no missing row (s32).
const MEAN_TOLERANCE: f64 = 1e-9;

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn median_ms(mut times: Vec<Duration>) -> u64 {
    times.sort_unstable();
    let middle = times.len() / 2;
    let median = if times.len().is_multiple_of(2) {
        (times[middle - 1] + times[middle]) / 2
    } else {
        times[middle]
    };
    u64::try_from(median.as_millis()).unwrap_or(u64::MAX)
}

/// Rank stored rows through the index and by the scan, and compare the answers.
///
/// The probes are rows spread evenly through the collection in key order, each
/// ranked with its own model, so nothing is embedded. It only reads: an index
/// that does not pass stays in place, and what to do about it is the
/// operator's call. Every request takes the route search takes (s32).
pub async fn verify(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    source: &VectorSource,
    probes: u32,
    limit: u32,
    required_overlap: f64,
) -> Result<VerifyReport, VerifyError> {
    let collection = source.collection.to_string();
    // Search scans there whatever is on the collection, and `create-index` skips
    // it, so `no_index` would send the operator the wrong way.
    if admission::is_managed(pool).await? {
        return Err(VerifyError::NoIndex {
            collection,
            reason: "managed_database",
        });
    }
    let vectors = crud::count_collection_via(pool.writer(), source.collection).await?;
    if vectors == 0 {
        return Err(VerifyError::NoIndex {
            collection,
            reason: "no_vectors",
        });
    }
    if vectors > MAX_SCANNED_EMBEDDINGS {
        return Err(VerifyError::AboveScanCap {
            collection,
            vectors,
        });
    }
    // More probes than rows would rank the same row again.
    let probes = u64::from(probes.max(1)).min(vectors);

    let ids = |indexes: &[IndexInfo]| -> BTreeSet<String> {
        on_field(indexes).map(|index| index.id.clone()).collect()
    };
    let mut index = None;
    let mut checked = BTreeSet::new();
    let mut overlaps = Vec::new();
    let (mut index_times, mut scan_times) = (Vec::new(), Vec::new());
    let (mut identical, mut fallbacks) = (0, 0);
    for i in 0..probes {
        let probe = probe_at(pool, source, i * vectors / probes).await?;
        if index.is_none() {
            let indexes = index::list_indexes_via(pool.writer(), source.collection).await?;
            match choose_path(Ranking::Auto, &indexes, probe.embedding.len()) {
                RankPath::Index { .. } => {
                    let names: Vec<_> = on_field(&indexes).map(|i| i.name.as_str()).collect();
                    index = Some(names.join(", "));
                    checked = ids(&indexes);
                }
                RankPath::Scan { reason } => {
                    return Err(VerifyError::NoIndex { collection, reason });
                }
            }
        }
        let request = |ranking| RankRequest {
            query: &probe.embedding,
            model: &probe.model,
            limit,
            ranking,
        };
        let started = Instant::now();
        let by_index = rank(pool, cfg, source, request(Ranking::Auto), ()).await?;
        index_times.push(started.elapsed());
        let started = Instant::now();
        let by_scan = rank(pool, cfg, source, request(Ranking::Exact), ()).await?;
        scan_times.push(started.elapsed());

        fallbacks += u32::from(by_index.ranking != "index");
        identical += u32::from(by_index.items == by_scan.items);
        overlaps.push(overlap(&by_index.items, &by_scan.items));
    }
    // Each probe took whatever index was there. After a rebuild in between the
    // numbers belong to two indexes, and the report would name one (s32).
    let now = index::list_indexes_via(pool.writer(), source.collection).await?;
    if ids(&now) != checked {
        return Err(VerifyError::IndexChanged { collection });
    }

    let mean_overlap = mean(&overlaps);
    Ok(VerifyReport {
        collection,
        vectors,
        index: index.unwrap_or_default(),
        probes: overlaps.len() as u32,
        limit,
        identical,
        fallbacks,
        // Rounded for the reader only. `pass` is judged on the mean itself.
        mean_overlap: (mean_overlap * 1e12).round() / 1e12,
        min_overlap: overlaps.iter().copied().fold(1.0, f64::min),
        index_ms_median: median_ms(index_times),
        scan_ms_median: median_ms(scan_times),
        required_overlap,
        pass: mean_overlap + MEAN_TOLERANCE >= required_overlap && fallbacks == 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::ArangoClient;
    use crate::db::collections::CollectionProfile;
    use crate::db::vector_index::index_name;
    use crate::embedding_profile::store::COLLECTION;

    fn vec_index(name: &str, dimension: u64, metric: &str, state: Option<&str>) -> IndexInfo {
        serde_json::from_value(json!({
            "id": format!("embeddings/{name}"), "name": name, "type": "vector",
            "fields": ["embedding"], "trainingState": state,
            "params": {"metric": metric, "dimension": dimension, "nLists": 45},
        }))
        .unwrap()
    }

    #[test]
    fn the_path_is_chosen_from_the_index_list() {
        let primary: IndexInfo = serde_json::from_value(
            json!({"id": "embeddings/0", "type": "primary", "fields": ["_key"]}),
        )
        .unwrap();
        let ready = vec_index("hades_vec_2000", 2048, "cosine", Some("ready"));
        let index = RankPath::Index {
            n_lists: 45,
            trained: 2000,
        };
        let scan = |reason| RankPath::Scan { reason };
        assert_eq!(
            choose_path(Ranking::Auto, &[primary.clone(), ready.clone()], 2048),
            index
        );
        // A server too old to report a training state lists only trained indexes.
        assert_eq!(
            choose_path(
                Ranking::Auto,
                &[vec_index("hades_vec_2000", 2048, "cosine", None)],
                2048
            ),
            index
        );
        assert_eq!(
            choose_path(Ranking::Exact, std::slice::from_ref(&ready), 2048),
            scan("requested")
        );
        assert_eq!(
            choose_path(Ranking::Auto, &[primary], 2048),
            scan("no_index")
        );
        let mut elsewhere = ready.clone();
        elsewhere.fields = vec!["structural_embedding".into()];
        assert_eq!(
            choose_path(Ranking::Auto, &[elsewhere], 2048),
            scan("no_index")
        );
        let mut no_lists = ready.clone();
        no_lists.params = Some(json!({"metric": "cosine", "dimension": 2048}));
        for odd in [
            vec![vec_index("idx_18", 2048, "cosine", Some("ready"))],
            vec![vec_index("hades_vec_2000", 2048, "l2", Some("ready"))],
            vec![vec_index("hades_vec_2000", 1024, "cosine", Some("ready"))],
            vec![no_lists],
        ] {
            assert_eq!(
                choose_path(Ranking::Auto, &odd, 2048),
                scan("index_mismatch"),
                "{odd:?}"
            );
        }
        let training = vec_index("hades_vec_2000", 2048, "cosine", Some("training"));
        assert_eq!(
            choose_path(Ranking::Auto, &[training], 2048),
            scan("index_not_ready")
        );
    }

    /// A rebuild leaves two indexes for a while. The server may answer from
    /// either, so a search goes through them only when each one would do (s32).
    #[test]
    fn several_indexes_are_used_when_each_one_is_usable() {
        let first = vec_index("hades_vec_2000", 2048, "cosine", Some("ready"));
        let mut second = vec_index("hades_vec_8000", 2048, "cosine", Some("ready"));
        second.params = Some(json!({"metric": "cosine", "dimension": 2048, "nLists": 89}));
        // The most lists and the fewest trained rows, in either order of the list.
        let both = RankPath::Index {
            n_lists: 89,
            trained: 2000,
        };
        for listed in [
            [first.clone(), second.clone()],
            [second.clone(), first.clone()],
        ] {
            assert_eq!(choose_path(Ranking::Auto, &listed, 2048), both);
        }
        // A server that reports no state lists only finished indexes.
        let mut stateless = second.clone();
        stateless.training_state = None;
        assert_eq!(
            choose_path(Ranking::Auto, &[first.clone(), stateless], 2048),
            both
        );

        let odd = |name, dimension, metric, state| vec_index(name, dimension, metric, Some(state));
        for (other, reason) in [
            (
                odd("hades_vec_8000", 2048, "cosine", "training"),
                "index_not_ready",
            ),
            (
                odd("hades_vec_8000", 2048, "cosine", "unusable"),
                "index_not_ready",
            ),
            (odd("idx_18", 2048, "cosine", "ready"), "index_mismatch"),
            (odd("hades_vec_8000", 2048, "l2", "ready"), "index_mismatch"),
            (
                odd("hades_vec_8000", 1024, "cosine", "ready"),
                "index_mismatch",
            ),
            // One that never will do outranks one that only needs time.
            (odd("idx_18", 2048, "cosine", "training"), "index_mismatch"),
        ] {
            for listed in [
                [first.clone(), other.clone()],
                [other.clone(), first.clone()],
            ] {
                assert_eq!(
                    choose_path(Ranking::Auto, &listed, 2048),
                    RankPath::Scan { reason },
                    "{listed:?}"
                );
            }
        }
    }

    /// Whichever index the server picks, the query probes at least the lists
    /// the rule gives for that index alone (s32).
    #[test]
    fn two_indexes_are_probed_as_much_as_either_alone() {
        let shapes = [(8, 64), (17, 304), (45, 2_000), (316, 100_000), (32, 5_000)];
        for limit in [1, 10, 1_000] {
            for (a, b) in shapes
                .iter()
                .flat_map(|a| shapes.iter().map(move |b| (a, b)))
            {
                let index = |(lists, trained): (u32, u64)| {
                    let mut index =
                        vec_index(&index_name(trained, 0), 2048, "cosine", Some("ready"));
                    index.params =
                        Some(json!({"metric": "cosine", "dimension": 2048, "nLists": lists}));
                    index
                };
                let path = choose_path(Ranking::Auto, &[index(*a), index(*b)], 2048);
                let RankPath::Index { n_lists, trained } = path else {
                    panic!("{a:?} {b:?}: {path:?}");
                };
                let probes = |lists, trained| n_probe(lists, trained, candidates(limit), 25);
                let together = probes(n_lists, trained);
                assert!(
                    together >= probes(a.0, a.1) && together >= probes(b.0, b.1),
                    "{a:?} {b:?} limit {limit}: {together}"
                );
            }
        }
    }

    #[test]
    fn only_a_server_refusal_of_the_index_query_falls_back() {
        let api = |error_num| ArangoError::Api {
            status: 400,
            error_num,
            message: "m".into(),
            body: json!({}),
        };
        assert_eq!(fallback_reason(&api(1555)), Some("index_not_ready"));
        assert_eq!(fallback_reason(&api(1554)), Some("index_failed"));
        assert_eq!(fallback_reason(&api(32)), Some("index_failed"));
        // A stored row that failed its check fails the search, as it does on the scan.
        assert_eq!(
            fallback_reason(&ArangoError::Request(
                "stored embedding has invalid keys or vector".into()
            )),
            None
        );
    }

    // `rank` against scripted replies: what it asks the server, and what it
    // carries from one path to the other.

    const LIST: &str = "GET index?collection=embeddings";
    const CURSOR: &str = "POST cursor";

    /// The index list, holding one ready index of two dimensions trained on `trained` rows.
    fn listed(trained: u64) -> Reply {
        let mut index = json!({
            "id": "embeddings/1", "type": "vector", "fields": ["embedding"],
            "trainingState": "ready",
            "params": {"metric": "cosine", "dimension": 2, "nLists": 8},
        });
        index["name"] = json!(format!("hades_vec_{trained}"));
        Reply::page(json!({"indexes": [index]}))
    }

    fn row(key: &str, vector: [f64; 2]) -> Value {
        json!({"chunk_key": key, "parent_key": "p", "model": "m", "dimension": 2, "embedding": vector})
    }

    fn page(rows: Vec<Value>) -> Reply {
        Reply::page(json!({"hasMore": false, "result": rows}))
    }

    fn refused(status: u16, number: u32) -> Reply {
        let mut reply = Reply::page(json!({
            "error": true, "code": status, "errorNum": number, "errorMessage": "refused",
        }));
        reply.status = status;
        reply
    }

    /// Rank two rows for `[1, 0]` against scripted replies. Gives the answer
    /// and every request the server saw, with its body.
    async fn scripted(
        replies: Vec<Reply>,
        ranking: Ranking,
    ) -> (Result<Ranked, ArangoError>, Vec<(String, Value)>) {
        asked(Mock::new(replies).await, ranking).await
    }

    /// [`scripted`] on a mock the test has already set up.
    async fn asked(
        mut mock: Mock,
        ranking: Ranking,
    ) -> (Result<Ranked, ArangoError>, Vec<(String, Value)>) {
        let request = RankRequest {
            query: &[1.0, 0.0],
            model: "m",
            limit: 2,
            ranking,
        };
        let source = VectorSource::text(CollectionProfile::get("default").unwrap());
        let answer = rank(
            &mock.pool,
            &VectorIndexConfig::default(),
            &source,
            request,
            (),
        )
        .await
        .map_err(|error| error.source);
        let mut seen = Vec::new();
        while let Ok(event) = mock.events.try_recv() {
            seen.push(event);
        }
        (answer, seen)
    }

    fn requests(seen: &[(String, Value)]) -> Vec<&str> {
        seen.iter().map(|(request, _)| request.as_str()).collect()
    }

    fn keys(ranked: &Ranked) -> Vec<&str> {
        ranked
            .items
            .iter()
            .map(|item| item["chunk_key"].as_str().unwrap())
            .collect()
    }

    #[tokio::test]
    async fn a_ready_index_answers_and_its_candidates_are_scored_again() {
        // Handed back out of order: the answer is in the order of the exact score.
        let replies = vec![
            listed(64),
            page(vec![
                row("far", [0.0, 1.0]),
                row("near", [1.0, 0.0]),
                row("mid", [1.0, 1.0]),
            ]),
        ];
        let (answer, seen) = scripted(replies, Ranking::Auto).await;
        let answer = answer.unwrap();
        assert_eq!((answer.ranking, answer.reason), ("index", "index_ready"));
        assert_eq!(keys(&answer), ["near", "mid"]);
        assert_eq!(answer.items[0]["score"], 1.0);
        assert_eq!(requests(&seen), [LIST, CURSOR]);
        let body = &seen[1].1;
        assert!(
            body["query"]
                .as_str()
                .unwrap()
                .contains("APPROX_NEAR_COSINE(emb.embedding, @query, { nProbe: @n_probe }) DESC"),
            "{body}"
        );
        // limit + 16 rows, and the lists that cover four times that many of 64.
        assert_eq!(
            body["bindVars"],
            json!({"@embeddings": "embeddings", "query": [1.0, 0.0], "n_probe": 8, "candidates": 18})
        );
    }

    /// [`listed`] with a second ready index beside the first, of 11 lists over 128 rows.
    fn listed_two() -> Reply {
        let mut both = listed(64);
        let second = json!({
            "id": "embeddings/2", "name": "hades_vec_128", "type": "vector",
            "fields": ["embedding"], "trainingState": "ready",
            "params": {"metric": "cosine", "dimension": 2, "nLists": 11},
        });
        both.body["indexes"].as_array_mut().unwrap().push(second);
        both
    }

    /// What a rebuild that ended `pending` leaves must not keep a collection
    /// too large for the scan from being searched (s32).
    #[tokio::test]
    async fn two_ready_indexes_answer_and_a_refusal_still_falls_back() {
        let rows = || page(vec![row("a", [1.0, 0.0]), row("b", [1.0, 1.0])]);
        let (answer, seen) = scripted(vec![listed_two(), rows()], Ranking::Auto).await;
        let answer = answer.unwrap();
        assert_eq!((answer.ranking, answer.reason), ("index", "index_ready"));
        assert_eq!(requests(&seen), [LIST, CURSOR]);
        assert_eq!(seen[1].1["bindVars"]["n_probe"], 11);

        let replies = vec![listed_two(), refused(400, 1554), rows()];
        let (answer, _) = scripted(replies, Ranking::Auto).await;
        let answer = answer.unwrap();
        assert_eq!((answer.ranking, answer.reason), ("exact", "index_failed"));
        assert_eq!(keys(&answer), ["a", "b"]);
    }

    #[tokio::test]
    async fn an_exact_request_never_reads_the_index_list() {
        let replies = vec![page(vec![row("near", [1.0, 0.0])])];
        let (answer, seen) = scripted(replies, Ranking::Exact).await;
        let answer = answer.unwrap();
        assert_eq!((answer.ranking, answer.reason), ("exact", "requested"));
        assert_eq!(requests(&seen), [CURSOR]);
    }

    #[tokio::test]
    async fn a_fallback_scans_afresh_and_names_its_reason() {
        // `ghost` is only in the index's answer. It must not reach the scan's.
        let ghost = || row("ghost", [1.0, 0.0]);
        for (index_answer, reason) in [
            (vec![refused(400, 1554)], "index_failed"),
            (vec![refused(400, 1555)], "index_not_ready"),
            (vec![page(vec![ghost()])], "index_short"),
            (
                vec![
                    Reply::page(json!({"id": "123", "hasMore": true, "result": [ghost()]})),
                    refused(500, 32),
                    Reply::page(json!({"error": false, "code": 202})),
                ],
                "index_failed",
            ),
        ] {
            let mut replies = vec![listed(64)];
            replies.extend(index_answer);
            replies.push(page(vec![row("b", [1.0, 1.0]), row("a", [1.0, 0.0])]));
            let (answer, _) = scripted(replies, Ranking::Auto).await;
            let answer = answer.unwrap();
            assert_eq!((answer.ranking, answer.reason), ("exact", reason));
            assert_eq!(keys(&answer), ["a", "b"], "{reason}");
        }
    }

    #[tokio::test]
    async fn an_index_trained_on_fewer_rows_than_asked_for_is_not_short() {
        let replies = vec![listed(1), page(vec![row("only", [1.0, 0.0])])];
        let (answer, _) = scripted(replies, Ranking::Auto).await;
        let answer = answer.unwrap();
        assert_eq!((answer.ranking, answer.reason), ("index", "index_ready"));
    }

    #[tokio::test]
    async fn a_bad_candidate_fails_the_search_and_is_not_hidden_by_the_scan() {
        let mut foreign = row("other", [1.0, 0.0]);
        foreign["model"] = json!("other-model");
        let mut wrong_dimension = row("wrong", [1.0, 0.0]);
        wrong_dimension["dimension"] = json!(3);
        let broken = row("broken", [0.0, 0.0]);
        for bad in [foreign, wrong_dimension, broken] {
            let replies = vec![listed(64), page(vec![row("a", [1.0, 0.0]), bad.clone()])];
            let (answer, seen) = scripted(replies, Ranking::Auto).await;
            let error = answer.unwrap_err();
            assert!(
                error.to_string().contains("stored embedding"),
                "{bad}: {error}"
            );
            assert_eq!(requests(&seen), [LIST, CURSOR], "{bad}");
        }
    }

    /// The server lists an inverted index's fields as objects. One beside the
    /// vector index, or alone, must not cost the collection its search (s32).
    #[tokio::test]
    async fn an_index_of_another_kind_does_not_stop_the_search() {
        let inverted = || {
            json!({"id": "embeddings/2", "name": "inv", "type": "inverted",
                "fields": [{"name": "parent_key"}, {"name": "embedding", "analyzer": "identity"}]})
        };
        let mut both = listed(64);
        both.body["indexes"]
            .as_array_mut()
            .unwrap()
            .push(inverted());
        let replies = vec![both, page(vec![row("a", [1.0, 0.0]), row("b", [1.0, 1.0])])];
        let (answer, _) = scripted(replies, Ranking::Auto).await;
        let answer = answer.unwrap();
        assert_eq!((answer.ranking, answer.reason), ("index", "index_ready"));

        let alone = Reply::page(json!({"indexes": [inverted()]}));
        let replies = vec![alone, page(vec![row("a", [1.0, 0.0])])];
        let (answer, _) = scripted(replies, Ranking::Auto).await;
        let answer = answer.unwrap();
        assert_eq!((answer.ranking, answer.reason), ("exact", "no_index"));
    }

    /// Search keeps to the writer route, so it still answers when only the
    /// read-only proxy is down (s32).
    #[tokio::test]
    async fn a_search_never_uses_the_reader_route() {
        let mut mock = Mock::new(vec![
            listed(64),
            page(vec![row("a", [1.0, 0.0]), row("b", [1.0, 1.0])]),
        ])
        .await;
        let absent = mock._dir.path().join("absent.sock");
        let reader = ArangoClient::with_socket(absent, "fixture", "fixture", "fixture");
        mock.pool = ArangoPool::new(reader, mock.pool.writer().clone());
        let (answer, seen) = asked(mock, Ranking::Auto).await;
        let answer = answer.unwrap();
        assert_eq!((answer.ranking, answer.reason), ("index", "index_ready"));
        assert_eq!(requests(&seen), [LIST, CURSOR]);
    }

    #[tokio::test]
    async fn a_missing_collection_is_no_index() {
        // The scan then reports the missing collection, as it always has.
        let replies = vec![refused(404, 1203), refused(404, 1203)];
        let (answer, seen) = scripted(replies, Ranking::Auto).await;
        assert!(answer.unwrap_err().is_not_found());
        assert_eq!(requests(&seen), [LIST, CURSOR]);
    }

    /// The scan needs no index list, so it answers when the list cannot be
    /// read (s32).
    #[tokio::test]
    async fn an_unreadable_index_list_falls_back_to_one_scan() {
        let unreadable = [
            refused(403, 11),
            refused(500, 4),
            Reply::page(json!({"error": false})),
            Reply::page(json!({"indexes": [{"type": "vector"}]})),
        ];
        for list in unreadable {
            let what = list.body.to_string();
            let replies = vec![list, page(vec![row("b", [1.0, 1.0]), row("a", [1.0, 0.0])])];
            let (answer, seen) = scripted(replies, Ranking::Auto).await;
            let answer = answer.unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_eq!((answer.ranking, answer.reason), ("exact", "index_failed"));
            assert_eq!(keys(&answer), ["a", "b"], "{what}");
            assert_eq!(requests(&seen), [LIST, CURSOR], "{what}");
        }

        // The scan would take the same route, so a server that is not there
        // fails the search at once.
        let mut mock = Mock::new(Vec::new()).await;
        let absent = mock._dir.path().join("absent.sock");
        let gone = ArangoClient::with_socket(absent, "fixture", "fixture", "fixture");
        mock.pool = ArangoPool::new(gone.clone(), gone);
        let (answer, _) = asked(mock, Ranking::Auto).await;
        let error = answer.unwrap_err();
        assert!(matches!(error, ArangoError::Transport(_)), "{error:?}");
    }

    /// `verify` is the one caller that asks for the index by name. A scan in
    /// its place would prove nothing, so it fails (s32).
    #[tokio::test]
    async fn verify_fails_when_the_index_list_cannot_be_read() {
        let replies = vec![count(2), probe("m", [1.0, 0.0]), refused(403, 11)];
        let (report, seen) = verified(replies, 1, 1).await;
        assert!(matches!(report, Err(VerifyError::Db(_))), "{report:?}");
        assert_eq!(requests(&seen), [COUNT, CURSOR, LIST]);
    }

    // `verify` against scripted replies: which rows it probes, what it asks the
    // server, and how it judges the two answers.

    const COUNT: &str = "GET collection/embeddings/count";

    fn count(rows: u64) -> Reply {
        Reply::page(json!({"count": rows}))
    }

    /// The stored row one probe is taken from.
    fn probe(model: &str, vector: [f64; 2]) -> Reply {
        page(vec![json!({"model": model, "embedding": vector})])
    }

    /// [`verify`] on a database that is not managed, which the mock answers for
    /// by itself.
    async fn verified(
        replies: Vec<Reply>,
        probes: u32,
        limit: u32,
    ) -> (Result<VerifyReport, VerifyError>, Vec<(String, Value)>) {
        verified_on(Mock::new(replies).await, probes, limit).await
    }

    /// [`verify`] on a mock whose read-only route is down.
    async fn verified_on(
        mock: Mock,
        probes: u32,
        limit: u32,
    ) -> (Result<VerifyReport, VerifyError>, Vec<(String, Value)>) {
        verified_at(mock, probes, limit, 0.95).await
    }

    /// [`verified_on`] with a bar of its own.
    async fn verified_at(
        mut mock: Mock,
        probes: u32,
        limit: u32,
        required_overlap: f64,
    ) -> (Result<VerifyReport, VerifyError>, Vec<(String, Value)>) {
        let absent = mock._dir.path().join("absent.sock");
        let reader = ArangoClient::with_socket(absent, "fixture", "fixture", "fixture");
        mock.pool = ArangoPool::new(reader, mock.pool.writer().clone());
        let source = VectorSource::text(CollectionProfile::get("default").unwrap());
        let answer = verify(
            &mock.pool,
            &VectorIndexConfig::default(),
            &source,
            probes,
            limit,
            required_overlap,
        )
        .await;
        let mut seen = Vec::new();
        while let Ok(event) = mock.events.try_recv() {
            seen.push(event);
        }
        (answer, seen)
    }

    /// `n` rows, best first for `[1, 0]`, the last one named `last`.
    fn best(n: usize, last: &str) -> Vec<Value> {
        (0..n)
            .map(|i| {
                let key = if i + 1 == n {
                    last.to_string()
                } else {
                    format!("k{i}")
                };
                row(&key, [1.0, 0.1 * i as f64])
            })
            .collect()
    }

    #[test]
    fn overlap_is_the_share_of_the_scans_rows_the_index_returned() {
        let keys = |ks: &[&str]| {
            ks.iter()
                .map(|k| json!({"chunk_key": k}))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            overlap(&keys(&["a", "b", "c", "d"]), &keys(&["a", "b", "c", "d"])),
            1.0
        );
        assert_eq!(
            overlap(&keys(&["a", "b", "x", "y"]), &keys(&["a", "b", "c", "d"])),
            0.5
        );
        assert_eq!(overlap(&keys(&[]), &keys(&["a"])), 0.0);
        assert_eq!(overlap(&keys(&[]), &keys(&[])), 1.0);
    }

    #[test]
    fn the_median_time_is_the_middle_one_or_between_the_middle_two() {
        let ms =
            |times: &[u64]| median_ms(times.iter().map(|t| Duration::from_millis(*t)).collect());
        assert_eq!(ms(&[900, 3, 5]), 5);
        assert_eq!(ms(&[900, 3, 7, 5]), 6);
        assert_eq!(ms(&[4]), 4);
    }

    /// Three rows and eight probes: each row is ranked once, by its own model
    /// and vector, and nothing is sent but reads on the search's route.
    #[tokio::test]
    async fn verify_ranks_each_row_once_when_there_are_fewer_than_probes() {
        let stored = [("m0", [1.0, 0.0]), ("m1", [0.0, 1.0]), ("m2", [1.0, 1.0])];
        let mut replies = vec![count(3)];
        for (i, (model, vector)) in stored.into_iter().enumerate() {
            replies.push(probe(model, vector));
            if i == 0 {
                replies.push(listed(3));
            }
            let mut found = row("a", vector);
            found["model"] = json!(model);
            replies.extend([listed(3), page(vec![found.clone()]), page(vec![found])]);
        }
        replies.push(listed(3));
        let (report, seen) = verified(replies, 8, 1).await;
        let report = report.unwrap();
        assert_eq!((report.probes, report.vectors, report.limit), (3, 3, 1));
        assert_eq!((report.identical, report.fallbacks), (3, 0));
        assert_eq!((report.mean_overlap, report.min_overlap), (1.0, 1.0));
        assert_eq!(report.collection, "embeddings");
        assert_eq!(report.index, "hades_vec_3");
        assert!(report.pass);

        let first = [COUNT, CURSOR, LIST, LIST, CURSOR, CURSOR];
        let next = [CURSOR, LIST, CURSOR, CURSOR];
        assert_eq!(
            requests(&seen),
            [&first[..], &next, &next, &[LIST]].concat()
        );
        let bound = |name: &str| -> Vec<Value> {
            seen.iter()
                .filter_map(|(_, body)| body["bindVars"].get(name).cloned())
                .collect()
        };
        assert_eq!(bound("offset"), [0, 1, 2]);
        assert_eq!(
            bound("query"),
            [json!([1.0, 0.0]), json!([0.0, 1.0]), json!([1.0, 1.0])]
        );
    }

    #[tokio::test]
    async fn verify_spreads_its_probes_through_the_collection() {
        // Five rows and three probes: also with fewer than twice as many rows
        // as probes, the last rows have to be reached.
        for (rows, probes, expected) in [(9, 2, vec![0, 4]), (5, 3, vec![0, 1, 3])] {
            let mut replies = vec![count(rows)];
            for i in 0..probes {
                replies.push(probe("m", [1.0, 0.0]));
                if i == 0 {
                    replies.push(listed(rows));
                }
                replies.extend([listed(rows), page(best(2, "k1")), page(best(2, "k1"))]);
            }
            replies.push(listed(rows));
            let (report, seen) = verified(replies, probes, 2).await;
            assert_eq!(report.unwrap().probes, probes);
            let offsets: Vec<_> = seen
                .iter()
                .filter_map(|(_, body)| body["bindVars"]["offset"].as_u64())
                .collect();
            assert_eq!(offsets, expected, "{rows} rows");
        }
    }

    /// The server may answer from either of two, so the report names both (s32).
    #[tokio::test]
    async fn verify_names_every_index_the_server_may_have_used() {
        let rows = || page(vec![row("a", [1.0, 0.0])]);
        let replies = vec![
            count(1),
            probe("m", [1.0, 0.0]),
            listed_two(),
            listed_two(),
            rows(),
            rows(),
            listed_two(),
        ];
        let (report, _) = verified(replies, 1, 1).await;
        let report = report.unwrap();
        assert_eq!(report.index, "hades_vec_64, hades_vec_128");
        assert!(report.pass, "{report:?}");
    }

    /// Search never uses an index there, so neither the missing one nor one
    /// built by hand is what the operator has to hear about.
    #[tokio::test]
    async fn verify_refuses_a_managed_database_before_it_reads_anything_else() {
        let managed = Reply::page(json!({"name": COLLECTION, "type": 2}));
        let mock = Mock::with_policy_responses(vec![managed]).await;
        let (answer, seen) = verified_on(mock, 8, 10).await;
        assert!(
            matches!(
                answer,
                Err(VerifyError::NoIndex {
                    reason: "managed_database",
                    ..
                })
            ),
            "{answer:?}"
        );
        assert_eq!(
            requests(&seen),
            [format!("GET collection/{COLLECTION}/properties")]
        );

        // Not knowing is an error, and not a database that is not managed.
        let mock = Mock::with_policy_responses(vec![refused(403, 11)]).await;
        let (failed, seen) = verified_on(mock, 8, 10).await;
        assert!(matches!(failed, Err(VerifyError::Db(_))), "{failed:?}");
        assert_eq!(seen.len(), 1);
    }

    #[tokio::test]
    async fn verify_refuses_what_it_cannot_compare() {
        let (none, seen) = verified(vec![count(0)], 8, 10).await;
        let none = none.unwrap_err();
        assert!(
            matches!(
                none,
                VerifyError::NoIndex {
                    reason: "no_vectors",
                    ..
                }
            ),
            "{none:?}"
        );
        assert_eq!(requests(&seen), [COUNT]);

        let (large, seen) = verified(vec![count(MAX_SCANNED_EMBEDDINGS + 1)], 8, 10).await;
        let large = large.unwrap_err();
        assert!(
            matches!(
                large,
                VerifyError::AboveScanCap {
                    vectors: 100_001,
                    ..
                }
            ),
            "{large:?}"
        );
        assert_eq!(requests(&seen), [COUNT]);

        // The listed index has two dimensions and is ready. A model of another
        // width makes it one no search would use.
        let wide = page(vec![json!({"model": "m", "embedding": [1.0, 0.0, 0.0]})]);
        let (other, seen) = verified(vec![count(64), wide, listed(64)], 8, 10).await;
        let other = other.unwrap_err();
        assert!(
            matches!(
                other,
                VerifyError::NoIndex {
                    reason: "index_mismatch",
                    ..
                }
            ),
            "{other:?}"
        );
        assert_eq!(requests(&seen), [COUNT, CURSOR, LIST]);

        for (error, reason) in [
            (none, "no_vectors"),
            (large, "100000"),
            (other, "index_mismatch"),
        ] {
            let message = error.to_string();
            assert!(
                message.contains("'embeddings'") && message.contains(reason),
                "{message}"
            );
        }
    }

    /// The scan that stood in agrees with the scan, and that proves nothing
    /// about the index.
    #[tokio::test]
    async fn a_probe_the_index_did_not_answer_fails_the_pass() {
        let replies = vec![
            count(1),
            probe("m", [1.0, 0.0]),
            listed(1),
            listed(1),
            refused(400, 1554),
            page(best(1, "a")),
            page(best(1, "a")),
            listed(1),
        ];
        let (report, _) = verified(replies, 1, 1).await;
        let report = report.unwrap();
        assert_eq!((report.fallbacks, report.mean_overlap), (1, 1.0));
        assert!(!report.pass, "{report:?}");
    }

    #[tokio::test]
    async fn an_index_that_misses_rows_is_reported_and_does_not_pass() {
        let replies = vec![
            count(2),
            probe("m", [1.0, 0.0]),
            listed(2),
            listed(2),
            page(best(2, "k1")),
            page(best(2, "k1")),
            probe("m", [1.0, 0.0]),
            listed(2),
            page(best(2, "x")),
            page(best(2, "k1")),
            listed(2),
        ];
        let (report, _) = verified(replies, 2, 2).await;
        let report = report.unwrap();
        assert_eq!((report.identical, report.fallbacks), (1, 0));
        assert_eq!((report.mean_overlap, report.min_overlap), (0.75, 0.5));
        assert_eq!(report.required_overlap, 0.95);
        assert!(!report.pass, "{report:?}");
    }

    /// Ten overlaps of 1.0 and ten of 0.9 average 0.95. Added up as floats
    /// they come to a hair less, which must not fail the default bar.
    #[tokio::test]
    async fn a_mean_exactly_at_the_bar_passes() {
        let mut replies = vec![count(20)];
        for i in 0..20 {
            replies.push(probe("m", [1.0, 0.0]));
            if i == 0 {
                replies.push(listed(20));
            }
            let last = if i < 10 { "k9" } else { "x" };
            replies.extend([listed(20), page(best(10, last)), page(best(10, "k9"))]);
        }
        replies.push(listed(20));
        let (report, _) = verified(replies, 20, 10).await;
        let report = report.unwrap();
        assert_eq!((report.mean_overlap, report.min_overlap), (0.95, 0.9));
        assert!(report.pass, "{report:?}");
    }

    /// A bar that no short decimal gives: the share one probe in three earns.
    /// Every digit of it counts, so the mean must not lose any before it is
    /// compared (s32).
    #[tokio::test]
    async fn a_bar_with_every_digit_of_a_third_is_met_by_a_third() {
        for (bar, pass) in [(0.333_333_333_333_333_3, true), (0.333_4, false)] {
            let mut replies = vec![count(3)];
            for i in 0..3 {
                replies.push(probe("m", [1.0, 0.0]));
                if i == 0 {
                    replies.push(listed(3));
                }
                let found = if i == 0 { "a" } else { "x" };
                replies.extend([listed(3), page(best(1, found)), page(best(1, "a"))]);
            }
            replies.push(listed(3));
            let (report, _) = verified_at(Mock::new(replies).await, 3, 1, bar).await;
            let report = report.unwrap();
            assert_eq!(report.pass, pass, "{report:?}");
            assert_eq!(report.required_overlap, bar);
        }
    }

    /// Each probe takes whatever index is there, so after a rebuild the numbers
    /// belong to two indexes and the report names one (s32).
    #[tokio::test]
    async fn an_index_that_changed_during_the_check_gives_no_report() {
        let rebuilt = || {
            let mut list = listed(1);
            list.body["indexes"][0]["id"] = json!("embeddings/9");
            list
        };
        let swapped = || {
            let mut list = listed_two();
            list.body["indexes"].as_array_mut().unwrap().reverse();
            list
        };
        let none = || Reply::page(json!({"indexes": []}));
        for (before, after, same) in [
            (listed(1), listed(1), true),
            (listed_two(), swapped(), true),
            (listed(1), rebuilt(), false),
            (listed(1), listed_two(), false),
            (listed(1), none(), false),
        ] {
            let case = format!("{} then {}", before.body, after.body);
            let during = Reply::page(before.body.clone());
            let replies = vec![
                count(1),
                probe("m", [1.0, 0.0]),
                before,
                during,
                page(best(1, "a")),
                page(best(1, "a")),
                after,
            ];
            let (answer, seen) = verified(replies, 1, 1).await;
            match answer {
                Ok(report) => assert!(same && report.pass, "{case}: {report:?}"),
                Err(error) => {
                    assert!(!same, "{case}: {error}");
                    assert!(
                        matches!(error, VerifyError::IndexChanged { .. }),
                        "{error:?}"
                    );
                    let message = error.to_string();
                    assert!(
                        message.contains("'embeddings'")
                            && message.contains("changed during the check")
                            && message.contains("run it again"),
                        "{message}"
                    );
                }
            }
            let expected = [COUNT, CURSOR, LIST, LIST, CURSOR, CURSOR, LIST];
            assert_eq!(requests(&seen), expected, "{case}");
        }
    }

    #[tokio::test]
    async fn a_probe_that_cannot_be_ranked_says_why_the_index_was_not_used() {
        let replies = vec![
            count(1),
            probe("m", [1.0, 0.0]),
            listed(1),
            listed(1),
            refused(400, 1554),
            refused(500, 32),
        ];
        let (report, _) = verified(replies, 1, 1).await;
        let error = report.unwrap_err();
        assert!(
            matches!(&error, VerifyError::Rank(rank) if rank.not_indexed == Some("index_failed")),
            "{error:?}"
        );
        assert!(error.to_string().contains("index_failed"), "{error}");
    }
}

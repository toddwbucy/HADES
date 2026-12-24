//! Ranking stored vectors against a query, through the index or the scan (s32).
//!
//! One function, [`rank`], decides which of the two answers and always says
//! which it was and why. The index only picks candidates: every row it returns
//! goes through the same [`TopK`] the scan uses, so scores, tie order and the
//! checks on a stored row do not depend on the path.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::warn;

use super::error::ArangoError;
use super::index::{self, IndexInfo, VectorMetric};
use super::pool::ArangoPool;
use super::query::{self, FoldLimits};
use super::vector_index::{VECTOR_FIELD, VectorSource, candidates, n_probe, trained_count};
use crate::config::VectorIndexConfig;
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
    Index { n_lists: u32, trained: u64 },
    Scan { reason: &'static str },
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
/// Only an index HADES built itself, alone on the field, with the scan's metric
/// and the query's dimension, stands in for the scan. ArangoDB leaves the
/// choice between two vector indexes on one field undefined, so two are a
/// mismatch even when each would do.
pub fn choose_path(ranking: Ranking, indexes: &[IndexInfo], query_dimension: usize) -> RankPath {
    if ranking == Ranking::Exact {
        return RankPath::Scan {
            reason: "requested",
        };
    }
    let mut on_field = indexes
        .iter()
        .filter(|index| index.index_type == "vector" && index.fields == [VECTOR_FIELD]);
    let Some(index) = on_field.next() else {
        return RankPath::Scan { reason: "no_index" };
    };
    let mismatch = RankPath::Scan {
        reason: "index_mismatch",
    };
    if on_field.next().is_some() {
        return mismatch;
    }
    let param = |name| index.params.as_ref().and_then(|params| params.get(name));
    let number = |name| param(name).and_then(Value::as_u64);
    let (Some(trained), Some(n_lists)) = (
        trained_count(&index.name),
        number("nLists").and_then(|lists| u32::try_from(lists).ok()),
    ) else {
        return mismatch;
    };
    if param("metric").and_then(Value::as_str) != Some(VectorMetric::Cosine.as_str())
        || number("dimension") != Some(query_dimension as u64)
    {
        return mismatch;
    }
    // Before 3.12.9 the server reports no state, and lists only indexes it has
    // finished building.
    match index.training_state.as_deref() {
        None | Some("ready") => RankPath::Index { n_lists, trained },
        Some(_) => RankPath::Scan {
            reason: "index_not_ready",
        },
    }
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
            listed => listed?,
        },
    };
    let (reason, detail) = match choose_path(request.ranking, &indexes, request.query.len()) {
        RankPath::Scan { reason } => (reason, None),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::ArangoClient;
    use crate::db::collections::CollectionProfile;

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
            vec![
                ready.clone(),
                vec_index("hades_vec_4000", 2048, "cosine", Some("ready")),
            ],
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
    async fn a_missing_collection_is_no_index_and_a_failed_list_is_an_error() {
        // The scan then reports the missing collection, as it always has.
        let replies = vec![refused(404, 1203), refused(404, 1203)];
        let (answer, seen) = scripted(replies, Ranking::Auto).await;
        assert!(answer.unwrap_err().is_not_found());
        assert_eq!(requests(&seen), [LIST, CURSOR]);

        let (answer, seen) = scripted(vec![refused(403, 11)], Ranking::Auto).await;
        assert!(answer.is_err());
        assert_eq!(requests(&seen), [LIST]);
    }
}

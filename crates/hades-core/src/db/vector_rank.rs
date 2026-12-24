//! Ranking stored vectors against a query, through the index or the scan (s32).
//!
//! One function, [`rank`], decides which of the two answers and always says
//! which it was and why. The index only picks candidates: every row it returns
//! goes through the same [`TopK`] the scan uses, so scores, tie order and the
//! checks on a stored row do not depend on the path.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::error::ArangoError;
use super::index::IndexInfo;
use super::pool::ArangoPool;
use super::query::{self, FoldLimits};
use super::vector_index::VectorSource;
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

/// Stub for the tests-first commit (s32).
pub fn choose_path(_ranking: Ranking, _indexes: &[IndexInfo], _query_dimension: usize) -> RankPath {
    RankPath::Scan { reason: "stub" }
}

/// Stub for the tests-first commit (s32).
pub fn fallback_reason(_error: &ArangoError) -> Option<&'static str> {
    Some("stub")
}

/// Stub for the tests-first commit (s32): always the scan.
pub async fn rank<G: Clone + Send + 'static>(
    pool: &ArangoPool,
    _cfg: &VectorIndexConfig,
    source: &VectorSource,
    request: RankRequest<'_>,
    guard: G,
) -> Result<Ranked, ArangoError> {
    let items = scan(pool, source, &request, guard).await?;
    Ok(Ranked {
        items,
        ranking: "exact",
        reason: "stub",
    })
}

/// Rank by reading every stored vector.
async fn scan<G: Send + 'static>(
    pool: &ArangoPool,
    source: &VectorSource,
    request: &RankRequest<'_>,
    guard: G,
) -> Result<Vec<Value>, ArangoError> {
    let aql = format!("FOR emb IN @@embeddings RETURN {}", row_shape(source));
    let top = query::query_fold(
        pool,
        &aql,
        json!({"@embeddings": source.collection}),
        SCAN_LIMITS,
        top_k(source, request)?,
        |top, row| top.insert(row),
        guard,
    )
    .await?;
    Ok(top.into_items())
}

fn top_k(source: &VectorSource, request: &RankRequest<'_>) -> Result<TopK, ArangoError> {
    TopK::new(
        request.query.to_vec(),
        request.model.to_string(),
        source.foreign_key,
        request.limit as usize,
    )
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
         dimension: emb.dimension, embedding: emb.embedding }}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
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
        let mut mock = Mock::new(replies).await;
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
        .await;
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

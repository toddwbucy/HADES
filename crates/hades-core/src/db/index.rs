//! ArangoDB index management.
//!
//! Provides listing, creation, and deletion of indexes — including the
//! `vector` index type used for server-side ANN search via
//! APPROX_NEAR_COSINE / APPROX_NEAR_L2 / APPROX_NEAR_INNER_PRODUCT.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, instrument};

use super::error::ArangoError;
use super::pool::ArangoPool;
use super::query;
use super::segment::{collection_segment, index_id_path};

/// Distance metric for a vector index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VectorMetric {
    Cosine,
    L2,
    InnerProduct,
}

impl VectorMetric {
    /// String value for ArangoDB index params.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::L2 => "l2",
            Self::InnerProduct => "innerProduct",
        }
    }
}

/// Summary of an ArangoDB index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexInfo {
    /// Full index ID (e.g. `"collection/12345"`).
    pub id: String,
    /// Server index name, used for forced lookup hints (#173).
    #[serde(default)]
    pub name: String,
    /// Index type (e.g. `"primary"`, `"hash"`, `"vector"`).
    #[serde(rename = "type")]
    pub index_type: String,
    /// Indexed field names.
    pub fields: Vec<String>,
    /// Additional params (metric, dimension, nLists for vector indexes).
    #[serde(default)]
    pub params: Option<Value>,
}

/// List all indexes on a collection.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn list_indexes(
    pool: &ArangoPool,
    collection: &str,
) -> Result<Vec<IndexInfo>, ArangoError> {
    let path = format!("index?collection={}", collection_segment(collection)?);
    let resp = pool.reader().get(&path).await?;

    let indexes = resp
        .get("indexes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            ArangoError::Request("index list response missing 'indexes' array".to_string())
        })?;

    let mut result = Vec::with_capacity(indexes.len());
    for idx in indexes {
        let info: IndexInfo = serde_json::from_value(idx.clone())?;
        result.push(info);
    }

    debug!(collection, count = result.len(), "listed indexes");
    Ok(result)
}

/// Create a vector index on a collection (ArangoDB 3.12+).
///
/// When `n_lists` is `None`, auto-calculates as `max(1, doc_count / 15)`
/// matching the Python HADES behavior.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn create_vector_index(
    pool: &ArangoPool,
    collection: &str,
    field: &str,
    dimension: u32,
    n_lists: Option<u32>,
    n_probe: u32,
    metric: VectorMetric,
) -> Result<IndexInfo, ArangoError> {
    // First, so a refused name reaches neither the server nor the AQL below.
    let path = format!("index?collection={}", collection_segment(collection)?);
    crate::embedding_profile::admission::require_legacy(pool, "legacy vector index creation")
        .await?;
    let n_lists = match n_lists {
        Some(n) => n,
        None => {
            // Auto-calculate from collection size
            let aql = format!("RETURN LENGTH({collection})");
            let result =
                query::query_single(pool, &aql, None, query::ExecutionTarget::Reader).await?;
            let doc_count = result.and_then(|v| v.as_u64()).unwrap_or(0);
            (doc_count / 15).max(1) as u32
        }
    };

    let body = serde_json::json!({
        "type": "vector",
        "fields": [field],
        "params": {
            "metric": metric.as_str(),
            "dimension": dimension,
            "nLists": n_lists,
            "defaultNProbe": n_probe,
        },
    });

    debug!(
        collection,
        field,
        dimension,
        n_lists,
        n_probe,
        metric = metric.as_str(),
        "creating vector index"
    );

    let resp = pool.writer().post(&path, &body).await?;
    let info: IndexInfo = serde_json::from_value(resp)?;

    debug!(id = %info.id, "vector index created");
    Ok(info)
}

/// Ensure a non-sparse equality index; ArangoDB reuses an equivalent index (#173).
pub async fn ensure_lookup_index(
    pool: &ArangoPool,
    collection: &str,
    field: &str,
) -> Result<(), ArangoError> {
    let path = format!("index?collection={}", collection_segment(collection)?);
    pool.writer()
        .post(
            &path,
            &serde_json::json!({
                "type": "persistent", "fields": [field], "unique": false, "sparse": false
            }),
        )
        .await?;
    Ok(())
}

/// A complete owner lookup must include every row and allow multiple children per owner.
pub(crate) fn is_owner_index(index: &Value, field: &str) -> bool {
    index["type"] == "persistent"
        && index["fields"] == serde_json::json!([field])
        && index["unique"] == false
        && index["sparse"] == false
        && index["name"]
            .as_str()
            .is_some_and(|name| !name.is_empty() && name.len() <= 128)
}

/// Read-only admission for a forced owner lookup; never create indexes during ingestion.
#[derive(Clone)]
pub(crate) struct OwnerIndex {
    pub id: String,
    pub name: String,
}

pub(crate) async fn require_owner_index(
    client: &super::ArangoClient,
    collection: &str,
    field: &str,
) -> Result<OwnerIndex, ArangoError> {
    let response = client
        .clone()
        .with_response_limit(64 * 1024)?
        .get(&format!(
            "index?collection={}",
            collection_segment(collection)?
        ))
        .await?;
    response["indexes"]
        .as_array()
        .and_then(|indexes| indexes.iter().find(|index| is_owner_index(index, field)))
        .and_then(|index| {
            let id = index["id"].as_str()?;
            let (owner, number) = id.split_once('/')?;
            (owner == collection && !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
                .then(|| OwnerIndex { id: id.into(), name: index["name"].as_str().unwrap().into() })
        })
        .ok_or_else(|| {
            ArangoError::Request(format!(
                "managed storage requires a non-unique, non-sparse persistent {field} index on {collection}; provision it before ingestion"
            ))
        })
}

/// Drop an index by its full ID (e.g. `"collection/12345"`).
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn drop_index(pool: &ArangoPool, index_id: &str) -> Result<(), ArangoError> {
    let path = index_id_path(index_id)?;
    pool.writer().delete(&path).await?;
    debug!(index_id, "index dropped");
    Ok(())
}

/// Find the first vector index on a collection and return its metric.
///
/// Returns `None` if no vector index exists.
pub async fn detect_vector_index(
    pool: &ArangoPool,
    collection: &str,
) -> Result<Option<VectorMetric>, ArangoError> {
    let indexes = list_indexes(pool, collection).await?;
    for idx in &indexes {
        if idx.index_type == "vector" {
            let metric = idx
                .params
                .as_ref()
                .and_then(|p| p.get("metric"))
                .and_then(|m| m.as_str())
                .unwrap_or("cosine");
            let vm = match metric {
                "l2" => VectorMetric::L2,
                "innerProduct" => VectorMetric::InnerProduct,
                _ => VectorMetric::Cosine,
            };
            return Ok(Some(vm));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::segment::harness::{assert_refused, assert_sent, unreachable_pool};

    /// s37: the collection is checked before any request, including the count
    /// that sizes a vector index.
    #[tokio::test]
    async fn index_calls_check_the_collection() {
        let (_dir, pool) = unreachable_pool();
        for c in ["..", "a/b", "a\nb", ""] {
            assert_refused(list_indexes(&pool, c).await);
            assert_refused(
                create_vector_index(&pool, c, "f", 1, None, 1, VectorMetric::Cosine).await,
            );
            assert_refused(ensure_lookup_index(&pool, c, "f").await);
            assert_refused(require_owner_index(pool.writer(), c, "f").await.map(|_| ()));
        }
        assert_sent(list_indexes(&pool, "ok").await);
        assert_sent(ensure_lookup_index(&pool, "ok", "f").await);
        assert_sent(
            require_owner_index(pool.writer(), "ok", "f")
                .await
                .map(|_| ()),
        );
    }

    #[tokio::test]
    async fn drop_index_checks_both_halves_of_the_id() {
        let (_dir, pool) = unreachable_pool();
        for id in ["../1", "c/..", "c/1/2", "1", ""] {
            assert_refused(drop_index(&pool, id).await);
        }
        assert_sent(drop_index(&pool, "c/1").await);
    }
}

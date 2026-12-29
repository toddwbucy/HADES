//! ArangoDB index management.
//!
//! Provides listing, creation, and deletion of indexes — including the
//! `vector` index type used for server-side ANN search via
//! APPROX_NEAR_COSINE / APPROX_NEAR_L2 / APPROX_NEAR_INNER_PRODUCT.

use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use tracing::{debug, instrument};

use super::error::ArangoError;
use super::pool::ArangoPool;
use super::segment::{collection_segment, index_id_path};
use super::transport::ArangoClient;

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
    #[serde(deserialize_with = "field_names")]
    pub fields: Vec<String>,
    /// Additional params (metric, dimension, nLists for vector indexes).
    #[serde(default)]
    pub params: Option<Value>,
    /// State of a vector index's training, where the server reports one (s32).
    #[serde(default, rename = "trainingState")]
    pub training_state: Option<String>,
    /// The server's reason when a vector index is not usable.
    #[serde(default, rename = "errorMessage")]
    pub error_message: Option<String>,
    /// Set on a create response: false when a matching index already existed.
    #[serde(default, rename = "isNewlyCreated")]
    pub is_newly_created: Option<bool>,
}

/// Field names from an index listing.
///
/// Most kinds list a field as its name. An `inverted` index lists an object
/// that holds the name beside the field's options. One such index must not make
/// the whole list unreadable, because every search reads it (s32).
fn field_names<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Field {
        Name(String),
        Options { name: String },
    }
    let fields = Vec::<Field>::deserialize(deserializer)?;
    Ok(fields
        .into_iter()
        .map(|(Field::Name(name) | Field::Options { name })| name)
        .collect())
}

/// List all indexes on a collection.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn list_indexes(
    pool: &ArangoPool,
    collection: &str,
) -> Result<Vec<IndexInfo>, ArangoError> {
    list_indexes_via(pool.reader(), collection).await
}

/// [`list_indexes`] on a route the caller names.
///
/// Search passes the writer (s32). Every other request it makes takes that
/// route, so a proxy-only deployment can lose its read-only proxy and still
/// search. The list must not be the one request that ends that.
pub(crate) async fn list_indexes_via(
    client: &ArangoClient,
    collection: &str,
) -> Result<Vec<IndexInfo>, ArangoError> {
    let path = format!("index?collection={}", collection_segment(collection)?);
    read_indexes(client, &path).await
}

/// [`list_indexes`], with the indexes the server is still building.
///
/// Some releases leave a build in flight out of the plain list, so there a
/// build that outlived its create call would look like no index at all and be
/// started a second time. Release 3.12.11 hides nothing: it lists a vector
/// index from the start, with its training state. This list holds the index on
/// both, and `vector_index` tells a build from a finished index on both (s32).
pub async fn list_indexes_with_building(
    pool: &ArangoPool,
    collection: &str,
) -> Result<Vec<IndexInfo>, ArangoError> {
    let segment = collection_segment(collection)?;
    let path = format!("index?collection={segment}&withHidden=true");
    read_indexes(pool.reader(), &path).await
}

async fn read_indexes(client: &ArangoClient, path: &str) -> Result<Vec<IndexInfo>, ArangoError> {
    let resp = client.get(path).await?;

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

    debug!(path, count = result.len(), "listed indexes");
    Ok(result)
}

/// What to build a vector index from (s32).
#[derive(Debug, Clone, Copy)]
pub struct VectorIndexSpec<'a> {
    /// `None` leaves the name to the server.
    pub name: Option<&'a str>,
    pub field: &'a str,
    pub dimension: u32,
    pub n_lists: u32,
    pub default_n_probe: u32,
    pub metric: VectorMetric,
    /// Keep the collection writable while the index builds.
    pub in_background: bool,
    /// Longest wait for the create call. `None` keeps the client's own.
    pub request_timeout: Option<Duration>,
}

/// Create a vector index on a collection (ArangoDB 3.12+).
///
/// The caller decides every number. The rules HADES builds by are in
/// [`super::vector_index`].
#[instrument(skip(pool, spec), fields(db = %pool.database()))]
pub async fn create_vector_index(
    pool: &ArangoPool,
    collection: &str,
    spec: &VectorIndexSpec<'_>,
) -> Result<IndexInfo, ArangoError> {
    // First, so a refused name is answered before the admission check sends
    // anything (s37).
    let path = format!("index?collection={}", collection_segment(collection)?);
    crate::embedding_profile::admission::require_legacy(pool, "legacy vector index creation")
        .await?;

    let mut body = serde_json::json!({
        "type": "vector",
        "fields": [spec.field],
        "inBackground": spec.in_background,
        "params": {
            "metric": spec.metric.as_str(),
            "dimension": spec.dimension,
            "nLists": spec.n_lists,
            "defaultNProbe": spec.default_n_probe,
        },
    });
    if let Some(name) = spec.name {
        body["name"] = Value::from(name);
    }

    debug!(collection, ?spec, "creating vector index");

    let resp = match spec.request_timeout {
        Some(timeout) => {
            let client = pool.writer().clone().with_request_timeout(timeout);
            client.post(&path, &body).await?
        }
        None => pool.writer().post(&path, &body).await?,
    };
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

    const SPEC: VectorIndexSpec<'_> = VectorIndexSpec {
        name: None,
        field: "f",
        dimension: 1,
        n_lists: 1,
        default_n_probe: 1,
        metric: VectorMetric::Cosine,
        in_background: true,
        request_timeout: None,
    };

    /// s37: the collection is checked before any request, including the ones
    /// that ask whether the database is managed.
    #[tokio::test]
    async fn index_calls_check_the_collection() {
        let (_dir, pool) = unreachable_pool();
        for c in ["..", "a/b", "a\nb", ""] {
            assert_refused(list_indexes(&pool, c).await);
            assert_refused(create_vector_index(&pool, c, &SPEC).await);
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

    /// The same for the calls the vector index search added (s32).
    #[tokio::test]
    async fn vector_index_calls_check_the_collection() {
        let (_dir, pool) = unreachable_pool();
        for c in ["../../_api/version", "..", "a/b", "a\nb", ""] {
            assert_refused(list_indexes_via(pool.writer(), c).await);
            assert_refused(list_indexes_with_building(&pool, c).await);
        }
        assert_sent(list_indexes_via(pool.writer(), "ok").await);
        assert_sent(list_indexes_with_building(&pool, "ok").await);
        assert_sent(create_vector_index(&pool, "ok", &SPEC).await);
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

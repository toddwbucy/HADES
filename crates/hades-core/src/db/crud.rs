//! Core ArangoDB document and collection CRUD operations.
//!
//! All methods operate through [`ArangoPool`], routing reads to the
//! reader client and writes to the writer client.

use serde_json::Value;
use tracing::{debug, instrument, warn};

use super::error::ArangoError;
use super::pool::ArangoPool;
use super::segment::{collection_segment, document_path};
use super::transport::ArangoClient;

// ---------------------------------------------------------------------------
// Document operations
// ---------------------------------------------------------------------------

/// Get a single document by collection and key.
///
/// Returns the full document as JSON, or `ArangoError` with
/// `kind() == NotFound` if the document doesn't exist.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn get_document(
    pool: &ArangoPool,
    collection: &str,
    key: &str,
) -> Result<Value, ArangoError> {
    let path = document_path(collection, key)?;
    pool.reader().get(&path).await
}

/// Insert a single document (or array of documents) into a collection.
///
/// Uses `POST /_api/document/{collection}`.  For a single object the
/// response contains `_key`, `_id`, and `_rev`.  For an array the
/// response is an array of such objects.
#[instrument(skip(pool, data), fields(db = %pool.database()))]
pub async fn insert_document(
    pool: &ArangoPool,
    collection: &str,
    data: &Value,
) -> Result<Value, ArangoError> {
    let path = format!("document/{}", collection_segment(collection)?);
    pool.writer().post(&path, data).await
}

/// Delete a single document by collection and key.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn delete_document(
    pool: &ArangoPool,
    collection: &str,
    key: &str,
) -> Result<Value, ArangoError> {
    let path = document_path(collection, key)?;
    pool.writer().delete(&path).await
}

/// Update (merge-patch) a document's fields.
///
/// Uses PATCH — only the provided fields are updated, the rest are
/// preserved.  Use [`replace_document`] for a full replacement.
#[instrument(skip(pool, data), fields(db = %pool.database()))]
pub async fn update_document(
    pool: &ArangoPool,
    collection: &str,
    key: &str,
    data: &Value,
) -> Result<Value, ArangoError> {
    let path = document_path(collection, key)?;
    pool.writer().patch(&path, data).await
}

/// Replace a document entirely.
///
/// Uses PUT — the entire document body is replaced.
#[instrument(skip(pool, data), fields(db = %pool.database()))]
pub async fn replace_document(
    pool: &ArangoPool,
    collection: &str,
    key: &str,
    data: &Value,
) -> Result<Value, ArangoError> {
    let path = document_path(collection, key)?;
    pool.writer().put(&path, data).await
}

// ---------------------------------------------------------------------------
// Bulk import (NDJSON)
// ---------------------------------------------------------------------------

/// Import result from a single batch.
#[derive(Debug, Clone)]
pub struct ImportResult {
    /// Number of documents created.
    pub created: u64,
    /// Number of errors (if any).
    pub errors: u64,
    /// Number of empty lines ignored.
    pub empty: u64,
    /// Number of documents updated (when overwrite is true).
    pub updated: u64,
}

impl ImportResult {
    fn from_response(resp: &Value) -> Self {
        Self {
            created: resp["created"].as_u64().unwrap_or(0),
            errors: resp["errors"].as_u64().unwrap_or(0),
            empty: resp["empty"].as_u64().unwrap_or(0),
            updated: resp["updated"].as_u64().unwrap_or(0),
        }
    }

    fn empty() -> Self {
        Self {
            created: 0,
            errors: 0,
            empty: 0,
            updated: 0,
        }
    }
}

/// Import documents in NDJSON format (atomic batch).
///
/// Uses `POST /_api/import?collection={col}&type=documents&complete=true`.
/// The `complete=true` flag makes the import atomic — all documents are
/// inserted or none are.
///
/// `overwrite` controls whether existing documents (by `_key`) are
/// replaced. When `true`, each document with an existing `_key` is replaced
/// in place (`onDuplicate=replace`); other documents in the collection are
/// untouched. When `false`, duplicate keys cause the import to fail.
///
/// **Do not** use ArangoDB's `overwrite=true` query parameter — that
/// truncates the entire collection before inserting, which is rarely
/// what callers want.
#[instrument(skip(pool, docs), fields(db = %pool.database(), count = docs.len()))]
pub async fn insert_documents(
    pool: &ArangoPool,
    collection: &str,
    docs: &[Value],
    overwrite: bool,
) -> Result<ImportResult, ArangoError> {
    if docs.is_empty() {
        return Ok(ImportResult::empty());
    }

    // Per-document upsert when overwrite=true; default duplicate-rejection
    // (`error`) otherwise. Never set ArangoDB's `overwrite=true` query
    // parameter — that's the destructive collection-truncate semantic.
    let segment = collection_segment(collection)?;
    let path = if overwrite {
        format!("import?collection={segment}&type=documents&complete=true&onDuplicate=replace")
    } else {
        format!("import?collection={segment}&type=documents&complete=true")
    };

    // Build NDJSON body: one JSON object per line, no trailing newline
    let mut ndjson = String::new();
    for (i, doc) in docs.iter().enumerate() {
        if i > 0 {
            ndjson.push('\n');
        }
        // serde_json::to_string produces single-line JSON
        ndjson.push_str(&serde_json::to_string(doc)?);
    }

    debug!(
        collection,
        doc_count = docs.len(),
        overwrite,
        "importing documents"
    );

    let resp = pool
        .writer()
        .post_raw(&path, &ndjson, "application/x-ndjson")
        .await?;

    let result = ImportResult::from_response(&resp);
    debug!(
        created = result.created,
        errors = result.errors,
        updated = result.updated,
        "import complete"
    );
    Ok(result)
}

/// Upsert documents using `onDuplicate=replace`.
///
/// Unlike [`insert_documents`] (which uses `overwrite`), this preserves
/// existing documents whose `_key` is not in the batch. Essential for
/// shared edge collections that receive edges from multiple materialization
/// definitions (where each pass should leave prior passes' edges intact).
///
/// Uses `complete=false` so partial success is allowed — matching the
/// Python materializer behaviour.
#[instrument(skip(pool, docs), fields(db = %pool.database(), count = docs.len()))]
pub async fn upsert_documents(
    pool: &ArangoPool,
    collection: &str,
    docs: &[Value],
) -> Result<ImportResult, ArangoError> {
    if docs.is_empty() {
        return Ok(ImportResult::empty());
    }

    let segment = collection_segment(collection)?;
    let path =
        format!("import?collection={segment}&type=documents&complete=false&onDuplicate=replace");

    let mut ndjson = String::new();
    for (i, doc) in docs.iter().enumerate() {
        if i > 0 {
            ndjson.push('\n');
        }
        ndjson.push_str(&serde_json::to_string(doc)?);
    }

    debug!(collection, doc_count = docs.len(), "upserting documents");

    let resp = pool
        .writer()
        .post_raw(&path, &ndjson, "application/x-ndjson")
        .await?;

    let result = ImportResult::from_response(&resp);
    if result.errors > 0 {
        warn!(
            collection,
            created = result.created,
            updated = result.updated,
            errors = result.errors,
            "upsert partial failure — some documents were not written"
        );
    } else {
        debug!(
            collection,
            created = result.created,
            updated = result.updated,
            "upsert complete"
        );
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Collection operations
// ---------------------------------------------------------------------------

/// Collection info returned by [`list_collections`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct CollectionInfo {
    pub name: String,
    /// 2 = document, 3 = edge
    pub collection_type: u32,
}

impl CollectionInfo {
    /// ArangoDB type code for document collections.
    pub const DOCUMENT_TYPE: u32 = 2;
}

/// List collections in the database, optionally filtering system collections.
///
/// System collections have names starting with `_`.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn list_collections(
    pool: &ArangoPool,
    exclude_system: bool,
) -> Result<Vec<CollectionInfo>, ArangoError> {
    let resp = pool.reader().get("collection").await?;
    let arr = resp["result"].as_array().ok_or_else(|| {
        ArangoError::Request("list collections: missing or non-array 'result' field".to_string())
    })?;

    let mut collections = Vec::with_capacity(arr.len());
    for c in arr {
        let name = c["name"].as_str().ok_or_else(|| {
            ArangoError::Request("list collections: entry missing 'name' string".to_string())
        })?;
        if exclude_system && name.starts_with('_') {
            continue;
        }
        let collection_type = c["type"].as_u64().ok_or_else(|| {
            ArangoError::Request(format!(
                "list collections: entry '{name}' missing 'type' integer"
            ))
        })? as u32;
        collections.push(CollectionInfo {
            name: name.to_string(),
            collection_type,
        });
    }
    Ok(collections)
}

/// Get the document count for a collection.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn count_collection(pool: &ArangoPool, collection: &str) -> Result<u64, ArangoError> {
    count_collection_via(pool.reader(), collection).await
}

/// [`count_collection`] on a route the caller names, for a command that keeps
/// every request on the route search uses (s32, see `index::list_indexes_via`).
pub(crate) async fn count_collection_via(
    client: &ArangoClient,
    collection: &str,
) -> Result<u64, ArangoError> {
    let path = format!("collection/{}/count", collection_segment(collection)?);
    let resp = client.get(&path).await?;
    resp["count"].as_u64().ok_or_else(|| {
        ArangoError::Request(format!(
            "count_collection: missing or non-numeric 'count' in response for '{collection}'"
        ))
    })
}

/// Create a new collection.
///
/// `collection_type`: 2 = document (default), 3 = edge.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn create_collection(
    pool: &ArangoPool,
    name: &str,
    collection_type: Option<u32>,
) -> Result<Value, ArangoError> {
    let mut body = serde_json::json!({ "name": name });
    if let Some(ct) = collection_type {
        body["type"] = Value::from(ct);
    }
    pool.writer().post("collection", &body).await
}

/// Drop a collection.
///
/// Returns `Ok` even if the collection doesn't exist when
/// `ignore_missing` is true.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn drop_collection(
    pool: &ArangoPool,
    name: &str,
    ignore_missing: bool,
) -> Result<Value, ArangoError> {
    let path = format!("collection/{}", collection_segment(name)?);
    match pool.writer().delete(&path).await {
        Ok(resp) => Ok(resp),
        Err(e) if ignore_missing && e.is_not_found() => {
            debug!(collection = name, "collection not found, ignoring");
            Ok(serde_json::json!({"dropped": false, "name": name}))
        }
        Err(e) => Err(e),
    }
}

/// Truncate a collection — remove all documents while keeping the collection
/// and its indexes in place.
///
/// Returns `Ok` even if the collection doesn't exist when `ignore_missing`
/// is true.
#[instrument(skip(pool), fields(db = %pool.database()))]
pub async fn truncate_collection(
    pool: &ArangoPool,
    name: &str,
    ignore_missing: bool,
) -> Result<Value, ArangoError> {
    let path = format!("collection/{}/truncate", collection_segment(name)?);
    match pool.writer().put(&path, &serde_json::json!({})).await {
        Ok(resp) => Ok(resp),
        Err(e) if ignore_missing && e.is_not_found() => {
            debug!(collection = name, "collection not found, ignoring");
            Ok(serde_json::json!({"truncated": false, "name": name}))
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::segment::harness::{assert_refused, assert_sent, unreachable_pool};
    use serde_json::json;

    /// s37: every function here that takes a collection refuses one that would
    /// leave the path, before a request is sent. `ok` is the control.
    macro_rules! refuses_bad_collection {
        ($($test:ident: |$pool:ident, $collection:ident| $call:expr;)*) => {$(
            #[tokio::test]
            async fn $test() {
                let (_dir, $pool) = unreachable_pool();
                for $collection in ["../../_api/version", "..", "a\nb", ""] {
                    assert_refused($call.await);
                }
                let $collection = "ok";
                assert_sent($call.await);
            }
        )*};
    }

    refuses_bad_collection! {
        get_document_checks_the_collection: |pool, c| get_document(&pool, c, "k");
        insert_document_checks_the_collection: |pool, c| insert_document(&pool, c, &json!({}));
        delete_document_checks_the_collection: |pool, c| delete_document(&pool, c, "k");
        update_document_checks_the_collection: |pool, c| update_document(&pool, c, "k", &json!({}));
        replace_document_checks_the_collection: |pool, c| replace_document(&pool, c, "k", &json!({}));
        insert_documents_checks_the_collection: |pool, c| insert_documents(&pool, c, &[json!({})], false);
        insert_documents_overwrite_checks_the_collection: |pool, c| insert_documents(&pool, c, &[json!({})], true);
        upsert_documents_checks_the_collection: |pool, c| upsert_documents(&pool, c, &[json!({})]);
        count_collection_checks_the_collection: |pool, c| count_collection(&pool, c);
        count_collection_via_checks_the_collection: |pool, c| count_collection_via(pool.writer(), c);
        drop_collection_checks_the_collection: |pool, c| drop_collection(&pool, c, true);
        truncate_collection_checks_the_collection: |pool, c| truncate_collection(&pool, c, true);
    }

    #[tokio::test]
    async fn every_document_call_checks_the_key() {
        let (_dir, pool) = unreachable_pool();
        for key in ["../../x", "..", "a?keepNull=false", "a#b", "a b", ""] {
            assert_refused(get_document(&pool, "c", key).await);
            assert_refused(delete_document(&pool, "c", key).await);
            assert_refused(update_document(&pool, "c", key, &json!({})).await);
            assert_refused(replace_document(&pool, "c", key, &json!({})).await);
        }
    }
}

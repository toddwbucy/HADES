//! The shapes the page draws from.
//!
//! `calls.rs` builds them from the endpoint's replies. The page holds the graph
//! and adds to it, so nothing here is a whole graph (g9 step 2).

use serde::Serialize;

/// A vertex. `attrs` carries every non-internal document field verbatim, so the
/// inspection panel and attribute-driven styling have the full record.
#[derive(Debug, Serialize)]
pub struct Node {
    /// ArangoDB `_id` ("collection/key") — the stable graph key.
    pub id: String,
    pub collection: String,
    /// Human-friendly label derived from a conventional field (see `label_for`).
    pub label: String,
    /// Always 0 here: the page counts the edges it holds.
    pub degree: u32,
    pub attrs: serde_json::Map<String, serde_json::Value>,
}

/// An edge. `source`/`target` are ArangoDB `_from`/`_to` (`_id` refs), named to
/// match what graphology/sigma expect on import.
#[derive(Debug, Serialize)]
pub struct Edge {
    pub id: String,
    pub source: String,
    pub target: String,
    /// The edge collection name — in HADES the collection name *is* the relation
    /// type (ontology decision D6), so this is the primary edge-styling key.
    pub collection: String,
    pub attrs: serde_json::Map<String, serde_json::Value>,
}

/// One chunk of a file's source text, ordered by `chunk_index`.
#[derive(Debug, Serialize)]
pub struct ChunkText {
    pub chunk_index: u32,
    pub text: String,
}

/// A node's neighborhood, for the page to merge into the graph it holds. The page
/// leaves out what it has already and counts the degrees again.
#[derive(Debug, Serialize)]
pub struct GraphDelta {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

/// Internal ArangoDB fields we strip from `attrs` (kept only where they carry
/// graph meaning, e.g. `_id`/`_from`/`_to` are promoted to typed fields above).
pub const INTERNAL_FIELDS: &[&str] = &["_id", "_key", "_rev", "_from", "_to"];

/// Derive a display label from a document, trying conventional name-bearing
/// fields before falling back to the key. Domain-agnostic: it prefers whatever
/// human-readable field the document happens to carry.
pub fn label_for(doc: &serde_json::Map<String, serde_json::Value>, key: &str) -> String {
    for field in ["name", "qualified_name", "title", "path", "label"] {
        if let Some(serde_json::Value::String(s)) = doc.get(field)
            && !s.is_empty()
        {
            return s.clone();
        }
    }
    key.to_string()
}

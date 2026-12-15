//! The `docling-blocks-v1` reading view, ported from the Python backend's
//! `reading_document`. Safe structured data, never source HTML, and no
//! invented page or image content.

use std::collections::HashSet;

use serde_json::{Value, json};

use crate::mapping::{MAX_TREE_DEPTH, MapError, caption_text, resolve, table_grid, table_markdown};

pub use crate::mapping::MAX_READING_BYTES;

const W_DERIVED: &str = "This is a derived reading view. Compare tables, equations, and images with the unchanged original.";
const W_FIGURES: &str =
    "Some figures may be represented by their caption only. Open the original to inspect them.";
const W_EQUATION: &str = "At least one equation has no extracted text. Inspect the original.";

struct Walk<'a> {
    doc: &'a Value,
    blocks: Vec<Value>,
    warnings: Vec<&'static str>,
    /// Refs from the root to the node being visited. A node met again on
    /// its own path is a cycle, named as one.
    path: Vec<String>,
    /// Every node visited so far. docling's tree gives each node one parent,
    /// so a node reached a second time, through any parent, is malformed and
    /// refused (security fix F2). The ancestor path alone let a node shared
    /// by two parents be walked once per path, and stacked diamonds made that
    /// exponential. This supersedes R11(5), which emitted such a node twice.
    visited: HashSet<String>,
    /// Serialized bytes of the blocks so far, plus the separating commas.
    /// Checked as each block is added, so an oversized view stops the walk
    /// rather than being built whole and measured at the end.
    bytes: usize,
}

impl Walk<'_> {
    fn warn(&mut self, w: &'static str) {
        if !self.warnings.contains(&w) {
            self.warnings.push(w);
        }
    }

    fn visit_children(&mut self, node: &Value, level: usize) -> Result<(), MapError> {
        let Some(children) = node.get("children").and_then(Value::as_array) else {
            return Ok(());
        };
        if level > MAX_TREE_DEPTH {
            return Err(MapError::Schema(format!(
                "document nests deeper than {MAX_TREE_DEPTH} levels"
            )));
        }
        for child in children {
            let item = resolve(self.doc, child)?;
            let self_ref = item
                .get("self_ref")
                .and_then(Value::as_str)
                .ok_or_else(|| MapError::Schema(format!("node {child} has no self_ref")))?
                .to_string();
            if self.path.contains(&self_ref) {
                return Err(MapError::Schema(format!("reference cycle at {self_ref}")));
            }
            if !self.visited.insert(self_ref.clone()) {
                return Err(MapError::Schema(format!(
                    "node {self_ref} is referenced more than once"
                )));
            }
            self.path.push(self_ref.clone());
            if self_ref.starts_with("#/groups/") {
                self.visit_children(item, level + 1)?;
            } else {
                self.emit(item, &self_ref, level)?;
                // Pictures' children are walked, as `traverse_pictures` does.
                self.visit_children(item, level + 1)?;
            }
            self.path.pop();
        }
        Ok(())
    }

    fn emit(&mut self, item: &Value, self_ref: &str, level: usize) -> Result<(), MapError> {
        let kind = item
            .get("label")
            .and_then(Value::as_str)
            .ok_or_else(|| MapError::Schema(format!("node {self_ref} has no label")))?;
        let text = item.get("text").and_then(Value::as_str).unwrap_or("");
        let mut locations = Vec::new();
        if let Some(prov) = item.get("prov").and_then(Value::as_array) {
            for loc in prov {
                locations.push(json!({
                    "page": loc.get("page_no").cloned().unwrap_or(Value::Null),
                    "box": loc.get("bbox").cloned().unwrap_or(Value::Null),
                }));
            }
        }
        let mut block = json!({
            "id": self_ref, "kind": kind, "level": level, "text": text, "locations": locations,
        });
        if self_ref.starts_with("#/tables/") {
            block["caption"] = json!(caption_text(self.doc, item)?);
            block["text"] = json!(table_markdown(item)?);
            block["rows"] = json!(table_grid(item)?);
        }
        if self_ref.starts_with("#/pictures/") {
            let caption = caption_text(self.doc, item)?;
            block["text"] = json!(caption);
            block["caption"] = json!(caption);
            // Images are not rendered; keep the caption rather than a false reconstruction.
            block["image_available"] = json!(false);
            self.warn(W_FIGURES);
        }
        if kind == "formula" && block["text"] == "" {
            self.warn(W_EQUATION);
        }
        self.push(block)
    }

    /// Add one block, holding the byte cap as blocks accumulate.
    fn push(&mut self, block: Value) -> Result<(), MapError> {
        let len = serde_json::to_vec(&block)
            .map_err(|e| MapError::Schema(e.to_string()))?
            .len();
        self.bytes = self.bytes.saturating_add(len + 1);
        if self.bytes > MAX_READING_BYTES {
            return Err(MapError::ReadingTooLarge(self.bytes));
        }
        self.blocks.push(block);
        Ok(())
    }

    /// The serialized document, held to the cap once more as a whole.
    fn finish(self, page_count: usize) -> Result<String, MapError> {
        let out = serde_json::to_string(&json!({
            "format": "docling-blocks-v1",
            "blocks": self.blocks,
            "warnings": self.warnings,
            "page_count": page_count,
        }))
        .map_err(|e| MapError::Schema(e.to_string()))?;
        if out.len() > MAX_READING_BYTES {
            return Err(MapError::ReadingTooLarge(out.len()));
        }
        Ok(out)
    }
}

fn walk(doc: &Value) -> Walk<'_> {
    Walk {
        doc,
        blocks: Vec::new(),
        warnings: vec![W_DERIVED],
        path: vec!["#/body".to_string()],
        visited: HashSet::new(),
        bytes: 0,
    }
}

/// Build the serialized `docling-blocks-v1` document.
pub fn reading_document(doc: &Value) -> Result<String, MapError> {
    let body = doc
        .get("body")
        .ok_or_else(|| MapError::Schema("document has no body".into()))?;
    let mut walk = walk(doc);
    walk.visit_children(body, 1)?;
    walk.finish(crate::mapping::page_count(doc))
}

/// The reading view of a file read as text rather than converted: one code
/// block in `language` holding `text`, in the same schema and under the same
/// cap. `.json` takes this path (R26): it is read as text so docling.rs never
/// parses it (security fix F1, R23), and the reading desk still needs a
/// surface for it. The block's id is the one docling would give the first
/// text item, and its `kind` is docling's code label.
pub fn code_document(text: &str, language: &str) -> Result<String, MapError> {
    // Refused before serializing: the passthrough path holds no worker lease,
    // and escaping control bytes would grow a 16 MiB text about sixfold first.
    // `push` and `finish` still check, since escaping can carry a smaller text
    // over the cap.
    if text.len() > MAX_READING_BYTES {
        return Err(MapError::ReadingTooLarge(text.len()));
    }
    let mut walk = walk(&Value::Null);
    walk.push(json!({
        "id": "#/texts/0",
        "kind": "code",
        "level": 1,
        "text": text,
        "language": language,
        "locations": [],
    }))?;
    walk.finish(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R26: a `.json` read as text gets a reading view of its own: one code
    /// block, language json, holding the text, in the same schema.
    #[test]
    fn code_document_is_one_json_code_block() {
        let text = "{\"a\": [1, 2]}\n";
        let v: Value = serde_json::from_str(&code_document(text, "json").unwrap()).unwrap();
        assert_eq!(v["format"], "docling-blocks-v1");
        assert_eq!(v["page_count"], 0);
        assert_eq!(v["warnings"], json!([W_DERIVED]));
        let blocks = v["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["id"], "#/texts/0");
        assert_eq!(blocks[0]["kind"], "code");
        assert_eq!(blocks[0]["language"], "json");
        assert_eq!(blocks[0]["level"], 1);
        assert_eq!(blocks[0]["text"], text);
        assert_eq!(blocks[0]["locations"], json!([]));
    }

    /// A text at the cap fits on its own but not once serialized into the
    /// block: the block and document checks refuse it.
    #[test]
    fn code_document_over_the_cap_is_too_large() {
        let text = "x".repeat(MAX_READING_BYTES);
        assert!(matches!(
            code_document(&text, "json"),
            Err(MapError::ReadingTooLarge(n)) if n > MAX_READING_BYTES
        ));
    }

    /// A text over the cap is refused before it is serialized: the size
    /// reported is the text's own, not that of an escaped block. Escaping
    /// control bytes would grow it about sixfold first.
    #[test]
    fn code_document_refuses_an_over_cap_text_before_serializing() {
        let text = "\u{1}".repeat(MAX_READING_BYTES + 1);
        assert!(matches!(
            code_document(&text, "json"),
            Err(MapError::ReadingTooLarge(n)) if n == text.len()
        ));
    }

    /// hades-core exposes no typed parser for the reading view; its
    /// `reading/mod.rs` accepts a document when `format` is
    /// "docling-blocks-v1" and `blocks` is an array, and its anchors and
    /// tests read each block's `id`, `kind` and `text`. Check exactly that.
    #[test]
    fn output_satisfies_the_hades_core_consumer() {
        let doc: Value =
            serde_json::from_str(include_str!("../tests/fixtures/doc-small.json")).unwrap();
        let v: Value = serde_json::from_str(&reading_document(&doc).unwrap()).unwrap();
        assert!(v["format"] == "docling-blocks-v1" && v["blocks"].is_array());
        assert!(v["warnings"].is_array());
        for b in v["blocks"].as_array().unwrap() {
            assert!(b["id"].is_string() && b["kind"].is_string() && b["text"].is_string());
        }
    }
}

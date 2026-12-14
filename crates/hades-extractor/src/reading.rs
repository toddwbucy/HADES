//! The `docling-blocks-v1` reading view, ported from the Python backend's
//! `reading_document`. Safe structured data, never source HTML, and no
//! invented page or image content.

use serde_json::{Value, json};
use std::collections::HashSet;

use crate::mapping::{MapError, caption_text, resolve, table_grid, table_markdown};

pub use crate::mapping::MAX_READING_BYTES;

const W_DERIVED: &str = "This is a derived reading view. Compare tables, equations, and images with the unchanged original.";
const W_FIGURES: &str =
    "Some figures may be represented by their caption only. Open the original to inspect them.";
const W_EQUATION: &str = "At least one equation has no extracted text. Inspect the original.";

struct Walk<'a> {
    doc: &'a Value,
    blocks: Vec<Value>,
    warnings: Vec<&'static str>,
    seen: HashSet<String>,
}

impl Walk<'_> {
    fn warn(&mut self, w: &'static str) {
        if !self.warnings.contains(&w) {
            self.warnings.push(w);
        }
    }

    fn visit_children(&mut self, node: &Value, level: u32) {
        let Some(children) = node.get("children").and_then(Value::as_array) else {
            return;
        };
        for child in children {
            let Some(item) = resolve(self.doc, child) else {
                continue;
            };
            let Some(self_ref) = item.get("self_ref").and_then(Value::as_str) else {
                continue;
            };
            // A malformed document could cycle; each node is emitted once.
            if !self.seen.insert(self_ref.to_string()) {
                continue;
            }
            let is_group = self_ref.starts_with("#/groups/");
            if is_group {
                self.visit_children(item, level + 1);
                continue;
            }
            self.emit(item, self_ref, level);
            // Pictures' children are walked, as `traverse_pictures` does.
            self.visit_children(item, level + 1);
        }
    }

    fn emit(&mut self, item: &Value, self_ref: &str, level: u32) {
        let kind = item.get("label").and_then(Value::as_str).unwrap_or("group");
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
            block["caption"] = json!(caption_text(self.doc, item));
            block["text"] = json!(table_markdown(item));
            block["rows"] = json!(table_grid(item));
        }
        if self_ref.starts_with("#/pictures/") {
            let caption = caption_text(self.doc, item);
            block["text"] = json!(caption);
            block["caption"] = json!(caption);
            // Images are not rendered; keep the caption rather than a false reconstruction.
            block["image_available"] = json!(false);
            self.warn(W_FIGURES);
        }
        if kind == "formula" && block["text"] == "" {
            self.warn(W_EQUATION);
        }
        self.blocks.push(block);
    }
}

/// Build the serialized `docling-blocks-v1` document.
pub fn reading_document(doc: &Value) -> Result<String, MapError> {
    let body = doc
        .get("body")
        .ok_or_else(|| MapError::Schema("document has no body".into()))?;
    let mut walk = Walk {
        doc,
        blocks: Vec::new(),
        warnings: vec![W_DERIVED],
        seen: HashSet::new(),
    };
    walk.visit_children(body, 1);
    let page_count = crate::mapping::page_count(doc);
    let out = serde_json::to_string(&json!({
        "format": "docling-blocks-v1",
        "blocks": walk.blocks,
        "warnings": walk.warnings,
        "page_count": page_count,
    }))
    .map_err(|e| MapError::Schema(e.to_string()))?;
    if out.len() > MAX_READING_BYTES {
        return Err(MapError::ReadingTooLarge(out.len()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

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

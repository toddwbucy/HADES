//! Map a docling.rs `DoclingDocument` JSON value (from `export_to_json_value`)
//! onto the extraction response's tables, equations and images.
//!
//! `full_text` is not produced here; the converter exports it as markdown
//! with `traverse_pictures = true`.

use hades_proto::extraction::{Equation, ImageRef, Table};
use serde_json::Value;

/// hades-core refuses a larger reading view (`reading/mod.rs`), so fail here
/// where the cause can be named rather than let the source be marked failed.
pub const MAX_READING_BYTES: usize = 4 * 1024 * 1024;

#[derive(thiserror::Error, Debug)]
pub enum MapError {
    #[error("unexpected document shape: {0}")]
    Schema(String),
    #[error("reading view is {0} bytes, over the {MAX_READING_BYTES} byte limit")]
    ReadingTooLarge(usize),
}

#[derive(Debug, Clone, Copy)]
pub struct MapOptions {
    pub extract_tables: bool,
    pub extract_equations: bool,
    pub extract_images: bool,
    pub include_reading_document: bool,
    pub formula_enrichment: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Mapped {
    pub tables: Vec<Table>,
    pub equations: Vec<Equation>,
    pub images: Vec<ImageRef>,
    pub num_pages: usize,
    pub reading_document_json: String,
}

/// Resolve a `{"$ref": "#/texts/3"}` (or `{"cref": ...}`) pointer into the
/// document's top-level arrays. `#/body` resolves to the body node.
pub(crate) fn resolve<'a>(doc: &'a Value, reference: &Value) -> Option<&'a Value> {
    let path = reference
        .get("$ref")
        .or_else(|| reference.get("cref"))
        .and_then(Value::as_str)?;
    let rest = path.strip_prefix("#/")?;
    let (collection, index) = rest.split_once('/')?;
    doc.get(collection)?
        .as_array()?
        .get(index.parse::<usize>().ok()?)
}

/// The `text` of each caption ref, joined by one space.
pub(crate) fn caption_text(doc: &Value, item: &Value) -> String {
    let Some(captions) = item.get("captions").and_then(Value::as_array) else {
        return String::new();
    };
    captions
        .iter()
        .filter_map(|c| resolve(doc, c))
        .filter_map(|t| t.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn page_count(doc: &Value) -> usize {
    doc.get("pages")
        .and_then(Value::as_object)
        .map_or(0, |p| p.len())
}

/// `num_rows x num_cols` grid; a spanning cell's text fills every position it covers.
pub(crate) fn table_grid(table: &Value) -> Vec<Vec<String>> {
    let Some(data) = table.get("data") else {
        return Vec::new();
    };
    let idx = |cell: &Value, key: &str| cell.get(key).and_then(Value::as_u64).map(|v| v as usize);
    let cells: &[Value] = data
        .get("table_cells")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice);
    let declared = |key: &str| data.get(key).and_then(Value::as_u64).unwrap_or(0) as usize;
    // Trust the cells over the declared size so a cell is never dropped.
    let mut rows = declared("num_rows");
    let mut cols = declared("num_cols");
    for c in cells {
        rows = rows.max(idx(c, "end_row_offset_idx").unwrap_or(0));
        cols = cols.max(idx(c, "end_col_offset_idx").unwrap_or(0));
    }
    let mut grid = vec![vec![String::new(); cols]; rows];
    for c in cells {
        let text = c.get("text").and_then(Value::as_str).unwrap_or("");
        let (Some(r0), Some(c0)) = (
            idx(c, "start_row_offset_idx"),
            idx(c, "start_col_offset_idx"),
        ) else {
            continue;
        };
        let r1 = idx(c, "end_row_offset_idx").unwrap_or(r0 + 1).max(r0 + 1);
        let c1 = idx(c, "end_col_offset_idx").unwrap_or(c0 + 1).max(c0 + 1);
        for row in grid.iter_mut().take(r1).skip(r0) {
            for slot in row.iter_mut().take(c1).skip(c0) {
                *slot = text.to_string();
            }
        }
    }
    grid
}

/// A GitHub table with row 0 as the header.
pub fn table_markdown(table: &Value) -> String {
    let grid = table_grid(table);
    let cols = grid.first().map_or(0, Vec::len);
    if cols == 0 {
        return String::new();
    }
    let line = |row: &[String]| {
        let cells: Vec<String> = row
            .iter()
            .map(|c| c.replace('|', "\\|").replace(['\n', '\r'], " "))
            .collect();
        format!("| {} |", cells.join(" | "))
    };
    let mut lines = vec![line(&grid[0])];
    lines.push(format!("|{}", " --- |".repeat(cols)));
    lines.extend(grid[1..].iter().map(|r| line(r)));
    lines.join("\n")
}

pub fn map_document(doc: &Value, opts: &MapOptions) -> Result<Mapped, MapError> {
    if !doc.is_object() || doc.get("body").is_none() {
        return Err(MapError::Schema("document has no body".into()));
    }
    let array = |key: &str| -> &[Value] {
        doc.get(key)
            .and_then(Value::as_array)
            .map_or(&[], Vec::as_slice)
    };
    let mut mapped = Mapped {
        num_pages: page_count(doc),
        ..Mapped::default()
    };
    if opts.extract_tables {
        for (i, table) in array("tables").iter().enumerate() {
            mapped.tables.push(Table {
                content: table_markdown(table),
                caption: caption_text(doc, table),
                index: i as u32,
            });
        }
    }
    if opts.extract_equations {
        for item in array("texts") {
            if item.get("label").and_then(Value::as_str) != Some("formula") {
                continue;
            }
            let text = item.get("text").and_then(Value::as_str).unwrap_or("");
            mapped.equations.push(Equation {
                latex: if opts.formula_enrichment {
                    text.to_string()
                } else {
                    String::new()
                },
                text: text.to_string(),
                index: mapped.equations.len() as u32,
                is_inline: false,
            });
        }
    }
    if opts.extract_images {
        for (i, pic) in array("pictures").iter().enumerate() {
            // A data: URI would put the whole image into a path field; the
            // Python service always sent an empty path, so keep that for it.
            let uri = pic
                .pointer("/image/uri")
                .and_then(Value::as_str)
                .filter(|u| !u.starts_with("data:"))
                .unwrap_or("");
            mapped.images.push(ImageRef {
                path: uri.to_string(),
                caption: caption_text(doc, pic),
                index: i as u32,
            });
        }
    }
    if opts.include_reading_document {
        mapped.reading_document_json = crate::reading::reading_document(doc)?;
    }
    Ok(mapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading::reading_document;
    use serde_json::json;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/doc-small.json")).unwrap()
    }

    fn opts() -> MapOptions {
        MapOptions {
            extract_tables: true,
            extract_equations: true,
            extract_images: true,
            include_reading_document: true,
            formula_enrichment: true,
        }
    }

    #[test]
    fn tables_map_markdown_and_caption() {
        let m = map_document(&fixture(), &opts()).unwrap();
        assert_eq!(m.tables.len(), 1);
        let t = &m.tables[0];
        assert_eq!(t.index, 0);
        assert_eq!(t.caption, "Table 1: Results.");
        assert!(t.content.starts_with("| "));
        assert_eq!(t.content.lines().next().unwrap(), "| Results | Results |");
    }

    #[test]
    fn equations_carry_latex_only_with_enrichment() {
        let m = map_document(&fixture(), &opts()).unwrap();
        assert_eq!(m.equations.len(), 2);
        assert_eq!(m.equations[0].latex, "E = mc^2");
        assert_eq!(m.equations[0].text, "E = mc^2");
        assert_eq!((m.equations[0].index, m.equations[1].index), (0, 1));
        let off = MapOptions {
            formula_enrichment: false,
            ..opts()
        };
        let m = map_document(&fixture(), &off).unwrap();
        assert_eq!(m.equations[0].latex, "");
        assert_eq!(m.equations[0].text, "E = mc^2");
        assert!(m.equations.iter().all(|e| !e.is_inline));
    }

    #[test]
    fn images_map_uri_and_caption() {
        let m = map_document(&fixture(), &opts()).unwrap();
        assert_eq!(m.images.len(), 1);
        assert_eq!(m.images[0].caption, "Figure 1: The agent.");
        assert_eq!(m.images[0].path, "");
        assert_eq!(m.images[0].index, 0);
    }

    #[test]
    fn image_uri_is_a_path_but_data_uris_are_not() {
        let mut doc = fixture();
        doc["pictures"][0]["image"] = json!({"uri": "file:///x/fig.png"});
        let m = map_document(&doc, &opts()).unwrap();
        assert_eq!(m.images[0].path, "file:///x/fig.png");
        doc["pictures"][0]["image"] = json!({"uri": "data:image/png;base64,AAAA"});
        let m = map_document(&doc, &opts()).unwrap();
        assert_eq!(m.images[0].path, "");
    }

    #[test]
    fn flags_off_give_empty_lists() {
        let off = MapOptions {
            extract_tables: false,
            extract_equations: false,
            extract_images: false,
            include_reading_document: false,
            formula_enrichment: true,
        };
        let m = map_document(&fixture(), &off).unwrap();
        assert!(m.tables.is_empty() && m.equations.is_empty() && m.images.is_empty());
        assert!(m.reading_document_json.is_empty());
    }

    #[test]
    fn num_pages_counts_pages() {
        assert_eq!(map_document(&fixture(), &opts()).unwrap().num_pages, 2);
    }

    #[test]
    fn missing_body_is_a_schema_error() {
        assert!(matches!(
            map_document(&json!({"texts": []}), &opts()),
            Err(MapError::Schema(_))
        ));
    }

    #[test]
    fn reading_view_shape() {
        let m = map_document(&fixture(), &opts()).unwrap();
        let v: Value = serde_json::from_str(&m.reading_document_json).unwrap();
        assert_eq!(v["format"], "docling-blocks-v1");
        assert_eq!(v["page_count"], 2);
        let blocks = v["blocks"].as_array().unwrap();
        let kinds: Vec<&str> = blocks.iter().map(|b| b["kind"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "title",
                "section_header",
                "text",
                "list_item",
                "list_item",
                "table",
                "picture",
                "text",
                "formula",
                "formula"
            ]
        );
        assert_eq!(blocks[2]["level"], 1);
        assert_eq!(blocks[3]["level"], 2);
        assert_eq!(blocks[4]["level"], 2);
        assert_eq!(blocks[7]["level"], 2);
        assert_eq!(blocks[7]["text"], "Memory Agent");

        let table = &blocks[5];
        assert_eq!(table["rows"], json!([["Results", "Results"], ["a", "b"]]));
        assert_eq!(table["caption"], "Table 1: Results.");
        assert_eq!(table["text"], table_markdown(&fixture()["tables"][0]));

        let pic = &blocks[6];
        assert_eq!(pic["image_available"], false);
        assert_eq!(pic["text"], "Figure 1: The agent.");
        assert_eq!(pic["caption"], pic["text"]);

        assert_eq!(blocks[0]["id"], "#/texts/0");
        assert_eq!(blocks[0]["locations"][0]["page"], 1);
        assert!(blocks[0]["locations"][0]["box"].is_object());

        assert_eq!(
            v["warnings"],
            json!([
                "This is a derived reading view. Compare tables, equations, and images with the unchanged original.",
                "Some figures may be represented by their caption only. Open the original to inspect them.",
                "At least one equation has no extracted text. Inspect the original."
            ])
        );
    }

    #[test]
    fn reading_view_over_4_mib_is_an_error() {
        let mut doc = fixture();
        doc["texts"][2]["text"] = json!("x".repeat(5 * 1024 * 1024));
        assert!(matches!(
            reading_document(&doc),
            Err(MapError::ReadingTooLarge(_))
        ));
    }
}

//! Map a docling.rs `DoclingDocument` JSON value (from `export_to_json_value`)
//! onto the extraction response's tables, equations and images.
//!
//! `full_text` is not produced here; the converter exports it as markdown
//! with `traverse_pictures = true`.

use hades_proto::extraction::{BoundingBox, Equation, ImageRef, Table};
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

/// Largest `num_rows * num_cols` a table may declare. XLSX sheets map to
/// tables, so this is generous; it exists so a hostile size is refused
/// before anything is allocated.
pub const MAX_TABLE_CELLS: usize = 1_000_000;
/// The gRPC message limit. Span-filling copies one cell's text into every
/// position it covers, so the bound is on the bytes written, not the cells.
pub const MAX_TABLE_MARKDOWN_BYTES: usize = 16 * 1024 * 1024;
/// Deepest nesting the reading view walks; deeper is a malformed document.
pub const MAX_TREE_DEPTH: usize = 64;

/// Resolve a `{"$ref": "#/texts/3"}` (or `{"cref": ...}`) pointer. It reaches
/// the top-level arrays (`#/texts/N`, `#/tables/N`, ...) and `#/body`.
/// An unresolvable ref is an error: dropping it would silently lose content.
pub(crate) fn resolve<'a>(doc: &'a Value, reference: &Value) -> Result<&'a Value, MapError> {
    let path = reference
        .get("$ref")
        .or_else(|| reference.get("cref"))
        .and_then(Value::as_str)
        .ok_or_else(|| MapError::Schema(format!("reference has no $ref/cref: {reference}")))?;
    let dangling = || MapError::Schema(format!("dangling reference {path}"));
    if path == "#/body" {
        return doc.get("body").ok_or_else(dangling);
    }
    let rest = path.strip_prefix("#/").ok_or_else(dangling)?;
    let (collection, index) = rest.split_once('/').ok_or_else(dangling)?;
    let index = index.parse::<usize>().map_err(|_| dangling())?;
    doc.get(collection)
        .and_then(Value::as_array)
        .and_then(|a| a.get(index))
        .ok_or_else(dangling)
}

/// The `text` of each caption ref, joined by one space.
pub(crate) fn caption_text(doc: &Value, item: &Value) -> Result<String, MapError> {
    let Some(captions) = item.get("captions").and_then(Value::as_array) else {
        return Ok(String::new());
    };
    let mut parts = Vec::with_capacity(captions.len());
    for c in captions {
        let node = resolve(doc, c)?;
        parts.push(node.get("text").and_then(Value::as_str).unwrap_or(""));
    }
    Ok(parts.join(" "))
}

pub(crate) fn page_count(doc: &Value) -> usize {
    doc.get("pages")
        .and_then(Value::as_object)
        .map_or(0, |p| p.len())
}

fn schema<T>(msg: impl Into<String>) -> Result<T, MapError> {
    Err(MapError::Schema(msg.into()))
}

/// `num_rows x num_cols` grid; a spanning cell's text fills every position it covers.
pub(crate) fn table_grid(table: &Value) -> Result<Vec<Vec<String>>, MapError> {
    table_grid_capped(table, MAX_TABLE_MARKDOWN_BYTES)
}

pub(crate) fn table_grid_capped(
    table: &Value,
    max_bytes: usize,
) -> Result<Vec<Vec<String>>, MapError> {
    let Some(data) = table.get("data") else {
        return Ok(Vec::new());
    };
    let declared = |key: &str| -> Result<usize, MapError> {
        match data.get(key) {
            None => Ok(0),
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .map_or_else(|| schema(format!("table {key} is not a size")), Ok),
        }
    };
    let (rows, cols) = (declared("num_rows")?, declared("num_cols")?);
    match rows.checked_mul(cols) {
        Some(n) if n <= MAX_TABLE_CELLS => {}
        _ => {
            return schema(format!(
                "table declares {rows} x {cols} cells, over the cap"
            ));
        }
    }
    let cells: &[Value] = data
        .get("table_cells")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice);
    let idx = |cell: &Value, key: &str| -> Result<usize, MapError> {
        cell.get(key)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .map_or_else(|| schema(format!("table cell has no valid {key}")), Ok)
    };
    let mut grid = vec![vec![String::new(); cols]; rows];
    let mut written = 0usize;
    for c in cells {
        let text = c.get("text").and_then(Value::as_str).unwrap_or("");
        let (r0, r1) = (
            idx(c, "start_row_offset_idx")?,
            idx(c, "end_row_offset_idx")?,
        );
        let (c0, c1) = (
            idx(c, "start_col_offset_idx")?,
            idx(c, "end_col_offset_idx")?,
        );
        if r1 <= r0 || c1 <= c0 || r1 > rows || c1 > cols {
            return schema(format!(
                "table cell rows {r0}..{r1} cols {c0}..{c1} outside the declared {rows} x {cols}"
            ));
        }
        // Checked before the fill so a wide span cannot multiply the text.
        let copies = (r1 - r0).saturating_mul(c1 - c0);
        written = written.saturating_add(copies.saturating_mul(text.len()));
        if written > max_bytes {
            return schema("table text exceeds the size cap once spans are filled");
        }
        for row in grid.iter_mut().take(r1).skip(r0) {
            for slot in row.iter_mut().take(c1).skip(c0) {
                *slot = text.to_string();
            }
        }
    }
    Ok(grid)
}

/// A GitHub table with row 0 as the header.
pub fn table_markdown(table: &Value) -> Result<String, MapError> {
    let grid = table_grid(table)?;
    let cols = grid.first().map_or(0, Vec::len);
    if cols == 0 {
        return Ok(String::new());
    }
    let mut out = String::new();
    let push_row = |out: &mut String, row: &[String]| -> Result<(), MapError> {
        out.push('|');
        for c in row {
            out.push(' ');
            out.push_str(&c.replace('|', "\\|").replace(['\n', '\r'], " "));
            out.push_str(" |");
            if out.len() > MAX_TABLE_MARKDOWN_BYTES {
                return schema("table markdown exceeds the size cap");
            }
        }
        out.push('\n');
        Ok(())
    };
    push_row(&mut out, &grid[0])?;
    out.push('|');
    out.push_str(&" --- |".repeat(cols));
    out.push('\n');
    for r in &grid[1..] {
        push_row(&mut out, r)?;
    }
    out.pop();
    Ok(out)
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
                content: table_markdown(table)?,
                caption: caption_text(doc, table)?,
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
            // Images are not persisted, so there is no path to give; Python
            // sent "" too, and a path into a temp dir would mislead the client.
            let (class_name, class_confidence) = picture_class(pic);
            let (page_no, bbox) = picture_prov(pic);
            mapped.images.push(ImageRef {
                path: String::new(),
                caption: caption_text(doc, pic)?,
                index: i as u32,
                page_no,
                bbox,
                class_name,
                class_confidence,
                ocr_text: picture_description(pic),
            });
        }
    }
    if opts.include_reading_document {
        mapped.reading_document_json = crate::reading::reading_document(doc)?;
    }
    Ok(mapped)
}

/// Page and box from `prov[0]`. Absent prov (a picture the backend could not
/// place) maps to page 0 and no box rather than a guessed position.
fn picture_prov(pic: &Value) -> (u32, Option<BoundingBox>) {
    let Some(prov) = pic.get("prov").and_then(|p| p.get(0)) else {
        return (0, None);
    };
    let page_no = prov
        .get("page_no")
        .and_then(Value::as_u64)
        .map_or(0, |n| n as u32);
    let bbox = prov.get("bbox").map(|b| {
        let side = |k: &str| b.get(k).and_then(Value::as_f64).unwrap_or(0.0) as f32;
        BoundingBox {
            l: side("l"),
            t: side("t"),
            r: side("r"),
            b: side("b"),
            coord_origin: b
                .get("coord_origin")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        }
    });
    (page_no, bbox)
}

/// The classifier's top prediction. docling lists every class, and the order
/// is not a contract, so pick by confidence instead of taking the first.
fn picture_class(pic: &Value) -> (String, f32) {
    pic.pointer("/meta/classification/predictions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|p| {
            let name = p.get("class_name")?.as_str()?;
            let conf = p.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
            Some((name.to_string(), conf as f32))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or_default()
}

/// `meta.description` is `{created_by, text}` in docling-core 2.100.1; a bare
/// string is accepted too so a shape change degrades to text, not to loss.
fn picture_description(pic: &Value) -> String {
    match pic.pointer("/meta/description") {
        Some(Value::String(s)) => s.clone(),
        Some(d) => d
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        None => String::new(),
    }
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
    fn picture_fields_come_from_prov_and_meta() {
        // Shape taken from docling-core 2.100.1 json.rs: prov[] carries
        // page_no and a bbox with coord_origin; meta.classification.predictions
        // is unordered by confidence; meta.description is an object with text.
        let doc = json!({"body": {"children": []}, "pictures": [{
            "prov": [{"page_no": 2, "bbox": {"l": 10.0, "t": 20.0, "r": 110.0, "b": 220.0,
                "coord_origin": "BOTTOMLEFT"}, "charspan": [0, 0]}],
            "meta": {
                "classification": {"predictions": [
                    {"class_name": "bar_chart", "confidence": 0.4},
                    {"class_name": "pie_chart", "confidence": 0.9}]},
                "description": {"created_by": "ocr", "text": "Q3 revenue"}
            }
        }]});
        let m = map_document(&doc, &opts()).unwrap();
        let img = &m.images[0];
        assert_eq!(img.page_no, 2);
        let b = img.bbox.as_ref().expect("bbox");
        assert_eq!((b.l, b.t, b.r, b.b), (10.0, 20.0, 110.0, 220.0));
        assert_eq!(b.coord_origin, "BOTTOMLEFT");
        assert_eq!(img.class_name, "pie_chart");
        assert!((img.class_confidence - 0.9).abs() < 1e-6);
        assert_eq!(img.ocr_text, "Q3 revenue");
    }

    #[test]
    fn a_picture_description_may_be_a_plain_string() {
        let doc =
            json!({"body": {"children": []}, "pictures": [{"meta": {"description": "plain"}}]});
        let m = map_document(&doc, &opts()).unwrap();
        assert_eq!(m.images[0].ocr_text, "plain");
    }

    #[test]
    fn a_picture_without_prov_or_meta_maps_to_zero_and_empty() {
        let doc = json!({"body": {"children": []}, "pictures": [{}]});
        let m = map_document(&doc, &opts()).unwrap();
        let img = &m.images[0];
        assert_eq!(img.page_no, 0);
        assert!(img.bbox.is_none());
        assert_eq!(img.class_name, "");
        assert_eq!(img.class_confidence, 0.0);
        assert_eq!(img.ocr_text, "");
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
        assert_eq!(
            table["text"],
            table_markdown(&fixture()["tables"][0]).unwrap()
        );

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

    fn doc_with_body(children: Value, extra: Value) -> Value {
        let mut d = fixture();
        d["body"]["children"] = children;
        for (k, v) in extra.as_object().unwrap() {
            d[k] = v.clone();
        }
        d
    }

    fn schema_err(r: Result<impl std::fmt::Debug, MapError>) -> String {
        match r {
            Err(MapError::Schema(m)) => m,
            other => panic!("expected Schema error, got {other:?}"),
        }
    }

    #[test]
    fn dangling_ref_is_a_schema_error() {
        let doc = doc_with_body(json!([{"$ref": "#/texts/99"}]), json!({}));
        assert!(schema_err(reading_document(&doc)).contains("#/texts/99"));
        let mut doc = fixture();
        doc["tables"][0]["captions"] = json!([{"$ref": "#/texts/77"}]);
        assert!(schema_err(map_document(&doc, &opts())).contains("#/texts/77"));
    }

    #[test]
    fn missing_self_ref_is_a_schema_error() {
        let mut doc = fixture();
        doc["texts"][2].as_object_mut().unwrap().remove("self_ref");
        schema_err(reading_document(&doc));
        let mut doc = fixture();
        doc["texts"][2].as_object_mut().unwrap().remove("label");
        assert!(schema_err(reading_document(&doc)).contains("label"));
    }

    #[test]
    fn cell_outside_declared_size_is_a_schema_error() {
        let mut doc = fixture();
        doc["tables"][0]["data"]["table_cells"][1]["end_row_offset_idx"] = json!(3);
        schema_err(map_document(&doc, &opts()));
        let mut doc = fixture();
        doc["tables"][0]["data"]["table_cells"][1]["end_col_offset_idx"] = json!(0);
        schema_err(map_document(&doc, &opts()));
        let mut doc = fixture();
        doc["tables"][0]["data"]["table_cells"][1]["start_row_offset_idx"] = json!(u64::MAX);
        schema_err(map_document(&doc, &opts()));
    }

    #[test]
    fn huge_declared_table_is_refused_before_allocating() {
        let mut doc = fixture();
        doc["tables"][0]["data"]["num_rows"] = json!(1_000_000_000_000u64);
        doc["tables"][0]["data"]["num_cols"] = json!(1_000_000_000_000u64);
        schema_err(map_document(&doc, &opts()));
        doc["tables"][0]["data"]["num_cols"] = json!(2);
        schema_err(map_document(&doc, &opts()));
    }

    #[test]
    fn span_fill_past_byte_cap_is_refused() {
        let mut doc = fixture();
        doc["tables"][0]["data"]["table_cells"][0]["text"] = json!("x".repeat(100));
        // The header spans two columns: 200 bytes written against a 150 cap.
        schema_err(table_grid_capped(&doc["tables"][0], 150));
        assert!(table_grid_capped(&doc["tables"][0], 1000).is_ok());
    }

    #[test]
    fn ref_cycle_is_a_schema_error() {
        let mut doc = fixture();
        doc["groups"][0]["children"] = json!([{"$ref": "#/groups/0"}]);
        assert!(schema_err(reading_document(&doc)).contains("cycle"));
    }

    #[test]
    fn nesting_past_max_depth_is_a_schema_error() {
        let n = MAX_TREE_DEPTH + 5;
        let groups: Vec<Value> = (0..n)
            .map(|i| {
                let children = if i + 1 < n {
                    json!([{"$ref": format!("#/groups/{}", i + 1)}])
                } else {
                    json!([])
                };
                json!({"self_ref": format!("#/groups/{i}"), "children": children, "label": "list"})
            })
            .collect();
        let doc = doc_with_body(json!([{"$ref": "#/groups/0"}]), json!({"groups": groups}));
        assert!(schema_err(reading_document(&doc)).contains("deeper"));
    }

    /// docling's tree gives each node one parent. A node reached again
    /// through any parent is refused (security fix F2): with only an
    /// ancestor-path guard, stacked diamonds walked each shared node once
    /// per path, which is exponential in the stack's height.
    #[test]
    fn node_referenced_twice_is_a_schema_error() {
        let doc = doc_with_body(
            json!([{"$ref": "#/texts/2"}, {"$ref": "#/texts/2"}]),
            json!({}),
        );
        assert!(schema_err(reading_document(&doc)).contains("#/texts/2"));

        // Two groups, one child: a DAG, not a cycle.
        let groups = json!([
            {"self_ref": "#/groups/0", "label": "list", "children": [{"$ref": "#/texts/3"}]},
            {"self_ref": "#/groups/1", "label": "list", "children": [{"$ref": "#/texts/3"}]},
        ]);
        let doc = doc_with_body(
            json!([{"$ref": "#/groups/0"}, {"$ref": "#/groups/1"}]),
            json!({"groups": groups}),
        );
        assert!(schema_err(reading_document(&doc)).contains("#/texts/3"));
    }

    /// 40 stacked diamonds: each layer's two groups both reference the next
    /// layer's two. Walked once per path that is 2^40 visits; with a visited
    /// set it is refused at the first shared node.
    #[test]
    fn stacked_diamonds_are_refused_promptly() {
        let layers = 40;
        let groups: Vec<Value> = (0..layers * 2)
            .map(|i| {
                let layer = i / 2;
                let children = if layer + 1 < layers {
                    json!([
                        {"$ref": format!("#/groups/{}", (layer + 1) * 2)},
                        {"$ref": format!("#/groups/{}", (layer + 1) * 2 + 1)},
                    ])
                } else {
                    json!([{"$ref": "#/texts/2"}])
                };
                json!({"self_ref": format!("#/groups/{i}"), "children": children, "label": "list"})
            })
            .collect();
        let doc = doc_with_body(
            json!([{"$ref": "#/groups/0"}, {"$ref": "#/groups/1"}]),
            json!({"groups": groups}),
        );
        let started = std::time::Instant::now();
        schema_err(reading_document(&doc));
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
    }

    /// The byte cap holds as blocks accumulate, not only once the walk ends:
    /// the walk stops at the oversized block and never reaches the dangling
    /// reference after it, which a check after the walk would report instead.
    #[test]
    fn reading_view_over_cap_fails_during_the_walk() {
        let mut doc = doc_with_body(
            json!([{"$ref": "#/texts/2"}, {"$ref": "#/texts/99"}]),
            json!({}),
        );
        doc["texts"][2]["text"] = json!("x".repeat(MAX_READING_BYTES + 1));
        assert!(matches!(
            reading_document(&doc),
            Err(MapError::ReadingTooLarge(n)) if n > MAX_READING_BYTES
        ));
    }
}

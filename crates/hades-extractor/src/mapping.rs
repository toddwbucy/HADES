//! Map a docling.rs `DoclingDocument` JSON value (from `export_to_json_value`)
//! onto the extraction response's tables, equations and images.
//!
//! `full_text` is not produced here; the converter exports it as markdown
//! with `traverse_pictures = true`.

use base64::Engine as _;
use hades_proto::extraction::{BoundingBox, Equation, ImageRef, Table};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, imageops::FilterType};
use serde_json::Value;
use std::io::Cursor;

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

/// One extraction carries at most this many crop bytes. The response must stay
/// under the 16 MiB gRPC cap with the markdown, tables and reading view beside
/// it, so the crops get at most half. The text can already run to 12 MiB, so
/// the real budget is also clamped to what the rest of the response leaves
/// (`crop_budget`). A picture past the budget, and every picture after it, is
/// sent with empty `image`. Ingest skips and counts a picture with no bytes,
/// so a document past the budget stores fewer figures but keeps its text.
pub const IMAGE_BYTES_BUDGET: usize = 8 * 1024 * 1024;
/// Room kept back for the response's metadata map and framing.
const RESPONSE_MARGIN: usize = 1024 * 1024;
/// A crop is a PDF picture rendered at page resolution. Anything larger than
/// this is not one, and is refused before its pixels are allocated.
const CROP_MAX_DECODE_SIDE: u32 = 8192;
const CROP_MAX_DECODE_ALLOC: u64 = 256 * 1024 * 1024;
/// Largest base64 payload decoded at all.
const CROP_MAX_URI_BYTES: usize = 48 * 1024 * 1024;
/// Longest side of a crop, the same bound s15 puts on an embedded image.
const CROP_MAX_SIDE: u32 = 1024;
const CROP_JPEG_QUALITY: u8 = 85;
/// What docling writes where a picture sits in the markdown export.
const IMAGE_PLACEHOLDER: &str = "<!-- image -->";

#[derive(Debug, Clone)]
pub struct MapOptions {
    pub extract_tables: bool,
    pub extract_equations: bool,
    pub extract_images: bool,
    pub include_reading_document: bool,
    pub formula_enrichment: bool,
    /// Send each picture's crop (`ImageRef.image`). Off by default because a
    /// crop is up to about 1 MiB and only s16's PDF figure ingest wants it.
    pub include_image_bytes: bool,
    /// With `include_image_bytes`, send only the crop whose SHA-256 is this
    /// lowercase hex value (s28). `None` or empty sends every crop.
    pub only_image_sha256: Option<String>,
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

pub fn map_document(doc: &Value, markdown: &str, opts: &MapOptions) -> Result<Mapped, MapError> {
    map_document_with_budget(doc, markdown, opts, IMAGE_BYTES_BUDGET)
}

/// `map_document` with the crop budget as a parameter. A real crop is about
/// 1 MiB at most, so a test cannot reach the 8 MiB budget with a few pictures.
pub(crate) fn map_document_with_budget(
    doc: &Value,
    markdown: &str,
    opts: &MapOptions,
    image_budget: usize,
) -> Result<Mapped, MapError> {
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
    if opts.include_reading_document {
        mapped.reading_document_json = crate::reading::reading_document(doc)?;
    }
    if opts.extract_images {
        let offsets = picture_offsets(markdown, doc);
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
                text_offset: offsets.get(i).copied().unwrap_or(-1),
                image: Vec::new(),
                mime_type: String::new(),
            });
        }
        if opts.include_image_bytes {
            // After everything else is mapped, so the budget can be what the
            // rest of the response leaves.
            let budget = crop_budget(markdown, &mapped, image_budget);
            let mut used = 0usize;
            let only = opts.only_image_sha256.as_deref().filter(|s| !s.is_empty());
            for (i, pic) in array("pictures").iter().enumerate() {
                // A caller naming one crop gets that crop alone. The others
                // are encoded to be hashed but never counted against the
                // budget, so a target late in the document still fits.
                if let Some(wanted) = only {
                    if let Some(jpeg) = matching_crop(pic, i, wanted) {
                        if jpeg.len() <= budget {
                            mapped.images[i].image = jpeg;
                            mapped.images[i].mime_type = "image/jpeg".to_string();
                        } else {
                            tracing::warn!(
                                picture = i,
                                "picture crop not sent: over the byte budget"
                            );
                        }
                        break;
                    }
                    continue;
                }
                // The first crop that does not fit ends the crops: decoding
                // later pictures costs CPU and memory for bytes that would
                // be dropped, and skipping around would send them out of order.
                match picture_crop(pic, i, &mut used, budget) {
                    Crop::Sent(jpeg) => {
                        mapped.images[i].image = jpeg;
                        mapped.images[i].mime_type = "image/jpeg".to_string();
                    }
                    Crop::Absent => {}
                    Crop::OverBudget => break,
                }
            }
        }
    }
    Ok(mapped)
}

/// What is left of the one gRPC message once everything but the crops is in
/// it, capped at `image_budget`. Zero when the text alone fills the message.
fn crop_budget(markdown: &str, mapped: &Mapped, image_budget: usize) -> usize {
    let text: usize = markdown.len()
        + mapped.reading_document_json.len()
        + mapped
            .tables
            .iter()
            .map(|t| t.content.len() + t.caption.len())
            .sum::<usize>()
        + mapped
            .equations
            .iter()
            .map(|e| e.latex.len() + e.text.len())
            .sum::<usize>()
        + mapped
            .images
            .iter()
            .map(|i| i.caption.len() + i.ocr_text.len() + i.class_name.len() + 64)
            .sum::<usize>();
    image_budget.min(
        crate::service::MAX_MESSAGE_BYTES
            .saturating_sub(text)
            .saturating_sub(RESPONSE_MARGIN),
    )
}

/// Byte offset of each picture's `<!-- image -->` placeholder in `markdown`,
/// one entry per `pictures[i]`, or -1 where it is unknown.
///
/// The markdown carries no picture identity, only the placeholder in reading
/// order, so a picture is paired with a placeholder by position: the body's
/// depth-first order of `#/pictures/N` refs against the placeholders in
/// order. The pairing holds only when the counts match. A mismatch means a
/// picture was dropped from one side, and a guessed pairing would put a
/// figure on the wrong passage, so every entry is -1 then.
pub fn picture_offsets(markdown: &str, document: &Value) -> Vec<i64> {
    let count = document
        .get("pictures")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let mut offsets = vec![-1i64; count];
    let mut order = Vec::new();
    if let Some(body) = document.get("body") {
        let mut seen = std::collections::HashSet::new();
        collect_picture_refs(document, body, 0, &mut seen, &mut order);
    }
    let placeholders: Vec<i64> = markdown
        .match_indices(IMAGE_PLACEHOLDER)
        .map(|(at, _)| at as i64)
        .collect();
    if order.len() != placeholders.len() {
        return offsets;
    }
    for (picture, at) in order.into_iter().zip(placeholders) {
        if let Some(slot) = offsets.get_mut(picture) {
            *slot = at;
        }
    }
    offsets
}

/// Pictures under `node` in reading order, depth-first through groups.
fn collect_picture_refs(
    doc: &Value,
    node: &Value,
    depth: usize,
    seen: &mut std::collections::HashSet<String>,
    out: &mut Vec<usize>,
) {
    if depth > MAX_TREE_DEPTH {
        return;
    }
    let Some(children) = node.get("children").and_then(Value::as_array) else {
        return;
    };
    for child in children {
        let Some(path) = child
            .get("$ref")
            .or_else(|| child.get("cref"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        // A node reached twice would repeat its pictures and spoil the count.
        if !seen.insert(path.to_string()) {
            continue;
        }
        if let Some(n) = path.strip_prefix("#/pictures/") {
            if let Ok(n) = n.parse::<usize>() {
                out.push(n);
            }
        } else if let Ok(next) = resolve(doc, child) {
            collect_picture_refs(doc, next, depth + 1, seen, out);
        }
    }
}

/// What `picture_crop` found.
enum Crop {
    Sent(Vec<u8>),
    /// No image, or one that cannot be decoded. Never an error: a figure
    /// without bytes is still a figure, and the client can render the region.
    Absent,
    /// The budget is spent. The caller stops asking for more.
    OverBudget,
}

fn picture_crop(pic: &Value, index: usize, used: &mut usize, budget: usize) -> Crop {
    // Before any decode: once the budget is gone there is nothing to buy.
    if *used >= budget {
        return Crop::OverBudget;
    }
    let Some(uri) = pic.pointer("/image/uri").and_then(Value::as_str) else {
        return Crop::Absent;
    };
    let jpeg = match encode_crop(uri) {
        Ok(jpeg) => jpeg,
        Err(why) => {
            tracing::warn!(picture = index, "picture crop not sent: {why}");
            return Crop::Absent;
        }
    };
    if used.saturating_add(jpeg.len()) > budget {
        tracing::warn!(
            picture = index,
            "picture crop not sent: over the byte budget"
        );
        return Crop::OverBudget;
    }
    *used += jpeg.len();
    Crop::Sent(jpeg)
}

/// The crop of `pic` when its SHA-256 is `wanted` (lowercase hex), else
/// `None`. A picture with no image or one that does not decode matches nothing.
fn matching_crop(pic: &Value, index: usize, wanted: &str) -> Option<Vec<u8>> {
    use sha2::Digest as _;
    let uri = pic.pointer("/image/uri").and_then(Value::as_str)?;
    let jpeg = encode_crop(uri)
        .map_err(|why| tracing::warn!(picture = index, "picture crop not hashed: {why}"))
        .ok()?;
    let sha: String = sha2::Sha256::digest(&jpeg)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    sha.eq_ignore_ascii_case(wanted).then_some(jpeg)
}

/// The bytes this returns are a stored key: HADES records their SHA-256 as
/// a figure's `image_sha256`, and `db_figure` finds a DOCX, PPTX or archive
/// picture again by matching it (s28). Any change to the decode, the scale
/// or the JPEG encode here invalidates every such stored figure until it is
/// ingested again with force.
///
/// Decode a `data:<mime>;base64,<...>` URI, scale it to `CROP_MAX_SIDE`, and
/// encode JPEG. The URI comes from the converter's reading of an untrusted
/// document, so the decode runs under the `image` crate's allocation limits.
fn encode_crop(uri: &str) -> Result<Vec<u8>, String> {
    let (header, payload) = uri
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .ok_or("not a data URI")?;
    if !header.ends_with(";base64") {
        return Err("data URI is not base64".into());
    }
    if payload.len() > CROP_MAX_URI_BYTES {
        return Err("data URI is too large".into());
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| e.to_string())?;
    let mut decoder = ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_decoder()
        .map_err(|e| e.to_string())?;
    // Mirrors figures.rs: reserve the decoded size against the default limits
    // and hand the decoder what is left, as `ImageReader::decode` would.
    // Tighter than the defaults (512 MiB): a PDF crop is a page-sized render,
    // and the picture comes from an untrusted document.
    let mut limits = Limits::default();
    limits.max_image_width = Some(CROP_MAX_DECODE_SIDE);
    limits.max_image_height = Some(CROP_MAX_DECODE_SIDE);
    limits.max_alloc = Some(CROP_MAX_DECODE_ALLOC);
    limits
        .reserve(decoder.total_bytes())
        .map_err(|e| e.to_string())?;
    decoder.set_limits(limits).map_err(|e| e.to_string())?;
    let mut decoded = DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    if decoded.width().max(decoded.height()) > CROP_MAX_SIDE {
        // Lanczos3, as s15's `prepare_image`: a 3x downscale aliases with
        // the cheaper filters.
        decoded = decoded.resize(CROP_MAX_SIDE, CROP_MAX_SIDE, FilterType::Lanczos3);
    }
    let rgb = flatten_on_white(decoded);
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, CROP_JPEG_QUALITY)
        .encode_image(&rgb)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

/// JPEG has no alpha. Transparent pixels often store black, so composite over
/// white, the usual page background, rather than drop the channel.
fn flatten_on_white(image: DynamicImage) -> image::RgbImage {
    if !image.color().has_alpha() {
        return image.into_rgb8();
    }
    let rgba = image.into_rgba8();
    image::RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        let over = |c: u8| ((u16::from(c) * u16::from(a) + 255 * (255 - u16::from(a))) / 255) as u8;
        image::Rgb([over(r), over(g), over(b)])
    })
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
            include_image_bytes: false,
            only_image_sha256: None,
        }
    }

    fn png_uri(w: u32, h: u32, noise: bool) -> String {
        let mut seed = 0x2545_f491u32;
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            if noise {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let b = seed.to_be_bytes();
                image::Rgb([b[0], b[1], b[2]])
            } else {
                image::Rgb([(x % 256) as u8, (y % 256) as u8, 90])
            }
        });
        let mut png = Cursor::new(Vec::new());
        img.write_to(&mut png, image::ImageFormat::Png).unwrap();
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png.into_inner())
        )
    }

    fn doc_with_pictures(uris: &[String]) -> Value {
        let children: Vec<Value> = (0..uris.len())
            .map(|i| json!({"$ref": format!("#/pictures/{i}")}))
            .collect();
        let pictures: Vec<Value> = uris
            .iter()
            .enumerate()
            .map(|(i, u)| json!({"self_ref": format!("#/pictures/{i}"), "label": "picture", "image": {"uri": u}}))
            .collect();
        json!({"body": {"children": children}, "pictures": pictures})
    }

    fn crop_opts() -> MapOptions {
        MapOptions {
            include_image_bytes: true,
            ..opts()
        }
    }

    fn jpeg_dims(bytes: &[u8]) -> (u32, u32) {
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg).unwrap();
        (img.width(), img.height())
    }

    #[test]
    fn offsets_point_at_each_pictures_placeholder() {
        let md = "intro\n\n<!-- image -->\n\nmiddle\n\n<!-- image -->\n";
        let doc = json!({
            "body": {"children": [
                {"$ref": "#/groups/0"},
                {"$ref": "#/pictures/0"}
            ]},
            "groups": [{"children": [{"$ref": "#/pictures/1"}]}],
            "pictures": [{}, {}]
        });
        assert_eq!(picture_offsets(md, &doc), vec![31, 7]);
    }

    #[test]
    fn offsets_are_all_unknown_when_placeholders_and_pictures_disagree() {
        let doc = json!({
            "body": {"children": [{"$ref": "#/pictures/0"}, {"$ref": "#/pictures/1"}]},
            "pictures": [{}, {}]
        });
        assert_eq!(picture_offsets("a\n<!-- image -->\n", &doc), vec![-1, -1]);
    }

    #[test]
    fn crops_are_scaled_to_1024_and_sent_as_jpeg() {
        let doc = doc_with_pictures(&[png_uri(2048, 512, false)]);
        let m = map_document(&doc, "<!-- image -->", &crop_opts()).unwrap();
        assert_eq!(m.images[0].mime_type, "image/jpeg");
        assert_eq!(jpeg_dims(&m.images[0].image), (1024, 256));
        assert_eq!(m.images[0].text_offset, 0);
    }

    #[test]
    fn crops_past_the_budget_are_sent_empty() {
        let uri = png_uri(200, 200, true);
        let doc = doc_with_pictures(&[uri.clone(), uri.clone(), uri]);
        let one = map_document(&doc, "", &crop_opts()).unwrap().images[0]
            .image
            .len();
        // Room for two crops and a half, so the third does not fit.
        let m = map_document_with_budget(&doc, "", &crop_opts(), one * 5 / 2).unwrap();
        assert!(!m.images[0].image.is_empty() && !m.images[1].image.is_empty());
        assert!(m.images[2].image.is_empty() && m.images[2].mime_type.is_empty());
    }

    fn sha_hex(bytes: &[u8]) -> String {
        use sha2::Digest as _;
        sha2::Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn filter_opts(sha: &str) -> MapOptions {
        MapOptions {
            only_image_sha256: Some(sha.to_string()),
            ..crop_opts()
        }
    }

    /// A crop's bytes are a stored key (see `encode_crop`), so the same
    /// picture must encode to the same bytes every time (s28 review).
    #[test]
    fn a_crop_encodes_to_the_same_bytes_every_time() {
        let uri = png_uri(300, 200, true);
        assert_eq!(encode_crop(&uri).unwrap(), encode_crop(&uri).unwrap());
    }

    #[test]
    fn only_the_matching_crop_is_sent() {
        let doc = doc_with_pictures(&[
            png_uri(120, 80, false),
            png_uri(90, 90, true),
            png_uri(60, 140, false),
        ]);
        let all = map_document(&doc, "", &crop_opts()).unwrap();
        let wanted = sha_hex(&all.images[1].image);
        let m = map_document(&doc, "", &filter_opts(&wanted)).unwrap();
        assert_eq!(m.images.len(), 3);
        assert_eq!(m.images[1].image, all.images[1].image);
        assert_eq!(m.images[1].mime_type, "image/jpeg");
        assert!(m.images[0].image.is_empty() && m.images[2].image.is_empty());
    }

    #[test]
    fn non_matching_crops_do_not_spend_the_budget() {
        let doc = doc_with_pictures(&[
            png_uri(200, 200, true),
            png_uri(180, 180, true),
            png_uri(160, 200, false),
        ]);
        let all = map_document(&doc, "", &crop_opts()).unwrap();
        let wanted = sha_hex(&all.images[2].image);
        // Room for the asked-for crop alone: spending budget on pictures 0
        // and 1 would leave none for picture 2.
        let budget = all.images[2].image.len();
        let m = map_document_with_budget(&doc, "", &filter_opts(&wanted), budget).unwrap();
        assert_eq!(m.images[2].image, all.images[2].image);
    }

    #[test]
    fn two_identical_pictures_send_the_first() {
        let uri = png_uri(100, 100, true);
        let doc = doc_with_pictures(&[uri.clone(), uri]);
        let all = map_document(&doc, "", &crop_opts()).unwrap();
        let wanted = sha_hex(&all.images[0].image);
        let m = map_document(&doc, "", &filter_opts(&wanted)).unwrap();
        assert_eq!(m.images[0].image, all.images[0].image);
        assert!(m.images[1].image.is_empty());
    }

    #[test]
    fn an_empty_filter_sends_every_crop() {
        let doc = doc_with_pictures(&[png_uri(50, 50, false), png_uri(70, 30, true)]);
        let all = map_document(&doc, "", &crop_opts()).unwrap();
        let empty = map_document(&doc, "", &filter_opts("")).unwrap();
        for (a, b) in all.images.iter().zip(&empty.images) {
            assert!(!a.image.is_empty());
            assert_eq!(a.image, b.image);
        }
    }

    #[test]
    fn a_large_markdown_leaves_no_room_for_crops() {
        // The response is one gRPC message, so crops may only use what the
        // text leaves. A 15.5 MiB markdown leaves less than the margin.
        let doc = doc_with_pictures(&[png_uri(64, 64, false)]);
        let big = format!(
            "{}<!-- image -->",
            "x".repeat(15 * 1024 * 1024 + 512 * 1024)
        );
        let m = map_document(&doc, &big, &crop_opts()).unwrap();
        assert!(m.images[0].image.is_empty());
        let m = map_document(&doc, "<!-- image -->", &crop_opts()).unwrap();
        assert!(!m.images[0].image.is_empty());
    }

    #[test]
    fn the_whole_response_stays_under_the_message_cap() {
        // 12 MiB of markdown is a supported response. Crops plus the rest
        // must still fit one message.
        let doc = doc_with_pictures(&[png_uri(200, 200, true), png_uri(200, 200, true)]);
        let md = "x".repeat(15 * 1024 * 1024 + 700 * 1024);
        let m = map_document(&doc, &md, &crop_opts()).unwrap();
        let crops: usize = m.images.iter().map(|i| i.image.len()).sum();
        assert!(
            md.len() + crops + m.reading_document_json.len() < crate::service::MAX_MESSAGE_BYTES
        );
    }

    #[test]
    fn the_first_crop_over_the_budget_stops_the_rest() {
        // A later, smaller picture must not be decoded once the budget has
        // run out: its decode costs CPU and memory for a crop that is dropped
        // anyway, and skipping around would also send crops out of order.
        let big = png_uri(200, 200, true);
        let doc = doc_with_pictures(&[big, png_uri(8, 8, false)]);
        let one = map_document(&doc, "", &crop_opts()).unwrap().images[0]
            .image
            .len();
        let m = map_document_with_budget(&doc, "", &crop_opts(), one / 2).unwrap();
        assert!(m.images[0].image.is_empty());
        assert!(m.images[1].image.is_empty());
    }

    #[test]
    fn a_crop_wider_than_a_page_render_is_refused_before_decoding() {
        let img = image::GrayImage::from_pixel(9000, 2, image::Luma([7]));
        let mut png = Cursor::new(Vec::new());
        img.write_to(&mut png, image::ImageFormat::Png).unwrap();
        let uri = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png.into_inner())
        );
        let doc = doc_with_pictures(&[uri]);
        let m = map_document(&doc, "", &crop_opts()).unwrap();
        assert!(m.images[0].image.is_empty());
    }

    #[test]
    fn no_bytes_without_include_image_bytes() {
        let doc = doc_with_pictures(&[png_uri(64, 64, false)]);
        let m = map_document(&doc, "<!-- image -->", &opts()).unwrap();
        assert!(m.images[0].image.is_empty() && m.images[0].mime_type.is_empty());
        assert_eq!(m.images[0].text_offset, 0);
    }

    #[test]
    fn an_undecodable_crop_is_sent_empty_not_an_error() {
        let doc = doc_with_pictures(&["data:image/png;base64,AAAA".to_string()]);
        let m = map_document(&doc, "", &crop_opts()).unwrap();
        assert!(m.images[0].image.is_empty());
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
        let m = map_document(&doc, "", &opts()).unwrap();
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
        let m = map_document(&doc, "", &opts()).unwrap();
        assert_eq!(m.images[0].ocr_text, "plain");
    }

    #[test]
    fn a_picture_without_prov_or_meta_maps_to_zero_and_empty() {
        let doc = json!({"body": {"children": []}, "pictures": [{}]});
        let m = map_document(&doc, "", &opts()).unwrap();
        let img = &m.images[0];
        assert_eq!(img.page_no, 0);
        assert!(img.bbox.is_none());
        assert_eq!(img.class_name, "");
        assert_eq!(img.class_confidence, 0.0);
        assert_eq!(img.ocr_text, "");
    }

    #[test]
    fn tables_map_markdown_and_caption() {
        let m = map_document(&fixture(), "", &opts()).unwrap();
        assert_eq!(m.tables.len(), 1);
        let t = &m.tables[0];
        assert_eq!(t.index, 0);
        assert_eq!(t.caption, "Table 1: Results.");
        assert!(t.content.starts_with("| "));
        assert_eq!(t.content.lines().next().unwrap(), "| Results | Results |");
    }

    #[test]
    fn equations_carry_latex_only_with_enrichment() {
        let m = map_document(&fixture(), "", &opts()).unwrap();
        assert_eq!(m.equations.len(), 2);
        assert_eq!(m.equations[0].latex, "E = mc^2");
        assert_eq!(m.equations[0].text, "E = mc^2");
        assert_eq!((m.equations[0].index, m.equations[1].index), (0, 1));
        let off = MapOptions {
            formula_enrichment: false,
            ..opts()
        };
        let m = map_document(&fixture(), "", &off).unwrap();
        assert_eq!(m.equations[0].latex, "");
        assert_eq!(m.equations[0].text, "E = mc^2");
        assert!(m.equations.iter().all(|e| !e.is_inline));
    }

    #[test]
    fn images_map_uri_and_caption() {
        let m = map_document(&fixture(), "", &opts()).unwrap();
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
            include_image_bytes: false,
            only_image_sha256: None,
        };
        let m = map_document(&fixture(), "", &off).unwrap();
        assert!(m.tables.is_empty() && m.equations.is_empty() && m.images.is_empty());
        assert!(m.reading_document_json.is_empty());
    }

    #[test]
    fn num_pages_counts_pages() {
        assert_eq!(map_document(&fixture(), "", &opts()).unwrap().num_pages, 2);
    }

    #[test]
    fn missing_body_is_a_schema_error() {
        assert!(matches!(
            map_document(&json!({"texts": []}), "", &opts()),
            Err(MapError::Schema(_))
        ));
    }

    #[test]
    fn reading_view_shape() {
        let m = map_document(&fixture(), "", &opts()).unwrap();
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
        assert!(schema_err(map_document(&doc, "", &opts())).contains("#/texts/77"));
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
        schema_err(map_document(&doc, "", &opts()));
        let mut doc = fixture();
        doc["tables"][0]["data"]["table_cells"][1]["end_col_offset_idx"] = json!(0);
        schema_err(map_document(&doc, "", &opts()));
        let mut doc = fixture();
        doc["tables"][0]["data"]["table_cells"][1]["start_row_offset_idx"] = json!(u64::MAX);
        schema_err(map_document(&doc, "", &opts()));
    }

    #[test]
    fn huge_declared_table_is_refused_before_allocating() {
        let mut doc = fixture();
        doc["tables"][0]["data"]["num_rows"] = json!(1_000_000_000_000u64);
        doc["tables"][0]["data"]["num_cols"] = json!(1_000_000_000_000u64);
        schema_err(map_document(&doc, "", &opts()));
        doc["tables"][0]["data"]["num_cols"] = json!(2);
        schema_err(map_document(&doc, "", &opts()));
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

//! Scanned-PDF detection from page structure alone.
//!
//! A scan is a page-sized raster under invisible OCR text. Docling's `auto`
//! OCR mode skips such a page because it already carries a text layer, so the
//! service forces full-page OCR when this module calls the PDF scanned. The
//! detector reads content streams and never renders a page.

use std::cell::Cell;
use std::path::Path;

use lopdf::content::Content;
use lopdf::xref::XrefEntry;
use lopdf::{Dictionary, Document, LoadOptions, Object, ObjectId, Stream};

/// Fraction of the MediaBox one image must cover for the page to count.
const COVERAGE: f64 = 0.9;
/// Form XObjects are followed this many levels deep (one, per the design).
const MAX_FORM_DEPTH: usize = 1;
/// Cap on the decompressed content of one page, its Form XObjects included.
/// A small Flate bomb must not be able to exhaust the daemon's memory, and
/// decoded operations take several times the bytes they come from. A page
/// over the cap only costs the verdict: it converts with OCR `auto`.
pub const MAX_PAGE_CONTENT_BYTES: usize = 16 * 1024 * 1024;
/// Most graphics states one content stream may have saved with `q` and not
/// restored. Real pages nest a few dozen deep.
const MAX_SAVED_STATES: usize = 1024;
/// Bound on `Parent` hops when resolving inherited page attributes.
const MAX_PARENT_HOPS: usize = 32;

/// How many pages a PDF has and how many of them look scanned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanVerdict {
    pub pages: usize,
    pub scanned_pages: usize,
    /// Pages whose content exceeded the cap, failed to decompress or failed
    /// to decode. They count toward `pages` and never toward `scanned_pages`.
    pub unreadable_pages: usize,
}

impl ScanVerdict {
    /// A PDF is scanned when more than half of its pages are.
    pub fn scanned(&self) -> bool {
        self.scanned_pages * 2 > self.pages
    }
}

/// Why a page's content could not be read, as the log names it. A fixed
/// category rather than lopdf's error text, which can quote bytes from the
/// document: R16 keeps document-derived strings out of the journal. Each is
/// chosen where the error is produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unreadable {
    /// A content object is missing or is not a stream, or the content does
    /// not parse as operators.
    Decode,
    /// A stream's filters failed, or decoded to nothing.
    Decompress,
    /// The page's decompressed content passed the size cap.
    Cap,
    /// More graphics states saved than `MAX_SAVED_STATES`.
    Depth,
}

impl Unreadable {
    fn as_str(self) -> &'static str {
        match self {
            Unreadable::Decode => "decode",
            Unreadable::Decompress => "decompress",
            Unreadable::Cap => "cap",
            Unreadable::Depth => "depth",
        }
    }
}

#[derive(thiserror::Error, Debug)]
pub enum ScanError {
    #[error("cannot parse PDF: {0}")]
    Parse(String),
    #[error("PDF is encrypted")]
    Encrypted,
}

/// Classify every page of the PDF at `path`.
pub fn detect(path: &Path) -> Result<ScanVerdict, ScanError> {
    detect_with_limit(path, MAX_PAGE_CONTENT_BYTES)
}

/// `detect` with an explicit decompressed-size cap, applied to each page's
/// content and to each object or xref stream inflated while loading.
pub fn detect_with_limit(path: &Path, max_page_bytes: usize) -> Result<ScanVerdict, ScanError> {
    // `Document::load` inflates object and xref streams eagerly, before any
    // page is read, so the page cap alone would not stop a bomb hidden there.
    let options = LoadOptions {
        max_decompressed_size: Some(max_page_bytes),
        ..Default::default()
    };
    let doc =
        Document::load_with_options(path, options).map_err(|e| ScanError::Parse(e.to_string()))?;
    reject_dropped_object_streams(&doc)?;
    if doc.is_encrypted() {
        return Err(ScanError::Encrypted);
    }
    let pages = doc.get_pages();
    let (mut scanned_pages, mut unreadable_pages) = (0, 0);
    for (number, id) in &pages {
        match page_is_scanned(&doc, *id, max_page_bytes) {
            Ok(true) => scanned_pages += 1,
            Ok(false) => {}
            Err(reason) => {
                unreadable_pages += 1;
                tracing::warn!(
                    page = *number,
                    reason = reason.as_str(),
                    "PDF page content unreadable; not counted as scanned"
                );
            }
        }
    }
    Ok(ScanVerdict {
        pages: pages.len(),
        scanned_pages,
        unreadable_pages,
    })
}

/// Lenient loading logs an object stream that fails, the cap included, and
/// drops it with every object inside, so the load still succeeds. A verdict
/// over that partial document would be a guess, so an object the xref places
/// in an object stream and the load lost is a parse failure.
fn reject_dropped_object_streams(doc: &Document) -> Result<(), ScanError> {
    let lost = doc.reference_table.entries.iter().find(|(id, entry)| {
        matches!(entry, XrefEntry::Compressed { .. }) && !doc.objects.contains_key(&(**id, 0))
    });
    match lost {
        Some((id, _)) => Err(ScanError::Parse(format!(
            "object {id} sits in an object stream that failed to load"
        ))),
        None => Ok(()),
    }
}

type Matrix = [f64; 6];
const IDENTITY: Matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// `m` applied first, then `then` (PDF row-vector convention).
fn mul(m: &Matrix, then: &Matrix) -> Matrix {
    [
        m[0] * then[0] + m[1] * then[2],
        m[0] * then[1] + m[1] * then[3],
        m[2] * then[0] + m[3] * then[2],
        m[2] * then[1] + m[3] * then[3],
        m[4] * then[0] + m[5] * then[2] + then[4],
        m[4] * then[1] + m[5] * then[3] + then[5],
    ]
}

fn apply(m: &Matrix, x: f64, y: f64) -> (f64, f64) {
    (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])
}

/// Area of the unit square under `ctm`, clipped to `[0,w] x [0,h]`
/// (the MediaBox, normalised to the origin).
fn clipped_unit_square_area(ctm: &Matrix, w: f64, h: f64) -> f64 {
    let mut poly = vec![
        apply(ctm, 0.0, 0.0),
        apply(ctm, 1.0, 0.0),
        apply(ctm, 1.0, 1.0),
        apply(ctm, 0.0, 1.0),
    ];
    // Sutherland-Hodgman against each MediaBox edge; `inside` and the
    // intersection coordinate are per axis.
    for (axis, bound, keep_above) in [(0, 0.0, true), (0, w, false), (1, 0.0, true), (1, h, false)]
    {
        let pick = |p: (f64, f64)| if axis == 0 { p.0 } else { p.1 };
        let inside = |p: (f64, f64)| {
            if keep_above {
                pick(p) >= bound
            } else {
                pick(p) <= bound
            }
        };
        let mut out = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (cur, prev) = (poly[i], poly[(i + poly.len() - 1) % poly.len()]);
            if inside(cur) != inside(prev) {
                let t = (bound - pick(prev)) / (pick(cur) - pick(prev));
                out.push((prev.0 + t * (cur.0 - prev.0), prev.1 + t * (cur.1 - prev.1)));
            }
            if inside(cur) {
                out.push(cur);
            }
        }
        poly = out;
        if poly.is_empty() {
            return 0.0;
        }
    }
    let twice: f64 = (0..poly.len())
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum();
    twice.abs() / 2.0
}

/// Inherited page attribute (`MediaBox`, `Resources`), nearest ancestor wins.
fn inherited<'a>(doc: &'a Document, page_id: ObjectId, key: &[u8]) -> Option<&'a Object> {
    let mut id = page_id;
    for _ in 0..MAX_PARENT_HOPS {
        let dict = doc.get_dictionary(id).ok()?;
        if let Ok(v) = dict.get(key) {
            return doc.dereference(v).ok().map(|(_, o)| o);
        }
        id = dict.get(b"Parent").and_then(Object::as_reference).ok()?;
    }
    None
}

/// Smallest zlib stream is 8 bytes (an empty one); a filtered stream longer
/// than that cannot legitimately decode to nothing.
const EMPTY_ZLIB_LEN: usize = 8;

/// Decode one stream under `limit`. lopdf's Flate path swallows corrupt data
/// and returns `Ok` with empty (or truncated) output, so a non-trivial filtered
/// stream that decodes to nothing is reported as a failure here.
fn decode_stream(stream: &Stream, limit: usize) -> Result<Vec<u8>, Unreadable> {
    let data = stream
        .decompressed_content_with_limit(limit)
        .map_err(|e| match e {
            lopdf::Error::Decompress(lopdf::DecompressError::MemoryLimitExceeded { .. }) => {
                Unreadable::Cap
            }
            _ => Unreadable::Decompress,
        })?;
    // A stream that decoded to nothing is corrupt or unsupported data.
    if data.is_empty() && stream.filters().is_ok() && stream.content.len() > EMPTY_ZLIB_LEN {
        return Err(Unreadable::Decompress);
    }
    Ok(data)
}

/// The page's content streams, decompressed and joined with newlines so an
/// operator cannot run into the next stream's first token. Lopdf's own
/// `get_page_content_with_limit` falls back to raw bytes when a stream fails
/// to decode, which would hand garbage to the parser as if it were content;
/// any failure here makes the page unreadable instead.
fn page_content(doc: &Document, page_id: ObjectId, cap: usize) -> Result<Vec<u8>, Unreadable> {
    let mut content = Vec::new();
    for id in doc.get_page_contents(page_id) {
        let stream = doc
            .get_object(id)
            .and_then(Object::as_stream)
            .map_err(|_| Unreadable::Decode)?;
        let remaining = cap.saturating_sub(content.len());
        let data = decode_stream(stream, remaining)?;
        content.extend_from_slice(&data);
        content.push(b'\n');
        if content.len() > cap {
            return Err(Unreadable::Cap);
        }
    }
    Ok(content)
}

/// MediaBox as (lower-left corner, width and height).
fn media_box(doc: &Document, page_id: ObjectId) -> Option<((f64, f64), (f64, f64))> {
    let arr = inherited(doc, page_id, b"MediaBox")?.as_array().ok()?;
    if arr.len() != 4 {
        return None;
    }
    let mut v = [0.0f64; 4];
    for (slot, o) in v.iter_mut().zip(arr) {
        let (_, o) = doc.dereference(o).ok()?;
        *slot = f64::from(o.as_float().ok()?);
    }
    let (w, h) = ((v[2] - v[0]).abs(), (v[3] - v[1]).abs());
    (w > 0.0 && h > 0.0).then_some(((v[0].min(v[2]), v[1].min(v[3])), (w, h)))
}

#[derive(Default)]
struct PageFacts {
    /// Largest fraction of the MediaBox any single image covers.
    max_coverage: f64,
    /// Some text-showing operator ran under a render mode other than 3.
    visible_text: bool,
}

struct Walk<'a> {
    doc: &'a Document,
    /// Decompressed bytes this page may still consume (page + forms).
    budget: Cell<usize>,
    /// MediaBox size and lower-left corner.
    size: (f64, f64),
    origin: (f64, f64),
}

fn page_is_scanned(doc: &Document, page_id: ObjectId, cap: usize) -> Result<bool, Unreadable> {
    let Some((origin, size)) = media_box(doc, page_id) else {
        // No usable MediaBox means no page area to cover, so the page is not
        // scanned; it still counts toward `pages` in the caller's total.
        return Ok(false);
    };
    let content = page_content(doc, page_id, cap)?;
    let walk = Walk {
        doc,
        budget: Cell::new(cap - content.len()),
        size,
        origin,
    };
    let mut facts = PageFacts::default();
    let resources = inherited(doc, page_id, b"Resources").and_then(|o| o.as_dict().ok());
    walk.run(&content, resources, IDENTITY, 0, 0, &mut facts)?;
    Ok(facts.max_coverage >= COVERAGE && !facts.visible_text)
}

impl Walk<'_> {
    /// Interpret one content stream, accumulating image coverage and whether
    /// any text is visible. `render_mode` is inherited by a form from its
    /// caller, as graphics state is.
    fn run(
        &self,
        bytes: &[u8],
        resources: Option<&Dictionary>,
        base_ctm: Matrix,
        render_mode: i64,
        depth: usize,
        facts: &mut PageFacts,
    ) -> Result<(), Unreadable> {
        // Undecodable content yields no evidence; the caller reports the page
        // as unreadable instead of silently calling it not scanned.
        let content = Content::decode(bytes).map_err(|_| Unreadable::Decode)?;
        // (ctm, render mode) pairs saved by `q`.
        let mut stack: Vec<(Matrix, i64)> = Vec::new();
        let (mut ctm, mut mode) = (base_ctm, render_mode);
        for op in &content.operations {
            match op.operator.as_str() {
                "q" => {
                    if stack.len() == MAX_SAVED_STATES {
                        return Err(Unreadable::Depth);
                    }
                    stack.push((ctm, mode));
                }
                "Q" => {
                    if let Some((c, m)) = stack.pop() {
                        (ctm, mode) = (c, m);
                    }
                }
                "cm" => {
                    if let Some(m) = numbers::<6>(&op.operands) {
                        ctm = mul(&m, &ctm);
                    }
                }
                "Tr" => {
                    if let Some(Ok(m)) = op.operands.first().map(|o| o.as_i64()) {
                        mode = m;
                    }
                }
                "Tj" | "TJ" | "'" | "\"" => {
                    if mode != 3 {
                        facts.visible_text = true;
                    }
                }
                "Do" => {
                    let Some(name) = op.operands.first().and_then(|o| o.as_name().ok()) else {
                        continue;
                    };
                    self.paint(name, resources, &ctm, mode, depth, facts)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn paint(
        &self,
        name: &[u8],
        resources: Option<&Dictionary>,
        ctm: &Matrix,
        mode: i64,
        depth: usize,
        facts: &mut PageFacts,
    ) -> Result<(), Unreadable> {
        let doc = self.doc;
        let Some(xobject) = resources
            .and_then(|r| r.get(b"XObject").ok())
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| o.as_dict().ok())
            .and_then(|d| d.get(name).ok())
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| o.as_stream().ok())
        else {
            return Ok(());
        };
        match xobject.dict.get(b"Subtype").and_then(Object::as_name) {
            Ok(b"Image") => {
                // Shift so the MediaBox lower-left corner is the origin.
                let shifted = mul(ctm, &[1.0, 0.0, 0.0, 1.0, -self.origin.0, -self.origin.1]);
                let area = clipped_unit_square_area(&shifted, self.size.0, self.size.1);
                let coverage = area / (self.size.0 * self.size.1);
                facts.max_coverage = facts.max_coverage.max(coverage);
            }
            Ok(b"Form") if depth < MAX_FORM_DEPTH => {
                let matrix = xobject
                    .dict
                    .get(b"Matrix")
                    .ok()
                    .and_then(|o| doc.dereference(o).ok())
                    .and_then(|(_, o)| o.as_array().ok())
                    .and_then(|a| numbers::<6>(a))
                    .unwrap_or(IDENTITY);
                // A form without its own /Resources uses the caller's.
                let own = xobject
                    .dict
                    .get(b"Resources")
                    .ok()
                    .and_then(|o| doc.dereference(o).ok())
                    .and_then(|(_, o)| o.as_dict().ok());
                let bytes = decode_stream(xobject, self.budget.get())?;
                self.budget.set(self.budget.get() - bytes.len());
                self.run(
                    &bytes,
                    own.or(resources),
                    mul(&matrix, ctm),
                    mode,
                    depth + 1,
                    facts,
                )?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn numbers<const N: usize>(operands: &[Object]) -> Option<[f64; N]> {
    if operands.len() != N {
        return None;
    }
    let mut out = [0.0; N];
    for (slot, o) in out.iter_mut().zip(operands) {
        *slot = f64::from(o.as_float().ok()?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_square_clipped_to_page() {
        let full = [612.0, 0.0, 0.0, 792.0, 0.0, 0.0];
        let a = clipped_unit_square_area(&full, 612.0, 792.0);
        assert!((a - 612.0 * 792.0).abs() < 1e-6);
        let half = [612.0, 0.0, 0.0, 396.0, 0.0, 0.0];
        let a = clipped_unit_square_area(&half, 612.0, 792.0);
        assert!((a - 612.0 * 396.0).abs() < 1e-6);
        let off = [10.0, 0.0, 0.0, 10.0, 1000.0, 1000.0];
        assert_eq!(clipped_unit_square_area(&off, 612.0, 792.0), 0.0);
    }

    #[test]
    fn cm_applies_to_the_existing_ctm() {
        let scale = [2.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let shift = [1.0, 0.0, 0.0, 1.0, 5.0, 0.0];
        // Shift then scale: the shift is scaled too.
        assert_eq!(mul(&shift, &scale)[4], 10.0);
    }
}

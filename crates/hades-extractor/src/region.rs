//! The arithmetic behind `RenderRegion`: which pixels of a rendered page a
//! bounding box covers, and how large to render the page so the box comes out
//! near the size the caller asked for.

use std::io::Cursor;

use hades_proto::extraction::BoundingBox;
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, imageops::FilterType};

/// The longest side `RenderRegion` returns, whatever the caller asks for. The
/// same bound a stored crop carries, so a figure shown later is no larger than
/// the one embedded.
pub const REGION_MAX_SIDE: u32 = 1024;

/// Render scale (pixels per point) bounds. Below 1.0 a small box would come out
/// blurred, and above 4.0 the page render alone costs more than it earns.
const MIN_SCALE: f32 = 1.0;
const MAX_SCALE: f32 = 4.0;

/// Decode limits for the page render. docling does not shrink a huge page: it
/// refuses a render past 15,000 px a side (`DOCLING_RS_MAX_RENDER_PIXELS`), which
/// is far more than this module wants to decode. So the bytes are decoded under
/// limits of our own: a page at scale 4.0 of 2,000 pt is 8,000 px, so 8,192
/// admits it and nothing much larger (s28 corrects an earlier comment).
const PAGE_MAX_DECODE_SIDE: u32 = 8192;
const PAGE_MAX_DECODE_ALLOC: u64 = 256 * 1024 * 1024;

/// Why a region could not be cut. Every one is the request's fault, so the
/// service reports them all as INVALID_ARGUMENT.
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum RegionError {
    #[error("the region is empty")]
    Empty,
    #[error("the region lies outside the page")]
    OffPage,
    #[error("the rendered page could not be decoded: {0}")]
    Decode(String),
}

/// The pixel rectangle `(x, y, w, h)` of `bbox` on a page rendered at `scale`
/// pixels per point, clamped to the page. `page_h_px / scale` is the page's
/// height in points, which a BOTTOMLEFT origin needs to flip y. It is taken
/// from the rendered size rather than the PDF's MediaBox because docling
/// renders the CropBox clipped to the MediaBox, with `/Rotate` applied, and
/// the pixels are what we crop.
pub fn crop_rect(
    bbox: &BoundingBox,
    page_w_px: u32,
    page_h_px: u32,
    scale: f32,
) -> Result<(u32, u32, u32, u32), RegionError> {
    let values = [bbox.l, bbox.t, bbox.r, bbox.b, scale];
    if values.iter().any(|v| !v.is_finite()) || scale <= 0.0 {
        return Err(RegionError::Empty);
    }
    let (x_a, x_b) = (f64::from(bbox.l), f64::from(bbox.r));
    let (y_a, y_b) = (f64::from(bbox.t), f64::from(bbox.b));
    if x_a == x_b || y_a == y_b {
        return Err(RegionError::Empty);
    }
    let scale = f64::from(scale);
    let page_h_pt = f64::from(page_h_px) / scale;
    let to_top_px = |y: f64| {
        if bbox.coord_origin.eq_ignore_ascii_case("BOTTOMLEFT") {
            (page_h_pt - y) * scale
        } else {
            y * scale
        }
    };
    let (x0, x1) = (x_a.min(x_b) * scale, x_a.max(x_b) * scale);
    let (ya, yb) = (to_top_px(y_a), to_top_px(y_b));
    let (y0, y1) = (ya.min(yb), ya.max(yb));
    let clamp = |v: f64, max: u32| v.round().clamp(0.0, f64::from(max));
    let (x0, x1) = (clamp(x0, page_w_px), clamp(x1, page_w_px));
    let (y0, y1) = (clamp(y0, page_h_px), clamp(y1, page_h_px));
    if x1 - x0 < 1.0 || y1 - y0 < 1.0 {
        return Err(RegionError::OffPage);
    }
    Ok((x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
}

/// The scale to render the page at so the box's long side lands near
/// `min(max_side, 1024)` pixels. `max_side` 0 means 1024.
pub fn render_scale(bbox: &BoundingBox, max_side: u32) -> f32 {
    let target = effective_max_side(max_side) as f32;
    let long = (bbox.r - bbox.l).abs().max((bbox.t - bbox.b).abs());
    if !long.is_finite() || long <= 0.0 {
        return MAX_SCALE;
    }
    (target / long).clamp(MIN_SCALE, MAX_SCALE)
}

/// What a request's `max_side` means: 0 is 1024, and 1024 is the ceiling.
pub fn effective_max_side(max_side: u32) -> u32 {
    if max_side == 0 {
        REGION_MAX_SIDE
    } else {
        max_side.min(REGION_MAX_SIDE)
    }
}

/// Decode a rendered page, cut `bbox` out of it, scale the cut so its long side
/// is at most `target`, and encode PNG. Returns the bytes and the final size.
pub fn crop_and_encode(
    page_png: &[u8],
    bbox: &BoundingBox,
    scale: f32,
    target: u32,
) -> Result<(Vec<u8>, u32, u32), RegionError> {
    let decode = |e: image::ImageError| RegionError::Decode(e.to_string());
    let mut decoder = ImageReader::new(Cursor::new(page_png))
        .with_guessed_format()
        .map_err(|e| RegionError::Decode(e.to_string()))?
        .into_decoder()
        .map_err(decode)?;
    // The render comes from an untrusted document, so decode under limits.
    // `reserve` charges the decoded size against them, as `decode` would.
    let mut limits = Limits::default();
    limits.max_image_width = Some(PAGE_MAX_DECODE_SIDE);
    limits.max_image_height = Some(PAGE_MAX_DECODE_SIDE);
    limits.max_alloc = Some(PAGE_MAX_DECODE_ALLOC);
    limits.reserve(decoder.total_bytes()).map_err(decode)?;
    decoder.set_limits(limits).map_err(decode)?;
    let page = DynamicImage::from_decoder(decoder).map_err(decode)?;

    let (x, y, w, h) = crop_rect(bbox, page.width(), page.height(), scale)?;
    let mut cut = page.crop_imm(x, y, w, h);
    if cut.width().max(cut.height()) > target {
        // Lanczos3 as for stored crops: cheaper filters alias on a 3x shrink.
        cut = cut.resize(target, target, FilterType::Lanczos3);
    }
    let mut out = Cursor::new(Vec::new());
    cut.write_to(&mut out, image::ImageFormat::Png)
        .map_err(decode)?;
    Ok((out.into_inner(), cut.width(), cut.height()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hades_proto::extraction::BoundingBox;

    fn bbox(l: f32, t: f32, r: f32, b: f32, origin: &str) -> BoundingBox {
        BoundingBox {
            l,
            t,
            r,
            b,
            coord_origin: origin.into(),
        }
    }

    /// A 612x792 pt page rendered at scale 2.0.
    const W: u32 = 1224;
    const H: u32 = 1584;

    #[test]
    fn crop_rect_handles_both_origins() {
        let bl = bbox(72.0, 720.0, 272.0, 520.0, "BOTTOMLEFT");
        assert_eq!(crop_rect(&bl, W, H, 2.0).unwrap(), (144, 144, 400, 400));
        let tl = bbox(72.0, 72.0, 272.0, 272.0, "TOPLEFT");
        assert_eq!(crop_rect(&tl, W, H, 2.0).unwrap(), (144, 144, 400, 400));
    }

    #[test]
    fn crop_rect_rejects_empty_and_clamps_partial_boxes() {
        let empty = bbox(72.0, 72.0, 72.0, 272.0, "TOPLEFT");
        assert!(crop_rect(&empty, W, H, 2.0).is_err());
        let off = bbox(700.0, 72.0, 800.0, 272.0, "TOPLEFT");
        assert!(crop_rect(&off, W, H, 2.0).is_err());
        let partial = bbox(512.0, 72.0, 662.0, 172.0, "TOPLEFT");
        // 50 pt past the right edge: x runs 1024..1224, 100 px of it lost.
        assert_eq!(
            crop_rect(&partial, W, H, 2.0).unwrap(),
            (1024, 144, 200, 200)
        );
    }

    #[test]
    fn render_scale_targets_the_long_side() {
        let wide = bbox(0.0, 100.0, 200.0, 0.0, "BOTTOMLEFT");
        assert_eq!(render_scale(&wide, 1024), 4.0);
        let big = bbox(0.0, 300.0, 600.0, 0.0, "BOTTOMLEFT");
        assert!((render_scale(&big, 1024) - 1.7067).abs() < 1e-3);
        // 0 means 1024, and nothing asks for more than 1024.
        assert_eq!(render_scale(&big, 0), render_scale(&big, 1024));
        assert_eq!(render_scale(&big, 9999), render_scale(&big, 1024));
    }
}

//! Figures: a picture stored as its own row with its own image vector (s15/g6).
//!
//! The database keeps a description of the picture and a pointer to its
//! source, never the pixels (owner decision, g6 design). What lives here is the
//! pure half: decoding and scaling an image file for the embedder, and shaping
//! the `figures` / `figure_embeddings` rows. The pipeline does the I/O.

use std::io::Cursor;

use hades_proto::extraction::ImageRef;
use image::{DynamicImage, ImageFormat, ImageReader, imageops::FilterType};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::db::collections::CollectionProfile;
use crate::db::keys;

/// Longest side, in pixels, of the image sent to the embedder.
///
/// Vision tokens grow with pixel count, and the embedder shares a 16 GB card
/// with 32k-token text (g6 constraints). The service scales again on its side;
/// scaling here as well keeps the request body small.
pub const EMBED_MAX_SIDE: u32 = 1024;

/// Why a picture could not be turned into a figure.
#[derive(Debug, thiserror::Error)]
pub enum FigureError {
    /// The bytes are not an image any enabled decoder can read. The pipeline
    /// wraps this with the file's path, so the failure names the file.
    #[error("not a decodable image: {0}")]
    Undecodable(String),
}

/// An image file ready to embed, with the facts a `figures` row records about
/// its source.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    /// PNG of the source, scaled to at most [`EMBED_MAX_SIDE`] on its long side.
    pub embed_png: Vec<u8>,
    /// MIME type of the source format (not of `embed_png`).
    pub mime_type: &'static str,
    /// Source width in pixels.
    pub width: u32,
    /// Source height in pixels.
    pub height: u32,
    /// Lowercase hex SHA-256 of the source bytes. Taken over the file, not the
    /// scaled PNG, so `db_figure` can re-hash the file and tell whether it
    /// changed since ingest (s15 controller ruling).
    pub sha256: String,
}

/// Decode `bytes`, scale to a long side of at most [`EMBED_MAX_SIDE`], and
/// re-encode as PNG.
///
/// Decoding goes through the `image` crate's default limits, which cap the
/// allocation a hostile header can ask for.
pub fn prepare_image(bytes: &[u8]) -> Result<PreparedImage, FigureError> {
    let undecodable = |e: &dyn std::fmt::Display| FigureError::Undecodable(e.to_string());
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| undecodable(&e))?;
    let format = reader
        .format()
        .ok_or_else(|| FigureError::Undecodable("unrecognised image format".into()))?;
    let decoded = reader.decode().map_err(|e| undecodable(&e))?;
    let (width, height) = (decoded.width(), decoded.height());

    let scaled = if width.max(height) > EMBED_MAX_SIDE {
        // `resize` keeps the aspect ratio inside the bound. Lanczos3 because a
        // downscale by 3x or more aliases badly with the cheaper filters.
        decoded.resize(EMBED_MAX_SIDE, EMBED_MAX_SIDE, FilterType::Lanczos3)
    } else {
        decoded
    };
    // PNG cannot carry every decoded colour type (a float TIFF decodes to
    // Rgb32F), so normalise to 8-bit first. Depth beyond 8 bits adds nothing
    // to an embedding.
    let scaled = if scaled.color().has_alpha() {
        DynamicImage::ImageRgba8(scaled.into_rgba8())
    } else {
        DynamicImage::ImageRgb8(scaled.into_rgb8())
    };
    let mut embed_png = Cursor::new(Vec::new());
    scaled
        .write_to(&mut embed_png, ImageFormat::Png)
        .map_err(|e| undecodable(&e))?;

    Ok(PreparedImage {
        embed_png: embed_png.into_inner(),
        mime_type: format.to_mime_type(),
        width,
        height,
        sha256: keys::hex_digest(&Sha256::digest(bytes)),
    })
}

/// The `figures` row and the `figure_embeddings` row for a whole image file.
///
/// Exactly the design's section-4 fields: a `file` figure has no `page_no`,
/// `bbox` or `chunk_key`, because the file is the figure. The text fields come
/// from the extractor's picture when it reported one, and are left out when
/// empty so a reader sees "absent" rather than an empty string that looks like
/// an answer.
pub fn file_figure_rows(
    profile: &CollectionProfile,
    doc_key: &str,
    image: &PreparedImage,
    picture: Option<&ImageRef>,
    vector: &[f32],
    model: &str,
    dimension: u32,
) -> (Value, Value) {
    let figure_key = keys::figure_key(doc_key, 0);
    let mut figure = json!({
        "_key": figure_key,
        "kind": "file",
        "index": 0,
        "image_sha256": image.sha256,
        "width": image.width,
        "height": image.height,
        "mime_type": image.mime_type,
    });
    if let Some(picture) = picture {
        for (field, text) in [
            ("caption", &picture.caption),
            ("ocr_text", &picture.ocr_text),
        ] {
            if !text.is_empty() {
                figure[field] = json!(text);
            }
        }
        if !picture.class_name.is_empty() {
            figure["class_name"] = json!(picture.class_name);
            figure["class_confidence"] = json!(picture.class_confidence);
        }
    }
    // The profile's foreign key, the same field chunk rows carry and the
    // overwrite delete filters on, so a re-ingest finds these rows (#165).
    figure[profile.foreign_key] = json!(doc_key);

    let mut embedding = json!({
        "_key": keys::figure_embedding_key(&figure_key),
        "figure_key": figure_key,
        "embedding": vector,
        "model": model,
        "dimension": dimension,
    });
    embedding[profile.foreign_key] = json!(doc_key);
    (figure, embedding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::collections::CollectionProfile;
    use hades_proto::extraction::ImageRef;
    use sha2::{Digest, Sha256};

    fn png(width: u32, height: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(width, height, image::Rgb([200, 40, 10]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    fn dims(bytes: &[u8]) -> (u32, u32) {
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png).unwrap();
        (img.width(), img.height())
    }

    #[test]
    fn prepare_image_scales_the_long_side_to_1024() {
        let source = png(3000, 1000);
        let prepared = prepare_image(&source).unwrap();
        assert_eq!(dims(&prepared.embed_png), (1024, 341));
        assert_eq!((prepared.width, prepared.height), (3000, 1000));
        assert_eq!(prepared.mime_type, "image/png");
        let expected: String = Sha256::digest(&source)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(prepared.sha256, expected, "hash is over the source bytes");
    }

    #[test]
    fn prepare_image_leaves_a_small_image_its_size() {
        let prepared = prepare_image(&png(300, 200)).unwrap();
        assert_eq!(dims(&prepared.embed_png), (300, 200));
        assert_eq!((prepared.width, prepared.height), (300, 200));
    }

    #[test]
    fn prepare_image_reports_the_source_format() {
        let img = image::RgbImage::from_pixel(40, 30, image::Rgb([1, 2, 3]));
        let mut jpeg = std::io::Cursor::new(Vec::new());
        img.write_to(&mut jpeg, image::ImageFormat::Jpeg).unwrap();
        let prepared = prepare_image(jpeg.get_ref()).unwrap();
        assert_eq!(prepared.mime_type, "image/jpeg");
        // What is embedded is always PNG, whatever the source was.
        assert_eq!(dims(&prepared.embed_png), (40, 30));
    }

    #[test]
    fn prepare_image_refuses_bytes_that_are_not_an_image() {
        let err = prepare_image(b"not a png").unwrap_err();
        assert!(matches!(err, FigureError::Undecodable(_)), "{err:?}");
    }

    #[test]
    fn file_figure_rows_carry_the_spec_fields() {
        let profile = CollectionProfile::get("default").unwrap();
        let prepared = prepare_image(&png(10, 20)).unwrap();
        let (figure, embedding) = file_figure_rows(
            profile,
            "doc",
            &prepared,
            None,
            &[0.5, 0.25],
            "served-model",
            2,
        );
        assert_eq!(figure["_key"], "doc_fig_0");
        assert_eq!(figure["parent_key"], "doc");
        assert_eq!(figure["kind"], "file");
        assert_eq!(figure["index"], 0);
        assert_eq!(figure["image_sha256"], prepared.sha256.as_str());
        assert_eq!(figure["width"], 10);
        assert_eq!(figure["height"], 20);
        assert_eq!(figure["mime_type"], "image/png");
        for absent in [
            "page_no",
            "bbox",
            "chunk_key",
            "class_name",
            "class_confidence",
            "caption",
            "ocr_text",
        ] {
            assert!(figure.get(absent).is_none(), "{absent} must be absent");
        }
        assert_eq!(embedding["_key"], "doc_fig_0_emb");
        assert_eq!(embedding["figure_key"], "doc_fig_0");
        assert_eq!(embedding["parent_key"], "doc");
        assert_eq!(embedding["embedding"], serde_json::json!([0.5, 0.25]));
        assert_eq!(embedding["model"], "served-model");
        assert_eq!(embedding["dimension"], 2);
        let mut fields: Vec<&str> = embedding
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        fields.sort_unstable();
        assert_eq!(
            fields,
            [
                "_key",
                "dimension",
                "embedding",
                "figure_key",
                "model",
                "parent_key"
            ]
        );
    }

    #[test]
    fn file_figure_rows_take_text_fields_from_the_picture() {
        let profile = CollectionProfile::get("default").unwrap();
        let prepared = prepare_image(&png(10, 10)).unwrap();
        let picture = ImageRef {
            caption: "Figure 1".into(),
            class_name: "bar_chart".into(),
            class_confidence: 0.75,
            ocr_text: "Quarterly revenue".into(),
            page_no: 1,
            bbox: Some(hades_proto::extraction::BoundingBox::default()),
            ..Default::default()
        };
        let (figure, _) =
            file_figure_rows(profile, "doc", &prepared, Some(&picture), &[1.0], "m", 1);
        assert_eq!(figure["caption"], "Figure 1");
        assert_eq!(figure["class_name"], "bar_chart");
        assert_eq!(figure["class_confidence"], 0.75);
        assert_eq!(figure["ocr_text"], "Quarterly revenue");
        // A whole file is the figure: its place on a page means nothing.
        assert!(figure.get("page_no").is_none());
        assert!(figure.get("bbox").is_none());
    }
}

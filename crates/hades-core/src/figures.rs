//! Figures: a picture stored as its own row with its own image vector (s15/g6).
//!
//! The database keeps a description of the picture and a pointer to its
//! source, never the pixels (owner decision, g6 design). What lives here is the
//! pure half: decoding and scaling an image file for the embedder, and shaping
//! the `figures` / `figure_embeddings` rows. The pipeline does the I/O.
//!
//! [`fetch_file_figure`] is the read side of `db_figure`: it reads one stored
//! picture back from its source file, inside the folders the transport allows.

use std::io::{Cursor, Read};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Component, Path, PathBuf};

use hades_proto::extraction::ImageRef;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, imageops::FilterType};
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
    /// Width in pixels of the source once turned upright by its EXIF
    /// orientation, so it describes the picture as embedded and as
    /// `db_figure` shows it, not as the sensor stored it.
    pub width: u32,
    /// Height in pixels, upright as [`Self::width`] is.
    pub height: u32,
    /// Lowercase hex SHA-256 of the source bytes. Taken over the file, not the
    /// scaled PNG, so `db_figure` can re-hash the file and tell whether it
    /// changed since ingest (s15 controller ruling).
    pub sha256: String,
}

#[cfg(test)]
thread_local! {
    /// How many times [`prepare_image_off_executor`] was called on this thread, so a test can see
    /// when pictures are prepared relative to the requests that send them
    /// (PR 278 review). A `#[tokio::test]` runs on one thread, mock included.
    pub(crate) static PREPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// [`prepare_image`] on the blocking pool, where a decode and re-encode
/// cannot hold a runtime thread (s28). A worker that fails is reported as an
/// undecodable picture: it is skipped, never a failed document.
pub async fn prepare_image_off_executor(bytes: Vec<u8>) -> Result<PreparedImage, FigureError> {
    // Counted here, on the caller's thread, since the work runs on another.
    #[cfg(test)]
    PREPARED.with(|n| n.set(n.get() + 1));
    tokio::task::spawn_blocking(move || prepare_image(&bytes))
        .await
        .unwrap_or_else(|e| {
            Err(FigureError::Undecodable(format!(
                "the picture worker failed: {e}"
            )))
        })
}

/// Decode `bytes` upright, scale to a long side of at most
/// [`EMBED_MAX_SIDE`], and re-encode as PNG.
///
/// The decode is [`decode_upright`], the one `db_figure` uses, so a phone
/// portrait photo is embedded the way it is shown rather than on its side,
/// under the same allocation limits.
pub fn prepare_image(bytes: &[u8]) -> Result<PreparedImage, FigureError> {
    let undecodable = |e: &dyn std::fmt::Display| FigureError::Undecodable(e.to_string());
    let (decoded, format) = decode_upright(bytes).map_err(FigureError::Undecodable)?;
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

/// Most figures one document stores. A scanned book can report thousands of
/// pictures, and each costs an image embedding, so the rest are skipped and
/// counted rather than failing the document (s16).
pub const MAX_DOCUMENT_FIGURES: usize = 100;

/// Whether a picture inside a document is worth storing as a figure.
///
/// Logos and signatures are decoration, not content a reader searches for. A
/// picture with no crop bytes cannot be embedded: the extractor leaves `image`
/// empty when a crop failed to decode or the response's byte budget ran out.
pub fn keep_picture(img: &ImageRef) -> bool {
    skip_reason(img).is_none()
}

/// Why [`keep_picture`] leaves a picture out, as `figures_skipped_reasons`
/// names it: `logo_or_signature` or `no_crop`. `None` for one it keeps (s28).
pub fn skip_reason(img: &ImageRef) -> Option<&'static str> {
    if matches!(img.class_name.as_str(), "logo" | "signature") {
        Some("logo_or_signature")
    } else if img.image.is_empty() {
        Some("no_crop")
    } else {
        None
    }
}

/// The `chunk_index` of the chunk holding byte `offset` of the document text,
/// or `None` when the offset is unknown (negative) or past the text.
///
/// Chunks may overlap or leave gaps where the chunker dropped whitespace, so
/// the first chunk that contains the offset wins, and an offset in a gap goes
/// to the chunk before it. The end of the text belongs to the last chunk,
/// because a placeholder that closes the document still sits in a passage.
/// The returned value is the stored `chunk_index`, which is what
/// `keys::chunk_key` names, not the position in `chunks`.
pub fn chunk_for_offset(chunks: &[crate::chunking::TextChunk], offset: i64) -> Option<usize> {
    let offset = usize::try_from(offset).ok()?;
    if offset > chunks.iter().map(|c| c.end_char).max()? {
        return None;
    }
    chunks
        .iter()
        .find(|c| c.start_char <= offset && offset < c.end_char)
        .or_else(|| {
            chunks
                .iter()
                .filter(|c| c.start_char <= offset)
                .max_by_key(|c| c.start_char)
        })
        .or_else(|| chunks.iter().min_by_key(|c| c.start_char))
        .map(|c| c.chunk_index)
}

/// The `figures` and `figure_embeddings` rows for the pictures inside a
/// document, in picture order.
///
/// `prepared` lines up with `images`, with `None` for a picture that was
/// skipped. `vectors` has one entry per `Some`, in order. A figure's index
/// counts stored figures, so a skipped picture leaves no gap in the keys.
/// Callers add the profile's foreign key to both rows, as `store` does for
/// chunks, so the overwrite delete finds them.
///
/// `image_sha256` is of the crop the extractor sent. `width`, `height` and
/// `mime_type` describe it after `prepare_image`. `page_no` and `bbox` are what
/// `db_figure` renders the picture from, so they are left out when the
/// extractor reported none. `chunk_key` is left out when the picture's offset
/// is unknown.
pub fn document_figure_rows(
    doc_key: &str,
    images: &[ImageRef],
    chunks: &[crate::chunking::TextChunk],
    prepared: &[Option<PreparedImage>],
    vectors: &[Vec<f32>],
    model: &str,
) -> Vec<(Value, Value)> {
    let mut vectors = vectors.iter();
    let mut rows = Vec::new();
    for (picture, image) in images.iter().zip(prepared) {
        let Some(image) = image else { continue };
        let Some(vector) = vectors.next() else { break };
        let index = rows.len();
        let figure_key = keys::figure_key(doc_key, index);
        let mut figure = json!({
            "_key": figure_key,
            "kind": "figure",
            "index": index,
            "image_sha256": image.sha256,
            "width": image.width,
            "height": image.height,
            "mime_type": image.mime_type,
        });
        if picture.page_no > 0 {
            figure["page_no"] = json!(picture.page_no);
        }
        if let Some(b) = &picture.bbox {
            figure["bbox"] = json!({
                "l": b.l, "t": b.t, "r": b.r, "b": b.b,
                "coord_origin": b.coord_origin,
            });
        }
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
        if let Some(chunk_index) = chunk_for_offset(chunks, picture.text_offset) {
            figure["chunk_key"] = json!(keys::chunk_key(doc_key, chunk_index));
        }
        let embedding = json!({
            "_key": keys::figure_embedding_key(&figure_key),
            "figure_key": figure_key,
            "embedding": vector,
            "model": model,
            "dimension": vector.len(),
        });
        rows.push((figure, embedding));
    }
    rows
}

// ---------------------------------------------------------------------------
// db_figure: one picture, read fresh from its source file (design section 8)
// ---------------------------------------------------------------------------

/// Longest side, in pixels, of the picture `db_figure` returns.
///
/// The same bound as [`EMBED_MAX_SIDE`], and both sides decode through
/// `decode_upright`, so the agent sees the picture at the size and the way up
/// it was embedded. Only the encoding differs (JPEG, with any transparency
/// drawn over white). 1,024 px keeps a typical photo far under the response
/// cap.
pub const RETURN_MAX_SIDE: u32 = 1024;

/// JPEG quality of the returned picture.
///
/// 85 is the usual point past which a photo's file size climbs fast for
/// little visible gain. An agent reads the picture, it does not print it.
pub const RETURN_JPEG_QUALITY: u8 = 85;

/// Largest base64 picture `db_figure` returns in production.
///
/// The MCP endpoint refuses any tool result over 2 MiB (`MAX_RESPONSE` in
/// `hades-cli/src/commands/mcp_server.rs`). The result holds the base64 image
/// block plus a text block with the envelope (figure key, `source_rel`,
/// dimensions, a timestamp), and JSON framing around both. 64 KiB of headroom
/// covers that text block many times over even with a long `source_rel`
/// (paths are at most 4 KiB on Linux), so the picture may use the rest. The
/// MCP server asserts this relation at compile time.
pub const FIGURE_BASE64_BUDGET: usize = 2 * 1024 * 1024 - 64 * 1024;

/// Largest source file `db_figure` will read.
///
/// The read happens before the hash check, so without a bound one stored path
/// to a huge file would pull it whole into the daemon's memory. Ingest
/// accepted the file, and the embedder refuses images over 50 MP, so a real
/// figure is far below this (an uncompressed 50 MP RGB TIFF is 150 MB).
pub const MAX_SOURCE_BYTES: u64 = 256 * 1024 * 1024;

/// Which folders `db_figure` may read a source file from.
///
/// Set by the transport (`service::handle_request`, from the connection
/// policy), never by request bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttachScope {
    /// Any path. Only a local admin connection with no attach roots named
    /// gets this: the same operator could read the file with the CLI.
    Unrestricted,
    /// Only paths that canonicalize to somewhere inside one of these.
    Roots(Vec<PathBuf>),
    /// The same, on an endpoint that keeps users' files (g13 step 2). Of
    /// `closed`, the folder that holds them all, only `own` is readable, also
    /// when a root is a link that leads into it.
    RootsAround {
        roots: Vec<PathBuf>,
        closed: PathBuf,
        /// This user's folder, a path below `closed`. It may not exist yet.
        own: Option<PathBuf>,
    },
}

impl Default for AttachScope {
    /// No roots, so a scope nobody set permits nothing.
    fn default() -> Self {
        Self::Roots(Vec::new())
    }
}

/// A picture ready to return: JPEG bytes and their dimensions.
#[derive(Debug, Clone)]
pub struct FetchedFigure {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Why `db_figure` returns no picture. Never a wrong picture instead.
///
/// No variant carries the source path, because the reason goes to network
/// agents, which see `source_rel` only.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FigureRefusal {
    /// The source path does not resolve under an attach root.
    #[error("the source does not resolve under an attach root")]
    OutsideAttachRoot,
    /// The file's bytes no longer hash to the stored `image_sha256`.
    #[error("the file changed since it was ingested")]
    Changed,
    /// The file is unchanged, but converting it again no longer yields a
    /// crop with the stored `image_sha256`: the extractor's decode or encode
    /// changed since ingest. Reported as `changed`, since the stored figure
    /// no longer matches its source either way (s28).
    #[error("the file no longer yields this picture")]
    PictureNotYielded,
    /// The picture cannot be produced; the detail says why.
    #[error("{0}")]
    Unavailable(String),
    /// The file is gone.
    #[error("the source file is gone")]
    Missing,
    /// The scaled picture would still pass the response cap, or the source
    /// is past [`MAX_SOURCE_BYTES`].
    #[error("the picture is too large to return")]
    TooLarge,
}

impl FigureRefusal {
    /// The reason as the stable string agents match on (design section 8).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OutsideAttachRoot => "outside_attach_root",
            Self::Changed | Self::PictureNotYielded => "changed",
            Self::Unavailable(_) => "unavailable",
            Self::Missing => "missing",
            Self::TooLarge => "too_large",
        }
    }
}

/// Read a `file` figure from `source_path`, check it is the file that was
/// ingested, and return it as a JPEG at most [`RETURN_MAX_SIDE`] on its long
/// side, whose base64 fits `max_base64_bytes`.
///
/// The checks run in an order that never reads outside the roots: resolve the
/// path, check it against the scope, check it exists, then read and hash the
/// raw bytes (not the decoded image, which is what ingest hashed), then
/// decode, scale and encode. All of it is blocking file and CPU work, so it
/// runs on the blocking pool.
pub async fn fetch_file_figure(
    source_path: &Path,
    expected_sha256: &str,
    scope: &AttachScope,
    max_base64_bytes: usize,
) -> Result<FetchedFigure, FigureRefusal> {
    let permit = fetch_slot().await?;
    let source_path = source_path.to_path_buf();
    let expected = expected_sha256.to_string();
    let scope = scope.clone();
    tokio::task::spawn_blocking(move || {
        // The permit lives as long as the decode, not as long as this future.
        // A request timeout drops the future, but the blocking work runs on to
        // the end, and its memory must still count against the two slots.
        let _permit = permit;
        fetch_file_figure_blocking(&source_path, &expected, &scope, max_base64_bytes)
    })
    .await
    .unwrap_or_else(|e| {
        Err(FigureRefusal::Unavailable(format!(
            "the picture worker failed: {e}"
        )))
    })
}

/// Wait for one of the two process-wide figure slots.
///
/// A decode may allocate up to the `image` crate's default 512 MiB limit,
/// and the MCP endpoint admits 64 calls at once, so unbounded fetches of
/// one large picture could hold tens of GiB. Two at a time keeps the worst
/// case near 1 GiB. Later callers wait, inside the request timeout. Both the
/// `file` and the PDF path take a slot, so the bound holds across them.
async fn fetch_slot() -> Result<tokio::sync::SemaphorePermit<'static>, FigureRefusal> {
    FETCHES
        .acquire()
        .await
        .map_err(|_| FigureRefusal::Unavailable("the picture worker is closed".into()))
}

static FETCHES: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);

/// Occupy every fetch slot until the returned permits drop, so a test can
/// make the next fetch wait for one.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub async fn hold_fetch_slots_for_test() -> tokio::sync::SemaphorePermit<'static> {
    FETCHES
        .acquire_many(2)
        .await
        .expect("slots are never closed")
}

/// How long to wait for a connection to the extractor before calling the
/// figure unavailable. The client's own connect timeout is 10 s, which would
/// eat a third of the render wait ([`render_wait`], at most 30 s) before any
/// render started.
const EXTRACTOR_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Render a figure inside a PDF through the extractor and return it as a JPEG
/// at most [`RETURN_MAX_SIDE`] on its long side, whose base64 fits
/// `max_base64_bytes`.
///
/// The scope check runs before anything is sent, so a path outside the roots
/// never reaches the extractor. `content_hash` goes to the extractor as
/// `expected_sha256`: it hashes the bytes it reads and refuses a file that no
/// longer matches, which is what keeps this from drawing a region of a changed
/// PDF. `client` is built by the caller from `extraction.service.socket`.
///
/// Every extractor failure other than a missing file or a changed one is
/// `unavailable`: the agent can do nothing about a busy or absent service, and
/// the refusal text never carries the path.
pub async fn fetch_document_figure(
    client: &crate::persephone::extraction::ExtractionClient,
    source_path: &Path,
    scope: &AttachScope,
    content_hash: &str,
    page_no: u32,
    bbox: crate::persephone::extraction::BoundingBox,
    max_base64_bytes: usize,
) -> Result<FetchedFigure, FigureRefusal> {
    use crate::persephone::extraction::{ExtractionError, RegionRequest};

    let (resolved, exists) = resolve_in_scope_off_executor(source_path, scope).await?;
    if !exists {
        return Err(FigureRefusal::Missing);
    }
    let wait = render_wait()?;
    // One deadline for the render and the wait for a decode slot after it.
    // `wait` already leaves a margin below the request deadline; a slot wait
    // outside it let the outer timeout answer INTERNAL when both slots were
    // busy (PR 278 review).
    let deadline = tokio::time::Instant::now() + wait;
    // No fetch slot is held while waiting on the extractor. The slots bound
    // the daemon's decode memory, and the extractor bounds its own load, but
    // it admits a render and then queues it for a worker, so a busy one holds
    // the call for minutes. Two such calls would have starved every fetch,
    // `file` figures included. The wait has its own deadline instead. Giving
    // up drops the call, and the extractor then frees the queued render's
    // admission, so a render nobody waits for holds no slot there either.
    let rendered = tokio::time::timeout_at(
        deadline,
        client.render_region(RegionRequest {
            file_path: resolved,
            page_no,
            bbox,
            max_side: RETURN_MAX_SIDE,
            expected_sha256: content_hash.to_string(),
        }),
    )
    .await
    .map_err(|_| FigureRefusal::Unavailable("the extraction service is busy".into()))?
    .map_err(|e| match e {
        ExtractionError::RegionChanged => FigureRefusal::Changed,
        ExtractionError::RegionMissing => FigureRefusal::Missing,
        // The extractor's text says which part of the request it refused. It
        // reaches the agent, so it is cut to a line (s28).
        ExtractionError::RegionInvalid(why) => FigureRefusal::Unavailable(format!(
            "the region cannot be rendered: {}",
            bounded_reason(&why)
        )),
        // The detail of a transport or status error can name the socket
        // or the path, so only the fact goes to the agent.
        other => {
            tracing::warn!(error = %other, "render_region failed");
            FigureRefusal::Unavailable("the extraction service could not render it".into())
        }
    })?;
    // Decode and re-encode on the blocking pool, holding the slot until done.
    let permit = tokio::time::timeout_at(deadline, fetch_slot())
        .await
        .map_err(|_| FigureRefusal::Unavailable("the picture workers are busy".into()))??;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let (image, _) = decode_upright(&rendered.png)
            .map_err(|e| FigureRefusal::Unavailable(format!("cannot decode the render: {e}")))?;
        encode_return_jpeg(image, max_base64_bytes)
    })
    .await
    .unwrap_or_else(|e| {
        Err(FigureRefusal::Unavailable(format!(
            "the picture worker failed: {e}"
        )))
    })
}

/// Open a picture stored from inside a document that records no page or
/// region to render: a DOCX, PPTX, HTML file or archive (s28).
///
/// The source file is checked against `content_hash` first, then converted
/// again, asking the extractor for only the crop whose SHA-256 is
/// `image_sha256`. The match is checked here as well, because an extractor
/// built before s28 ignores the request and sends every crop. A source whose
/// picture no longer hashes the same is `changed`, never a different picture.
///
/// The conversion is the whole document's, so it shares the render's wait:
/// a large deck or a busy extractor is `unavailable` inside the request
/// deadline. The extractor admits it as figure work, against the render cap
/// rather than an ingest's, and frees it if the call is dropped while queued.
/// A conversion that has started runs to its end.
pub async fn fetch_embedded_figure(
    extractor_socket: &str,
    source_path: &Path,
    scope: &AttachScope,
    content_hash: &str,
    image_sha256: &str,
    max_base64_bytes: usize,
) -> Result<FetchedFigure, FigureRefusal> {
    use crate::persephone::extraction::ExtractOptions;

    let (resolved, exists) = resolve_in_scope_off_executor(source_path, scope).await?;
    if !exists {
        return Err(FigureRefusal::Missing);
    }
    let wait = render_wait()?;
    let deadline = tokio::time::Instant::now() + wait;
    let busy = || FigureRefusal::Unavailable("the extraction service is busy".into());
    // The hash takes a fetch slot, held on the blocking thread until the read
    // ends, so concurrent opens of a large document stream it two at a time
    // at most, and it stops reading at the deadline (PR 283 review).
    let permit = tokio::time::timeout_at(deadline, fetch_slot())
        .await
        .map_err(|_| FigureRefusal::Unavailable("the picture workers are busy".into()))??;
    // RenderRegion checks the file's hash next to the bytes it reads. Extract
    // has no such check, so the file is hashed here before it is converted.
    // The extractor opens the path again, so a file swapped in between would
    // be converted in its place. That cannot show anything new: the only
    // bytes returned are a crop whose SHA-256 is the stored `image_sha256`,
    // checked below, so a swap yields the stored picture or `changed` (s28
    // security review). Who can swap a file there is said in
    // `fetch_file_figure_blocking`.
    let to_hash = resolved.clone();
    let read_until = deadline.into_std();
    let hashed = tokio::time::timeout_at(
        deadline,
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            hash_source(&to_hash, read_until)
        }),
    )
    .await
    .map_err(|_| FigureRefusal::Unavailable("reading the source took too long".into()))?
    .unwrap_or_else(|e| {
        Err(FigureRefusal::Unavailable(format!(
            "the picture worker failed: {e}"
        )))
    })?;
    if !hashed.eq_ignore_ascii_case(content_hash) {
        return Err(FigureRefusal::Changed);
    }
    // Only now is the extractor contacted, so an edited file is `changed`
    // even while the extractor is down (PR 283 review).
    let client = connect_extractor(extractor_socket).await?;
    // No fetch slot is held while the extractor works, as for a render: the
    // extractor bounds this work with its render cap (s28 final review).
    let extracted = tokio::time::timeout_at(
        deadline,
        client.extract_file(
            &resolved,
            ExtractOptions {
                extract_images: true,
                include_image_bytes: true,
                only_image_sha256: Some(image_sha256.to_ascii_lowercase()),
                ..ExtractOptions::default()
            },
        ),
    )
    .await
    .map_err(|_| busy())?
    .map_err(|e| {
        // The detail of a transport or status error can name the socket or
        // the path, so only the fact goes to the agent.
        tracing::warn!(error = %e, "extract for db.figure failed");
        FigureRefusal::Unavailable("the extraction service could not read it".into())
    })?;
    let crop = extracted
        .images
        .into_iter()
        .map(|picture| picture.image)
        .find(|bytes| {
            !bytes.is_empty()
                && keys::hex_digest(&Sha256::digest(bytes)).eq_ignore_ascii_case(image_sha256)
        })
        .ok_or(FigureRefusal::PictureNotYielded)?;
    let permit = tokio::time::timeout_at(deadline, fetch_slot())
        .await
        .map_err(|_| FigureRefusal::Unavailable("the picture workers are busy".into()))??;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let (image, _) = decode_upright(&crop)
            .map_err(|e| FigureRefusal::Unavailable(format!("cannot decode the picture: {e}")))?;
        encode_return_jpeg(image, max_base64_bytes)
    })
    .await
    .unwrap_or_else(|e| {
        Err(FigureRefusal::Unavailable(format!(
            "the picture worker failed: {e}"
        )))
    })
}

/// Hex SHA-256 of the regular file at `resolved`, read as a stream: a
/// document can be far larger than a picture, and only its hash is needed.
/// Anything other than a regular file is `missing`, as in
/// [`fetch_file_figure_blocking`].
///
/// Reading stops at `deadline`: a caller that timed out no longer waits, and
/// the rest of a large file is not worth a blocking thread (PR 283 review).
fn hash_source(resolved: &Path, deadline: std::time::Instant) -> Result<String, FigureRefusal> {
    let mut file = open_checked(resolved)?;
    let meta = file
        .metadata()
        .map_err(|e| FigureRefusal::Unavailable(format!("cannot stat the source: {}", e.kind())))?;
    if !meta.is_file() {
        return Err(FigureRefusal::Missing);
    }
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        if std::time::Instant::now() >= deadline {
            return Err(FigureRefusal::Unavailable(
                "reading the source took too long".into(),
            ));
        }
        let n = file.read(&mut buf).map_err(|e| {
            FigureRefusal::Unavailable(format!("cannot read the source: {}", e.kind()))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(keys::hex_digest(&hasher.finalize()))
}

/// Text from another service, cut to one short line before it reaches an
/// agent: control characters dropped, at most [`REASON_MAX_CHARS`]
/// characters, and `...` when cut (s28).
fn bounded_reason(text: &str) -> String {
    let clean: String = text.chars().filter(|c| !c.is_control()).collect();
    if clean.chars().count() <= REASON_MAX_CHARS {
        return clean;
    }
    let mut cut: String = clean.chars().take(REASON_MAX_CHARS).collect();
    cut.push_str("...");
    cut
}

/// The longest refusal text taken from another service.
const REASON_MAX_CHARS: usize = 200;

/// Longest wait for a render when the request carries no deadline.
const RENDER_CAP: std::time::Duration = std::time::Duration::from_secs(30);
/// Time kept back from the request deadline for the decode, the encode and
/// the answer.
const RENDER_MARGIN: std::time::Duration = std::time::Duration::from_secs(2);
/// Shortest wait worth starting a render for. Less than this and the render
/// is extractor work nobody will wait for, so the figure is refused first.
const MIN_RENDER_WAIT: std::time::Duration = std::time::Duration::from_millis(250);

/// How long to wait for the extractor, or `unavailable` when too little of
/// the request is left to render in. See [`render_wait_for`].
fn render_wait() -> Result<std::time::Duration, FigureRefusal> {
    let left = crate::dispatch::REQUEST_DEADLINE
        .try_with(|deadline| deadline.saturating_duration_since(tokio::time::Instant::now()))
        .ok();
    render_wait_for(left).ok_or_else(|| {
        FigureRefusal::Unavailable("too little of the request's time is left to render it".into())
    })
}

/// What is left of the request deadline (`left`) less a margin, never more
/// than [`RENDER_CAP`], and `None` when that is under [`MIN_RENDER_WAIT`].
/// The outer request timeout would otherwise fire first and answer INTERNAL,
/// not a refusal. There is no floor: a 500 ms one outlasted a deadline with
/// less than that left, which is the INTERNAL it was meant to prevent (PR
/// 278 review).
fn render_wait_for(left: Option<std::time::Duration>) -> Option<std::time::Duration> {
    match left {
        Some(left) => Some(left.saturating_sub(RENDER_MARGIN).min(RENDER_CAP))
            .filter(|wait| *wait >= MIN_RENDER_WAIT),
        None => Some(RENDER_CAP),
    }
}

/// Connect to the extractor at `socket` for [`fetch_document_figure`], bounded
/// so that an absent service is `unavailable` and never a stall.
pub async fn connect_extractor(
    socket: &str,
) -> Result<crate::persephone::extraction::ExtractionClient, FigureRefusal> {
    let unavailable =
        || FigureRefusal::Unavailable("the extraction service is not reachable".into());
    // Bounded by the render's own wait too, so a slow connect cannot carry
    // the call past the request deadline, and with no time left to render
    // there is no connection at all (PR 278 review).
    let wait = render_wait()?;
    match tokio::time::timeout(
        EXTRACTOR_CONNECT_TIMEOUT.min(wait),
        crate::persephone::extraction::ExtractionClient::connect_at(socket),
    )
    .await
    {
        Ok(Ok(client)) => Ok(client),
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "extraction service connect failed");
            Err(unavailable())
        }
        Err(_) => Err(unavailable()),
    }
}

/// The thread each [`resolve_in_scope`] call ran on, by path, so a test can
/// see that `canonicalize` stays off the async runtime (PR 278 review).
#[cfg(test)]
pub(crate) static RESOLVED_ON: std::sync::Mutex<Vec<(PathBuf, std::thread::ThreadId)>> =
    std::sync::Mutex::new(Vec::new());

/// The threads `path` was resolved on, in order.
#[cfg(test)]
pub(crate) fn resolved_on(path: &Path) -> Vec<std::thread::ThreadId> {
    RESOLVED_ON
        .lock()
        .unwrap()
        .iter()
        .filter(|(p, _)| p == path)
        .map(|(_, thread)| *thread)
        .collect()
}

/// A listener that accepts extractor connections and never answers, standing
/// in for an extractor whose workers are all busy. Returns the count of
/// connections it accepted.
#[cfg(test)]
pub(crate) fn silent_listener(socket: &Path) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
    let listener = tokio::net::UnixListener::bind(socket).unwrap();
    let accepted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = accepted.clone();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            held.push(stream);
        }
    });
    accepted
}

/// A client of a [`silent_listener`] on `socket`.
#[cfg(test)]
pub(crate) async fn silent_extractor(
    socket: &Path,
) -> crate::persephone::extraction::ExtractionClient {
    silent_listener(socket);
    crate::persephone::extraction::ExtractionClient::connect_unix_at(socket)
        .await
        .unwrap()
}

/// Resolve `source_path`, and refuse it unless it lies inside `scope`.
/// Returns the symlink-free path and whether it exists.
fn resolve_in_scope(
    source_path: &Path,
    scope: &AttachScope,
) -> Result<(PathBuf, bool), FigureRefusal> {
    // A relative path would resolve against the daemon's working directory,
    // which is a guess, not the file that was ingested.
    if !source_path.is_absolute() {
        return Err(FigureRefusal::OutsideAttachRoot);
    }
    #[cfg(test)]
    RESOLVED_ON
        .lock()
        .unwrap()
        .push((source_path.to_path_buf(), std::thread::current().id()));
    let (resolved, exists) = resolve(source_path)?;
    if !within_scope(&resolved, scope) {
        return Err(FigureRefusal::OutsideAttachRoot);
    }
    Ok((resolved, exists))
}

/// [`resolve_in_scope`] on the blocking pool. Its `canonicalize` can stall
/// on a mount that stopped answering, and on a runtime worker that stall
/// holds the worker past any timeout, since nothing can interrupt a blocked
/// syscall (PR 278 review). The `file` path runs it inside its own blocking
/// task.
async fn resolve_in_scope_off_executor(
    source_path: &Path,
    scope: &AttachScope,
) -> Result<(PathBuf, bool), FigureRefusal> {
    let source_path = source_path.to_path_buf();
    let scope = scope.clone();
    tokio::task::spawn_blocking(move || resolve_in_scope(&source_path, &scope))
        .await
        .unwrap_or_else(|e| {
            Err(FigureRefusal::Unavailable(format!(
                "the picture worker failed: {e}"
            )))
        })
}

/// Refuse a path outside `scope` without touching the file. The handler runs
/// this before connecting to the extractor, so a path outside the roots is
/// refused as such even while the extractor is down.
pub async fn check_attach_scope(
    source_path: &Path,
    scope: &AttachScope,
) -> Result<(), FigureRefusal> {
    resolve_in_scope_off_executor(source_path, scope)
        .await
        .map(|_| ())
}

/// Scale to at most [`RETURN_MAX_SIDE`], flatten any transparency, encode as
/// JPEG, and check the base64 against `max_base64_bytes`.
fn encode_return_jpeg(
    image: DynamicImage,
    max_base64_bytes: usize,
) -> Result<FetchedFigure, FigureRefusal> {
    let scaled = if image.width().max(image.height()) > RETURN_MAX_SIDE {
        // Lanczos3, as `prepare_image` uses, so the picture an agent sees is
        // scaled the way the embedded one was.
        image.resize(RETURN_MAX_SIDE, RETURN_MAX_SIDE, FilterType::Lanczos3)
    } else {
        image
    };
    let rgb = flatten_on_white(scaled);
    let (width, height) = rgb.dimensions();
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, RETURN_JPEG_QUALITY)
        .encode_image(&rgb)
        .map_err(|e| FigureRefusal::Unavailable(format!("cannot encode the picture: {e}")))?;
    if jpeg.len().div_ceil(3) * 4 > max_base64_bytes {
        return Err(FigureRefusal::TooLarge);
    }
    Ok(FetchedFigure {
        jpeg,
        width,
        height,
    })
}

fn fetch_file_figure_blocking(
    source_path: &Path,
    expected_sha256: &str,
    scope: &AttachScope,
    max_base64_bytes: usize,
) -> Result<FetchedFigure, FigureRefusal> {
    let (resolved, exists) = resolve_in_scope(source_path, scope)?;
    if !exists {
        return Err(FigureRefusal::Missing);
    }

    // Only a regular file can be the picture that was ingested. Opening a
    // FIFO for reading blocks until a writer appears, which would hold a
    // blocking thread and a fetch slot with no end, so anything else is
    // refused before the open. The refusal is `missing`, not `unavailable`:
    // ingest read a regular file at this path, and whatever is there now
    // (a FIFO, a directory, a device) is not it and can never hash to it,
    // so the ingested file is gone, and re-ingesting is the remedy, as for
    // a deleted file. The same reason is given after the open below.
    match std::fs::metadata(&resolved) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => return Err(FigureRefusal::Missing),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(FigureRefusal::Missing),
        Err(e) => {
            return Err(FigureRefusal::Unavailable(format!(
                "cannot stat the source: {}",
                e.kind()
            )));
        }
    }

    // Open what was checked, not the stored path: `resolved` has no symlink
    // left in it. Someone able to write inside an attach root could still
    // swap a component between the check and the open. The shared roots are
    // operator folders that no agent writes to. In a user's own folder only the
    // daemon writes, and what a client uploads becomes a plain file under a map
    // key: a client can neither place a link there nor name one of the folders
    // on the way (g13 step 2). `open_checked` narrows
    // that window for the final component (`O_NOFOLLOW`) and for a FIFO
    // swapped in after the stat (`O_NONBLOCK`).
    let file = open_checked(&resolved)?;
    let meta = file
        .metadata()
        .map_err(|e| FigureRefusal::Unavailable(format!("cannot stat the source: {}", e.kind())))?;
    if !meta.is_file() {
        return Err(FigureRefusal::Missing);
    }
    if meta.len() > MAX_SOURCE_BYTES {
        return Err(FigureRefusal::TooLarge);
    }
    // `take` bounds the read even if the file grows after the stat.
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_SOURCE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| FigureRefusal::Unavailable(format!("cannot read the source: {}", e.kind())))?;
    if bytes.len() as u64 > MAX_SOURCE_BYTES {
        return Err(FigureRefusal::TooLarge);
    }
    // The hash is over the file's raw bytes, as `prepare_image` took it at
    // ingest, so any change to the file shows, even one that decodes the same.
    if !keys::hex_digest(&Sha256::digest(&bytes)).eq_ignore_ascii_case(expected_sha256) {
        return Err(FigureRefusal::Changed);
    }

    let (image, _) = decode_upright(&bytes)
        .map_err(|e| FigureRefusal::Unavailable(format!("cannot decode the picture: {e}")))?;
    encode_return_jpeg(image, max_base64_bytes)
}

/// Open the checked, symlink-free path for reading.
///
/// `O_NOFOLLOW`: `resolve` canonicalized the path, so a symlink found at its
/// last component now was swapped in after the check. The open fails with
/// `ELOOP` rather than read wherever the link points. That is refused as
/// `missing`, the reason a FIFO or directory at the path gets: the regular
/// file ingest read is no longer there, and re-ingesting is the remedy.
/// `O_NONBLOCK`: a FIFO swapped in after the stat opens at once instead of
/// waiting for a writer, and the `is_file` check on the handle refuses it. On
/// a regular file neither flag changes anything.
fn open_checked(resolved: &Path) -> Result<std::fs::File, FigureRefusal> {
    match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
        .open(resolved)
    {
        Ok(file) => Ok(file),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(FigureRefusal::Missing),
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => Err(FigureRefusal::Missing),
        Err(e) => Err(FigureRefusal::Unavailable(format!(
            "cannot open the source: {}",
            e.kind()
        ))),
    }
}

/// Canonicalize `path`, or, when it does not exist, its nearest existing
/// ancestor with the missing tail appended. Returns whether the path exists.
///
/// A missing file still has to be placed inside or outside the roots, so that
/// a refusal says `missing` only for a file the scope covers and never reports
/// on what exists beyond the roots. A tail that is not plain names (a `..`
/// after the missing part) cannot be placed, so it is refused as outside.
fn resolve(path: &Path) -> Result<(PathBuf, bool), FigureRefusal> {
    match std::fs::canonicalize(path) {
        Ok(resolved) => return Ok((resolved, true)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        // Permission denied or a symlink loop: the path cannot be resolved, so
        // it cannot be shown to be inside a root.
        Err(_) => return Err(FigureRefusal::OutsideAttachRoot),
    }
    let mut tail = Vec::new();
    let mut ancestor = path;
    loop {
        let Some(parent) = ancestor.parent() else {
            return Err(FigureRefusal::OutsideAttachRoot);
        };
        match ancestor.file_name() {
            Some(name) => tail.push(name.to_os_string()),
            None => return Err(FigureRefusal::OutsideAttachRoot),
        }
        if !matches!(
            ancestor.components().next_back(),
            Some(Component::Normal(_))
        ) {
            return Err(FigureRefusal::OutsideAttachRoot);
        }
        match std::fs::canonicalize(parent) {
            Ok(mut resolved) => {
                for name in tail.iter().rev() {
                    resolved.push(name);
                }
                return Ok((resolved, false));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => ancestor = parent,
            Err(_) => return Err(FigureRefusal::OutsideAttachRoot),
        }
    }
}

/// Whether a resolved path lies inside the scope. Roots are canonicalized
/// too, so a root named through a symlink still matches; a root that does not
/// exist matches nothing.
fn within_scope(resolved: &Path, scope: &AttachScope) -> bool {
    let within = |roots: &[PathBuf]| {
        roots.iter().any(|root| {
            std::fs::canonicalize(root)
                .map(|root| resolved.starts_with(root))
                .unwrap_or(false)
        })
    };
    match scope {
        AttachScope::Unrestricted => true,
        AttachScope::Roots(roots) => within(roots),
        AttachScope::RootsAround { roots, closed, own } => {
            within(roots) && !closed_to(resolved, closed, own.as_deref())
        }
    }
}

/// Whether a resolved path lies in `closed` and outside `own`, or cannot be
/// placed because `closed` does not resolve.
///
/// `own` is not resolved below `closed`. A link in its place would otherwise
/// make another user's folder this user's own.
fn closed_to(resolved: &Path, closed: &Path, own: Option<&Path>) -> bool {
    let Ok(real) = std::fs::canonicalize(closed) else {
        return true;
    };
    let own = own.and_then(|own| own.strip_prefix(closed).ok());
    resolved.starts_with(&real) && !own.is_some_and(|own| resolved.starts_with(real.join(own)))
}

/// Decode an image and turn it the way its EXIF orientation says, so a phone
/// portrait photo comes out upright rather than on its side. Returns the
/// picture and its source format.
///
/// Ingest (`prepare_image`) and `db_figure` both decode through here, so the
/// picture embedded and the picture shown are the same way up. The error is
/// the decoder's message, which each caller wraps in its own error type.
fn decode_upright(bytes: &[u8]) -> Result<(DynamicImage, ImageFormat), String> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let format = reader
        .format()
        .ok_or_else(|| "unrecognised image format".to_string())?;
    let decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    Ok((decode_within_limits(decoder)?, format))
}

/// Decode, the way `ImageReader::decode` does, and turn the picture upright.
fn decode_within_limits(mut decoder: impl ImageDecoder) -> Result<DynamicImage, String> {
    // `ImageReader::decode` (image 0.25) reserves the decoded size against
    // the default limits before allocating, then hands the decoder what is
    // left. Going through the decoder directly must do both: without the
    // reserve a hostile header could ask for any allocation, and without
    // `set_limits` the decoder keeps the full budget for its own working
    // buffers (TIFF's strip buffers, for one) on top of the picture.
    let mut limits = Limits::default();
    limits
        .reserve(decoder.total_bytes())
        .map_err(|e| e.to_string())?;
    decoder.set_limits(limits).map_err(|e| e.to_string())?;
    // An unreadable orientation is not worth refusing the picture over.
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut image = DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    image.apply_orientation(orientation);
    Ok(image)
}

/// JPEG has no alpha channel. Dropping alpha would show transparent pixels as
/// whatever colour they happen to store (often black), so composite them over
/// white, the background a picture with transparency is usually drawn on.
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

    /// A hash still running at the request deadline stops reading rather
    /// than stream the rest of a large file nobody waits for (PR 283 review).
    #[test]
    fn a_source_hash_stops_at_its_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("deck.pptx");
        std::fs::write(&path, vec![7u8; 256 * 1024]).unwrap();
        let past = std::time::Instant::now() - std::time::Duration::from_millis(1);
        let err = hash_source(&path, past).unwrap_err();
        assert!(
            matches!(&err, FigureRefusal::Unavailable(why) if why.contains("too long")),
            "{err:?}"
        );
        let later = std::time::Instant::now() + std::time::Duration::from_secs(30);
        assert_eq!(hash_source(&path, later).unwrap().len(), 64);
    }

    #[test]
    fn region_refusal_text_is_bounded() {
        let long = format!("{}\u{7}{}", "a".repeat(600), "b".repeat(399));
        let bounded = bounded_reason(&long);
        assert_eq!(bounded.chars().count(), 203);
        assert!(bounded.ends_with("..."));
        assert!(!bounded.chars().any(char::is_control), "{bounded}");
        assert_eq!(
            bounded_reason("page 3 has no such box"),
            "page 3 has no such box"
        );
    }

    fn dims(bytes: &[u8]) -> (u32, u32) {
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png).unwrap();
        (img.width(), img.height())
    }

    // ── PDF figure fetch: scope off the runtime, render wait (PR 278 review) ──

    fn region() -> crate::persephone::extraction::BoundingBox {
        crate::persephone::extraction::BoundingBox {
            l: 1.0,
            t: 2.0,
            r: 30.0,
            b: 40.0,
            coord_origin: "TOPLEFT".into(),
        }
    }

    /// The attach-scope resolution of a PDF figure runs on the blocking
    /// pool: `canonicalize` on a mount that stopped answering would otherwise
    /// hold a runtime worker that no timeout can take back.
    #[tokio::test]
    async fn a_pdf_figure_resolves_its_path_off_the_runtime_thread() {
        let dir = tempfile::tempdir().unwrap();
        let client = silent_extractor(&dir.path().join("extract.sock")).await;
        let scope = AttachScope::Roots(vec![dir.path().to_path_buf()]);
        let source = dir.path().join("gone.pdf");
        let refusal = fetch_document_figure(&client, &source, &scope, "ab", 1, region(), 1 << 20)
            .await
            .unwrap_err();
        assert_eq!(refusal, FigureRefusal::Missing);
        let threads = resolved_on(&source);
        assert_eq!(threads.len(), 1);
        assert_ne!(
            threads[0],
            std::thread::current().id(),
            "resolved on the runtime thread"
        );
    }

    /// With less time left than a render can use, the figure is refused as
    /// `unavailable` at once rather than waiting past the request deadline,
    /// where the outer timeout would answer INTERNAL in its place.
    #[tokio::test]
    async fn too_little_time_left_refuses_before_rendering() {
        let dir = tempfile::tempdir().unwrap();
        let client = silent_extractor(&dir.path().join("extract.sock")).await;
        let scope = AttachScope::Roots(vec![dir.path().to_path_buf()]);
        let source = dir.path().join("paper.pdf");
        std::fs::write(&source, b"%PDF-1.7").unwrap();
        let left = std::time::Duration::from_millis(300);
        let started = tokio::time::Instant::now();
        let refusal = crate::dispatch::REQUEST_DEADLINE
            .scope(
                started + left,
                fetch_document_figure(&client, &source, &scope, "ab", 1, region(), 1 << 20),
            )
            .await
            .unwrap_err();
        assert!(
            started.elapsed() < left,
            "waited {:?} of {left:?}",
            started.elapsed()
        );
        let FigureRefusal::Unavailable(why) = refusal else {
            panic!("{refusal:?}");
        };
        assert!(!why.contains("busy"), "the render was started: {why}");
    }

    #[test]
    fn the_render_wait_never_outlasts_the_time_left() {
        let ms = std::time::Duration::from_millis;
        assert_eq!(render_wait_for(None), Some(RENDER_CAP));
        assert_eq!(render_wait_for(Some(ms(60_000))), Some(RENDER_CAP));
        assert_eq!(render_wait_for(Some(ms(13_000))), Some(ms(11_000)));
        assert_eq!(render_wait_for(Some(ms(2_250))), Some(ms(250)));
        // Inside the margin, or with only a sliver past it: refused, where
        // the old 500 ms floor waited past the deadline.
        for left in [0, 300, 2_000, 2_249] {
            assert_eq!(render_wait_for(Some(ms(left))), None, "{left} ms left");
        }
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

    // ── fetch_file_figure (db_figure, s15/g6 design 8) ──────────────────

    /// Budget large enough that only the noise test can hit it.
    const ROOMY: usize = FIGURE_BASE64_BUDGET;

    fn hex_sha(bytes: &[u8]) -> String {
        keys::hex_digest(&Sha256::digest(bytes))
    }

    fn jpeg_dims(bytes: &[u8]) -> (u32, u32) {
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg).unwrap();
        (img.width(), img.height())
    }

    /// A root holding one file, plus a sibling directory outside the root.
    struct Tree {
        _tmp: tempfile::TempDir,
        root: std::path::PathBuf,
        outside: std::path::PathBuf,
    }

    fn tree() -> Tree {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("root");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        Tree {
            _tmp: tmp,
            root,
            outside,
        }
    }

    fn roots(t: &Tree) -> AttachScope {
        AttachScope::Roots(vec![t.root.clone()])
    }

    #[tokio::test]
    async fn a_file_figure_is_returned_as_a_scaled_jpeg() {
        let t = tree();
        let source = png(2000, 2000);
        let path = t.root.join("big.png");
        std::fs::write(&path, &source).unwrap();
        let fetched = fetch_file_figure(&path, &hex_sha(&source), &roots(&t), ROOMY)
            .await
            .unwrap();
        assert_eq!((fetched.width, fetched.height), (1024, 1024));
        assert_eq!(jpeg_dims(&fetched.jpeg), (1024, 1024));
        assert_eq!(&fetched.jpeg[..2], &[0xFF, 0xD8], "JPEG magic");
    }

    #[tokio::test]
    async fn a_small_figure_keeps_its_size() {
        let t = tree();
        let source = png(300, 120);
        let path = t.root.join("small.png");
        std::fs::write(&path, &source).unwrap();
        let fetched = fetch_file_figure(&path, &hex_sha(&source), &roots(&t), ROOMY)
            .await
            .unwrap();
        assert_eq!((fetched.width, fetched.height), (300, 120));
        assert_eq!(jpeg_dims(&fetched.jpeg), (300, 120));
    }

    #[tokio::test]
    async fn a_changed_file_is_refused() {
        let t = tree();
        let source = png(20, 20);
        let path = t.root.join("a.png");
        std::fs::write(&path, &source).unwrap();
        let stale = hex_sha(b"what was ingested");
        let err = fetch_file_figure(&path, &stale, &roots(&t), ROOMY)
            .await
            .unwrap_err();
        assert!(matches!(err, FigureRefusal::Changed), "{err:?}");
        assert_eq!(err.as_str(), "changed");
    }

    #[tokio::test]
    async fn a_missing_file_is_refused() {
        let t = tree();
        let path = t.root.join("gone.png");
        let err = fetch_file_figure(&path, &hex_sha(b"x"), &roots(&t), ROOMY)
            .await
            .unwrap_err();
        assert!(matches!(err, FigureRefusal::Missing), "{err:?}");
        assert_eq!(err.as_str(), "missing");
        // A missing file in a missing folder under the root is still missing.
        let deeper = t.root.join("sub/dir/gone.png");
        let err = fetch_file_figure(&deeper, &hex_sha(b"x"), &roots(&t), ROOMY)
            .await
            .unwrap_err();
        assert!(matches!(err, FigureRefusal::Missing), "{err:?}");
    }

    #[tokio::test]
    async fn a_path_outside_the_roots_is_refused() {
        let t = tree();
        let source = png(20, 20);
        let path = t.outside.join("secret.png");
        std::fs::write(&path, &source).unwrap();
        let sha = hex_sha(&source);
        for candidate in [path.clone(), t.root.join("../outside/secret.png")] {
            let err = fetch_file_figure(&candidate, &sha, &roots(&t), ROOMY)
                .await
                .unwrap_err();
            assert!(matches!(err, FigureRefusal::OutsideAttachRoot), "{err:?}");
            assert_eq!(err.as_str(), "outside_attach_root");
        }
        // A missing file outside the roots says outside, not missing, so the
        // refusal never reports on what exists beyond the roots.
        let err = fetch_file_figure(&t.outside.join("nope.png"), &sha, &roots(&t), ROOMY)
            .await
            .unwrap_err();
        assert!(matches!(err, FigureRefusal::OutsideAttachRoot), "{err:?}");
        // No roots at all permits nothing.
        let err = fetch_file_figure(&path, &sha, &AttachScope::default(), ROOMY)
            .await
            .unwrap_err();
        assert!(matches!(err, FigureRefusal::OutsideAttachRoot), "{err:?}");
        // A relative path cannot be shown to be inside a root.
        let err = fetch_file_figure(Path::new("secret.png"), &sha, &roots(&t), ROOMY)
            .await
            .unwrap_err();
        assert!(matches!(err, FigureRefusal::OutsideAttachRoot), "{err:?}");
        // Unrestricted (a local admin with no roots named) reads it.
        assert!(
            fetch_file_figure(&path, &sha, &AttachScope::Unrestricted, ROOMY)
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn a_symlink_out_of_a_root_is_refused() {
        let t = tree();
        let source = png(20, 20);
        let target = t.outside.join("secret.png");
        std::fs::write(&target, &source).unwrap();
        let link = t.root.join("innocent.png");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = fetch_file_figure(&link, &hex_sha(&source), &roots(&t), ROOMY)
            .await
            .unwrap_err();
        assert!(matches!(err, FigureRefusal::OutsideAttachRoot), "{err:?}");
        // A linked folder walks out the same way.
        let dir_link = t.root.join("linked");
        std::os::unix::fs::symlink(&t.outside, &dir_link).unwrap();
        let err = fetch_file_figure(
            &dir_link.join("secret.png"),
            &hex_sha(&source),
            &roots(&t),
            ROOMY,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, FigureRefusal::OutsideAttachRoot), "{err:?}");
    }

    /// The final component is opened without following a link, so a symlink
    /// swapped in after `resolve` checked the path fails at the open instead
    /// of reading wherever it points (s15 review).
    #[test]
    fn the_open_does_not_follow_a_symlink_at_the_checked_path() {
        let t = tree();
        let source = png(20, 20);
        let target = t.root.join("real.png");
        std::fs::write(&target, &source).unwrap();
        // Stands for the race: `resolved` named a regular file when it was
        // checked, and a link sits there by the time of the open. Even a link
        // to a file inside the root is refused, since it is not what was checked.
        let swapped = t.root.join("swapped.png");
        std::os::unix::fs::symlink(&target, &swapped).unwrap();
        let err = open_checked(&swapped).unwrap_err();
        assert!(matches!(err, FigureRefusal::Missing), "{err:?}");
        // The regular file itself still opens.
        assert!(open_checked(&target).is_ok());
    }

    /// A decoder fed only the default allocation budget would let its own
    /// working buffers spend again what the decoded picture already took
    /// (s15 review). This one records the limits it is handed.
    struct BudgetProbe(std::sync::Arc<std::sync::Mutex<Option<Limits>>>);
    impl ImageDecoder for BudgetProbe {
        fn dimensions(&self) -> (u32, u32) {
            (4, 3)
        }
        fn color_type(&self) -> image::ColorType {
            image::ColorType::Rgb8
        }
        fn set_limits(&mut self, limits: Limits) -> image::ImageResult<()> {
            *self.0.lock().unwrap() = Some(limits);
            Ok(())
        }
        fn read_image(self, buf: &mut [u8]) -> image::ImageResult<()> {
            buf.fill(7);
            Ok(())
        }
        fn read_image_boxed(self: Box<Self>, buf: &mut [u8]) -> image::ImageResult<()> {
            (*self).read_image(buf)
        }
    }

    #[test]
    fn the_decoder_gets_only_the_budget_the_picture_leaves() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
        let image = decode_within_limits(BudgetProbe(seen.clone())).unwrap();
        assert_eq!((image.width(), image.height()), (4, 3));
        let limits = seen
            .lock()
            .unwrap()
            .clone()
            .expect("set_limits was not called");
        let full = Limits::default().max_alloc.unwrap();
        // 4 x 3 RGB8 pixels is 36 bytes, reserved before the decoder runs.
        assert_eq!(limits.max_alloc, Some(full - 36));
    }

    #[tokio::test]
    async fn an_image_too_large_for_the_response_is_refused() {
        // Noise does not compress, so its JPEG is large; a small budget makes
        // the refusal certain without relying on noise passing 2 MiB.
        let t = tree();
        let mut state: u32 = 0x9E37_79B9;
        let noise = image::RgbImage::from_fn(1024, 1024, |_, _| {
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state & 0xFF) as u8
            };
            image::Rgb([next(), next(), next()])
        });
        let mut source = std::io::Cursor::new(Vec::new());
        noise
            .write_to(&mut source, image::ImageFormat::Png)
            .unwrap();
        let source = source.into_inner();
        let path = t.root.join("noise.png");
        std::fs::write(&path, &source).unwrap();
        let err = fetch_file_figure(&path, &hex_sha(&source), &roots(&t), 64 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, FigureRefusal::TooLarge), "{err:?}");
        assert_eq!(err.as_str(), "too_large");
    }

    /// A JPEG of `img` tagged "rotate 90 clockwise" (EXIF orientation 6), the
    /// way a phone stores a portrait photo taken with the sensor sideways.
    fn jpeg_rotated_90(img: &image::RgbImage) -> Vec<u8> {
        let exif: Vec<u8> = [
            b"MM\x00\x2a".as_slice(),
            &8u32.to_be_bytes(),
            &1u16.to_be_bytes(),
            &0x0112u16.to_be_bytes(),
            &3u16.to_be_bytes(),
            &1u32.to_be_bytes(),
            &6u16.to_be_bytes(),
            &[0, 0],
            &0u32.to_be_bytes(),
        ]
        .concat();
        let mut source = Vec::new();
        {
            use image::ImageEncoder as _;
            let mut encoder = image::codecs::jpeg::JpegEncoder::new(&mut source);
            encoder.set_exif_metadata(exif).unwrap();
            encoder
                .write_image(
                    img.as_raw(),
                    img.width(),
                    img.height(),
                    image::ExtendedColorType::Rgb8,
                )
                .unwrap();
        }
        source
    }

    #[test]
    fn prepare_image_applies_exif_orientation() {
        // Stored 200x100 with the left half red and the right half blue.
        // Turned 90 degrees clockwise it is 100x200, red on top, blue below.
        // Ingest must embed that upright picture, the one db_figure shows.
        let img = image::RgbImage::from_fn(200, 100, |x, _| {
            if x < 100 {
                image::Rgb([220, 20, 20])
            } else {
                image::Rgb([20, 20, 220])
            }
        });
        let prepared = prepare_image(&jpeg_rotated_90(&img)).unwrap();
        assert_eq!((prepared.width, prepared.height), (100, 200));
        let embedded = image::load_from_memory_with_format(&prepared.embed_png, ImageFormat::Png)
            .unwrap()
            .into_rgb8();
        assert_eq!(embedded.dimensions(), (100, 200));
        let [r, _, b] = embedded.get_pixel(50, 40).0;
        assert!(r > 150 && b < 100, "top is red: {r} {b}");
        let [r, _, b] = embedded.get_pixel(50, 160).0;
        assert!(b > 150 && r < 100, "bottom is blue: {r} {b}");
    }

    #[tokio::test]
    async fn exif_orientation_is_applied_to_a_jpeg() {
        // A 40x20 JPEG tagged "rotate 90 clockwise" (EXIF orientation 6) is
        // shown upright as 20x40, the way a phone portrait photo should be.
        let t = tree();
        let img = image::RgbImage::from_pixel(40, 20, image::Rgb([10, 200, 30]));
        let source = jpeg_rotated_90(&img);
        let path = t.root.join("portrait.jpg");
        std::fs::write(&path, &source).unwrap();
        let fetched = fetch_file_figure(&path, &hex_sha(&source), &roots(&t), ROOMY)
            .await
            .unwrap();
        assert_eq!((fetched.width, fetched.height), (20, 40));
    }

    #[tokio::test]
    async fn a_fifo_source_is_refused_without_blocking() {
        // Opening a FIFO for reading blocks until a writer appears, so a
        // stored source path that now names one must be refused, not wait.
        let t = tree();
        let fifo = t.root.join("photo.png");
        let c_path = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path that outlives the call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        let (sha, scope) = (hex_sha(b"x"), roots(&t));
        let fetch = fetch_file_figure(&fifo, &sha, &scope, ROOMY);
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), fetch).await;
        if outcome.is_err() {
            // A reader stuck in open() would keep the runtime from shutting
            // down. Opening read-write never blocks on Linux and counts as a
            // writer, which releases it, so the test fails rather than hangs.
            let _writer = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&fifo);
            panic!("fetching a FIFO source blocked");
        }
        let err = outcome.unwrap().unwrap_err();
        assert!(matches!(err, FigureRefusal::Missing), "{err:?}");
    }

    #[test]
    fn refusal_strings_are_the_documented_reasons() {
        assert_eq!(
            FigureRefusal::OutsideAttachRoot.as_str(),
            "outside_attach_root"
        );
        assert_eq!(FigureRefusal::Changed.as_str(), "changed");
        assert_eq!(FigureRefusal::PictureNotYielded.as_str(), "changed");
        assert_eq!(
            FigureRefusal::Unavailable("x".into()).as_str(),
            "unavailable"
        );
        assert_eq!(FigureRefusal::Missing.as_str(), "missing");
        assert_eq!(FigureRefusal::TooLarge.as_str(), "too_large");
        assert_eq!(AttachScope::default(), AttachScope::Roots(Vec::new()));
    }

    fn span(index: usize, start: usize, end: usize) -> crate::chunking::TextChunk {
        crate::chunking::TextChunk {
            text: String::new(),
            start_char: start,
            end_char: end,
            chunk_index: index,
            total_chunks: 2,
        }
    }

    #[test]
    fn chunk_for_offset_picks_the_containing_chunk() {
        let chunks = [span(0, 0, 100), span(1, 100, 200)];
        assert_eq!(chunk_for_offset(&chunks, 150), Some(1));
        assert_eq!(chunk_for_offset(&chunks, 0), Some(0));
        assert_eq!(chunk_for_offset(&chunks, 100), Some(1));
        assert_eq!(chunk_for_offset(&chunks, 200), Some(1), "end of the text");
        assert_eq!(chunk_for_offset(&chunks, 201), None);
        assert_eq!(chunk_for_offset(&chunks, -1), None);
        assert_eq!(chunk_for_offset(&[], 0), None);
    }

    #[test]
    fn chunk_for_offset_returns_the_stored_index_not_the_position() {
        let chunks = [span(4, 0, 100), span(7, 100, 200)];
        assert_eq!(chunk_for_offset(&chunks, 150), Some(7));
    }

    #[test]
    fn logos_and_signatures_are_not_kept() {
        let picture = |class: &str, bytes: &[u8]| ImageRef {
            class_name: class.into(),
            image: bytes.to_vec(),
            ..Default::default()
        };
        assert!(keep_picture(&picture("bar_chart", b"x")));
        assert!(keep_picture(&picture("", b"x")));
        assert!(!keep_picture(&picture("logo", b"x")));
        assert!(!keep_picture(&picture("signature", b"x")));
        assert!(!keep_picture(&picture("bar_chart", b"")), "no crop bytes");
    }

    #[test]
    fn document_figure_rows_number_stored_figures_and_link_passages() {
        let chunks = [span(0, 0, 10), span(1, 10, 25)];
        let picture = |offset: i64| ImageRef {
            page_no: 3,
            bbox: Some(hades_proto::extraction::BoundingBox {
                l: 1.0,
                t: 2.0,
                r: 3.0,
                b: 4.0,
                coord_origin: "TOPLEFT".into(),
            }),
            class_name: "bar_chart".into(),
            class_confidence: 0.5,
            caption: "Revenue".into(),
            text_offset: offset,
            ..Default::default()
        };
        let images = [picture(12), picture(-1), picture(3)];
        let first = prepare_image(&png(40, 30)).unwrap();
        let third = prepare_image(&png(20, 10)).unwrap();
        let prepared = [Some(first.clone()), None, Some(third)];
        let vectors = [vec![0.5, 0.25], vec![0.1, 0.2]];
        let rows = document_figure_rows("paper", &images, &chunks, &prepared, &vectors, "m");
        assert_eq!(rows.len(), 2, "the skipped picture takes no index");

        let (figure, embedding) = &rows[0];
        assert_eq!(figure["_key"], "paper_fig_0");
        assert_eq!(figure["kind"], "figure");
        assert_eq!(figure["index"], 0);
        assert_eq!(figure["page_no"], 3);
        assert_eq!(figure["bbox"]["coord_origin"], "TOPLEFT");
        assert_eq!(figure["bbox"]["r"], 3.0);
        assert_eq!(figure["class_name"], "bar_chart");
        assert_eq!(figure["caption"], "Revenue");
        assert!(figure.get("ocr_text").is_none(), "empty text is left out");
        assert_eq!(figure["chunk_key"], "paper_chunk_1");
        assert_eq!(figure["image_sha256"], first.sha256);
        assert_eq!(figure["width"], 40);
        assert_eq!(embedding["_key"], "paper_fig_0_emb");
        assert_eq!(embedding["figure_key"], "paper_fig_0");
        assert_eq!(embedding["dimension"], 2);
        assert_eq!(embedding["model"], "m");

        let (figure, _) = &rows[1];
        assert_eq!(figure["_key"], "paper_fig_1");
        assert_eq!(figure["index"], 1);
        assert_eq!(figure["chunk_key"], "paper_chunk_0");
    }

    #[test]
    fn a_figure_with_an_unknown_offset_has_no_chunk_key() {
        let images = [ImageRef {
            text_offset: -1,
            ..Default::default()
        }];
        let prepared = [Some(prepare_image(&png(8, 8)).unwrap())];
        let rows = document_figure_rows(
            "paper",
            &images,
            &[span(0, 0, 10)],
            &prepared,
            &[vec![1.0]],
            "m",
        );
        assert!(rows[0].0.get("chunk_key").is_none());
        assert!(rows[0].0.get("page_no").is_none());
        assert!(rows[0].0.get("bbox").is_none());
    }
}

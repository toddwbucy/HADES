//! Contract tests: the HADES `ExtractionClient` against `ExtractorService`,
//! with a fake converter, over a private Unix socket.
//!
//! The client is the contract, so every field it reads is asserted through it.
//! The lifecycle tests (cancellation, drain, idle unload) also call the
//! service directly, where a dropped handler future can be made deterministic.

mod common;

use std::collections::{BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use common::pdf_fixture::{PageSpec, build_pdf, write_pdf};
use hades_core::ingest_routing::document_extensions;
use hades_core::persephone::extraction::{ExtractOptions, ExtractionClient, ExtractionError};
use hades_extractor::config::{Config, REQUIRED_MODELS};
use hades_extractor::converter::{ConvertError, ConvertRequest, Converted, Converter, PageImage};
use hades_extractor::route::{Route, route};
use hades_extractor::service::{
    ExtractorService, MAX_CONCURRENT_STREAMS, MAX_INPUT_BYTES, MAX_MESSAGE_BYTES,
    READING_EXTENSIONS, capabilities, grpc_server, server_builder,
};
use hades_proto::extraction::extraction_service_client::ExtractionServiceClient;
use hades_proto::extraction::extraction_service_server::ExtractionService;
use hades_proto::extraction::{BoundingBox, ExtractRequest, RenderRegionRequest, SourceType};
use sha2::{Digest, Sha256};
use tonic::Code;

const FIXTURE: &str = include_str!("fixtures/doc-small.json");
const MARKDOWN: &str = "# A Small Paper\n\nThe first paragraph.\n";
const FAKE_VERSION: &str = "fake-2.100.1";
const MIB: usize = 1024 * 1024;

// ---------------------------------------------------------------------------
// The fake converter
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
enum Mode {
    #[default]
    Ok,
    Fail(String),
    /// Wait on the gate before answering.
    Block,
    /// Answer with this many bytes of markdown.
    Large(usize),
    /// Answer with markdown that has the picture's placeholder in it.
    Placeholder,
    /// Panic inside `convert`, as a converter bug would.
    Panic,
}

/// What one `convert` call saw, recorded when it starts.
#[derive(Clone, Debug)]
struct Seen {
    path: PathBuf,
    full_page_ocr: bool,
    existed: bool,
    bytes: Option<u64>,
    /// Permission bits of the file and of the directory holding it.
    modes: Option<(u32, u32)>,
}

fn modes(path: &Path) -> Option<(u32, u32)> {
    use std::os::unix::fs::PermissionsExt;
    let mode = |p: &Path| {
        std::fs::metadata(p)
            .ok()
            .map(|m| m.permissions().mode() & 0o777)
    };
    Some((mode(path)?, mode(path.parent()?)?))
}

/// A release gate with a timeout, so a failing test cannot hang its runtime on
/// a blocking thread that never returns.
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.cv.notify_all();
    }

    fn wait(&self) -> bool {
        let open = self.open.lock().unwrap();
        let (open, _) = self
            .cv
            .wait_timeout_while(open, Duration::from_secs(10), |open| !*open)
            .unwrap();
        *open
    }
}

/// State shared by the test and every fake worker the service owns.
#[derive(Default)]
struct Shared {
    mode: Mutex<Mode>,
    calls: Mutex<Vec<Seen>>,
    started: AtomicUsize,
    finished: AtomicUsize,
    converting: AtomicUsize,
    /// `render_page` calls, so a test can show an abandoned render did no work.
    renders: AtomicUsize,
    delay_ms: AtomicU64,
    /// Worker id per `unload` call, in order.
    unloads: Mutex<Vec<usize>>,
    /// Set by tests in which no conversion may follow an unload.
    no_reload: AtomicBool,
    violations: Mutex<Vec<String>>,
    gate: Gate,
}

impl Shared {
    fn set_mode(&self, mode: Mode) {
        *self.mode.lock().unwrap() = mode;
    }
    fn calls(&self) -> Vec<Seen> {
        self.calls.lock().unwrap().clone()
    }
    fn unloads(&self) -> Vec<usize> {
        self.unloads.lock().unwrap().clone()
    }
    fn violations(&self) -> Vec<String> {
        self.violations.lock().unwrap().clone()
    }
    fn violate(&self, what: &str) {
        self.violations.lock().unwrap().push(what.to_string());
    }
}

/// Give the fixture's picture the `data:` URI docling.rs writes for it.
fn with_picture_image(mut doc: serde_json::Value) -> serde_json::Value {
    use base64::Engine as _;
    let img = image::RgbImage::from_pixel(32, 16, image::Rgb([200, 30, 30]));
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png).unwrap();
    let uri = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png.into_inner())
    );
    doc["pictures"][0]["image"] = serde_json::json!({"mimetype": "image/png", "uri": uri});
    doc
}

/// The page the fake renders: 1224x1584 px (US Letter at scale 2.0), white,
/// with a red 400x400 square at (144, 144) whose top-left 10x10 corner is blue.
fn fixture_page() -> PageImage {
    let mut img = image::RgbImage::from_pixel(1224, 1584, image::Rgb([255, 255, 255]));
    for y in 144..544 {
        for x in 144..544 {
            let corner = x < 154 && y < 154;
            let c = if corner { [0, 0, 255] } else { [255, 0, 0] };
            img.put_pixel(x, y, image::Rgb(c));
        }
    }
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png).unwrap();
    PageImage {
        png: png.into_inner(),
        width: 1224,
        height: 1584,
    }
}

struct FakeConverter {
    id: usize,
    shared: Arc<Shared>,
}

impl Converter for FakeConverter {
    fn convert(&self, req: &ConvertRequest) -> Result<Converted, ConvertError> {
        let s = &self.shared;
        if matches!(*s.mode.lock().unwrap(), Mode::Panic) {
            s.calls.lock().unwrap().push(Seen {
                path: req.path.clone(),
                full_page_ocr: req.full_page_ocr,
                existed: req.path.exists(),
                bytes: None,
                modes: None,
            });
            panic!("fixture converter panic");
        }
        if s.no_reload.load(Ordering::SeqCst) && !s.unloads().is_empty() {
            s.violate("convert after unload");
        }
        s.converting.fetch_add(1, Ordering::SeqCst);
        s.calls.lock().unwrap().push(Seen {
            path: req.path.clone(),
            full_page_ocr: req.full_page_ocr,
            existed: req.path.exists(),
            bytes: std::fs::metadata(&req.path).ok().map(|m| m.len()),
            modes: modes(&req.path),
        });
        s.started.fetch_add(1, Ordering::SeqCst);
        let delay = s.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay));
        }
        let mode = s.mode.lock().unwrap().clone();
        let result = match mode {
            Mode::Ok => Ok(MARKDOWN.to_string()),
            Mode::Fail(msg) => Err(ConvertError(msg)),
            Mode::Block => {
                if s.gate.wait() {
                    Ok(MARKDOWN.to_string())
                } else {
                    Err(ConvertError("fixture gate timed out".into()))
                }
            }
            Mode::Large(n) => Ok("x".repeat(n)),
            Mode::Placeholder => Ok(format!("{MARKDOWN}\n<!-- image -->\n")),
            Mode::Panic => unreachable!("handled above"),
        };
        s.converting.fetch_sub(1, Ordering::SeqCst);
        s.finished.fetch_add(1, Ordering::SeqCst);
        result.map(|markdown| Converted {
            markdown,
            document: with_picture_image(serde_json::from_str(FIXTURE).unwrap()),
            num_pages: 2,
        })
    }

    fn render_page(
        &self,
        _pdf: &[u8],
        _page_no: usize,
        _scale: f32,
    ) -> Result<PageImage, ConvertError> {
        self.shared.renders.fetch_add(1, Ordering::SeqCst);
        Ok(fixture_page())
    }

    fn unload(&self) {
        if self.shared.converting.load(Ordering::SeqCst) != 0 {
            self.shared.violate("unload during conversion");
        }
        self.shared.unloads.lock().unwrap().push(self.id);
    }

    fn version(&self) -> &'static str {
        FAKE_VERSION
    }
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn config(models: &Path, extra: &[(&str, &str)]) -> Config {
    let mut env: HashMap<String, String> = extra
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    env.insert(
        "DOCLING_RS_MODELS_DIR".into(),
        models.to_str().unwrap().into(),
    );
    Config::from_lookup(|k| env.get(k).cloned()).unwrap()
}

fn models_dir() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    for m in REQUIRED_MODELS {
        let p = d.path().join(m);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"").unwrap();
    }
    d
}

struct Service {
    service: Arc<ExtractorService<FakeConverter>>,
    shared: Arc<Shared>,
    config: Config,
    work: tempfile::TempDir,
    /// Where the service makes each request's private upload directory; the
    /// system temp directory in production.
    _uploads: tempfile::TempDir,
    _models: tempfile::TempDir,
}

impl Service {
    fn new(extra: &[(&str, &str)]) -> Self {
        let models = models_dir();
        let config = config(models.path(), extra);
        let shared = Arc::new(Shared::default());
        let workers = (0..config.workers)
            .map(|id| FakeConverter {
                id,
                shared: shared.clone(),
            })
            .collect();
        let uploads = tempfile::tempdir().unwrap();
        let service = Arc::new(
            ExtractorService::with_upload_root(
                config.clone(),
                workers,
                uploads.path().to_path_buf(),
            )
            .unwrap(),
        );
        Self {
            service,
            shared,
            config,
            work: tempfile::tempdir().unwrap(),
            _uploads: uploads,
            _models: models,
        }
    }

    fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.work.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// No upload, and no request's private directory, is left behind.
    fn upload_dir_is_empty(&self) -> bool {
        std::fs::read_dir(self.service.upload_root())
            .unwrap()
            .next()
            .is_none()
    }
}

struct Harness {
    svc: Service,
    client: ExtractionClient,
    /// The generated client, for RPCs `ExtractionClient` does not wrap yet.
    raw: ExtractionServiceClient<tonic::transport::Channel>,
    server: tokio::task::JoinHandle<()>,
    _sock: tempfile::TempDir,
}

impl std::ops::Deref for Harness {
    type Target = Service;
    fn deref(&self) -> &Service {
        &self.svc
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn harness(extra: &[(&str, &str)]) -> Harness {
    let svc = Service::new(extra);
    let sock = tempfile::tempdir().unwrap();
    let path = sock.path().join("extract.sock");
    let listener = tokio::net::UnixListener::bind(&path).unwrap();
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        Some((next, listener))
    });
    let grpc = grpc_server(svc.service.clone());
    let server = tokio::spawn(async move {
        server_builder()
            .add_service(grpc)
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let client = ExtractionClient::connect_unix_at(&path).await.unwrap();
    let raw_path = path.clone();
    let channel = tonic::transport::Endpoint::from_static("http://[::]:50051")
        .connect_with_connector(tower::service_fn(move |_: tonic::transport::Uri| {
            let p = raw_path.clone();
            async move {
                Ok::<_, std::io::Error>(hyper_util::rt::TokioIo::new(
                    tokio::net::UnixStream::connect(p).await?,
                ))
            }
        }))
        .await
        .unwrap();
    Harness {
        svc,
        client,
        raw: ExtractionServiceClient::new(channel),
        server,
        _sock: sock,
    }
}

fn status(err: ExtractionError) -> tonic::Status {
    match err {
        ExtractionError::Status(s) => *s,
        other => panic!("expected a gRPC status, got {other}"),
    }
}

async fn until(what: &str, f: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !f() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

fn upload(name: &str, content: &[u8]) -> ExtractRequest {
    ExtractRequest {
        file_path: name.into(),
        content: content.to_vec(),
        extract_tables: true,
        extract_equations: true,
        extract_images: true,
        ..Default::default()
    }
}

fn tar_gz(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut builder = tar::Builder::new(Vec::new());
    for (name, data) in files {
        let mut header = tar::Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        builder.append_data(&mut header, name, *data).unwrap();
    }
    gzip(&builder.into_inner().unwrap())
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gz.write_all(bytes).unwrap();
    gz.finish().unwrap()
}

const PAPER_TEX: &[u8] =
    b"\\documentclass{article}\n\\begin{document}\nHello $x^2$.\n\\end{document}\n";

fn keys(meta: &HashMap<String, String>) -> BTreeSet<&str> {
    meta.keys().map(String::as_str).collect()
}

const CONVERTED_KEYS: [&str; 11] = [
    "conversion_status",
    "docling_rs_version",
    "extractor",
    "format",
    "formula_enrichment",
    "num_pages",
    "ocr",
    "ocr_mode",
    "picture_ocr",
    "scanned",
    "source",
];

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

#[test]
fn route_by_lowercase_extension() {
    let cases = [
        ("paper.pdf", Route::DoclingPdf),
        ("PAPER.PDF", Route::DoclingPdf),
        ("guide.rst", Route::Passthrough),
        ("src.tar.gz", Route::LatexArchive),
        ("SRC.TAR.GZ", Route::LatexArchive),
        ("src.tgz", Route::LatexArchive),
        ("main.tex.gz", Route::LatexArchive),
        ("notes.md", Route::Docling),
        ("notes.markdown", Route::Docling),
        ("notes.txt", Route::Docling),
        ("paper.tex", Route::Docling),
        ("deck.pptx", Route::Docling),
        ("song.wav", Route::Docling),
        ("unknown.xyz", Route::Docling),
        // R23: read as text, never parsed by docling.rs (security fix F1).
        ("doc.json", Route::Passthrough),
        ("DOC.JSON", Route::Passthrough),
        ("Makefile", Route::Docling),
    ];
    for (name, expected) in cases {
        assert_eq!(route(Path::new(name)), expected, "{name}");
    }
    for ext in ["py", "rs", "cu", "cpp", "c", "js", "ts", "go", "java"] {
        let name = format!("code.{ext}");
        assert_eq!(route(Path::new(&name)), Route::Passthrough, "{name}");
    }
}

// ---------------------------------------------------------------------------
// The response contract
// ---------------------------------------------------------------------------

#[tokio::test]
async fn extract_maps_every_field_the_client_reads() {
    let h = harness(&[]).await;
    let path = h.file("paper.md", b"# A Small Paper\n");
    let opts = ExtractOptions {
        include_reading_document: true,
        ..ExtractOptions::all()
    };
    let r = h.client.extract_file(&path, opts).await.unwrap();

    assert_eq!(r.full_text, MARKDOWN);
    assert_eq!(r.source_type, SourceType::Markdown);
    assert_eq!(r.tables.len(), 1);
    assert_eq!(r.tables[0].caption, "Table 1: Results.");
    assert!(r.tables[0].content.starts_with("| "));
    assert_eq!(r.equations.len(), 2);
    assert_eq!(r.equations[0].latex, "E = mc^2");
    assert_eq!(r.images.len(), 1);
    assert_eq!(r.images[0].path, "");

    let m = &r.metadata;
    assert_eq!(keys(m), CONVERTED_KEYS.into_iter().collect());
    assert_eq!(m["extractor"], "docling-rs");
    assert_eq!(m["docling_rs_version"], FAKE_VERSION);
    assert_eq!(m["source"], path.to_str().unwrap());
    assert_eq!(m["format"], "md");
    assert_eq!(m["ocr"], "true");
    assert_eq!(m["ocr_mode"], "auto");
    assert_eq!(m["scanned"], "false");
    assert_eq!(m["picture_ocr"], "true");
    assert_eq!(m["formula_enrichment"], "true");
    assert_eq!(m["conversion_status"], "success");
    assert_eq!(m["num_pages"], "2");

    let reading: serde_json::Value = serde_json::from_str(&r.reading_document_json).unwrap();
    assert_eq!(reading["format"], "docling-blocks-v1");
    assert!(!reading["blocks"].as_array().unwrap().is_empty());
    assert_eq!(reading["page_count"], 2);

    let calls = h.shared.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].path, path);
    assert!(!calls[0].full_page_ocr);

    // The reading view is opt-in.
    let r = h
        .client
        .extract_file(&path, ExtractOptions::all())
        .await
        .unwrap();
    assert!(r.reading_document_json.is_empty());
}

#[tokio::test]
async fn crops_and_offsets_arrive_only_when_asked() {
    let mut h = harness(&[]).await;
    h.shared.set_mode(Mode::Placeholder);
    let path = h.file("paper.md", b"# A Small Paper\n");
    let asked = ExtractOptions {
        include_image_bytes: true,
        ..ExtractOptions::all()
    };
    let r = h.client.extract_file(&path, asked).await.unwrap();
    let picture = &r.images[0];
    assert_eq!(
        picture.text_offset,
        r.full_text.find("<!-- image -->").unwrap() as i64
    );
    assert_eq!(picture.mime_type, "image/jpeg");
    assert!(!picture.image.is_empty());

    let r = h
        .client
        .extract_file(&path, ExtractOptions::all())
        .await
        .unwrap();
    assert!(r.images[0].image.is_empty() && r.images[0].mime_type.is_empty());
    // The extractor still sends the offset without a crop, but the client
    // reads an offset only beside a crop, because an extractor older than
    // the field sends 0 for every picture and never a crop.
    assert_eq!(r.images[0].text_offset, -1);
    let wire = h
        .raw
        .extract(ExtractRequest {
            file_path: path.to_string_lossy().into_owned(),
            extract_images: true,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(wire.images[0].image.is_empty());
    assert!(wire.images[0].text_offset >= 0);
}

#[tokio::test]
async fn pdf_route_passes_scanned_verdict() {
    let h = harness(&[]).await;
    let scan = write_pdf(
        h.work.path(),
        "scan.pdf",
        &[PageSpec::scanned(), PageSpec::scanned()],
    );
    let r = h
        .client
        .extract_file(&scan, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.source_type, SourceType::Pdf);
    assert_eq!(r.metadata["scanned"], "true");
    assert_eq!(r.metadata["ocr_mode"], "full_page");
    assert_eq!(r.metadata["format"], "pdf");

    let born = write_pdf(h.work.path(), "born.pdf", &[PageSpec::born_digital()]);
    let r = h
        .client
        .extract_file(&born, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.metadata["scanned"], "false");
    assert_eq!(r.metadata["ocr_mode"], "auto");

    let calls = h.shared.calls();
    assert_eq!(calls.len(), 2);
    assert!(
        calls[0].full_page_ocr,
        "scanned PDF must force full-page OCR"
    );
    assert!(!calls[1].full_page_ocr);
}

/// s18: a PDF over `HADES_EXTRACTOR_MAX_PAGES` (default 2,000) is refused by
/// name before a converter sees it, by path and as an upload, and the refusal
/// frees its lease and its upload. A file of exactly the cap converts.
#[tokio::test]
async fn pdf_over_the_page_cap_is_refused_before_conversion() {
    // One worker, so a refusal that kept its lease would stall the last
    // request below instead of leaving it a spare worker.
    let h = harness(&[("HADES_EXTRACTOR_WORKERS", "1")]).await;
    let pages = vec![PageSpec::letter(); 2001];
    let path = write_pdf(h.work.path(), "long.pdf", &pages);
    let s = status(
        h.client
            .extract_file(&path, ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::InvalidArgument);
    assert_eq!(
        s.message(),
        "PDF has 2001 pages, over HADES_EXTRACTOR_MAX_PAGES (2000)"
    );
    assert!(h.shared.calls().is_empty(), "the converter must not run");

    let s = status(
        h.client
            .extract_bytes("long.pdf", build_pdf(&pages), ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::InvalidArgument);
    assert!(h.upload_dir_is_empty());

    let ok = write_pdf(h.work.path(), "ok.pdf", &vec![PageSpec::letter(); 2000]);
    let r = tokio::time::timeout(
        Duration::from_secs(20),
        h.client.extract_file(&ok, ExtractOptions::all()),
    )
    .await
    .expect("a refusal must free its worker")
    .unwrap();
    assert_eq!(r.metadata["format"], "pdf");
    assert_eq!(h.shared.calls().len(), 1);
}

/// docling.rs reads a file whose extension it does not know by its bytes, so
/// a PDF named `.bin`, or with no extension, reaches its PDF pipeline through
/// the generic route. The cap follows the format docling.rs will use, not the
/// route's extension.
#[tokio::test]
async fn pdf_bytes_under_another_name_are_capped() {
    let h = harness(&[]).await;
    let bytes = build_pdf(&vec![PageSpec::letter(); 2001]);
    for name in ["long.bin", "long"] {
        let path = h.file(name, &bytes);
        let s = status(
            h.client
                .extract_file(&path, ExtractOptions::all())
                .await
                .unwrap_err(),
        );
        assert_eq!(s.code(), Code::InvalidArgument, "{name}");
    }
    let s = status(
        h.client
            .extract_bytes("long.bin", bytes, ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::InvalidArgument);
    assert!(h.shared.calls().is_empty(), "the converter must not run");
    assert!(h.upload_dir_is_empty());
}

/// docling.rs retries a file that is not what its name says as what its bytes
/// say, so a PDF under a known other extension reaches the PDF pipeline too.
#[tokio::test]
async fn pdf_bytes_under_a_known_other_extension_are_capped() {
    let h = harness(&[]).await;
    let bytes = build_pdf(&vec![PageSpec::letter(); 2001]);
    for name in ["long.docx", "long.png", "long.html"] {
        let path = h.file(name, &bytes);
        for result in [
            h.client.extract_file(&path, ExtractOptions::all()).await,
            h.client
                .extract_bytes(name, bytes.clone(), ExtractOptions::all())
                .await,
        ] {
            let s = status(result.unwrap_err());
            assert_eq!(s.code(), Code::InvalidArgument, "{name}");
        }
    }
    assert!(h.shared.calls().is_empty(), "the converter must not run");
    assert!(h.upload_dir_is_empty());

    // What is not a PDF still reaches the converter under such a name.
    let path = h.file("notes.docx", b"PK\x03\x04 not a PDF");
    h.client
        .extract_file(&path, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(h.shared.calls().len(), 1);
}

#[tokio::test]
async fn page_cap_zero_converts_any_length() {
    let h = harness(&[("HADES_EXTRACTOR_MAX_PAGES", "0")]).await;
    let path = write_pdf(h.work.path(), "long.pdf", &vec![PageSpec::letter(); 2001]);
    h.client
        .extract_file(&path, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(h.shared.calls().len(), 1);
}

#[tokio::test]
async fn undetectable_pdf_converts_with_auto_ocr() {
    let h = harness(&[]).await;
    let path = h.file("garbage.pdf", b"this is not a PDF at all");
    let r = h
        .client
        .extract_file(&path, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.metadata["scanned"], "unknown");
    assert_eq!(r.metadata["ocr_mode"], "auto");
    let calls = h.shared.calls();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].full_page_ocr);
}

#[tokio::test]
async fn rst_and_code_pass_through_without_converter() {
    let h = harness(&[]).await;
    let rst = h.file("guide.rst", b"caf\xe9 notes\n");
    let r = h
        .client
        .extract_file(&rst, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.full_text, "caf\u{FFFD} notes\n");
    assert_eq!(r.source_type, SourceType::Text);
    assert_eq!(
        keys(&r.metadata),
        BTreeSet::from(["conversion_status", "extractor", "format", "source"])
    );
    assert_eq!(r.metadata["extractor"], "docling-rs");
    assert_eq!(r.metadata["format"], "rst");
    assert_eq!(r.metadata["conversion_status"], "success");

    let code = h.file("kernel.py", b"def f():\n    return 1\n");
    let r = h
        .client
        .extract_file(&code, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.full_text, "def f():\n    return 1\n");
    assert_eq!(r.source_type, SourceType::Code);

    let r = h
        .client
        .extract_bytes("up.rs", b"fn main() {}\n".to_vec(), ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.full_text, "fn main() {}\n");

    assert!(h.shared.calls().is_empty(), "passthrough must not convert");
    assert!(h.upload_dir_is_empty());
}

#[tokio::test]
async fn latex_archive_converts_main_tex() {
    let h = harness(&[]).await;
    let archive = h.file(
        "src.tar.gz",
        &tar_gz(&[("paper.tex", PAPER_TEX), ("fig.txt", b"figure")]),
    );
    let r = h
        .client
        .extract_file(&archive, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.source_type, SourceType::Latex);
    assert_eq!(r.full_text, MARKDOWN);
    assert_eq!(r.metadata["format"], "gz");
    assert_eq!(r.metadata["source"], archive.to_str().unwrap());

    let calls = h.shared.calls();
    assert_eq!(calls.len(), 1);
    let main = &calls[0].path;
    assert!(main.ends_with("paper.tex"), "{}", main.display());
    assert!(calls[0].existed);
    assert!(!main.exists(), "unpacked source must be removed");
    assert!(
        !main.parent().unwrap().exists(),
        "unpack dir must be removed"
    );
}

/// Python's LaTeX backend wording: "LaTeX extraction failed: …", and
/// "No .tex files found in archive" when there is nothing to convert.
#[tokio::test]
async fn latex_archive_errors_keep_python_text() {
    let h = harness(&[]).await;
    let no_tex = h.file("figs.tar.gz", &tar_gz(&[("fig.txt", b"figure")]));
    let s = status(
        h.client
            .extract_file(&no_tex, ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::Internal);
    assert!(
        s.message().starts_with("LaTeX extraction failed: "),
        "{}",
        s.message()
    );
    assert!(
        s.message().contains("No .tex files found in archive"),
        "{}",
        s.message()
    );
    assert!(h.shared.calls().is_empty());
}

/// Python never consulted the OCR policy on its LaTeX archive path.
#[tokio::test]
async fn latex_archive_ignores_ocr_policy() {
    let h = harness(&[("HADES_EXTRACTOR_OCR", "false")]).await;
    let archive = h.file("src.tar.gz", &tar_gz(&[("paper.tex", PAPER_TEX)]));
    let ocr = ExtractOptions {
        use_ocr: true,
        ..ExtractOptions::all()
    };
    let r = h.client.extract_file(&archive, ocr).await.unwrap();
    assert_eq!(r.source_type, SourceType::Latex);
    assert!(h.shared.calls()[0].path.ends_with("paper.tex"));
}

// ---------------------------------------------------------------------------
// Review Focus 1: hostile upload names
// ---------------------------------------------------------------------------

#[tokio::test]
async fn hostile_upload_name_stays_in_private_dir() {
    let h = harness(&[]).await;
    let pdf = build_pdf(&[PageSpec::born_digital()]);
    let cases: [(&str, &[u8], Option<&str>); 4] = [
        ("../../etc/evil.pdf", &pdf, Some("pdf")),
        ("/etc/evil.pdf", &pdf, Some("pdf")),
        ("../../etc/evil", b"plain words", None),
        ("..", b"plain words", None),
    ];
    for (name, content, ext) in cases {
        h.client
            .extract_bytes(name, content.to_vec(), ExtractOptions::all())
            .await
            .unwrap();
        let seen = h.shared.calls().pop().unwrap();
        let private = seen.path.parent().unwrap();
        assert_eq!(
            private.parent().unwrap(),
            h.service.upload_root(),
            "{name} escaped the private dir"
        );
        assert_eq!(
            seen.path.extension().and_then(|e| e.to_str()),
            ext,
            "{name}"
        );
        assert!(seen.existed);
        assert_eq!(seen.bytes, Some(content.len() as u64));
        assert!(!seen.path.exists(), "upload must be removed");
    }
    assert!(h.upload_dir_is_empty());
}

/// R12(a): archive detection reads the name, so an upload keeps `.tar.gz`.
#[tokio::test]
async fn upload_keeps_compound_tar_gz_suffix() {
    let h = harness(&[]).await;
    let archive = tar_gz(&[("paper.tex", PAPER_TEX)]);
    let r = h
        .client
        .extract_bytes("../../etc/evil.tar.gz", archive, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.source_type, SourceType::Latex);
    assert!(h.shared.calls()[0].path.ends_with("paper.tex"));

    // A gzipped non-tar named .tar.gz is refused as "not a tar archive". Had
    // the temp file kept only ".gz", it would have been read as a lone .tex.
    let plain = gzip(PAPER_TEX);
    let err = h
        .client
        .extract_bytes("fake.tar.gz", plain.clone(), ExtractOptions::all())
        .await
        .unwrap_err();
    let s = status(err);
    assert_eq!(s.code(), Code::Internal);
    assert!(s.message().contains("not a tar archive"), "{}", s.message());
    assert!(
        s.message().starts_with("LaTeX extraction failed: "),
        "{}",
        s.message()
    );

    h.client
        .extract_bytes("main.tex.gz", plain, ExtractOptions::all())
        .await
        .unwrap();
    assert!(h.shared.calls()[1].path.ends_with("main.tex"));
    assert!(h.upload_dir_is_empty());
}

/// Each upload gets a private directory of its own, made for the request and
/// removed with it. The service used to make one directory at startup, in
/// /tmp, where systemd-tmpfiles ages out contents after 10 days, even inside
/// PrivateTmp: after that much idle time every upload failed with "Failed to
/// store upload" until a restart. Nothing is made at startup now, so there is
/// nothing to age out between requests.
#[tokio::test]
async fn each_upload_gets_its_own_private_dir() {
    let h = harness(&[]).await;
    assert!(h.upload_dir_is_empty(), "nothing may be made at startup");
    let mut dirs = Vec::new();
    for name in ["first.md", "second.md"] {
        h.client
            .extract_bytes(name, b"# hi\n".to_vec(), ExtractOptions::all())
            .await
            .unwrap();
        let seen = h.shared.calls().pop().unwrap();
        let dir = seen.path.parent().unwrap().to_path_buf();
        assert_eq!(dir.parent().unwrap(), h.service.upload_root());
        assert_eq!(
            seen.modes,
            Some((0o600, 0o700)),
            "{name}: only the service user may read the upload"
        );
        assert!(!dir.exists(), "{name}: the private dir must be removed");
        // What tmpfiles ages out is whatever sits under the root between
        // requests: nothing.
        assert!(h.upload_dir_is_empty());
        dirs.push(dir);
    }
    assert_ne!(dirs[0], dirs[1], "a directory was reused across requests");
}

// ---------------------------------------------------------------------------
// Review Focus 2 and 3: path errors and converter errors fail closed
// ---------------------------------------------------------------------------

/// Passthrough returns the whole file as `full_text`, which cannot travel in
/// a response larger than `MAX_MESSAGE_BYTES`. A larger file is refused by
/// its size instead of being read into memory and failing at encoding.
#[tokio::test]
async fn oversized_passthrough_file_is_refused() {
    let h = harness(&[]).await;
    for name in ["big.rst", "big.py"] {
        let path = h.work.path().join(name);
        std::fs::File::create(&path)
            .unwrap()
            .set_len(MAX_MESSAGE_BYTES as u64 + 1)
            .unwrap();
        let s = status(
            h.client
                .extract_file(&path, ExtractOptions::all())
                .await
                .unwrap_err(),
        );
        assert_eq!(s.code(), Code::Internal, "{name}");
        assert_eq!(
            s.message(),
            format!("File size exceeds limit of {MAX_MESSAGE_BYTES} bytes"),
            "{name}"
        );
    }
    assert!(h.shared.calls().is_empty(), "passthrough must not convert");
}

/// The input ceiling holds on every route, by path and by upload, and the
/// refusal names it. The path case is a sparse file, refused by its size.
#[tokio::test]
async fn input_over_the_byte_ceiling_is_refused_by_name() {
    let h = harness(&[]).await;
    assert_eq!(MAX_INPUT_BYTES, 512 * MIB as u64);
    let refused = |code: Code, message: &str, name: &str| {
        assert_eq!(code, Code::InvalidArgument, "{name}: {message}");
        assert!(message.contains("MAX_INPUT_BYTES"), "{name}: {message}");
    };
    for name in ["big.pdf", "big.docx", "big.bin", "big.rst", "big.tar.gz"] {
        let path = h.work.path().join(name);
        std::fs::File::create(&path)
            .unwrap()
            .set_len(MAX_INPUT_BYTES + 1)
            .unwrap();
        let s = status(
            h.client
                .extract_file(&path, ExtractOptions::all())
                .await
                .unwrap_err(),
        );
        refused(s.code(), s.message(), name);
    }
    // Called directly: the gRPC message limit would refuse this first. The
    // zeroed pages are never touched, so this costs no memory.
    let s = h
        .service
        .extract(tonic::Request::new(ExtractRequest {
            file_path: "big.md".into(),
            content: vec![0; MAX_INPUT_BYTES as usize + 1],
            ..Default::default()
        }))
        .await
        .unwrap_err();
    refused(s.code(), s.message(), "inline");
    assert!(h.shared.calls().is_empty(), "the converter must not run");
    assert!(h.upload_dir_is_empty());
    assert_eq!(h.service.in_flight(), 0);
}

#[tokio::test]
async fn missing_directory_and_unreadable_paths_fail() {
    let h = harness(&[]).await;
    for ext in ["md", "rst", "pdf"] {
        let missing = h.work.path().join(format!("missing.{ext}"));
        let s = status(
            h.client
                .extract_file(&missing, ExtractOptions::all())
                .await
                .unwrap_err(),
        );
        assert_eq!(s.code(), Code::Internal, "{ext}");
        assert!(s.message().contains("File not found"), "{}", s.message());

        let dir = h.work.path().join(format!("dir.{ext}"));
        std::fs::create_dir(&dir).unwrap();
        let s = status(
            h.client
                .extract_file(&dir, ExtractOptions::all())
                .await
                .unwrap_err(),
        );
        assert_eq!(s.code(), Code::Internal, "{ext}");
        assert!(
            s.message().contains("not a regular file"),
            "{}",
            s.message()
        );
        assert!(s.message().starts_with("Not a file: "), "{}", s.message());

        let locked = h.file(&format!("locked.{ext}"), b"secret");
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        // Root reads anything, so the permission case only holds for a user.
        if std::fs::read(&locked).is_err() {
            let s = status(
                h.client
                    .extract_file(&locked, ExtractOptions::all())
                    .await
                    .unwrap_err(),
            );
            assert_eq!(s.code(), Code::Internal, "{ext}");
            assert!(s.message().contains("Permission denied"), "{}", s.message());
        }
    }
    assert!(h.shared.calls().is_empty());
    assert_eq!(h.service.in_flight(), 0);
}

#[tokio::test]
async fn converter_error_is_internal_not_success() {
    let h = harness(&[]).await;
    h.shared
        .set_mode(Mode::Fail("fixture converter failure".into()));
    let path = h.file("paper.md", b"# x\n");
    let s = status(
        h.client
            .extract_file(&path, ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::Internal);
    assert!(
        s.message().contains("fixture converter failure"),
        "{}",
        s.message()
    );
    assert_eq!(h.service.in_flight(), 0);

    // The worker went back to the pool: the next request converts.
    h.shared.set_mode(Mode::Ok);
    h.client
        .extract_file(&path, ExtractOptions::all())
        .await
        .unwrap();
}

/// In-flight accounting, the worker and the upload survive a converter panic:
/// guards release them during unwinding, not a decrement on the happy path.
#[tokio::test]
async fn converter_panic_releases_worker_and_count() {
    let h = harness(&[("HADES_EXTRACTOR_WORKERS", "1")]).await;
    h.shared.set_mode(Mode::Panic);
    let s = status(
        h.client
            .extract_bytes("boom.md", b"# x\n".to_vec(), ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::Internal);
    assert!(s.message().contains("panicked"), "{}", s.message());
    let upload = h.shared.calls()[0].path.clone();
    assert!(!upload.exists(), "upload must be removed after a panic");
    assert_eq!(h.service.in_flight(), 0);

    // The only worker went back to the pool.
    h.shared.set_mode(Mode::Ok);
    tokio::time::timeout(
        Duration::from_secs(5),
        h.client
            .extract_bytes("again.md", b"# x\n".to_vec(), ExtractOptions::all()),
    )
    .await
    .expect("worker lost after a panic")
    .unwrap();
}

// ---------------------------------------------------------------------------
// Review Focus 4: cancellation and lifecycle
// ---------------------------------------------------------------------------

#[tokio::test]
async fn client_disconnect_does_not_cancel_work() {
    let h = harness(&[]).await;
    h.shared.set_mode(Mode::Block);
    let client = h.client.clone();
    let call = tokio::spawn(async move {
        client
            .extract_bytes("upload.md", b"# hi\n".to_vec(), ExtractOptions::all())
            .await
    });
    until("conversion to start", || {
        h.shared.started.load(Ordering::SeqCst) == 1
    })
    .await;
    let upload = h.shared.calls()[0].path.clone();
    assert!(upload.exists());
    assert_eq!(h.service.in_flight(), 1);

    call.abort();
    assert!(call.await.unwrap_err().is_cancelled());
    // Let the server see the reset stream and drop its handler future.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(h.service.in_flight(), 1, "admitted work was cancelled");
    assert!(upload.exists(), "upload removed while still converting");
    assert_eq!(h.shared.finished.load(Ordering::SeqCst), 0);

    h.shared.gate.release();
    until("abandoned work to finish", || {
        h.shared.finished.load(Ordering::SeqCst) == 1 && h.service.in_flight() == 0
    })
    .await;
    assert!(
        !upload.exists(),
        "upload must be removed after the work ends"
    );

    // The worker went back to the pool.
    h.shared.set_mode(Mode::Ok);
    h.client
        .extract_bytes("again.md", b"# hi\n".to_vec(), ExtractOptions::all())
        .await
        .unwrap();
    assert!(h.upload_dir_is_empty());
}

/// The same property without a transport in between: the handler future is
/// polled until the work starts, then dropped.
#[tokio::test]
async fn dropped_handler_future_does_not_cancel_work() {
    let s = Service::new(&[]);
    s.shared.set_mode(Mode::Block);
    let service = s.service.clone();
    let mut fut = Box::pin(async move {
        ExtractionService::extract(&*service, tonic::Request::new(upload("u.md", b"# hi\n"))).await
    });
    tokio::select! {
        biased;
        _ = &mut fut => panic!("blocked request finished"),
        _ = until("conversion to start", || s.shared.started.load(Ordering::SeqCst) == 1) => {}
    }
    drop(fut);
    let upload_path = s.shared.calls()[0].path.clone();
    assert_eq!(s.service.in_flight(), 1);
    assert!(upload_path.exists());

    s.shared.gate.release();
    until("dropped work to finish", || {
        s.shared.finished.load(Ordering::SeqCst) == 1 && s.service.in_flight() == 0
    })
    .await;
    assert!(!upload_path.exists());
}

#[tokio::test]
async fn admission_closes_and_drain_waits() {
    let h = harness(&[("HADES_EXTRACTOR_WORKERS", "2")]).await;
    h.shared.set_mode(Mode::Block);
    let client = h.client.clone();
    let first = tokio::spawn(async move {
        client
            .extract_bytes("first.md", b"# hi\n".to_vec(), ExtractOptions::all())
            .await
    });
    until("conversion to start", || {
        h.shared.started.load(Ordering::SeqCst) == 1
    })
    .await;

    h.service.stop_admission();
    let s = status(
        h.client
            .extract_bytes("late.md", b"# hi\n".to_vec(), ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::Unavailable);

    let service = h.service.clone();
    let drain = tokio::spawn(async move { service.drain_and_unload().await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!drain.is_finished(), "drain returned with work in flight");
    assert!(
        h.shared.unloads().is_empty(),
        "unloaded under admitted work"
    );

    h.shared.gate.release();
    let r = first.await.unwrap().unwrap();
    assert_eq!(r.full_text, MARKDOWN);
    tokio::time::timeout(Duration::from_secs(5), drain)
        .await
        .expect("drain must finish once work ends")
        .unwrap();
    let mut unloads = h.shared.unloads();
    unloads.sort_unstable();
    assert_eq!(unloads, vec![0, 1], "unload once per worker");

    // A second drain is a no-op.
    h.service.drain_and_unload().await;
    assert_eq!(h.shared.unloads().len(), 2);
    assert!(
        h.shared.violations().is_empty(),
        "{:?}",
        h.shared.violations()
    );
}

/// Requests in flight are capped at four per worker, queued and running
/// together, and a passthrough file counts though it never takes a worker.
/// Over the cap the client gets RESOURCE_EXHAUSTED, the count is unchanged,
/// and admitted work still completes; once it does, requests are admitted
/// again.
#[tokio::test]
async fn requests_over_the_in_flight_cap_are_refused() {
    let h = harness(&[("HADES_EXTRACTOR_WORKERS", "1")]).await;
    let cap = h.service.requests_in_flight_cap();
    assert_eq!(cap, 4);
    h.shared.set_mode(Mode::Block);
    let calls: Vec<_> = (0..cap)
        .map(|i| {
            let client = h.client.clone();
            tokio::spawn(async move {
                client
                    .extract_bytes(
                        &format!("q{i}.md"),
                        b"# hi\n".to_vec(),
                        ExtractOptions::all(),
                    )
                    .await
            })
        })
        .collect();
    // One converting on the only worker, the rest admitted and waiting for it.
    until("the cap to fill", || h.service.in_flight() == cap).await;
    assert_eq!(h.shared.started.load(Ordering::SeqCst), 1);

    let refused = |err| {
        let s = status(err);
        assert_eq!(s.code(), Code::ResourceExhausted, "{s:?}");
        assert_eq!(
            s.message(),
            "4 extraction requests in flight; retry with backoff"
        );
    };
    refused(
        h.client
            .extract_bytes("over.md", b"# hi\n".to_vec(), ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    let rst = h.file("guide.rst", b"notes\n");
    refused(
        h.client
            .extract_file(&rst, ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(h.service.in_flight(), cap, "a refusal must not count");

    h.shared.gate.release();
    for call in calls {
        assert_eq!(call.await.unwrap().unwrap().full_text, MARKDOWN);
    }
    until("admitted work to finish", || h.service.in_flight() == 0).await;
    let r = h
        .client
        .extract_file(&rst, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.full_text, "notes\n");
    assert!(h.upload_dir_is_empty());
}

/// The server takes a bounded number of calls at once on one connection, so
/// decoded messages cannot pile up ahead of admission. The rest wait in the
/// client and are answered in turn.
#[tokio::test]
async fn one_connection_runs_a_bounded_number_of_calls() {
    // Enough workers that the in-flight cap is above the stream limit.
    let h = harness(&[("HADES_EXTRACTOR_WORKERS", "16")]).await;
    let limit = MAX_CONCURRENT_STREAMS as usize;
    assert!(h.service.requests_in_flight_cap() > limit + 8);
    // One answered call first, so the client has the server's settings.
    h.client
        .extract_bytes("warm.md", b"# hi\n".to_vec(), ExtractOptions::all())
        .await
        .unwrap();
    until("the warm call to end", || h.service.in_flight() == 0).await;
    h.shared.set_mode(Mode::Block);
    let calls: Vec<_> = (0..limit + 8)
        .map(|i| {
            let client = h.client.clone();
            tokio::spawn(async move {
                client
                    .extract_bytes(
                        &format!("s{i}.md"),
                        b"# hi\n".to_vec(),
                        ExtractOptions::all(),
                    )
                    .await
            })
        })
        .collect();
    until("the streams to fill", || h.service.in_flight() >= limit).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(h.service.in_flight(), limit);

    h.shared.gate.release();
    for call in calls {
        assert_eq!(call.await.unwrap().unwrap().full_text, MARKDOWN);
    }
}

/// `stop_admission` and `drain_and_unload` racing requests admitted at the
/// same moment: every request either is refused or completes before any
/// unload, and nothing converts after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drain_does_not_race_admission() {
    for round in 0..25u64 {
        let s = Service::new(&[("HADES_EXTRACTOR_WORKERS", "2")]);
        s.shared.no_reload.store(true, Ordering::SeqCst);
        s.shared.delay_ms.store(2, Ordering::SeqCst);
        let mut tasks = Vec::new();
        // As many as the in-flight cap admits (8 for 2 workers), so the only
        // refusal is the drain's UNAVAILABLE; the cap has its own test.
        for i in 0..s.service.requests_in_flight_cap() {
            let service = s.service.clone();
            tasks.push(tokio::spawn(async move {
                let name = format!("r{i}.md");
                ExtractionService::extract(&*service, tonic::Request::new(upload(&name, b"# x\n")))
                    .await
            }));
        }
        tokio::time::sleep(Duration::from_millis(round % 5)).await;
        s.service.stop_admission();
        s.service.drain_and_unload().await;

        assert_eq!(s.service.in_flight(), 0, "round {round}");
        let (started, finished) = (
            s.shared.started.load(Ordering::SeqCst),
            s.shared.finished.load(Ordering::SeqCst),
        );
        assert_eq!(started, finished, "round {round}: drain returned mid-work");

        let mut ok = 0;
        for t in tasks {
            match t.await.unwrap() {
                Ok(_) => ok += 1,
                Err(status) => assert_eq!(status.code(), Code::Unavailable, "round {round}"),
            }
        }
        assert_eq!(ok, finished, "round {round}");
        let mut unloads = s.shared.unloads();
        unloads.sort_unstable();
        assert_eq!(unloads, vec![0, 1], "round {round}");
        assert!(
            s.shared.violations().is_empty(),
            "{:?}",
            s.shared.violations()
        );
        assert!(s.upload_dir_is_empty());
    }
}

#[tokio::test]
async fn idle_monitor_unloads_only_when_idle() {
    let h = harness(&[("HADES_EXTRACTOR_IDLE_TIMEOUT", "1")]).await;
    let monitor = tokio::spawn(h.service.clone().idle_monitor());

    // Nothing has loaded yet, so there is nothing to unload.
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert!(h.shared.unloads().is_empty(), "unloaded before any load");

    h.shared.set_mode(Mode::Block);
    let client = h.client.clone();
    let call = tokio::spawn(async move {
        client
            .extract_bytes("slow.md", b"# hi\n".to_vec(), ExtractOptions::all())
            .await
    });
    until("conversion to start", || {
        h.shared.started.load(Ordering::SeqCst) == 1
    })
    .await;
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert!(
        h.shared.unloads().is_empty(),
        "unloaded under a running request"
    );

    h.shared.gate.release();
    call.await.unwrap().unwrap();
    let workers = h.config.workers;
    until("idle unload", || h.shared.unloads().len() == workers).await;

    // Each worker unloaded once; it stays unloaded until a request loads it again.
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(h.shared.unloads().len(), workers, "one unload per worker");
    assert!(
        h.shared.violations().is_empty(),
        "{:?}",
        h.shared.violations()
    );

    // Closing admission ends the monitor.
    h.service.stop_admission();
    tokio::time::timeout(Duration::from_secs(5), monitor)
        .await
        .expect("idle monitor must stop once the service closes")
        .unwrap();
}

// ---------------------------------------------------------------------------
// Policy, size limits and capabilities
// ---------------------------------------------------------------------------

#[tokio::test]
async fn ocr_policy_mismatch_is_refused() {
    let h = harness(&[("HADES_EXTRACTOR_OCR", "false")]).await;
    let md = h.file("paper.md", b"# x\n");
    let ocr = ExtractOptions {
        use_ocr: true,
        ..ExtractOptions::all()
    };
    let s = status(h.client.extract_file(&md, ocr.clone()).await.unwrap_err());
    assert_eq!(s.code(), Code::Internal);
    assert!(
        s.message().contains("OCR differs from service policy"),
        "{}",
        s.message()
    );
    assert!(h.shared.calls().is_empty());

    // `false` defers to the service policy, as Python's falsy check did.
    let r = h
        .client
        .extract_file(&md, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.metadata["ocr"], "false");
    // Python's plain-text path never consulted the OCR policy.
    let rst = h.file("guide.rst", b"plain\n");
    h.client.extract_file(&rst, ocr.clone()).await.unwrap();

    // OCR on in the service: a request asking for it matches.
    let on = harness(&[]).await;
    let md = on.file("paper.md", b"# x\n");
    on.client.extract_file(&md, ocr).await.unwrap();
}

/// Python checked the path before the OCR policy, so a missing file is
/// reported as missing even when the request's OCR setting also differs.
#[tokio::test]
async fn missing_file_with_ocr_mismatch_reports_file_not_found() {
    let h = harness(&[("HADES_EXTRACTOR_OCR", "false")]).await;
    let ocr = ExtractOptions {
        use_ocr: true,
        ..ExtractOptions::all()
    };
    let missing = h.work.path().join("missing.md");
    let s = status(
        h.client
            .extract_file(&missing, ocr.clone())
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::Internal);
    assert!(s.message().contains("File not found"), "{}", s.message());

    let dir = h.work.path().join("dir.pdf");
    std::fs::create_dir(&dir).unwrap();
    let s = status(h.client.extract_file(&dir, ocr).await.unwrap_err());
    assert!(s.message().starts_with("Not a file: "), "{}", s.message());
    assert_eq!(h.service.in_flight(), 0);
}

#[tokio::test]
async fn full_8_mib_upload_and_12_mib_response_succeed() {
    let h = harness(&[]).await;
    h.shared.set_mode(Mode::Large(12 * MIB));
    let r = h
        .client
        .extract_bytes("large.md", vec![b'x'; 8 * MIB], ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.full_text.len(), 12 * MIB);
    assert_eq!(h.shared.calls()[0].bytes, Some(8 * MIB as u64));
}

#[tokio::test]
async fn capabilities_report_the_pinned_lists() {
    let h = harness(&[]).await;
    let info = h.client.capabilities().await.unwrap();
    assert!(h.client.health_check().await);
    assert_eq!(
        info.features,
        [
            "tables",
            "equations",
            "images",
            "render-region",
            "ocr",
            "latex",
            "docling-fail-closed",
            "formula-enrichment:true",
            "picture-ocr:true",
            "extractor:docling-rs",
        ]
    );
    assert!(!info.gpu_available);
    assert_eq!(READING_EXTENSIONS.len(), 75);
    assert_eq!(info.reading_extensions, READING_EXTENSIONS);
    let sorted: Vec<&str> = {
        let mut v = READING_EXTENSIONS.to_vec();
        v.sort_unstable();
        v.dedup();
        v
    };
    assert_eq!(
        READING_EXTENSIONS,
        sorted.as_slice(),
        "pinned list is sorted"
    );

    let supported = &info.supported_extensions;
    let mut expected: BTreeSet<&str> = READING_EXTENSIONS.iter().copied().collect();
    expected.extend([
        ".pdf",
        ".tex",
        ".gz",
        ".tar.gz",
        ".tgz",
        ".md",
        ".markdown",
        ".txt",
        ".text",
        ".rst",
        ".py",
        ".rs",
        ".cu",
        ".cpp",
        ".c",
        ".js",
        ".ts",
        ".go",
        ".java",
    ]);
    assert_eq!(
        supported.iter().map(String::as_str).collect::<Vec<_>>(),
        expected.into_iter().collect::<Vec<_>>(),
        "sorted, deduplicated union"
    );
    assert_eq!(
        info.supported_types,
        [
            SourceType::Pdf,
            SourceType::Latex,
            SourceType::Code,
            SourceType::Markdown,
            SourceType::Text,
        ]
        .map(i32::from)
    );

    let off = config(
        h._models.path(),
        &[
            ("HADES_EXTRACTOR_FORMULA_ENRICHMENT", "false"),
            ("HADES_EXTRACTOR_PICTURE_OCR", "0"),
        ],
    );
    let features = capabilities(&off).features;
    assert!(features.contains(&"formula-enrichment:false".to_string()));
    assert!(features.contains(&"picture-ocr:false".to_string()));
}

/// Port of `test_pinned_registry_and_rust_routing_agree`: what HADES routes
/// to the extractor is exactly what the extractor says it reads.
#[test]
fn document_extensions_are_all_supported() {
    let models = models_dir();
    let info = capabilities(&config(models.path(), &[]));
    let supported: BTreeSet<&str> = info
        .supported_extensions
        .iter()
        .map(String::as_str)
        .collect();
    for ext in document_extensions() {
        let dotted = format!(".{ext}");
        assert!(
            supported.contains(dotted.as_str()),
            "{dotted} is routed to the extractor but not supported"
        );
    }
    // The Python test's stronger form: the registry plus the HADES-native
    // spellings, no more and no less.
    let declared: BTreeSet<String> = document_extensions()
        .iter()
        .map(|e| format!(".{e}"))
        .collect();
    let mut expected: BTreeSet<String> = READING_EXTENSIONS.iter().map(|e| e.to_string()).collect();
    expected.extend([".rst", ".gz", ".tgz"].map(String::from));
    assert_eq!(declared, expected);
}

// ---------------------------------------------------------------------------
// docling JSON input (security fix F1), against the real docling.rs converter
// ---------------------------------------------------------------------------

/// The text the secret file holds. It must never come back to the client.
const SECRET: &str = "HADES secret marker 7f3a";

/// The real service over one `DoclingConverter`. The models directory holds
/// empty stand-ins: docling JSON never reaches the ML pipeline, and these
/// inputs must be refused before anything would load it.
struct Real {
    client: ExtractionClient,
    server: tokio::task::JoinHandle<()>,
    work: tempfile::TempDir,
    _sock: tempfile::TempDir,
    _models: tempfile::TempDir,
}

impl Drop for Real {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn real_harness() -> Real {
    use hades_extractor::docling_converter::DoclingConverter;
    let models = models_dir();
    let config = config(models.path(), &[("HADES_EXTRACTOR_WORKERS", "1")]);
    let workers = vec![DoclingConverter::new(&config)];
    let service = Arc::new(ExtractorService::new(config, workers).unwrap());
    let sock = tempfile::tempdir().unwrap();
    let path = sock.path().join("extract.sock");
    let listener = tokio::net::UnixListener::bind(&path).unwrap();
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        Some((next, listener))
    });
    let grpc = grpc_server(service);
    let server = tokio::spawn(async move {
        server_builder()
            .add_service(grpc)
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let client = ExtractionClient::connect_unix_at(&path).await.unwrap();
    Real {
        client,
        server,
        work: tempfile::tempdir().unwrap(),
        _sock: sock,
        _models: models,
    }
}

/// A DoclingDocument JSON, written by docling.rs from Markdown, whose one
/// picture references `uri` the way `--images referenced` writes it.
fn docling_json_referencing(uri: &str) -> Vec<u8> {
    let source = docling::SourceDocument::from_bytes(
        "source.md",
        docling::InputFormat::Md,
        b"# Title\n\nBody text.\n\n![figure](figure.png)\n".to_vec(),
    );
    let doc = docling::DocumentConverter::new()
        .convert(source)
        .expect("Markdown converts")
        .document;
    let mut json = doc.export_to_json_value();
    let pictures = json["pictures"].as_array_mut().expect("a pictures array");
    assert_eq!(pictures.len(), 1, "the fixture has one picture");
    pictures[0]["image"] = serde_json::json!({
        "mimetype": "image/png",
        "dpi": 72,
        "size": {"width": 1.0, "height": 1.0},
        "uri": uri,
    });
    serde_json::to_vec(&json).unwrap()
}

/// A readable file outside the request's directory, holding `SECRET`.
fn secret_file() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("secret.txt");
    std::fs::write(&path, SECRET).unwrap();
    (dir, path)
}

/// Whether the response or error carries the secret, its base64, or its path.
fn leaks(text: &str, secret_path: &Path) -> bool {
    use docling::base64::encode;
    text.contains(SECRET)
        || text.contains(&encode(SECRET.as_bytes()))
        || text.contains(secret_path.to_str().unwrap())
        || text.contains("secret.txt")
}

fn assert_refused(
    result: Result<hades_core::persephone::extraction::ExtractResult, ExtractionError>,
    secret_path: &Path,
    what: &str,
) {
    match result {
        Ok(r) => panic!(
            "{what}: docling JSON converted (leaked: {}): {:?}",
            leaks(&r.full_text, secret_path),
            r.full_text
        ),
        Err(e) => {
            let s = status(e);
            assert_eq!(s.code(), Code::Internal, "{what}: {}", s.message());
            assert!(!leaks(s.message(), secret_path), "{what}: {}", s.message());
        }
    }
}

/// F1 (R23): a `.json` is read as text, as code is, so docling.rs never
/// parses it and its docling-JSON backend, which reads any file a picture's
/// `uri` names, cannot run. The response is the raw JSON; the referenced
/// file's contents never appear.
#[tokio::test]
async fn json_extension_reads_as_text_and_reads_no_referenced_file() {
    let h = real_harness().await;
    let (_secret_dir, secret) = secret_file();
    let absolute = docling_json_referencing(secret.to_str().unwrap());
    let file_url = docling_json_referencing(&format!("file://{}", secret.display()));

    for (name, bytes) in [("doc.json", &absolute), ("doc.JSON", &file_url)] {
        let path = h.work.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        // The reading desk asks for the reading view (R26).
        let reading = ExtractOptions {
            include_reading_document: true,
            ..ExtractOptions::all()
        };
        let named = h
            .client
            .extract_file(&path, reading.clone())
            .await
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let uploaded = h
            .client
            .extract_bytes(name, bytes.clone(), reading)
            .await
            .unwrap_or_else(|e| panic!("upload {name}: {e}"));
        for (what, r) in [
            (name.to_string(), named),
            (format!("upload {name}"), uploaded),
        ] {
            assert_eq!(r.full_text.as_bytes(), bytes.as_slice(), "{what}");
            // hades-core's own acceptance check for a reading surface.
            let structured = hades_core::reading::structured_reading(&r.reading_document_json)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let blocks = structured["blocks"].as_array().unwrap();
            assert_eq!(blocks.len(), 1, "{what}");
            assert_eq!(blocks[0]["kind"], "code", "{what}");
            assert_eq!(blocks[0]["language"], "json", "{what}");
            assert_eq!(
                blocks[0]["text"].as_str(),
                Some(r.full_text.as_str()),
                "{what}"
            );
            assert!(blocks[0]["id"].is_string(), "{what}");
            assert!(!r.reading_document_json.contains(SECRET), "{what}");
            assert!(!r.full_text.contains(SECRET), "{what}");
            assert!(
                !r.full_text
                    .contains(&docling::base64::encode(SECRET.as_bytes())),
                "{what}"
            );
            // Passthrough's metadata: no docling.rs conversion ran.
            assert_eq!(
                keys(&r.metadata),
                BTreeSet::from(["conversion_status", "extractor", "format", "source"]),
                "{what}"
            );
            assert_eq!(r.metadata["format"], "json", "{what}");
        }
    }
}

/// R26: a `.json` reading view over the 4 MiB cap is refused by name, as
/// docling's are; the same file without the reading view still reads.
#[tokio::test]
async fn json_reading_view_over_the_cap_is_refused() {
    let h = harness(&[]).await;
    let mut big = b"[\"".to_vec();
    big.resize(4 * MIB + 16, b'x');
    big.extend_from_slice(b"\"]");
    let path = h.file("big.json", &big);
    let s = status(
        h.client
            .extract_file(
                &path,
                ExtractOptions {
                    include_reading_document: true,
                    ..ExtractOptions::all()
                },
            )
            .await
            .unwrap_err(),
    );
    assert_eq!(s.code(), Code::Internal);
    assert!(
        s.message().contains("over the 4194304 byte limit"),
        "{}",
        s.message()
    );
    let r = h
        .client
        .extract_file(&path, ExtractOptions::all())
        .await
        .unwrap();
    assert_eq!(r.full_text.len(), big.len());
    assert!(r.reading_document_json.is_empty());
    assert!(h.shared.calls().is_empty(), "passthrough must not convert");
}

/// F1: docling JSON that docling.rs would still see, with no extension or
/// one it does not know, is detected from its bytes and refused before
/// conversion.
#[tokio::test]
async fn docling_json_input_is_refused() {
    let h = real_harness().await;
    let (_secret_dir, secret) = secret_file();
    let absolute = docling_json_referencing(secret.to_str().unwrap());
    let file_url = docling_json_referencing(&format!("file://{}", secret.display()));

    for (name, bytes) in [
        // No extension, and one docling.rs does not know: it sniffs the bytes.
        ("doc", &absolute),
        ("doc.weird", &file_url),
    ] {
        let path = h.work.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let named = h.client.extract_file(&path, ExtractOptions::all()).await;
        assert_refused(named, &secret, name);
        let uploaded = h
            .client
            .extract_bytes(name, bytes.clone(), ExtractOptions::all())
            .await;
        assert_refused(uploaded, &secret, &format!("upload {name}"));
    }

    // The fixed message, without the caller's path or content.
    let path = h.work.path().join("plain");
    std::fs::write(&path, &absolute).unwrap();
    let s = status(
        h.client
            .extract_file(&path, ExtractOptions::all())
            .await
            .unwrap_err(),
    );
    assert_eq!(
        s.message(),
        "Docling extraction failed: Unsupported format: docling JSON input is not accepted"
    );

    // The service still converts after refusing.
    let md = h.work.path().join("note.md");
    std::fs::write(&md, "# Note\n\nStill converting.\n").unwrap();
    let r = h
        .client
        .extract_file(&md, ExtractOptions::all())
        .await
        .unwrap();
    assert!(r.full_text.contains("Still converting."), "{}", r.full_text);
}

/// docling.rs retries a failed conversion as the format its bytes sniff as.
/// In 2.100.1 that retry has no JSON arm, so docling JSON named as an Office
/// file cannot reach the docling-JSON backend today; this test guards a
/// future docling.rs whose retry gains one, which the converter's allowed
/// formats would still refuse.
#[tokio::test]
async fn docling_json_behind_another_extension_is_refused() {
    let h = real_harness().await;
    let (_secret_dir, secret) = secret_file();
    let bytes = docling_json_referencing(secret.to_str().unwrap());
    for name in ["doc.docx", "doc.pptx", "doc.xlsx", "doc.epub", "doc.odt"] {
        let path = h.work.path().join(name);
        std::fs::write(&path, &bytes).unwrap();
        let named = h.client.extract_file(&path, ExtractOptions::all()).await;
        assert_refused(named, &secret, name);
    }
}

// ---------------------------------------------------------------------------
// RenderRegion (s16)
// ---------------------------------------------------------------------------

fn sha_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A 200x200 pt box at (72, 72) from the top-left of a Letter page.
fn region(path: &Path, page_no: u32, max_side: u32, sha: &str) -> RenderRegionRequest {
    RenderRegionRequest {
        file_path: path.to_string_lossy().into_owned(),
        page_no,
        bbox: Some(BoundingBox {
            l: 72.0,
            t: 720.0,
            r: 272.0,
            b: 520.0,
            coord_origin: "BOTTOMLEFT".into(),
        }),
        max_side,
        expected_sha256: sha.into(),
    }
}

fn two_page_pdf(h: &Harness) -> (PathBuf, String) {
    let bytes = build_pdf(&[PageSpec::letter(), PageSpec::letter()]);
    let sha = sha_hex(&bytes);
    (h.file("two.pdf", &bytes), sha)
}

#[tokio::test]
async fn render_returns_the_cropped_region() {
    let mut h = harness(&[]).await;
    let (path, sha) = two_page_pdf(&h);
    // 200 pt at max_side 400 renders at scale 2.0, the fixture page's scale.
    let r = h
        .raw
        .render_region(region(&path, 2, 400, &sha))
        .await
        .unwrap()
        .into_inner();
    assert_eq!((r.width, r.height), (400, 400));
    let img = image::load_from_memory(&r.png).unwrap().to_rgb8();
    assert_eq!(img.dimensions(), (400, 400));
    assert_eq!(img.get_pixel(0, 0).0, [0, 0, 255], "the marked corner");
    assert_eq!(img.get_pixel(200, 200).0, [255, 0, 0]);
    assert_eq!(img.get_pixel(399, 399).0, [255, 0, 0]);

    // A smaller max_side scales the crop down, never up.
    let r = h
        .raw
        .render_region(region(&path, 1, 100, &sha))
        .await
        .unwrap()
        .into_inner();
    assert_eq!((r.width, r.height), (100, 100));
}

#[tokio::test]
async fn render_refuses_bytes_that_do_not_match_the_expected_hash() {
    let mut h = harness(&[]).await;
    let (path, _) = two_page_pdf(&h);
    let s = h
        .raw
        .render_region(region(&path, 1, 400, &sha_hex(b"another file")))
        .await
        .unwrap_err();
    assert_eq!(s.code(), Code::FailedPrecondition);
}

#[tokio::test]
async fn render_refuses_a_page_past_the_last() {
    let mut h = harness(&[]).await;
    let (path, sha) = two_page_pdf(&h);
    for page in [0, 3] {
        let s = h
            .raw
            .render_region(region(&path, page, 400, &sha))
            .await
            .unwrap_err();
        assert_eq!(s.code(), Code::InvalidArgument, "page {page}");
    }
}

#[tokio::test]
async fn render_refuses_a_missing_bbox_a_non_pdf_and_an_off_page_box() {
    let mut h = harness(&[]).await;
    let (path, sha) = two_page_pdf(&h);
    let mut req = region(&path, 1, 400, &sha);
    req.bbox = None;
    let s = h.raw.render_region(req).await.unwrap_err();
    assert_eq!(s.code(), Code::InvalidArgument);

    let mut req = region(&path, 1, 400, &sha);
    req.bbox.as_mut().unwrap().l = 5000.0;
    req.bbox.as_mut().unwrap().r = 5200.0;
    let s = h.raw.render_region(req).await.unwrap_err();
    assert_eq!(s.code(), Code::InvalidArgument);

    let text = h.file("note.txt", b"not a pdf");
    let s = h
        .raw
        .render_region(region(&text, 1, 400, &sha_hex(b"not a pdf")))
        .await
        .unwrap_err();
    assert_eq!(s.code(), Code::InvalidArgument);
}

/// A render abandoned while it waits for a worker gives back its admission,
/// so renders nobody will read cannot fill the cap and starve an ingest's
/// `Extract` (s16 final review). The handler future is dropped directly here,
/// as a client cancel or a daemon deadline drops it.
#[tokio::test]
async fn a_render_dropped_while_queued_frees_its_slot() {
    let s = Service::new(&[("HADES_EXTRACTOR_WORKERS", "1")]);
    let cap = s.service.requests_in_flight_cap();
    s.shared.set_mode(Mode::Block);
    let bytes = build_pdf(&[PageSpec::letter()]);
    let path = s.file("one.pdf", &bytes);
    let sha = sha_hex(&bytes);

    // An ingest holds the only worker.
    let service = s.service.clone();
    let ingest = tokio::spawn(async move {
        ExtractionService::extract(&*service, tonic::Request::new(upload("a.md", b"# a\n"))).await
    });
    until("the ingest to take the worker", || {
        s.shared.started.load(Ordering::SeqCst) == 1
    })
    .await;

    // An agent asks for as many renders as the whole cap and gives up on
    // each while it waits. However many are admitted, none may keep a slot.
    for i in 0..cap {
        let service = s.service.clone();
        let req = region(&path, 1, 400, &sha);
        let mut render = Box::pin(async move {
            ExtractionService::render_region(&*service, tonic::Request::new(req)).await
        });
        let before = s.service.in_flight();
        tokio::select! {
            biased;
            answer = &mut render => {
                let status = answer.expect_err("a render finished with the only worker busy");
                assert_eq!(status.code(), Code::ResourceExhausted, "render {i}: {status:?}");
            }
            _ = until("the render to be admitted", || s.service.in_flight() > before) => {}
        }
        drop(render);
    }
    until("abandoned renders to give back their slots", || {
        s.service.in_flight() == 1
    })
    .await;

    // The ingest's next file is still admitted, and waits for the worker.
    let service = s.service.clone();
    let next = tokio::spawn(async move {
        ExtractionService::extract(&*service, tonic::Request::new(upload("b.md", b"# b\n"))).await
    });
    until("the next file to be admitted", || {
        s.service.in_flight() == 2 || next.is_finished()
    })
    .await;
    assert!(!next.is_finished(), "{:?}", next.await);

    s.shared.gate.release();
    ingest.await.unwrap().unwrap();
    next.await.unwrap().unwrap();
    until("the work to finish", || s.service.in_flight() == 0).await;
    assert_eq!(
        s.shared.renders.load(Ordering::SeqCst),
        0,
        "an abandoned render must not render once a worker frees"
    );
}

/// The same over the transport: the daemon's deadline drops the call, which
/// resets the stream, and the queued render's slot comes back.
#[tokio::test]
async fn a_render_whose_client_gives_up_while_queued_frees_its_slot() {
    let mut h = harness(&[("HADES_EXTRACTOR_WORKERS", "1")]).await;
    h.shared.set_mode(Mode::Block);
    let (path, sha) = two_page_pdf(&h);
    let client = h.client.clone();
    let ingest = tokio::spawn(async move {
        client
            .extract_bytes("a.md", b"# a\n".to_vec(), ExtractOptions::all())
            .await
    });
    until("the ingest to take the worker", || {
        h.shared.started.load(Ordering::SeqCst) == 1
    })
    .await;

    let gave_up = tokio::time::timeout(
        Duration::from_millis(300),
        h.raw.render_region(region(&path, 1, 400, &sha)),
    )
    .await;
    assert!(gave_up.is_err(), "the render answered with the worker busy");
    until("the abandoned render to give back its slot", || {
        h.service.in_flight() == 1
    })
    .await;

    h.shared.gate.release();
    ingest.await.unwrap().unwrap();
    until("the work to finish", || h.service.in_flight() == 0).await;
    assert_eq!(h.shared.renders.load(Ordering::SeqCst), 0);
}

/// An `Extract` naming one picture by hash is `db_figure`'s, not an
/// ingest's (s28). It is admitted against the render cap, so a second one is
/// refused at once rather than queued, and it waits for a worker in the
/// caller's future, so one abandoned while queued gives back its slot and
/// never converts. Detached like an ingest file, abandoned figure opens of a
/// large deck would hold `Extract` slots until each whole conversion ended
/// and get the ingest's next files refused (s28 final review).
#[tokio::test]
async fn a_figure_extract_takes_a_render_slot_and_frees_it_when_dropped() {
    let s = Service::new(&[("HADES_EXTRACTOR_WORKERS", "1")]);
    let cap = s.service.requests_in_flight_cap();
    s.shared.set_mode(Mode::Block);
    let deck = s.file("deck.md", b"# deck\n");
    let figure = || ExtractRequest {
        file_path: deck.to_string_lossy().into_owned(),
        extract_images: true,
        include_image_bytes: true,
        only_image_sha256: "ab".repeat(32),
        ..Default::default()
    };

    // An ingest holds the only worker.
    let service = s.service.clone();
    let ingest = tokio::spawn(async move {
        ExtractionService::extract(&*service, tonic::Request::new(upload("a.md", b"# a\n"))).await
    });
    until("the ingest to take the worker", || {
        s.shared.started.load(Ordering::SeqCst) == 1
    })
    .await;

    // One figure open is admitted and queues for the worker.
    let service = s.service.clone();
    let req = figure();
    let mut queued =
        Box::pin(
            async move { ExtractionService::extract(&*service, tonic::Request::new(req)).await },
        );
    tokio::select! {
        biased;
        answer = &mut queued => panic!("a figure open finished with the only worker busy: {answer:?}"),
        _ = until("the figure open to be admitted", || s.service.in_flight() == 2) => {}
    }
    // A second is past the render cap of one per worker.
    let refused = ExtractionService::extract(&*s.service, tonic::Request::new(figure()))
        .await
        .expect_err("a second figure open was admitted past the render cap");
    assert_eq!(refused.code(), Code::ResourceExhausted, "{refused:?}");

    // Ingest files are still admitted up to their own cap beside it.
    let mut files = Vec::new();
    for i in 1..cap {
        let service = s.service.clone();
        let name = format!("f{i}.md");
        files.push(tokio::spawn(async move {
            ExtractionService::extract(&*service, tonic::Request::new(upload(&name, b"# f\n")))
                .await
        }));
    }
    until("every ingest file to be admitted", || {
        s.service.in_flight() == cap + 1
    })
    .await;

    // The agent gives up: the queued figure open frees its slot at once.
    drop(queued);
    until("the abandoned figure open to give back its slot", || {
        s.service.in_flight() == cap
    })
    .await;

    s.shared.gate.release();
    ingest.await.unwrap().unwrap();
    for file in files {
        file.await.unwrap().unwrap();
    }
    until("the work to finish", || s.service.in_flight() == 0).await;
    assert_eq!(
        s.shared.started.load(Ordering::SeqCst),
        cap,
        "the abandoned figure open must not convert once a worker frees"
    );
}

#[tokio::test]
async fn render_of_a_missing_file_is_not_found() {
    let mut h = harness(&[]).await;
    let gone = h.work.path().join("gone.pdf");
    let s = h
        .raw
        .render_region(region(&gone, 1, 400, &sha_hex(b"x")))
        .await
        .unwrap_err();
    assert_eq!(s.code(), Code::NotFound);
}

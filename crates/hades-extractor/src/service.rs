//! The gRPC service: admission, routing, the worker pool, drain and idle unload.
//!
//! Ported from `services/extraction/server.py`. The lifecycle rules it keeps:
//!
//! - Admitted extraction is never cancelled. Each `Extract` runs in a
//!   detached task, so a client that goes away drops only the handler future;
//!   the upload, the worker and the in-flight count are released when the
//!   work ends, as Python's `_wait_owned` did.
//! - A `RenderRegion` is the exception. Its wait for a worker stays in the
//!   handler future, so a caller that gives up while it is queued takes its
//!   admission with it, and only the render itself, once a worker is held,
//!   runs on detached. A render has no upload to keep and one reader, so a
//!   queued render nobody waits for is pure cost, and it would otherwise hold
//!   a slot until a worker freed.
//! - Admission and the in-flight count change under one lock (a `watch`
//!   channel), so `stop_admission` followed by `drain_and_unload` cannot miss
//!   a request admitted at the same moment. The same check bounds how many
//!   requests may be in flight at once (`requests_in_flight_cap`), so a
//!   refusal happens before any work is detached. Renders have their own
//!   smaller cap and take nothing from `Extract`'s.
//! - Unloading, idle or on drain, first takes every worker permit, so models
//!   are never unloaded under a conversion and no conversion starts while
//!   they unload.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use futures::FutureExt;
use futures::future::{BoxFuture, Shared};
use hades_proto::extraction::extraction_service_server::{
    ExtractionService, ExtractionServiceServer,
};
use hades_proto::extraction::{
    CapabilitiesRequest, ExtractRequest, ExtractResponse, ExtractorInfo, RenderRegionRequest,
    RenderRegionResponse, SourceType,
};
use tempfile::{NamedTempFile, TempDir};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};
use tonic::transport::Server;
use tonic::{Code, Request, Response, Status};

use crate::archive::{ArchiveKind, ArchiveLimits, UnpackedSource, probe, unpack_latex};
use crate::config::Config;
use crate::converter::{ConvertRequest, Converter};
use crate::mapping::{MapOptions, map_document};
use crate::region::{RegionError, crop_and_encode, effective_max_side, render_scale};
use crate::route::{Route, file_format, route, source_type_for, upload_suffix};
use crate::scanned;

/// Largest gRPC message either way: an 8 MiB upload plus protobuf overhead in,
/// and a large document out. The client sets the same limit.
pub const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Largest input file or upload the service takes, the largest a user's
/// uploaded file may be. Some stages read a file whole, so without a ceiling
/// one request could take all the memory the unit has.
pub const MAX_INPUT_BYTES: u64 = 512 * 1024 * 1024;

/// Calls one connection may have open at once. Each one's message is decoded
/// before admission looks at it. A further call waits in the client.
pub const MAX_CONCURRENT_STREAMS: u32 = 32;

/// Admitted requests allowed per worker, queued and running together.
///
/// Each admitted request keeps its decoded message (up to
/// `MAX_MESSAGE_BYTES`) in a detached task until it ends, and a client that
/// goes away does not release it, so without a cap a caller could queue
/// uploads behind busy workers until the unit's `MemoryMax` killed the
/// service. Passthrough files never take a worker, so the worker semaphore
/// alone does not bound them either. Four per worker holds at most 192 MiB of
/// payload at the default 3 workers (12 requests).
///
/// One ingest never reaches it, at any worker count: a model-bound ingest
/// takes at most 4 files at once per process
/// (`profiled_documents::files::ADMISSION`), and a legacy ingest defaults to
/// one. Only callers stacked on a small pool can: two model-bound ingests at
/// once (the CLI and the daemon) need 8, over the cap below 2 workers, and a
/// legacy `--concurrency` raised past the cap trips it alone. The client does
/// not retry a refusal; RESOURCE_EXHAUSTED fails that one file in its batch,
/// and re-running the ingest picks it up.
const REQUESTS_PER_WORKER: usize = 4;

/// Admitted `RenderRegion` requests allowed per worker, queued and running
/// together, counted apart from `REQUESTS_PER_WORKER`. An `Extract` naming one
/// picture by `only_image_sha256` counts here too: it is `db_figure` reopening
/// a figure from a DOCX, PPTX or archive (s28).
///
/// Renders come from `db_figure`, so an agent can ask for them while an
/// ingest holds every worker. Counted against the `Extract` cap, renders
/// would take the slots the ingest's next files need and get those files
/// refused, and the ingest does not retry. A cap of their own keeps that from
/// happening. One per worker is enough for an agent looking at figures one
/// at a time, and a render past it is refused as busy rather than queued.
const RENDERS_PER_WORKER: usize = 1;

/// PDFs above this skip scanned detection and convert with OCR `auto`.
/// Uploads are at most 8 MiB, so only a large PDF named by path reaches it.
///
/// `scanned` caps each object, xref and page stream it inflates, but not
/// their total: the objects a load retains across many capped streams are
/// bounded only by this gate and the unit's `MemoryMax`. `catch_unwind`
/// covers a panic in lopdf, not an abort (a stack overflow or an OOM kill).
const MAX_SCAN_PDF_BYTES: u64 = 128 * 1024 * 1024;

/// Python refused a per-request OCR setting that differed from the service's,
/// with this message, as INTERNAL.
const OCR_MISMATCH: &str = "Per-request OCR differs from service policy";

/// Docling 2.126.0's format registry plus `.markdown`, the list the Python
/// service reported. Pinned so changing the extractor does not change what
/// HADES accepts. Generated from the pinned Python environment on 2026-12-14.
pub const READING_EXTENSIONS: &[&str] = &[
    ".aac",
    ".adoc",
    ".asc",
    ".asciidoc",
    ".avi",
    ".bmp",
    ".boxnote",
    ".csv",
    ".dclg",
    ".dclg.xml",
    ".dclx",
    ".doc",
    ".docm",
    ".docx",
    ".dot",
    ".dotm",
    ".dotx",
    ".ebc",
    ".ebcdic",
    ".eml",
    ".epub",
    ".flac",
    ".htm",
    ".html",
    ".jpeg",
    ".jpg",
    ".json",
    ".latex",
    ".m4a",
    ".markdown",
    ".md",
    ".mkv",
    ".mov",
    ".mp3",
    ".mp4",
    ".msg",
    ".nxml",
    ".odp",
    ".ods",
    ".odt",
    ".ogg",
    ".otp",
    ".ots",
    ".ott",
    ".pages",
    ".pdf",
    ".png",
    ".pot",
    ".potm",
    ".potx",
    ".pps",
    ".ppsm",
    ".ppsx",
    ".ppt",
    ".pptm",
    ".pptx",
    ".qmd",
    ".rmd",
    ".tar.gz",
    ".tex",
    ".text",
    ".tif",
    ".tiff",
    ".txt",
    ".vtt",
    ".wav",
    ".webm",
    ".webp",
    ".xbrl",
    ".xhtml",
    ".xls",
    ".xlsm",
    ".xlsx",
    ".xlt",
    ".xml",
];

/// The archive, text and code extensions Python added to the registry.
const NATIVE_EXTENSIONS: &[&str] = &[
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
];

/// What the service reports to `Capabilities`.
pub fn capabilities(config: &Config) -> ExtractorInfo {
    let mut supported: Vec<String> = READING_EXTENSIONS
        .iter()
        .chain(NATIVE_EXTENSIONS)
        .map(|e| e.to_string())
        .collect();
    supported.sort_unstable();
    supported.dedup();
    ExtractorInfo {
        supported_extensions: supported,
        reading_extensions: READING_EXTENSIONS.iter().map(|e| e.to_string()).collect(),
        supported_types: [
            SourceType::Pdf,
            SourceType::Latex,
            SourceType::Code,
            SourceType::Markdown,
            SourceType::Text,
        ]
        .map(i32::from)
        .to_vec(),
        features: vec![
            "tables".into(),
            "equations".into(),
            "images".into(),
            "render-region".into(),
            "ocr".into(),
            "latex".into(),
            "docling-fail-closed".into(),
            format!("formula-enrichment:{}", config.formula_enrichment),
            format!("picture-ocr:{}", config.picture_ocr),
            "extractor:docling-rs".into(),
        ],
        gpu_available: false,
    }
}

/// The transport settings the service is served with.
pub fn server_builder() -> Server {
    Server::builder().max_concurrent_streams(MAX_CONCURRENT_STREAMS)
}

/// Wrap a service in the generated server with the contract's message limits.
pub fn grpc_server<C: Converter>(
    service: Arc<ExtractorService<C>>,
) -> ExtractionServiceServer<ExtractorService<C>> {
    ExtractionServiceServer::from_arc(service)
        .max_decoding_message_size(MAX_MESSAGE_BYTES)
        .max_encoding_message_size(MAX_MESSAGE_BYTES)
}

/// Admission and accounting, changed together under the `watch` lock.
#[derive(Debug)]
struct State {
    closing: bool,
    /// Every admitted request, renders included, so a drain and the idle
    /// monitor wait for a render as for an extraction.
    in_flight: usize,
    /// The renders among `in_flight`, which have their own cap.
    renders: usize,
    /// Set when a request takes a worker, cleared by an unload. Python's
    /// `is_loaded` check: an idle service that never loaded unloads nothing.
    loaded: bool,
    last_activity: Instant,
}

struct Inner<C: Converter> {
    config: Config,
    workers: Vec<C>,
    /// Indices of idle workers. A permit from `permits` entitles its holder to
    /// pop one, so the list is never empty when a permit is held.
    free: Mutex<Vec<usize>>,
    permits: Arc<Semaphore>,
    worker_count: u32,
    /// Most `Extract` requests admitted and not yet finished,
    /// `REQUESTS_PER_WORKER` per worker.
    max_in_flight: usize,
    /// Most renders admitted and not yet finished, `RENDERS_PER_WORKER` per
    /// worker.
    max_renders: usize,
    state: watch::Sender<State>,
    /// Where each upload's private directory is made: the system temp
    /// directory, which under the unit is the service's `PrivateTmp`.
    upload_root: PathBuf,
    limits: ArchiveLimits,
}

/// The extraction gRPC service over a pool of converters.
pub struct ExtractorService<C: Converter> {
    inner: Arc<Inner<C>>,
    /// The one drain, shared by every caller of `drain_and_unload`.
    drain: OnceLock<Shared<BoxFuture<'static, ()>>>,
}

/// Why `admit` refused a request.
#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    /// Admission is closed for the drain.
    Closing,
    /// This many requests of the same kind are already in flight, the cap.
    Busy(usize),
}

/// Which cap a request is admitted against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Extract,
    Render,
}

/// One admitted request. Dropping it, on any exit including a panic in the
/// task that owns it or a dropped handler future, gives back its count.
struct InFlight<C: Converter> {
    inner: Arc<Inner<C>>,
    work: Work,
}

impl<C: Converter> Drop for InFlight<C> {
    fn drop(&mut self) {
        let render = self.work == Work::Render;
        self.inner.state.send_modify(|s| {
            s.in_flight -= 1;
            s.renders -= usize::from(render);
            s.last_activity = Instant::now();
        });
    }
}

/// One worker taken from the pool, returned on drop (also during unwinding).
struct Lease<C: Converter> {
    inner: Arc<Inner<C>>,
    index: usize,
    // Released after `drop` has pushed the index back, so a new permit
    // holder always finds a free worker.
    _permit: OwnedSemaphorePermit,
}

impl<C: Converter> Lease<C> {
    fn worker(&self) -> &C {
        &self.inner.workers[self.index]
    }
}

impl<C: Converter> Drop for Lease<C> {
    fn drop(&mut self) {
        self.inner
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(self.index);
    }
}

/// An upload on disk: a file with a random name, inside a mode 0700 directory
/// made for this one request. Dropping it removes both.
///
/// The directory is per request, not made once at startup, because the
/// startup one sat in /tmp, and systemd-tmpfiles ages out /tmp contents (10
/// days by default, `PrivateTmp` included). After that much idle time every
/// upload failed with "Failed to store upload" until a restart. A directory
/// of its own also means a LaTeX source's `\input` can never name another
/// request's upload.
struct Upload {
    // Fields drop in order: the file before the directory holding it.
    file: NamedTempFile,
    _dir: TempDir,
}

impl Upload {
    fn path(&self) -> &Path {
        self.file.path()
    }
}

/// The outcome of scanned-PDF detection, as written to `metadata["scanned"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scanned {
    Yes,
    No,
    Unknown,
}

impl Scanned {
    fn as_str(self) -> &'static str {
        match self {
            Scanned::Yes => "true",
            Scanned::No => "false",
            Scanned::Unknown => "unknown",
        }
    }
}

/// A failed extraction: the gRPC code and message the client gets. Every
/// failure past admission is INTERNAL, as it was in Python, except a PDF over
/// the page cap (s18), which is the request's fault and so INVALID_ARGUMENT.
/// A code and a `String` rather than a `tonic::Status`, which is 176 bytes and
/// would set the size of every `Result` here (`clippy::result_large_err`).
#[derive(Debug)]
struct Failure {
    code: Code,
    msg: String,
}

fn internal(msg: impl Into<String>) -> Failure {
    Failure {
        code: Code::Internal,
        msg: msg.into(),
    }
}

fn not_found(msg: impl Into<String>) -> Failure {
    Failure {
        code: Code::NotFound,
        msg: msg.into(),
    }
}

fn failed_precondition(msg: impl Into<String>) -> Failure {
    Failure {
        code: Code::FailedPrecondition,
        msg: msg.into(),
    }
}

fn invalid_argument(msg: impl Into<String>) -> Failure {
    Failure {
        code: Code::InvalidArgument,
        msg: msg.into(),
    }
}

/// Refuse a PDF over `max_pages` before anything else reads it. The count is
/// docling.rs's own (`pdf_page_count`: its object model, rendering nothing),
/// so the cap sees the document the conversion would. A count that fails is
/// not a refusal: the conversion runs and reports its own error, so the cap
/// adds no failure for a damaged file (spec, "A count that fails").
fn check_page_cap(bytes: &[u8], cap: usize) -> Result<(), Failure> {
    match docling::pdf_page_count(bytes, None) {
        Ok(n) if n > cap => {
            tracing::warn!(pages = n, cap, "PDF refused: over the page cap");
            Err(invalid_argument(format!(
                "PDF has {n} pages, over HADES_EXTRACTOR_MAX_PAGES ({cap})"
            )))
        }
        Ok(_) => Ok(()),
        Err(e) => {
            tracing::debug!(error = %e, "page count failed; converting anyway");
            Ok(())
        }
    }
}

/// The cap for a file the route already knows is a PDF.
fn cap_pdf(path: &Path, max_pages: Option<usize>) -> Result<(), Failure> {
    let Some(cap) = max_pages else {
        return Ok(());
    };
    match std::fs::read(path) {
        Ok(bytes) => check_page_cap(&bytes, cap),
        Err(e) => {
            tracing::debug!(error = %e, "page count skipped: file unreadable");
            Ok(())
        }
    }
}

/// The cap for a file the route does not call a PDF. docling.rs reads some of
/// these as one anyway: with an extension it does not know, or none, it goes
/// by the bytes (`SourceDocument::from_file`), and when a file fails to
/// convert as its name says, it retries it as what its bytes say. So the
/// name decides nothing here, and the first KiB, where the PDF signature is
/// looked for, decides whether the file is read whole and counted.
fn cap_sniffed_pdf(path: &Path, max_pages: Option<usize>) -> Result<(), Failure> {
    if max_pages.is_none() {
        return Ok(());
    }
    let mut head = Vec::new();
    match File::open(path).and_then(|f| f.take(1024).read_to_end(&mut head)) {
        Ok(_) if docling::InputFormat::detect(&head) == Some(docling::InputFormat::Pdf) => {
            cap_pdf(path, max_pages)
        }
        Ok(_) => Ok(()),
        Err(e) => {
            tracing::debug!(error = %e, "page count skipped: file unreadable");
            Ok(())
        }
    }
}

/// Refuse an input over `MAX_INPUT_BYTES` by its size alone.
fn check_input_size(len: u64) -> Result<(), Failure> {
    if len > MAX_INPUT_BYTES {
        return Err(invalid_argument(format!(
            "input is {len} bytes, over MAX_INPUT_BYTES ({MAX_INPUT_BYTES})"
        )));
    }
    Ok(())
}

/// Path checks shared by every route, with Python's messages. A FIFO or a
/// directory is refused before anything opens it.
fn check_input(path: &Path) -> Result<(), Failure> {
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(internal(format!("File not found: {}", path.display())));
        }
        Err(e) => return Err(internal(format!("Failed to read file: {e}"))),
    };
    if !meta.is_file() {
        // Python's "Not a file: {path}", with the reason spelled out.
        return Err(internal(format!(
            "Not a file: {} (not a regular file)",
            path.display()
        )));
    }
    // Before any stage reads the file.
    check_input_size(meta.len())?;
    File::open(path).map_err(|e| internal(format!("Failed to read file: {e}")))?;
    Ok(())
}

/// Read a passthrough file whole, refusing one larger than `limit`.
///
/// Its bytes become `full_text`, and a response cannot exceed
/// `MAX_MESSAGE_BYTES`, so a larger file could only fail at encoding, after
/// being read into memory with no lease to bound how many such reads run at
/// once. The size is checked before reading, and the read itself stops one
/// byte past the limit, because a file named by path can grow in between.
fn read_passthrough(path: &Path, limit: u64) -> Result<Vec<u8>, Failure> {
    let read_err = |e: io::Error| internal(format!("Failed to read file: {e}"));
    let too_large = || internal(format!("File size exceeds limit of {limit} bytes"));
    let file = File::open(path).map_err(read_err)?;
    if file.metadata().map_err(read_err)?.len() > limit {
        return Err(too_large());
    }
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(read_err)?;
    if bytes.len() as u64 > limit {
        return Err(too_large());
    }
    Ok(bytes)
}

/// Classify a PDF for the OCR mode. Detection is advisory: any failure means
/// "unknown" and OCR `auto`, never a refused conversion (Review Focus 5).
fn detect_scanned(path: &Path) -> Scanned {
    match std::fs::metadata(path) {
        Ok(meta) if meta.len() > MAX_SCAN_PDF_BYTES => {
            tracing::warn!(
                bytes = meta.len(),
                "PDF too large for scanned detection; converting with OCR auto"
            );
            return Scanned::Unknown;
        }
        _ => {}
    }
    // lopdf parses untrusted bytes; a panic in it must cost only the verdict.
    match catch_unwind(AssertUnwindSafe(|| scanned::detect(path))) {
        Ok(Ok(verdict)) => {
            if verdict.unreadable_pages > 0 {
                tracing::info!(
                    pages = verdict.pages,
                    unreadable_pages = verdict.unreadable_pages,
                    "some PDF pages were unreadable to scanned detection"
                );
            }
            if verdict.scanned() {
                Scanned::Yes
            } else {
                Scanned::No
            }
        }
        Ok(Err(e)) => {
            // The variant, not the message: a parser message can quote the file.
            let reason = match e {
                scanned::ScanError::Parse(_) => "unparseable",
                scanned::ScanError::Encrypted => "encrypted",
            };
            tracing::warn!(reason, "scanned detection failed; converting with OCR auto");
            Scanned::Unknown
        }
        Err(_) => {
            tracing::warn!("scanned detection panicked; converting with OCR auto");
            Scanned::Unknown
        }
    }
}

impl<C: Converter> Inner<C> {
    /// Admit a request unless admission is closed or its kind's cap is
    /// reached: `max_in_flight` extractions or `max_renders` renders. The
    /// checks and the counts change under one lock, which is what lets a
    /// drain trust the count and keeps concurrent admits from overshooting a
    /// cap.
    fn admit(self: &Arc<Self>, work: Work) -> Result<InFlight<C>, Refusal> {
        let mut outcome = Err(Refusal::Closing);
        self.state.send_if_modified(|s| {
            if s.closing {
                return false;
            }
            let (count, cap) = match work {
                Work::Extract => (s.in_flight - s.renders, self.max_in_flight),
                Work::Render => (s.renders, self.max_renders),
            };
            if count >= cap {
                outcome = Err(Refusal::Busy(count));
                return false;
            }
            s.in_flight += 1;
            s.renders += usize::from(work == Work::Render);
            s.last_activity = Instant::now();
            outcome = Ok(());
            true
        });
        outcome.map(|()| InFlight {
            inner: self.clone(),
            work,
        })
    }

    async fn lease(self: &Arc<Self>) -> Lease<C> {
        let permit = self
            .permits
            .clone()
            .acquire_owned()
            .await
            .expect("the worker semaphore is never closed");
        let index = self
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .expect("a held permit guarantees a free worker");
        self.state.send_modify(|s| s.loaded = true);
        Lease {
            inner: self.clone(),
            index,
            _permit: permit,
        }
    }

    /// Unload every worker. Callers hold every permit, so none is converting.
    fn unload_all(&self) {
        for worker in &self.workers {
            worker.unload();
        }
        self.state.send_modify(|s| s.loaded = false);
    }

    fn idle_for(&self, timeout: Duration) -> bool {
        let s = self.state.borrow();
        !s.closing && s.loaded && s.in_flight == 0 && s.last_activity.elapsed() >= timeout
    }

    async fn drain(self: Arc<Self>) {
        let mut rx = self.state.subscribe();
        // The sender lives in `self`, so this cannot see a closed channel.
        let _ = rx.wait_for(|s| s.in_flight == 0).await;
        // An idle unload may still hold the workers; wait it out.
        let all = self
            .permits
            .clone()
            .acquire_many_owned(self.worker_count)
            .await
            .expect("the worker semaphore is never closed");
        let inner = self.clone();
        let unloaded = tokio::task::spawn_blocking(move || {
            inner.unload_all();
            drop(all);
        })
        .await;
        if unloaded.is_err() {
            tracing::error!("unloading a converter panicked during drain");
        } else {
            tracing::info!("extraction drained; models unloaded");
        }
    }

    /// Wait for a worker, then convert on a blocking thread. `in_flight` moves
    /// onto that thread with the lease, so a caller dropped while queued
    /// gives back its admission before any work starts, and one dropped
    /// during the conversion keeps it until the conversion ends.
    async fn run(
        self: Arc<Self>,
        in_flight: InFlight<C>,
        req: ExtractRequest,
        route: Route,
        suffix: Option<String>,
    ) -> Result<ExtractResponse, Failure> {
        let lease = match route {
            Route::Passthrough => None,
            _ => Some(self.lease().await),
        };
        let inner = self.clone();
        tokio::task::spawn_blocking(move || {
            let _in_flight = in_flight;
            inner.process(req, route, suffix, lease)
        })
        .await
        .unwrap_or_else(|_| {
            tracing::error!(?route, "extraction worker panicked");
            Err(internal("extraction worker panicked"))
        })
    }

    /// `RenderRegion`: wait for a worker, then the checks in the order the
    /// contract promises and the render, on a blocking thread under the
    /// lease. Reading the file and cropping the page are what the lease
    /// bounds, so neither happens outside it.
    ///
    /// The wait runs in the caller's future, never a detached task, so a
    /// caller that gives up while queued drops `in_flight` and frees its slot
    /// before any work starts. Once the lease is held the blocking thread owns
    /// both, because a render cannot be stopped part way, and they are given
    /// back when it ends.
    async fn render_region(
        self: Arc<Self>,
        in_flight: InFlight<C>,
        req: RenderRegionRequest,
    ) -> Result<RenderRegionResponse, Failure> {
        let lease = self.lease().await;
        let inner = self.clone();
        tokio::task::spawn_blocking(move || {
            // Declared in this order so the worker goes back before the slot.
            let _in_flight = in_flight;
            let lease = lease;
            inner.render_region_blocking(&lease, &req)
        })
        .await
        .unwrap_or_else(|_| {
            tracing::error!("render worker panicked");
            Err(internal("render worker panicked"))
        })
    }

    fn render_region_blocking(
        &self,
        lease: &Lease<C>,
        req: &RenderRegionRequest,
    ) -> Result<RenderRegionResponse, Failure> {
        use sha2::{Digest, Sha256};
        let path = Path::new(&req.file_path);
        // A missing file is its own answer, so the caller can say "missing"
        // rather than "unavailable". `check_input` reports it as INTERNAL.
        if matches!(std::fs::metadata(path), Err(e) if e.kind() == io::ErrorKind::NotFound) {
            return Err(not_found(format!("File not found: {}", path.display())));
        }
        check_input(path)?;
        let bytes = read_passthrough(path, MAX_SCAN_PDF_BYTES)?;
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if !digest.eq_ignore_ascii_case(&req.expected_sha256) {
            return Err(failed_precondition(
                "the file no longer matches the hash it was ingested with",
            ));
        }
        if docling::InputFormat::detect(&bytes) != Some(docling::InputFormat::Pdf) {
            return Err(invalid_argument("the file is not a PDF"));
        }
        if let Some(cap) = self.config.max_pages {
            check_page_cap(&bytes, cap)?;
        }
        let pages = docling::pdf_page_count(&bytes, None)
            .map_err(|_| invalid_argument("the PDF could not be read"))?;
        let page_no = req.page_no as usize;
        if page_no == 0 || page_no > pages {
            return Err(invalid_argument(format!(
                "page {page_no} is outside this {pages}-page PDF"
            )));
        }
        let bbox = req
            .bbox
            .as_ref()
            .ok_or_else(|| invalid_argument("the request has no bbox"))?;
        let scale = render_scale(bbox, req.max_side);
        let page = lease
            .worker()
            .render_page(&bytes, page_no, scale)
            .map_err(|e| {
                tracing::warn!(error = %e, "page render failed");
                internal(format!("The page could not be rendered: {e}"))
            })?;
        let target = effective_max_side(req.max_side);
        let (png, width, height) = crop_and_encode(&page.png, bbox, scale, target)
            .map_err(|e: RegionError| invalid_argument(e.to_string()))?;
        Ok(RenderRegionResponse { png, width, height })
    }

    /// Everything that touches the filesystem or a converter, on a blocking
    /// thread. The upload, the unpacked archive and the lease are dropped
    /// here, on every exit.
    fn process(
        &self,
        req: ExtractRequest,
        route: Route,
        suffix: Option<String>,
        lease: Option<Lease<C>>,
    ) -> Result<ExtractResponse, Failure> {
        check_input_size(req.content.len() as u64)?;
        let upload = match &suffix {
            Some(suffix) => Some(self.write_upload(&req.content, suffix)?),
            None => None,
        };
        let path = upload
            .as_ref()
            .map_or_else(|| PathBuf::from(&req.file_path), |u| u.path().to_path_buf());
        check_input(&path)?;

        let source_type = if req.source_type != i32::from(SourceType::Unknown) {
            req.source_type
        } else {
            source_type_for(Path::new(&req.file_path)).into()
        };
        let mut metadata = HashMap::from([
            ("source".to_string(), req.file_path.clone()),
            ("format".to_string(), file_format(&path)),
            ("extractor".to_string(), "docling-rs".to_string()),
            ("conversion_status".to_string(), "success".to_string()),
        ]);

        let Some(lease) = lease else {
            // Passthrough: Python's `_extract_text`, UTF-8 with replacement.
            let bytes = read_passthrough(&path, MAX_MESSAGE_BYTES as u64)?;
            let full_text = String::from_utf8_lossy(&bytes).into_owned();
            // `.json` is the one passthrough extension `READING_EXTENSIONS`
            // offers the reading desk, so it gets a reading view of its own:
            // the text as one json code block (R26). docling.rs gave one
            // before `.json` was read as text (R23), and hades-core marks a
            // source with no reading view failed.
            let reading_document_json =
                if req.include_reading_document && file_format(&path) == "json" {
                    crate::reading::code_document(&full_text, "json")
                        .map_err(|e| internal(format!("Reading view could not be built: {e}")))?
                } else {
                    String::new()
                };
            return Ok(ExtractResponse {
                full_text,
                metadata,
                source_type,
                reading_document_json,
                ..Default::default()
            });
        };

        // Python's condition, checked where Python checked it: after the path
        // checks, and only on the paths that reached its Docling backend. A
        // falsy `use_ocr` defers to the service, so only `true` against a
        // service with OCR off differs. Its plain-text and LaTeX archive
        // paths never consulted the policy, so passthrough and LaTeX
        // archives do not here either; a METS archive went to Docling and is
        // checked.
        let ocr_policy = || {
            if req.use_ocr && !self.config.ocr {
                Err(internal(OCR_MISMATCH))
            } else {
                Ok(())
            }
        };

        // `unpacked` owns the archive's temp dir; it lives until the
        // conversion returns and is dropped right after.
        let (target, scanned, unpacked): (PathBuf, Scanned, Option<UnpackedSource>) = match route {
            Route::DoclingPdf => {
                ocr_policy()?;
                // Before `detect_scanned`, which walks every page with lopdf:
                // a refused file is read once, for the count, and no more.
                cap_pdf(&path, self.config.max_pages)?;
                (path.clone(), detect_scanned(&path), None)
            }
            Route::LatexArchive => match probe(&path, &self.limits) {
                Ok(ArchiveKind::Mets) => {
                    ocr_policy()?;
                    (path.clone(), Scanned::No, None)
                }
                Ok(ArchiveKind::Latex) => {
                    let source = unpack_latex(&path, &self.limits)
                        .map_err(|e| internal(format!("LaTeX extraction failed: {e}")))?;
                    (source.main_tex.clone(), Scanned::No, Some(source))
                }
                // Python's LaTeX backend prefix, for the probe as well.
                Err(e) => return Err(internal(format!("LaTeX extraction failed: {e}"))),
            },
            Route::Docling | Route::MetsArchive | Route::Passthrough => {
                ocr_policy()?;
                (path.clone(), Scanned::No, None)
            }
        };
        // `DoclingPdf` was counted above. Whatever else docling.rs is handed
        // is counted if its bytes are a PDF's.
        if route != Route::DoclingPdf {
            cap_sniffed_pdf(&target, self.config.max_pages)?;
        }
        // Forcing full-page OCR is meaningless, and would contradict the
        // policy, when the service runs with OCR off.
        let full_page_ocr = self.config.ocr && scanned == Scanned::Yes;
        let converted = lease
            .worker()
            .convert(&ConvertRequest {
                path: target,
                full_page_ocr,
            })
            .map_err(|e| {
                tracing::warn!(?route, "conversion failed");
                internal(format!("Docling extraction failed: {e}"))
            });
        let version = lease.worker().version();
        drop(unpacked);
        let converted = converted?;

        let mapped = map_document(
            &converted.document,
            &converted.markdown,
            &MapOptions {
                extract_tables: req.extract_tables,
                extract_equations: req.extract_equations,
                extract_images: req.extract_images,
                include_reading_document: req.include_reading_document,
                formula_enrichment: self.config.formula_enrichment,
                include_image_bytes: req.include_image_bytes,
                only_image_sha256: Some(req.only_image_sha256.clone()).filter(|s| !s.is_empty()),
            },
        )
        .map_err(|e| {
            tracing::warn!(?route, "converter output could not be mapped");
            internal(format!("Docling output could not be mapped: {e}"))
        });
        // Held through the mapping: decoding and scaling every crop is the
        // CPU-heavy part, and the lease is what bounds concurrent work.
        drop(lease);
        let mapped = mapped?;

        let flag = |b: bool| b.to_string();
        metadata.extend([
            ("docling_rs_version".to_string(), version.to_string()),
            ("ocr".to_string(), flag(self.config.ocr)),
            (
                "ocr_mode".to_string(),
                if full_page_ocr { "full_page" } else { "auto" }.to_string(),
            ),
            ("scanned".to_string(), scanned.as_str().to_string()),
            ("picture_ocr".to_string(), flag(self.config.picture_ocr)),
            (
                "formula_enrichment".to_string(),
                flag(self.config.formula_enrichment),
            ),
            ("num_pages".to_string(), converted.num_pages.to_string()),
        ]);
        Ok(ExtractResponse {
            full_text: converted.markdown,
            tables: mapped.tables,
            equations: mapped.equations,
            images: mapped.images,
            metadata,
            source_type,
            reading_document_json: mapped.reading_document_json,
        })
    }

    /// Store an upload under a random name in a private directory made for
    /// this request. Only the suffix comes from the client. The directory is
    /// 0700 and the file 0600, so no other user can read it; a failed write
    /// removes both when they drop.
    fn write_upload(&self, content: &[u8], suffix: &str) -> Result<Upload, Failure> {
        let store = |e: io::Error| internal(format!("Failed to store upload: {e}"));
        // tempfile makes a directory with the default mode, 0777 less the
        // umask (0770 under the unit), not 0700, so the mode is set here.
        let dir = tempfile::Builder::new()
            .prefix("hades-extractor-")
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir_in(&self.upload_root)
            .map_err(store)?;
        let mut file = tempfile::Builder::new()
            .prefix("upload-")
            .suffix(suffix)
            .tempfile_in(dir.path())
            .map_err(store)?;
        file.write_all(content)
            .and_then(|()| file.flush())
            .map_err(store)?;
        Ok(Upload { file, _dir: dir })
    }
}

impl<C: Converter> ExtractorService<C> {
    /// A service over `workers`, one conversion per worker at a time, that
    /// stores uploads under the system temp directory.
    pub fn new(config: Config, workers: Vec<C>) -> io::Result<Self> {
        Self::with_upload_root(config, workers, std::env::temp_dir())
    }

    /// As `new`, with each upload's private directory made under
    /// `upload_root`. Nothing is created there until a request arrives.
    pub fn with_upload_root(
        config: Config,
        workers: Vec<C>,
        upload_root: PathBuf,
    ) -> io::Result<Self> {
        let worker_count = u32::try_from(workers.len())
            .ok()
            .filter(|&n| n > 0 && n as usize <= Semaphore::MAX_PERMITS)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid worker count {}", workers.len()),
                )
            })?;
        let (state, _) = watch::channel(State {
            closing: false,
            in_flight: 0,
            renders: 0,
            loaded: false,
            last_activity: Instant::now(),
        });
        Ok(Self {
            inner: Arc::new(Inner {
                config,
                free: Mutex::new((0..workers.len()).collect()),
                permits: Arc::new(Semaphore::new(workers.len())),
                max_in_flight: workers.len().saturating_mul(REQUESTS_PER_WORKER),
                max_renders: workers.len().saturating_mul(RENDERS_PER_WORKER),
                workers,
                worker_count,
                state,
                upload_root,
                limits: ArchiveLimits::default(),
            }),
            drain: OnceLock::new(),
        })
    }

    /// Refuse new requests with UNAVAILABLE. Admitted work continues.
    pub fn stop_admission(&self) {
        self.inner.state.send_modify(|s| s.closing = true);
    }

    /// Close admission, wait for admitted work to end, then unload each worker
    /// once. Runs once however often it is called, and keeps running if the
    /// caller's future is dropped.
    pub async fn drain_and_unload(&self) {
        self.stop_admission();
        let drain = self
            .drain
            .get_or_init(|| {
                let inner = self.inner.clone();
                tokio::spawn(inner.drain())
                    .map(|joined| {
                        if joined.is_err() {
                            tracing::error!("drain task failed");
                        }
                    })
                    .boxed()
                    .shared()
            })
            .clone();
        drain.await;
    }

    /// Unload the models once the service has been idle for
    /// `Config::idle_timeout`. Returns at once if that is `None`, and when
    /// admission closes (the drain unloads from then on).
    pub async fn idle_monitor(self: Arc<Self>) {
        let Some(timeout) = self.inner.config.idle_timeout else {
            return;
        };
        // Python polled every min(60, max(1, timeout)) seconds.
        let poll = timeout.clamp(Duration::from_secs(1), Duration::from_secs(60));
        let mut rx = self.inner.state.subscribe();
        loop {
            tokio::select! {
                _ = tokio::time::sleep(poll) => {}
                _ = rx.wait_for(|s| s.closing) => return,
            }
            if !self.inner.idle_for(timeout) {
                continue;
            }
            // Every permit, or none: a held worker means a conversion.
            let Ok(all) = self
                .inner
                .permits
                .clone()
                .try_acquire_many_owned(self.inner.worker_count)
            else {
                continue;
            };
            // A request may have been admitted between the check and the
            // permits; it now waits for a worker, but it is not idle.
            if !self.inner.idle_for(timeout) {
                continue;
            }
            tracing::info!(
                idle_secs = timeout.as_secs(),
                "extractor idle; unloading models"
            );
            let inner = self.inner.clone();
            // The permits move into the blocking task, so they are held until
            // the unload ends even if this monitor is cancelled meanwhile.
            let unloaded = tokio::task::spawn_blocking(move || {
                inner.unload_all();
                drop(all);
            })
            .await;
            if unloaded.is_err() {
                tracing::error!("unloading a converter panicked");
            }
        }
    }

    /// Requests admitted and not yet finished, renders included.
    pub fn in_flight(&self) -> usize {
        self.inner.state.borrow().in_flight
    }

    /// Most `Extract` requests admitted at once; one more is refused with
    /// RESOURCE_EXHAUSTED until one of them finishes. Renders do not count
    /// against it.
    pub fn requests_in_flight_cap(&self) -> usize {
        self.inner.max_in_flight
    }

    /// The directory each upload's private directory is made in.
    pub fn upload_root(&self) -> &Path {
        &self.inner.upload_root
    }
}

#[tonic::async_trait]
impl<C: Converter> ExtractionService for ExtractorService<C> {
    async fn extract(
        &self,
        request: Request<ExtractRequest>,
    ) -> Result<Response<ExtractResponse>, Status> {
        let req = request.into_inner();
        // An `Extract` naming one picture by hash is `db_figure` reopening a
        // figure, not an ingest file (s28). It is figure work like a render:
        // admitted against the render cap, so an agent's opens cannot take
        // the slots an ingest's next files need, and run in this future below
        // rather than detached, so one abandoned while queued frees its slot.
        let figure = !req.only_image_sha256.is_empty();
        let work = if figure { Work::Render } else { Work::Extract };
        // Refused before the payload is handed to a detached task, so a
        // refusal holds nothing past this handler.
        let in_flight = match self.inner.admit(work) {
            Ok(in_flight) => in_flight,
            Err(Refusal::Closing) => {
                return Err(Status::unavailable("extraction service is closing"));
            }
            Err(Refusal::Busy(n)) => {
                tracing::warn!(
                    in_flight = n,
                    "extract request refused: in-flight cap reached"
                );
                return Err(Status::resource_exhausted(format!(
                    "{n} extraction requests in flight; retry with backoff"
                )));
            }
        };
        // An upload is routed by the suffix its temp file will carry, so the
        // route and the file on disk cannot disagree.
        let suffix = (!req.content.is_empty()).then(|| upload_suffix(&req.file_path));
        let route = match &suffix {
            Some(suffix) => route(Path::new(&format!("upload{suffix}"))),
            None => route(Path::new(&req.file_path)),
        };
        tracing::info!(?route, upload_bytes = req.content.len(), "extract request");
        let inner = self.inner.clone();
        if figure {
            return inner
                .run(in_flight, req, route, suffix)
                .await
                .map(Response::new)
                .map_err(|Failure { code, msg }| Status::new(code, msg));
        }
        // Detached: dropping this handler future (a client disconnect or
        // deadline) detaches the task rather than cancelling it.
        let task = tokio::spawn(async move { inner.run(in_flight, req, route, suffix).await });
        match task.await {
            Ok(result) => result
                .map(Response::new)
                .map_err(|Failure { code, msg }| Status::new(code, msg)),
            Err(_) => {
                tracing::error!(?route, "extraction task failed");
                Err(Status::internal("extraction task failed"))
            }
        }
    }

    async fn render_region(
        &self,
        request: Request<RenderRegionRequest>,
    ) -> Result<Response<RenderRegionResponse>, Status> {
        let req = request.into_inner();
        // Counted in `in_flight`, so a drain waits for a render, but against
        // a cap of its own, so renders cannot get an ingest's files refused.
        // A flood of renders is refused, not queued.
        let in_flight = match self.inner.admit(Work::Render) {
            Ok(in_flight) => in_flight,
            Err(Refusal::Closing) => {
                return Err(Status::unavailable("extraction service is closing"));
            }
            Err(Refusal::Busy(n)) => {
                tracing::warn!(renders = n, "render request refused: render cap reached");
                return Err(Status::resource_exhausted(format!(
                    "{n} render requests in flight; retry with backoff"
                )));
            }
        };
        // Not spawned, unlike `extract`: dropping this future while the
        // render waits for a worker must drop its admission too.
        self.inner
            .clone()
            .render_region(in_flight, req)
            .await
            .map(Response::new)
            .map_err(|Failure { code, msg }| Status::new(code, msg))
    }

    async fn capabilities(
        &self,
        _request: Request<CapabilitiesRequest>,
    ) -> Result<Response<ExtractorInfo>, Status> {
        Ok(Response::new(capabilities(&self.inner.config)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::REQUIRED_MODELS;
    use crate::converter::{ConvertError, Converted, PageImage};

    /// A converter `admit` never reaches.
    struct Unused;

    impl Converter for Unused {
        fn convert(&self, _: &ConvertRequest) -> Result<Converted, ConvertError> {
            Err(ConvertError("not used by these tests".into()))
        }
        fn render_page(&self, _: &[u8], _: usize, _: f32) -> Result<PageImage, ConvertError> {
            unreachable!("not used by these tests")
        }
        fn unload(&self) {}
        fn version(&self) -> &'static str {
            "test"
        }
    }

    fn service(workers: usize) -> (ExtractorService<Unused>, tempfile::TempDir) {
        let models = tempfile::tempdir().unwrap();
        for m in REQUIRED_MODELS {
            let p = models.path().join(m);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"").unwrap();
        }
        let dir = models.path().to_str().unwrap().to_string();
        let config =
            Config::from_lookup(|k| (k == "DOCLING_RS_MODELS_DIR").then(|| dir.clone())).unwrap();
        let workers = (0..workers).map(|_| Unused).collect();
        (ExtractorService::new(config, workers).unwrap(), models)
    }

    /// The cap is four requests per worker, counted together whether they
    /// hold a worker, wait for one, or never need one; the next is refused
    /// without changing the count, and a finished request frees its slot.
    #[test]
    fn admission_is_capped_and_a_finished_request_frees_a_slot() {
        let (svc, _models) = service(2);
        let cap = svc.requests_in_flight_cap();
        assert_eq!(cap, 2 * REQUESTS_PER_WORKER);

        let mut held: Vec<_> = (0..cap)
            .map(|i| {
                svc.inner
                    .admit(Work::Extract)
                    .unwrap_or_else(|r| panic!("admit {i} refused: {r:?}"))
            })
            .collect();
        assert_eq!(svc.in_flight(), cap);
        assert_eq!(
            svc.inner.admit(Work::Extract).err(),
            Some(Refusal::Busy(cap))
        );
        assert_eq!(svc.in_flight(), cap, "a refusal must not count");

        drop(held.pop());
        assert_eq!(svc.in_flight(), cap - 1);
        held.push(
            svc.inner
                .admit(Work::Extract)
                .expect("a finished request frees a slot"),
        );
        assert_eq!(
            svc.inner.admit(Work::Extract).err(),
            Some(Refusal::Busy(cap))
        );

        // Closing takes precedence, so a drain reports UNAVAILABLE.
        svc.stop_admission();
        assert_eq!(svc.inner.admit(Work::Extract).err(), Some(Refusal::Closing));
        assert_eq!(svc.inner.admit(Work::Render).err(), Some(Refusal::Closing));
        drop(held);
        assert_eq!(svc.in_flight(), 0);
    }

    /// Renders have their own small cap and take nothing from `Extract`'s,
    /// so renders an agent asks for while an ingest runs cannot get the
    /// ingest's files refused. They still count in `in_flight`, which is what
    /// a drain and the idle monitor wait on.
    #[test]
    fn renders_have_their_own_cap_and_leave_extract_admission_alone() {
        let (svc, _models) = service(2);
        let cap = svc.requests_in_flight_cap();
        let render_cap = 2 * RENDERS_PER_WORKER;

        let renders: Vec<_> = (0..render_cap)
            .map(|i| {
                svc.inner
                    .admit(Work::Render)
                    .unwrap_or_else(|r| panic!("render {i} refused: {r:?}"))
            })
            .collect();
        assert_eq!(
            svc.inner.admit(Work::Render).err(),
            Some(Refusal::Busy(render_cap))
        );

        let extracts: Vec<_> = (0..cap)
            .map(|i| {
                svc.inner
                    .admit(Work::Extract)
                    .unwrap_or_else(|r| panic!("extract {i} refused beside renders: {r:?}"))
            })
            .collect();
        assert_eq!(
            svc.inner.admit(Work::Extract).err(),
            Some(Refusal::Busy(cap))
        );
        assert_eq!(svc.in_flight(), cap + render_cap);

        drop(renders);
        assert_eq!(svc.in_flight(), cap);
        let again = svc
            .inner
            .admit(Work::Render)
            .expect("a finished render frees a render slot");
        drop((again, extracts));
        assert_eq!(svc.in_flight(), 0);
    }

    #[test]
    fn passthrough_read_is_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.rst");
        std::fs::write(&path, b"12345").unwrap();
        assert_eq!(read_passthrough(&path, 5).unwrap(), b"12345");
        let Failure { msg, .. } = read_passthrough(&path, 4).unwrap_err();
        assert_eq!(msg, "File size exceeds limit of 4 bytes");
    }
}

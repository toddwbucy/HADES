//! s15/g6 contract: a whole image file is stored as a document with exactly one
//! figure and its own image vector, on a disposable database with private
//! extraction and embedding peers.
use hades_core::chunking::{ChunkingStrategy, TextChunk};
use hades_core::config::HadesConfig;
use hades_core::db::collections::CollectionProfile;
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoPool, crud};
use hades_core::dispatch::DaemonResponse;
use hades_core::persephone::{embedding::EmbeddingClient, extraction::ExtractionClient};
use hades_core::pipeline::{Pipeline, PipelineConfig};
use hades_core::service::{ConnectionPolicy, handle_request};
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_proto::extraction::extraction_service_server::{
    ExtractionService, ExtractionServiceServer,
};
use hades_proto::extraction::{
    CapabilitiesRequest, ExtractRequest, ExtractResponse, ExtractorInfo, ImageRef,
    RenderRegionRequest, RenderRegionResponse,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::{Arc, Mutex};
use tonic::{Request, Response, Status};
#[path = "common/embedding_mock.rs"]
mod embedding_mock;

/// Answers every extraction with fixed text and pictures, and records whether
/// the client asked for pictures.
struct Extractor {
    text: &'static str,
    /// Shared with the harness so a test can change what the source yields
    /// after ingest, as an edited DOCX would.
    images: Arc<Mutex<Vec<ImageRef>>>,
    /// Every `Extract` request, in order (s28: `db.figure` sends one).
    extracts: Arc<Mutex<Vec<ExtractRequest>>>,
    /// Hold each `Extract` this long, as an extractor with every worker busy.
    extract_delay: Arc<Mutex<Option<std::time::Duration>>>,
    /// Whether `only_image_sha256` is honoured. An extractor built before s28
    /// ignores it and sends every crop.
    honor_filter: Arc<Mutex<bool>>,
    asked_for_images: Arc<Mutex<Vec<bool>>>,
    asked_for_bytes: Arc<Mutex<Vec<bool>>>,
    /// Every `RenderRegion` request, in order, so a test can assert what the
    /// handler asked for.
    renders: Arc<Mutex<Vec<RenderRegionRequest>>>,
    /// What `RenderRegion` answers: a PNG of this size, or this status code.
    render_answer: Arc<Mutex<RenderAnswer>>,
}
#[derive(Clone, Copy)]
enum RenderAnswer {
    Png(u32, u32),
    Status(tonic::Code),
    /// Hold the call this long, as an extractor with every worker busy does.
    Sleep(std::time::Duration),
}
#[tonic::async_trait]
impl ExtractionService for Extractor {
    async fn extract(
        &self,
        request: Request<ExtractRequest>,
    ) -> Result<Response<ExtractResponse>, Status> {
        self.asked_for_images
            .lock()
            .unwrap()
            .push(request.get_ref().extract_images);
        self.asked_for_bytes
            .lock()
            .unwrap()
            .push(request.get_ref().include_image_bytes);
        self.extracts
            .lock()
            .unwrap()
            .push(request.get_ref().clone());
        let delay = *self.extract_delay.lock().unwrap();
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
        }
        // Like the real extractor, report pictures only when asked for them.
        let mut images = if request.get_ref().extract_images {
            self.images.lock().unwrap().clone()
        } else {
            Vec::new()
        };
        // Like the real extractor, send crop bytes only when asked for them.
        if !request.get_ref().include_image_bytes {
            for image in &mut images {
                image.image.clear();
            }
        }
        let only = &request.get_ref().only_image_sha256;
        if !only.is_empty() && *self.honor_filter.lock().unwrap() {
            let mut sent = false;
            for image in &mut images {
                if sent || sha256(&image.image) != *only {
                    image.image.clear();
                } else {
                    sent = true;
                }
            }
        }
        Ok(Response::new(ExtractResponse {
            full_text: self.text.into(),
            images,
            metadata: [("extractor".into(), "docling".into())].into(),
            ..Default::default()
        }))
    }
    async fn render_region(
        &self,
        request: Request<RenderRegionRequest>,
    ) -> Result<Response<RenderRegionResponse>, Status> {
        self.renders.lock().unwrap().push(request.into_inner());
        let answer = *self.render_answer.lock().unwrap();
        if let RenderAnswer::Sleep(wait) = answer {
            tokio::time::sleep(wait).await;
        }
        match answer {
            RenderAnswer::Sleep(_) => Err(Status::unavailable("too late")),
            RenderAnswer::Status(code) => Err(Status::new(code, "mock render refusal")),
            RenderAnswer::Png(width, height) => {
                let img = image::RgbImage::from_fn(width, height, |x, y| {
                    image::Rgb([(x % 251) as u8, (y % 241) as u8, 90])
                });
                let mut png = std::io::Cursor::new(Vec::new());
                img.write_to(&mut png, image::ImageFormat::Png).unwrap();
                Ok(Response::new(RenderRegionResponse {
                    png: png.into_inner(),
                    width,
                    height,
                }))
            }
        }
    }
    async fn capabilities(
        &self,
        _: Request<CapabilitiesRequest>,
    ) -> Result<Response<ExtractorInfo>, Status> {
        Ok(Response::new(ExtractorInfo::default()))
    }
}
struct OneChunk;
impl ChunkingStrategy for OneChunk {
    fn chunk(&self, text: &str) -> Vec<TextChunk> {
        vec![TextChunk {
            text: text.into(),
            start_char: 0,
            end_char: text.len(),
            chunk_index: 0,
            total_chunks: 1,
        }]
    }
}
struct Peers(Vec<tokio::task::JoinHandle<()>>);
impl Drop for Peers {
    fn drop(&mut self) {
        for task in &self.0 {
            task.abort();
        }
    }
}

/// A pipeline over private peers. The tempdir holds the sockets and is where
/// a test writes its image files.
struct Harness {
    pipeline: Pipeline,
    asked_for_images: Arc<Mutex<Vec<bool>>>,
    asked_for_bytes: Arc<Mutex<Vec<bool>>>,
    renders: Arc<Mutex<Vec<RenderRegionRequest>>>,
    render_answer: Arc<Mutex<RenderAnswer>>,
    images: Arc<Mutex<Vec<ImageRef>>>,
    extracts: Arc<Mutex<Vec<ExtractRequest>>>,
    extract_delay: Arc<Mutex<Option<std::time::Duration>>>,
    honor_filter: Arc<Mutex<bool>>,
    dir: tempfile::TempDir,
    _peers: Peers,
}

async fn harness(
    pool: ArangoPool,
    text: &'static str,
    images: Vec<ImageRef>,
    modalities: &[&str],
) -> Harness {
    harness_with(
        pool,
        text,
        images,
        modalities,
        PipelineConfig::default(),
        None,
        &[],
    )
    .await
}

/// Embedder request bodies, as the recording mock saw them.
type Requests = Arc<Mutex<Vec<Value>>>;

/// [`harness`] with the pipeline config given, and the embedder recording
/// every request body into `log` when one is given. The image requests
/// `failures` names are answered with their error, and need a `log`.
async fn harness_with(
    pool: ArangoPool,
    text: &'static str,
    images: Vec<ImageRef>,
    modalities: &[&str],
    config: PipelineConfig,
    log: Option<&mut Option<Requests>>,
    failures: &[embedding_mock::ImageFailure],
) -> Harness {
    assert!(
        failures.is_empty() || log.is_some(),
        "the failing embedder records, so it needs a log"
    );
    let dir = tempfile::tempdir().unwrap();
    let extract_path = dir.path().join("extract.sock");
    let embed_path = dir.path().join("embed.sock");
    let listener = tokio::net::UnixListener::bind(&extract_path).unwrap();
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        Some((next, listener))
    });
    let asked_for_images = Arc::new(Mutex::new(Vec::new()));
    let asked_for_bytes = Arc::new(Mutex::new(Vec::new()));
    let renders = Arc::new(Mutex::new(Vec::new()));
    let render_answer = Arc::new(Mutex::new(RenderAnswer::Png(1500, 1000)));
    let images = Arc::new(Mutex::new(images));
    let extracts = Arc::new(Mutex::new(Vec::new()));
    let extract_delay = Arc::new(Mutex::new(None));
    let honor_filter = Arc::new(Mutex::new(true));
    let extractor = Extractor {
        text,
        images: images.clone(),
        extracts: extracts.clone(),
        extract_delay: extract_delay.clone(),
        honor_filter: honor_filter.clone(),
        asked_for_images: asked_for_images.clone(),
        asked_for_bytes: asked_for_bytes.clone(),
        renders: renders.clone(),
        render_answer: render_answer.clone(),
    };
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ExtractionServiceServer::new(extractor))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let embedder = match log {
        Some(log) => {
            let (embedder, requests) = embedding_mock::start_embedder_failing_images(
                &embed_path,
                100,
                modalities,
                failures,
            )
            .await;
            *log = Some(requests);
            embedder
        }
        None => embedding_mock::start_embedder_with_modalities(&embed_path, 100, modalities).await,
    };
    let pipeline = Pipeline::new(
        ExtractionClient::connect_unix_at(&extract_path)
            .await
            .unwrap(),
        EmbeddingClient::connect_unix_at(&embed_path).await.unwrap(),
        pool,
        PipelineConfig {
            // The CLI asks for no pictures on ordinary documents; an image file
            // must ask regardless.
            extract_options: Default::default(),
            // The profile the fixtures provision, by name: `PipelineConfig`'s
            // default follows `HADES_DEFAULT_COLLECTION`, and a run with that
            // set to `codebase` would write where no figure collections exist.
            profile: profile(),
            ..config
        },
    );
    Harness {
        pipeline,
        asked_for_images,
        asked_for_bytes,
        renders,
        render_answer,
        images,
        extracts,
        extract_delay,
        honor_filter,
        dir,
        _peers: Peers(vec![server, embedder]),
    }
}

fn profile() -> &'static CollectionProfile {
    CollectionProfile::get("default").unwrap()
}

/// Every collection the default profile names, figures included.
async fn create_profile_collections(pool: &ArangoPool) {
    let p = profile();
    for name in [
        p.metadata,
        p.chunks,
        p.embeddings,
        p.figures.unwrap(),
        p.figure_embeddings.unwrap(),
    ] {
        crud::create_collection(pool, name, Some(2)).await.unwrap();
    }
}

async fn rows(pool: &ArangoPool, collection: &str, parent: &str) -> Vec<Value> {
    query::query(
        pool,
        "FOR d IN @@c FILTER d.parent_key == @k SORT d._key RETURN d",
        Some(&json!({"@c": collection, "k": parent})),
        None,
        false,
        ExecutionTarget::Reader,
    )
    .await
    .unwrap()
    .results
}

fn image_bytes(format: image::ImageFormat, shade: u8) -> Vec<u8> {
    let img = image::RgbImage::from_fn(64, 48, |x, y| {
        image::Rgb([shade, (x * 4) as u8, (y * 5) as u8])
    });
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, format).unwrap();
    out.into_inner()
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

#[tokio::test]
async fn an_image_file_with_no_text_is_stored_with_one_figure() {
    with_temp_db("figures_no_text", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        let bytes = image_bytes(image::ImageFormat::Jpeg, 10);
        let path = write(h.dir.path(), "photo.jpg", &bytes);

        let result = h.pipeline.process_document(&path, "photo", &OneChunk).await;
        assert!(result.success, "{result:?}");
        assert_eq!(result.chunk_count, 0);
        assert_eq!(*h.asked_for_images.lock().unwrap(), [true]);

        let doc = crud::get_document(&pool, "documents", "photo")
            .await
            .unwrap();
        assert_eq!(doc["chunk_count"], 0);
        assert_eq!(doc["embedding_model"], "jinaai/jina-embeddings-v4");
        assert!(rows(&pool, "chunks", "photo").await.is_empty());
        assert!(rows(&pool, "embeddings", "photo").await.is_empty());

        let figures = rows(&pool, "figures", "photo").await;
        assert_eq!(figures.len(), 1, "{figures:?}");
        let figure = &figures[0];
        assert_eq!(figure["_key"], "photo_fig_0");
        assert_eq!(figure["kind"], "file");
        assert_eq!(figure["index"], 0);
        assert_eq!(figure["image_sha256"], sha256(&bytes));
        assert_eq!(figure["mime_type"], "image/jpeg");
        assert_eq!(
            (figure["width"].as_u64(), figure["height"].as_u64()),
            (Some(64), Some(48))
        );
        assert!(figure.get("page_no").is_none());

        let vectors = rows(&pool, "figure_embeddings", "photo").await;
        assert_eq!(vectors.len(), 1, "{vectors:?}");
        assert_eq!(vectors[0]["_key"], "photo_fig_0_emb");
        assert_eq!(vectors[0]["figure_key"], "photo_fig_0");
        assert_eq!(vectors[0]["embedding"].as_array().unwrap().len(), 2048);
        assert_eq!(vectors[0]["dimension"], 2048);
    })
    .await;
}

#[tokio::test]
async fn an_image_with_ocr_text_also_stores_passages() {
    with_temp_db("figures_ocr", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let picture = ImageRef {
            class_name: "bar_chart".into(),
            class_confidence: 0.5,
            ocr_text: "Quarterly revenue".into(),
            ..Default::default()
        };
        let h = harness(
            pool.clone(),
            "Quarterly revenue chart",
            vec![picture],
            &["text", "image"],
        )
        .await;
        let path = write(
            h.dir.path(),
            "chart.png",
            &image_bytes(image::ImageFormat::Png, 20),
        );

        let result = h.pipeline.process_document(&path, "chart", &OneChunk).await;
        assert!(result.success, "{result:?}");
        assert!(result.chunk_count >= 1);

        let doc = crud::get_document(&pool, "documents", "chart")
            .await
            .unwrap();
        assert_eq!(doc["full_text"], "Quarterly revenue chart");
        assert_eq!(doc["chunk_count"], result.chunk_count);
        let chunks = rows(&pool, "chunks", "chart").await;
        assert_eq!(chunks.len(), result.chunk_count);
        assert_eq!(chunks[0]["text"], "Quarterly revenue chart");
        assert_eq!(
            rows(&pool, "embeddings", "chart").await.len(),
            result.chunk_count
        );

        let figures = rows(&pool, "figures", "chart").await;
        assert_eq!(figures.len(), 1, "{figures:?}");
        assert_eq!(figures[0]["class_name"], "bar_chart");
        assert_eq!(figures[0]["class_confidence"], 0.5);
        assert_eq!(figures[0]["ocr_text"], "Quarterly revenue");
        assert_eq!(figures[0]["mime_type"], "image/png");
        assert_eq!(rows(&pool, "figure_embeddings", "chart").await.len(), 1);
    })
    .await;
}

#[tokio::test]
async fn reingesting_a_changed_image_replaces_its_figure() {
    with_temp_db("figures_reingest", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        let first = image_bytes(image::ImageFormat::Png, 30);
        let path = write(h.dir.path(), "photo.png", &first);
        let result = h.pipeline.process_document(&path, "photo", &OneChunk).await;
        assert!(result.success, "{result:?}");
        let old_vector = rows(&pool, "figure_embeddings", "photo").await[0]["embedding"].clone();

        let second = image_bytes(image::ImageFormat::Png, 200);
        assert_ne!(first, second);
        std::fs::write(&path, &second).unwrap();
        let result = h.pipeline.process_document(&path, "photo", &OneChunk).await;
        assert!(result.success, "{result:?}");

        let figures = rows(&pool, "figures", "photo").await;
        assert_eq!(figures.len(), 1, "{figures:?}");
        assert_eq!(figures[0]["image_sha256"], sha256(&second));
        let vectors = rows(&pool, "figure_embeddings", "photo").await;
        assert_eq!(vectors.len(), 1, "{vectors:?}");
        assert_ne!(
            vectors[0]["embedding"], old_vector,
            "the new bytes were embedded"
        );
    })
    .await;
}

#[tokio::test]
async fn an_undecodable_image_fails_by_name() {
    with_temp_db("figures_undecodable", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        let path = write(h.dir.path(), "photo.png", b"not a png");

        let result = h.pipeline.process_document(&path, "photo", &OneChunk).await;
        assert!(!result.success, "{result:?}");
        let error = result.error.unwrap();
        assert!(error.contains("photo.png"), "{error}");
        let p = profile();
        for collection in [
            p.metadata,
            p.chunks,
            p.embeddings,
            p.figures.unwrap(),
            p.figure_embeddings.unwrap(),
        ] {
            assert_eq!(
                crud::count_collection(&pool, collection).await.unwrap(),
                0,
                "{collection}"
            );
        }
    })
    .await;
}

/// A backend that cannot embed pictures must refuse the image file rather
/// than store a document whose figure has no vector.
#[tokio::test]
async fn a_text_only_embedder_fails_an_image_and_stores_nothing() {
    with_temp_db("figures_text_only", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(pool.clone(), "some text", vec![], &["text"]).await;
        let path = write(
            h.dir.path(),
            "photo.webp",
            &image_bytes(image::ImageFormat::WebP, 5),
        );

        let result = h.pipeline.process_document(&path, "photo", &OneChunk).await;
        assert!(!result.success, "{result:?}");
        assert!(result.error.unwrap().contains("image"));
        assert!(
            crud::get_document(&pool, "documents", "photo")
                .await
                .unwrap_err()
                .is_not_found()
        );
        assert!(rows(&pool, "chunks", "photo").await.is_empty());
        assert!(rows(&pool, "figures", "photo").await.is_empty());
    })
    .await;
}

/// Re-ingesting any document clears figures stored under its key, so a PDF
/// that lost a picture does not keep a stale one (s15 ruling 3). A text
/// document still stores exactly as before.
#[tokio::test]
async fn reingesting_a_text_document_clears_its_stale_figures() {
    with_temp_db("figures_text_doc", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        crud::insert_documents(
            &pool,
            "figures",
            &[
                json!({"_key":"paper_fig_0","parent_key":"paper","kind":"figure"}),
                json!({"_key":"other_fig_0","parent_key":"other","kind":"figure"}),
            ],
            false,
        )
        .await
        .unwrap();
        crud::insert_documents(
            &pool,
            "figure_embeddings",
            &[
                json!({"_key":"paper_fig_0_emb","parent_key":"paper","figure_key":"paper_fig_0"}),
                json!({"_key":"other_fig_0_emb","parent_key":"other","figure_key":"other_fig_0"}),
            ],
            false,
        )
        .await
        .unwrap();
        let h = harness(pool.clone(), "paper text", vec![], &["text", "image"]).await;
        let path = write(h.dir.path(), "paper.txt", b"paper text");

        let result = h.pipeline.process_document(&path, "paper", &OneChunk).await;
        assert!(result.success, "{result:?}");
        assert_eq!(result.chunk_count, 1);
        // Under a figure profile every document asks for pictures, since the
        // pipeline cannot tell from the extension which ones hold any; the
        // extractor finds none in a text file.
        assert_eq!(*h.asked_for_images.lock().unwrap(), [true]);
        assert!(rows(&pool, "figures", "paper").await.is_empty());
        assert!(rows(&pool, "figure_embeddings", "paper").await.is_empty());
        assert_eq!(rows(&pool, "figures", "other").await.len(), 1);
        assert_eq!(rows(&pool, "figure_embeddings", "other").await.len(), 1);
        assert_eq!(rows(&pool, "chunks", "paper").await.len(), 1);
    })
    .await;
}

/// A text document with no text still fails as it always has: only image
/// files may be stored without passages.
#[tokio::test]
async fn a_text_document_with_no_content_still_fails() {
    with_temp_db("figures_empty_text", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        let path = write(h.dir.path(), "empty.txt", b"");

        let result = h.pipeline.process_document(&path, "empty", &OneChunk).await;
        assert!(!result.success, "{result:?}");
        assert!(result.error.unwrap().contains("no content"));
        assert!(
            crud::get_document(&pool, "documents", "empty")
                .await
                .unwrap_err()
                .is_not_found()
        );
    })
    .await;
}

// ── db_query lists figures beside passages (s15/g6 design section 7) ─────────

// The search tests share dispatch's process-wide four-search budget, not
// database state, so they take turns rather than race for admission.
static SEARCH: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// The two decode slots are process-wide. A test that holds them, or that reads
// a fetch's timing while others run, takes this so they do not interleave.
static SLOTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// `db.query` through the public service envelope, embedding against the
/// harness's private mock on the legacy path.
async fn search(pool: &ArangoPool, h: &Harness, params: Value) -> DaemonResponse {
    search_within(pool, h, params, std::time::Duration::from_secs(15)).await
}

/// [`search`] under the request timeout given.
async fn search_within(
    pool: &ArangoPool,
    h: &Harness,
    params: Value,
    request_timeout: std::time::Duration,
) -> DaemonResponse {
    let mut config = HadesConfig::with_database(pool.database());
    config.embedding.service.socket = h
        .dir
        .path()
        .join("embed.sock")
        .to_string_lossy()
        .into_owned();
    handle_request(
        pool,
        &config,
        ConnectionPolicy::agent_only(),
        &serde_json::to_vec(&json!({"command":"db.query","params":params})).unwrap(),
        request_timeout,
    )
    .await
}

/// Query text the mock embeds as this image's own vector, the same base64 of
/// the same prepared PNG the ingest sent.
fn query_for(bytes: &[u8]) -> String {
    use base64::Engine as _;
    let png = hades_core::figures::prepare_image(bytes).unwrap().embed_png;
    format!(
        "{}{}",
        embedding_mock::IMAGE_QUERY_PREFIX,
        base64::engine::general_purpose::STANDARD.encode(png)
    )
}

/// Ingest a file and stamp the source identity the CLI writes after
/// `process_document` (ingest.rs), which the figures list reports.
async fn ingest(pool: &ArangoPool, h: &Harness, name: &str, key: &str, bytes: &[u8]) {
    let path = write(h.dir.path(), name, bytes);
    let result = h.pipeline.process_document(&path, key, &OneChunk).await;
    assert!(result.success, "{result:?}");
    crud::update_document(
        pool,
        "documents",
        key,
        &json!({"source_path": path.display().to_string(), "source_rel": format!("corpus/{name}")}),
    )
    .await
    .unwrap();
}

fn figures(data: &Value) -> &Vec<Value> {
    data["figures"].as_array().expect("figures list")
}

#[tokio::test]
async fn a_search_returns_figures_beside_passages() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_search", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let lake = image_bytes(image::ImageFormat::Png, 10);
        let city = image_bytes(image::ImageFormat::Png, 90);
        let images = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        ingest(&pool, &images, "lake.png", "lake", &lake).await;
        ingest(&pool, &images, "city.png", "city", &city).await;
        let text = harness(
            pool.clone(),
            "harbour survey notes",
            vec![],
            &["text", "image"],
        )
        .await;
        ingest(&pool, &text, "notes.txt", "notes", b"harbour survey notes").await;

        let response = search(
            &pool,
            &images,
            json!({"text": query_for(&lake), "limit": 5, "figure_limit": 3}),
        )
        .await;
        assert!(response.success, "{response:?}");
        let data = response.data.unwrap();
        assert!(!data["results"].as_array().unwrap().is_empty(), "{data}");
        let list = figures(&data);
        assert_eq!(list.len(), 2, "{data}");
        assert_eq!(data["figure_count"], 2);
        assert_eq!(data["figures_state"], "ok");
        assert_eq!(list[0]["figure_key"], "lake_fig_0");
        assert_eq!(list[0]["parent_key"], "lake");
        assert_eq!(list[0]["kind"], "file");
        assert_eq!(list[0]["source_rel"], "corpus/lake.png");
        assert!((list[0]["score"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(list[1]["figure_key"], "city_fig_0");
        assert!(list[1]["score"].as_f64().unwrap() < list[0]["score"].as_f64().unwrap());
        let fields: std::collections::BTreeSet<&str> = [
            "figure_key",
            "parent_key",
            "kind",
            "page_no",
            "class_name",
            "caption",
            "ocr_text",
            "chunk_key",
            "source_rel",
            "openable",
            "not_openable",
            "score",
        ]
        .into();
        for entry in list {
            // A network agent sees the relative path only, never the absolute one.
            let keys: std::collections::BTreeSet<&str> = entry
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(keys, fields, "{entry}");
        }

        // Hybrid re-scores passages only; figures keep their vector ranking.
        let hybrid = search(
            &pool,
            &images,
            json!({"text": query_for(&lake), "limit": 5, "figure_limit": 3, "hybrid": true}),
        )
        .await;
        assert!(hybrid.success, "{hybrid:?}");
        assert_eq!(hybrid.data.unwrap()["figures"], data["figures"]);
    })
    .await;
}

#[tokio::test]
async fn figure_limit_caps_and_zero_turns_it_off() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_limit", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let lake = image_bytes(image::ImageFormat::Png, 10);
        let h = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        ingest(&pool, &h, "lake.png", "lake", &lake).await;
        ingest(
            &pool,
            &h,
            "city.png",
            "city",
            &image_bytes(image::ImageFormat::Png, 90),
        )
        .await;

        let one = search(
            &pool,
            &h,
            json!({"text": query_for(&lake), "figure_limit": 1}),
        )
        .await;
        assert!(one.success, "{one:?}");
        let one = one.data.unwrap();
        assert_eq!(figures(&one).len(), 1, "{one}");
        assert_eq!(one["figure_count"], 1);
        assert_eq!(figures(&one)[0]["figure_key"], "lake_fig_0");

        // Omitted, the default of 3 covers both stored figures.
        let default = search(&pool, &h, json!({"text": query_for(&lake)})).await;
        assert!(default.success, "{default:?}");
        assert_eq!(figures(&default.data.unwrap()).len(), 2);

        let off = search(
            &pool,
            &h,
            json!({"text": query_for(&lake), "figure_limit": 0}),
        )
        .await;
        assert!(off.success, "{off:?}");
        let off = off.data.unwrap();
        assert_eq!(off["figures"], json!([]));
        assert_eq!(off["figure_count"], 0);

        let over = search(
            &pool,
            &h,
            json!({"text": query_for(&lake), "figure_limit": 11}),
        )
        .await;
        assert!(!over.success, "{over:?}");
        assert_eq!(over.error_code.as_deref(), Some("INVALID_PARAMS"));
        assert!(over.error.unwrap().contains("figure_limit"));
    })
    .await;
}

/// A database ingested before s15 has no figure collections. Its search
/// still succeeds, with an empty figures list rather than a 404.
#[tokio::test]
async fn a_database_without_figure_collections_returns_no_figures() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_absent", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(
            pool.clone(),
            "harbour survey notes",
            vec![],
            &["text", "image"],
        )
        .await;
        ingest(&pool, &h, "notes.txt", "notes", b"harbour survey notes").await;
        let p = profile();
        for name in [p.figures.unwrap(), p.figure_embeddings.unwrap()] {
            crud::drop_collection(&pool, name, false).await.unwrap();
        }

        let response = search(&pool, &h, json!({"text": "harbour", "figure_limit": 3})).await;
        assert!(response.success, "{response:?}");
        let data = response.data.unwrap();
        assert_eq!(data["results"].as_array().unwrap().len(), 1, "{data}");
        assert_eq!(data["figures"], json!([]));
        assert_eq!(data["figure_count"], 0);
        assert_eq!(data["figures_state"], "absent");
    })
    .await;
}

#[tokio::test]
async fn ocr_text_in_a_result_is_cut_to_500_characters() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_ocr_cut", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        // Two-byte characters, so a byte cut would differ from a character cut.
        let picture = ImageRef {
            ocr_text: "ü".repeat(700),
            ..Default::default()
        };
        let h = harness(pool.clone(), "", vec![picture], &["text", "image"]).await;
        let sign = image_bytes(image::ImageFormat::Png, 40);
        ingest(&pool, &h, "sign.png", "sign", &sign).await;
        let stored = rows(&pool, "figures", "sign").await;
        assert_eq!(stored[0]["ocr_text"].as_str().unwrap().chars().count(), 700);

        let response = search(&pool, &h, json!({"text": query_for(&sign)})).await;
        assert!(response.success, "{response:?}");
        let data = response.data.unwrap();
        assert_eq!(figures(&data).len(), 1, "{data}");
        assert_eq!(figures(&data)[0]["ocr_text"], "ü".repeat(500));
    })
    .await;
}

/// A figure scan that fails must not take the passages with it: the text
/// results come back unchanged and the figures part names its own failure
/// (s15/g6 anti-goal: the s14 text scores do not drop).
#[tokio::test]
async fn a_broken_figure_vector_does_not_cost_the_text_results() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_broken", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(
            pool.clone(),
            "harbour survey notes",
            vec![],
            &["text", "image"],
        )
        .await;
        ingest(&pool, &h, "notes.txt", "notes", b"harbour survey notes").await;
        let mut vector = vec![0.0; 2048];
        vector[5] = 1.0;
        crud::insert_documents(
            &pool,
            "figures",
            &[json!({"_key":"bad_fig_0","parent_key":"bad","kind":"file","index":0})],
            false,
        )
        .await
        .unwrap();
        crud::insert_documents(
            &pool,
            "figure_embeddings",
            &[
                json!({"_key":"bad_fig_0_emb","figure_key":"bad_fig_0","parent_key":"bad",
                     "model":"some/other-model","dimension":2048,"embedding":vector}),
            ],
            false,
        )
        .await
        .unwrap();

        let off = search(&pool, &h, json!({"text": "harbour", "figure_limit": 0})).await;
        assert!(off.success, "{off:?}");
        let off = off.data.unwrap();
        let on = search(&pool, &h, json!({"text": "harbour"})).await;
        assert!(on.success, "{on:?}");
        let on = on.data.unwrap();
        assert_eq!(on["results"], off["results"]);
        assert_eq!(on["result_count"], 1, "{on}");
        assert_eq!(on["figures"], json!([]));
        assert_eq!(on["figure_count"], 0);
        assert_eq!(on["figures_state"], "failed");
        let error = on["figures_error"].as_str().expect("figures_error string");
        assert!(!error.is_empty());
        // The message names the cause, not only the step that failed.
        assert!(error.contains("incompatible"), "{error}");
    })
    .await;
}

#[tokio::test]
async fn text_results_are_identical_with_figures_on_and_off() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_on_off", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let lake = image_bytes(image::ImageFormat::Png, 10);
        let images = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        ingest(&pool, &images, "lake.png", "lake", &lake).await;
        let text = harness(
            pool.clone(),
            "harbour survey notes",
            vec![],
            &["text", "image"],
        )
        .await;
        ingest(&pool, &text, "notes.txt", "notes", b"harbour survey notes").await;

        let off = search(
            &pool,
            &images,
            json!({"text": query_for(&lake), "figure_limit": 0}),
        )
        .await;
        assert!(off.success, "{off:?}");
        let off = off.data.unwrap();
        let on = search(
            &pool,
            &images,
            json!({"text": query_for(&lake), "figure_limit": 3}),
        )
        .await;
        assert!(on.success, "{on:?}");
        let on = on.data.unwrap();
        assert!(!off["results"].as_array().unwrap().is_empty(), "{off}");
        assert_eq!(on["results"], off["results"]);
        assert_eq!(off["figures_state"], "off");
        assert_eq!(on["figures_state"], "ok");
        assert_eq!(figures(&on).len(), 1, "{on}");
        assert!(off.get("figures_error").is_none(), "{off}");
        assert!(on.get("figures_error").is_none(), "{on}");
    })
    .await;
}

/// A request whose timeout is no more than the figure margin leaves the
/// figure phase no time at all, so the scan must stop at once and the
/// passages come back with `figures_state: "failed"`, not lost to
/// `INTERNAL: request timed out` (s15/g6 review).
#[tokio::test]
async fn a_figure_scan_out_of_time_keeps_the_passages() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_deadline", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let lake = image_bytes(image::ImageFormat::Png, 10);
        let images = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        ingest(&pool, &images, "lake.png", "lake", &lake).await;
        let text = harness(
            pool.clone(),
            "harbour survey notes",
            vec![],
            &["text", "image"],
        )
        .await;
        ingest(&pool, &text, "notes.txt", "notes", b"harbour survey notes").await;

        let off = search(
            &pool,
            &images,
            json!({"text": query_for(&lake), "figure_limit": 0}),
        )
        .await;
        assert!(off.success, "{off:?}");
        let off = off.data.unwrap();
        let late = search_within(
            &pool,
            &images,
            json!({"text": query_for(&lake), "figure_limit": 3}),
            hades_core::dispatch::FIGURE_DEADLINE_MARGIN,
        )
        .await;
        assert!(late.success, "{late:?}");
        let late = late.data.unwrap();
        assert!(!off["results"].as_array().unwrap().is_empty(), "{off}");
        assert_eq!(late["results"], off["results"]);
        assert_eq!(late["figures"], json!([]));
        assert_eq!(late["figure_count"], 0);
        assert_eq!(late["figures_state"], "failed", "{late}");
        let error = late["figures_error"]
            .as_str()
            .expect("figures_error string");
        assert!(error.contains("ran out of time"), "{error}");
    })
    .await;
}

#[tokio::test]
async fn figures_state_names_why_the_list_is_empty() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_state", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(
            pool.clone(),
            "harbour survey notes",
            vec![],
            &["text", "image"],
        )
        .await;
        ingest(&pool, &h, "notes.txt", "notes", b"harbour survey notes").await;

        // Present but empty: the scan ran and matched nothing.
        let empty = search(&pool, &h, json!({"text": "harbour"})).await;
        assert!(empty.success, "{empty:?}");
        let empty = empty.data.unwrap();
        assert_eq!(empty["figures"], json!([]));
        assert_eq!(empty["figures_state"], "ok");

        let p = profile();
        for name in [p.figures.unwrap(), p.figure_embeddings.unwrap()] {
            crud::drop_collection(&pool, name, false).await.unwrap();
        }
        let absent = search(&pool, &h, json!({"text": "harbour"})).await;
        assert!(absent.success, "{absent:?}");
        let absent = absent.data.unwrap();
        assert_eq!(absent["figures"], json!([]));
        assert_eq!(absent["figures_state"], "absent");
    })
    .await;
}

// ── db.figure (s15/g6 design 8) ─────────────────────────────────────────

/// `db.figure` through the public service envelope under `policy`.
async fn fetch(pool: &ArangoPool, policy: ConnectionPolicy, key: &str) -> DaemonResponse {
    handle_request(
        pool,
        &HadesConfig::with_database(pool.database()),
        policy,
        &serde_json::to_vec(&json!({"command":"db.figure","params":{"figure_key":key}})).unwrap(),
        std::time::Duration::from_secs(15),
    )
    .await
}

#[tokio::test]
async fn db_figure_returns_the_ingested_image() {
    with_temp_db("figures_fetch", Fixtures::Empty, |pool| async move {
        use base64::Engine as _;
        use hades_core::dispatch::{DaemonCommand, DbFigureParams, dispatch};
        use hades_core::figures::AttachScope;

        create_profile_collections(&pool).await;
        let h = harness(pool.clone(), "", vec![], &["text", "image"]).await;
        let lake = image_bytes(image::ImageFormat::Png, 10);
        ingest(&pool, &h, "lake.png", "lake", &lake).await;
        let absolute = h.dir.path().join("lake.png").display().to_string();

        // The handler, with the scope a transport would set.
        let data = dispatch(
            &pool,
            &HadesConfig::with_database(pool.database()),
            DaemonCommand::DbFigure(DbFigureParams {
                figure_key: "lake_fig_0".into(),
                scope: AttachScope::Roots(vec![h.dir.path().to_path_buf()]),
                files: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(data["figure_key"], "lake_fig_0");
        assert_eq!(data["parent_key"], "lake");
        assert_eq!(data["kind"], "file");
        assert_eq!(data["mime_type"], "image/jpeg");
        assert_eq!(data["source_rel"], "corpus/lake.png");
        assert_eq!(
            (data["width"].as_u64(), data["height"].as_u64()),
            (Some(64), Some(48))
        );
        assert!(data.get("source_path").is_none(), "{data}");
        assert!(
            !data.to_string().contains(&absolute),
            "absolute path leaked"
        );
        let jpeg = base64::engine::general_purpose::STANDARD
            .decode(data["data_base64"].as_str().unwrap())
            .unwrap();
        let decoded = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (64, 48));

        // Through the service: a network endpoint with the folder named as an
        // attach root serves it, and one with no roots refuses it.
        let mut rooted = ConnectionPolicy::agent_only();
        rooted.attach_roots = vec![h.dir.path().to_path_buf()];
        let served = fetch(&pool, rooted.clone(), "lake_fig_0").await;
        assert!(served.success, "{served:?}");
        let refused = fetch(&pool, ConnectionPolicy::agent_only(), "lake_fig_0").await;
        assert_eq!(
            refused.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{refused:?}"
        );
        let message = refused.error.unwrap();
        assert!(message.starts_with("outside_attach_root: "), "{message}");
        assert!(message.contains("corpus/lake.png"), "{message}");
        assert!(!message.contains(&absolute), "{message}");

        // A figure nobody stored is not found.
        let unknown = fetch(&pool, rooted.clone(), "nothing_fig_0").await;
        assert_eq!(
            unknown.error_code.as_deref(),
            Some("NOT_FOUND"),
            "{unknown:?}"
        );

        // The file changed after ingest: refused, never a different picture.
        std::fs::write(
            h.dir.path().join("lake.png"),
            image_bytes(image::ImageFormat::Png, 99),
        )
        .unwrap();
        let changed = fetch(&pool, rooted.clone(), "lake_fig_0").await;
        assert_eq!(
            changed.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{changed:?}"
        );
        assert!(changed.error.unwrap().starts_with("changed: "));

        // The file is gone.
        std::fs::remove_file(h.dir.path().join("lake.png")).unwrap();
        let missing = fetch(&pool, rooted, "lake_fig_0").await;
        assert_eq!(
            missing.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{missing:?}"
        );
        assert!(missing.error.unwrap().starts_with("missing: "));
    })
    .await;
}

#[tokio::test]
async fn db_figure_on_a_database_without_figures_is_not_found() {
    with_temp_db("figures_fetch_none", Fixtures::Empty, |pool| async move {
        // A database ingested before s15 has no figures collection.
        let resp = fetch(&pool, ConnectionPolicy::local_admin(), "lake_fig_0").await;
        assert_eq!(resp.error_code.as_deref(), Some("NOT_FOUND"), "{resp:?}");
    })
    .await;
}

// ── db.purge removes a document's figures with it ───────────────────────

/// `db.purge` through the public service envelope as a local admin.
async fn purge(pool: &ArangoPool, document_id: &str) -> DaemonResponse {
    handle_request(
        pool,
        &HadesConfig::with_database(pool.database()),
        ConnectionPolicy::local_admin(),
        &serde_json::to_vec(&json!({"command":"db.purge","params":{"document_id":document_id}}))
            .unwrap(),
        std::time::Duration::from_secs(15),
    )
    .await
}

/// Purging an image document must not leave its figure listed by `db_query`
/// with its caption and OCR text, nor a `db_figure` that answers `missing`.
#[tokio::test]
async fn purging_an_image_document_removes_its_figures() {
    let _serial = SEARCH.lock().await;
    with_temp_db("figures_purge", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let picture = ImageRef {
            caption: "Lake at dawn".into(),
            ocr_text: "NO SWIMMING".into(),
            ..Default::default()
        };
        let h = harness(pool.clone(), "", vec![picture], &["text", "image"]).await;
        let lake = image_bytes(image::ImageFormat::Png, 10);
        ingest(&pool, &h, "lake.png", "lake", &lake).await;
        // Another document's figure row, which the purge must leave alone.
        crud::insert_documents(
            &pool,
            "figures",
            &[json!({"_key":"other_fig_0","parent_key":"other","kind":"file","index":0})],
            false,
        )
        .await
        .unwrap();
        assert_eq!(rows(&pool, "figures", "lake").await.len(), 1);
        assert_eq!(rows(&pool, "figure_embeddings", "lake").await.len(), 1);

        let purged = purge(&pool, "documents/lake").await;
        assert!(purged.success, "{purged:?}");
        let data = purged.data.unwrap();
        assert_eq!(data["deleted"]["metadata"], 1, "{data}");
        assert_eq!(data["deleted"]["figures"], 1, "{data}");
        assert_eq!(data["deleted"]["figure_embeddings"], 1, "{data}");
        // One metadata row, no passages (the image has no text), one figure
        // and its vector.
        assert_eq!(data["total_deleted"], 3, "{data}");

        assert!(rows(&pool, "figures", "lake").await.is_empty());
        assert!(rows(&pool, "figure_embeddings", "lake").await.is_empty());
        assert_eq!(rows(&pool, "figures", "other").await.len(), 1);

        let response = search(&pool, &h, json!({"text": query_for(&lake)})).await;
        assert!(response.success, "{response:?}");
        let data = response.data.unwrap();
        assert_eq!(data["figures"], json!([]), "{data}");
        assert_eq!(data["figures_state"], "ok");

        let fetched = fetch(&pool, ConnectionPolicy::local_admin(), "lake_fig_0").await;
        assert_eq!(
            fetched.error_code.as_deref(),
            Some("NOT_FOUND"),
            "{fetched:?}"
        );
    })
    .await;
}

/// A database ingested before s15 has no figure collections. Its purge must
/// not fail on them (AQL against a missing collection is error 1203).
#[tokio::test]
async fn purge_works_on_a_database_without_figure_collections() {
    with_temp_db("figures_purge_absent", Fixtures::Empty, |pool| async move {
        let p = profile();
        for name in [p.metadata, p.chunks, p.embeddings] {
            crud::create_collection(&pool, name, Some(2)).await.unwrap();
        }
        crud::insert_documents(&pool, "documents", &[json!({"_key":"notes"})], false)
            .await
            .unwrap();
        crud::insert_documents(
            &pool,
            "chunks",
            &[json!({"_key":"notes_chunk_0","parent_key":"notes"})],
            false,
        )
        .await
        .unwrap();

        let purged = purge(&pool, "documents/notes").await;
        assert!(purged.success, "{purged:?}");
        let data = purged.data.unwrap();
        assert_eq!(data["deleted"]["metadata"], 1, "{data}");
        assert_eq!(data["deleted"]["chunks"], 1, "{data}");
        assert_eq!(data["deleted"]["figures"], 0, "{data}");
        assert_eq!(data["deleted"]["figure_embeddings"], 0, "{data}");
        assert_eq!(data["total_deleted"], 2, "{data}");
    })
    .await;
}

// ── images embed with the profile's passage task ────────────────────────

/// The spec embeds pictures with the passage task (Jina's `retrieval`
/// adapter). `--task` picks the text adapter only: `code` there must not send
/// an image through the code adapter.
#[tokio::test]
async fn an_image_embeds_with_the_passage_task_whatever_the_text_task() {
    with_temp_db("figures_passage_task", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let mut log = None;
        let config = PipelineConfig {
            embed_task: "code".into(),
            ..PipelineConfig::default()
        };
        let h = harness_with(
            pool.clone(),
            "",
            vec![],
            &["text", "image"],
            config,
            Some(&mut log),
            &[],
        )
        .await;
        let path = write(
            h.dir.path(),
            "photo.png",
            &image_bytes(image::ImageFormat::Png, 10),
        );

        let result = h.pipeline.process_document(&path, "photo", &OneChunk).await;
        assert!(result.success, "{result:?}");
        let requests = log.unwrap().lock().unwrap().clone();
        let images: Vec<&Value> = requests
            .iter()
            .filter(|r| r.get("images").is_some())
            .collect();
        assert_eq!(images.len(), 1, "{requests:?}");
        assert_eq!(images[0]["task"], "retrieval.passage", "{:?}", images[0]);
    })
    .await;
}

/// Splits "intro <!-- image --> more" into the passage before the placeholder
/// and the passage that holds it.
struct AtPlaceholder;
impl ChunkingStrategy for AtPlaceholder {
    fn chunk(&self, text: &str) -> Vec<TextChunk> {
        let Some(cut) = text.find("<!--") else {
            return Vec::new();
        };
        [(0, cut), (cut, text.len())]
            .iter()
            .enumerate()
            .map(|(i, &(start, end))| TextChunk {
                text: text[start..end].into(),
                start_char: start,
                end_char: end,
                chunk_index: i,
                total_chunks: 2,
            })
            .collect()
    }
}

const PDF_TEXT: &str = "intro <!-- image --> more";

/// A picture inside a PDF, as the extractor reports it with crops requested.
fn crop(index: u32, bytes: Vec<u8>, offset: i64, class: &str) -> ImageRef {
    ImageRef {
        index,
        page_no: 2 + index,
        bbox: Some(hades_proto::extraction::BoundingBox {
            l: 10.0,
            t: 20.0,
            r: 110.0,
            b: 220.0,
            coord_origin: "TOPLEFT".into(),
        }),
        class_name: class.into(),
        class_confidence: if class.is_empty() { 0.0 } else { 0.9 },
        image: bytes,
        mime_type: "image/jpeg".into(),
        text_offset: offset,
        ..Default::default()
    }
}

/// A picture the extractor found inside a PDF becomes a `figure` row beside
/// the passage it sits in, with its own vector from the passage task (s16).
#[tokio::test]
async fn a_pdf_figure_is_stored_and_linked_to_its_passage() {
    with_temp_db("figures_pdf", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let bytes = image_bytes(image::ImageFormat::Jpeg, 30);
        let mut log = None;
        let h = harness_with(
            pool.clone(),
            PDF_TEXT,
            vec![crop(0, bytes.clone(), 6, "bar_chart")],
            &["text", "image"],
            PipelineConfig::default(),
            Some(&mut log),
            &[],
        )
        .await;
        let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");

        let result = h
            .pipeline
            .process_document(&path, "paper", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!((result.figures, result.figures_skipped), (1, 0));
        assert_eq!(result.chunk_count, 2);
        assert_eq!(*h.asked_for_bytes.lock().unwrap(), [true]);

        let figures = rows(&pool, "figures", "paper").await;
        assert_eq!(figures.len(), 1, "{figures:?}");
        let figure = &figures[0];
        assert_eq!(figure["_key"], "paper_fig_0");
        assert_eq!(figure["kind"], "figure");
        assert_eq!(figure["chunk_key"], "paper_chunk_1");
        assert_eq!(figure["page_no"], 2);
        assert_eq!(figure["bbox"]["l"], 10.0);
        assert_eq!(figure["bbox"]["b"], 220.0);
        assert_eq!(figure["bbox"]["coord_origin"], "TOPLEFT");
        assert_eq!(figure["class_name"], "bar_chart");
        assert_eq!(figure["image_sha256"], sha256(&bytes));
        assert_eq!(figure["mime_type"], "image/jpeg");
        // The row a passage-link points at is the stored chunk row.
        let chunks = rows(&pool, "chunks", "paper").await;
        assert!(chunks.iter().any(|c| c["_key"] == figure["chunk_key"]));

        let vectors = rows(&pool, "figure_embeddings", "paper").await;
        assert_eq!(vectors.len(), 1, "{vectors:?}");
        assert_eq!(vectors[0]["figure_key"], "paper_fig_0");

        let requests = log.unwrap().lock().unwrap().clone();
        let images: Vec<&Value> = requests
            .iter()
            .filter(|r| r.get("images").is_some())
            .collect();
        assert_eq!(images.len(), 1, "{requests:?}");
        assert_eq!(images[0]["task"], "retrieval.passage");
    })
    .await;
}

/// The CLI builds its pipeline with `ExtractOptions::default()`, which asks
/// for no pictures; the harness does the same. A PDF must still get its
/// figures, so the pipeline has to ask the extractor for them itself.
#[tokio::test]
async fn a_pdf_stores_its_figures_when_the_caller_passes_default_options() {
    with_temp_db("figures_pdf_cli", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        // `harness_with` sets `extract_options: Default::default()` itself.
        let h = harness_with(
            pool.clone(),
            PDF_TEXT,
            vec![crop(0, image_bytes(image::ImageFormat::Jpeg, 30), 6, "")],
            &["text", "image"],
            PipelineConfig::default(),
            None,
            &[],
        )
        .await;
        let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");

        let result = h
            .pipeline
            .process_document(&path, "paper", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!((result.figures, result.figures_skipped), (1, 0));
        assert_eq!(*h.asked_for_images.lock().unwrap(), [true]);
        assert_eq!(*h.asked_for_bytes.lock().unwrap(), [true]);
        assert_eq!(rows(&pool, "figures", "paper").await.len(), 1);
    })
    .await;
}

#[tokio::test]
async fn pictures_without_bytes_are_skipped_and_counted() {
    with_temp_db("figures_pdf_skips", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let jpeg = |shade| image_bytes(image::ImageFormat::Jpeg, shade);
        let pictures = vec![
            crop(0, Vec::new(), 6, ""),
            crop(1, jpeg(5), 6, "logo"),
            crop(2, jpeg(6), 6, "photograph"),
        ];
        let h = harness(pool.clone(), PDF_TEXT, pictures, &["text", "image"]).await;
        let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");

        let result = h
            .pipeline
            .process_document(&path, "paper", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!((result.figures, result.figures_skipped), (1, 2));
        let figures = rows(&pool, "figures", "paper").await;
        assert_eq!(figures.len(), 1, "{figures:?}");
        assert_eq!(figures[0]["_key"], "paper_fig_0");
        assert_eq!(figures[0]["class_name"], "photograph");
        assert_eq!(figures[0]["page_no"], 4, "the third picture's page");
    })
    .await;
}

#[tokio::test]
async fn reingesting_a_pdf_replaces_its_figures() {
    with_temp_db("figures_pdf_reingest", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let jpeg = |shade| image_bytes(image::ImageFormat::Jpeg, shade);
        let first = harness(
            pool.clone(),
            PDF_TEXT,
            vec![
                crop(0, jpeg(1), 6, ""),
                crop(1, jpeg(2), 6, ""),
                crop(2, jpeg(3), 6, ""),
            ],
            &["text", "image"],
        )
        .await;
        let path = write(first.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");
        let result = first
            .pipeline
            .process_document(&path, "paper", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!(rows(&pool, "figures", "paper").await.len(), 3);

        let second = harness(
            pool.clone(),
            PDF_TEXT,
            vec![crop(0, jpeg(1), 6, ""), crop(1, jpeg(2), 6, "")],
            &["text", "image"],
        )
        .await;
        let result = second
            .pipeline
            .process_document(&path, "paper", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!(result.figures, 2);
        let figures = rows(&pool, "figures", "paper").await;
        let keys: Vec<&Value> = figures.iter().map(|f| &f["_key"]).collect();
        assert_eq!(keys, ["paper_fig_0", "paper_fig_1"]);
        let vectors = rows(&pool, "figure_embeddings", "paper").await;
        assert_eq!(vectors.len(), 2, "{vectors:?}");
    })
    .await;
}

/// A PDF whose pictures are all skipped, and one with no text at all, both
/// store sensibly: passages as today, or figures alone.
#[tokio::test]
async fn a_pdf_with_no_kept_figures_stores_as_before_and_one_without_text_keeps_its_figures() {
    with_temp_db("figures_pdf_edges", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let jpeg = |shade| image_bytes(image::ImageFormat::Jpeg, shade);
        let h = harness(
            pool.clone(),
            PDF_TEXT,
            vec![crop(0, jpeg(1), 6, "logo")],
            &["text", "image"],
        )
        .await;
        let path = write(h.dir.path(), "all-skipped.pdf", b"%PDF-1.7 stand-in");
        let result = h
            .pipeline
            .process_document(&path, "all_skipped", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!((result.figures, result.figures_skipped), (0, 1));
        assert!(rows(&pool, "figures", "all_skipped").await.is_empty());
        assert_eq!(rows(&pool, "chunks", "all_skipped").await.len(), 2);

        let h = harness(
            pool.clone(),
            "",
            vec![crop(0, jpeg(1), -1, "")],
            &["text", "image"],
        )
        .await;
        let path = write(h.dir.path(), "scan.pdf", b"%PDF-1.7 stand-in");
        let result = h
            .pipeline
            .process_document(&path, "scan", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!((result.chunk_count, result.figures), (0, 1));
        let figures = rows(&pool, "figures", "scan").await;
        assert_eq!(figures.len(), 1);
        assert!(figures[0].get("chunk_key").is_none());
    })
    .await;
}

/// Three kept pictures, distinct bytes, on pages 2, 3 and 4.
fn three_crops() -> Vec<ImageRef> {
    let jpeg = |shade| image_bytes(image::ImageFormat::Jpeg, shade);
    vec![
        crop(0, jpeg(11), 6, ""),
        crop(1, jpeg(12), 6, ""),
        crop(2, jpeg(13), 6, ""),
    ]
}

/// The image requests the recording embedder saw.
fn image_requests(log: &Option<Requests>) -> usize {
    log.as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.get("images").is_some())
        .count()
}

/// The embedder refusing one picture costs that picture only: it is skipped
/// and counted, the others are stored, and so is the text (s16 final review).
#[tokio::test]
async fn a_picture_the_embedder_refuses_is_skipped_and_the_rest_are_stored() {
    with_temp_db("figures_pdf_refused", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let pictures = three_crops();
        let third = sha256(&pictures[2].image);
        let mut log = None;
        let h = harness_with(
            pool.clone(),
            PDF_TEXT,
            pictures,
            &["text", "image"],
            PipelineConfig::default(),
            Some(&mut log),
            &[(1, 400, "PE_INVALID_IMAGE")],
        )
        .await;
        let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");

        let result = h
            .pipeline
            .process_document(&path, "paper", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!((result.figures, result.figures_skipped), (2, 1));
        assert_eq!(image_requests(&log), 3, "every picture is tried");
        assert_eq!(rows(&pool, "chunks", "paper").await.len(), 2);
        let figures = rows(&pool, "figures", "paper").await;
        let keys: Vec<&Value> = figures.iter().map(|f| &f["_key"]).collect();
        assert_eq!(keys, ["paper_fig_0", "paper_fig_1"]);
        assert_eq!(figures[1]["page_no"], 4, "the third picture's page");
        assert_eq!(figures[1]["image_sha256"], third);
        assert_eq!(rows(&pool, "figure_embeddings", "paper").await.len(), 2);
    })
    .await;
}

/// An embedder that fails outright part way through is treated as a
/// text-only one from there: the text and the pictures already embedded are
/// stored, and every remaining picture is counted as skipped. With no text
/// to fall back on, the document fails with the embedder's error.
#[tokio::test]
async fn an_embedder_failing_mid_document_keeps_the_text_and_skips_the_rest() {
    with_temp_db(
        "figures_pdf_embed_fail",
        Fixtures::Empty,
        |pool| async move {
            create_profile_collections(&pool).await;
            let mut log = None;
            let h = harness_with(
                pool.clone(),
                PDF_TEXT,
                three_crops(),
                &["text", "image"],
                PipelineConfig::default(),
                Some(&mut log),
                &[(1, 500, "PE_INTERNAL")],
            )
            .await;
            let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");

            let result = h
                .pipeline
                .process_document(&path, "paper", &AtPlaceholder)
                .await;
            assert!(result.success, "{result:?}");
            assert_eq!((result.figures, result.figures_skipped), (1, 2));
            assert_eq!(image_requests(&log), 2, "nothing is sent after the failure");
            assert_eq!(rows(&pool, "chunks", "paper").await.len(), 2);
            assert_eq!(rows(&pool, "figures", "paper").await.len(), 1);

            let mut log = None;
            let h = harness_with(
                pool.clone(),
                "",
                three_crops(),
                &["text", "image"],
                PipelineConfig::default(),
                Some(&mut log),
                &[(0, 503, "PE_UNAVAILABLE")],
            )
            .await;
            let path = write(h.dir.path(), "scan.pdf", b"%PDF-1.7 stand-in");
            let result = h
                .pipeline
                .process_document(&path, "scan", &AtPlaceholder)
                .await;
            assert!(!result.success, "{result:?}");
            let error = result.error.unwrap();
            assert!(error.contains("503"), "{error}");
            assert!(
                crud::get_document(&pool, "documents", "scan")
                    .await
                    .unwrap_err()
                    .is_not_found()
            );
        },
    )
    .await;
}

/// A backend with no image modality stores a PDF's text and counts every
/// picture as skipped, where an image file would fail by name.
#[tokio::test]
async fn a_text_only_embedder_stores_a_pdf_text_and_skips_every_picture() {
    with_temp_db(
        "figures_pdf_text_only",
        Fixtures::Empty,
        |pool| async move {
            create_profile_collections(&pool).await;
            let h = harness(pool.clone(), PDF_TEXT, three_crops(), &["text"]).await;
            let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");

            let result = h
                .pipeline
                .process_document(&path, "paper", &AtPlaceholder)
                .await;
            assert!(result.success, "{result:?}");
            assert_eq!((result.figures, result.figures_skipped), (0, 3));
            assert_eq!(rows(&pool, "chunks", "paper").await.len(), 2);
            assert!(rows(&pool, "figures", "paper").await.is_empty());
        },
    )
    .await;
}

/// Wraps [`AtPlaceholder`] and records, each time a document reaches phase
/// two, how many extractions the extractor had answered by then.
struct CountingChunker {
    extractions: Arc<Mutex<Vec<bool>>>,
    seen: Mutex<Vec<usize>>,
}
impl ChunkingStrategy for CountingChunker {
    fn chunk(&self, text: &str) -> Vec<TextChunk> {
        let done = self.extractions.lock().unwrap().len();
        self.seen.lock().unwrap().push(done);
        AtPlaceholder.chunk(text)
    }
}

/// `process_batch` on a figure profile extracts in groups, so the crops held
/// before their pictures are embedded stay bounded however long the batch
/// is. Extracting every document first held every crop at once (PR 278
/// review).
#[tokio::test]
async fn a_figure_batch_holds_at_most_one_group_of_extractions() {
    with_temp_db("figures_pdf_batch", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(
            pool.clone(),
            PDF_TEXT,
            vec![crop(0, image_bytes(image::ImageFormat::Jpeg, 40), 6, "")],
            &["text", "image"],
        )
        .await;
        let group = hades_core::pipeline::FIGURE_BATCH_GROUP;
        let count = 2 * group + 1;
        let paths: Vec<_> = (0..count)
            .map(|i| write(h.dir.path(), &format!("paper{i}.pdf"), b"%PDF-1.7 stand-in"))
            .collect();
        // Each key ends like a version. The pipeline once stripped that and
        // would have stored every one of these as `ip` (s38).
        let ids: Vec<String> = (0..count).map(|i| format!("ipv{i}")).collect();
        let documents: Vec<(&Path, &str)> = paths
            .iter()
            .zip(&ids)
            .map(|(p, id)| (p.as_path(), id.as_str()))
            .collect();
        let chunker = CountingChunker {
            extractions: h.asked_for_images.clone(),
            seen: Mutex::new(Vec::new()),
        };

        let summary = h.pipeline.process_batch(&documents, &chunker).await;
        assert_eq!(
            (summary.total, summary.succeeded),
            (count, count),
            "{summary:?}"
        );
        assert!(
            summary.results.iter().all(|r| r.figures == 1),
            "{summary:?}"
        );
        // Document i reaches phase two with at most a group of extractions
        // done beyond the i already stored.
        let seen = chunker.seen.into_inner().unwrap();
        assert_eq!(seen.len(), count);
        for (i, done) in seen.iter().enumerate() {
            assert!(
                done - i <= group,
                "document {i} saw {done} extractions: {seen:?}"
            );
        }
        for id in &ids {
            assert_eq!(rows(&pool, "figures", id).await.len(), 1, "{id}");
        }
    })
    .await;
}

/// A request-wide refusal (here the task) refuses every picture alike, so
/// the first one stops the document's pictures, as an embedder failure
/// does, and the text is still stored (PR 278 review).
#[tokio::test]
async fn a_request_wide_refusal_stops_the_pictures_and_keeps_the_text() {
    with_temp_db(
        "figures_pdf_task_refused",
        Fixtures::Empty,
        |pool| async move {
            create_profile_collections(&pool).await;
            let mut log = None;
            let h = harness_with(
                pool.clone(),
                PDF_TEXT,
                three_crops(),
                &["text", "image"],
                PipelineConfig::default(),
                Some(&mut log),
                &[(0, 400, "PE_INVALID_TASK")],
            )
            .await;
            let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");

            let result = h
                .pipeline
                .process_document(&path, "paper", &AtPlaceholder)
                .await;
            assert!(result.success, "{result:?}");
            assert_eq!((result.figures, result.figures_skipped), (0, 3));
            assert_eq!(image_requests(&log), 1, "nothing is sent after the refusal");
            assert_eq!(rows(&pool, "chunks", "paper").await.len(), 2);
            assert!(rows(&pool, "figures", "paper").await.is_empty());
        },
    )
    .await;
}

// ── db.figure for a figure inside a PDF (s16) ───────────────────────────

/// A configuration whose extractor is the harness's mock.
fn config_for(pool: &ArangoPool, h: &Harness) -> HadesConfig {
    let mut config = HadesConfig::with_database(pool.database());
    config.extraction.service.socket = h.dir.path().join("extract.sock").display().to_string();
    config
}

/// `db.figure` through the service, with the extractor named by `config`.
async fn fetch_pdf(
    pool: &ArangoPool,
    config: &HadesConfig,
    policy: ConnectionPolicy,
    key: &str,
) -> DaemonResponse {
    handle_request(
        pool,
        config,
        policy,
        &serde_json::to_vec(&json!({"command":"db.figure","params":{"figure_key":key}})).unwrap(),
        std::time::Duration::from_secs(15),
    )
    .await
}

/// Ingest a stand-in PDF with one stored picture, and stamp the source
/// identity the CLI writes. Returns the harness and the file's bytes.
async fn pdf_with_figure(pool: &ArangoPool) -> (Harness, Vec<u8>) {
    let bytes = b"%PDF-1.7 stand-in for a paper".to_vec();
    let h = harness(
        pool.clone(),
        PDF_TEXT,
        vec![crop(0, image_bytes(image::ImageFormat::Jpeg, 30), 6, "")],
        &["text", "image"],
    )
    .await;
    let path = write(h.dir.path(), "paper.pdf", &bytes);
    let result = h
        .pipeline
        .process_document(&path, "paper", &AtPlaceholder)
        .await;
    assert!(result.success, "{result:?}");
    crud::update_document(
        pool,
        "documents",
        "paper",
        // The CLI stamps `content_hash` (over the raw bytes) beside these.
        &json!({
            "source_path": path.display().to_string(),
            "source_rel": "corpus/paper.pdf",
            "content_hash": sha256(&bytes),
        }),
    )
    .await
    .unwrap();
    (h, bytes)
}

fn rooted(h: &Harness) -> ConnectionPolicy {
    let mut policy = ConnectionPolicy::agent_only();
    policy.attach_roots = vec![h.dir.path().to_path_buf()];
    policy
}

#[tokio::test]
async fn a_pdf_figure_is_rendered_on_request() {
    with_temp_db("figures_pdf_fetch", Fixtures::Empty, |pool| async move {
        use base64::Engine as _;
        create_profile_collections(&pool).await;
        let (h, bytes) = pdf_with_figure(&pool).await;
        let config = config_for(&pool, &h);
        let absolute = h.dir.path().join("paper.pdf").display().to_string();

        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert!(resp.success, "{resp:?}");
        let data = resp.data.unwrap();
        assert_eq!(data["figure_key"], "paper_fig_0");
        assert_eq!(data["parent_key"], "paper");
        assert_eq!(data["kind"], "figure");
        assert_eq!(data["source_rel"], "corpus/paper.pdf");
        assert_eq!(data["mime_type"], "image/jpeg");
        assert!(
            !data.to_string().contains(&absolute),
            "absolute path leaked"
        );
        let jpeg = base64::engine::general_purpose::STANDARD
            .decode(data["data_base64"].as_str().unwrap())
            .unwrap();
        let decoded = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg).unwrap();
        // The mock renders 1500x1000, so the long side is scaled down.
        assert_eq!(decoded.width().max(decoded.height()), 1024);
        assert_eq!(data["width"], decoded.width());
        assert_eq!(data["height"], decoded.height());

        let renders = h.renders.lock().unwrap();
        assert_eq!(renders.len(), 1);
        assert_eq!(renders[0].expected_sha256, sha256(&bytes));
        assert_eq!(renders[0].page_no, 2);
        assert_eq!(renders[0].max_side, 1024);
        let bbox = renders[0].bbox.as_ref().unwrap();
        assert_eq!(
            (bbox.l, bbox.t, bbox.r, bbox.b, bbox.coord_origin.as_str()),
            (10.0, 20.0, 110.0, 220.0, "TOPLEFT")
        );
    })
    .await;
}

#[tokio::test]
async fn a_changed_pdf_figure_is_refused_as_changed() {
    with_temp_db("figures_pdf_changed", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = pdf_with_figure(&pool).await;
        *h.render_answer.lock().unwrap() = RenderAnswer::Status(tonic::Code::FailedPrecondition);
        let config = config_for(&pool, &h);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("changed: "), "{message}");

        // The file is gone: the extractor says NOT_FOUND.
        *h.render_answer.lock().unwrap() = RenderAnswer::Status(tonic::Code::NotFound);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert!(resp.error.unwrap().starts_with("missing: "));

        // A region the page cannot hold is unavailable, never a wrong picture.
        *h.render_answer.lock().unwrap() = RenderAnswer::Status(tonic::Code::InvalidArgument);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert!(resp.error.unwrap().starts_with("unavailable: "));
    })
    .await;
}

#[tokio::test]
async fn a_pdf_figure_without_a_content_hash_is_unavailable() {
    with_temp_db("figures_pdf_nohash", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = pdf_with_figure(&pool).await;
        // A document ingested before s16 carries no hash of its raw bytes.
        query::query(
            &pool,
            "REPLACE 'paper' WITH UNSET(DOCUMENT('documents/paper'), \
             '_id', '_key', '_rev', 'content_hash') IN documents",
            None,
            None,
            false,
            ExecutionTarget::Writer,
        )
        .await
        .unwrap();
        let doc = crud::get_document(&pool, "documents", "paper")
            .await
            .unwrap();
        assert!(doc.get("content_hash").is_none(), "{doc}");

        let config = config_for(&pool, &h);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("unavailable: "), "{message}");
        assert!(message.to_lowercase().contains("re-ingest"), "{message}");
        assert!(h.renders.lock().unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_pdf_figure_with_no_page_or_an_unknown_origin_is_unavailable() {
    with_temp_db("figures_pdf_nobox", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = pdf_with_figure(&pool).await;
        let config = config_for(&pool, &h);
        let patch = |fields: Value| {
            let pool = pool.clone();
            async move {
                // Replace the whole row so an absent field stays absent.
                let mut row = crud::get_document(&pool, "figures", "paper_fig_0")
                    .await
                    .unwrap();
                for (k, v) in fields.as_object().unwrap() {
                    if v.is_null() {
                        row.as_object_mut().unwrap().remove(k);
                    } else {
                        row[k] = v.clone();
                    }
                }
                for k in ["_id", "_rev"] {
                    row.as_object_mut().unwrap().remove(k);
                }
                query::query(
                    &pool,
                    "REPLACE @key WITH @row IN figures",
                    Some(&json!({"key": "paper_fig_0", "row": row})),
                    None,
                    false,
                    ExecutionTarget::Writer,
                )
                .await
                .unwrap();
            }
        };
        for (what, fields) in [
            ("no page", json!({"page_no": null})),
            ("page zero", json!({"page_no": 0})),
            ("no bbox", json!({"page_no": 2, "bbox": null})),
            (
                "unknown origin",
                json!({"page_no": 2, "bbox": {"l": 10.0, "t": 20.0, "r": 110.0, "b": 220.0, "coord_origin": "CENTER"}}),
            ),
            (
                "empty origin",
                json!({"page_no": 2, "bbox": {"l": 10.0, "t": 20.0, "r": 110.0, "b": 220.0, "coord_origin": ""}}),
            ),
        ] {
            patch(fields).await;
            let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
            assert_eq!(resp.error_code.as_deref(), Some("FIGURE_REFUSED"), "{what}: {resp:?}");
            let message = resp.error.unwrap();
            assert!(message.starts_with("unavailable: "), "{what}: {message}");
        }
        assert!(h.renders.lock().unwrap().is_empty(), "nothing was rendered");

        // BOTTOMLEFT is a known origin and is passed through as stored.
        patch(json!({"page_no": 2, "bbox": {"l": 10.0, "t": 220.0, "r": 110.0, "b": 20.0, "coord_origin": "BOTTOMLEFT"}})).await;
        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert!(resp.success, "{resp:?}");
        let renders = h.renders.lock().unwrap();
        assert_eq!(renders[0].bbox.as_ref().unwrap().coord_origin, "BOTTOMLEFT");
    })
    .await;
}

#[tokio::test]
async fn a_pdf_figure_outside_the_attach_roots_is_refused_before_any_render() {
    with_temp_db("figures_pdf_scope", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = pdf_with_figure(&pool).await;
        let config = config_for(&pool, &h);
        let resp = fetch_pdf(
            &pool,
            &config,
            ConnectionPolicy::agent_only(),
            "paper_fig_0",
        )
        .await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("outside_attach_root: "), "{message}");
        assert!(
            !message.contains(&h.dir.path().display().to_string()),
            "{message}"
        );
        assert!(h.renders.lock().unwrap().is_empty(), "no render was asked");
    })
    .await;
}

#[tokio::test]
async fn a_down_extractor_makes_a_pdf_figure_unavailable() {
    with_temp_db("figures_pdf_down", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = pdf_with_figure(&pool).await;
        let mut config = config_for(&pool, &h);
        config.extraction.service.socket = h
            .dir
            .path()
            .join("nobody-listens.sock")
            .display()
            .to_string();
        let started = std::time::Instant::now();
        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("unavailable: "), "{message}");
        assert!(
            !message.contains(&h.dir.path().display().to_string()),
            "{message}"
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(12));
        assert!(h.renders.lock().unwrap().is_empty());
    })
    .await;
}

/// A render that never comes back in time must answer `unavailable` inside the
/// request deadline, not hold a fetch slot until the outer timeout turns it
/// into INTERNAL, and must leave the slots free for the next fetch.
///
/// Two renders are left waiting on the extractor, as many as there are fetch
/// slots, and a `file` figure is fetched while both still wait: had a render
/// taken a slot for its wait, that fetch would queue behind them until they
/// timed out (PR 278 review).
#[tokio::test]
async fn a_stuck_render_is_unavailable_within_the_deadline() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let _serial = SLOTS.lock().await;
    with_temp_db("figures_pdf_stuck", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = pdf_with_figure(&pool).await;
        ingest(
            &pool,
            &h,
            "lake.png",
            "lake",
            &image_bytes(image::ImageFormat::Png, 10),
        )
        .await;
        *h.render_answer.lock().unwrap() = RenderAnswer::Sleep(std::time::Duration::from_secs(30));
        let config = config_for(&pool, &h);
        let finished = AtomicUsize::new(0);
        let stuck = || async {
            let resp = handle_request(
                &pool,
                &config,
                rooted(&h),
                &serde_json::to_vec(
                    &json!({"command":"db.figure","params":{"figure_key":"paper_fig_0"}}),
                )
                .unwrap(),
                std::time::Duration::from_secs(5),
            )
            .await;
            finished.fetch_add(1, Ordering::SeqCst);
            resp
        };
        let probe = async {
            let waiting = std::time::Instant::now();
            while h.renders.lock().unwrap().len() < 2 {
                assert!(
                    waiting.elapsed() < std::time::Duration::from_secs(4),
                    "both renders reach the extractor"
                );
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            let resp = fetch_pdf(&pool, &config, rooted(&h), "lake_fig_0").await;
            (resp, finished.load(Ordering::SeqCst))
        };
        let started = std::time::Instant::now();
        let (first, second, (probe, finished_before_probe)) = tokio::join!(stuck(), stuck(), probe);
        assert!(probe.success, "{probe:?}");
        assert_eq!(probe.data.unwrap()["kind"], "file");
        assert_eq!(
            finished_before_probe, 0,
            "the file figure was served while both renders still waited"
        );
        for resp in [first, second] {
            assert_eq!(
                resp.error_code.as_deref(),
                Some("FIGURE_REFUSED"),
                "{resp:?}"
            );
            let message = resp.error.unwrap();
            assert!(message.starts_with("unavailable: "), "{message}");
            assert!(message.contains("busy"), "{message}");
        }
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        // Three stuck calls in a row would hold both slots if they kept them.
        *h.render_answer.lock().unwrap() = RenderAnswer::Png(300, 200);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert!(resp.success, "{resp:?}");
    })
    .await;
}

/// The render comes back at once, but both decode slots are held by other
/// fetches. The wait for a slot shares the render's deadline, so the fetch is
/// refused as `unavailable` inside it and the outer timeout never answers
/// INTERNAL (PR 278 review).
#[tokio::test]
async fn a_pdf_figure_with_no_free_slot_is_unavailable_within_the_deadline() {
    let _serial = SLOTS.lock().await;
    with_temp_db("figures_pdf_slots", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = pdf_with_figure(&pool).await;
        *h.render_answer.lock().unwrap() = RenderAnswer::Png(300, 200);
        let config = config_for(&pool, &h);
        let held = hades_core::figures::hold_fetch_slots_for_test().await;
        let started = std::time::Instant::now();
        // 3 s of request, less the 2 s margin: about 1 s to render and wait.
        let resp = handle_request(
            &pool,
            &config,
            rooted(&h),
            &serde_json::to_vec(
                &json!({"command":"db.figure","params":{"figure_key":"paper_fig_0"}}),
            )
            .unwrap(),
            std::time::Duration::from_secs(3),
        )
        .await;
        let took = started.elapsed();
        assert_eq!(h.renders.lock().unwrap().len(), 1, "the render ran");
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("unavailable: "), "{message}");
        assert!(message.contains("busy"), "{message}");
        assert!(took < std::time::Duration::from_millis(2_500), "{took:?}");
        drop(held);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "paper_fig_0").await;
        assert!(resp.success, "slots are free again: {resp:?}");
    })
    .await;
}

/// s20: an omitted `hybrid` ranks passages with the hybrid rerank on this
/// (unmanaged) database, exactly as an explicit `true` does, and says so in
/// `hybrid_applied`. An explicit `false` still asks for plain vector order.
#[tokio::test]
async fn omitted_hybrid_ranks_like_explicit_hybrid() {
    let _serial = SEARCH.lock().await;
    with_temp_db(
        "figures_hybrid_default",
        Fixtures::Empty,
        |pool| async move {
            create_profile_collections(&pool).await;
            let h = harness(pool.clone(), "a lake at dawn", vec![], &["text", "image"]).await;

            let run = |params: Value| {
                let (pool, h) = (&pool, &h);
                async move {
                    let response = search(pool, h, params).await;
                    assert!(response.success, "{response:?}");
                    response.data.unwrap()
                }
            };

            // Nothing to rerank yet: hybrid was asked for but did not run, so
            // the response must not claim it did.
            let empty = run(json!({"text": "lake", "limit": 5, "figure_limit": 0})).await;
            assert_eq!(empty["results"], json!([]), "{empty}");
            assert_eq!(empty["hybrid_applied"], json!(false), "{empty}");

            ingest(
                &pool,
                &h,
                "lake.png",
                "lake",
                &image_bytes(image::ImageFormat::Png, 10),
            )
            .await;
            ingest(
                &pool,
                &h,
                "city.png",
                "city",
                &image_bytes(image::ImageFormat::Png, 90),
            )
            .await;

            let omitted = run(json!({"text": "lake", "limit": 5, "figure_limit": 0})).await;
            let hybrid =
                run(json!({"text": "lake", "limit": 5, "figure_limit": 0, "hybrid": true})).await;
            let plain =
                run(json!({"text": "lake", "limit": 5, "figure_limit": 0, "hybrid": false})).await;

            assert_eq!(omitted["hybrid_applied"], json!(true), "{omitted}");
            assert_eq!(hybrid["hybrid_applied"], json!(true), "{hybrid}");
            assert_eq!(plain["hybrid_applied"], json!(false), "{plain}");
            assert_eq!(omitted["results"], hybrid["results"]);

            // The scores themselves, so the test fails if the handler stops
            // calling the rerank even when every response still agrees. Every
            // passage reads "a lake at dawn", so "lake" is a full keyword hit.
            let hits = hybrid["results"].as_array().unwrap();
            assert!(!hits.is_empty(), "{hybrid}");
            for hit in hits {
                let vector = hit["vector_score"].as_f64().expect("vector_score");
                assert_eq!(hit["keyword_score"], json!(1.0), "{hit}");
                let blended = hit["score"].as_f64().unwrap();
                assert!((blended - (0.7 * vector + 0.3)).abs() < 1e-9, "{hit}");
            }
            for hit in plain["results"].as_array().unwrap() {
                assert!(hit.get("keyword_score").is_none(), "{hit}");
                assert!(hit.get("vector_score").is_none(), "{hit}");
            }

            // A query with no usable terms ("a" is under two characters) gets
            // no keyword scoring, so hybrid did not run.
            let termless = run(json!({"text": "a", "limit": 5, "figure_limit": 0})).await;
            assert!(
                !termless["results"].as_array().unwrap().is_empty(),
                "{termless}"
            );
            assert_eq!(termless["hybrid_applied"], json!(false), "{termless}");
        },
    )
    .await;
}

// ── db.figure for a picture with no page: DOCX, PPTX, HTML (s28) ─────────

/// A picture the way a DOCX reports it: no page, no region.
fn embedded(index: u32, bytes: Vec<u8>) -> ImageRef {
    ImageRef {
        index,
        page_no: 0,
        bbox: None,
        image: bytes,
        mime_type: "image/jpeg".into(),
        text_offset: -1,
        ..Default::default()
    }
}

/// The shades of the two pictures inside the stand-in DOCX, far enough
/// apart that a lossy JPEG still tells them apart.
const DOCX_SHADES: [u8; 2] = [30, 220];

/// Ingest a stand-in DOCX with two pictures and stamp its source identity.
/// Returns the harness and the file's path.
async fn docx_with_figures(pool: &ArangoPool) -> (Harness, std::path::PathBuf) {
    let bytes = b"PK stand-in for a report".to_vec();
    let h = harness(
        pool.clone(),
        PDF_TEXT,
        DOCX_SHADES
            .iter()
            .enumerate()
            .map(|(i, &shade)| embedded(i as u32, image_bytes(image::ImageFormat::Jpeg, shade)))
            .collect(),
        &["text", "image"],
    )
    .await;
    let path = write(h.dir.path(), "report.docx", &bytes);
    let result = h
        .pipeline
        .process_document(&path, "report", &AtPlaceholder)
        .await;
    assert!(result.success, "{result:?}");
    assert_eq!(result.figures, 2, "{result:?}");
    crud::update_document(
        pool,
        "documents",
        "report",
        &json!({
            "source_path": path.display().to_string(),
            "source_rel": "corpus/report.docx",
            "content_hash": sha256(&bytes),
        }),
    )
    .await
    .unwrap();
    (h, path)
}

/// The returned picture, decoded, and the shade of its first pixel.
fn returned_shade(data: &Value) -> (image::DynamicImage, u8) {
    use base64::Engine as _;
    let jpeg = base64::engine::general_purpose::STANDARD
        .decode(data["data_base64"].as_str().unwrap())
        .unwrap();
    let decoded = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg).unwrap();
    let shade = decoded.to_rgb8().get_pixel(0, 0)[0];
    (decoded, shade)
}

fn near(a: u8, b: u8) -> bool {
    a.abs_diff(b) <= 12
}

#[tokio::test]
async fn a_figure_without_a_page_opens_through_extract() {
    with_temp_db("figures_docx_fetch", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = docx_with_figures(&pool).await;
        let stored = crud::get_document(&pool, "figures", "report_fig_1")
            .await
            .unwrap();
        assert!(stored.get("page_no").is_none(), "{stored}");
        let config = config_for(&pool, &h);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "report_fig_1").await;
        assert!(resp.success, "{resp:?}");
        let data = resp.data.unwrap();
        assert_eq!(data["kind"], "figure");
        assert_eq!(data["source_rel"], "corpus/report.docx");
        assert_eq!(data["mime_type"], "image/jpeg");
        let (decoded, shade) = returned_shade(&data);
        assert_eq!((decoded.width(), decoded.height()), (64, 48));
        assert!(near(shade, DOCX_SHADES[1]), "shade {shade}");
        let extracts = h.extracts.lock().unwrap();
        let last = extracts.last().unwrap();
        assert!(last.extract_images && last.include_image_bytes, "{last:?}");
        assert_eq!(
            last.only_image_sha256,
            stored["image_sha256"].as_str().unwrap()
        );
        assert!(
            h.renders.lock().unwrap().is_empty(),
            "no region was rendered"
        );
    })
    .await;
}

#[tokio::test]
async fn an_extractor_that_ignores_the_filter_still_yields_the_right_picture() {
    with_temp_db(
        "figures_docx_nofilter",
        Fixtures::Empty,
        |pool| async move {
            create_profile_collections(&pool).await;
            let (h, _) = docx_with_figures(&pool).await;
            *h.honor_filter.lock().unwrap() = false;
            let config = config_for(&pool, &h);
            for (key, want) in [
                ("report_fig_0", DOCX_SHADES[0]),
                ("report_fig_1", DOCX_SHADES[1]),
            ] {
                let resp = fetch_pdf(&pool, &config, rooted(&h), key).await;
                assert!(resp.success, "{key}: {resp:?}");
                let (_, shade) = returned_shade(&resp.data.unwrap());
                assert!(near(shade, want), "{key}: shade {shade}, want {want}");
            }
        },
    )
    .await;
}

#[tokio::test]
async fn a_picture_the_source_no_longer_yields_is_changed() {
    with_temp_db("figures_docx_gone", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = docx_with_figures(&pool).await;
        // Same file hash, other pictures: a converter change, say. Both the
        // honouring and the ignoring extractor must refuse, never send another.
        *h.images.lock().unwrap() = vec![
            embedded(0, image_bytes(image::ImageFormat::Jpeg, 90)),
            embedded(1, image_bytes(image::ImageFormat::Jpeg, 91)),
        ];
        let config = config_for(&pool, &h);
        for honor in [true, false] {
            *h.honor_filter.lock().unwrap() = honor;
            let resp = fetch_pdf(&pool, &config, rooted(&h), "report_fig_1").await;
            assert_eq!(
                resp.error_code.as_deref(),
                Some("FIGURE_REFUSED"),
                "{resp:?}"
            );
            let message = resp.error.unwrap();
            assert!(message.starts_with("changed: "), "honor {honor}: {message}");
            // The file itself is unchanged, so the plain resync would skip it:
            // the detail names what does store the picture again (s28 review).
            assert!(!message.contains("the file changed"), "{message}");
            assert!(message.contains("force"), "{message}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_changed_source_file_is_changed() {
    with_temp_db("figures_docx_edited", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, path) = docx_with_figures(&pool).await;
        std::fs::write(&path, b"PK an edited report").unwrap();
        let before = h.extracts.lock().unwrap().len();
        let config = config_for(&pool, &h);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "report_fig_0").await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("changed: "), "{message}");
        assert_eq!(
            h.extracts.lock().unwrap().len(),
            before,
            "no extraction was asked"
        );
    })
    .await;
}

#[tokio::test]
async fn a_slow_extract_is_unavailable_within_the_wait() {
    let _serial = SLOTS.lock().await;
    with_temp_db("figures_docx_slow", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = docx_with_figures(&pool).await;
        *h.extract_delay.lock().unwrap() = Some(std::time::Duration::from_secs(30));
        let config = config_for(&pool, &h);
        let started = std::time::Instant::now();
        let resp = handle_request(
            &pool,
            &config,
            rooted(&h),
            &serde_json::to_vec(
                &json!({"command":"db.figure","params":{"figure_key":"report_fig_0"}}),
            )
            .unwrap(),
            std::time::Duration::from_secs(5),
        )
        .await;
        let elapsed = started.elapsed();
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("unavailable: "), "{message}");
        assert!(
            elapsed < std::time::Duration::from_secs(7),
            "took {elapsed:?}"
        );
    })
    .await;
}

// ── What the figures list and the ingest result say (s28) ──────────────

fn reasons(pairs: &[(&str, usize)]) -> std::collections::BTreeMap<String, usize> {
    pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

#[tokio::test]
async fn a_figure_without_a_content_hash_is_listed_as_not_openable() {
    let _serial = SEARCH.lock().await;
    with_temp_db(
        "figures_list_openable",
        Fixtures::Empty,
        |pool| async move {
            create_profile_collections(&pool).await;
            let (h, _) = docx_with_figures(&pool).await;
            let lake = image_bytes(image::ImageFormat::Png, 10);
            ingest(&pool, &h, "lake.png", "lake", &lake).await;
            // A document ingested before s16 carries no hash of its raw bytes.
            query::query(
                &pool,
                "REPLACE 'report' WITH UNSET(DOCUMENT('documents/report'), \
             '_id', '_key', '_rev', 'content_hash') IN documents",
                None,
                None,
                false,
                ExecutionTarget::Writer,
            )
            .await
            .unwrap();
            let response = search(
                &pool,
                &h,
                json!({"text": query_for(&lake), "limit": 5, "figure_limit": 5}),
            )
            .await;
            assert!(response.success, "{response:?}");
            let data = response.data.unwrap();
            let list = figures(&data);
            let by_key = |key: &str| {
                list.iter()
                    .find(|f| f["figure_key"] == key)
                    .unwrap_or_else(|| panic!("{key} listed: {list:?}"))
            };
            let file = by_key("lake_fig_0");
            assert_eq!(file["openable"], true, "{file}");
            assert_eq!(file["not_openable"], Value::Null, "{file}");
            let figure = by_key("report_fig_0");
            assert_eq!(figure["openable"], false, "{figure}");
            assert_eq!(figure["not_openable"], "no_content_hash", "{figure}");
        },
    )
    .await;
}

#[tokio::test]
async fn skipped_pictures_are_counted_by_reason() {
    with_temp_db("figures_skip_reasons", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let h = harness(
            pool.clone(),
            PDF_TEXT,
            vec![
                crop(0, image_bytes(image::ImageFormat::Jpeg, 40), 6, "logo"),
                crop(1, Vec::new(), 6, ""),
                crop(2, b"not a picture".to_vec(), 6, ""),
                crop(3, image_bytes(image::ImageFormat::Jpeg, 70), 6, ""),
            ],
            &["text", "image"],
        )
        .await;
        let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");
        let result = h
            .pipeline
            .process_document(&path, "paper", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        assert_eq!((result.figures, result.figures_skipped), (1, 3));
        assert_eq!(
            result.figures_skipped_reasons,
            reasons(&[
                ("logo_or_signature", 1),
                ("no_crop", 1),
                ("not_decodable", 1)
            ])
        );
    })
    .await;
}

#[tokio::test]
async fn a_text_only_embedder_is_not_asked_for_crops() {
    with_temp_db(
        "figures_text_only_crops",
        Fixtures::Empty,
        |pool| async move {
            create_profile_collections(&pool).await;
            let h = harness(pool.clone(), PDF_TEXT, three_crops(), &["text"]).await;
            let path = write(h.dir.path(), "paper.pdf", b"%PDF-1.7 stand-in");
            let result = h
                .pipeline
                .process_document(&path, "paper", &AtPlaceholder)
                .await;
            assert!(result.success, "{result:?}");
            assert_eq!(*h.asked_for_bytes.lock().unwrap(), [false]);
            assert_eq!((result.figures, result.figures_skipped), (0, 3));
            assert_eq!(
                result.figures_skipped_reasons,
                reasons(&[("no_image_modality", 3)])
            );
        },
    )
    .await;
}

/// A PPTX picture records its slide as a page and a box on the slide, but
/// only a PDF can be rendered by region, so it is found by its hash like any
/// other non-PDF picture (s28 VM check: RenderRegion answered "the file is
/// not a PDF").
#[tokio::test]
async fn a_slide_picture_with_a_page_and_box_opens_through_extract() {
    with_temp_db("figures_pptx_fetch", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let bytes = b"PK stand-in for a deck".to_vec();
        let h = harness(
            pool.clone(),
            PDF_TEXT,
            vec![crop(0, image_bytes(image::ImageFormat::Jpeg, 200), 6, "")],
            &["text", "image"],
        )
        .await;
        let path = write(h.dir.path(), "deck.pptx", &bytes);
        let result = h
            .pipeline
            .process_document(&path, "deck", &AtPlaceholder)
            .await;
        assert!(result.success, "{result:?}");
        crud::update_document(
            &pool,
            "documents",
            "deck",
            &json!({
                "source_path": path.display().to_string(),
                "source_rel": "corpus/deck.pptx",
                "content_hash": sha256(&bytes),
            }),
        )
        .await
        .unwrap();
        let stored = crud::get_document(&pool, "figures", "deck_fig_0")
            .await
            .unwrap();
        assert_eq!(stored["page_no"], 2, "{stored}");
        let config = config_for(&pool, &h);
        let resp = fetch_pdf(&pool, &config, rooted(&h), "deck_fig_0").await;
        assert!(resp.success, "{resp:?}");
        let (_, shade) = returned_shade(&resp.data.unwrap());
        assert!(near(shade, 200), "shade {shade}");
        assert!(
            h.renders.lock().unwrap().is_empty(),
            "no region was rendered"
        );
    })
    .await;
}

/// The source is hashed before the extractor is contacted, so an edited
/// file is `changed` even while the extractor is down (PR 283 review).
#[tokio::test]
async fn a_changed_docx_is_changed_with_the_extractor_down() {
    with_temp_db("figures_docx_down", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, path) = docx_with_figures(&pool).await;
        std::fs::write(&path, b"PK an edited report").unwrap();
        let mut config = config_for(&pool, &h);
        config.extraction.service.socket = h
            .dir
            .path()
            .join("nobody-listens.sock")
            .display()
            .to_string();
        let resp = fetch_pdf(&pool, &config, rooted(&h), "report_fig_0").await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("changed: "), "{message}");
    })
    .await;
}

/// Hashing a source takes one of the two fetch slots, so concurrent opens
/// of a large document cannot each stream it on a blocking thread of their
/// own. With both slots held the open is `unavailable` inside the request
/// deadline, and nothing is hashed or converted (PR 283 review).
#[tokio::test]
async fn a_source_hash_waits_for_a_fetch_slot() {
    let _serial = SLOTS.lock().await;
    with_temp_db("figures_docx_slots", Fixtures::Empty, |pool| async move {
        create_profile_collections(&pool).await;
        let (h, _) = docx_with_figures(&pool).await;
        let before = h.extracts.lock().unwrap().len();
        let config = config_for(&pool, &h);
        let held = hades_core::figures::hold_fetch_slots_for_test().await;
        let started = std::time::Instant::now();
        let resp = handle_request(
            &pool,
            &config,
            rooted(&h),
            &serde_json::to_vec(
                &json!({"command":"db.figure","params":{"figure_key":"report_fig_0"}}),
            )
            .unwrap(),
            std::time::Duration::from_secs(5),
        )
        .await;
        drop(held);
        assert_eq!(
            resp.error_code.as_deref(),
            Some("FIGURE_REFUSED"),
            "{resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(message.starts_with("unavailable: "), "{message}");
        assert!(started.elapsed() < std::time::Duration::from_secs(7));
        assert_eq!(
            h.extracts.lock().unwrap().len(),
            before,
            "nothing was converted"
        );
    })
    .await;
}

// ── The figures of the home map (g13 step 3) ──────────────────────────

use base64::Engine as _;
use hades_core::home::{
    self, HOME_SOURCE,
    choice::{Choice, Rule},
    files::{FileLimits, UserFiles},
    model::{ApplyParams, ChooseParams, PutParams, Unchoose},
    reading::{self, Reading},
};

const MTIME: &str = "2026-12-24T10:11:12.000000000Z";

fn map_key(n: u32) -> String {
    format!("{n:032x}")
}

/// One user's map, folder of copies and pipeline.
struct Home {
    pool: ArangoPool,
    h: Harness,
    files: UserFiles,
}

impl Home {
    async fn new(pool: ArangoPool) -> Self {
        let schema = include_str!("../../../config/schemas/home.yaml");
        let schema = hades_core::schema_apply::parse(schema).unwrap();
        hades_core::schema_apply::apply(&pool, &schema, Default::default())
            .await
            .unwrap();
        for name in [
            "documents",
            "chunks",
            "embeddings",
            "figures",
            "figure_embeddings",
        ] {
            // Some of them come with the schema.
            let _ = crud::create_collection(&pool, name, Some(2)).await;
        }
        let config = PipelineConfig {
            origin: Some(HOME_SOURCE),
            ..Default::default()
        };
        let modalities = &["text", "image"];
        let h = harness_with(
            pool.clone(),
            PDF_TEXT,
            vec![],
            modalities,
            config,
            None,
            &[],
        )
        .await;
        let users = h.dir.path().join("users");
        std::fs::create_dir(&users).unwrap();
        std::fs::set_permissions(&users, std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .unwrap();
        let limits = FileLimits {
            max_file: 1 << 20,
            max_user: 8 << 20,
            reserve: 0,
        };
        let files = UserFiles::for_database(&users, pool.database(), limits).unwrap();
        let home = Self { pool, h, files };
        home.map(vec![
            json!({"op": "add", "key": map_key(1), "parent": "root", "name": "Work",
            "node": {"kind": "folder", "dev": "1", "ino": "1", "repo": false}}),
        ])
        .await;
        let choice = Choice {
            node: map_key(1),
            rule: Rule::Include,
            patterns: vec![],
        };
        let params = ChooseParams {
            set: vec![choice],
            ..Default::default()
        };
        home::choose(&home.pool, params).await.unwrap();
        home
    }

    async fn map(&self, ops: Vec<Value>) {
        let revision = home::revision(&self.pool).await.unwrap();
        let mut params: ApplyParams =
            serde_json::from_value(json!({"revision": revision, "ops": ops})).unwrap();
        params.files = Some(self.files.clone());
        let reply = home::apply(&self.pool, params).await.unwrap();
        assert_eq!(reply["unchanged"], 0, "{reply}");
    }

    async fn put(&self, n: u32, bytes: &[u8]) {
        let params = PutParams {
            key: map_key(n),
            sha256: sha256(bytes),
            size: bytes.len() as u64,
            mtime: MTIME.into(),
            offset: None,
            data: Some(base64::engine::general_purpose::STANDARD.encode(bytes)),
            files: Some(self.files.clone()),
        };
        home::put(&self.pool, params).await.unwrap();
    }

    fn node(n: u32, bytes: &[u8]) -> Value {
        json!({"kind": "file", "dev": "1", "ino": n.to_string(), "size": bytes.len(),
            "mtime": MTIME, "link": false})
    }

    /// Map, send and read one file, whose source yields these pictures.
    async fn read(&self, n: u32, name: &str, bytes: &[u8], images: Vec<ImageRef>) {
        let key = map_key(n);
        self.map(vec![
            json!({"op": "add", "key": key, "parent": map_key(1), "name": name,
            "node": Self::node(n, bytes)}),
        ])
        .await;
        self.put(n, bytes).await;
        *self.h.images.lock().unwrap() = images;
        let reading = Reading {
            file: key.clone(),
            to: reading::document_id(&key),
            hash: sha256(bytes),
            root: None,
            job: "j".into(),
        };
        let one = std::slice::from_ref(&reading);
        assert!(reading::intend(&self.pool, one).await.unwrap().is_empty());
        let path = write(self.h.dir.path(), name, bytes);
        self.h
            .pipeline
            .process_keyed(&path, &key, &OneChunk)
            .await
            .unwrap();
        std::fs::remove_file(path).unwrap();
        let stamp = json!({"content_hash": sha256(bytes)});
        crud::update_document(&self.pool, "documents", &key, &stamp)
            .await
            .unwrap();
        reading::record(&self.pool, reading).await.unwrap();
    }

    async fn figure(&self, key: &str) -> DaemonResponse {
        let mut policy = ConnectionPolicy::agent_only();
        policy.user_files = Some(self.files.clone());
        fetch_pdf(&self.pool, &config_for(&self.pool, &self.h), policy, key).await
    }

    /// The key of the one figure of a document.
    async fn figure_of(&self, n: u32) -> String {
        let rows = rows(&self.pool, "figures", &map_key(n)).await;
        assert_eq!(rows.len(), 1, "{rows:?}");
        rows[0]["_key"].as_str().unwrap().into()
    }

    /// What lies in the user's folder beside the copies.
    fn beside(&self) -> Vec<String> {
        let user = self.files.home().parent().unwrap().to_owned();
        let names = std::fs::read_dir(user).unwrap();
        names
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.starts_with("figure-"))
            .collect()
    }
}

#[tokio::test]
async fn a_renamed_folder_keeps_the_figure() {
    with_temp_db("figures_home", Fixtures::Empty, |pool| async move {
        let home = Home::new(pool).await;
        let png = image_bytes(image::ImageFormat::Png, 120);
        let jpeg = |shade| image_bytes(image::ImageFormat::Jpeg, shade);
        home.read(10, "photo.png", &png, vec![]).await;
        home.read(
            11,
            "paper.pdf",
            b"%PDF-1.7 one",
            vec![crop(0, jpeg(30), -1, "")],
        )
        .await;
        home.read(12, "report.docx", b"PK two", vec![embedded(0, jpeg(220))])
            .await;
        let mut pictures = Vec::new();
        for (folder, new) in [("Work", None), ("Archive", Some("Archive"))] {
            if let Some(name) = new {
                home.map(vec![
                    json!({"op": "move", "key": map_key(1), "parent": "root",
                    "name": name}),
                ])
                .await;
            }
            for (n, name) in [(10, "photo.png"), (11, "paper.pdf"), (12, "report.docx")] {
                let got = home.figure(&home.figure_of(n).await).await;
                assert!(got.success, "{got:?}");
                let data = got.data.unwrap();
                assert_eq!(data["source_rel"], format!("{folder}/{name}"));
                pictures.push(data["data_base64"].clone());
            }
        }
        assert_eq!(pictures[..3], pictures[3..]);
        // The extractor tells a file's kind by its extension.
        let asked = home.h.extracts.lock().unwrap().last().unwrap().clone();
        assert!(asked.file_path.ends_with(".docx"), "{}", asked.file_path);
        assert!(home.beside().is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_renamed_folder_keeps_the_search_hit() {
    with_temp_db("figures_home_hit", Fixtures::Empty, |pool| async move {
        let home = Home::new(pool.clone()).await;
        let png = image_bytes(image::ImageFormat::Png, 120);
        home.read(10, "photo.png", &png, vec![]).await;
        home.read(11, "notes.md", b"Some notes.", vec![]).await;
        // One that no home map leads to, with no new field.
        ingest(&pool, &home.h, "other.md", "other", b"Another text.").await;
        let query = json!({"text": query_for(&png), "limit": 10});
        let mut answers = Vec::new();
        for folder in ["Work", "Archive"] {
            if folder == "Archive" {
                home.map(vec![
                    json!({"op": "move", "key": map_key(1), "parent": "root",
                    "name": folder}),
                ])
                .await;
            }
            let got = search(&pool, &home.h, query.clone()).await;
            assert!(got.success, "{got:?}");
            let data = got.data.unwrap();
            assert_eq!(data["places_state"], "ok", "{data}");
            let mut keys = Vec::new();
            for list in ["results", "figures"] {
                for hit in data[list].as_array().unwrap() {
                    let parent = hit["parent_key"].as_str().unwrap();
                    keys.push(format!("{list} {parent}"));
                    if parent == "other" {
                        assert!(hit.get("home_file").is_none(), "{hit}");
                        continue;
                    }
                    let name = if parent == map_key(10) {
                        "photo.png"
                    } else {
                        "notes.md"
                    };
                    assert_eq!(hit["home_file"], parent, "{hit}");
                    assert_eq!(hit["source_rel"], format!("{folder}/{name}"), "{hit}");
                }
            }
            assert!(
                keys.contains(&format!("figures {}", map_key(10))),
                "{keys:?}"
            );
            assert!(
                keys.contains(&format!("results {}", map_key(11))),
                "{keys:?}"
            );
            answers.push(keys);
        }
        assert_eq!(answers[0], answers[1]);
    })
    .await;
}

#[tokio::test]
async fn each_missing_or_new_copy_says_why() {
    with_temp_db("figures_home_missing", Fixtures::Empty, |pool| async move {
        let home = Home::new(pool.clone()).await;
        let png = image_bytes(image::ImageFormat::Png, 120);
        home.read(10, "photo.png", &png, vec![]).await;
        let figure = home.figure_of(10).await;
        let place = format!("figure '{figure}' (source_rel 'Work/photo.png'): ");
        let refused = async |reason: &str, detail: &str| {
            let got = home.figure(&figure).await;
            assert!(!got.success, "{got:?}");
            let text = got.error.unwrap();
            assert!(text.contains(&format!("{place}{detail}")), "{text}");
            assert!(text.contains(reason), "{text}");
            assert!(
                !text.contains(home.h.dir.path().to_str().unwrap()),
                "{text}"
            );
            assert!(home.beside().is_empty());
        };

        // Another size: the map tells an edit by size and time, and two shades of the
        // test picture have the same number of bytes.
        let new = [png.as_slice(), b"edited"].concat();
        home.map(vec![
            json!({"op": "change", "key": map_key(10), "node": Home::node(10, &new)}),
        ])
        .await;
        home.put(10, &new).await;
        refused(
            "changed",
            "the file changed since it was read, and the next home_ingest reads it again",
        )
        .await;

        std::fs::remove_file(home.files.home().join(map_key(10))).unwrap();
        refused(
            "missing",
            "the backend holds no copy, though the file is chosen. An upload brings one, for a copy \
         that was lost only after the next start of the daemon",
        )
        .await;
        let params = ChooseParams {
            remove: vec![Unchoose {
                node: map_key(1),
                rule: None,
            }],
            ..Default::default()
        };
        home::choose(&pool, params).await.unwrap();
        refused(
            "missing",
            "the backend holds no copy, because no choice covers its file",
        )
        .await;
        home.map(vec![json!({"op": "gone", "key": map_key(10)})])
            .await;
        refused(
            "missing",
            "the backend holds no copy, because its file is gone from the home folder",
        )
        .await;

        // An endpoint without the folder opens nothing, whatever it may read else.
        let mut policy = ConnectionPolicy::agent_only();
        policy.attach_roots = vec![home.h.dir.path().to_path_buf()];
        let got = fetch_pdf(&pool, &config_for(&pool, &home.h), policy, &figure).await;
        assert!(got.error.unwrap().contains("unavailable"));
    })
    .await;
}

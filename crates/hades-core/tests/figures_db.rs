//! s15/g6 contract: a whole image file is stored as a document with exactly one
//! figure and its own image vector, on a disposable database with private
//! extraction and embedding peers.
use hades_core::chunking::{ChunkingStrategy, TextChunk};
use hades_core::db::collections::CollectionProfile;
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoPool, crud};
use hades_core::persephone::{embedding::EmbeddingClient, extraction::ExtractionClient};
use hades_core::pipeline::{Pipeline, PipelineConfig};
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_proto::extraction::extraction_service_server::{
    ExtractionService, ExtractionServiceServer,
};
use hades_proto::extraction::{
    CapabilitiesRequest, ExtractRequest, ExtractResponse, ExtractorInfo, ImageRef,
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
    images: Vec<ImageRef>,
    asked_for_images: Arc<Mutex<Vec<bool>>>,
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
        Ok(Response::new(ExtractResponse {
            full_text: self.text.into(),
            images: self.images.clone(),
            metadata: [("extractor".into(), "docling".into())].into(),
            ..Default::default()
        }))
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
    dir: tempfile::TempDir,
    _peers: Peers,
}

async fn harness(
    pool: ArangoPool,
    text: &'static str,
    images: Vec<ImageRef>,
    modalities: &[&str],
) -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let extract_path = dir.path().join("extract.sock");
    let embed_path = dir.path().join("embed.sock");
    let listener = tokio::net::UnixListener::bind(&extract_path).unwrap();
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        Some((next, listener))
    });
    let asked_for_images = Arc::new(Mutex::new(Vec::new()));
    let extractor = Extractor {
        text,
        images,
        asked_for_images: asked_for_images.clone(),
    };
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ExtractionServiceServer::new(extractor))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let embedder =
        embedding_mock::start_embedder_with_modalities(&embed_path, 100, modalities).await;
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
            ..PipelineConfig::default()
        },
    );
    Harness {
        pipeline,
        asked_for_images,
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
        // Pictures were not requested for a text file.
        assert_eq!(*h.asked_for_images.lock().unwrap(), [false]);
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

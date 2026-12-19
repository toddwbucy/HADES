//! Pipeline orchestrator — the core extract → chunk → embed → store flow.

use std::path::Path;
use std::time::Instant;

use serde_json::{Value, json};
use tracing::{debug, error, info, instrument};

use crate::chunking::windows::WindowPlan;
use crate::chunking::{ChunkingStrategy, TextChunk};
use crate::db::ArangoPool;
use crate::db::collections::CollectionProfile;
use crate::db::keys;
use crate::db::{ArangoError, transaction};
use crate::figures::{self, FigureError};
use crate::ingest_routing::is_image_file;
use crate::persephone::embedding::{EmbedResult, EmbeddingClient, EmbeddingError};
use crate::persephone::extraction::{
    ExtractOptions, ExtractResult, ExtractionClient, ExtractionError,
};

/// Pipeline configuration.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub late_chunking: bool,
    pub prechunk: crate::chunking::prechunk::PrechunkConfig,
    /// Collection profile to store results in.
    pub profile: &'static CollectionProfile,
    /// Embedding task parameter (e.g. "retrieval.passage").
    pub embed_task: String,
    /// Embedding batch size (None = server default).
    pub embed_batch_size: Option<u32>,
    /// Extraction options.
    pub extract_options: ExtractOptions,
    /// Whether to overwrite existing documents.
    pub overwrite: bool,
    /// Explicit operator election to replace historical fallback extraction.
    pub reextract_fallback: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            prechunk: Default::default(),
            late_chunking: false,
            profile: CollectionProfile::default_profile(),
            embed_task: "retrieval.passage".to_string(),
            embed_batch_size: None,
            extract_options: ExtractOptions::all(),
            overwrite: true,
            reextract_fallback: false,
        }
    }
}

/// Error type for pipeline operations.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("extraction failed: {0}")]
    Extraction(#[from] ExtractionError),

    #[error("embedding failed: {0}")]
    Embedding(#[from] EmbeddingError),

    #[error("database error: {0}")]
    Database(#[from] crate::db::ArangoError),

    #[error("chunking produced no content")]
    EmptyChunks,

    /// An image file could not be read. Names the file, because the failure
    /// is about this file and not the services (s15/g6).
    #[error("cannot read image {file}: {source}")]
    ImageRead {
        file: String,
        #[source]
        source: std::io::Error,
    },

    /// An image file could not be turned into a figure, typically because it
    /// does not decode. Names the file (s15/g6).
    #[error("image {file}: {source}")]
    Figure {
        file: String,
        #[source]
        source: FigureError,
    },

    #[error("pipeline error: {0}")]
    Other(String),
}

/// Result of processing a single document.
#[derive(Debug)]
pub struct DocumentResult {
    /// Document key (normalized from source identifier).
    pub doc_key: String,
    /// Whether processing succeeded.
    pub success: bool,
    /// Number of chunks produced.
    pub chunk_count: usize,
    /// Figures stored with the document: the picture of an image file, or the
    /// kept pictures inside a PDF.
    pub figures: usize,
    /// Pictures inside the document that were not stored: a logo or signature,
    /// no crop bytes, one that would not decode, or one past the cap.
    pub figures_skipped: usize,
    /// Wall-clock time for this document.
    pub duration_ms: u64,
    /// Error message if processing failed.
    pub error: Option<String>,
}

/// Summary of a batch pipeline run.
#[derive(Debug)]
pub struct PipelineSummary {
    /// Per-document results.
    pub results: Vec<DocumentResult>,
    /// Total documents processed.
    pub total: usize,
    /// Successful documents.
    pub succeeded: usize,
    /// Failed documents.
    pub failed: usize,
    /// Total wall-clock time in milliseconds.
    pub total_duration_ms: u64,
}

impl PipelineSummary {
    /// Build a summary from a list of document results.
    pub fn from_results(results: Vec<DocumentResult>, total_duration_ms: u64) -> Self {
        let total = results.len();
        let succeeded = results.iter().filter(|r| r.success).count();
        Self {
            total,
            succeeded,
            failed: total - succeeded,
            results,
            total_duration_ms,
        }
    }
}

/// The document processing pipeline.
///
/// Orchestrates extraction, chunking, embedding, and storage for
/// documents flowing through the HADES knowledge graph system.
pub struct Pipeline {
    extractor: ExtractionClient,
    embedder: EmbeddingClient,
    db: ArangoPool,
    config: PipelineConfig,
}

impl Pipeline {
    /// Create a new pipeline with the given service clients and config.
    pub fn new(
        extractor: ExtractionClient,
        embedder: EmbeddingClient,
        db: ArangoPool,
        config: PipelineConfig,
    ) -> Self {
        Self {
            extractor,
            embedder,
            db,
            config,
        }
    }

    /// Process a single document through the full pipeline.
    ///
    /// Extracts content, chunks text, embeds chunks, and stores everything
    /// in the configured ArangoDB collections.
    #[instrument(skip(self, chunker), fields(doc_id))]
    pub async fn process_document(
        &self,
        file_path: &Path,
        doc_id: &str,
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> DocumentResult {
        let start = Instant::now();
        let doc_key = keys::normalize_document_key(doc_id);

        match self.process_inner(file_path, &doc_key, chunker).await {
            Ok(stored) => {
                let duration = start.elapsed().as_millis() as u64;
                info!(
                    doc_key,
                    chunk_count = stored.chunk_count,
                    figures = stored.figures,
                    figures_skipped = stored.figures_skipped,
                    duration_ms = duration,
                    "document processed"
                );
                DocumentResult {
                    doc_key,
                    success: true,
                    chunk_count: stored.chunk_count,
                    figures: stored.figures,
                    figures_skipped: stored.figures_skipped,
                    duration_ms: duration,
                    error: None,
                }
            }
            Err(e) => {
                let duration = start.elapsed().as_millis() as u64;
                error!(doc_key, error = %e, "document processing failed");
                DocumentResult {
                    doc_key,
                    success: false,
                    chunk_count: 0,
                    figures: 0,
                    figures_skipped: 0,
                    duration_ms: duration,
                    error: Some(e.to_string()),
                }
            }
        }
    }

    /// Process a batch of documents with two-phase GPU optimization.
    ///
    /// **Phase 1** — Extract all documents (VLM stays loaded on GPU).
    /// **Phase 2** — Chunk and embed all extracted content (embedder loaded).
    ///
    /// Per-document errors are isolated: one failure does not abort the batch.
    #[instrument(skip(self, chunker, documents), fields(batch_size = documents.len()))]
    pub async fn process_batch(
        &self,
        documents: &[(&Path, &str)],
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> PipelineSummary {
        let batch_start = Instant::now();
        let mut results = Vec::with_capacity(documents.len());

        if let Err(error) =
            crate::embedding_profile::admission::require_legacy(&self.db, "document ingestion")
                .await
        {
            return PipelineSummary::from_results(
                documents
                    .iter()
                    .map(|(_, id)| DocumentResult {
                        doc_key: keys::normalize_document_key(id),
                        success: false,
                        chunk_count: 0,
                        figures: 0,
                        figures_skipped: 0,
                        duration_ms: 0,
                        error: Some(error.to_string()),
                    })
                    .collect(),
                batch_start.elapsed().as_millis() as u64,
            );
        }

        // -- Phase 1: Extract all documents --------------------------------
        info!(count = documents.len(), "phase 1: extracting documents");
        // (doc_key, extract_result, extraction_duration_ms)
        let mut extractions: Vec<Option<(String, ExtractResult, u64)>> =
            Vec::with_capacity(documents.len());

        for &(path, doc_id) in documents {
            let doc_key = keys::normalize_document_key(doc_id);
            let extract_start = Instant::now();
            // An image file is stored with its figure (s15/g6), which phase 2
            // does not know how to do, so it runs its whole path here rather
            // than failing as "no content" or losing its picture.
            if self.stores_figures_for(path) {
                let outcome = self.process_image(path, &doc_key, chunker).await;
                let duration = extract_start.elapsed().as_millis() as u64;
                results.push(match outcome {
                    Ok(stored) => DocumentResult {
                        doc_key,
                        success: true,
                        chunk_count: stored.chunk_count,
                        figures: stored.figures,
                        figures_skipped: stored.figures_skipped,
                        duration_ms: duration,
                        error: None,
                    },
                    Err(e) => {
                        error!(doc_key, error = %e, "image ingest failed");
                        DocumentResult {
                            doc_key,
                            success: false,
                            chunk_count: 0,
                            figures: 0,
                            figures_skipped: 0,
                            duration_ms: duration,
                            error: Some(e.to_string()),
                        }
                    }
                });
                extractions.push(None);
                continue;
            }
            match self
                .extractor
                .extract_file(path, self.document_options())
                .await
            {
                Ok(result) => {
                    let extraction_ms = extract_start.elapsed().as_millis() as u64;
                    debug!(
                        doc_key,
                        text_len = result.full_text.len(),
                        extraction_ms,
                        "extracted"
                    );
                    extractions.push(Some((doc_key, result, extraction_ms)));
                }
                Err(e) => {
                    let extraction_ms = extract_start.elapsed().as_millis() as u64;
                    error!(doc_key, error = %e, "extraction failed");
                    results.push(DocumentResult {
                        doc_key,
                        success: false,
                        chunk_count: 0,
                        figures: 0,
                        figures_skipped: 0,
                        duration_ms: extraction_ms,
                        error: Some(format!("extraction: {e}")),
                    });
                    extractions.push(None);
                }
            }
        }

        // -- Phase 2: Chunk + Embed + Store --------------------------------
        info!("phase 2: chunking, embedding, and storing");
        for extraction in extractions {
            let Some((doc_key, extract_result, extraction_ms)) = extraction else {
                continue; // already recorded as failed
            };

            let phase2_start = Instant::now();
            match self
                .chunk_embed_store(&doc_key, &extract_result, chunker)
                .await
            {
                Ok(stored) => {
                    let duration = extraction_ms + phase2_start.elapsed().as_millis() as u64;
                    info!(
                        doc_key,
                        chunk_count = stored.chunk_count,
                        figures = stored.figures,
                        duration_ms = duration,
                        "stored"
                    );
                    results.push(DocumentResult {
                        doc_key,
                        success: true,
                        chunk_count: stored.chunk_count,
                        figures: stored.figures,
                        figures_skipped: stored.figures_skipped,
                        duration_ms: duration,
                        error: None,
                    });
                }
                Err(e) => {
                    let duration = extraction_ms + phase2_start.elapsed().as_millis() as u64;
                    error!(doc_key, error = %e, "chunk/embed/store failed");
                    results.push(DocumentResult {
                        doc_key,
                        success: false,
                        chunk_count: 0,
                        figures: 0,
                        figures_skipped: 0,
                        duration_ms: duration,
                        error: Some(e.to_string()),
                    });
                }
            }
        }

        let total_duration = batch_start.elapsed().as_millis() as u64;
        let summary = PipelineSummary::from_results(results, total_duration);
        info!(
            total = summary.total,
            succeeded = summary.succeeded,
            failed = summary.failed,
            duration_ms = summary.total_duration_ms,
            "batch complete"
        );
        summary
    }

    // -----------------------------------------------------------------------
    // Internal pipeline steps
    // -----------------------------------------------------------------------

    /// Full single-document pipeline: extract → chunk → embed → store.
    async fn process_inner(
        &self,
        file_path: &Path,
        doc_key: &str,
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> Result<Stored, PipelineError> {
        crate::embedding_profile::admission::require_legacy(&self.db, "document ingestion").await?;
        if self.stores_figures_for(file_path) {
            return self.process_image(file_path, doc_key, chunker).await;
        }
        // 1. Extract
        let extract_result = self
            .extractor
            .extract_file(file_path, self.document_options())
            .await?;

        // 2-4. Chunk, embed, store
        self.chunk_embed_store(doc_key, &extract_result, chunker)
            .await
    }

    /// Whether `path` is an image file this pipeline stores as a figure: the
    /// extension says image and the profile names somewhere to put figures.
    /// A profile without figure collections keeps the plain document path.
    fn stores_figures_for(&self, path: &Path) -> bool {
        let profile = self.config.profile;
        is_image_file(path) && profile.figures.is_some() && profile.figure_embeddings.is_some()
    }

    /// An image file: one document, passages only if OCR found text, and
    /// exactly one figure of kind `file` with its own image vector (s15/g6,
    /// design section 5).
    ///
    /// The file is decoded before anything else, so an undecodable image fails
    /// by name without spending extraction or embedding on it. "No content"
    /// from the extractor is not a failure here: a photo with no text is still
    /// a picture worth finding.
    async fn process_image(
        &self,
        file_path: &Path,
        doc_key: &str,
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> Result<Stored, PipelineError> {
        let file = file_path.display().to_string();
        let bytes =
            tokio::fs::read(file_path)
                .await
                .map_err(|source| PipelineError::ImageRead {
                    file: file.clone(),
                    source,
                })?;
        let prepared = figures::prepare_image(&bytes)
            .map_err(|source| PipelineError::Figure { file, source })?;
        drop(bytes);

        // Pictures are asked for whatever the configured options say: the
        // class and OCR fields of the figure come from them.
        let options = ExtractOptions {
            extract_images: true,
            ..self.config.extract_options.clone()
        };
        let extract_result = match self.extractor.extract_file(file_path, options).await {
            Ok(result) => result,
            Err(ExtractionError::NoContent) => ExtractResult {
                reading_document_json: String::new(),
                full_text: String::new(),
                tables: Vec::new(),
                equations: Vec::new(),
                images: Vec::new(),
                metadata: Default::default(),
                source_type: hades_proto::extraction::SourceType::Unknown,
            },
            Err(e) => return Err(e.into()),
        };

        // The picture first: a text-only backend refuses it by name before any
        // text is embedded, and nothing is stored for a figure with no vector.
        // A picture is a passage whatever `--task` picked for the text: the
        // spec embeds images with the profile's passage task (Jina's
        // `retrieval` adapter), and `db_query` searches figures with the
        // matching query task. `code` would put it in another adapter's space.
        let image_embed = self
            .embedder
            .embed_images(
                std::slice::from_ref(&prepared.embed_png),
                self.config.profile.passage_task,
            )
            .await?;
        let [vector] = image_embed.embeddings.as_slice() else {
            return Err(PipelineError::Other(format!(
                "image embedding count mismatch: expected 1, got {}",
                image_embed.embeddings.len()
            )));
        };

        let text = if extract_result.full_text.trim().is_empty() {
            None
        } else {
            self.embed_text(&extract_result, chunker).await?
        };

        // Class and OCR fields only when docling saw exactly one picture: with
        // several, nothing says which one is the file, and an image file yields
        // one figure, never one per picture inside it (design section 5).
        let picture = match extract_result.images.as_slice() {
            [only] => Some(only),
            _ => None,
        };
        let rows = figures::file_figure_rows(
            self.config.profile,
            doc_key,
            &prepared,
            picture,
            vector,
            &image_embed.model,
            image_embed.dimension,
        );
        let (model, dimension) = match &text {
            Some(t) => (t.embed_result.model.as_str(), t.embed_result.dimension),
            None => (image_embed.model.as_str(), image_embed.dimension),
        };
        self.store(
            doc_key,
            &extract_result,
            text.as_ref(),
            vec![rows],
            model,
            dimension,
        )
        .await?;
        Ok(Stored {
            chunk_count: text.map_or(0, |t| t.chunks.len()),
            figures: 1,
            figures_skipped: 0,
        })
    }

    /// Extraction options for a document, see [`options_for`].
    fn document_options(&self) -> ExtractOptions {
        options_for(self.config.extract_options.clone(), self.config.profile)
    }

    /// Chunk extracted text, embed chunks and the pictures inside it, store in
    /// ArangoDB.
    ///
    /// A document with no text but at least one kept picture is stored with
    /// its figures alone, the way an image file with no OCR text is. A
    /// document with neither is still `EmptyChunks`.
    async fn chunk_embed_store(
        &self,
        doc_key: &str,
        extract_result: &ExtractResult,
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> Result<Stored, PipelineError> {
        let text = self.embed_text(extract_result, chunker).await?;
        let chunks: &[TextChunk] = text.as_ref().map_or(&[], |t| &t.chunks);
        let mut pictures = self.embed_figures(doc_key, extract_result, chunks).await?;

        let (model, dimension) = match (&text, &pictures.embedded_with) {
            (Some(t), _) => (t.embed_result.model.clone(), t.embed_result.dimension),
            (None, Some((model, dimension))) => (model.clone(), *dimension),
            // Nothing to store. Say why when the embedder is the reason,
            // since "no content" would send someone looking at the file.
            (None, None) => {
                return Err(match pictures.failure.take() {
                    Some(e) => e.into(),
                    None => PipelineError::EmptyChunks,
                });
            }
        };
        let stored = Stored {
            chunk_count: chunks.len(),
            figures: pictures.rows.len(),
            figures_skipped: pictures.skipped,
        };

        // 4. Store
        self.store(
            doc_key,
            extract_result,
            text.as_ref(),
            pictures.rows,
            &model,
            dimension,
        )
        .await?;

        Ok(stored)
    }

    /// Turn the pictures an extraction found inside a document into figure
    /// rows (s16).
    ///
    /// Each picture that is kept ([`figures::keep_picture`]), within
    /// [`figures::MAX_DOCUMENT_FIGURES`], and decodes goes to the embedder
    /// with the profile's passage task, like an image file. Everything else is
    /// counted in `skipped` and never fails the document: one bad crop must
    /// not cost a paper its text. That includes a picture the embedder
    /// refuses. A backend with no image modality, or one that fails outright,
    /// skips every picture it has not yet embedded for the same reason, where
    /// an image file would fail by name, because here the pictures are an
    /// extra and the text is the document.
    async fn embed_figures(
        &self,
        doc_key: &str,
        extract_result: &ExtractResult,
        chunks: &[TextChunk],
    ) -> Result<DocumentFigures, PipelineError> {
        let profile = self.config.profile;
        let images = &extract_result.images;
        let mut out = DocumentFigures::default();
        if profile.figures.is_none() || profile.figure_embeddings.is_none() || images.is_empty() {
            return Ok(out);
        }

        let mut prepared = Vec::with_capacity(images.len());
        let mut kept = 0;
        for picture in images {
            let candidate = if !figures::keep_picture(picture)
                || kept >= figures::MAX_DOCUMENT_FIGURES
            {
                None
            } else {
                match figures::prepare_image(&picture.image) {
                    Ok(image) => Some(image),
                    Err(e) => {
                        tracing::warn!(doc_key, index = picture.index, error = %e, "skipping picture");
                        None
                    }
                }
            };
            kept += usize::from(candidate.is_some());
            prepared.push(candidate);
        }
        out.skipped = images.len() - kept;
        if kept == 0 {
            return Ok(out);
        }

        if let Err(e) = self.embedder.require_image_modality().await {
            match &e {
                EmbeddingError::ImagesUnsupported { model } => tracing::warn!(
                    doc_key,
                    model,
                    "backend has no image modality; storing text only"
                ),
                other => tracing::warn!(
                    doc_key,
                    error = %other,
                    "embedder unreachable for pictures; storing text only"
                ),
            }
            out.skipped += kept;
            out.failure = Some(e);
            return Ok(out);
        }

        // One picture per request, which is also the embedder's batch for
        // images, so a refusal is known to be about this picture. A refused
        // picture is skipped and the next one tried. Any other failure means
        // the embedder itself is in trouble, so the document is handled as
        // with a text-only backend from there: the pictures embedded so far
        // and the text are kept, and nothing more is sent.
        let mut vectors = Vec::with_capacity(kept);
        let mut model: Option<String> = None;
        for (picture, slot) in images.iter().zip(prepared.iter_mut()) {
            let Some(image) = slot else { continue };
            if out.failure.is_some() {
                *slot = None;
                out.skipped += 1;
                continue;
            }
            let png = std::mem::take(&mut image.embed_png);
            let embedded = self
                .embedder
                .embed_image(&png, profile.passage_task)
                .await
                .and_then(|(vector, served)| match &model {
                    // One request per picture means the backend can change
                    // under the document, and two models' vectors under one
                    // label are two vector spaces passed off as one.
                    Some(first) if *first != served => Err(EmbeddingError::InvalidResponse(
                        format!("model identity changed across images: '{first}' then '{served}'"),
                    )),
                    _ => Ok((vector, served)),
                });
            match embedded {
                Ok((vector, served)) => {
                    vectors.push(vector);
                    model.get_or_insert(served);
                }
                Err(e) if e.is_input_refusal() => {
                    tracing::warn!(doc_key, index = picture.index, error = %e, "embedder refused picture; skipping it");
                    *slot = None;
                    out.skipped += 1;
                }
                Err(e) => {
                    tracing::warn!(
                        doc_key,
                        index = picture.index,
                        error = %e,
                        "embedder failed on a picture; storing text, skipping the remaining pictures"
                    );
                    *slot = None;
                    out.skipped += 1;
                    out.failure = Some(e);
                }
            }
        }
        let (Some(model), Some(first)) = (model, vectors.first()) else {
            return Ok(out);
        };
        let dimension = u32::try_from(first.len())
            .map_err(|_| PipelineError::Other("figure embedding dimension overflows u32".into()))?;

        out.rows =
            figures::document_figure_rows(doc_key, images, chunks, &prepared, &vectors, &model);
        for (figure, embedding) in &mut out.rows {
            set_foreign_key(figure, profile, doc_key);
            set_foreign_key(embedding, profile, doc_key);
        }
        out.embedded_with = Some((model, dimension));
        Ok(out)
    }

    /// Chunk and embed the extracted text. `None` when the chunker yields
    /// nothing: a text document turns that into `EmptyChunks`, an image file
    /// stores its figure alone.
    async fn embed_text(
        &self,
        extract_result: &ExtractResult,
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> Result<Option<EmbeddedText>, PipelineError> {
        let window = self
            .config
            .prechunk
            .from_backend(&self.embedder)
            .await
            .map_err(|e| PipelineError::Other(e.to_string()))?;
        let input = chunker.chunk(&extract_result.full_text);
        if input.is_empty() {
            return Ok(None);
        }
        let (chunks, parents, embed_result, window_plan) = crate::chunking::prechunk::embed_chunks(
            &self.embedder,
            &extract_result.full_text,
            input,
            window,
            &self.config.embed_task,
            self.config.embed_batch_size,
            self.config.late_chunking,
        )
        .await
        .map_err(|e| match e.downcast::<EmbeddingError>() {
            Ok(e) => PipelineError::Embedding(e),
            Err(e) => PipelineError::Other(e.to_string()),
        })?;

        if embed_result.embeddings.len() != chunks.len() {
            return Err(PipelineError::Other(format!(
                "embedding count mismatch: expected {} (chunks), got {} (embeddings)",
                chunks.len(),
                embed_result.embeddings.len()
            )));
        }
        Ok(Some(EmbeddedText {
            chunks,
            parents,
            embed_result,
            window_tokens: window.tokens,
            window_plan,
        }))
    }

    /// Store metadata, chunks, embeddings and figures in one transaction.
    ///
    /// `text` is absent for an image file with no text. `figure_rows` pairs a
    /// `figures` row with its `figure_embeddings` row. `embedding_model` and
    /// `embedding_dimension` describe whichever embedding ran, text first.
    async fn store(
        &self,
        doc_key: &str,
        extract_result: &ExtractResult,
        text: Option<&EmbeddedText>,
        figure_rows: Vec<(Value, Value)>,
        embedding_model: &str,
        embedding_dimension: u32,
    ) -> Result<(), PipelineError> {
        let profile = self.config.profile;
        let (chunks, parents, window_tokens, window_plan): (&[TextChunk], &[usize], u32, _) =
            match text {
                Some(t) => (
                    &t.chunks,
                    &t.parents,
                    t.window_tokens,
                    t.window_plan.as_ref(),
                ),
                None => (&[], &[], 0, None),
            };

        // -- Metadata document ---------------------------------------------
        let metadata_doc = json!({
            "_key": doc_key,
            "full_text": extract_result.full_text,
            "tables": extract_result.tables.len(),
            "equations": extract_result.equations.len(),
            "images": extract_result.images.len(),
            "chunk_count": chunks.len(),
            "embedding_model": embedding_model,
            "embedding_dimension": embedding_dimension,
            "embedding_window_plan": window_plan,
            "extractor_metadata": extract_result.metadata,
        });

        // -- Chunk documents -----------------------------------------------
        let chunk_docs: Vec<Value> = chunks
            .iter()
            .map(|chunk| {
                let mut row = chunk_doc(profile, doc_key, chunk.chunk_index, chunk);
                row["parent_chunk_index"] = json!(parents[chunk.chunk_index]);
                row
            })
            .collect();

        // -- Embedding documents -------------------------------------------
        let summary = window_plan.map(|p| p.summary()).unwrap_or(Value::Null);
        let embedding_docs: Vec<Value> = text
            .into_iter()
            .flat_map(|t| {
                let embed_result = &t.embed_result;
                embed_result
                    .embeddings
                    .iter()
                    .zip(&t.chunks)
                    .map(move |(emb, chunk)| (embed_result, emb, chunk))
            })
            .map(|(embed_result, emb, chunk)| {
                let mut row = embedding_doc(
                    profile,
                    doc_key,
                    chunk.chunk_index,
                    emb,
                    &embed_result.model,
                    embed_result.dimension,
                );
                row["window_tokens"] = json!(window_tokens);
                let index = row["chunk_index"].as_u64().expect("mapped chunk index") as usize;
                row["parent_chunk_index"] = json!(parents[index]);
                row["embedding_window"] = window_plan
                    .map(|p| p.chunk_provenance(index, &summary))
                    .unwrap_or(Value::Null);
                row
            })
            .collect();

        let mut batches = vec![
            (profile.metadata, vec![metadata_doc]),
            (profile.chunks, chunk_docs),
            (profile.embeddings, embedding_docs),
        ];
        // Figure collections join every transaction the profile names them
        // for, not only an image's, because the overwrite delete below clears
        // them for every document: a re-ingested PDF must not keep a figure
        // its new version no longer has (s15 ruling 3).
        let figure_collections: Vec<&'static str> = profile
            .figures
            .into_iter()
            .chain(profile.figure_embeddings)
            .collect();
        if let [figures, figure_embeddings] = figure_collections[..] {
            let (figure_docs, figure_embedding_docs) = figure_rows.into_iter().unzip();
            batches.push((figures, figure_docs));
            batches.push((figure_embeddings, figure_embedding_docs));
        } else if !figure_rows.is_empty() {
            return Err(PipelineError::Other(format!(
                "profile with metadata collection {} has no figure collections; refusing to drop {} figure(s)",
                profile.metadata,
                figure_rows.len()
            )));
        }
        let collections = batches.iter().map(|(name, _)| name.to_string()).collect();
        let overwrite = self.config.overwrite;
        let doc_key = doc_key.to_owned();
        let reextract_fallback = self.config.reextract_fallback;
        transaction::run(&self.db, collections, move |client| async move {
            if overwrite && !reextract_fallback {
                match client.get(&format!("document/{}/{doc_key}", profile.metadata)).await {
                    Ok(stored) if is_fallback_document(&stored) => {
                        return Err(ArangoError::Request(
                            "stored pymupdf_fallback extraction preserved; review the source and explicitly re-ingest with --force".into()
                        ));
                    }
                    Ok(_) => {}
                    Err(e) if e.is_not_found() => {}
                    Err(e) => return Err(e),
                }
            }
            if overwrite {
                for collection in [profile.chunks, profile.embeddings].into_iter().chain(figure_collections) {
                    let response = client.post("cursor", &json!({
                        "query": "FOR d IN @@collection FILTER d.doc_key == @key OR d[@foreign_key] == @key REMOVE d IN @@collection",
                        "bindVars": {"@collection":collection,"key":doc_key,"foreign_key":profile.foreign_key},
                        "batchSize":1,"ttl":30,
                        "options":{"maxRuntime":30,"failOnWarning":true}
                    })).await?;
                    crate::db::query::completed_mutation(&response)?;
                }
            }
            let mode = if overwrite { "replace" } else { "conflict" };
            for (collection, documents) in batches {
                // Import API is not part of a stream transaction. Document API
                // acknowledgments must match every submitted row before commit.
                for batch in documents.chunks(2_000) {
                    let response = client.post(
                        &format!("document/{collection}?overwriteMode={mode}"), &json!(batch)
                    ).await?;
                    let rows = response.as_array().ok_or_else(|| ArangoError::Request(
                        "invalid document replacement response".into()
                    ))?;
                    if rows.len() != batch.len() || rows.iter().zip(batch).any(|(row, doc)| {
                        row["error"] == true || row["_key"] != doc["_key"]
                            || row["_rev"].as_str().is_none_or(str::is_empty)
                    }) {
                        return Err(ArangoError::Request(format!("failed to store {collection} replacement documents")));
                    }
                }
            }
            Ok(())
        }).await?;
        Ok(())
    }
}

/// What one document stored, for its [`DocumentResult`].
struct Stored {
    chunk_count: usize,
    figures: usize,
    figures_skipped: usize,
}

/// The figure rows of one document and what became of its pictures.
#[derive(Default)]
struct DocumentFigures {
    rows: Vec<(Value, Value)>,
    skipped: usize,
    /// Model and dimension of the image embedding, when one ran.
    embedded_with: Option<(String, u32)>,
    /// Why the embedder stopped taking pictures, when it did. Kept rather
    /// than returned, because the text is stored regardless. It becomes the
    /// document's error only when there is no text to store.
    failure: Option<EmbeddingError>,
}

/// Embedded text of one document, ready to store.
struct EmbeddedText {
    chunks: Vec<TextChunk>,
    parents: Vec<usize>,
    embed_result: EmbedResult,
    window_tokens: u32,
    window_plan: Option<WindowPlan>,
}

/// Recognize both the current pipeline envelope and legacy extractor metadata.
fn is_fallback_document(document: &Value) -> bool {
    document["extractor_metadata"]["extractor"] == "pymupdf_fallback"
        || document["metadata"]["extractor"] == "pymupdf_fallback"
}

impl std::fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pipeline")
            .field("profile", &self.config.profile)
            .field("embed_task", &self.config.embed_task)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Document construction
// ---------------------------------------------------------------------------

/// Build a chunk document carrying BOTH `doc_key` and the profile's declared
/// foreign key (#165).
///
/// The search path filters on `profile.foreign_key` (`parent_key` for the
/// default profile), while the delete/refresh path has historically filtered
/// on `doc_key`. Writing only `doc_key` made every natively-ingested document
/// invisible to `db query` — silently, since zero results is a valid answer.
/// Writing both, with the field name taken from the SAME `CollectionProfile`
/// the reader uses, makes writer/reader agreement structural rather than
/// conventional.
fn chunk_doc(
    profile: &CollectionProfile,
    doc_key: &str,
    index: usize,
    chunk: &crate::chunking::TextChunk,
) -> Value {
    let mut doc = json!({
        "_key": keys::chunk_key(doc_key, index),
        "doc_key": doc_key,
        "text": chunk.text,
        "chunk_index": chunk.chunk_index,
        "total_chunks": chunk.total_chunks,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
    });
    set_foreign_key(&mut doc, profile, doc_key);
    doc
}

/// Write the profile's foreign key into `doc`, guarding against a profile
/// whose `foreign_key` collides with a structural field.
///
/// Safe for both registered profiles today (`parent_key`, `file_key`), and
/// `foreign_key == "doc_key"` is a harmless same-value overwrite. But a future
/// profile naming a structural field (`text`, `embedding`, `chunk_key`, ...)
/// would silently clobber real data, so that case is a debug-time panic and a
/// release-time refusal-to-clobber. The
/// `profile_foreign_keys_do_not_collide_with_structural_fields` test pins this
/// for every registered profile.
fn set_foreign_key(doc: &mut Value, profile: &CollectionProfile, doc_key: &str) {
    let fk = profile.foreign_key;
    let existing = doc.get(fk);
    let collides = existing.is_some_and(|v| v.as_str() != Some(doc_key));
    debug_assert!(
        !collides,
        "profile foreign_key '{fk}' collides with a structural document field"
    );
    if !collides {
        doc[fk] = json!(doc_key);
    }
}

/// Build an embedding document. Same dual-key contract as [`chunk_doc`].
fn embedding_doc(
    profile: &CollectionProfile,
    doc_key: &str,
    index: usize,
    embedding: &[f32],
    model: &str,
    dimension: u32,
) -> Value {
    let ck = keys::chunk_key(doc_key, index);
    let mut doc = json!({
        "_key": keys::embedding_key(&ck),
        "chunk_key": ck,
        "chunk_index": index,
        "doc_key": doc_key,
        "embedding": embedding,
        "model": model,
        "model_hash": keys::model_hash(model),
        "dimension": dimension,
    });
    set_foreign_key(&mut doc, profile, doc_key);
    doc
}

/// Extraction options for a document: the caller's, plus the crop of each
/// picture when the profile has somewhere to put figures. Crops are up to
/// about 1 MiB each, so a profile without figure collections never asks for
/// them.
///
/// A profile that stores figures also switches pictures on. The CLI passes
/// `ExtractOptions::default()`, which has `extract_images` off, and the
/// extractor reports no pictures then; crops without pictures are meaningless,
/// so the figure path must not depend on the caller remembering (s16 live
/// check: 7 PDFs ingested with 0 figures).
fn options_for(base: ExtractOptions, profile: &CollectionProfile) -> ExtractOptions {
    let stores_figures = profile.figures.is_some() && profile.figure_embeddings.is_some();
    ExtractOptions {
        extract_images: base.extract_images || stores_figures,
        include_image_bytes: base.include_image_bytes || stores_figures,
        ..base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunking::TextChunk;
    use crate::db::collections::CollectionProfile;

    fn chunk() -> TextChunk {
        TextChunk {
            text: "hello".into(),
            start_char: 0,
            end_char: 5,
            chunk_index: 0,
            total_chunks: 1,
        }
    }

    /// The writer must emit the field the reader filters on, for every profile
    /// (#165). The reader (db_search phase 1) filters
    /// `emb.<profile.foreign_key> != null`, so a chunk/embedding row missing
    /// that field is invisible to search.
    #[test]
    fn docs_carry_the_profile_foreign_key() {
        for name in ["default", "codebase"] {
            let profile = CollectionProfile::get(name).unwrap();
            let c = chunk_doc(profile, "docA", 0, &chunk());
            let e = embedding_doc(profile, "docA", 0, &[0.1, 0.2], "served-model", 2);
            for (kind, d) in [("chunk", &c), ("embedding", &e)] {
                assert_eq!(
                    d[profile.foreign_key].as_str(),
                    Some("docA"),
                    "{kind} doc for profile '{name}' missing its declared foreign key '{}' — search cannot find it",
                    profile.foreign_key
                );
                assert_eq!(
                    d["doc_key"].as_str(),
                    Some("docA"),
                    "{kind} doc lost the legacy doc_key contract the delete/refresh path relies on"
                );
            }
        }
    }

    /// The CLI hands the pipeline `ExtractOptions::default()`, which asks for
    /// no pictures. A profile that stores figures must still get them, and
    /// crops without pictures would be meaningless (s16 live check: 7 PDFs,
    /// 0 figures).
    #[test]
    fn a_figure_profile_turns_pictures_on_over_default_options() {
        let profile = CollectionProfile::get("default").unwrap();
        let options = options_for(ExtractOptions::default(), profile);
        assert!(options.extract_images);
        assert!(options.include_image_bytes);
    }

    /// A profile with nowhere to put figures leaves the caller's options alone.
    #[test]
    fn a_profile_without_figures_leaves_default_options_alone() {
        let profile = CollectionProfile::get("codebase").unwrap();
        let options = options_for(ExtractOptions::default(), profile);
        assert!(!options.extract_images);
        assert!(!options.include_image_bytes);
    }

    /// Stored document rows must satisfy the actual search reader, not just
    /// retain their foreign keys. Either missing metadata field is invalid.
    #[test]
    fn document_embedding_rows_satisfy_search_contract() {
        let profile = CollectionProfile::get("default").unwrap();
        let row = embedding_doc(profile, "docA", 0, &[0.1, 0.2], "served-model", 2);
        assert_eq!(row["model"], "served-model");
        assert_eq!(row["model_hash"], keys::model_hash("served-model"));
        assert_eq!(row["dimension"], 2);
        let ranker = || {
            crate::retrieval::TopK::new(
                vec![0.1, 0.2],
                "served-model".into(),
                profile.foreign_key,
                1,
            )
            .unwrap()
        };
        ranker().insert(row.clone()).unwrap();
        for field in ["model", "dimension"] {
            let mut missing = row.clone();
            missing.as_object_mut().unwrap().remove(field);
            let error = ranker().insert(missing).unwrap_err().to_string();
            assert!(
                error.contains("missing model or dimension metadata"),
                "{field}: {error}"
            );
            assert!(error.contains("corrected writer"), "{field}: {error}");
            assert!(error.contains("hades ingest --force"), "{field}: {error}");
        }
    }

    /// No registered profile may name a structural chunk/embedding field as
    /// its foreign key — that would make `set_foreign_key` clobber real data.
    #[test]
    fn profile_foreign_keys_do_not_collide_with_structural_fields() {
        let structural = [
            "_key",
            "text",
            "chunk_index",
            "total_chunks",
            "start_char",
            "end_char",
            "chunk_key",
            "embedding",
            "model",
            "model_hash",
            "dimension",
        ];
        for name in ["default", "codebase"] {
            let fk = CollectionProfile::get(name).unwrap().foreign_key;
            assert!(
                !structural.contains(&fk),
                "profile '{name}' foreign_key '{fk}' names a structural field"
            );
        }
    }

    /// Keys and linkage stay stable under the refactor.
    #[test]
    fn doc_construction_shape_unchanged() {
        let profile = CollectionProfile::get("default").unwrap();
        let c = chunk_doc(profile, "docA", 3, &chunk());
        assert_eq!(c["_key"], "docA_chunk_3");
        assert_eq!(c["text"], "hello");
        let e = embedding_doc(profile, "docA", 3, &[1.0], "served-model", 1);
        assert_eq!(e["chunk_key"], "docA_chunk_3");
        assert_eq!(e["_key"], "docA_chunk_3_emb");
    }
}

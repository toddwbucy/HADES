//! Pipeline orchestrator — the core extract → chunk → embed → store flow.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use futures::future::BoxFuture;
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
    /// What the row says of where the document came from, written in the same
    /// transaction. With it the extractor's own `source` stays out of the row: that
    /// is the path the extractor was given, and a document read through a home map
    /// must not name the folder of the copies (g13).
    pub origin: Option<&'static str>,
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
            origin: None,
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
    /// `figures_skipped` by reason, the counts summing to it (s28):
    /// `logo_or_signature`, `no_crop`, `over_figure_cap`, `not_decodable`,
    /// `embedder_refused`, `embedder_failed` (the picture the embedder failed
    /// on and every one after it) and `no_image_modality`.
    pub figures_skipped_reasons: BTreeMap<String, usize>,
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

/// How many documents `process_batch` extracts before it embeds and stores
/// them, on a profile that stores figures. Each extraction then carries its
/// pictures' crops, up to about 8 MiB a document, and the whole batch
/// extracted up front held every one of them at once (PR 278 review).
pub const FIGURE_BATCH_GROUP: usize = 4;

/// The document processing pipeline.
///
/// Orchestrates extraction, chunking, embedding, and storage for
/// documents flowing through the HADES knowledge graph system.
pub struct Pipeline {
    /// Absent in a pipeline that only gets text ([`Pipeline::for_text`]).
    extractor: Option<ExtractionClient>,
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
            extractor: Some(extractor),
            embedder,
            db,
            config,
        }
    }

    /// A pipeline for [`Self::process_text`] alone. It needs no extraction service.
    pub fn for_text(embedder: EmbeddingClient, db: ArangoPool, config: PipelineConfig) -> Self {
        Self {
            extractor: None,
            embedder,
            db,
            config,
        }
    }

    async fn extract(
        &self,
        path: &Path,
        options: ExtractOptions,
    ) -> Result<ExtractResult, PipelineError> {
        let extractor = self.extractor.as_ref().ok_or_else(|| {
            PipelineError::Other("this pipeline takes text and extracts no file".into())
        })?;
        Ok(extractor.extract_file(path, options).await?)
    }

    /// Text that is already there: chunk, embed and store it, with no extractor and no
    /// pictures (g16). Gives the number of chunks.
    ///
    /// The embedding comes first. One transaction then replaces the document with its
    /// chunks and vectors, and does the work of `beside`. So a call that ends on the way
    /// leaves the old document or the new one, whole.
    pub async fn process_text(
        &self,
        text: &str,
        doc_key: &str,
        beside: Beside,
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> Result<usize, PipelineError> {
        if let Err(refusal) = crate::db::segment::key_segment(doc_key) {
            return Err(PipelineError::Other(refusal.to_string()));
        }
        crate::embedding_profile::admission::require_legacy(&self.db, "document ingestion").await?;
        let content = ExtractResult {
            full_text: text.to_owned(),
            ..no_content()
        };
        let embedded = self.embed_text(&content, chunker).await?;
        let embedded = embedded.ok_or(PipelineError::EmptyChunks)?;
        self.store(
            doc_key,
            &content,
            Some(&embedded),
            Vec::new(),
            &embedded.embed_result.model,
            embedded.embed_result.dimension,
            Some(beside),
        )
        .await?;
        Ok(embedded.chunks.len())
    }

    /// Process a single document through the full pipeline.
    ///
    /// Extracts content, chunks text, embeds chunks, and stores everything
    /// in the configured ArangoDB collections.
    ///
    /// `doc_key` is the finished document key, stored as given. The caller has
    /// already looked the document up under it and updates it under it again
    /// afterwards, so deriving anything from it here would part the write from
    /// both (s38). [`keys::document_path_key`] makes one from a path.
    #[instrument(skip(self, chunker), fields(doc_key))]
    pub async fn process_document(
        &self,
        file_path: &Path,
        doc_key: &str,
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> DocumentResult {
        let start = Instant::now();
        if let Some(refused) = refused_key(doc_key) {
            return refused;
        }
        let doc_key = doc_key.to_string();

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
                    figures_skipped_reasons: stored.figures_skipped_reasons.clone(),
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
                    figures_skipped_reasons: BTreeMap::new(),
                    duration_ms: duration,
                    error: Some(e.to_string()),
                }
            }
        }
    }

    /// [`process_document`](Self::process_document) with the error itself, for a
    /// caller that tells the kinds apart (g13).
    pub async fn process_keyed(
        &self,
        file_path: &Path,
        doc_key: &str,
        chunker: &(dyn ChunkingStrategy + Send + Sync),
    ) -> Result<(), PipelineError> {
        if let Err(refusal) = crate::db::segment::key_segment(doc_key) {
            return Err(PipelineError::Other(refusal.to_string()));
        }
        self.process_inner(file_path, doc_key, chunker).await?;
        Ok(())
    }

    /// Process a batch of documents with two-phase GPU optimization.
    ///
    /// **Phase 1** — Extract all documents (VLM stays loaded on GPU).
    /// **Phase 2** — Chunk and embed all extracted content (embedder loaded).
    ///
    /// On a profile that stores figures the phases run per group of
    /// [`FIGURE_BATCH_GROUP`] documents, so the crops held between them do
    /// not grow with the batch.
    ///
    /// Per-document errors are isolated: one failure does not abort the batch.
    ///
    /// Each document comes with its finished key, stored as given; see
    /// [`Self::process_document`].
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
                    .map(|(_, doc_key)| DocumentResult {
                        doc_key: doc_key.to_string(),
                        success: false,
                        chunk_count: 0,
                        figures: 0,
                        figures_skipped: 0,
                        figures_skipped_reasons: BTreeMap::new(),
                        duration_ms: 0,
                        error: Some(error.to_string()),
                    })
                    .collect(),
                batch_start.elapsed().as_millis() as u64,
            );
        }

        // A profile that stores figures asks the extractor for every
        // picture's crop, so the two phases run per group rather than over
        // the whole batch: the crops held between them then stay bounded by
        // the group, whatever the batch size (PR 278 review). Without
        // figures an extraction is text, and the batch stays one group.
        let profile = self.config.profile;
        let group = if profile.figures.is_some() && profile.figure_embeddings.is_some() {
            FIGURE_BATCH_GROUP
        } else {
            documents.len().max(1)
        };
        for documents in documents.chunks(group) {
            self.process_group(documents, chunker, &mut results).await;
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

    /// Both phases of `process_batch` over one group of documents, appending
    /// each document's result to `results`.
    async fn process_group(
        &self,
        documents: &[(&Path, &str)],
        chunker: &(dyn ChunkingStrategy + Send + Sync),
        results: &mut Vec<DocumentResult>,
    ) {
        // -- Phase 1: Extract every document of the group ------------------
        info!(count = documents.len(), "phase 1: extracting documents");
        // (doc_key, extract_result, extraction_duration_ms)
        let mut extractions: Vec<Option<(String, ExtractResult, u64)>> =
            Vec::with_capacity(documents.len());

        for &(path, doc_key) in documents {
            if let Some(refused) = refused_key(doc_key) {
                results.push(refused);
                extractions.push(None);
                continue;
            }
            let doc_key = doc_key.to_string();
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
                        figures_skipped_reasons: stored.figures_skipped_reasons.clone(),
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
                            figures_skipped_reasons: BTreeMap::new(),
                            duration_ms: duration,
                            error: Some(e.to_string()),
                        }
                    }
                });
                extractions.push(None);
                continue;
            }
            match self.extract(path, self.document_options().await).await {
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
                        figures_skipped_reasons: BTreeMap::new(),
                        duration_ms: extraction_ms,
                        error: Some(match e {
                            PipelineError::Extraction(e) => format!("extraction: {e}"),
                            e => e.to_string(),
                        }),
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
                        figures_skipped_reasons: stored.figures_skipped_reasons.clone(),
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
                        figures_skipped_reasons: BTreeMap::new(),
                        duration_ms: duration,
                        error: Some(e.to_string()),
                    });
                }
            }
        }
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
            .extract(file_path, self.document_options().await)
            .await?;

        // 2-4. Chunk, embed, store
        self.chunk_embed_store(doc_key, &extract_result, chunker)
            .await
    }

    /// Whether `path` is an image file this pipeline stores as a figure: the
    /// extension says image and the profile names somewhere to put figures.
    /// A profile without figure collections keeps the plain document path.
    fn stores_figures_for(&self, path: &Path) -> bool {
        is_image_file(path) && stores_figures(self.config.profile)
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
        // Off the runtime thread, as for a picture inside a document (s28).
        let prepared = figures::prepare_image_off_executor(bytes)
            .await
            .map_err(|source| PipelineError::Figure { file, source })?;

        // Pictures are asked for whatever the configured options say: the
        // class and OCR fields of the figure come from them.
        let options = ExtractOptions {
            extract_images: true,
            ..self.config.extract_options.clone()
        };
        let extract_result = match self.extract(file_path, options).await {
            Ok(result) => result,
            Err(PipelineError::Extraction(ExtractionError::NoContent)) => no_content(),
            Err(e) => return Err(e),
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
            None,
        )
        .await?;
        Ok(Stored {
            chunk_count: text.map_or(0, |t| t.chunks.len()),
            figures: 1,
            figures_skipped: 0,
            figures_skipped_reasons: BTreeMap::new(),
        })
    }

    /// Extraction options for a document, see [`options_for`]. Crops are
    /// withheld only when the backend answers that it has no image modality.
    /// One it cannot reach is asked for them as before, and `embed_figures`
    /// records that failure against the document (s28).
    async fn document_options(&self) -> ExtractOptions {
        let crops = stores_figures(self.config.profile)
            && !matches!(
                self.embedder.require_image_modality().await,
                Err(EmbeddingError::ImagesUnsupported { .. })
            );
        options_for(
            self.config.extract_options.clone(),
            self.config.profile,
            crops,
        )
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
        let mut pictures = embed_figures(
            &self.embedder,
            self.config.profile,
            doc_key,
            extract_result,
            chunks,
        )
        .await?;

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
            figures_skipped_reasons: pictures
                .reasons
                .iter()
                .map(|(reason, n)| (reason.to_string(), *n))
                .collect(),
        };

        // 4. Store
        self.store(
            doc_key,
            extract_result,
            text.as_ref(),
            pictures.rows,
            &model,
            dimension,
            None,
        )
        .await?;

        Ok(stored)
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
    /// `embedding_dimension` describe whichever embedding ran, text first. With
    /// `beside` the document is a text without pictures, and the figure collections
    /// are left alone.
    #[allow(clippy::too_many_arguments)]
    async fn store(
        &self,
        doc_key: &str,
        extract_result: &ExtractResult,
        text: Option<&EmbeddedText>,
        figure_rows: Vec<(Value, Value)>,
        embedding_model: &str,
        embedding_dimension: u32,
        beside: Option<Beside>,
    ) -> Result<(), PipelineError> {
        let profile = self.config.profile;
        let is_text = beside.is_some();
        let beside = beside.unwrap_or_default();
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
        let mut metadata_doc = json!({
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
        if let Some(origin) = self.config.origin {
            metadata_doc["source"] = json!(origin);
            if let Some(told) = metadata_doc["extractor_metadata"].as_object_mut() {
                told.remove("source");
            }
        }
        if is_text && let Some(row) = metadata_doc.as_object_mut() {
            // Nothing was extracted, so there is nothing to say about it.
            for field in ["tables", "equations", "images", "extractor_metadata"] {
                row.remove(field);
            }
            row.extend(beside.fields);
        }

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
        // A text beside other rows has no pictures and never had one.
        let figure_collections: Vec<&'static str> = profile
            .figures
            .into_iter()
            .chain(profile.figure_embeddings)
            .filter(|_| !is_text)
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
        let mut collections: Vec<String> =
            batches.iter().map(|(name, _)| name.to_string()).collect();
        collections.extend(beside.written.iter().map(|name| name.to_string()));
        let read = beside.read.iter().map(|name| name.to_string()).collect();
        let work = beside.work;
        let overwrite = self.config.overwrite;
        // The key can be one the caller chose, so it is checked before the
        // transaction opens rather than by ArangoDB inside it (s37).
        let stored_path = crate::db::segment::document_path(profile.metadata, doc_key)?;
        let doc_key = doc_key.to_owned();
        let reextract_fallback = self.config.reextract_fallback;
        transaction::run_with_reads(&self.db, collections, read, move |client| async move {
            if overwrite && !reextract_fallback {
                match client.get(&stored_path).await {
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
            if let Some(work) = work {
                work(ArangoPool::new(client.clone(), client)).await?;
            }
            Ok(())
        }).await?;
        Ok(())
    }
}

/// The work that a [`Beside`] does. Both sides of its pool are the client of the
/// transaction.
pub type BesideWork =
    Box<dyn FnOnce(ArangoPool) -> BoxFuture<'static, Result<(), ArangoError>> + Send>;

/// What [`Pipeline::process_text`] writes beside the text, in the same transaction.
#[derive(Default)]
pub struct Beside {
    /// More fields of the document's row. One of the same name wins.
    pub fields: serde_json::Map<String, Value>,
    /// The collections that `work` writes, and the ones that it only reads.
    pub written: Vec<&'static str>,
    pub read: Vec<&'static str>,
    /// Runs after the document is stored and before the commit.
    pub work: Option<BesideWork>,
}

fn no_content() -> ExtractResult {
    ExtractResult {
        reading_document_json: String::new(),
        full_text: String::new(),
        tables: Vec::new(),
        equations: Vec::new(),
        images: Vec::new(),
        metadata: Default::default(),
        source_type: hades_proto::extraction::SourceType::Unknown,
    }
}

/// The failed result of a document whose key cannot be addressed, or `None`.
///
/// [`keys::document_path_key`] never makes such a key (s38), but the entry
/// points store any key they are given, and a caller can choose its own.
/// `store` checks it too, but only after the document has cost an extraction
/// and an embedding, so both entry points ask here first (s37). They ask about
/// the key exactly as given, because that is the one `store` writes:
/// normalizing it first would pass `..`, which `store` then refuses.
fn refused_key(doc_key: &str) -> Option<DocumentResult> {
    let refusal = crate::db::segment::key_segment(doc_key).err()?;
    error!(error = %refusal, "document key refused before extraction");
    Some(DocumentResult {
        doc_key: doc_key.to_owned(),
        success: false,
        chunk_count: 0,
        figures: 0,
        figures_skipped: 0,
        figures_skipped_reasons: BTreeMap::new(),
        duration_ms: 0,
        error: Some(refusal.to_string()),
    })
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
    embedder: &EmbeddingClient,
    profile: &CollectionProfile,
    doc_key: &str,
    extract_result: &ExtractResult,
    chunks: &[TextChunk],
) -> Result<DocumentFigures, PipelineError> {
    let images = &extract_result.images;
    let mut out = DocumentFigures::default();
    if !stores_figures(profile) || images.is_empty() {
        return Ok(out);
    }

    // The modality check comes before any picture is prepared: decoding and
    // re-encoding every crop for a text-only backend was work thrown away,
    // and a PNG can be larger than the JPEG it came from (PR 278 review).
    if !images.iter().any(figures::keep_picture) {
        // No crop bytes at all may be the backend's doing: a text-only one is
        // sent no crops (`options_for`), and its pictures are then counted
        // under that reason rather than as crops that failed (s28).
        if images.iter().all(|p| p.image.is_empty())
            && let Err(e @ EmbeddingError::ImagesUnsupported { .. }) =
                embedder.require_image_modality().await
        {
            for _ in images {
                out.skip("no_image_modality");
            }
            out.failure = Some(e);
            return Ok(out);
        }
        for picture in images {
            out.skip(figures::skip_reason(picture).unwrap_or("no_crop"));
        }
        return Ok(out);
    }
    if let Err(e) = embedder.require_image_modality().await {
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
        let reason = match &e {
            EmbeddingError::ImagesUnsupported { .. } => "no_image_modality",
            _ => "embedder_failed",
        };
        for _ in images {
            out.skip(reason);
        }
        out.failure = Some(e);
        return Ok(out);
    }

    // One picture per request, which is also the embedder's batch for
    // images, so a refusal is known to be about this picture. A refused
    // picture is skipped and the next one tried. Any other failure means
    // the embedder itself is in trouble, so the document is handled as
    // with a text-only backend from there: the pictures embedded so far
    // and the text are kept, and nothing more is sent.
    //
    // Each picture is prepared just before it is sent and its PNG dropped
    // once the answer is in, so one prepared PNG is alive at a time and none
    // is prepared after a failure only to be thrown away (PR 278 review).
    // `prepared` keeps the metadata of the embedded pictures, in step with
    // `images`, for the row builder. A picture that fails to prepare takes
    // none of the [`figures::MAX_DOCUMENT_FIGURES`] slots.
    let mut prepared = Vec::with_capacity(images.len());
    let mut vectors = Vec::new();
    let mut model: Option<String> = None;
    let mut kept = 0;
    for picture in images {
        let reason = if out.failure.is_some() {
            Some("embedder_failed")
        } else if let Some(reason) = figures::skip_reason(picture) {
            Some(reason)
        } else if kept >= figures::MAX_DOCUMENT_FIGURES {
            Some("over_figure_cap")
        } else {
            None
        };
        if let Some(reason) = reason {
            prepared.push(None);
            out.skip(reason);
            continue;
        }
        // Decoding and re-encoding a crop is CPU work, so it runs on the
        // blocking pool rather than the runtime thread (s28).
        let mut image = match figures::prepare_image_off_executor(picture.image.clone()).await {
            Ok(image) => image,
            Err(e) => {
                tracing::warn!(doc_key, index = picture.index, error = %e, "skipping picture");
                prepared.push(None);
                out.skip("not_decodable");
                continue;
            }
        };
        kept += 1;
        let png = std::mem::take(&mut image.embed_png);
        let embedded = embedder
            .embed_image(&png, profile.passage_task)
            .await
            .and_then(|(vector, served)| match &model {
                // One request per picture means the backend can change
                // under the document, and two models' vectors under one
                // label are two vector spaces passed off as one.
                Some(first) if *first != served => Err(EmbeddingError::InvalidResponse(format!(
                    "model identity changed across images: '{first}' then '{served}'"
                ))),
                _ => Ok((vector, served)),
            });
        drop(png);
        match embedded {
            Ok((vector, served)) => {
                vectors.push(vector);
                model.get_or_insert(served);
                prepared.push(Some(image));
            }
            Err(e) if e.is_input_refusal() => {
                tracing::warn!(doc_key, index = picture.index, error = %e, "embedder refused picture; skipping it");
                prepared.push(None);
                out.skip("embedder_refused");
            }
            Err(e) => {
                tracing::warn!(
                    doc_key,
                    index = picture.index,
                    error = %e,
                    "embedder failed on a picture; storing text, skipping the remaining pictures"
                );
                prepared.push(None);
                out.skip("embedder_failed");
                out.failure = Some(e);
            }
        }
    }
    let (Some(model), Some(first)) = (model, vectors.first()) else {
        return Ok(out);
    };
    let dimension = u32::try_from(first.len())
        .map_err(|_| PipelineError::Other("figure embedding dimension overflows u32".into()))?;

    out.rows = figures::document_figure_rows(doc_key, images, chunks, &prepared, &vectors, &model);
    for (figure, embedding) in &mut out.rows {
        set_foreign_key(figure, profile, doc_key);
        set_foreign_key(embedding, profile, doc_key);
    }
    out.embedded_with = Some((model, dimension));
    Ok(out)
}

/// What one document stored, for its [`DocumentResult`].
struct Stored {
    chunk_count: usize,
    figures: usize,
    figures_skipped: usize,
    figures_skipped_reasons: BTreeMap<String, usize>,
}

/// The figure rows of one document and what became of its pictures.
#[derive(Default)]
struct DocumentFigures {
    rows: Vec<(Value, Value)>,
    skipped: usize,
    /// `skipped` by reason, see [`DocumentResult::figures_skipped_reasons`].
    reasons: BTreeMap<&'static str, usize>,
    /// Model and dimension of the image embedding, when one ran.
    embedded_with: Option<(String, u32)>,
    /// Why the embedder stopped taking pictures, when it did. Kept rather
    /// than returned, because the text is stored regardless. It becomes the
    /// document's error only when there is no text to store.
    failure: Option<EmbeddingError>,
}

impl DocumentFigures {
    /// Count one picture as not stored, and why.
    fn skip(&mut self, reason: &'static str) {
        self.skipped += 1;
        *self.reasons.entry(reason).or_default() += 1;
    }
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

/// Whether `profile` has somewhere to put figures: both collections named.
fn stores_figures(profile: &CollectionProfile) -> bool {
    profile.figures.is_some() && profile.figure_embeddings.is_some()
}

/// Extraction options for a document: the caller's, plus the crop of each
/// picture when the profile has somewhere to put figures and `crops` says the
/// embedder can take them. A crop is a JPEG up to 1024 px on its long side, so
/// a profile without figure collections, or a text-only backend, never asks
/// for one. Pictures are still listed then, so each is counted as skipped.
///
/// A profile that stores figures also switches pictures on. The CLI passes
/// `ExtractOptions::default()`, which has `extract_images` off, and the
/// extractor reports no pictures then; crops without pictures are meaningless,
/// so the figure path must not depend on the caller remembering (s16 live
/// check: 7 PDFs ingested with 0 figures).
fn options_for(base: ExtractOptions, profile: &CollectionProfile, crops: bool) -> ExtractOptions {
    let stores = stores_figures(profile);
    ExtractOptions {
        extract_images: base.extract_images || stores,
        include_image_bytes: base.include_image_bytes || (stores && crops),
        ..base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunking::TextChunk;
    use crate::db::collections::CollectionProfile;

    /// s38: `hades ingest` looks a document up and stamps its source under the
    /// key it hands the pipeline, so the pipeline must store under those exact
    /// bytes. `ipv6v2.md` is keyed `ipv6`; read as a raw identifier once more,
    /// that lost a second version suffix and was stored as `ip`.
    #[tokio::test]
    async fn the_pipeline_never_rewrites_the_key_it_is_given() {
        let (dir, db) = crate::db::segment::harness::unreachable_pool();
        let socket = dir.path().join("service.sock");
        let listener = tokio::net::UnixListener::bind(&socket).unwrap();
        let pipeline = Pipeline::new(
            ExtractionClient::connect_unix_at(&socket).await.unwrap(),
            EmbeddingClient::connect_unix_at(&socket).await.unwrap(),
            db,
            PipelineConfig::default(),
        );
        // Nothing answers from here on, so an extraction fails at once.
        drop(listener);
        let path = Path::new("ipv6v2.md");
        let key = keys::document_path_key(path);
        assert_eq!(key, "ipv6");
        let chunker = crate::chunking::TokenChunking {
            chunk_size: 8,
            overlap: 0,
        };
        let single = pipeline.process_document(path, &key, &chunker).await;
        assert_eq!(single.doc_key, key);
        let batch = pipeline.process_batch(&[(path, &key)], &chunker).await;
        assert_eq!(batch.results[0].doc_key, key);
        // `process_batch` stops at its admission check when no database
        // answers, so the group behind it is called directly.
        let mut results = Vec::new();
        pipeline
            .process_group(&[(path, &key)], &chunker, &mut results)
            .await;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].doc_key, key);
    }

    /// s37: a document key is checked before the transaction that stores the
    /// document begins.
    #[tokio::test]
    async fn store_checks_the_document_key_before_sending() {
        let (dir, db) = crate::db::segment::harness::unreachable_pool();
        let socket = dir.path().join("service.sock");
        let _listener = tokio::net::UnixListener::bind(&socket).unwrap();
        let pipeline = Pipeline::new(
            ExtractionClient::connect_unix_at(&socket).await.unwrap(),
            EmbeddingClient::connect_unix_at(&socket).await.unwrap(),
            db,
            PipelineConfig::default(),
        );
        let extracted = ExtractResult {
            reading_document_json: String::new(),
            full_text: String::new(),
            tables: Vec::new(),
            equations: Vec::new(),
            images: Vec::new(),
            metadata: Default::default(),
            source_type: hades_proto::extraction::SourceType::Unknown,
        };
        let store =
            |key: &'static str| pipeline.store(key, &extracted, None, Vec::new(), "m", 1, None);
        for key in ["my paper", "what?", ".."] {
            let error = store(key).await.unwrap_err();
            assert!(
                matches!(
                    error,
                    PipelineError::Database(crate::db::ArangoError::InvalidSegment { .. })
                ),
                "{key:?}: {error:?}"
            );
        }
        let error = store("my_paper").await.unwrap_err();
        assert!(
            matches!(
                error,
                PipelineError::Database(crate::db::ArangoError::EndpointUnavailable { .. })
            ),
            "{error:?}"
        );
    }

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
        assert!(stores_figures(profile));
        let options = options_for(ExtractOptions::default(), profile, true);
        assert!(options.extract_images);
        assert!(options.include_image_bytes);
    }

    /// A profile with nowhere to put figures leaves the caller's options alone.
    #[test]
    fn a_profile_without_figures_leaves_default_options_alone() {
        let profile = CollectionProfile::get("codebase").unwrap();
        assert!(!stores_figures(profile));
        let options = options_for(ExtractOptions::default(), profile, true);
        assert!(!options.extract_images);
        assert!(!options.include_image_bytes);
    }

    /// A backend that cannot embed pictures still gets them listed, so each
    /// is counted as skipped, but is not sent crops it would throw away (s28).
    #[test]
    fn a_text_only_backend_gets_pictures_without_crops() {
        let profile = CollectionProfile::get("default").unwrap();
        let options = options_for(ExtractOptions::default(), profile, false);
        assert!(options.extract_images);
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

    /// An extractor that records the path of every `Extract` it is sent.
    #[derive(Clone, Default)]
    struct RecordingExtractor(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    #[tonic::async_trait]
    impl hades_proto::extraction::extraction_service_server::ExtractionService for RecordingExtractor {
        async fn extract(
            &self,
            request: tonic::Request<hades_proto::extraction::ExtractRequest>,
        ) -> Result<tonic::Response<hades_proto::extraction::ExtractResponse>, tonic::Status>
        {
            self.0.lock().unwrap().push(request.into_inner().file_path);
            Ok(tonic::Response::new(
                hades_proto::extraction::ExtractResponse {
                    full_text: "text".into(),
                    metadata: [("extractor".into(), "docling".into())].into(),
                    ..Default::default()
                },
            ))
        }
        async fn render_region(
            &self,
            _: tonic::Request<hades_proto::extraction::RenderRegionRequest>,
        ) -> Result<tonic::Response<hades_proto::extraction::RenderRegionResponse>, tonic::Status>
        {
            Err(tonic::Status::unimplemented("render_region"))
        }
        async fn capabilities(
            &self,
            _: tonic::Request<hades_proto::extraction::CapabilitiesRequest>,
        ) -> Result<tonic::Response<hades_proto::extraction::ExtractorInfo>, tonic::Status>
        {
            Ok(tonic::Response::new(Default::default()))
        }
    }

    struct WholeText;
    impl ChunkingStrategy for WholeText {
        fn chunk(&self, _: &str) -> Vec<TextChunk> {
            vec![chunk()]
        }
    }

    /// A pipeline on mock services, the extractor's record and the embedder's.
    /// The database answers only the replies given: any other request fails.
    async fn recorded_pipeline(
        dir: &Path,
        db: ArangoPool,
    ) -> (
        Pipeline,
        RecordingExtractor,
        std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
    ) {
        let embed_socket = dir.join("embed.sock");
        let embedded = picture_embedder(&embed_socket, &["text", "image"], false);
        let extract_socket = dir.join("extract.sock");
        let listener = tokio::net::UnixListener::bind(&extract_socket).unwrap();
        let extractor = RecordingExtractor::default();
        let service =
            hades_proto::extraction::extraction_service_server::ExtractionServiceServer::new(
                extractor.clone(),
            );
        tokio::spawn(async move {
            let incoming = futures::stream::unfold(listener, |listener| async {
                let next = listener.accept().await.map(|(stream, _)| stream);
                Some((next, listener))
            });
            tonic::transport::Server::builder()
                .add_service(service)
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        });
        let pipeline = Pipeline::new(
            ExtractionClient::connect_unix_at(&extract_socket)
                .await
                .unwrap(),
            EmbeddingClient::connect_unix_at(&embed_socket)
                .await
                .unwrap(),
            db,
            PipelineConfig {
                overwrite: false,
                ..PipelineConfig::default()
            },
        );
        (pipeline, extractor, embedded)
    }

    #[track_caller]
    fn assert_key_refused(result: &DocumentResult, key: &str, reason: &str) {
        assert!(!result.success, "{result:?}");
        assert_eq!(result.doc_key, key);
        assert_eq!(
            result.error,
            Some(format!(
                "the document key \"{key}\" was refused because {reason}"
            )),
            "{result:?}"
        );
    }

    /// s37 (PR 298 review): a key the database cannot hold is refused before
    /// the document costs an extraction and an embedding. An image file has
    /// its own path through the pipeline, so both kinds are tried.
    ///
    /// No file name gives such a key since s38, so the caller hands one over.
    /// `..` and `a/b` are here because normalizing would make them legal: the
    /// check must see the key `store` would write, not a rewritten one.
    #[tokio::test]
    async fn a_document_with_a_refused_key_is_never_extracted() {
        let mock = crate::cursor_mock::Mock::new(Vec::new()).await;
        let dir = tempfile::tempdir().unwrap();
        let (pipeline, extractor, embedded) =
            recorded_pipeline(dir.path(), mock.pool.clone()).await;
        let picture = dir.path().join("picture.png");
        std::fs::write(&picture, crop(0).image).unwrap();
        for (key, reason) in [
            ("what?_pdf", "it holds '?'"),
            ("..", "it is a relative path segment"),
            ("a/b", "it holds '/'"),
        ] {
            for path in [Path::new("paper.pdf"), &picture] {
                let result = pipeline.process_document(path, key, &WholeText).await;
                assert_eq!(*extractor.0.lock().unwrap(), [""; 0], "{key} {path:?}");
                assert_eq!(*embedded.lock().unwrap(), [0; 0], "{key} {path:?}");
                assert_key_refused(&result, key, reason);
            }
        }
    }

    /// The same in a batch, where the documents beside it are still stored.
    #[tokio::test]
    async fn a_refused_key_in_a_batch_costs_no_extraction_and_no_other_document() {
        use crate::cursor_mock::{Mock, Reply};
        let stored = |key: &str| Reply::page(json!([{"_key": key, "_rev": "1"}]));
        let mut replies = Vec::new();
        for key in ["first_pdf", "last_pdf"] {
            replies.extend([
                Reply::page(json!({"result": {"id": "1"}})),
                stored(key),
                stored(&keys::chunk_key(key, 0)),
                stored(&keys::embedding_key(&keys::chunk_key(key, 0))),
                Reply::page(json!({"result": {"status": "committed"}})),
            ]);
        }
        let mock = Mock::new(replies).await;
        let dir = tempfile::tempdir().unwrap();
        let (pipeline, extractor, embedded) =
            recorded_pipeline(dir.path(), mock.pool.clone()).await;
        let picture = dir.path().join("picture.png");
        std::fs::write(&picture, crop(0).image).unwrap();
        let documents = [
            (Path::new("first.pdf"), "first_pdf"),
            (Path::new("paper.pdf"), "what?_pdf"),
            (picture.as_path(), ".."),
            (Path::new("last.pdf"), "last_pdf"),
        ];
        let summary = pipeline.process_batch(&documents, &WholeText).await;
        assert_eq!(*extractor.0.lock().unwrap(), ["first.pdf", "last.pdf"]);
        assert_eq!((summary.succeeded, summary.failed), (2, 2), "{summary:?}");
        assert_eq!(embedded.lock().unwrap().len(), 2, "one per good document");
        let refused: Vec<_> = summary.results.iter().filter(|r| !r.success).collect();
        assert_eq!(refused.len(), 2);
        assert_key_refused(refused[0], "what?_pdf", "it holds '?'");
        assert_key_refused(refused[1], "..", "it is a relative path segment");
    }

    // ── embed_figures: when pictures are prepared (PR 278 review) ──────────

    /// One picture's crop: a small PNG the extractor would have cut.
    fn crop(index: u32) -> hades_proto::extraction::ImageRef {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(8, 6, image::Rgb([10 * index as u8, 40, 90]))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        hades_proto::extraction::ImageRef {
            index,
            page_no: 2,
            image: png.into_inner(),
            text_offset: -1,
            ..Default::default()
        }
    }

    fn extraction(images: Vec<hades_proto::extraction::ImageRef>) -> ExtractResult {
        ExtractResult {
            reading_document_json: String::new(),
            full_text: "text".into(),
            tables: Vec::new(),
            equations: Vec::new(),
            images,
            metadata: Default::default(),
            source_type: hades_proto::extraction::SourceType::Unknown,
        }
    }

    /// A one-connection-at-a-time embedder on `socket`: `/v1/models` reports
    /// `modalities`, and each image request is answered 200, or 500 when
    /// `fail_images` is set. Returns, per image request, how many pictures
    /// had been prepared when it arrived. The mock runs on the test's thread,
    /// so it reads the same [`figures::PREPARED`] the pipeline bumps.
    fn picture_embedder(
        socket: &Path,
        modalities: &'static [&'static str],
        fail_images: bool,
    ) -> std::sync::Arc<std::sync::Mutex<Vec<usize>>> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        let listener = tokio::net::UnixListener::bind(socket).unwrap();
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    head.push(stream.read_u8().await.unwrap());
                }
                let head = String::from_utf8(head).unwrap();
                let len: usize = head
                    .lines()
                    .find_map(|l| {
                        l.to_lowercase()
                            .strip_prefix("content-length:")
                            .map(|n| n.trim().parse().unwrap())
                    })
                    .unwrap_or(0);
                let mut body = vec![0; len];
                stream.read_exact(&mut body).await.unwrap();
                let (status, reply) = if head.starts_with("GET /v1/models") {
                    (
                        "200 OK",
                        json!({"data":[{"id":"jinaai/jina-embeddings-v4","dimension":2048,"max_seq_length":32768,"modalities":modalities}]}),
                    )
                } else {
                    log.lock()
                        .unwrap()
                        .push(figures::PREPARED.with(|n| n.get()));
                    if fail_images {
                        (
                            "500 Mock Failure",
                            json!({"error":{"message":"down","code":"PE_INTERNAL"}}),
                        )
                    } else {
                        let mut vector = vec![0.0f32; 2048];
                        vector[1] = 1.0;
                        (
                            "200 OK",
                            json!({"model":"jinaai/jina-embeddings-v4","data":[{"index":0,"embedding":vector}]}),
                        )
                    }
                };
                let reply = reply.to_string();
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        seen
    }

    async fn run_embed_figures(
        modalities: &'static [&'static str],
        fail_images: bool,
    ) -> (DocumentFigures, Vec<usize>, usize) {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("embed.sock");
        let seen = picture_embedder(&socket, modalities, fail_images);
        let embedder = EmbeddingClient::connect_unix_at(&socket).await.unwrap();
        let profile = CollectionProfile::get("default").unwrap();
        figures::PREPARED.with(|n| n.set(0));
        let out = embed_figures(
            &embedder,
            profile,
            "paper",
            &extraction(vec![crop(0), crop(1), crop(2)]),
            &[chunk()],
        )
        .await
        .unwrap();
        let seen = seen.lock().unwrap().clone();
        (out, seen, figures::PREPARED.with(|n| n.get()))
    }

    /// A backend with no image modality is found out before any picture is
    /// decoded and re-encoded for it.
    #[tokio::test]
    async fn a_text_only_backend_prepares_no_picture() {
        let (out, seen, prepared) = run_embed_figures(&["text"], false).await;
        assert_eq!(out.skipped, 3);
        assert!(matches!(
            out.failure,
            Some(EmbeddingError::ImagesUnsupported { .. })
        ));
        assert!(seen.is_empty(), "{seen:?}");
        assert_eq!(
            prepared, 0,
            "no picture is prepared for a text-only backend"
        );
    }

    /// Each picture is prepared just before it is sent, so only one prepared
    /// PNG is alive at a time.
    #[tokio::test]
    async fn pictures_are_prepared_one_at_a_time() {
        let (out, seen, prepared) = run_embed_figures(&["text", "image"], false).await;
        assert_eq!((out.rows.len(), out.skipped), (3, 0));
        assert_eq!(seen, [1, 2, 3], "prepared count as each picture was sent");
        assert_eq!(prepared, 3);
    }

    /// Once the embedder fails, the pictures after it are skipped without
    /// being prepared and thrown away.
    #[tokio::test]
    async fn no_picture_is_prepared_after_the_embedder_fails() {
        let (out, seen, prepared) = run_embed_figures(&["text", "image"], true).await;
        assert_eq!((out.rows.len(), out.skipped), (0, 3));
        assert!(out.failure.is_some());
        assert_eq!(seen, [1], "one request, sent after one preparation");
        assert_eq!(prepared, 1);
    }
}

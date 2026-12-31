//! Native Rust implementation of the `hades ingest` command.
//!
//! Generic file ingestion: extract → chunk → embed → store. Supports:
//! - Local file ingest (PDF, LaTeX, text, code via the extractor service)
//! - Batch mode with per-document error isolation
//! - Resumable checkpointing with progress reporting
//! - Bounded concurrency and rate limiting
//! - Custom metadata merging
//! - Collection profile selection
//! - Force re-processing (surgical delete + re-insert)
//!
//! Domain-specific orchestration (custom source APIs, application-specific
//! schemas) belongs in user scripts that compose this command + `hades db insert` etc.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::{info, warn};

use hades_core::HadesConfig;
use hades_core::batch::{BatchProcessor, BatchProcessorConfig, RateLimiter};
use hades_core::chunking::{ChunkingStrategy, TokenChunking};
use hades_core::db::collections::CollectionProfile;
use hades_core::db::keys;
use hades_core::db::vector_index;
use hades_core::db::{ArangoError, ArangoPool};
use hades_core::home::{
    HOME_SOURCE,
    fault::{Fault, database_text},
    reading::Recorded,
};
use hades_core::persephone::embedding::EmbeddingClient;
use hades_core::persephone::extraction::ExtractionClient;
use hades_core::pipeline::{Pipeline, PipelineConfig, PipelineError};

use super::codebase_ingest::{self, PhaseOutcome};
use super::output::{self, OutputFormat};

#[path = "profiled_ingest.rs"]
mod profiled;

/// Code-file extensions for auto-detecting the `code` embedding task.
const CODE_EXTENSIONS: &[&str] = &[
    "py", "rs", "cu", "cuh", "cpp", "c", "h", "hpp", "js", "ts", "go", "java", "rb", "swift", "kt",
];

/// Keys that user-provided metadata cannot override.
///
/// `source_rel` is derived from the tree: the collision check compares it and
/// network agents are shown it in place of the absolute path (s15), so a
/// `--metadata` value must not replace it. `content_hash` is the raw-byte
/// digest `db.figure` hands the extractor as the hash the PDF must still
/// have; replaced or nulled, every figure of the document becomes
/// unfetchable and the next run re-ingests an unchanged file (PR 278 review).
/// `source_path` is the canonical path `db.figure` opens; a stale one from a
/// metadata template makes every figure `missing` (PR 278 review).
const PROTECTED_KEYS: &[&str] = &[
    "_key",
    "status",
    "source",
    "source_git",
    "source_rel",
    "content_hash",
    "source_path",
];

/// Parse once at command entry and retain the same values through tree validation and execution.
struct DocumentOptions {
    metadata: Option<Value>,
    profile: &'static CollectionProfile,
}

impl DocumentOptions {
    fn parse(metadata_json: Option<&str>, collection: Option<&str>) -> Result<Self> {
        let metadata = metadata_json
            .map(serde_json::from_str::<Value>)
            .transpose()
            .context("--metadata must be valid JSON")?;
        if metadata.as_ref().is_some_and(|value| !value.is_object()) {
            bail!("--metadata must be a JSON object");
        }
        let profile = match collection {
            Some(name) => CollectionProfile::get(name)
                .with_context(|| format!("unknown collection profile: {name}"))?,
            None => CollectionProfile::default_profile(),
        };
        Ok(Self { metadata, profile })
    }
}

/// Ingest command failed with partial results.
///
/// Returned instead of calling `process::exit` so callers control the exit code.
#[derive(Debug, thiserror::Error)]
#[error("{failed} of {total} documents failed to ingest")]
pub struct IngestFailure {
    pub total: usize,
    pub failed: usize,
}

/// Create the document profile's collections when they are missing: the
/// metadata/chunks/embeddings triple and, when the profile names them, the
/// figure pair (s15/g6).
///
/// `codebase ingest` has always created its own nine collections and its named
/// graph on the fly; the document path did not create its three, so the first
/// document into a fresh database failed with "collection or view not found:
/// documents" *after* extraction and embedding had already run. The work was
/// done and then discarded at the store step, which is the most expensive place
/// to discover a missing collection.
async fn ensure_document_collections(db: &ArangoPool, profile: &CollectionProfile) -> Result<()> {
    let existing = hades_core::db::crud::list_collections(db, false)
        .await
        .context("failed to list collections")?;
    let names: Vec<&str> = existing.iter().map(|c| c.name.as_str()).collect();

    // The figure pair is created for every document ingest, not only for
    // image files, because each document's store transaction names it: a
    // re-ingest clears stale figures by parent key whatever the file type.
    let figure_collections = profile.figures.into_iter().chain(profile.figure_embeddings);
    for name in [profile.metadata, profile.chunks, profile.embeddings]
        .into_iter()
        .chain(figure_collections)
    {
        if !names.contains(&name) {
            info!(collection = name, "creating collection");
            hades_core::db::crud::create_collection(db, name, Some(2))
                .await
                .with_context(|| format!("failed to create collection: {name}"))?;
        }
    }
    Ok(())
}

/// Ingest a tree: one command, one root, one graph, extension decides.
///
/// The tree used to require two commands and the operator had to know which
/// files belonged to which. That is how mixed trees lost half of themselves:
/// `codebase ingest` reported markdown as "no handler for extension" and
/// `hades ingest` handed a `.py` file to docling. Here the routing table in
/// `hades_core::ingest_routing` decides per file, both phases run against the
/// same root, and one envelope reports what happened to everything including
/// the files nothing claimed.
///
/// Document keys come out root-relative for free, because the root is the path
/// given, which is what stops eleven `README.md` files from sharing one key.
#[allow(clippy::too_many_arguments)]
pub async fn run_unified(
    config: &HadesConfig,
    root: PathBuf,
    force: bool,
    metadata_json: Option<&str>,
    concurrency: Option<usize>,
    unparsed_ext: &[String],
    collection: Option<&str>,
    task: Option<&str>,
    allow_degraded_enrichment: bool,
    provenance: Arc<hades_core::source_git::Batch>,
    request_failure_option: &'static str,
) -> Result<()> {
    let cmd_start = Instant::now();
    let root = codebase_ingest::resolve_ingest_root(&root)?;
    let db = ArangoPool::from_config(config).context("failed to connect to ArangoDB")?;
    if let Some(binding) = &config.ingest_binding {
        binding.check(&db).await?;
    }
    let source_git = provenance.resolve(&root).await?;
    let unparsed_set = codebase_ingest::normalize_unparsed_ext(unparsed_ext);
    let found = codebase_ingest::discover_by_route(&root, &unparsed_set)?;
    let admission = hades_core::embedding_profile::admission::document_tree_admission(
        &db,
        !found.code.is_empty(),
    )
    .await?;
    let tree_pin = admission.pin;
    let code_disabled =
        admission.code == hades_core::embedding_profile::admission::CodeAdmission::Disabled;
    match (&config.ingest_binding, &tree_pin) {
        (Some(hades_core::ingest_jobs::Binding::Profiled(expected)), actual)
            if actual.as_ref() != Some(expected.as_ref()) =>
        {
            bail!(
                "ingestion profile changed during tree admission; start a new ingestion after review"
            );
        }
        (Some(hades_core::ingest_jobs::Binding::Legacy), Some(_)) => {
            bail!("legacy ingestion cannot adopt a model-bound workspace; start a new ingestion");
        }
        _ => {}
    }
    // Keep legacy document setup failures in the unified result, after its code phase.
    let options = DocumentOptions::parse(metadata_json, collection);
    let mut tree_config = config.clone();
    if let Some(pin) = &tree_pin {
        profiled::validate_tree_options(
            config,
            options
                .as_ref()
                .map_err(|error| anyhow::anyhow!("{error:#}"))?,
            concurrency,
            task,
            allow_degraded_enrichment,
        )?;
        // Foreground routing gets the same drift protection as a sealed worker.
        tree_config.ingest_binding = Some(hades_core::ingest_jobs::Binding::Profiled(Box::new(
            pin.clone(),
        )));
    } else {
        // A foreground tree may not adopt a newly installed profile between phases either.
        tree_config.ingest_binding = Some(hades_core::ingest_jobs::Binding::Legacy);
    }
    let config = &tree_config;
    let disabled_code = if code_disabled {
        // Match unrouted reporting: Unix paths need not be valid UTF-8, and
        // serializing a raw PathBuf would fail after permitted documents commit.
        found
            .code
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
    } else {
        vec![]
    };
    // Freeze all repository observations before either phase can write (#186).
    let inputs: Vec<_> = found
        .code
        .iter()
        .filter(|_| !code_disabled)
        .chain(&found.documents)
        .cloned()
        .collect();
    provenance.prepare(&inputs).await;
    let source_git = if inputs.is_empty() {
        source_git
    } else {
        provenance.common(&inputs).await?
    };

    info!(
        root = %root.display(),
        code = found.code.len(),
        documents = found.documents.len(),
        unrouted = found.unrouted.len(),
        "routed tree by extension"
    );

    // Code first. The two phases write disjoint collections, so the order is
    // only about which failure an operator sees first, and losing the code
    // graph's edges is the more serious of the two.
    let mut code = if code_disabled || found.code.is_empty() {
        None
    } else {
        Some(
            codebase_ingest::run_phase(
                config,
                codebase_ingest::CodeSource::Tree(root.clone()),
                None,
                false,
                unparsed_ext,
                None,
                force,
                false,
                allow_degraded_enrichment,
                request_failure_option,
                provenance.clone(),
            )
            .await?,
        )
    };

    // Provenance resolution awaited external work after admission. Recheck a no-op
    // here because no document phase will perform the usual subsequent pin check.
    if inputs.is_empty()
        && let Some(binding) = &config.ingest_binding
    {
        binding.check(&db).await?;
    }

    // A setup failure in the document phase must not take the code phase's
    // summary with it. `?` here discarded minutes of completed analyzer work,
    // symbols, edges and embeddings — all of it durably stored — because the
    // extraction service was down, and printed nothing. Carrying the error into
    // the envelope is the whole reason `PhaseOutcome` exists.
    let mut document_setup_error: Option<String> = None;
    let documents = if found.documents.is_empty() {
        None
    } else {
        match async {
            run_phase(
                config,
                found.documents.clone(),
                false,
                options?,
                &[],
                force,
                task,
                None,
                false,
                false,
                concurrency,
                Some(root.clone()),
                provenance.clone(),
            )
            .await
        }
        .await
        {
            Ok(outcome) => Some(outcome),
            Err(e) => {
                warn!(error = %e, "document phase could not start, reporting the code phase");
                document_setup_error = Some(e.to_string());
                None
            }
        }
    };

    let (failed_request_count, failed_requests) = take_enrichment_failures(&mut code);
    let code_failure = code.as_ref().and_then(|o| o.failure.as_ref());
    let doc_failure = documents.as_ref().and_then(|o| o.failure.as_ref());
    let success = code_failure.is_none() && doc_failure.is_none() && document_setup_error.is_none();
    let stored = [&code, &documents]
        .into_iter()
        .flatten()
        .map(|outcome| outcome.data["completed"].as_u64().unwrap_or(0))
        .sum();
    let outcome = tree_outcome(success, document_setup_error.is_some(), stored);

    // On every path that prints this envelope, whatever the phases returned, and
    // on no other (s32). An early return above has nowhere to report the tail, and
    // waiting on a build before an error exit would change the ingest.
    let index_reports = index_tail(&db, config).await;

    let mut result_data = json!({
        "enrichment_degraded": failed_request_count > 0,
        "failed_request_count": failed_request_count,
        "failed_requests_truncated": failed_request_count > failed_requests.len() as u64,
        "failed_requests": failed_requests,
        "root": root.display().to_string(),
        "source_git": source_git,
        "routed": {
            "code": found.code.len(),
            "documents": found.documents.len(),
            "unrouted": found.unrouted.len(),
        },
        "code": code.as_ref().map(|o| o.data.clone()),
        "documents": documents.as_ref().map(|o| o.data.clone()),
        // Listed, not counted only: a file nothing claims is the hole this
        // command exists to close, so it has to be nameable from stdout.
        "unrouted": found.unrouted,
        "document_phase_error": document_setup_error,
        "outcome": outcome,
        "vector_index": index_reports,
        // Covers the index tail: this is how long the command took.
        "duration_ms": cmd_start.elapsed().as_millis(),
    });
    if let Some(pin) = tree_pin {
        result_data["profile_pin"] = json!(pin);
        result_data["disabled_by_profile"] = json!({"code": disabled_code});
        // The pin identifies admission, not current readiness. Setup/drift errors
        // must not advertise a ready profile in the envelope or saved job result.
        if inputs.is_empty()
            || documents
                .as_ref()
                .is_some_and(|outcome| outcome.data["embedding_profile_state"] == "ready")
        {
            result_data["embedding_profile_state"] = json!("ready");
        }
    }

    output::print_output_with_success("ingest", result_data, &OutputFormat::Json, success);

    // Both failures are reported in the envelope above; the process exit needs
    // one, and the code phase's is the one that means the graph lost a layer.
    if code_failure.is_some() {
        return Err(code
            .and_then(|o| o.failure)
            .unwrap_or_else(|| anyhow::anyhow!("code phase failed")));
    }
    if doc_failure.is_some() {
        return Err(documents
            .and_then(|o| o.failure)
            .unwrap_or_else(|| anyhow::anyhow!("document phase failed")));
    }
    if let Some(message) = document_setup_error {
        return Err(anyhow::anyhow!(message));
    }
    Ok(())
}

/// One report per vector collection, for the envelope's `vector_index` (s32).
///
/// It has no error to return: a search still works by the scan without the index,
/// so a build that fails must not turn a finished ingest into a failed one. The
/// reports say what happened. Never forced: building below the bar stays with
/// `hades db create-index --force`, an admin operation.
async fn index_tail(db: &ArangoPool, config: &HadesConfig) -> Value {
    json!(vector_index::ensure_all(db, &config.vector_index, false).await)
}

// Unified output owns one sample, not a copy of each analyzer's list (#185).
// Counts survive both extraction-level and aggregation-level sampling.
/// Where a batch checkpoints: the file the daemon names for its job, else the
/// working directory's `.hades-batch-state.json`. A single file has none.
fn batch_state_file(
    config: &HadesConfig,
    batch: bool,
    resume: bool,
    files: usize,
) -> Option<PathBuf> {
    (batch || resume || files > 1).then(|| {
        config
            .batch_processing
            .state_file
            .clone()
            .unwrap_or_else(|| PathBuf::from(".hades-batch-state.json"))
    })
}

/// A tree run's outcome. `partial` means files were stored and others failed:
/// the run still exits non-zero (#166), but a job poller can tell it from a
/// run that stored nothing (s19).
fn tree_outcome(success: bool, setup_error: bool, stored: u64) -> &'static str {
    if success {
        "completed"
    } else if !setup_error && stored > 0 {
        "partial"
    } else {
        "failed"
    }
}

fn take_enrichment_failures(code: &mut Option<PhaseOutcome>) -> (u64, Vec<Value>) {
    let mut count = 0;
    let mut sample = Vec::new();
    if let Some(code) = code {
        for analyzer in ["rust_analyzer", "gopls"] {
            if let Some(stats) = code.data[analyzer].as_object_mut() {
                count += stats
                    .get("failed_request_count")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                stats.remove("failed_requests_truncated");
                if let Some(Value::Array(failures)) = stats.remove("failed_requests") {
                    for failure in failures {
                        hades_core::code::lsp::symbols::retain_failure(&mut sample, failure);
                    }
                }
            }
        }
    }
    (count, sample)
}

/// Run the document ingest command, printing its own envelope.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    config: &HadesConfig,
    inputs: Vec<PathBuf>,
    batch: bool,
    metadata_json: Option<&str>,
    claims: &[String],
    collection: Option<&str>,
    force: bool,
    task: Option<&str>,
    id: Option<&str>,
    resume: bool,
    reset: bool,
    concurrency: Option<usize>,
    root: Option<PathBuf>,
    provenance: Arc<hades_core::source_git::Batch>,
) -> Result<()> {
    let options = DocumentOptions::parse(metadata_json, collection)?;
    let mut outcome = run_phase(
        config,
        inputs,
        batch,
        options,
        claims,
        force,
        task,
        id,
        resume,
        reset,
        concurrency,
        root,
        provenance,
    )
    .await?;
    // Named files have no semantic analyzer but retain the unified result shape (#185).
    outcome.data["enrichment_degraded"] = json!(false);
    outcome.data["failed_request_count"] = json!(0);
    outcome.data["failed_requests_truncated"] = json!(false);
    outcome.data["failed_requests"] = json!([]);
    let success = outcome.failure.is_none();
    output::print_output_with_success("ingest", outcome.data, &OutputFormat::Json, success);
    match outcome.failure {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// The document phase itself.
///
/// This is the entry point called from `main.rs` when the user runs
/// `hades ingest ...`.
#[allow(clippy::too_many_arguments)]
async fn run_phase(
    config: &HadesConfig,
    inputs: Vec<PathBuf>,
    batch: bool,
    options: DocumentOptions,
    claims: &[String],
    force: bool,
    task: Option<&str>,
    id: Option<&str>,
    resume: bool,
    reset: bool,
    concurrency: Option<usize>,
    root: Option<PathBuf>,
    provenance: Arc<hades_core::source_git::Batch>,
) -> Result<PhaseOutcome> {
    let cmd_start = Instant::now();

    // -- Validate inputs -------------------------------------------------------
    if inputs.is_empty() && !resume {
        bail!("no inputs provided. Supply file paths to ingest.");
    }

    if id.is_some() && inputs.len() > 1 {
        bail!("--id can only be used with a single input");
    }

    let DocumentOptions {
        metadata: extra_metadata,
        profile,
    } = options;

    // Inputs stay as the caller wrote them at this level: item ids and batch
    // resume keys derive from these strings, and per-document error isolation
    // means a bad path must become a per-item failure, not a batch abort.
    // Canonicalization happens inside ingest_file, per item (#166).
    let file_paths: Vec<PathBuf> = inputs.to_vec();

    // -- Connect to services ---------------------------------------------------
    let db = ArangoPool::from_config(config).context("failed to connect to ArangoDB")?;
    if let Some(binding) = &config.ingest_binding {
        binding.check(&db).await?;
    }
    if hades_core::embedding_profile::admission::is_managed(&db).await? {
        return profiled::run(
            config,
            db,
            file_paths,
            profile,
            extra_metadata,
            claims,
            force,
            task,
            id,
            batch,
            resume,
            reset,
            concurrency,
            root,
            provenance,
        )
        .await;
    }
    let embed_task = determine_embed_task(task, profile);
    let (pipeline, chunker) = connect(config, &db, profile, embed_task, force, None).await?;

    // -- Configure batch processor ---------------------------------------------
    let batch_config = BatchProcessorConfig {
        state_file: batch_state_file(config, batch, resume, file_paths.len()),
        resume,
        reset,
        ..batch_config(config, concurrency)
    };

    let processor = BatchProcessor::new(batch_config);
    provenance.prepare(&file_paths).await;
    let source_git = if let Some(root) = root.as_deref() {
        provenance.resolve(root).await?
    } else {
        None
    };

    // -- Build items for batch processor ---------------------------------------
    let custom_id: Option<Arc<str>> = id.map(Arc::from);
    let extra_metadata = extra_metadata.map(Arc::new);

    let items: Vec<(String, PathBuf)> = file_paths
        .into_iter()
        .map(|path| {
            let item_id = path.display().to_string();
            (item_id, path)
        })
        .collect();

    // -- Process batch ---------------------------------------------------------
    let envelope_git = source_git.clone();
    let summary = processor
        .process(items, move |_item_id, path| {
            let pipeline = pipeline.clone();
            let chunker = chunker.clone();
            let db = db.clone();
            let custom_id = custom_id.clone();
            let extra_metadata = extra_metadata.clone();
            let root = root.clone();
            let provenance = provenance.clone();

            async move {
                ingest_file(
                    &pipeline,
                    chunker.as_ref(),
                    &db,
                    profile,
                    &path,
                    force,
                    extra_metadata.as_deref(),
                    custom_id.as_deref(),
                    root.as_deref(),
                    &provenance,
                )
                .await
            }
        })
        .await
        .map_err(|e| anyhow::anyhow!("batch processing error: {e}"))?;

    // -- Output summary --------------------------------------------------------
    batch_outcome(summary, envelope_git, cmd_start)
}

/// The services and the chunker that documents go through.
async fn connect(
    config: &HadesConfig,
    db: &ArangoPool,
    profile: &'static CollectionProfile,
    embed_task: String,
    force: bool,
    origin: Option<&'static str>,
) -> Result<(Arc<Pipeline>, Arc<TokenChunking>)> {
    let embedder = EmbeddingClient::connect_at(&config.embedding.service.socket)
        .await
        .context("failed to connect to embedding service")?;

    config.chunking.prechunk.from_backend(&embedder).await?;
    ensure_document_collections(db, profile).await?;

    let extractor = ExtractionClient::connect_at(&config.extraction.service.socket)
        .await
        .with_context(|| {
            format!(
                "failed to connect to extraction service at {}",
                config.extraction.service.socket
            )
        })?;

    let pipeline_config = PipelineConfig {
        prechunk: config.chunking.prechunk.clone(),
        late_chunking: config.chunking.document_late_chunking,
        profile,
        embed_task,
        embed_batch_size: Some(config.embedding.batch.size),
        extract_options: Default::default(),
        // Always overwrite, because reaching the store means the skip above already
        // decided this file needs (re)ingesting: it is new, its content hash moved,
        // or `--force` was given. Tying this to `force` meant a changed document
        // was re-extracted and re-embedded and then failed on insert, and it also
        // skipped `delete_doc_chunks`, which is what removes the chunks a shorter
        // new version no longer has.
        overwrite: true,
        reextract_fallback: force,
        origin,
    };

    let pipeline = Arc::new(Pipeline::new(
        extractor,
        embedder,
        db.clone(),
        pipeline_config,
    ));
    let chunker = Arc::new(TokenChunking {
        chunk_size: config.embedding.chunking.size_tokens as usize,
        overlap: config.embedding.chunking.overlap_tokens as usize,
    });
    Ok((pipeline, chunker))
}

/// How a batch runs by the configuration, without a checkpoint.
fn batch_config(config: &HadesConfig, concurrency: Option<usize>) -> BatchProcessorConfig {
    let batch_concurrency = concurrency
        .unwrap_or(config.batch_processing.concurrency)
        .max(1);

    let rate_limiter = if config.batch_processing.rate_limit_rps > 0.0 {
        Some(Arc::new(RateLimiter::new(
            config.batch_processing.rate_limit_rps,
            config.batch_processing.rate_limit_retries,
        )))
    } else {
        None
    };

    BatchProcessorConfig {
        concurrency: batch_concurrency,
        state_file: None,
        resume: false,
        reset: false,
        progress_interval: Duration::from_secs_f64(config.batch_processing.progress_interval_secs),
        rate_limiter,
    }
}

/// Keep the foreground batch envelope consistent across legacy and bound ingestion.
fn batch_outcome(
    summary: hades_core::batch::BatchSummary,
    envelope_git: Option<hades_core::source_git::SourceGit>,
    cmd_start: Instant,
) -> Result<PhaseOutcome> {
    let duration_ms = cmd_start.elapsed().as_millis() as u64;

    let result_values: Vec<Value> = summary
        .results
        .iter()
        .map(|r| {
            let mut val = json!({
                "input": r.item_id,
                "success": r.success,
                "duration_ms": r.duration_ms,
            });
            if r.skipped == Some(true) {
                val["skipped"] = json!(true);
            }
            // Merge domain-specific fields from the process_fn result.
            if let Some(ref data) = r.data
                && let Some(obj) = data.as_object()
            {
                for (k, v) in obj {
                    val[k] = v.clone();
                }
            }
            if let Some(ref err) = r.error {
                val["error"] = json!(err.message);
            }
            val
        })
        .collect();

    // Count skipped from both checkpoint resume and database-exists checks.
    let skipped = summary.skipped
        + summary
            .results
            .iter()
            .filter(|r| {
                r.skipped != Some(true)
                    && r.data
                        .as_ref()
                        .and_then(|d| d.get("skipped"))
                        .and_then(|v| v.as_bool())
                        == Some(true)
            })
            .count();

    // Explicit-file batches may span repositories; per-item observations remain
    // authoritative, and the envelope is populated only when they agree (#171).
    let observed = result_values
        .iter()
        .filter_map(|row| row.get("source_git"))
        .collect::<Vec<_>>();
    let source_git = if observed.is_empty() {
        serde_json::to_value(envelope_git)?
    } else {
        observed
            .first()
            .filter(|first| observed.iter().all(|v| v == *first))
            .map(|v| (*v).clone())
            .unwrap_or(Value::Null)
    };
    let result_data = json!({
        "source_git": source_git,
        "total": summary.total,
        "completed": summary.completed,
        "failed": summary.failed,
        "skipped": skipped,
        "results": result_values,
        "duration_ms": duration_ms,
    });

    // The envelope's success reflects item outcomes, not merely "the batch
    // ran" — an all-items-failed run must not print success: true (#166).
    let failure = (summary.failed > 0).then(|| {
        anyhow::Error::from(IngestFailure {
            total: summary.total,
            failed: summary.failed,
        })
    });

    Ok(PhaseOutcome {
        data: result_data,
        failure,
    })
}

// ── Local file ingest ────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
async fn ingest_file(
    pipeline: &Pipeline,
    chunker: &(dyn ChunkingStrategy + Send + Sync),
    db: &ArangoPool,
    profile: &CollectionProfile,
    path: &Path,
    force: bool,
    extra_metadata: Option<&Value>,
    custom_id: Option<&str>,
    root: Option<&Path>,
    provenance: &hades_core::source_git::Batch,
) -> Result<Value> {
    // Identity FIRST, from the path as the caller wrote it: the key comes from
    // the caller's own path, so a symlinked input keeps the name the caller used
    // rather than silently adopting the target's.
    let doc_key = derive_doc_key(path, custom_id, root);

    // THEN canonicalize for everything that crosses a process boundary. The
    // extraction service runs as its own user in its own working directory, so
    // a relative path that resolves here fails there with a misleading
    // service-side "File not found" (#166). A missing input fails HERE, per
    // item — the batch continues and the failure reaches the summary and the
    // envelope like any other item error.
    let source_git = provenance.resolve(path).await?;
    let path = provenance.canonical(path).await?;
    let path = path.as_path();

    // Who already holds this key, and is it this same file?
    //
    // The skip below is right for re-ingesting one document and wrong for two
    // different documents that happen to share a key, and the key alone cannot
    // tell them apart. Comparing the stored `source_path` can. Without this, the
    // second file is reported as skipped inside a successful run, which is how
    // 3 of this repository's 17 markdown files vanished on their first ingest.
    //
    // Checked even under `--force`, because there the collision is worse: force
    // overwrites, so a different document would be replaced rather than skipped.
    let canonical_input = path.display().to_string();
    // Identity is the path relative to the root when there is one, because that
    // is what the key is derived from. Comparing absolute paths made a relocated
    // or bind-mounted corpus a hard error on every file, with no override, since
    // this check deliberately runs under `--force` as well.
    let incoming_rel = root.and_then(|r| {
        std::fs::canonicalize(r)
            .ok()
            .and_then(|r| path.strip_prefix(&r).ok().map(|p| p.display().to_string()))
    });
    // The file's own hash, so a re-ingest can tell "unchanged" from "already
    // seen". Code file nodes have carried `content_hash` from the start, which is
    // what makes the code half incremental. Documents carried nothing, so the skip
    // below keyed on the document merely existing and an edited spec was skipped
    // forever. It is taken over the raw bytes, not the decoded text, because a PDF
    // or an image is not UTF-8 and used to get null here, which re-ingested it on
    // every resync. `db_figure` also checks a PDF figure against this value.
    let content_hash = file_content_hash(path);

    if let Some(stored) = existing_source_identity(db, profile.metadata, &doc_key).await? {
        let (stored_rel, stored_path) = (stored.source_rel, stored.source_path);
        // A collision needs two identities of the same kind to compare. When the
        // stored document predates `source_rel` and this run has one, the
        // absolute paths are not evidence of anything, so it is treated as the
        // same document and re-ingested rather than refused forever.
        let collision = match (&stored_rel, &incoming_rel) {
            (Some(stored), Some(incoming)) => stored != incoming,
            (None, None) => stored_path
                .as_ref()
                .is_some_and(|stored| stored != &canonical_input),
            _ => false,
        };
        if collision {
            let stored_shown = stored_rel
                .clone()
                .or_else(|| stored_path.clone())
                .unwrap_or_else(|| "<unknown>".into());
            let incoming_shown = incoming_rel
                .clone()
                .unwrap_or_else(|| canonical_input.clone());
            bail!(
                "document key '{doc_key}' is already held by a different file.\n  \
                 stored: {stored_shown}\n  incoming: {incoming_shown}\n\
                 Two files reduce to the same key. With --root that means two paths \
                 that normalize alike; without it, two files sharing a stem in \
                 different directories. Pass --id to name one of them explicitly."
            );
        }
        // Unchanged means skip; changed means re-ingest. A document stored before
        // hashing existed has no hash to compare, so it is re-ingested once to
        // record one rather than skipped forever on the old rule.
        let unchanged = match (&stored.content_hash, &content_hash) {
            (Some(stored), Some(current)) => stored == current,
            _ => false,
        };
        if unchanged && !force {
            info!(doc_key, "unchanged since last ingest, skipping");
            return Ok(
                json!({"skipped": true, "reason": "content hash unchanged", "source_git": source_git}),
            );
        }
        if !unchanged {
            info!(
                doc_key,
                had_hash = stored.content_hash.is_some(),
                "content changed since last ingest, re-ingesting"
            );
        }
    }

    // Process through pipeline.
    let result = pipeline.process_document(path, &doc_key, chunker).await;

    if !result.success {
        bail!(
            "{}",
            result
                .error
                .unwrap_or_else(|| "unknown pipeline error".into())
        );
    }

    // Hash again now that extraction is done. The hash taken at the top stays
    // the resync fast path, but it only describes the bytes extracted if the
    // file did not change in between (PR 278 review).
    let (content_hash, changed_during_ingest) = settled_hash(content_hash, file_content_hash(path));

    // Update metadata with source info + extra metadata.
    let mut file_meta = json!({
        "source": "local",
        "source_git": source_git,
        "source_path": path.display().to_string(),
        // The identity the collision check compares, stable across a move of the
        // tree. Absent when the caller named files rather than a root.
        "source_rel": incoming_rel,
        // What makes the next run incremental. Same field name and same hash the
        // code half uses, so both halves of one ingest answer "has this changed"
        // the same way.
        "content_hash": content_hash,
        "ingested_at": chrono::Utc::now().to_rfc3339(),
        "status": "PROCESSED",
    });

    // Detect code files and tag them.
    if is_code_file(path) {
        file_meta["pipeline"] = json!("code");
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            file_meta["file_type"] = json!(format!("{ext}_source"));
        }
    }

    // Merge user-provided extra metadata, skipping protected keys.
    merge_extra_metadata(&mut file_meta, extra_metadata);
    file_meta["_key"] = json!(doc_key);

    hades_core::db::crud::update_document(db, profile.metadata, &doc_key, &file_meta)
        .await
        .map_err(|e| anyhow::anyhow!(
            "failed to persist source metadata for {}/{doc_key}: {e}; document content, chunks and embeddings have already committed; inspect state before retrying",
            profile.metadata
        ))?;

    if changed_during_ingest {
        // Stored with a null hash above, so the next resync re-ingests it.
        bail!(
            "{} changed during ingest; its stored content_hash was left empty, ingest it again",
            path.display()
        );
    }

    Ok(json!({
        "num_chunks": result.chunk_count,
        "figures": result.figures,
        "figures_skipped": result.figures_skipped,
        "figures_skipped_reasons": result.figures_skipped_reasons,
        "source_git": source_git,
    }))
}

// ── Documents under a given key ──────────────────────────────────────────

/// The collections of the home map's documents, whatever the process has for its
/// default: the edge of a file names them (g13).
fn keyed_profile() -> &'static CollectionProfile {
    CollectionProfile::find_by_metadata("documents").expect("the default profile is compiled in")
}

/// A document whose key is given, and the file to read. The key belongs to one file
/// for good, so nothing is derived from the path and nothing is compared with it.
#[derive(Debug, Clone)]
pub(crate) struct KeyedDocument {
    pub key: String,
    pub path: PathBuf,
}

/// What became of one document.
#[derive(Debug, Clone)]
pub(crate) struct KeyedResult {
    pub key: String,
    /// The hash of the bytes that are stored now, `None` when the read failed.
    pub hash: Option<String>,
    /// The stored document has these bytes already.
    pub unchanged: bool,
    /// What the caller's `on_done` recorded of it.
    pub recorded: Option<Recorded>,
    pub error: Option<KeyedError>,
}

#[derive(Debug, Clone)]
pub(crate) struct KeyedError {
    /// `extract`, `embed` or `store`.
    pub reason: &'static str,
    /// It can hold the path of the file, so whoever shows it takes that out.
    pub detail: String,
    pub fault: Fault,
}

impl KeyedError {
    pub fn new(reason: &'static str, detail: impl ToString, fault: Fault) -> Self {
        Self {
            reason,
            detail: detail.to_string(),
            fault,
        }
    }

    fn database(error: ArangoError) -> Self {
        Self::new("store", database_text(&error), Fault::from(&error))
    }
}

impl From<PipelineError> for KeyedError {
    fn from(error: PipelineError) -> Self {
        let reason = match &error {
            PipelineError::Extraction(_)
            | PipelineError::EmptyChunks
            | PipelineError::ImageRead { .. }
            | PipelineError::Figure { .. } => "extract",
            PipelineError::Embedding(_) => "embed",
            PipelineError::Database(_) | PipelineError::Other(_) => "store",
        };
        let fault = Fault::from(&error);
        match &error {
            PipelineError::Database(error) => Self::new(reason, database_text(error), fault),
            _ => Self::new(reason, &error, fault),
        }
    }
}

/// Documents for which the services are there, so that a missing service ends a
/// read before anything changes.
pub(crate) struct KeyedIngest {
    db: ArangoPool,
    pipeline: Arc<Pipeline>,
    chunker: Arc<TokenChunking>,
    batch: BatchProcessorConfig,
}

impl KeyedIngest {
    pub fn pool(&self) -> &ArangoPool {
        &self.db
    }

    pub async fn connect(config: &HadesConfig, force: bool) -> Result<Self> {
        let db = ArangoPool::from_config(config).context("failed to connect to ArangoDB")?;
        let profile = keyed_profile();
        let task = determine_embed_task(None, profile);
        let origin = Some(HOME_SOURCE);
        let (pipeline, chunker) = connect(config, &db, profile, task, force, origin).await?;
        Ok(Self {
            db,
            pipeline,
            chunker,
            batch: batch_config(config, None),
        })
    }

    /// Read these documents. `on_start` runs before each one, with its key. `on_done`
    /// runs after each one, and what it gives back is that document's result (g13).
    pub async fn run<S, Started, F, Fut>(
        &self,
        documents: Vec<KeyedDocument>,
        force: bool,
        on_start: S,
        on_done: F,
    ) -> Result<Vec<KeyedResult>>
    where
        S: Fn(String) -> Started + Send + Sync + 'static,
        Started: Future<Output = ()> + Send,
        F: Fn(KeyedResult) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = KeyedResult> + Send,
    {
        let keys: Vec<String> = documents.iter().map(|one| one.key.clone()).collect();
        // The item is named by its key, so no log line and no result has a path.
        let items = documents.into_iter().map(|one| (one.key, one.path));
        let done = Arc::new(Mutex::new(HashMap::new()));
        let (all, on_done) = (done.clone(), Arc::new(on_done));
        let on_start = Arc::new(on_start);
        let (db, pipeline, chunker) =
            (self.db.clone(), self.pipeline.clone(), self.chunker.clone());
        BatchProcessor::new(BatchProcessorConfig {
            rate_limiter: self.batch.rate_limiter.clone(),
            state_file: None,
            ..self.batch
        })
        .process(items.collect(), move |key, path| {
            let (db, pipeline, chunker) = (db.clone(), pipeline.clone(), chunker.clone());
            let (all, on_done) = (all.clone(), on_done.clone());
            let on_start = on_start.clone();
            async move {
                on_start(key.clone()).await;
                let read = ingest_keyed(&pipeline, &chunker, &db, &key, &path, force).await;
                let (hash, unchanged, error) = match read {
                    Ok((hash, unchanged)) => (Some(hash), unchanged, None),
                    Err(error) => (None, false, Some(error)),
                };
                let result = on_done(KeyedResult {
                    key: key.clone(),
                    hash,
                    unchanged,
                    recorded: None,
                    error,
                })
                .await;
                let failed = result.error.as_ref().map(|error| error.reason);
                all.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(key, result);
                match failed {
                    // The text goes into the result alone: it can hold a path.
                    Some(reason) => bail!("{reason}"),
                    None => Ok(Value::Null),
                }
            }
        })
        .await
        .map_err(|e| anyhow::anyhow!("batch processing error: {e}"))?;
        let mut done = std::mem::take(&mut *done.lock().unwrap_or_else(PoisonError::into_inner));
        let ended = |key: String| KeyedResult {
            hash: None,
            unchanged: false,
            recorded: None,
            error: Some(KeyedError::new(
                "store",
                "the read of this file ended early",
                Fault::Outside,
            )),
            key,
        };
        Ok(keys
            .into_iter()
            .map(|key| done.remove(&key).unwrap_or_else(|| ended(key)))
            .collect())
    }
}

/// Read one document under its key, and give the hash of what is stored, and whether
/// it was stored before.
async fn ingest_keyed(
    pipeline: &Pipeline,
    chunker: &TokenChunking,
    db: &ArangoPool,
    key: &str,
    path: &Path,
    force: bool,
) -> std::result::Result<(String, bool), KeyedError> {
    let profile = keyed_profile();
    let hash_of = || async {
        let path = path.to_owned();
        tokio::task::spawn_blocking(move || file_content_hash(&path))
            .await
            .ok()
            .flatten()
            .ok_or_else(|| {
                KeyedError::new(
                    "extract",
                    "the copy of this file cannot be read",
                    Fault::Outside,
                )
            })
    };
    let hash = hash_of().await?;
    let stored = match hades_core::db::crud::get_document(db, profile.metadata, key).await {
        Ok(stored) => stored,
        Err(error) if error.is_not_found() => Value::Null,
        Err(error) => return Err(KeyedError::database(error)),
    };
    // A row that a home read did not make is somebody else's, whatever its key is.
    if !stored.is_null() && stored["source"] != HOME_SOURCE {
        return Err(KeyedError::new(
            "store",
            "a document that was not read through the home map has this file's key",
            Fault::Doubt,
        ));
    }
    if !force && stored["content_hash"] == hash.as_str() {
        return Ok((hash, true));
    }
    pipeline.process_keyed(path, key, chunker).await?;
    // The tree keeps its bytes. This is the check that `ingest_file` makes as well.
    if hash_of().await? != hash {
        return Err(KeyedError::new(
            "extract",
            "the copy changed while it was read",
            Fault::Outside,
        ));
    }
    let meta = keyed_metadata(&hash);
    hades_core::db::crud::update_document(db, profile.metadata, key, &meta)
        .await
        .map_err(KeyedError::database)?;
    Ok((hash, false))
}

/// What is added to a document that was read under a key. Its place is not in it: a
/// file moves and the document stays, so its place comes from the map.
fn keyed_metadata(hash: &str) -> Value {
    json!({
        "source": HOME_SOURCE,
        "content_hash": hash,
        "ingested_at": chrono::Utc::now().to_rfc3339(),
        "status": "PROCESSED",
    })
}

// ── Helpers ──────────────────────────────────────────────────────────────

/// Merge user-provided extra metadata into a document, skipping protected keys.
fn merge_extra_metadata(doc: &mut Value, extra: Option<&Value>) {
    if let Some(extra) = extra
        && let Some(obj) = extra.as_object()
    {
        for (k, v) in obj {
            if PROTECTED_KEYS.contains(&k.as_str()) {
                warn!(key = k, "ignoring protected key in user metadata");
                continue;
            }
            doc[k] = v.clone();
        }
    }
}

/// Check if a document key already exists in a collection.
/// The `source_path` of the document already stored under `doc_key`, if any.
///
/// Returns `Ok(None)` when nothing holds the key. `Ok(Some(None))` means a
/// document is there but predates `source_path` being recorded, which cannot be
/// compared and so is treated as the same document.
/// What a stored document records about its origin and its content.
struct StoredDocument {
    source_rel: Option<String>,
    source_path: Option<String>,
    /// SHA-256 of the file as last ingested. `None` for a document stored before
    /// documents were hashed, which is treated as "changed" so one re-ingest
    /// records a hash rather than skipping it forever.
    content_hash: Option<String>,
}

async fn existing_source_identity(
    db: &ArangoPool,
    collection: &str,
    doc_key: &str,
) -> Result<Option<StoredDocument>> {
    match hades_core::db::crud::get_document(db, collection, doc_key).await {
        Ok(doc) => {
            let field = |name: &str| doc.get(name).and_then(|v| v.as_str()).map(str::to_string);
            Ok(Some(StoredDocument {
                source_rel: field("source_rel"),
                source_path: field("source_path"),
                content_hash: field("content_hash"),
            }))
        }
        Err(e) if e.is_not_found() => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// The document key for an input, and where it came from.
///
/// Two derivations, because the command serves two shapes of input. A single
/// paper is identified by its own name, and a tree of files is identified by
/// position within the tree.
///
/// **The stem alone is not unique in a tree**, which cost 3 of 17 documents on
/// this repository's own first ingest and would have cost 10 of 101 on
/// WeaverTools: 11 files named `README.md` all key as `README`, the first one
/// wins, and the rest hit the already-ingested branch and are reported as
/// skipped inside a run whose envelope says success. `--root` keys by the path
/// relative to that directory instead, the way `codebase ingest` has always
/// keyed files, so every file in a tree gets its own identity.
///
/// Both derivations end in [`keys::document_path_key`], which gives a legal key
/// for any name (s38). `--id` does not: it is an identifier the caller chose,
/// and an illegal one is refused by name rather than rewritten.
fn derive_doc_key(path: &Path, custom_id: Option<&str>, root: Option<&Path>) -> String {
    if let Some(id) = custom_id {
        return keys::normalize_document_key(id);
    }
    if let Some(root) = root {
        // Canonicalize both sides or the prefix will not strip: the root comes
        // from the command line and the input may be relative to somewhere else.
        let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        let canonical_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Ok(rel) = canonical_path.strip_prefix(&canonical_root) {
            // The rule drops the extension and keeps the directories:
            // docs/a/spec.md becomes docs_a_spec. Two files differing only by
            // extension in one directory would still collide, which is a
            // narrower case than the one this fixes and is visible as a
            // collision rather than silent.
            //
            // Empty when the root is the file itself. That path names nothing,
            // so every such file would share one key; the name below does (s38).
            if !rel.as_os_str().is_empty() {
                return keys::document_path_key(rel);
            }
        } else {
            warn!(
                path = %path.display(),
                root = %root.display(),
                "input is not under --root, keying by file stem instead"
            );
        }
    }
    // The whole name goes to the rule, not the stem, so that a name it has to
    // fix is told apart by extension as well (s38).
    match path.file_name() {
        Some(name) => keys::document_path_key(Path::new(name)),
        None => "unknown".to_string(),
    }
}

/// The embedding task for this ingest: the explicit `--task`, else the profile's.
///
/// It used to be guessed from file extensions, which crossed vector spaces: a
/// `.py` file ingested as a document was embedded with the `code` adapter into
/// the `default` profile, whose queries use `retrieval.query`. Measured on this
/// repository's own graph, that mismatch costs about a third of the separation
/// between the top hit and the median. The profile owns both sides now, so they
/// cannot drift.
///
/// `--task` still overrides, because a caller who names an adapter has said what
/// they want. Nothing records which adapter a stored corpus used, so overriding
/// it is the caller's problem to keep track of.
fn determine_embed_task(task: Option<&str>, profile: &CollectionProfile) -> String {
    task.unwrap_or(profile.passage_task).to_string()
}

/// Check if a file path looks like a code file by extension.
fn is_code_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| CODE_EXTENSIONS.contains(&ext))
}

/// Hex SHA-256 of a file's raw bytes, or `None` when it cannot be read.
///
/// For a UTF-8 file this equals `compute_content_hash` of its text, so rows
/// ingested before binary files were hashed keep matching. Reading bytes is what
/// lets a PDF or image carry a hash at all.
fn file_content_hash(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).ok()?;
    Some(
        Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    )
}

/// The `content_hash` to stamp after extraction, and whether the file changed
/// while it was being ingested.
///
/// `before` is the digest taken ahead of extraction (it also drives the
/// unchanged-file skip); `after` is the file hashed again once the pipeline
/// finished. Stamping `before` over a file that was swapped in between would
/// label the new bytes' figures with the old digest, and `db.figure` would
/// refuse them as `changed`. So on a mismatch nothing is stamped: a null hash
/// makes the next resync re-ingest the file (PR 278 review).
fn settled_hash(before: Option<String>, after: Option<String>) -> (Option<String>, bool) {
    if before == after {
        (before, false)
    } else {
        (None, true)
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    fn hex_sha256(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    #[test]
    fn a_keyed_row_names_no_path() {
        let row = super::keyed_metadata(&hex_sha256(b"x"));
        let mut fields: Vec<&String> = row.as_object().unwrap().keys().collect();
        fields.sort();
        assert_eq!(fields, ["content_hash", "ingested_at", "source", "status"]);
        assert_eq!(row["source"], "home_map");
        assert!(!row.to_string().contains('/'), "{row}");
    }

    /// A pool whose two sockets do not exist, and the config that made it.
    fn dead_pool() -> (
        tempfile::TempDir,
        hades_core::db::ArangoPool,
        hades_core::HadesConfig,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let mut config = hades_core::HadesConfig::with_database("x");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = Some(dir.path().join("ro.sock").display().to_string());
        config.database.sockets.readwrite = Some(dir.path().join("rw.sock").display().to_string());
        let pool = hades_core::db::ArangoPool::from_config(&config).unwrap();
        (dir, pool, config)
    }

    /// The tail answers for every vector collection, in the order the profiles
    /// name them, when the database answers nothing (s32).
    #[tokio::test]
    async fn a_dead_database_never_fails_the_ingest_tail() {
        let (_dir, pool, config) = dead_pool();
        let tail = super::index_tail(&pool, &config).await;
        let reports = tail.as_array().unwrap();
        let reported: Vec<_> = reports.iter().map(|r| r["collection"].as_str()).collect();
        let expected: Vec<_> = hades_core::db::vector_index::vector_sources()
            .iter()
            .map(|source| Some(source.collection))
            .collect();
        assert_eq!(reported, expected, "{tail}");
        assert!(
            reports
                .iter()
                .all(|r| r["outcome"] == "failed" && r["reason"].is_string()),
            "{tail}"
        );
    }

    #[test]
    fn binary_files_get_a_content_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.pdf");
        let bytes = [0x25, 0x50, 0x44, 0x46, 0xff, 0xfe];
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(super::file_content_hash(&path), Some(hex_sha256(&bytes)));
    }

    #[test]
    fn a_utf8_file_keeps_its_old_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.md");
        std::fs::write(&path, "héllo\n").unwrap();
        assert_eq!(
            super::file_content_hash(&path),
            Some(hades_core::code::compute_content_hash("héllo\n"))
        );
    }

    #[test]
    fn a_changed_binary_file_gets_a_different_hash() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.pdf");
        std::fs::write(&path, [0x25, 0x50, 0x44, 0x46, 0xff, 0xfe]).unwrap();
        let before = super::file_content_hash(&path);
        std::fs::write(&path, [0x25, 0x50, 0x44, 0x46, 0xff, 0xfd]).unwrap();
        let after = super::file_content_hash(&path);
        assert!(before.is_some() && after.is_some());
        assert_ne!(before, after);
    }

    #[test]
    fn an_unreadable_file_has_no_hash() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(super::file_content_hash(&dir.path().join("missing")), None);
    }

    #[test]
    fn enrichment_summary_merges_counts_without_duplicating_samples() {
        let mut code = Some(super::PhaseOutcome {
            failure: None,
            data: serde_json::json!({
                "rust_analyzer": {"failed_request_count": 10000, "failed_requests_truncated":true, "failed_requests":[{"symbol":"rust"}]},
                "gopls": {"failed_request_count": 3, "failed_requests_truncated":true, "failed_requests":[{"symbol":"go"}]}
            }),
        });
        let (count, sample) = super::take_enrichment_failures(&mut code);
        assert_eq!(count, 10003);
        assert_eq!(
            sample,
            vec![
                serde_json::json!({"symbol":"rust"}),
                serde_json::json!({"symbol":"go"})
            ]
        );
        let data = code.unwrap().data;
        for analyzer in ["rust_analyzer", "gopls"] {
            assert!(data[analyzer].get("failed_requests").is_none());
            assert!(data[analyzer].get("failed_requests_truncated").is_none());
        }
        assert_eq!(super::take_enrichment_failures(&mut None), (0, Vec::new()));
    }
    use super::*;

    #[test]
    fn metadata_cannot_replace_the_derived_source_rel() {
        // `source_rel` is the identity the collision check compares and what
        // network agents are shown in place of the absolute path (s15), so a
        // `--metadata` value must not stand in for the one derived from the tree.
        let mut doc = serde_json::json!({"source_rel": "corpus/lake.png", "status": "PROCESSED"});
        let extra = serde_json::json!({"source_rel": "/etc/passwd", "topic": "lakes"});
        merge_extra_metadata(&mut doc, Some(&extra));
        assert_eq!(doc["source_rel"], "corpus/lake.png");
        assert_eq!(doc["topic"], "lakes");

        // Absent from the tree (files named, not a root): still not settable.
        let mut doc = serde_json::json!({"source_rel": null});
        merge_extra_metadata(&mut doc, Some(&extra));
        assert!(doc["source_rel"].is_null(), "{doc}");
    }

    #[test]
    fn metadata_cannot_replace_or_null_the_content_hash() {
        // `db.figure` hands `content_hash` to the extractor as the digest the
        // PDF must still hash to; a `--metadata` value replacing or nulling it
        // would make every figure of the document unfetchable (PR 278 review).
        let digest = "ab".repeat(32);
        for value in [serde_json::json!(null), serde_json::json!("00")] {
            let mut doc = serde_json::json!({"content_hash": digest});
            let extra = serde_json::json!({"content_hash": value, "topic": "lakes"});
            merge_extra_metadata(&mut doc, Some(&extra));
            assert_eq!(doc["content_hash"], digest, "{value}");
            assert_eq!(doc["topic"], "lakes", "ordinary metadata still merges");
        }
    }

    #[test]
    fn metadata_cannot_replace_the_recorded_source_path() {
        // `db.figure` reads `source_path` to open the PDF; a stale path from a
        // metadata template would make every figure `missing` (PR 278 review).
        let mut doc = serde_json::json!({"source_path": "/real/a.pdf"});
        let extra = serde_json::json!({"source_path": "/old/a.pdf", "topic": "lakes"});
        merge_extra_metadata(&mut doc, Some(&extra));
        assert_eq!(doc["source_path"], "/real/a.pdf");
        assert_eq!(doc["topic"], "lakes");
    }

    #[test]
    fn a_file_that_changed_during_ingest_is_not_stamped() {
        let a = Some("aa".repeat(32));
        let b = Some("bb".repeat(32));
        // Same bytes before and after: stamped as today.
        assert_eq!(
            super::settled_hash(a.clone(), a.clone()),
            (a.clone(), false)
        );
        // Swapped between hashing and extraction: no hash, and it is reported.
        assert_eq!(super::settled_hash(a.clone(), b.clone()), (None, true));
        // Vanished or unreadable afterwards.
        assert_eq!(super::settled_hash(a, None), (None, true));
        // Never readable: nothing to stamp, nothing changed.
        assert_eq!(super::settled_hash(None, None), (None, false));
    }

    #[test]
    fn a_daemon_job_checkpoints_where_the_daemon_says() {
        // The daemon's working directory is `/`, read-only under the system
        // unit; the relative default failed every job with a failed file (s19).
        let mut config = HadesConfig::default();
        assert_eq!(
            batch_state_file(&config, false, false, 12),
            Some(PathBuf::from(".hades-batch-state.json"))
        );
        assert_eq!(batch_state_file(&config, false, false, 1), None);
        config.batch_processing.state_file = Some(PathBuf::from("/var/lib/hades/ingest-ab.json"));
        assert_eq!(
            batch_state_file(&config, false, false, 12),
            Some(PathBuf::from("/var/lib/hades/ingest-ab.json"))
        );
        assert_eq!(batch_state_file(&config, false, false, 1), None);
    }

    #[test]
    fn a_tree_with_some_files_stored_and_some_failed_is_partial() {
        assert_eq!(tree_outcome(true, false, 12), "completed");
        assert_eq!(tree_outcome(false, false, 11), "partial");
        assert_eq!(tree_outcome(false, false, 0), "failed");
        // A phase that could not start is not a partial store.
        assert_eq!(tree_outcome(false, true, 11), "failed");
    }

    /// The defect this exists for: eleven `README.md` files, one key.
    #[test]
    fn root_relative_keys_separate_same_named_files() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        for dir in ["docs", "deploy/systemd", "seeds"] {
            std::fs::create_dir_all(root.join(dir)).expect("mkdir");
            std::fs::write(root.join(dir).join("README.md"), "# readme\n").expect("write");
        }

        let keys: Vec<String> = ["docs", "deploy/systemd", "seeds"]
            .iter()
            .map(|dir| derive_doc_key(&root.join(dir).join("README.md"), None, Some(root)))
            .collect();

        assert_eq!(
            keys,
            vec![
                "docs_README".to_string(),
                "deploy_systemd_README".to_string(),
                "seeds_README".to_string(),
            ]
        );

        // Without a root they all collapse, which is the behaviour that dropped
        // 3 of 17 documents. Pinned so the difference stays visible.
        let stems: Vec<String> = ["docs", "deploy/systemd", "seeds"]
            .iter()
            .map(|dir| derive_doc_key(&root.join(dir).join("README.md"), None, None))
            .collect();
        assert_eq!(stems, vec!["README".to_string(); 3]);
    }

    #[test]
    fn custom_id_wins_over_both_derivations() {
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::write(tmp.path().join("paper.md"), "x").expect("write");
        assert_eq!(
            derive_doc_key(
                &tmp.path().join("paper.md"),
                Some("2501.12345v2"),
                Some(tmp.path())
            ),
            "2501_12345"
        );
    }

    #[test]
    fn input_outside_the_root_falls_back_to_the_stem() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let other = tempfile::tempdir().expect("tempdir");
        std::fs::write(other.path().join("elsewhere.md"), "x").expect("write");
        assert_eq!(
            derive_doc_key(&other.path().join("elsewhere.md"), None, Some(tmp.path())),
            "elsewhere"
        );
    }

    /// s38: with a root, without one, and from outside it, the key is legal and
    /// the same each time it is derived. `ingest_file` derives it once and uses
    /// that value for the lookup, the store and the metadata update.
    #[test]
    fn a_name_that_is_no_legal_key_is_keyed_the_same_way_everywhere() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let other = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        std::fs::create_dir(root.join("notes")).expect("mkdir");
        for name in ["My File.pdf", "R&D.pdf", "M\u{fc}nchen.pdf", "v2.pdf"] {
            let nested = root.join("notes").join(name);
            let top = root.join(name);
            for file in [&nested, &top] {
                std::fs::write(file, "x").expect("write");
            }
            let rooted = derive_doc_key(&nested, None, Some(root));
            assert_eq!(
                rooted,
                keys::document_path_key(&Path::new("notes").join(name)),
                "{name}"
            );
            // Spelled another way, the same file has the same key.
            let roundabout = root.join("notes/../notes").join(name);
            assert_eq!(derive_doc_key(&roundabout, None, Some(root)), rooted);

            // At the root, the path within the tree is the name alone, so a
            // file named on its own and the same file in a tree share a key,
            // as `paper.pdf` always has.
            let named = derive_doc_key(&top, None, None);
            assert_eq!(named, keys::document_path_key(Path::new(name)));
            assert_eq!(derive_doc_key(&top, None, Some(root)), named);
            assert_eq!(derive_doc_key(&top, None, Some(other.path())), named);

            for key in [&rooted, &named] {
                assert!(
                    key.chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
                    "{key:?}"
                );
            }
        }
    }

    #[test]
    fn a_root_that_is_the_file_itself_keys_by_name() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let file = tmp.path().join("paper.md");
        std::fs::write(&file, "x").expect("write");
        assert_eq!(derive_doc_key(&file, None, Some(&file)), "paper");
    }

    /// Every name that is not UTF-8 used to be keyed `unknown` without a root.
    #[cfg(unix)]
    #[test]
    fn names_that_are_not_utf8_are_told_apart_without_a_root() {
        use std::os::unix::ffi::OsStrExt;
        let key =
            |name: &[u8]| derive_doc_key(Path::new(std::ffi::OsStr::from_bytes(name)), None, None);
        assert_ne!(key(b"a\xff.md"), key(b"a\xfe.md"));
        assert_eq!(derive_doc_key(Path::new(".."), None, None), "unknown");
    }

    /// `--id` is an identifier the caller chose, not a path: it is not rewritten
    /// into something else, and an illegal one is still refused by name (s37).
    #[test]
    fn a_custom_id_is_not_rewritten() {
        assert_eq!(
            derive_doc_key(Path::new("paper.md"), Some("my paper"), None),
            "my paper"
        );
    }
}
